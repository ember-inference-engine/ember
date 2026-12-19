//! `/v1/messages` and `/count_tokens` tests.
use super::*;

    #[test]
    fn messages_parse_maps_anthropic_fields_to_the_chat_body() {
        let request = parse_messages(
            &json!({
                "model": "org/checkpoint",
                "max_tokens": 7,
                "system": [
                    {"type": "text", "text": "be brief"},
                    {"type": "text", "text": "answer in English"}
                ],
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": [
                        {"type": "text", "text": "Hi"},
                        {"type": "text", "text": " there"}
                    ]},
                    {"role": "user", "content": [
                        {"type": "text", "text": "How are you?"}
                    ]}
                ],
                "stop_sequences": ["STOP"],
                "temperature": 0,
                "top_p": 1,
                "top_k": 4,
                "thinking": {"type": "enabled"},
                "stream": true
            }),
            true,
        )
        .expect("valid Anthropic request");
        assert_eq!(
            request.system.as_deref(),
            Some("be brief\nanswer in English")
        );
        assert_eq!(request.turns.len(), 3);
        assert_eq!(request.max_tokens, Some(7));
        assert_eq!(request.stop_sequences, vec!["STOP".to_string()]);
        assert_eq!(request.thinking, Some(true));
        assert!(request.stream);
        let body = messages_chat_body(request);
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(
            body["messages"][0]["content"],
            "be brief\nanswer in English"
        );
        assert_eq!(body["messages"][1]["content"], "Hello");
        assert_eq!(body["messages"][2]["content"], "Hi\n\n there");
        assert_eq!(body["messages"][3]["content"], "How are you?");
        assert_eq!(body["max_tokens"], 7);
        assert_eq!(body["stop"], json!(["STOP"]));
        assert_eq!(body["temperature"], json!(0.0));
        assert_eq!(body["thinking"], true);
    }

    /// The exact first-request shape chat-demo sends (its `store.ts:1001-1009`
    /// plus the `latest_reminder` turn from `reply.ts:312-328`): no
    /// `max_tokens`, no `anthropic-version`, the two server tool declarations,
    /// `safety_check` and `title` extensions. The DeepSeek surface accepts it;
    /// the Anthropic surface keeps every refusal.
    #[test]
    fn the_deepseek_surface_accepts_chat_demos_first_request() {
        let body = json!({
            "model": "deepseek-flash",
            "system": "该助手为DeepSeek，由深度求索公司创造。",
            "messages": [
                {"role": "latest_reminder", "content": "2026-11-16,Monday,,Web,English"},
                {"role": "user", "content": "hello"}
            ],
            "thinking": {"type": "enabled"},
            "safety_check": {"level": "high"},
            "tools": [
                {"type": "deepseek_read_url", "name": "deepseek_read_url"},
                {"type": "deepseek_web_search", "name": "deepseek_web_search"}
            ],
            "title": {"enabled": true}
        });
        let request = parse_messages_with_surface(&body, true, true)
            .expect("the DeepSeek surface accepts the client's first request");
        assert_eq!(request.max_tokens, None, "the package default applies");
        assert_eq!(request.turns.len(), 2);
        assert_eq!(request.turns[0].role, "latest_reminder");
        assert_eq!(request.turns[1].role, "user");
        let chat = messages_chat_body(request);
        assert!(chat.get("tools").is_none(), "server tools are not client tools");
        assert_eq!(chat["messages"][0]["role"], "system");
        assert_eq!(chat["messages"][1]["role"], "latest_reminder");
        assert_eq!(chat["messages"][2]["role"], "user");
        assert_eq!(chat["thinking"], true);
        assert!(
            chat.get("max_tokens").is_none(),
            "an omitted budget stays omitted so the package default is used"
        );

        // The same body on Anthropic's own surface keeps its three refusals.
        // Turns are parsed before the budget, so the role is named first.
        let native = parse_messages(&body, true).expect_err("role is refused");
        assert_eq!(native.message, "message role must be user or assistant");
        let mut user_only = body.clone();
        user_only["messages"] = json!([{"role": "user", "content": "hello"}]);
        let native = parse_messages(&user_only, true).expect_err("max_tokens is required");
        assert_eq!(native.message, "max_tokens is required");
        user_only["max_tokens"] = json!(8);
        let native = parse_messages(&user_only, true).expect_err("tools are refused");
        assert_eq!(
            native.message,
            "tools are not supported: this server does not execute tool calls"
        );

        // A client tool declaration is not a DeepSeek server tool: it keeps
        // the named refusal on both surfaces.
        let mut client_tool = body.clone();
        client_tool["tools"] = json!([
            {"type": "function", "name": "lookup", "input_schema": {"type": "object"}}
        ]);
        let error = parse_messages_with_surface(&client_tool, true, true)
            .expect_err("client tools are still refused");
        assert_eq!(
            error.message,
            "tools are not supported: this server does not execute tool calls"
        );
    }

    /// `/v1/messages` forwards any JSON integer `top_k`; the one resolver
    /// clamps it into the package range. `-1` is the keep-all sentinel, not a
    /// client error (`helios/src/server/request.rs:510-522`, commit
    /// `18b16e17`).
    #[test]
    fn messages_top_k_accepts_any_integer_including_keep_all() {
        let request = |top_k: serde_json::Value| {
            json!({
                "model": "m", "max_tokens": 4,
                "messages": [{"role": "user", "content": "x"}],
                "top_k": top_k,
            })
        };
        let widest =
            parse_messages(&request(json!(i32::MAX)), true).expect("i32::MAX is an integer");
        assert_eq!(widest.top_k, Some(i64::from(i32::MAX)));
        assert_eq!(messages_chat_body(widest)["top_k"], json!(i32::MAX));

        let keep_all = parse_messages(&request(json!(-1)), true).expect("-1 is keep-all");
        assert_eq!(keep_all.top_k, Some(-1));
        assert_eq!(messages_chat_body(keep_all)["top_k"], json!(-1));

        let huge = parse_messages(&request(json!(u64::MAX)), true).expect("any integer");
        assert_eq!(huge.top_k, Some(i64::MAX));
        assert_eq!(messages_chat_body(huge)["top_k"], json!(i64::MAX));

        for top_k in [json!(1.5), json!("4")] {
            let error = parse_messages(&request(top_k), true).expect_err("not an integer");
            assert_eq!(error.message, "top_k must be an integer");
        }
    }

    /// `seed` is an OpenAI/Ember sampling control, not an Anthropic Messages
    /// control: `/v1/messages` refuses a non-null one instead of dropping it
    /// (docs/85's matrix). A null is the neutral absent spelling, like every
    /// other control in the same refusal list.
    #[test]
    fn messages_refuses_a_non_null_seed() {
        let request = |seed: serde_json::Value| {
            json!({
                "model": "m", "max_tokens": 4,
                "messages": [{"role": "user", "content": "x"}],
                "seed": seed,
            })
        };
        let error = parse_messages(&request(json!(7)), true).expect_err("seed is refused");
        assert_eq!(error.message, "seed is not an Anthropic Messages control");
        let error = parse_messages(&request(json!(-1)), true).expect_err("refused by name");
        assert_eq!(error.message, "seed is not an Anthropic Messages control");
        parse_messages(&request(json!(null)), true).expect("a null seed is absent");
    }

    #[test]
    fn messages_requires_a_budget_and_names_unsupported_content() {
        let error = parse_messages(
            &json!({"model": "m", "messages": [{"role": "user", "content": "x"}]}),
            true,
        )
        .unwrap_err();
        assert_eq!(error.message, "max_tokens is required");
        // Token counting has no output budget.
        assert!(parse_messages(
            &json!({"model": "m", "messages": [{"role": "user", "content": "x"}]}),
            false
        )
        .is_ok());
        let tool = parse_messages(
            &json!({
                "model": "m", "max_tokens": 1,
                "messages": [{"role": "user", "content": [{"type": "tool_use", "id": "t"}]}]
            }),
            true,
        )
        .unwrap_err();
        assert!(
            tool.message.contains("tool use is not supported"),
            "{}",
            tool.message
        );
        let tools = parse_messages(
            &json!({
                "model": "m", "max_tokens": 1,
                "messages": [{"role": "user", "content": "x"}],
                "tools": [{"name": "lookup", "input_schema": {"type": "object"}}]
            }),
            true,
        )
        .unwrap_err();
        assert!(
            tools.message.contains("tools are not supported"),
            "{}",
            tools.message
        );
        let image = parse_messages(
            &json!({
                "model": "m", "max_tokens": 1,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image", "source": {"type": "base64", "data": "AAAA"}}
                ]}]
            }),
            true,
        )
        .expect("image parts parse for a serving-layer refusal");
        assert!(messages_has_image(&image));
        assert_eq!(messages_chat_body(image)["messages"][0]["content"], "look");
        // Anthropic allows roles user/assistant only.
        let role = parse_messages(
            &json!({"model": "m", "max_tokens": 1,
                    "messages": [{"role": "system", "content": "x"}]}),
            true,
        )
        .unwrap_err();
        assert!(
            role.message.contains("user or assistant"),
            "{}",
            role.message
        );
        let openai_control = parse_messages(
            &json!({
                "model": "m", "max_tokens": 1,
                "messages": [{"role": "user", "content": "x"}],
                "frequency_penalty": 1
            }),
            true,
        )
        .unwrap_err();
        assert!(
            openai_control.message.contains("not an Anthropic"),
            "{}",
            openai_control.message
        );
        let cache = parse_messages(
            &json!({
                "model": "m", "max_tokens": 1,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "x", "cache_control": {"type": "ephemeral"}}
                ]}]
            }),
            true,
        )
        .unwrap_err();
        assert!(cache.message.contains("cache_control"), "{}", cache.message);
        let budget = parse_messages(
            &json!({
                "model": "m", "max_tokens": 1,
                "messages": [{"role": "user", "content": "x"}],
                "thinking": {"type": "enabled", "budget_tokens": 128}
            }),
            true,
        )
        .unwrap_err();
        assert!(
            budget.message.contains("budget_tokens"),
            "{}",
            budget.message
        );
    }

    #[test]
    fn messages_output_config_format_routes_to_the_grammar_lane() {
        let schema = json!({
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"]
        });
        let request = parse_messages(
            &json!({
                "model": "m", "max_tokens": 4,
                "messages": [{"role": "user", "content": "x"}],
                "output_config": {
                    "format": {"type": "json_schema", "schema": schema},
                    "effort": "high"
                }
            }),
            true,
        )
        .expect("output_config is an Anthropic Messages control");
        let expected = json!({
            "type": "json_schema",
            "json_schema": {"schema": schema},
        });
        assert_eq!(request.output_format.as_ref(), Some(&expected));
        // The canonical chat body carries the mapped control; `effort` is
        // advisory metadata and is not forwarded.
        let body = messages_chat_body(request);
        assert_eq!(body["response_format"], expected);
        assert!(body.get("effort").is_none());
        assert!(body["output_config"].is_null());

        let json_object = parse_messages(
            &json!({
                "model": "m", "max_tokens": 4,
                "messages": [{"role": "user", "content": "x"}],
                "output_config": {"format": {"type": "json_object"}}
            }),
            true,
        )
        .expect("json_object output");
        assert_eq!(
            json_object.output_format,
            Some(json!({"type": "json_object"}))
        );
        let text = parse_messages(
            &json!({
                "model": "m", "max_tokens": 4,
                "messages": [{"role": "user", "content": "x"}],
                "output_config": {"format": {"type": "text"}}
            }),
            true,
        )
        .expect("text output");
        assert_eq!(text.output_format, None);

        for (config, expected) in [
            (
                json!({"format": {"type": "regex"}}),
                "output_config.format type",
            ),
            (
                json!({"format": {"type": "json_schema"}}),
                "requires a schema",
            ),
            (
                json!({"format": {"type": "json_schema", "schema": []}}),
                "schema must be an object",
            ),
            (json!({"format": {"schema": schema}}), "requires a type"),
            (json!({"format": "json"}), "must be an object"),
            (json!({"effort": 3}), "must be a string"),
            (json!({"unknown": true}), "output_config.unknown"),
        ] {
            let error = parse_messages(
                &json!({
                    "model": "m", "max_tokens": 4,
                    "messages": [{"role": "user", "content": "x"}],
                    "output_config": config,
                }),
                true,
            )
            .unwrap_err();
            assert!(
                error.message.contains(expected),
                "{} must contain {expected}",
                error.message
            );
            assert_eq!(error.status, 400);
        }
    }

    #[test]
    fn messages_assistant_prefill_is_refused_before_generation() {
        for count in [true, false] {
            let error = parse_messages(
                &json!({
                    "model": "m", "max_tokens": 4,
                    "messages": [
                        {"role": "user", "content": "Hello"},
                        {"role": "assistant", "content": "The answer is"}
                    ]
                }),
                count,
            )
            .unwrap_err();
            assert_eq!(error.status, 400);
            assert!(
                error.message.contains("assistant-prefill"),
                "{}",
                error.message
            );
            assert!(error.message.contains("whole turns"), "{}", error.message);
        }
    }

    /// A deferred `message_start` reports the count the run adopted, not the
    /// count admission froze at construction. This is the refused-restore case:
    /// the restore's completion row is refused, the request re-plans as a full
    /// prefill, and the run writes 0 through the shared handle before the first
    /// delta emits the start frame.
    #[test]
    fn a_deferred_message_start_reports_the_effective_cached_count() {
        let mut stream = MessagesStream::new("msg-1", "m", 5, 120);
        let cached = stream.cached_tokens_handle();
        cached.store(0, std::sync::atomic::Ordering::Relaxed);
        let frames = stream.delta("hi");
        assert_eq!(
            frames[0].event.as_deref(),
            Some("message_start"),
            "the first delta opens the message"
        );
        assert_eq!(
            frames[0].data["message"]["usage"]["cache_read_input_tokens"], 0,
            "a refused restore caches nothing"
        );
        assert_eq!(frames[0].data["message"]["usage"]["input_tokens"], 5);
        // Exactly one start frame: the terminal frames do not repeat it.
        let tail = stream.finish("end_turn", None, &messages_usage(5, 1, 0));
        assert!(tail
            .iter()
            .all(|frame| frame.event.as_deref() != Some("message_start")));

        // A zero-token stream still starts before its empty block.
        let mut empty = MessagesStream::new("msg-2", "m", 5, 0);
        let frames = empty.finish("end_turn", None, &messages_usage(5, 0, 0));
        assert_eq!(frames[0].event.as_deref(), Some("message_start"));
        assert_eq!(frames[1].event.as_deref(), Some("content_block_start"));
    }

    #[test]
    fn messages_response_and_stream_are_anthropic_shaped() {
        let usage = messages_usage(5, 2, 2);
        assert_eq!(
            usage,
            json!({
                "input_tokens": 3,
                "output_tokens": 2,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 2,
            })
        );
        let reply = messages_response("msg-1", "m", "hi", "end_turn", None, &usage);
        assert_eq!(reply["type"], "message");
        assert_eq!(reply["role"], "assistant");
        assert_eq!(reply["content"][0], json!({"type": "text", "text": "hi"}));
        assert_eq!(reply["stop_reason"], "end_turn");
        assert_eq!(reply["stop_sequence"], Value::Null);
        assert_eq!(reply["usage"], usage);
        assert_eq!(count_tokens_response(9), json!({"input_tokens": 9}));

        let mut stream = MessagesStream::new("msg-1", "m", 5, 2);
        let start = stream.start();
        assert_eq!(start.len(), 1);
        assert_eq!(start[0].event.as_deref(), Some("message_start"));
        assert_eq!(start[0].data["type"], "message_start");
        assert_eq!(
            start[0].data["message"]["usage"],
            json!({
                "input_tokens": 3,
                "output_tokens": 0,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 2,
            })
        );
        let frames = stream.delta("he");
        assert_eq!(frames[0].event.as_deref(), Some("content_block_start"));
        assert_eq!(frames[1].event.as_deref(), Some("content_block_delta"));
        assert_eq!(
            frames[1].data["delta"],
            json!({"type": "text_delta", "text": "he"})
        );
        let finish_usage = messages_usage(5, 2, 2);
        let finish = stream.finish("stop_sequence", Some("STOP"), &finish_usage);
        let names: Vec<_> = finish
            .iter()
            .filter_map(|frame| frame.event.as_deref())
            .collect();
        assert_eq!(
            names,
            vec!["content_block_stop", "message_delta", "message_stop"]
        );
        assert_eq!(finish[1].data["delta"]["stop_reason"], "stop_sequence");
        assert_eq!(finish[1].data["delta"]["stop_sequence"], "STOP");
        assert_eq!(finish[1].data["usage"], finish_usage);
        assert!(
            finish.iter().all(|frame| !frame.done),
            "Anthropic has no [DONE]"
        );
    }

    #[test]
    fn messages_stream_and_buffered_direct_wire_match_dom_byte_for_byte() {
        let render_frames = |frames: &[SseFrame]| -> Vec<u8> {
            let mut buf = Vec::new();
            for frame in frames {
                frame.render_into(&mut buf);
            }
            buf
        };

        // 1. Streaming with deferred cached-token demotion, escaped characters,
        //    and explicit stop_sequence.
        let mut dom = MessagesStream::new("msg_\"1\"\n", "org/model\\v2", 120, 64);
        let mut wire = MessagesStream::new("msg_\"1\"\n", "org/model\\v2", 120, 64);
        dom.cached_tokens_handle()
            .store(0, std::sync::atomic::Ordering::Relaxed);
        wire.cached_tokens_handle()
            .store(0, std::sync::atomic::Ordering::Relaxed);
        let mut dom_bytes = Vec::new();
        let mut wire_bytes = Vec::new();
        for piece in ["", "Hello \"world\"\n", "\t🦀", "done"] {
            dom_bytes.extend_from_slice(&render_frames(&dom.delta(piece)));
            wire.write_delta_into(piece, &mut wire_bytes);
        }
        let finish_usage = messages_usage(120, 17, 0);
        dom_bytes.extend_from_slice(&render_frames(&dom.finish(
            "stop_sequence",
            Some("\n\"END"),
            &finish_usage,
        )));
        wire.write_finish_into("stop_sequence", Some("\n\"END"), 120, 17, 0, &mut wire_bytes);
        assert_eq!(
            String::from_utf8(wire_bytes).unwrap(),
            String::from_utf8(dom_bytes).unwrap()
        );

        // 2. Zero-token stream (no deltas before finish).
        let mut dom = MessagesStream::new("msg-empty", "m", 50, 80);
        let mut wire = MessagesStream::new("msg-empty", "m", 50, 80);
        let finish_usage = messages_usage(50, 0, 80);
        let dom_bytes = render_frames(&dom.finish("end_turn", None, &finish_usage));
        let mut wire_bytes = Vec::new();
        wire.write_finish_into("end_turn", None, 50, 0, 80, &mut wire_bytes);
        assert_eq!(
            String::from_utf8(wire_bytes).unwrap(),
            String::from_utf8(dom_bytes).unwrap()
        );

        // 3. Buffered response byte-for-byte parity.
        for stop_seq in [None, Some("STOP\"\\n")] {
            let usage = messages_usage(300, 42, 128);
            let dom = messages_response(
                "msg_buf\"1",
                "org/m",
                "Line 1\n\"Line 2\"\t🦀",
                if stop_seq.is_some() {
                    "stop_sequence"
                } else {
                    "end_turn"
                },
                stop_seq,
                &usage,
            );
            let want = serde_json::to_vec(&dom).unwrap();
            let mut got = Vec::new();
            write_messages_response_into(
                &mut got,
                "msg_buf\"1",
                "org/m",
                "Line 1\n\"Line 2\"\t🦀",
                if stop_seq.is_some() {
                    "stop_sequence"
                } else {
                    "end_turn"
                },
                stop_seq,
                300,
                42,
                128,
            );
            assert_eq!(
                String::from_utf8(got).unwrap(),
                String::from_utf8(want).unwrap()
            );
        }
    }

    #[test]
    fn parse_messages_to_chat_body_matches_reference_on_valid_and_refusal_cases() {
        let reference = |body: &Value, req_max: bool, ds: bool| -> Result<(String, Vec<String>), ProtocolError> {
            let req = parse_messages_with_surface(body, req_max, ds)?;
            if messages_has_image(&req) {
                return Err(ProtocolError::bad_request(
                    "image content is not supported on /v1/messages; use /v1/chat/completions",
                ));
            }
            let stops = req.stop_sequences.clone();
            let chat = messages_chat_body(req);
            Ok((serde_json::to_string(&chat).unwrap(), stops))
        };

        let cases = [
            (
                json!({
                    "model": "m",
                    "system": "Be concise.",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
                        {"role": "user", "content": []}
                    ],
                    "max_tokens": 64,
                    "stream": true,
                    "temperature": 0,
                    "top_p": 0.9,
                    "top_k": -1,
                    "stop_sequences": ["END", "STOP"],
                    "thinking": {"type": "enabled"},
                    "output_config": {"effort": "high", "format": {"type": "json_schema", "schema": {"type": "object"}}},
                    "audio": false,
                    "seed": null
                }),
                true,
                false,
            ),
            (
                json!({
                    "model": "deepseek",
                    "system": [{"type": "text", "text": "s1"}, {"type": "text", "text": "s2"}],
                    "messages": [
                        {"role": "latest_reminder", "content": "note"},
                        {"role": "user", "content": "hello"}
                    ],
                    "tools": [{"type": "deepseek_web_search"}, {"type": "deepseek_read_url"}],
                    "thinking": false
                }),
                true,
                true,
            ),
            // Multi-error & refusal precedence cases.
            (json!("not-an-object"), true, false),
            (
                json!({
                    "model": "m",
                    "messages": [{"role": "user", "content": [{"type": "image"}]}],
                    "max_tokens": 0
                }),
                true,
                false,
            ),
            (
                json!({
                    "model": "m",
                    "messages": [{"role": "user", "content": [{"type": "image"}]}],
                    "max_tokens": 16
                }),
                true,
                false,
            ),
            (
                json!({
                    "model": "m",
                    "messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}],
                    "max_tokens": 16,
                    "seed": 42
                }),
                true,
                false,
            ),
            (
                json!({
                    "model": "m",
                    "system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}],
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 16
                }),
                true,
                false,
            ),
            (
                json!({
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 16,
                    "seed": 7
                }),
                true,
                false,
            ),
            (
                json!({
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 16,
                    "audio": true
                }),
                true,
                false,
            ),
            (
                json!({
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 16,
                    "context_management": {"edits": []}
                }),
                true,
                false,
            ),
            (
                json!({
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [{"type": "deepseek_web_search"}],
                    "max_tokens": 16
                }),
                true,
                false,
            ),
        ];

        for (idx, (body, req_max, ds)) in cases.iter().enumerate() {
            let want = reference(body, *req_max, *ds);
            let got = parse_messages_to_chat_body(body, *req_max, *ds)
                .map(|(v, stops)| (serde_json::to_string(&v).unwrap(), stops));
            assert_eq!(got, want, "case {idx}: body={body}");
        }
    }
