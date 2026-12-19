//! Ollama discovery, generation and `/v1/models` tests.
use super::*;

    fn discovery() -> OllamaDiscovery {
        OllamaDiscovery {
            model_id: "org/checkpoint".into(),
            context_length: 8192,
            vocab_size: 1024,
            vision: true,
            audio: false,
            tools: false,
            thinking: true,
            identity: b"identity".to_vec(),
        }
    }

    #[test]
    fn ollama_tags_advertise_the_documented_fields() {
        let tags = discovery().tags();
        let model = &tags["models"][0];
        assert_eq!(model["name"], "org/checkpoint");
        assert_eq!(model["model"], "org/checkpoint");
        assert_eq!(model["modified_at"], "0001-01-01T00:00:00Z");
        assert_eq!(model["size"], 0);
        assert_eq!(model["digest"].as_str().unwrap().len(), 64);
        assert_eq!(model["details"]["format"], "flare");
        assert_eq!(model["details"]["family"], "");
        assert_eq!(model["details"]["families"], json!([]));
        assert_eq!(model["details"]["parameter_size"], "");
        assert_eq!(model["details"]["quantization_level"], "");
        assert_eq!(model["details"]["parent_model"], "");
    }

    #[test]
    fn ollama_digest_is_stable_and_tracks_advertised_metadata() {
        let first = discovery();
        assert_eq!(first.digest(), first.digest());
        assert_eq!(first.digest(), discovery().digest());
        let mut changed = discovery();
        changed.vocab_size += 1;
        assert_ne!(first.digest(), changed.digest());
    }

    #[test]
    fn ollama_show_resolves_the_served_id_and_returns_exact_errors() {
        let discovery = discovery();
        let (status, info) = discovery.show(&json!({"model": "org/checkpoint"}));
        assert_eq!(status, 200);
        assert_eq!(info["details"]["format"], "flare");
        assert_eq!(
            info["capabilities"],
            json!(["completion", "vision", "thinking"])
        );
        assert_eq!(info["model_info"]["general.name"], "org/checkpoint");
        assert_eq!(info["model_info"]["flare.context_length"], 8192);
        assert_eq!(info["model_info"]["flare.vocab_size"], 1024);

        for (body, status, message) in [
            (json!({}), 400, "missing field `model`"),
            (json!({"model": ""}), 400, "model is required"),
            (json!({"model": 7}), 400, "model must be a string"),
            (
                json!({"model": "org/checkpoint", "verbose": 1}),
                400,
                "verbose must be boolean",
            ),
            (
                json!({"model": "org/checkpoint", "extra": true}),
                400,
                "unknown field `extra`",
            ),
            (
                json!({"model": "missing"}),
                404,
                "model 'missing' not found",
            ),
        ] {
            let (actual_status, error) = discovery.show(&body);
            assert_eq!(actual_status, status, "{body}");
            assert_eq!(error, json!({"error": message}), "{body}");
        }
        // `verbose` is accepted and changes nothing.
        assert_eq!(
            discovery.show(&json!({"model": "org/checkpoint", "verbose": true})),
            discovery.show(&json!({"model": "org/checkpoint"}))
        );
    }

    /// `/api/show` advertises the audio capability only when the discovery
    /// value was built from a declared, servable audio surface.
    #[test]
    fn ollama_show_advertises_audio_only_when_the_surface_is_declared() {
        let mut audio = discovery();
        audio.audio = true;
        let (status, body) = audio.show(&json!({"model": "org/checkpoint"}));
        assert_eq!(status, 200);
        assert_eq!(
            body["capabilities"],
            json!(["completion", "vision", "audio", "thinking"])
        );

        let text_only = discovery();
        let (status, body) = text_only.show(&json!({"model": "org/checkpoint"}));
        assert_eq!(status, 200);
        assert_eq!(
            body["capabilities"],
            json!(["completion", "vision", "thinking"]),
            "a package without audio keeps its exact prior list"
        );
    }

    /// The audio-vision `/api/show` fixture is the exact body, not just a
    /// contains-check: capability order and every advertised field are pinned.
    #[test]
    fn ollama_show_audio_shape_matches_the_fixture() {
        let discovery = OllamaDiscovery {
            model_id: "org/checkpoint".into(),
            context_length: 131_072,
            vocab_size: 151_936,
            vision: true,
            audio: true,
            tools: false,
            thinking: false,
            identity: b"identity".to_vec(),
        };
        let (status, body) = discovery.show(&json!({"model": "org/checkpoint"}));
        assert_eq!(status, 200);
        let expected: Value = serde_json::from_str(include_str!(
            "../../../../../fixtures/api-compat/responses/ollama.show.audio.json"
        ))
        .expect("audio show fixture JSON");
        assert_eq!(body, expected);
    }
    fn parse_generate(body: Value) -> Result<OllamaGeneration, ProtocolError> {
        OllamaGeneration::parse(&body, OllamaGenerationRoute::Generate, UNIX_EPOCH)
    }

    fn parse_chat(body: Value) -> Result<OllamaGeneration, ProtocolError> {
        OllamaGeneration::parse(&body, OllamaGenerationRoute::Chat, UNIX_EPOCH)
    }
    #[test]
    fn ollama_generation_route_paths_map_to_ollama() {
        assert_eq!(
            WireProtocol::from_path("/api/generate"),
            WireProtocol::Ollama
        );
        assert_eq!(WireProtocol::from_path("/api/chat"), WireProtocol::Ollama);
        assert_eq!(WireProtocol::from_path("/api/tags"), WireProtocol::Ollama);
        assert_eq!(WireProtocol::from_path("/api/show"), WireProtocol::Ollama);
        assert_eq!(
            WireProtocol::from_path("/v1/messages"),
            WireProtocol::Messages
        );

        let generate = parse_generate(json!({"model": "m", "prompt": "hi"})).unwrap();
        assert_eq!(generate.chat_input_path(), "/api/generate");
        assert_eq!(generate.wire_path(), "/api/generate");
        let chat = parse_chat(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .unwrap();
        assert_eq!(chat.chat_input_path(), "/api/chat");
        assert_eq!(chat.wire_path(), "/api/chat");
    }

    #[test]
    fn ollama_nonstream_response_shapes_are_exact() {
        let timing = OllamaTiming {
            total_duration_ns: 123,
            load_duration_ns: 0,
            prompt_eval_count: 7,
            prompt_eval_cached_count: 0,
            prompt_eval_duration_ns: 12,
            eval_count: 3,
            eval_duration_ns: 34,
        };
        assert_eq!(
            ollama_generate_response(
                "org/checkpoint",
                "2026-10-28T12:34:56.123456789Z",
                "Hello",
                "stop",
                &timing,
            ),
            json!({
                "model": "org/checkpoint",
                "created_at": "2026-10-28T12:34:56.123456789Z",
                "response": "Hello",
                "done": true,
                "done_reason": "stop",
                "total_duration": 123,
                "load_duration": 0,
                "prompt_eval_count": 7,
                "prompt_eval_cached_count": 0,
                "prompt_eval_duration": 12,
                "eval_count": 3,
                "eval_duration": 34,
            })
        );
        assert_eq!(
            ollama_chat_response(
                "org/checkpoint",
                "2026-10-28T12:34:56.123456789Z",
                "Hello",
                "length",
                &timing,
            ),
            json!({
                "model": "org/checkpoint",
                "created_at": "2026-10-28T12:34:56.123456789Z",
                "message": {"role": "assistant", "content": "Hello"},
                "done": true,
                "done_reason": "length",
                "total_duration": 123,
                "load_duration": 0,
                "prompt_eval_count": 7,
                "prompt_eval_cached_count": 0,
                "prompt_eval_duration": 12,
                "eval_count": 3,
                "eval_duration": 34,
            })
        );
    }

    #[test]
    fn ollama_stream_chunk_and_done_shapes_are_exact() {
        let timing = OllamaTiming {
            total_duration_ns: 111,
            load_duration_ns: 0,
            prompt_eval_count: 7,
            prompt_eval_cached_count: 2,
            prompt_eval_duration_ns: 13,
            eval_count: 3,
            eval_duration_ns: 17,
        };
        let created_at = "2026-10-28T12:34:56.123456789Z";
        assert_eq!(
            ollama_generate_chunk("org/checkpoint", created_at, "Hel"),
            json!({
                "model": "org/checkpoint",
                "created_at": created_at,
                "response": "Hel",
                "done": false,
            })
        );
        assert_eq!(
            ollama_chat_chunk("org/checkpoint", created_at, "Hel"),
            json!({
                "model": "org/checkpoint",
                "created_at": created_at,
                "message": {"role": "assistant", "content": "Hel"},
                "done": false,
            })
        );
        assert_eq!(
            ollama_generate_done("org/checkpoint", created_at, "stop", &timing),
            json!({
                "model": "org/checkpoint",
                "created_at": created_at,
                "response": "",
                "done": true,
                "done_reason": "stop",
                "total_duration": 111,
                "load_duration": 0,
                "prompt_eval_count": 7,
                "prompt_eval_cached_count": 2,
                "prompt_eval_duration": 13,
                "eval_count": 3,
                "eval_duration": 17,
            })
        );
        assert_eq!(
            ollama_chat_done("org/checkpoint", created_at, "length", &timing),
            json!({
                "model": "org/checkpoint",
                "created_at": created_at,
                "message": {"role": "assistant", "content": ""},
                "done": true,
                "done_reason": "length",
                "total_duration": 111,
                "load_duration": 0,
                "prompt_eval_count": 7,
                "prompt_eval_cached_count": 2,
                "prompt_eval_duration": 13,
                "eval_count": 3,
                "eval_duration": 17,
            })
        );

        // Direct zero-DOM wire writers must match `Value::to_string()` byte-for-byte
        // including exact `preserve_order` key order and JSON escaping.
        let escaped_model = "org/\"model\"\\v1";
        let escaped_text = "line1\n\"quoted\"\\slash\t\x07🦀";
        assert_eq!(
            ollama_generate_response_json(escaped_model, created_at, escaped_text, "stop", &timing),
            ollama_generate_response(escaped_model, created_at, escaped_text, "stop", &timing)
                .to_string()
        );
        assert_eq!(
            ollama_chat_response_json(escaped_model, created_at, escaped_text, "length", &timing),
            ollama_chat_response(escaped_model, created_at, escaped_text, "length", &timing)
                .to_string()
        );
        let mut buf = Vec::new();
        write_ollama_generate_done_into(&mut buf, escaped_model, created_at, "stop", &timing);
        let mut want = ollama_generate_done(escaped_model, created_at, "stop", &timing)
            .to_string()
            .into_bytes();
        want.push(b'\n');
        assert_eq!(buf, want);

        buf.clear();
        write_ollama_chat_done_into(&mut buf, escaped_model, created_at, "length", &timing);
        let mut want = ollama_chat_done(escaped_model, created_at, "length", &timing)
            .to_string()
            .into_bytes();
        want.push(b'\n');
        assert_eq!(buf, want);
    }

    #[test]
    fn ollama_created_at_formats_utc_nanoseconds() {
        assert_eq!(
            ollama_created_at(UNIX_EPOCH),
            "1970-01-01T00:00:00.000000000Z"
        );
        assert_eq!(
            ollama_created_at(UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000)),
            "2023-11-14T22:13:20.000000000Z"
        );
        assert_eq!(
            ollama_created_at(UNIX_EPOCH + std::time::Duration::new(1_700_000_000, 123_456_789)),
            "2023-11-14T22:13:20.123456789Z"
        );
        assert_eq!(
            ollama_created_at(UNIX_EPOCH + std::time::Duration::from_secs(86_400)),
            "1970-01-02T00:00:00.000000000Z"
        );
        assert_eq!(
            ollama_created_at(UNIX_EPOCH + std::time::Duration::from_secs(951_782_400)),
            "2000-02-29T00:00:00.000000000Z"
        );
        assert_eq!(
            ollama_created_at(UNIX_EPOCH - std::time::Duration::from_nanos(1)),
            "1969-12-31T23:59:59.999999999Z"
        );
    }

    #[test]
    fn ollama_parse_defaults_stream_and_validates_model() {
        let request = parse_generate(json!({"model": "m", "prompt": "hi"})).unwrap();
        assert_eq!(request.route, OllamaGenerationRoute::Generate);
        assert_eq!(request.model, "m");
        assert!(request.stream);
        assert_eq!(request.created_at, "1970-01-01T00:00:00.000000000Z");
        assert_eq!(request.body, json!({"prompt": "hi", "stream": true}));

        assert_eq!(
            parse_generate(json!({"prompt": "hi"})).unwrap_err().message,
            "missing field `model`"
        );
        assert_eq!(
            parse_generate(json!({"model": "", "prompt": "hi"}))
                .unwrap_err()
                .message,
            "model is required"
        );
        assert_eq!(
            parse_generate(json!({"model": 5, "prompt": "hi"}))
                .unwrap_err()
                .message,
            "model must be a string"
        );
        assert_eq!(
            parse_generate(json!({"model": "m", "prompt": "hi", "stream": "false"}))
                .unwrap_err()
                .message,
            "stream must be a boolean"
        );
        assert!(
            !parse_generate(json!({"model": "m", "prompt": "hi", "stream": false}))
                .unwrap()
                .stream
        );
    }

    #[test]
    fn ollama_parse_rejects_unknown_generate_fields() {
        assert_eq!(
            parse_generate(json!({"model": "m", "prompt": "hi", "bogus": 1}))
                .unwrap_err()
                .message,
            "unknown field `bogus`"
        );
        assert_eq!(
            parse_chat(json!({"model": "m", "messages": [], "prompt": "hi"}))
                .unwrap_err()
                .message,
            "unknown field `prompt`"
        );
    }

    #[test]
    fn ollama_options_map_supported_controls() {
        let request = parse_generate(json!({
            "model": "m",
            "prompt": "hi",
            "stream": false,
            "options": {
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 40,
                "min_p": 0.05,
                "repeat_penalty": 1.1,
                "num_predict": 64,
                "stop": "END",
            },
        }))
        .unwrap();
        assert!(!request.stream);
        assert_eq!(
            request.body,
            json!({
                "prompt": "hi",
                "stream": false,
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 40,
                "min_p": 0.05,
                "repetition_penalty": 1.1,
                "max_tokens": 64,
                "stop": ["END"],
            })
        );

        let request = parse_generate(json!({
            "model": "m",
            "prompt": "hi",
            "options": {"stop": ["a", "b"], "top_k": 0},
        }))
        .unwrap();
        assert_eq!(request.body["stop"], json!(["a", "b"]));
        assert_eq!(request.body["top_k"], json!(0));

        // Ollama clients commonly write integral floats as JSON integers.
        // The canonical body must carry a JSON float so the shared type gate
        // accepts it (regression: `temperature: 0` was a 400).
        let request = parse_generate(json!({
            "model": "m",
            "prompt": "hi",
            "options": {
                "temperature": 0,
                "top_p": 1,
                "min_p": 0,
                "repeat_penalty": 1,
            },
        }))
        .unwrap();
        for key in ["temperature", "top_p", "min_p", "repetition_penalty"] {
            assert!(
                request.body[key].is_f64(),
                "{key} must be emitted as a float: {:?}",
                request.body[key]
            );
        }
        assert_eq!(request.body["temperature"].as_f64(), Some(0.0));
        assert_eq!(request.body["top_p"].as_f64(), Some(1.0));
    }

    #[test]
    fn ollama_options_reject_refused_unknown_and_malformed() {
        let cases = [
            (
                json!({"model": "m", "prompt": "hi", "options": "hot"}),
                "options must be an object",
            ),
            (
                json!({"model": "m", "prompt": "hi", "options": {"temperature": "hot"}}),
                "temperature must be a finite number",
            ),
            (
                json!({"model": "m", "prompt": "hi", "options": {"num_predict": 0}}),
                "num_predict must be a positive integer",
            ),
            (
                json!({"model": "m", "prompt": "hi", "options": {"num_predict": u64::MAX}}),
                "num_predict must be a positive integer",
            ),
            (
                json!({"model": "m", "prompt": "hi", "options": {"stop": [1]}}),
                "stop must be a string or an array of strings",
            ),
            (
                json!({"model": "m", "prompt": "hi", "options": {"mirostat": 1}}),
                "mirostat is not supported",
            ),
            (
                json!({"model": "m", "prompt": "hi", "options": {"num_ctx": 2048}}),
                "num_ctx is not supported",
            ),
            (
                json!({"model": "m", "prompt": "hi", "options": {"banana": true}}),
                "unknown option `banana`",
            ),
        ];
        for (body, message) in cases {
            assert_eq!(parse_generate(body).unwrap_err().message, message);
        }
        // `top_k` is any JSON integer; the one resolver clamps it into the
        // package range. `-1` is the keep-all sentinel, and `seed` is honoured.
        for top_k in [-1i64, 2_147_483_648, 4_294_967_295] {
            let parsed = parse_generate(json!({
                "model": "m", "prompt": "hi", "options": {"top_k": top_k},
            }))
            .expect("any integer top_k");
            assert_eq!(parsed.body["top_k"], json!(top_k));
        }
        let seeded = parse_generate(json!({
            "model": "m", "prompt": "hi", "options": {"seed": 7},
        }))
        .expect("seed is honoured");
        assert_eq!(seeded.body["seed"], json!(7));
    }

    #[test]
    fn ollama_generate_requires_prompt_and_refuses_fields() {
        assert_eq!(
            parse_generate(json!({"model": "m"})).unwrap_err().message,
            "missing field `prompt`"
        );
        assert_eq!(
            parse_generate(json!({"model": "m", "prompt": ""}))
                .unwrap_err()
                .message,
            "prompt must be a nonempty string"
        );
        assert_eq!(
            parse_generate(json!({"model": "m", "prompt": 5}))
                .unwrap_err()
                .message,
            "prompt must be a string"
        );
        for (key, value) in [
            ("system", json!("be brief")),
            ("images", json!([])),
            ("logprobs", json!(true)),
            ("top_logprobs", json!(2)),
            ("suffix", json!("after")),
            ("template", json!("custom")),
            ("keep_alive", json!(0)),
            ("think", json!(true)),
        ] {
            let mut body = json!({"model": "m", "prompt": "hi"});
            body[key] = value;
            assert_eq!(
                parse_generate(body).unwrap_err().message,
                format!("{key} is not supported")
            );
        }

        for (key, value) in [
            ("logprobs", json!(true)),
            ("top_logprobs", json!(2)),
            ("keep_alive", json!(0)),
        ] {
            let mut body = json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
            });
            body[key] = value;
            assert_eq!(
                parse_chat(body).unwrap_err().message,
                format!("{key} is not supported")
            );
        }
    }

    #[test]
    fn ollama_tools_are_neutral_only_when_empty() {
        // ollama-python 0.6.3 sends `tools: []` on every chat call by default.
        // Absent, `null` and `[]` promise nothing and must not reach the
        // canonical body on either route.
        for tools in [None, Some(Value::Null), Some(json!([]))] {
            let mut chat_body =
                json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
            let mut generate_body = json!({"model": "m", "prompt": "hi"});
            if let Some(tools) = &tools {
                chat_body["tools"] = tools.clone();
                generate_body["tools"] = tools.clone();
            }
            let chat = parse_chat(chat_body).unwrap();
            assert_eq!(
                chat.body,
                json!({
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": true,
                }),
                "tools {tools:?} must leave the chat body untouched"
            );
            let generate = parse_generate(generate_body).unwrap();
            assert_eq!(
                generate.body,
                json!({"prompt": "hi", "stream": true}),
                "tools {tools:?} must leave the generate body untouched"
            );
        }

        // A nonempty array stays the existing capability refusal on both routes.
        let declared = json!([{"type": "function", "function": {"name": "f"}}]);
        assert_eq!(
            parse_chat(json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": declared.clone(),
            }))
            .unwrap_err()
            .message,
            "tools is not supported"
        );
        assert_eq!(
            parse_generate(json!({"model": "m", "prompt": "hi", "tools": declared}))
                .unwrap_err()
                .message,
            "tools is not supported"
        );

        // Any other top-level type is a shape error, not a capability refusal.
        for tools in [json!("x"), json!({}), json!(1)] {
            assert_eq!(
                parse_chat(json!({
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": tools.clone(),
                }))
                .unwrap_err()
                .message,
                "tools must be an array",
                "chat tools {tools} must be typed"
            );
            assert_eq!(
                parse_generate(json!({"model": "m", "prompt": "hi", "tools": tools.clone()}))
                    .unwrap_err()
                    .message,
                "tools must be an array",
                "generate tools {tools} must be typed"
            );
        }

        // Per-message tool plumbing is unaffected by the top-level neutrality.
        assert_eq!(
            parse_chat(json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi", "tool_calls": []}],
            }))
            .unwrap_err()
            .message,
            "message tool_calls are not supported on /api/chat"
        );
        assert_eq!(
            parse_chat(json!({
                "model": "m",
                "messages": [{"role": "tool", "content": "hi"}],
            }))
            .unwrap_err()
            .message,
            "tool messages are not supported: this runtime does not execute tools"
        );
    }

    #[test]
    fn ollama_chat_parses_messages_and_think() {
        let request = parse_chat(json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hi"},
            ],
        }))
        .unwrap();
        assert!(request.stream);
        assert_eq!(
            request.body,
            json!({
                "messages": [
                    {"role": "system", "content": "be brief"},
                    {"role": "user", "content": "hi"},
                ],
                "stream": true,
            })
        );

        for (think, expected) in [(json!(false), Some(false)), (json!(null), None)] {
            let request = parse_chat(json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "think": think,
            }))
            .unwrap();
            assert_eq!(
                request.body.get("thinking").and_then(Value::as_bool),
                expected
            );
        }
    }

    #[test]
    fn ollama_chat_rejects_bad_messages() {
        assert_eq!(
            parse_chat(json!({"model": "m"})).unwrap_err().message,
            "messages must be a nonempty array"
        );
        assert_eq!(
            parse_chat(json!({"model": "m", "messages": []}))
                .unwrap_err()
                .message,
            "messages must be a nonempty array"
        );
        assert_eq!(
            parse_chat(json!({"model": "m", "messages": ["hi"]}))
                .unwrap_err()
                .message,
            "each message must be an object"
        );
        assert_eq!(
            parse_chat(json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi", "name": "x"}],
            }))
            .unwrap_err()
            .message,
            "unknown message field `name`"
        );
        assert_eq!(
            parse_chat(json!({
                "model": "m",
                "messages": [{"role": "tool", "content": "result"}],
            }))
            .unwrap_err()
            .message,
            "tool messages are not supported: this runtime does not execute tools"
        );
        assert_eq!(
            parse_chat(json!({
                "model": "m",
                "messages": [{"role": "robot", "content": "hi"}],
            }))
            .unwrap_err()
            .message,
            "message role must be system, user, assistant, or tool"
        );
        assert_eq!(
            parse_chat(json!({
                "model": "m",
                "messages": [{"role": "user"}],
            }))
            .unwrap_err()
            .message,
            "message content must be a string"
        );
        assert_eq!(
            parse_chat(json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi", "images": ["aGk="]}],
            }))
            .unwrap_err()
            .message,
            "message images are not supported on /api/chat"
        );
        assert_eq!(
            parse_chat(json!({
                "model": "m",
                "messages": [{"role": "assistant", "content": "", "tool_calls": []}],
            }))
            .unwrap_err()
            .message,
            "message tool_calls are not supported on /api/chat"
        );
    }

    #[test]
    fn ollama_chat_rejects_prefill_and_think_true() {
        assert_eq!(
            parse_chat(json!({
                "model": "m",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "pre"},
                ],
            }))
            .unwrap_err()
            .message,
            "assistant prefill is not supported on /api/chat"
        );
        assert_eq!(
            parse_chat(json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "think": true,
            }))
            .unwrap_err()
            .message,
            "think is not supported: this runtime does not return a thinking field"
        );
        assert_eq!(
            parse_chat(json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "think": "true",
            }))
            .unwrap_err()
            .message,
            "think must be a boolean or null"
        );
    }

    #[test]
    fn ollama_format_maps_json_and_schema() {
        let request = parse_generate(json!({
            "model": "m",
            "prompt": "hi",
            "format": "json",
        }))
        .unwrap();
        assert_eq!(
            request.body["response_format"],
            json!({"type": "json_object"})
        );

        let schema = json!({
            "type": "object",
            "properties": {"name": {"type": "string"}},
        });
        let request = parse_chat(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "format": schema,
        }))
        .unwrap();
        assert_eq!(
            request.body["response_format"],
            json!({
                "type": "json_schema",
                "json_schema": {"name": "ollama", "schema": schema},
            })
        );

        assert_eq!(
            parse_generate(json!({"model": "m", "prompt": "hi", "format": "yaml"}))
                .unwrap_err()
                .message,
            "format must be \"json\" or a JSON schema object, got \"yaml\""
        );
    }

    #[test]
    fn ollama_error_line_escapes_and_terminates() {
        let line = ollama_error_line("model \"x\"\nnot found");
        assert_eq!(line, "{\"error\":\"model \\\"x\\\"\\nnot found\"}\n");
        assert!(line.ends_with('\n'));
        assert_eq!(
            serde_json::from_str::<Value>(line.trim_end()).unwrap(),
            json!({"error": "model \"x\"\nnot found"})
        );
    }
