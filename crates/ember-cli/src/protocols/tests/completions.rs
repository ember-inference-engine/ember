//! `/v1/completions` tests.
use super::*;

    #[test]
    fn completion_accepts_every_documented_prompt_form() {
        for (prompt, count) in [
            (json!("x"), 1),
            (json!(["x", "y"]), 2),
            (json!([1, 2]), 1),
            (json!([[1, 2], [3]]), 2),
        ] {
            let request = parse_completions(&json!({"prompt": prompt, "n": 3}))
                .unwrap_or_else(|error| panic!("{prompt}: {error}"));
            assert_eq!(request.prompts.len(), count);
            assert_eq!(request.n, 3);
        }
        assert_eq!(
            parse_completions(&json!({"prompt": [1, 3, 2]}))
                .unwrap()
                .prompts,
            vec![CompletionPrompt::Tokens(vec![1, 3, 2])]
        );
    }

    /// `ignore_eos`/`min_tokens` are vLLM-shaped request controls: the parser
    /// must retain them (the serving gate decides whether they are honored) and
    /// must refuse a wrongly typed or negative count instead of reading it as
    /// the neutral default (`docs/186`).
    #[test]
    fn completion_parses_ignore_eos_and_min_tokens() {
        let request = parse_completions(&json!({
            "prompt": "x",
            "ignore_eos": true,
            "min_tokens": 3,
        }))
        .expect("the two controls parse");
        assert!(request.ignore_eos);
        assert_eq!(request.min_tokens, 3);

        let neutral = parse_completions(&json!({"prompt": "x"})).expect("neutral");
        assert!(!neutral.ignore_eos);
        assert_eq!(neutral.min_tokens, 0);

        for body in [
            json!({"prompt": "x", "ignore_eos": "true"}),
            json!({"prompt": "x", "min_tokens": -1}),
            json!({"prompt": "x", "min_tokens": 1.5}),
        ] {
            let error = parse_completions(&body).unwrap_err();
            assert!(
                error.message.contains("ignore_eos") || error.message.contains("min_tokens"),
                "{body}: {error}"
            );
        }
    }

    #[test]
    fn completion_rejects_empty_and_mixed_prompt_batches() {
        for (body, message) in [
            (
                json!({"prompt": []}),
                "prompt must be text or a nonempty prompt/token array",
            ),
            (json!({"prompt": [[]]}), "token prompts cannot be empty"),
            (json!({"prompt": [-1]}), "prompt token IDs must be uint32"),
            (
                json!({"prompt": ["x", [1]]}),
                "prompt batch must contain either only strings or only token arrays",
            ),
            (
                json!({"prompt": [[1], []]}),
                "token prompts cannot be empty",
            ),
            (
                json!({"prompt": [[1], ["x"]]}),
                "prompt batch must contain only text or token arrays",
            ),
        ] {
            let error = parse_completions(&body).unwrap_err();
            assert_eq!(error.message, message, "{body}");
        }
    }

    #[test]
    fn completion_rejects_unsupported_controls_and_bad_counts() {
        assert_eq!(
            parse_completions(&json!({"prompt": "x", "best_of": 2}))
                .unwrap_err()
                .message,
            "best_of must equal n; ranked sampling is not supported"
        );
        assert_eq!(
            parse_completions(&json!({"prompt": "x", "suffix": "tail"}))
                .unwrap_err()
                .message,
            "suffix is not supported"
        );
        assert_eq!(
            parse_completions(&json!({"prompt": "x", "tools": []}))
                .unwrap_err()
                .message,
            "tools is not supported"
        );
        assert_eq!(
            parse_completions(&json!({"prompt": "x", "n": 0}))
                .unwrap_err()
                .message,
            "n must be positive"
        );
        assert_eq!(
            parse_completions(&json!({"prompt": "x", "max_tokens": "8"}))
                .unwrap_err()
                .message,
            "output limit must be a nonnegative integer"
        );
        assert_eq!(
            parse_completions(&json!({"prompt": "x", "best_of": 1}))
                .unwrap()
                .n,
            1
        );
    }

    #[test]
    fn completion_stream_options_and_logprobs_validate_like_flare() {
        let request = parse_completions(&json!({
            "prompt": "x",
            "stream": true,
            "stream_options": {"include_usage": true, "continuous_usage_stats": true},
            "logprobs": 20,
        }))
        .unwrap();
        assert!(request.include_usage);
        assert!(request.continuous_usage_stats);
        assert_eq!(request.logprobs, Some(20));

        let unknown = parse_completions(&json!({
            "prompt": "x",
            "stream_options": {"include_usage": true, "foo": true}
        }))
        .unwrap_err();
        assert!(
            unknown
                .message
                .contains("stream_options.foo is not supported"),
            "{}",
            unknown.message
        );

        // A neutral `logprobs: false` is accepted as no logprobs.
        let neutral = parse_completions(&json!({"prompt": "x", "logprobs": false}))
            .expect("neutral logprobs");
        assert_eq!(neutral.logprobs, None);
        let neutral =
            parse_completions(&json!({"prompt": "x", "echo": true, "prompt_logprobs": false}))
                .expect("neutral prompt_logprobs");
        assert_eq!(neutral.prompt_logprobs, None);
        assert!(
            neutral.prompt_logprobs_present,
            "an explicit false is preserved for echo validation"
        );
        let absent =
            parse_completions(&json!({"prompt": "x", "echo": true})).expect("absent controls");
        assert!(!absent.prompt_logprobs_present);

        // continuous_usage_stats is only effective under include_usage.
        let request = parse_completions(&json!({
            "prompt": "x",
            "stream_options": {"continuous_usage_stats": true},
            "logprobs": 0,
        }))
        .unwrap();
        assert!(!request.include_usage);
        assert!(!request.continuous_usage_stats);
        assert_eq!(request.logprobs, Some(0));

        for (body, message) in [
            (
                json!({"prompt": "x", "stream_options": {"include_usage": "true"}}),
                "stream_options.include_usage must be boolean",
            ),
            (
                json!({"prompt": "x", "stream_options": false}),
                "stream_options must be an object or null",
            ),
            (
                json!({"prompt": "x", "logprobs": 21}),
                "logprobs must be an integer from 0 through 20",
            ),
            (
                json!({"prompt": "x", "logprobs": true}),
                "logprobs must be an integer from 0 through 20",
            ),
            (
                json!({"prompt": "x", "top_logprobs": 2}),
                "completions use integer logprobs",
            ),
            (
                json!({"prompt": "x", "stream": true, "prompt_logprobs": 2}),
                "prompt_logprobs are not available when stream=true; use echo with logprobs",
            ),
        ] {
            assert_eq!(
                parse_completions(&body).unwrap_err().message,
                message,
                "{body}"
            );
        }
    }

    #[test]
    fn api_compat_completions_multi_response_matches_the_builder() {
        let choices = vec![
            CompletionChoice {
                index: 0,
                text: "Hi".into(),
                finish_reason: Some("stop".into()),
                logprobs: Value::Null,
            },
            CompletionChoice {
                index: 1,
                text: "Hi again".into(),
                finish_reason: Some("length".into()),
                logprobs: Value::Null,
            },
            CompletionChoice {
                index: 2,
                text: "Bye".into(),
                finish_reason: Some("length".into()),
                logprobs: Value::Null,
            },
            CompletionChoice {
                index: 3,
                text: String::new(),
                finish_reason: Some("stop".into()),
                logprobs: Value::Null,
            },
        ];
        let built = completions_response(
            "cmpl-ember-example",
            1_700_000_000,
            "org/checkpoint",
            &choices,
            &completions_usage(6, 4, 0, 0),
        );
        let expected: Value = serde_json::from_str(include_str!(
            "../../../../../fixtures/api-compat/responses/completions.multi.json"
        ))
        .expect("fixture JSON");
        assert_eq!(built, expected);
    }

    #[test]
    fn completions_response_and_stream_shapes_are_exact() {
        let usage = completions_usage(5, 2, 3, 0);
        assert_eq!(usage["prompt_tokens"], 5);
        assert_eq!(usage["completion_tokens"], 2);
        assert_eq!(usage["total_tokens"], 7);
        assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 3);
        assert!(usage["prompt_tokens_details"]
            .get("multimodal_tokens")
            .is_none());

        let choices = [CompletionChoice {
            index: 0,
            text: "hi".into(),
            finish_reason: Some("stop".into()),
            logprobs: Value::Null,
        }];
        let response = completions_response("cmpl-1", 7, "m", &choices, &usage);
        assert_eq!(response["object"], "text_completion");
        assert_eq!(response["choices"][0]["finish_reason"], "stop");
        assert_eq!(response["choices"][0]["logprobs"], Value::Null);
        assert_eq!(response["usage"], usage);

        let chunk = completions_chunk("cmpl-1", 7, "m", 0, "", None, false, None);
        assert_eq!(chunk["choices"][0]["text"], "");
        assert_eq!(chunk["choices"][0]["finish_reason"], Value::Null);
        assert!(chunk.get("usage").is_none(), "usage is opt-in");

        let chunk = completions_chunk("cmpl-1", 7, "m", 0, "a", None, true, Some(&usage));
        assert_eq!(chunk["usage"], usage);
        let chunk = completions_chunk("cmpl-1", 7, "m", 0, "a", None, true, None);
        assert_eq!(chunk["usage"], Value::Null);

        let usage_chunk = completions_usage_chunk("cmpl-1", 7, "m", &usage);
        assert_eq!(usage_chunk["choices"], json!([]));
        assert_eq!(usage_chunk["usage"], usage);
    }

    #[test]
    fn chat_and_responses_report_reasoning_while_raw_completions_omits_it() {
        let chat = chat_usage(5, 2, 3, 2);
        assert_eq!(chat["completion_tokens_details"]["reasoning_tokens"], 2);
        assert!(
            chat["completion_tokens_details"]["reasoning_tokens"]
                .as_u64()
                .unwrap()
                <= chat["completion_tokens"].as_u64().unwrap(),
            "reasoning is a subset of generated output"
        );
        let no_reasoning = chat_usage(5, 2, 3, 0);
        assert_eq!(
            no_reasoning["completion_tokens_details"]["reasoning_tokens"], 0,
            "Chat always carries the reference details object"
        );
        assert!(
            completions_usage(5, 2, 3, 0)
                .get("completion_tokens_details")
                .is_none(),
            "raw completions has no reasoning region and omits the field"
        );

        let responses = responses_usage(9, 4, 3, 2);
        assert_eq!(responses["output_tokens_details"]["reasoning_tokens"], 2);
        assert_eq!(
            responses_usage(9, 4, 3, 0)["output_tokens_details"]["reasoning_tokens"],
            0,
            "Responses always includes the schema-required details object"
        );
    }

    #[test]
    fn sse_frames_render_like_the_reference_transport() {
        assert_eq!(
            SseFrame::data(json!({"a": 1})).render(),
            "data: {\"a\":1}\n\n"
        );
        assert_eq!(
            SseFrame::named("response.created", json!({"b": 2})).render(),
            "event: response.created\ndata: {\"b\":2}\n\n"
        );
        assert_eq!(SseFrame::done().render(), "data: [DONE]\n\n");
    }

    #[test]
    fn completions_retain_logprob_controls_and_derive_echo_prompt_logprobs() {
        let request = parse_completions(&json!({
            "prompt": "x",
            "echo": true,
            "logprobs": 3,
        }))
        .unwrap();
        assert_eq!(request.logprobs, Some(3));
        assert_eq!(request.prompt_logprobs, Some(3));

        let request = parse_completions(&json!({"prompt": "x", "logprobs": 3})).unwrap();
        assert_eq!(request.prompt_logprobs, None);
        let request = parse_completions(&json!({"prompt": "x", "echo": true})).unwrap();
        assert_eq!(request.prompt_logprobs, None);

        // An explicit prompt_logprobs wins over the echo-derived value.
        let request = parse_completions(&json!({
            "prompt": "x",
            "echo": true,
            "logprobs": 3,
            "prompt_logprobs": 2,
        }))
        .unwrap();
        assert_eq!(request.prompt_logprobs, Some(2));

        let request = parse_completions(&json!({
            "prompt": "x",
            "logprobs": 0,
            "logprob_token_ids": [5, 5],
            "return_tokens_as_token_ids": true,
        }))
        .unwrap();
        assert_eq!(request.logprob_token_ids, vec![5]);
        assert!(request.return_tokens_as_token_ids);

        assert_eq!(
            parse_completions(&json!({"prompt": "x", "logprob_token_ids": [1]}))
                .unwrap_err()
                .message,
            "logprob_token_ids requires generation logprobs to be enabled"
        );
    }
