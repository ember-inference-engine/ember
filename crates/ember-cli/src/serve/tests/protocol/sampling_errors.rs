//! Sampling, admission controls, error routing and batch refusals, moved out of protocol.rs.
use super::*;

/// The batch protocol sink must publish the single-request projection's
/// bytes at every split, including the final publication, and the
/// `/v1/responses` buffered body must agree. The old sink held a trailing
/// partial close marker forever and let a text marker after a channel close
/// re-partition the answer, so the last bytes of the turn disappeared.
#[test]
fn batch_protocol_deltas_match_the_single_request_projection() {
    let tokenizer = mixed_close_tokenizer();
    let batch = |ids: &[u32], reasoning: bool| {
        let steps: Vec<usize> = (1..=ids.len()).collect();
        publish_batch_responses(&tokenizer, ids, &steps, reasoning)
    };
    let single = |ids: &[u32], reasoning: bool| {
        let mut sent = 0usize;
        let mut out = String::new();
        for end in 1..=ids.len() {
            out.push_str(
                &responses_stream_delta(&tokenizer, &ids[..end], &[], reasoning, false, &mut sent)
                    .expect("single-request delta"),
            );
        }
        out.push_str(
            &responses_stream_delta(&tokenizer, ids, &[], reasoning, true, &mut sent)
                .expect("single-request final delta"),
        );
        out
    };
    let buffered = |ids: &[u32], reasoning: bool| {
        responses_answer(&tokenizer, &serde_json::json!({}), ids, false, reasoning)
            .expect("buffered answer")
            .0
    };

    let cases: [&[u32]; 7] = [
        &[1, 2, 3],            // end-marker close first, later `</think>`
        &[3, 2, 1],            // `</think>` close first, later end-marker
        &[91, 5, 92, 6, 3, 7], // channel close first, later `</think>`
        &[91, 92, 6, 3, 7],    // the channel closes immediately
        &[3, 4, 91],           // empty reasoning before a channel open
        &[91, 8, 92, 9],       // channel close inside one character
        &[2, 10],              // the final publication holds a partial marker
    ];
    for ids in cases {
        for reasoning in [false, true] {
            let want = single(ids, reasoning);
            assert_eq!(
                batch(ids, reasoning),
                want,
                "batch {ids:?} reasoning {reasoning}"
            );
            assert_eq!(
                want,
                buffered(ids, reasoning),
                "buffered {ids:?} reasoning {reasoning}"
            );
        }
    }
}

#[test]
fn dsv41_responses_stream_and_replay_a_function_call() {
    const ROUTE: &str = "/v1/responses";
    const STAMP: &str = "X-Ember-Request-Stamp: 1.abcdef\n";
    const CALL: &str = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">x\"y</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let (tokenizer, _) = replay_tokenizer();
    let tokens = tokenizer.encode(CALL).unwrap();
    let replay = |tokens: &[u32], stopped| {
        let mut serving = replay_dsv41_serving(tokens, stopped);
        // The one-character tokenizer expands the DSML tool preamble.
        serving.backed.as_mut().unwrap().pages = 256;
        serving
    };
    let mut serving = replay(&tokens, true);
    let mut body = serde_json::json!({
        "input": "Look it up", "max_output_tokens": 256,
        "tools": [{"type": "function", "name": "lookup", "strict": true, "parameters": {
            "type": "object", "properties": {"q": {"type": "string"}},
            "required": ["q"], "additionalProperties": false
        }}]
    });
    let buffered = run_handle_request_with_headers(&mut serving, ROUTE, body.clone(), STAMP);
    assert!(
        status_line(&buffered).starts_with("HTTP/1.1 200"),
        "{buffered}"
    );
    let output = &json_body(&buffered)["output"];
    let call = &output[0];
    assert_eq!(call["type"], "function_call");
    assert_eq!(call["name"], "lookup");
    assert_eq!(call["arguments"], r#"{"q": "x\"y"}"#);

    body["stream"] = true.into();
    let stream = run_handle_request_with_headers(&mut serving, ROUTE, body.clone(), STAMP);
    assert!(stream.contains("text/event-stream"), "{stream}");
    let frames = named_sse_events(&stream);
    let mut fragments = Vec::new();
    for (event, data) in &frames {
        match event.as_str() {
            "response.function_call_arguments.delta" => {
                assert_eq!(data["item_id"], call["id"]);
                fragments.push(data["delta"].as_str().unwrap());
            }
            "response.function_call_arguments.done" => {
                assert_eq!(data["arguments"], call["arguments"])
            }
            _ => {}
        }
    }
    assert_eq!(fragments.first(), Some(&"{"));
    assert_eq!(fragments.concat(), call["arguments"].as_str().unwrap());
    let (terminal, data) = frames.last().unwrap();
    assert_eq!(terminal, "response.completed");
    assert_eq!(data["response"]["output"], *output);

    // Stop publishing while the parameter is still open. The continuous
    // sink must already have sent its decided bytes, without declaring done.
    let (conn, client) = pair();
    let mut live = test_live(conn);
    let (req, input, plan) =
        responses_input(&serving, &tokenizer, &body, &RequestStamp::now()).unwrap();
    live.native = Some(NativeStream::new(input.native.unwrap(), &plan.id));
    live.req = req.into();
    live.reply = LaneReply::Responses { plan, stream: None };
    live.reasoning_expected = input.reasoning_expected;
    for id in tokenizer.encode(CALL.split_once("</").unwrap().0).unwrap() {
        live.out.push(id);
        stream_delta(&mut live, &tokenizer, false).unwrap();
    }
    drop(live);
    let prefix = read_reply(client);
    let deltas = data_frames(&prefix);
    let partial: String = deltas
        .iter()
        .filter(|d| d["type"] == "response.function_call_arguments.delta")
        .map(|d| d["delta"].as_str().unwrap())
        .collect();
    assert_eq!(partial, r#"{"q": "x\"y"#, "{prefix}");
    assert!(!prefix.contains("response.function_call_arguments.done"));

    let capped_ids = tokenizer.encode(CALL.split_once("</").unwrap().0).unwrap();
    let mut capped = replay(&capped_ids, false);
    let truncated = run_handle_request_with_headers(&mut capped, ROUTE, body.clone(), STAMP);
    let frames = named_sse_events(&truncated);
    let (terminal, end) = frames.last().unwrap();
    assert_eq!(terminal, "response.incomplete", "{truncated}");
    let item = &end["response"]["output"][0];
    assert_eq!(item["type"], "function_call");
    assert_eq!(item["status"], "incomplete");
    assert_eq!(item["arguments"], partial);
    assert!(!truncated.contains("response.completed"));

    // A stateless client replays the returned item unchanged, then its result.
    body["input"] = serde_json::json!([
        {"role":"user","content":"Look it up"}, call,
        {"type":"function_call_output","call_id":call["call_id"],"output":"42"}
    ]);
    body["stream"] = false.into();
    let mut next = replay(&tokenizer.encode("Answer: 42").unwrap(), true);
    let reply = run_handle_request(&mut next, ROUTE, body);
    assert_eq!(
        json_body(&reply)["output"][0]["content"][0]["text"],
        "Answer: 42",
        "{reply}"
    );
}

#[test]
fn responses_legacy_named_tool_uses_the_declared_grammar() {
    let (_, ids) = replay_tokenizer();
    let target = r#"{"name":"ping","arguments":{}}"#;
    let tokens: Vec<_> = target.chars().map(|ch| ids[&ch]).collect();
    let mut serving = replay_serving(false, &tokens, true);
    serving.chat =
        crate::chat_frontend::ChatFrontend::select(None, "<|im_start|>assistant\n", None);
    serving.render.style = serving.chat.style;
    let body = serde_json::json!({
        "input":"Call ping", "stream":true,
        "tools":[{"type":"function","name":"ping","strict":true,"parameters":{
            "type":"object","properties":{},"additionalProperties":false
        }}],
        "tool_choice":{"type":"function","name":"ping"}
    });
    let refused = run_handle_request(&mut serving, "/v1/responses", body.clone());
    assert!(refused.starts_with("HTTP/1.1 400"), "{refused}");
    assert!(refused.contains("grammar consumer") && !refused.contains("text/event-stream"));

    // Match the replay tokenizer's printable ASCII ids. The real mask must
    // accept the complete named call and disallow prose as the first token.
    let vocab: serde_json::Map<_, _> = (b'!'..=b'~')
        .map(|b| {
            (
                (b as char).to_string(),
                serde_json::json!(ids[&(b as char)]),
            )
        })
        .collect();
    let model = serde_json::json!({"decoder":{"type":"ByteLevel"},"model":{"vocab":vocab},
        "added_tokens":[{"id":96,"content":"<|end|>","special":true}]});
    let engine = ember_core::grammar::GrammarEngine::from_tokenizer_json(
        model.to_string().as_bytes(),
        96,
        4,
    )
    .unwrap();
    serving.grammar = Some(crate::grammar_serve::GrammarBoot {
        engine,
        mask_words: 4,
    });
    let (_, input, _) =
        responses_input(&serving, &serving.tokenizer, &body, &RequestStamp::now()).unwrap();
    let mut grammar = input.grammar.expect("legacy tool mask");
    assert!(!ember_ref::grammar::allows(
        grammar.launch_mask(),
        ids[&'x']
    ));
    for &token in &tokens {
        assert!(ember_ref::grammar::allows(grammar.launch_mask(), token));
        grammar.advance(&[token]).unwrap();
    }
    assert!(grammar.complete);
    let reply = run_handle_request(&mut serving, "/v1/responses", body);
    let frames = named_sse_events(&reply);
    let (kind, end) = frames.last().unwrap();
    assert_eq!(kind, "response.completed", "{reply}");
    assert_eq!(end["response"]["output"][0]["type"], "function_call");
    assert_eq!(end["response"]["output"][0]["arguments"], "{}");
    assert!(!reply.contains("response.output_text.delta"));
}

#[test]
fn responses_schema_refusal_keeps_chat_code_and_path_before_streaming() {
    let mut serving = replay_dsv41_serving(&[], true);
    let body = serde_json::json!({
        "input": "x", "stream": true,
        "tools": [{"type": "function", "name": "lookup", "strict": true, "parameters": {
            "type": "object", "properties": {"x": {"$ref": "#/missing"}}
        }}]
    });
    let reply = run_handle_request(&mut serving, "/v1/responses", body);
    assert!(reply.starts_with("HTTP/1.1 400"), "{reply}");
    assert!(!reply.contains("text/event-stream"), "{reply}");
    let err = &json_body(&reply)["error"];
    assert_eq!(err["type"], "invalid_request_error");
    assert_eq!(err["code"], "unsupported_schema");
    assert!(err["message"]
        .as_str()
        .unwrap()
        .contains("#/properties/x/$ref"));
}

/// The serving layer refuses Responses controls the runtime cannot honor
/// before it commits an SSE header; the parser's accepted shape is not a
/// promise that the route can execute it.
#[test]
fn unsupported_responses_controls_are_refused_before_streaming() {
    let cases = [
        serde_json::json!({"input": "x", "tools": [{"type": "custom", "name": "patch"}],
            "tool_choice": {"type": "custom", "name": "patch"}}),
        serde_json::json!({"input": "x", "tools": [{"type": "namespace", "name": "ns",
            "tools": [{"type": "function", "name": "f"}]}]}),
        serde_json::json!({"input": [{"type": "function_call", "namespace": "ns",
            "name": "f", "call_id": "c", "arguments": "{}"}]}),
        serde_json::json!({"input": [{"type": "custom_tool_call", "name": "patch",
            "call_id": "c", "input": "x"}]}),
        serde_json::json!({"input": [{"type": "custom_tool_call_output", "call_id": "c", "output": "x"}]}),
        serde_json::json!({"input": "x", "include": ["message.output_text.logprobs"]}),
        serde_json::json!({"input": "x", "reasoning": {"effort": "high"}}),
        serde_json::json!({"input": [{"type": "reasoning", "content": [{"type": "reasoning_text", "text": "t"}]}]}),
        serde_json::json!({"input": "x", "text": {"format": {"type": "json_object"}}}),
    ];
    for body in cases {
        let request = protocols::parse_responses(&body).expect("schema parses");
        let error = responses_serving_errors(&request).expect_err("serving refuses it");
        assert!(!error.message.is_empty(), "{body}");
    }
    // #402: the official `output_limit` rejects zero before serving, so the
    // parser is the refusing seam for this one.
    assert!(
        protocols::parse_responses(&serde_json::json!({"input": "x", "max_output_tokens": 0}))
            .is_err()
    );

    for body in [
        serde_json::json!({"input": "x", "stop_token_ids": [1]}),
        serde_json::json!({"input": "x", "stream_options": {"include_usage": true}}),
        serde_json::json!({"input": "x", "reasoning": {}}),
        // A server-side prompt reference is the same stateless class as
        // `previous_response_id`; this runtime resolves neither.
        serde_json::json!({"input": "x", "prompt": {"id": "pmpt_1"}}),
        // `text` is typed and only its `format` is read; a string or an
        // unsupported verbosity would otherwise be dropped.
        serde_json::json!({"input": "x", "text": "hello"}),
        serde_json::json!({"input": "x", "text": {"verbosity": "high"}}),
        // The Responses budget is `max_output_tokens`; the chat aliases are
        // not read and must not silently fall back to the default budget.
        serde_json::json!({"input": "x", "max_tokens": 4}),
        serde_json::json!({"input": "x", "max_completion_tokens": 4}),
    ] {
        let error = responses_body_control_errors(&body).expect_err("dropped control refused");
        assert!(!error.message.is_empty(), "{body}");
    }

    // Neutral shapes still pass: `text` may be absent/null, a `text`
    // object may carry a supported format, and an explicit `max_tokens`
    // alias is the only thing refused above.
    for body in [
        serde_json::json!({"input": "x"}),
        serde_json::json!({"input": "x", "text": null}),
        serde_json::json!({"input": "x", "text": {}}),
        serde_json::json!({"input": "x", "text": {"format": {"type": "text"}}}),
        serde_json::json!({"input": "x", "max_output_tokens": 4}),
        serde_json::json!({"input": "x", "seed": 7}),
    ] {
        responses_body_control_errors(&body).expect("neutral control shapes are accepted");
    }
}

/// A dropped boolean control is a 400 when it is present with the wrong
/// type: `as_bool() == Some(true)` alone would silently accept `"true"` and
/// `1` as if the client had asked for something the route honors.
#[test]
fn responses_typed_flags_are_boolean_only() {
    for body in [
        serde_json::json!({"input": "x", "ignore_eos": "true"}),
        serde_json::json!({"input": "x", "ignore_eos": 1}),
        serde_json::json!({"input": "x", "continue_final_message": "yes"}),
    ] {
        let error = responses_body_control_errors(&body).expect_err("wrong type refused");
        assert!(
            error.message.contains("must be boolean"),
            "{body}: {}",
            error.message
        );
    }
    assert!(
        responses_body_control_errors(&serde_json::json!({"input": "x", "ignore_eos": true}))
            .is_err()
    );
    assert!(responses_body_control_errors(&serde_json::json!({
        "input": "x", "continue_final_message": true
    }))
    .is_err());
    for body in [
        serde_json::json!({"input": "x", "ignore_eos": false}),
        serde_json::json!({"input": "x", "continue_final_message": false}),
        serde_json::json!({"input": "x"}),
    ] {
        responses_body_control_errors(&body).expect("neutral or absent flag is a no-op");
    }
}

/// Discovery advertises vision only where image admission can actually run:
/// contract serving and a declared `visionN` graph. A package with no layout
/// override still uses the Qwen processor, so it must not be suppressed just
/// because `image_geometry` is `None`.
#[test]
fn ollama_vision_capability_follows_the_served_vision_graph() {
    let package =
        |graphs: Vec<ember_core::GraphContract>| crate::contract_stage::PackageContracts {
            path: std::path::PathBuf::from("/test/package"),
            model: ember_core::ModelContract {
                version: 0,
                vocabulary: 32,
                vision: Default::default(),
                cache: Default::default(),
                frontend: Default::default(),
                audio: None,
                graphs,
            },
            frontend: Default::default(),
            max_sequence_tokens: 8192,
            serving_page_tokens: 0,
            serving_concurrency: 0,
            serving_model_id: String::new(),
            serving_snapshots: 0,
            prefill_chunk_size: 0,
        };
    let graph = |name: &str, kind: u64| ember_core::GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    };
    let text = package(vec![graph("init1", 1), graph("decode1", 5)]);
    assert!(!advertises_vision(false, &text));
    assert!(!advertises_vision(true, &text));
    let mut vision = package(vec![graph("init1", 1), graph("decode1", 5)]);
    vision.model.graphs.push(graph("vision256", 7));
    assert!(advertises_vision(true, &vision));
    assert!(!advertises_vision(false, &vision));
}

/// Audio discovery follows the same contract gate as vision. A package with
/// no `AudioCapacity` advertises nothing; a declared one (even one whose
/// version admission will refuse) is reported only on the contract boot.
#[test]
fn audio_capability_is_advertised_only_from_a_declared_contract_surface() {
    let package =
        |audio: Option<ember_core::AudioCapacity>| crate::contract_stage::PackageContracts {
            path: std::path::PathBuf::from("/test/package"),
            model: ember_core::ModelContract {
                version: 0,
                vocabulary: 32,
                vision: Default::default(),
                cache: Default::default(),
                frontend: Default::default(),
                audio,
                graphs: Vec::new(),
            },
            frontend: Default::default(),
            max_sequence_tokens: 8192,
            serving_page_tokens: 0,
            serving_concurrency: 0,
            serving_model_id: String::new(),
            serving_snapshots: 0,
            prefill_chunk_size: 0,
        };
    let text = package(None);
    assert!(!advertises_audio(false, &text));
    assert!(!advertises_audio(true, &text), "no declaration, no audio");

    let mut audio = package(None);
    audio.model.audio = Some(ember_core::AudioCapacity {
        version: 1,
        ..ember_core::AudioCapacity::default()
    });
    assert!(advertises_audio(true, &audio));
    assert!(
        !advertises_audio(false, &audio),
        "replay has no audio staging path"
    );

    let mut unknown = package(None);
    unknown.model.audio = Some(ember_core::AudioCapacity {
        version: 99,
        ..ember_core::AudioCapacity::default()
    });
    assert!(
        advertises_audio(true, &unknown),
        "the declaration is discoverable; admission owns the version refusal"
    );
}

/// A continuous lane's MTP admission token is published while its prefill
/// stages, before `start_batch_streams` writes the deferred SSE header. The
/// token must stay off the wire and the header must still come first: on
/// `7aa69177` the delta writer wrote to `conn.stream` directly, so the
/// client read `data:` before `HTTP/1.1 200 OK`.
#[test]
fn an_mtp_admission_token_queues_behind_the_deferred_sse_header() {
    use std::io::Read;
    let (conn, mut client) = deferred_pair();
    let (tokenizer, ids) = replay_tokenizer();
    let mut lane = test_live(conn);
    lane.mtp = Some(mtp_test_sidecar());
    lane.out = vec![ids[&'A']];
    lane.pending = i64::from(ids[&'A']);
    lane.generated = 1;
    stream_mtp_delta(&mut lane, &tokenizer).expect("publish the admission token");
    assert!(
        lane.sink
            .deferred_bytes()
            .is_some_and(|bytes| !bytes.is_empty()),
        "the token is buffered, not on the socket"
    );
    assert_no_bytes(&mut client);
    lane.sink.begin_sse().expect("buffer the SSE header");
    lane.sink.release_deferred();
    drop(lane);
    let mut bytes = Vec::new();
    client
        .read_to_end(&mut bytes)
        .expect("the released response");
    let text = String::from_utf8(bytes).expect("utf8 response");
    let header_end = text.find("\r\n\r\n").expect("the header terminator");
    assert!(
        text.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "{text:?}"
    );
    let token = text.find("data: ").expect("the admission token");
    assert!(
        token > header_end,
        "the token must follow the header, not precede it: {text:?}"
    );
    assert!(text.contains("\"content\":\"A\""), "{text:?}");
}

#[test]
fn unsupported_controls_are_named_not_silently_ignored() {
    // #402: seed/store/return_token_ids/functions/function_call/
    // web_search_options and token stops are request-owned in the official
    // decoder and are accepted here. A remaining unsupported control still
    // names itself.
    for req in [
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "seed": 7,
            "store": true,
            "return_token_ids": true,
            "functions": [],
            "function_call": "auto",
            "web_search_options": {},
        }),
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stop_token_ids": [1],
        }),
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stop_token_sequences": [[1, 2]],
        }),
    ] {
        assert!(
            request_control_errors(&req).is_empty(),
            "{req}: {:?}",
            request_control_errors(&req)
        );
    }

    let req = serde_json::json!({
        "messages": [],
        "n": 129,
        "tools": [{"type": "function"}],
        "response_format": {"type": "json_object"},
        "logprobs": true,
    });
    let errors = request_control_errors(&req);
    let joined = errors.join("; ");
    assert!(joined.contains("n = 129"), "{joined}");
    let zero_n_errors = request_control_errors(&serde_json::json!({"messages": [], "n": 0}));
    assert!(
        zero_n_errors.join("; ").contains("n = 0"),
        "{zero_n_errors:?}"
    );
    assert!(
        request_control_errors(&serde_json::json!({"messages": [], "n": 4})).is_empty(),
        "n in 1..=128 is accepted on /v1/chat/completions"
    );
    assert!(
        !joined.contains("tools"),
        "tools are validated structurally by the tool surface, not blanket-refused: {joined}"
    );
    assert!(
        !joined.contains("response_format"),
        "response_format is parsed by the grammar surface, not the blanket control gate: {joined}"
    );
    assert!(
        !joined.contains("logprobs"),
        "logprobs are parsed by the typed contract, not the blanket control gate: {joined}"
    );

    // Neutral values are no-ops and stay accepted.
    let req = serde_json::json!({
        "messages": [],
        "n": 1,
        "ignore_eos": false,
        "logprobs": null,
        "stream_options": {"include_usage": true},
    });
    assert!(request_control_errors(&req).is_empty());
    assert!(request_include_usage(&req));

    // OpenAI SDKs serialize `"stream_options": null` by default when unset.
    let null_stream_opts = serde_json::json!({
        "messages": [],
        "stream": false,
        "stream_options": null,
    });
    assert!(
        request_control_errors(&null_stream_opts).is_empty(),
        "{:?}",
        request_control_errors(&null_stream_opts)
    );
    assert!(!request_include_usage(&null_stream_opts));
    let bad_stream_opts = serde_json::json!({
        "messages": [],
        "stream_options": false,
    });
    assert!(
        request_control_errors(&bad_stream_opts)
            .iter()
            .any(|e| e.contains("stream_options must be an object")),
        "{:?}",
        request_control_errors(&bad_stream_opts)
    );

    // An unknown stream option and disagreeing budget spellings are refused.
    let req = serde_json::json!({
        "messages": [],
        "stream_options": {"include_usage": true, "continue_": true},
    });
    assert!(
        request_control_errors(&req)[0].contains("stream_options.continue_"),
        "{:?}",
        request_control_errors(&req)
    );
    let req = serde_json::json!({"messages": [], "max_tokens": 8, "max_completion_tokens": 9});
    assert!(
        request_control_errors(&req)[0].contains("disagree"),
        "{:?}",
        request_control_errors(&req)
    );
    // Both spellings, agreeing, is one budget.
    let req = serde_json::json!({"messages": [], "max_tokens": 8, "max_completion_tokens": 8});
    assert!(request_control_errors(&req).is_empty());
    assert_eq!(
        effective_budget(Some(8), None, 131_072, 131_072, 10, true).expect("explicit"),
        8
    );
    assert_eq!(
        effective_budget(Some(5), None, 131_072, 131_072, 10, true).expect("explicit"),
        5
    );
}

/// `ignore_eos` and `min_tokens` are benchmark-only controls: a normal
/// deployment keeps the typed 400, and the gate admits both without
/// weakening the type/range checks. `docs/186`, `david/ember#304`.
#[test]
fn eos_suppression_controls_need_the_benchmark_gate() {
    let req = serde_json::json!({
        "messages": [],
        "ignore_eos": true,
        "min_tokens": 4,
    });
    let errors = request_control_errors(&req);
    assert!(
        errors.iter().any(|e| e.contains("ignore_eos")),
        "the un-gated server must name ignore_eos: {errors:?}"
    );
    assert!(
        errors.iter().any(|e| e.contains("min_tokens")),
        "the un-gated server must name min_tokens: {errors:?}"
    );
    assert!(
        request_control_errors_with(&req, true).is_empty(),
        "the benchmark gate admits both controls: {:?}",
        request_control_errors_with(&req, true)
    );

    // Neutral values stay accepted without the gate, and a non-zero count
    // is only accepted with it.
    let neutral = serde_json::json!({
        "messages": [],
        "ignore_eos": false,
        "min_tokens": 0,
    });
    assert!(request_control_errors(&neutral).is_empty());

    // The gate never relaxes the type or sign checks.
    for (body, needle) in [
        (
            serde_json::json!({"messages": [], "ignore_eos": 1}),
            "ignore_eos",
        ),
        (
            serde_json::json!({"messages": [], "min_tokens": -1}),
            "min_tokens",
        ),
        (
            serde_json::json!({"messages": [], "min_tokens": 1.5}),
            "min_tokens",
        ),
    ] {
        let errors = request_control_errors_with(&body, true);
        assert!(
            errors.iter().any(|e| e.contains(needle)),
            "{body}: {errors:?}"
        );
    }
}

/// Boundary rows: prompt == declared - 1 admits 1 output token and refuses
/// 2; prompt == declared admits none.
#[test]
fn the_declared_window_boundary_rows() {
    let declared = 131_072u64;
    crate::contract_stage::check_declared_context(131_071, 1, declared)
        .expect("declared - 1 + 1 fits");
    assert!(crate::contract_stage::check_declared_context(131_071, 2, declared).is_err());
    assert!(crate::contract_stage::check_declared_context(131_072, 1, declared).is_err());
    assert_eq!(
        effective_budget(None, None, declared, declared, 131_071, true).expect("remaining 1"),
        1
    );
    assert!(effective_budget(None, None, declared, declared, 131_072, true).is_err());
}

/// JSON has one numeric type. Numeric values outside a package's range are
/// clamped by the resolver, not refused at the control gate
/// (`helios/src/server/request.rs:528-551`, commit `18b16e17`). The seed is
/// the one control whose integer type is not enough: it must be
/// non-negative. A non-integer `top_k` and a string keep their typed
/// wording.
#[test]
fn sampling_controls_accept_numbers_and_the_keep_all_top_k() {
    for body in [
        serde_json::json!({
            "messages": [],
            "temperature": 0,
            "top_p": 1,
            "top_k": -1,
            "frequency_penalty": 0,
            "presence_penalty": 0,
            "min_p": 1,
            "repetition_penalty": 2,
        }),
        serde_json::json!({
            "messages": [],
            "temperature": -1.0,
            "top_p": 1.5,
            "top_k": 4_000_000_000u64,
            "presence_penalty": 5.0,
            "repetition_penalty": 0.0,
        }),
        serde_json::json!({"messages": [], "seed": 7}),
    ] {
        assert!(
            request_control_errors(&body).is_empty(),
            "numeric sampling controls are clamped or pinned, not refused: {body}: {:?}",
            request_control_errors(&body)
        );
    }
    assert_eq!(
        request_control_errors(&serde_json::json!({"messages": [], "top_k": 1.5})),
        vec!["top_k must be an integer".to_string()]
    );
    assert_eq!(
        request_control_errors(&serde_json::json!({"messages": [], "seed": -1})),
        vec!["seed = -1 must be a non-negative integer".to_string()]
    );
    // The official `integer()` does not filter null: `seed: null` is a 400,
    // unlike a float control whose null means "absent".
    for seed in [
        serde_json::json!(null),
        serde_json::json!("7"),
        serde_json::json!(1.0),
    ] {
        assert_eq!(
            request_control_errors(&serde_json::json!({"messages": [], "seed": seed})),
            vec!["seed must be a non-negative integer".to_string()],
            "seed {seed}"
        );
    }
    assert!(
        request_control_errors(&serde_json::json!({"messages": [], "temperature": null}))
            .is_empty(),
        "a null float control is absent, not an error"
    );
    assert_eq!(
        request_control_errors(&serde_json::json!({"messages": [], "top_p": "high"})),
        vec!["top_p must be a number".to_string()]
    );
}

/// The package's declared defaults and ranges are the official source. A
/// request with every control is clamped into the declared ranges, and a
/// parameter without a range is pinned at the default — including the
/// `top_k = -1` keep-all sentinel.
#[test]
fn a_declared_package_resolves_like_the_official_runtime() {
    let model = ModelDefaults {
        declared: Some(dsv41_package_sampling()),
        ..ModelDefaults::default()
    };
    let policy = model.policy(&test_defaults());
    let request = ember_core::SamplingRequest {
        seed: Some(42),
        temperature: Some(0.5),
        top_p: Some(0.1),
        top_k: Some(20),
        repetition_penalty: Some(2.0),
        ..ember_core::SamplingRequest::default()
    };
    let resolved = policy.resolve(&request).unwrap();
    assert_eq!(
        [
            resolved.sampling.temperature,
            resolved.sampling.top_p,
            resolved.sampling.min_p,
            resolved.sampling.repeat_penalty,
            resolved.sampling.presence_penalty,
            resolved.sampling.frequency_penalty,
        ],
        [1.0, 0.95, 0.0, 1.1, 0.0, 0.0]
    );
    assert_eq!(resolved.sampling.top_k, -1);
    assert_eq!(resolved.seed, 42);

    // A default omp/pi body (no sampling fields) stages the package's own
    // values: top_k -1 is "keep every token", not top-1.
    let default = policy
        .resolve(&ember_core::SamplingRequest::default())
        .unwrap();
    assert_eq!(default.sampling.temperature, 1.0);
    assert_eq!(default.sampling.top_p, 1.0);
    assert_eq!(default.sampling.top_k, -1);
    assert_eq!(default.sampling.repeat_penalty, 1.0);
    assert_eq!(default.sampling.presence_penalty, 0.0);
    assert_eq!(default.sampling.frequency_penalty, 0.0);
    assert_eq!(default.seed, 0);
}

/// Packages with no declared sampling record use Ember's fallback: the
/// client's normal values are kept, `temperature: 0` becomes the default
/// (never `1e-8`), and `top_k = -1` is accepted.
#[test]
fn the_fallback_keeps_client_values_and_zero_temperature_is_the_default() {
    let model = ModelDefaults {
        temperature: Some(0.6),
        top_k: Some(20),
        ..ModelDefaults::default()
    };
    let policy = model.policy(&test_defaults());
    let resolved = policy
        .resolve(&ember_core::SamplingRequest {
            temperature: Some(0.0),
            top_k: Some(-1),
            ..ember_core::SamplingRequest::default()
        })
        .unwrap();
    assert_eq!(resolved.sampling.temperature, 0.6);
    assert_eq!(resolved.sampling.top_k, -1);
    assert_eq!(resolved.sampling.top_p, 0.95);
}

/// `/v1/models` publishes the package's declared defaults and ranges, not
/// invented ones. DSV41 declares top_k -1 and two ranges; a client planning
/// a request can read both. The ranges appear once, under
/// `sampling_ranges`; `sampling_defaults` is scalar-only.
#[test]
fn the_model_card_publishes_the_package_sampling_record() {
    let mut serving = replay_serving(false, &[1], false);
    // A package with no declared record runs Ember's fallback, which keeps
    // client values instead of pinning them at a default. The card must not
    // publish an all-null range block that claims the pinning rule.
    let fallback = model_card(&serving);
    serving.model_defaults.declared = Some(dsv41_package_sampling());
    let card = model_card(&serving);
    assert_eq!(card["flare"]["sampling_defaults"]["top_k"], -1);
    assert_eq!(card["flare"]["sampling_defaults"]["temperature"], 1.0);
    assert_eq!(
        card["flare"]["sampling_defaults"]["repetition_penalty"],
        1.0
    );
    assert!(
        card["flare"]["sampling_defaults"]["ranges"].is_null(),
        "the ranges must not be duplicated inside sampling_defaults"
    );
    assert_eq!(card["flare"]["sampling_declared"], true);
    assert_eq!(card["flare"]["greedy"], false);
    let top_p = &card["flare"]["sampling_ranges"]["top_p"];
    assert!((top_p["min"].as_f64().unwrap() - 0.95).abs() < 1e-6);
    assert_eq!(top_p["max"], 1.0);
    let repetition = &card["flare"]["sampling_ranges"]["repetition_penalty"];
    assert_eq!(repetition["min"], 1.0);
    assert!((repetition["max"].as_f64().unwrap() - 1.1).abs() < 1e-6);
    assert!(card["flare"]["sampling_ranges"]["temperature"].is_null());

    // A package with no declared record runs Ember's fallback, which keeps
    // client values instead of pinning them at a default. The card must not
    // publish an all-null range block that claims the pinning rule.
    assert_eq!(fallback["flare"]["sampling_declared"], false);
    assert!(
        fallback["flare"]["sampling_ranges"].is_null(),
        "a package with no declared record publishes no range block"
    );
    assert_eq!(fallback["flare"]["sampling_defaults"]["top_k"], 20);
    assert_eq!(fallback["flare"]["greedy"], false);

    // `--greedy` is the serve switch, not a client control; the card says
    // so, and a tool that compares exact tokens reads it.
    serving.greedy = true;
    assert_eq!(model_card(&serving)["flare"]["greedy"], true);
}

/// A package that declares a temperature range publishes it under
/// `sampling_ranges.temperature`; the scalar defaults stay scalar-only.
#[test]
fn the_model_card_publishes_the_declared_temperature_range() {
    let mut serving = replay_serving(false, &[1], false);
    serving.model_defaults.declared = Some(dsv41_package_sampling_with_temperature_range());
    let card = model_card(&serving);
    let range = &card["flare"]["sampling_ranges"]["temperature"];
    assert!(
        (range["min"].as_f64().unwrap() - 0.01).abs() < 1e-6,
        "{card}"
    );
    assert_eq!(range["max"], 2.0);
    assert_eq!(card["flare"]["sampling_defaults"]["temperature"], 1.0);
    assert!(
        card["flare"]["sampling_defaults"]["ranges"].is_null(),
        "the ranges must not be duplicated inside sampling_defaults"
    );
}

/// The chat seam resolves the package record and hands the staged block the
/// request's seed and the `-1` keep-all sentinel. On a package with no declared
/// temperature window, a raw zero is not greedy; `--greedy` remains the
/// server-wide top-1 switch.
#[test]
fn a_chat_request_carries_its_seed_and_keep_all_top_k_into_staging() {
    let mut serving = replay_serving(false, &[1], false);
    serving.model_defaults.declared = Some(dsv41_package_sampling());
    let (tokenizer, _) = replay_tokenizer();
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "seed": 9,
        "top_k": -1,
        "temperature": 0,
    });
    let input = chat_input(&serving, &tokenizer, &body, "/v1/chat/completions")
        .expect("the replay package renders");
    assert_eq!(input.sampling.seed, 9);
    assert_eq!(input.sampling.top_k, -1, "zero is not greedy here");
    assert_eq!(input.sampling.temperature, 1.0);
    assert_eq!(input.sampling.top_p, 1.0);

    // The declared ranges clamp in the same seam: top_p .1 -> .95 and
    // repetition 2 -> 1.1; the absent temperature range pins 1.0.
    let ranged = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.5,
        "top_p": 0.1,
        "top_k": 20,
        "repetition_penalty": 2.0,
    });
    let input = chat_input(&serving, &tokenizer, &ranged, "/v1/chat/completions")
        .expect("the replay package renders");
    assert_eq!(input.sampling.temperature, 1.0);
    assert_eq!(input.sampling.top_p, 0.95);
    assert_eq!(input.sampling.top_k, -1);
    assert_eq!(input.sampling.repeat_penalty, 1.1);

    serving.greedy = true;
    let greedy = chat_input(&serving, &tokenizer, &body, "/v1/chat/completions")
        .expect("the replay package renders");
    assert_eq!(greedy.sampling.top_k, 1, "--greedy is explicit");
    assert_eq!(greedy.sampling.seed, 9);
}

/// On a package that declares a temperature range, an out-of-range value is
/// the typed 400 that names the value and the window. Endpoints answer; a
/// package with no declared range keeps clamping.
#[test]
fn an_out_of_range_temperature_is_a_400_naming_the_window() {
    let mut serving = replay_serving(false, &[1], false);
    serving.model_defaults.declared = Some(dsv41_package_sampling_with_temperature_range());
    let (tokenizer, _) = replay_tokenizer();
    let body = |temperature: f64| {
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": temperature,
        })
    };
    let refusal = "temperature = 2.5 is outside the supported range 0.01..=2.0 \
                   (0 resolves to the window minimum)";
    let err = chat_input(&serving, &tokenizer, &body(2.5), "/v1/chat/completions")
        .err()
        .expect("2.5 is outside the declared window");
    let typed = err
        .downcast_ref::<crate::serve::SamplingRefusal>()
        .expect("the resolver refusal keeps its typed 400");
    assert_eq!(typed.status(), "400 Bad Request");
    assert_eq!(typed.code(), "invalid_request");
    assert_eq!(typed.message(), refusal);

    for temperature in [0.01, 2.0, 0.0] {
        chat_input(
            &serving,
            &tokenizer,
            &body(temperature),
            "/v1/chat/completions",
        )
        .unwrap_or_else(|error| panic!("temperature {temperature}: {error:#}"));
    }

    // The current package declares no temperature range; 2.5 is pinned at
    // the default, not a 400.
    let mut current = replay_serving(false, &[1], false);
    current.model_defaults.declared = Some(dsv41_package_sampling());
    let input = chat_input(&current, &tokenizer, &body(2.5), "/v1/chat/completions")
        .expect("no declared range keeps the clamp");
    assert_eq!(input.sampling.temperature, 1.0);

    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    reject_chat_input(&mut conn, &mut metrics, &err);
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    let body = json_body(&reply);
    assert_eq!(body["error"]["type"], "invalid_request_error", "{reply}");
    assert_eq!(body["error"]["code"], "invalid_request", "{reply}");
    assert_eq!(body["error"]["message"], refusal, "{reply}");
    assert_eq!(metrics.errors, 1, "the refusal is counted once");
}

/// The declared-window refusal keeps its own message and code outside chat.
/// `/v1/responses` answers the same 400 without the generic `invalid request:`
/// prefix, and the Completions envelope gets the same typed code.
#[test]
fn the_declared_temperature_refusal_keeps_its_code_on_non_chat_routes() {
    let mut serving = replay_serving(false, &[1], false);
    serving.model_defaults.declared = Some(dsv41_package_sampling_with_temperature_range());
    let reply = run_handle_request(
        &mut serving,
        "/v1/responses",
        serde_json::json!({"input": "hi", "temperature": 2.5}),
    );
    let refusal = "temperature = 2.5 is outside the supported range 0.01..=2.0 \
                   (0 resolves to the window minimum)";
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    let body = json_body(&reply);
    assert_eq!(body["error"]["type"], "invalid_request_error", "{reply}");
    assert_eq!(body["error"]["code"], "invalid_request", "{reply}");
    assert_eq!(body["error"]["message"], refusal, "{reply}");

    let (tokenizer, _) = replay_tokenizer();
    let err = chat_input(
        &serving,
        &tokenizer,
        &serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 2.5,
        }),
        "/v1/chat/completions",
    )
    .err()
    .expect("2.5 is outside the declared window");
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    reject_generation_input(&mut conn, &mut metrics, WireProtocol::Completions, &err);
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    let body = json_body(&reply);
    assert_eq!(body["error"]["type"], "invalid_request_error", "{reply}");
    assert_eq!(body["error"]["code"], "invalid_request", "{reply}");
    assert_eq!(body["error"]["message"], refusal, "{reply}");
}

#[test]
fn a_failed_request_gets_a_json_500_and_one_error_count() {
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    let err = anyhow::anyhow!("graph prefill128 was not instantiated near /srv/secret/model");
    note_failure(&mut conn, &mut metrics, &err, false);
    drop(conn);

    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 500"));
    let body = json_body(&reply);
    assert_eq!(body["error"]["type"], "server_error");
    assert_eq!(body["error"]["code"], "internal_error");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|m| !m.is_empty()),
        "the error message must not be empty: {body}"
    );
    assert!(
        !body.to_string().contains("secret"),
        "host paths stay in the log, not the response: {body}"
    );
    assert_eq!(metrics.errors, 1, "one failed request, one error count");
}

/// A request that does not fit the cache this boot mapped is the client's to
/// fix, so it is a 400 whose body names the limit - not an internal error and
/// not a stream that closes with no reason (docs/43).
#[test]
fn a_request_past_the_backed_pages_is_a_400_context_limit() {
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    let limit = crate::contract_stage::ContextLimit {
        first_page: 0,
        pages: 684,
        backed: 683,
        page_tokens: 128,
    };
    let err = anyhow::Error::new(limit);
    note_failure(&mut conn, &mut metrics, &err, false);
    drop(conn);

    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    let body = json_body(&reply);
    assert_eq!(body["error"]["code"], "context_limit");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(message.contains("683 pages"), "{message}");
    assert!(message.contains("684 pages"), "{message}");
    assert_eq!(metrics.errors, 1);
}

/// The same error stays a 400 when it arrives wrapped in context, because the
/// ladder propagates it through `with_context` before the seam sees it.
#[test]
fn a_context_limit_survives_the_error_chain() {
    let limit = crate::contract_stage::ContextLimit {
        first_page: 16,
        pages: 16,
        backed: 24,
        page_tokens: 16,
    };
    let err = anyhow::Error::new(limit).context("staging the request's page table");
    let (status, body) = error_response(&err, false);
    assert!(status.starts_with("400"), "{status}");
    assert!(body.contains("context_limit"), "{body}");
}

#[test]
fn a_dead_cuda_context_is_a_503() {
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    let err = anyhow::anyhow!("CUDA driver error: illegal memory access at 0x1234");
    note_failure(&mut conn, &mut metrics, &err, false);
    drop(conn);

    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 503"));
    let body = json_body(&reply);
    assert_eq!(body["error"]["code"], "context_dead");
    assert_eq!(metrics.errors, 1);
}

#[test]
fn a_two_image_request_past_the_declared_max_is_a_counted_422() {
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    let images = [vision_image(225, 56), vision_image(576, 144)];
    let rejected = reject_unservable_images(
        &mut conn,
        &mut metrics,
        &images,
        VisionLimits {
            max_images: 1,
            features_per_request: 4096,
            feature_slots: 1,
        },
        |_| VisionCoverage::Graph("vision4096".to_string()),
    );
    assert!(rejected, "two images exceed a declared maximum of one");
    assert_eq!(metrics.errors, 1, "the rejection is counted once");
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 422"), "{reply}");
    let body = json_body(&reply);
    assert_eq!(body["error"]["code"], "unsupported_image");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("maximum of 1")),
        "the refusal names the declared dimension: {body}"
    );
}

#[test]
fn the_live_unsupported_image_seam_is_a_counted_422() {
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    let images = [vision_image(256, 64)];

    let rejected = reject_unservable_images(
        &mut conn,
        &mut metrics,
        &images,
        VisionLimits {
            max_images: 4,
            features_per_request: 1024,
            feature_slots: 1,
        },
        |_patches| VisionCoverage::Absent,
    );
    assert!(rejected, "a text-only package must reject the image");
    assert_eq!(metrics.errors, 1);
    drop(conn);

    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 422"));
    let body = json_body(&reply);
    assert_eq!(body["error"]["code"], "unsupported_image");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("no vision graph")),
        "the live seam's message must be the package-capability message: {body}"
    );

    // The same seam accepts an image when the package has a vision bucket,
    // and does not spend an error count on it.
    let (mut conn, _client) = pair();
    let rejected = reject_unservable_images(
        &mut conn,
        &mut metrics,
        &images,
        VisionLimits {
            max_images: 4,
            features_per_request: 1024,
            feature_slots: 1,
        },
        |_patches| VisionCoverage::Graph("vision256".to_string()),
    );
    assert!(!rejected);
    assert_eq!(metrics.errors, 1);
}

/// A multi-image request on a package whose largest bucket is smaller than
/// one image's patch count gets the truncation message, not the text-only
/// one: the package has vision graphs, they just cannot cover this image.
#[test]
fn a_strict_multi_image_truncating_bucket_gets_its_own_message() {
    let images = [vision_image(225, 56), vision_image(2048, 512)];
    let message = image_support_error(
        &images,
        VisionLimits {
            max_images: 4,
            features_per_request: 4096,
            feature_slots: 1,
        },
        |patches| {
            if patches > 1024 {
                VisionCoverage::Truncating {
                    largest: "vision1024".to_string(),
                }
            } else {
                VisionCoverage::Graph("vision1024".to_string())
            }
        },
    )
    .expect("an image past the largest bucket cannot be admitted strictly");
    assert!(message.contains("without truncating"), "{message}");
    assert!(
        message.contains("largest declared: vision1024"),
        "the strict refusal names the largest bucket: {message}"
    );
    assert!(
        !message.contains("text-only"),
        "the package does have vision graphs: {message}"
    );
}

/// The 32-vs-31 case from #257 at the admission seam. A wave of 32 lanes
/// needs 32 pages; a pool of 31 refuses the whole cohort with one typed
/// `KvPoolExhausted`, takes no page, and returns all 32 rows so the caller
/// can answer every client. The same wave against a 32-page pool admits all
/// 32 in one lease.
#[test]
fn a_32_lane_wave_against_31_pool_pages_is_one_typed_refusal() {
    let mut serving = replay_serving(false, &[1], true);
    serving.max_batch = 32;
    // The fixture's 8-row ring cannot admit a 32-lane wave now that a full
    // ring is a typed refusal (that would preempt the pool lease this test
    // exists to check). 64 rows admit the 32-lane wave and its repeat.
    serving.slot_hi = 64;
    serving.kv_pool = Some(PagePool::new(31));

    let mut admitted = match serving.admit_wave(wave_candidates(32)) {
        Ok(lives) => lives,
        Err(_) => panic!("prefix admission precedes the cohort lease"),
    };
    let error = serving
        .lease_pooled_wave(&mut admitted)
        .expect_err("31 pages cannot admit a 32-lane wave");
    let exhausted = error
        .downcast_ref::<KvPoolExhausted>()
        .expect("the refusal is the pool's typed error");
    assert_eq!(exhausted.wanted, 32);
    assert_eq!(exhausted.available, 31);
    assert_eq!(exhausted.shortfall(), 1);
    assert_eq!(admitted.len(), 32, "every row is returned to answer");
    assert!(
        admitted.iter().all(|lane| lane.pool_lease.is_none()),
        "a refused wave holds no page lease"
    );
    assert_eq!(
        serving.kv_pool.as_ref().unwrap().in_use(),
        0,
        "the refusal takes no page"
    );
    drop(admitted);
    assert_eq!(serving.kv_pool.as_ref().unwrap().free_pages(), 31);

    serving.kv_pool = Some(PagePool::new(32));
    let mut lives = match serving.admit_wave(wave_candidates(32)) {
        Ok(lives) => lives,
        Err(_) => panic!("the pool has room for the cohort"),
    };
    serving
        .lease_pooled_wave(&mut lives)
        .expect("a 32-page pool admits the whole wave");
    assert_eq!(lives.len(), 32);
    assert!(
        lives
            .iter()
            .all(|lane| lane.pool_lease.is_some() && lane.pages.len() == 1),
        "every lane owns exactly its one-page window"
    );
    assert_eq!(serving.kv_pool.as_ref().unwrap().in_use(), 32);
}

#[test]
fn a_page_tag_mismatch_is_a_typed_500() {
    let mismatch = PageTagMismatch {
        row: 3,
        slot: 7,
        page: 42,
        expected: 5,
        found: 6,
    };
    let (status, body) = error_response(&anyhow::Error::new(mismatch), false);
    assert_eq!(status, "500 Internal Server Error");
    assert!(
        body.contains("\"code\":\"page_tag_mismatch\""),
        "the refusal names its code: {body}"
    );
    assert!(body.contains("row 3 slot 7"), "{body}");
    assert!(body.contains("expected tag 5, found 6"), "{body}");
}

#[test]
fn a_wave_capacity_refusal_is_a_typed_503() {
    let (status, body) = error_response(&anyhow::Error::new(PageLeaseBusy), false);
    assert_eq!(status, "503 Service Unavailable");
    assert!(body.contains("\"code\":\"page_lease_busy\""), "{body}");
    let (status, body) = error_response(&anyhow::Error::new(SnapshotCapacity), false);
    assert_eq!(status, "503 Service Unavailable");
    assert!(body.contains("\"code\":\"snapshot_capacity\""), "{body}");
}

/// A batch may mix text and image rows. Only the image row owns a tower; the
/// text rows stay in the decode batch around it and their prefix hits are
/// reset by the tower's page-0 write (`clear_resume_hits_after_tower`).
#[test]
fn mixed_text_and_image_batch_rows_are_routed_by_row() {
    let text = || chat_input_of(ember_core::stage::Sampling::default(), 8);
    let mut image = text();
    image.images = vec![vision_image(225, 56)];
    let rows = [text(), image, text()];
    assert_eq!(
        rows.iter().map(batch_row_is_tower).collect::<Vec<_>>(),
        [false, true, false],
        "the image row takes the single path; both text rows stay batchable"
    );
}

#[test]
fn mixed_settings_on_a_shared_sampling_package_are_a_counted_400() {
    let (first_conn, _first_client) = pair();
    let mut first = test_live(first_conn);
    first.sampling = ember_core::stage::Sampling {
        temperature: 0.1,
        ..Default::default()
    };
    first.budget = 8;
    let lives = vec![first];

    // A different temperature than the admitted lane.
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    let rejected = reject_mixed_settings(
        &mut conn,
        &mut metrics,
        WireProtocol::Chat,
        &lives,
        &chat_input_of(ember_core::stage::Sampling::default(), 8),
        true,
    );
    assert!(rejected, "a temperature difference must be rejected");
    assert_eq!(metrics.errors, 1);
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"));
    let body = json_body(&reply);
    assert_eq!(body["error"]["code"], "unsupported_mixed_settings");
    assert_eq!(body["error"]["type"], "invalid_request_error");

    // A different max_tokens than the admitted lane, same rule.
    let (mut conn, _client) = pair();
    let rejected = reject_mixed_settings(
        &mut conn,
        &mut metrics,
        WireProtocol::Chat,
        &lives,
        &chat_input_of(lives[0].sampling.clone(), 16),
        true,
    );
    assert!(rejected, "a budget difference must be rejected");
    assert_eq!(metrics.errors, 2);

    // The same settings as the admitted lane, and an empty batch, pass.
    let (mut conn, _client) = pair();
    let rejected = reject_mixed_settings(
        &mut conn,
        &mut metrics,
        WireProtocol::Chat,
        &lives,
        &chat_input_of(lives[0].sampling.clone(), 8),
        true,
    );
    assert!(!rejected, "agreeing settings must be admitted");
    let (mut conn, _client) = pair();
    let rejected = reject_mixed_settings(
        &mut conn,
        &mut metrics,
        WireProtocol::Chat,
        &[],
        &chat_input_of(ember_core::stage::Sampling::default(), 8),
        true,
    );
    assert!(!rejected, "the first lane of a batch is never mixed");
    assert_eq!(metrics.errors, 2);
}

#[test]
fn mixed_settings_on_a_per_lane_package_are_honored_not_rejected() {
    // Every store package binds no sampling input in its decode graph: each
    // lane's own init admission carries its settings, so the seam must let
    // disagreeing requests through.
    let (first_conn, _first_client) = pair();
    let mut first = test_live(first_conn);
    first.sampling = ember_core::stage::Sampling {
        temperature: 0.1,
        ..Default::default()
    };
    let lives = vec![first];
    let (mut conn, _client) = pair();
    let mut metrics = Metrics::default();
    let rejected = reject_mixed_settings(
        &mut conn,
        &mut metrics,
        WireProtocol::Chat,
        &lives,
        &chat_input_of(ember_core::stage::Sampling::default(), 4),
        false,
    );
    assert!(!rejected);
    assert_eq!(metrics.errors, 0);
}

#[test]
fn malformed_json_stays_a_counted_400_with_a_parseable_body() {
    let parse = serde_json::from_slice::<serde_json::Value>(b"{\"messages\":");
    let err = parse.expect_err("the fixture must not parse");
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    reject_request(
        &mut conn,
        &mut metrics,
        "400 Bad Request",
        &format!("invalid JSON request: {err}"),
        "invalid_json",
    );
    drop(conn);

    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"));
    assert_eq!(json_body(&reply)["error"]["code"], "invalid_json");
    assert_eq!(metrics.errors, 1, "inline 4xx is a counted rejection");
}

#[test]
fn inline_401_404_and_503_each_count_once() {
    let mut metrics = Metrics::default();

    let (mut auth, auth_client) = pair();
    reply_error(
        &mut auth,
        &mut metrics,
        "401 Unauthorized",
        "missing or wrong bearer token",
        "invalid_request_error",
        "unauthorized",
    );
    drop(auth);
    assert!(status_line(&read_reply(auth_client)).starts_with("HTTP/1.1 401"));

    let (mut missing, missing_client) = pair();
    reply_error(
        &mut missing,
        &mut metrics,
        "404 Not Found",
        "no such route",
        "invalid_request_error",
        "not_found",
    );
    drop(missing);
    assert!(status_line(&read_reply(missing_client)).starts_with("HTTP/1.1 404"));

    let (mut dead, dead_client) = pair();
    reply_error(
        &mut dead,
        &mut metrics,
        "503 Service Unavailable",
        CONTEXT_DEAD,
        "server_error",
        "context_dead",
    );
    drop(dead);
    assert!(status_line(&read_reply(dead_client)).starts_with("HTTP/1.1 503"));

    assert_eq!(metrics.errors, 3, "one count per rejected request");
}

#[test]
fn a_successful_response_is_unchanged() {
    let (mut conn, client) = pair();
    conn.reply("200 OK", "{\"ok\":true}");
    drop(conn);

    let reply = read_reply(client);
    assert_eq!(
        reply,
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\n\
             Connection: close\r\n\r\n{\"ok\":true}"
    );
}

#[test]
fn a_started_stream_is_not_double_answered() {
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE headers");
    let meta = ChunkMeta::new("test-model");
    write_sse_delta(&mut conn.stream, "red", &meta, true, None, None).expect("one delta");

    let mut metrics = Metrics::default();
    let err = anyhow::anyhow!("sampler failed after the first token");
    note_failure(&mut conn, &mut metrics, &err, false);
    drop(conn);

    let reply = read_reply(client);
    assert_eq!(
        reply.matches("HTTP/1.1").count(),
        1,
        "a committed stream must not get a second status line: {reply}"
    );
    assert!(reply.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"));
    assert!(reply.contains("data: "), "the first event is still there");
    assert!(
        !reply.contains("internal server error"),
        "the JSON error body must not be appended to SSE: {reply}"
    );
    assert_eq!(metrics.errors, 1);
}

#[test]
fn a_successful_stream_is_unchanged() {
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE headers");
    let meta = ChunkMeta::new("test-model");
    write_sse_delta(&mut conn.stream, "red", &meta, true, None, None).expect("one delta");
    write_sse_tail(
        &mut conn.stream,
        &serde_json::json!({
            "choices": [{"finish_reason": "stop"}],
            "usage": {"completion_tokens": 1}
        }),
        &meta,
        true,
        true,
        false,
        false,
    );
    reply_done(&mut conn.stream);
    drop(conn);

    let reply = read_reply(client);
    assert_eq!(reply.matches("HTTP/1.1").count(), 1);
    assert!(reply.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"));
    assert!(reply.contains("chat.completion.chunk"));
    assert!(reply.contains("data: "));
    assert!(reply.ends_with("data: [DONE]\n\n"));
    // The tail's two chunks: the finish_reason chunk and (asked for) the usage.
    assert!(reply.contains("\"finish_reason\":\"stop\""));
    assert!(reply.contains("\"usage\""));
}

/// A pooled lane that ended at length names the cause on the SSE terminal
/// chunk too, so a streaming client without `include_usage` sees the typed
/// reason (review note 5).
#[test]
fn a_streamed_pool_exhaustion_tail_names_the_finish_detail() {
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE headers");
    let meta = ChunkMeta::new("test-model");
    write_sse_tail(
        &mut conn.stream,
        &serde_json::json!({
            "choices": [{"finish_reason": "length"}],
            "ember": {"finish_detail": "kv_pool_pages_exhausted"},
        }),
        &meta,
        false,
        false,
        false,
        false,
    );
    reply_done(&mut conn.stream);
    drop(conn);

    let reply = read_reply(client);
    let frames = data_frames(&reply);
    let terminal = frames.last().expect("a terminal frame");
    assert_eq!(terminal["choices"][0]["finish_reason"], "length", "{reply}");
    assert_eq!(
        terminal["ember"]["finish_detail"], "kv_pool_pages_exhausted",
        "the terminal chunk names the cause: {reply}"
    );
}

#[test]
fn every_streamed_chunk_carries_id_model_and_created() {
    use std::io::Write as _;
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE headers");
    let meta = ChunkMeta::new("qwen3.5-0.8b");
    write_sse_delta(&mut conn.stream, "Red", &meta, true, None, None).expect("first delta");
    write_sse_delta(&mut conn.stream, " disc", &meta, false, None, None).expect("second delta");
    let _ = conn.stream.flush();
    drop(conn);

    let reply = read_reply(client);
    let events: Vec<&str> = reply.split("data: ").skip(1).collect();
    assert_eq!(events.len(), 2, "two deltas, two events: {reply}");
    let ids: Vec<String> = events
        .iter()
        .map(|e| serde_json::from_str::<serde_json::Value>(e.trim()))
        .map(|v| v.expect("chunk parses")["id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(ids.len(), 2);
    assert_eq!(ids[0], ids[1], "both deltas share the request id");
    let first: serde_json::Value =
        serde_json::from_str(events[0].trim()).expect("first chunk parses");
    assert_eq!(
        first["choices"][0]["delta"]["role"], "assistant",
        "the first delta says who is speaking"
    );
    let second: serde_json::Value =
        serde_json::from_str(events[1].trim()).expect("second chunk parses");
    assert!(
        second["choices"][0]["delta"].get("role").is_none(),
        "only the first delta carries the role"
    );
}

#[test]
fn an_empty_completion_still_carries_the_role() {
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE headers");
    let meta = ChunkMeta::new("m");
    let resp = serde_json::json!({"choices": [{"finish_reason": "length"}]});
    write_sse_tail(&mut conn.stream, &resp, &meta, false, false, false, false);
    reply_done(&mut conn.stream);
    drop(conn);

    let reply = read_reply(client);
    let role_chunk = reply
        .split("data: ")
        .find(|e| e.contains("\"role\":\"assistant\""))
        .unwrap_or_else(|| panic!("a role-only chunk must precede the finish: {reply}"));
    let parsed: serde_json::Value =
        serde_json::from_str(role_chunk.trim()).expect("the role chunk is JSON");
    assert!(
        parsed["choices"][0]["delta"].get("content").is_none(),
        "the catch-up chunk carries only the role: {parsed}"
    );
}

#[test]
fn wrong_typed_controls_are_refused_not_silently_defaulted() {
    for (name, bad) in [
        ("n", serde_json::json!("4")),
        ("max_tokens", serde_json::json!("8")),
        ("temperature", serde_json::json!("0.7")),
        ("frequency_penalty", serde_json::json!("0.5")),
        ("stream", serde_json::json!("yes")),
        ("stop", serde_json::json!(7)),
        // Found live on GPU (BRIEF-API-GPU row 4): a stringly "true"
        // slipped past the `== Some(true)` refusal and was silently read
        // as the neutral default.
        ("ignore_eos", serde_json::json!("true")),
        ("ignore_eos", serde_json::json!(1)),
        ("continue_final_message", serde_json::json!("false")),
        ("tools", serde_json::json!({"type": "function"})),
        ("tool_choice", serde_json::json!(3)),
        ("tool_choice", serde_json::json!(true)),
        ("parallel_tool_calls", serde_json::json!("true")),
    ] {
        let req = serde_json::json!({"messages": [], name: bad.clone()});
        let errors = request_control_errors(&req);
        assert!(
            errors
                .iter()
                .any(|e| e.contains(name) && e.contains("must be")),
            "{name} with a wrong type must be refused by name: {errors:?}"
        );
    }
    // Correctly typed values still pass the type gate.
    let req = serde_json::json!({
        "messages": [],
        "n": 1,
        "max_tokens": 8,
        "temperature": 0.7,
        "stream": false,
        "stop": ["\n"],
        "ignore_eos": false,
        "continue_final_message": false,
    });
    assert!(request_control_errors(&req).is_empty());
}
#[test]
fn the_usage_chunk_is_sent_only_when_asked_for() {
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE headers");
    let meta = ChunkMeta::new("m");
    let resp = serde_json::json!({
        "choices": [{"finish_reason": "length"}],
        "usage": {"completion_tokens": 2}
    });
    write_sse_tail(&mut conn.stream, &resp, &meta, true, false, false, false);
    reply_done(&mut conn.stream);
    drop(conn);
    let reply = read_reply(client);
    assert!(reply.contains("\"finish_reason\":\"length\""));
    assert!(!reply.contains("usage"), "no ask, no usage chunk: {reply}");
}
