use super::*;
use crate::serve::tests::{char_tokenizer, native_qwen_frontend, replay_serving};

#[test]
fn chat_reply_wire_matches_chat_reply_across_tools_native_and_plain() {
    let mut tools = Vec::new();
    for i in 0..8usize {
        tools.push(serde_json::json!({
            "type": "function",
            "function": {
                "name": format!("tool_{i}"),
                "description": format!("Description for tool {i}"),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "count": {"type": "integer"},
                        "query": {"type": "string"}
                    },
                    "required": ["query"],
                    "additionalProperties": false
                }
            }
        }));
    }
    let tools_req = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "tools": tools,
        "tool_choice": "auto",
        "max_tokens": 64
    });
    let plain_req = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "stop": ["STOP"],
        "max_tokens": 64
    });

    let legacy_call = r#"{"name":"tool_0","arguments":{"query":"hello","count":3}}"#;
    let qwen_call = concat!(
        "<tool_call>\n<function=tool_0>\n<parameter=query>\nhello\n</parameter>\n",
        "<parameter=count>\n3\n</parameter>\n</function>\n</tool_call>"
    );
    let qwen_think_text = "thinking</think>\nfinal answer";
    let plain_stop = "hello world STOP tail";
    let plain_no_stop = "hello world plain";
    let corpus = format!("{legacy_call}{qwen_call}{qwen_think_text}{plain_stop}{plain_no_stop}");
    let (tokenizer, ids) = char_tokenizer(&corpus);
    let encode = |s: &str| -> Vec<u32> { s.chars().map(|c| ids[&c]).collect() };

    let plain_serving = replay_serving(false, &[], true);
    let mut native_serving = replay_serving(false, &[], true);
    native_serving.chat = native_qwen_frontend();
    native_serving.render.enable_thinking = Some(true);

    let resume = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 0,
        snapshot_slot: 0,
        generation: 1,
        page_base: 0,
    };
    let prompt = [0u32, 1, 2];
    let media = crate::modality::MediaSpans::default();
    let stamp = RequestStamp::from_headers("x-ember-request-stamp: 67000000.abcdef\r\n");

    let cases: Vec<(&str, &Serving, &serde_json::Value, Vec<u32>, bool)> = vec![
        (
            "legacy_tool_call",
            &plain_serving,
            &tools_req,
            encode(legacy_call),
            true,
        ),
        (
            "native_text_stop",
            &native_serving,
            &tools_req,
            encode(plain_no_stop),
            true,
        ),
        (
            "native_text_len",
            &native_serving,
            &tools_req,
            encode(plain_no_stop),
            false,
        ),
        (
            "native_call_stop",
            &native_serving,
            &tools_req,
            encode(qwen_call),
            true,
        ),
        (
            "native_call_len",
            &native_serving,
            &tools_req,
            encode(qwen_call),
            false,
        ),
        (
            "native_think",
            &native_serving,
            &tools_req,
            encode(qwen_think_text),
            true,
        ),
        (
            "plain_stop",
            &plain_serving,
            &plain_req,
            encode(plain_stop),
            true,
        ),
        (
            "plain_no_stop",
            &plain_serving,
            &plain_req,
            encode(plain_no_stop),
            true,
        ),
    ];

    for (label, serving, req, out, stopped_by_id) in cases {
        let full = chat_reply(
            serving,
            &tokenizer,
            req,
            "chatcmpl-parity",
            &stamp,
            &prompt,
            &out,
            &resume,
            stopped_by_id,
            EosPolicy::default(),
            out.len(),
            None,
            &[],
            0.0,
            &media,
        )
        .unwrap_or_else(|e| panic!("{label} full: {e}"));
        let config = serving.chat.native_format().and_then(|format| {
            let mut plan = crate::grammar_serve::tool_plan(req).unwrap()?;
            let frame = native_choice_frame(&serving.chat, &serving.render, &plan, req).unwrap();
            plan.constraining()
                .then(|| Arc::new(native_parser_config_take_schemas(&mut plan, format, frame)))
        });
        let wire = chat_reply_wire(
            serving,
            &tokenizer,
            req,
            "chatcmpl-parity",
            &stamp,
            &prompt,
            &out,
            &resume,
            stopped_by_id,
            EosPolicy::default(),
            out.len(),
            None,
            &[],
            0.0,
            &media,
            config,
            false,
        )
        .unwrap_or_else(|e| panic!("{label} wire: {e}"));
        assert_eq!(wire.body.to_string(), full.body.to_string(), "{label} body");
        assert_eq!(
            wire.stopped_by_string, full.stopped_by_string,
            "{label} stop"
        );
        assert_eq!(wire.anomaly, full.anomaly, "{label} anomaly");
    }
}

#[test]
fn streamed_finish_reuses_incremental_decode_and_parser_with_exact_parity() {
    let mut tools = Vec::new();
    for i in 0..4usize {
        tools.push(serde_json::json!({
            "type": "function",
            "function": {
                "name": format!("tool_{i}"),
                "description": format!("Description for tool {i}"),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "count": {"type": "integer"},
                        "query": {"type": "string"}
                    },
                    "required": ["query"],
                    "additionalProperties": false
                }
            }
        }));
    }
    let tools_req = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "tools": tools,
        "tool_choice": "auto",
        "stop": ["STOP"],
        "max_tokens": 256
    });
    let plain_req = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "stop": ["STOP"],
        "max_tokens": 256
    });

    let think_call = concat!(
        "plan step 1 and 2</think>\nSure, checking now.\n",
        "<tool_call>\n<function=tool_0>\n<parameter=query>\nhello world\n</parameter>\n",
        "<parameter=count>\n7\n</parameter>\n</function>\n</tool_call>"
    );
    let think_call_only = concat!(
        "brief thought</think>\n",
        "<tool_call>\n<function=tool_1>\n<parameter=query>\nonly call\n</parameter>\n",
        "</function>\n</tool_call>"
    );
    let unclosed_think_call = concat!(
        "unclosed thought before call",
        "<tool_call>\n<function=tool_0>\n<parameter=query>\nlate\n</parameter>\n",
        "</function>\n</tool_call>"
    );
    let think_prose_stop = "deep thoughts</think>\nanswer text STOP trailing";
    let capped_partial_call = concat!(
        "thinking</think>\n",
        "<tool_call>\n<function=tool_0>\n<parameter=query>\nhalf"
    );
    let unclosed_think_only = "only thinking with no close";
    let plain_prose = "reasoning block</think>\nplain final answer";
    let plain_stop = "reasoning block</think>\nhello STOP world";
    let corpus = format!(
        "{think_call}{think_call_only}{unclosed_think_call}{think_prose_stop}\
         {capped_partial_call}{unclosed_think_only}{plain_prose}{plain_stop}"
    );
    let (tokenizer, ids) = char_tokenizer(&corpus);
    let encode = |s: &str| -> Vec<u32> { s.chars().map(|c| ids[&c]).collect() };

    let plain_serving = replay_serving(false, &[], true);
    let mut native_serving = replay_serving(false, &[], true);
    native_serving.chat = native_qwen_frontend();
    native_serving.render.enable_thinking = Some(true);

    let resume = crate::contract_stage::Resume {
        prefix_len: 16,
        prefix_slot: 0,
        snapshot_slot: 0,
        generation: 1,
        page_base: 0,
    };
    let prompt = [0u32, 1, 2];
    let media = crate::modality::MediaSpans::default();
    let stamp = RequestStamp::from_headers("x-ember-request-stamp: 67000000.abcdef\r\n");
    let meta = ChunkMeta {
        id: "chatcmpl-stream-parity".into(),
        model: native_serving.model_id.clone(),
        created: stamp.created(),
    };

    let mut plan = crate::grammar_serve::tool_plan(&tools_req)
        .unwrap()
        .unwrap();
    let frame = native_choice_frame(
        &native_serving.chat,
        &native_serving.render,
        &plan,
        &tools_req,
    )
    .unwrap();
    let config = Arc::new(native_parser_config_take_schemas(
        &mut plan,
        native_serving.chat.native_format().unwrap(),
        frame,
    ));

    let native_cases: [(&str, &str, bool); 7] = [
        ("think_call_prose", think_call, true),
        ("think_call_only", think_call_only, true),
        ("unclosed_think_call", unclosed_think_call, true),
        ("think_prose_stop", think_prose_stop, true),
        ("capped_partial_call", capped_partial_call, false),
        ("unclosed_think_only", unclosed_think_only, false),
        ("empty_native", "", true),
    ];

    for (label, text, stopped_by_id) in native_cases {
        let out = encode(text);
        let cold = chat_reply_wire(
            &native_serving,
            &tokenizer,
            &tools_req,
            &meta.id,
            &stamp,
            &prompt,
            &out,
            &resume,
            stopped_by_id,
            EosPolicy::default(),
            out.len(),
            None,
            &[],
            0.25,
            &media,
            Some(Arc::clone(&config)),
            false,
        )
        .unwrap_or_else(|e| panic!("{label} cold: {e}"));

        let drive_stream = || {
            let mut stream = Some(NativeStream::new(Arc::clone(&config), &meta.id));
            let mut role = false;
            let mut saw_tool = false;
            let mut wire = Vec::new();
            for n in (0..out.len()).step_by(5).chain([out.len()]) {
                let end = (n + 5).min(out.len());
                let finalizing = n == out.len();
                let _ = super::native::stream_single_request_native(
                    &mut wire,
                    &tools_req,
                    &out[..end],
                    false,
                    &mut stream,
                    true,
                    &mut role,
                    &meta,
                    &tokenizer,
                    finalizing,
                    !stopped_by_id,
                    &mut saw_tool,
                    None,
                )
                .unwrap_or_else(|e| panic!("{label} stream: {e}"));
            }
            (stream.unwrap(), saw_tool)
        };

        // 1) Full-body reuse matches cold bit-for-bit, and a second finish
        //    after parser consumption still matches via cold fallback.
        let (mut stream, _) = drive_stream();
        let cursors = stream.take_single_cursors().expect("single cursors");
        let reused_full = chat_reply_wire_streamed(
            &native_serving,
            &tokenizer,
            &tools_req,
            &meta.id,
            &stamp,
            &prompt,
            &out,
            &resume,
            stopped_by_id,
            EosPolicy::default(),
            out.len(),
            None,
            &[],
            0.25,
            &media,
            Some(Arc::clone(&config)),
            false,
            Some(StreamedFinish {
                publication: &cursors.publication,
                native: Some(&mut stream),
                reasoning_expected: true,
                cached_stops: Some(cursors.stops.as_slice()),
            }),
            None,
        )
        .unwrap_or_else(|e| panic!("{label} reused_full: {e}"));
        assert_eq!(
            reused_full.body.to_string(),
            cold.body.to_string(),
            "{label} reused_full body"
        );
        assert_eq!(reused_full.anomaly, cold.anomaly, "{label} anomaly");
        assert_eq!(
            reused_full.stopped_by_string, cold.stopped_by_string,
            "{label} stop"
        );
        assert_eq!(
            reused_full.tool_calls_count,
            crate::serve_log::reply_tool_calls(&cold.body),
            "{label} tool_calls_count"
        );
        assert_eq!(
            reused_full.frame_markers,
            super::native::reply_frame_markers(&cold.body),
            "{label} frame_markers"
        );
        // Second call after parser was consumed must fall back cleanly.
        let second_full = chat_reply_wire_streamed(
            &native_serving,
            &tokenizer,
            &tools_req,
            &meta.id,
            &stamp,
            &prompt,
            &out,
            &resume,
            stopped_by_id,
            EosPolicy::default(),
            out.len(),
            None,
            &[],
            0.25,
            &media,
            Some(Arc::clone(&config)),
            false,
            Some(StreamedFinish {
                publication: &cursors.publication,
                native: Some(&mut stream),
                reasoning_expected: true,
                cached_stops: Some(cursors.stops.as_slice()),
            }),
            None,
        )
        .unwrap_or_else(|e| panic!("{label} second_full: {e}"));
        assert_eq!(
            second_full.body.to_string(),
            cold.body.to_string(),
            "{label} second_full body"
        );

        // 2) StreamTailMode SSE wire bytes & log counts match cold bit-for-bit
        //    for both include_usage=false and include_usage=true.
        for include_usage in [false, true] {
            for continuous_usage in [false, true] {
                let (mut stream, saw_tool) = drive_stream();
                let cursors = stream.take_single_cursors().expect("single cursors");
                let tail_reply = chat_reply_wire_streamed(
                    &native_serving,
                    &tokenizer,
                    &tools_req,
                    &meta.id,
                    &stamp,
                    &prompt,
                    &out,
                    &resume,
                    stopped_by_id,
                    EosPolicy::default(),
                    out.len(),
                    None,
                    &[],
                    0.25,
                    &media,
                    Some(Arc::clone(&config)),
                    false,
                    Some(StreamedFinish {
                        publication: &cursors.publication,
                        native: Some(&mut stream),
                        reasoning_expected: true,
                        cached_stops: Some(cursors.stops.as_slice()),
                    }),
                    Some(StreamTailMode {
                        include_usage,
                        tool_streamed: saw_tool,
                    }),
                )
                .unwrap_or_else(|e| panic!("{label} tail: {e}"));
                assert_eq!(
                    tail_reply.tool_calls_count,
                    crate::serve_log::reply_tool_calls(&cold.body),
                    "{label} tail tool_calls"
                );
                assert_eq!(
                    tail_reply.frame_markers,
                    super::native::reply_frame_markers(&cold.body),
                    "{label} tail frame_markers"
                );
                assert_eq!(
                    crate::serve_log::reply_reasoning_tokens(&tail_reply.body),
                    crate::serve_log::reply_reasoning_tokens(&cold.body),
                    "{label} tail reasoning_tokens"
                );
                assert_eq!(tail_reply.anomaly, cold.anomaly, "{label} tail anomaly");
                assert_eq!(
                    tail_reply.stopped_by_string, cold.stopped_by_string,
                    "{label} tail stop"
                );
                let mut cold_sse = Vec::new();
                let mut fast_sse = Vec::new();
                write_sse_tail(
                    &mut cold_sse,
                    &cold.body,
                    &meta,
                    true,
                    include_usage,
                    continuous_usage,
                    saw_tool,
                );
                write_sse_tail(
                    &mut fast_sse,
                    &tail_reply.body,
                    &meta,
                    true,
                    include_usage,
                    continuous_usage,
                    saw_tool,
                );
                assert_eq!(
                    fast_sse, cold_sse,
                    "{label} sse include_usage={include_usage} cont={continuous_usage}"
                );
            }
        }
    }

    // 3) Plain non-native streaming turns (thinking + prose, thinking + stop).
    for (label, text, stopped_by_id) in [
        ("plain_prose", plain_prose, true),
        ("plain_stop", plain_stop, false),
    ] {
        let out = encode(text);
        let cold = chat_reply_wire(
            &plain_serving,
            &tokenizer,
            &plain_req,
            &meta.id,
            &stamp,
            &prompt,
            &out,
            &resume,
            stopped_by_id,
            EosPolicy::default(),
            out.len(),
            None,
            &[],
            0.25,
            &media,
            None,
            false,
        )
        .unwrap();
        let mut pub_state = PublicationState::default();
        let stops = stop_strings(&plain_req);
        pub_state.cached_stops = Some(stops.clone());
        pub_state.visible.ingest(&tokenizer, &out, true).unwrap();
        let state = pub_state
            .answer
            .update(&tokenizer, &out, pub_state.visible.text(), true)
            .unwrap();
        pub_state
            .stops
            .cut(pub_state.visible.text(), &stops, state.start);

        let fast = chat_reply_wire_streamed(
            &plain_serving,
            &tokenizer,
            &plain_req,
            &meta.id,
            &stamp,
            &prompt,
            &out,
            &resume,
            stopped_by_id,
            EosPolicy::default(),
            out.len(),
            None,
            &[],
            0.25,
            &media,
            None,
            false,
            Some(StreamedFinish {
                publication: &pub_state,
                native: None,
                reasoning_expected: false,
                cached_stops: pub_state.cached_stops.as_deref(),
            }),
            Some(StreamTailMode {
                include_usage: true,
                tool_streamed: false,
            }),
        )
        .unwrap();
        assert_eq!(fast.tool_calls_count, 0);
        assert_eq!(
            fast.frame_markers,
            super::native::reply_frame_markers(&cold.body)
        );
        assert_eq!(
            crate::serve_log::reply_reasoning_tokens(&fast.body),
            crate::serve_log::reply_reasoning_tokens(&cold.body),
        );
        let mut cold_sse = Vec::new();
        let mut fast_sse = Vec::new();
        write_sse_tail(&mut cold_sse, &cold.body, &meta, true, true, false, false);
        write_sse_tail(&mut fast_sse, &fast.body, &meta, true, true, false, false);
        assert_eq!(fast_sse, cold_sse, "{label} plain sse parity");
    }
}

#[test]
fn retracted_visible_text_never_reuses_stale_stream_decode() {
    let (tokenizer, ids) = char_tokenizer("hello STOP tail");
    let full: Vec<u32> = "hello STOP tail".chars().map(|c| ids[&c]).collect();
    let truncated: Vec<u32> = "hello ".chars().map(|c| ids[&c]).collect();

    let mut visible = IncrementalVisibleText::default();
    visible.ingest(&tokenizer, &full, false).unwrap();
    // Simulate host-stop truncating `out` after streaming saw a longer slice.
    visible.ingest(&tokenizer, &truncated, true).unwrap();
    assert!(!visible.matches_finalized(&truncated, false));
    assert!(!visible.matches_finalized(&truncated, true));

    let serving = replay_serving(false, &[], true);
    let req = serde_json::json!({"messages": [{"role": "user", "content": "hi"}]});
    let resume = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 0,
        snapshot_slot: 0,
        generation: 1,
        page_base: 0,
    };
    let stamp = RequestStamp::from_headers("x-ember-request-stamp: 67000000.abcdef\r\n");
    let media = crate::modality::MediaSpans::default();
    let pub_state = PublicationState {
        visible,
        ..PublicationState::default()
    };
    let reply = chat_reply_wire_streamed(
        &serving,
        &tokenizer,
        &req,
        "chatcmpl-retract",
        &stamp,
        &[0],
        &truncated,
        &resume,
        true,
        EosPolicy::default(),
        truncated.len(),
        None,
        &[],
        0.0,
        &media,
        None,
        false,
        Some(StreamedFinish {
            publication: &pub_state,
            native: None,
            reasoning_expected: false,
            cached_stops: None,
        }),
        None,
    )
    .unwrap();
    assert_eq!(reply.body["choices"][0]["message"]["content"], "hello ");
}
