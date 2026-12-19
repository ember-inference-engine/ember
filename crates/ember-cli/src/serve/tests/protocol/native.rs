//! Native tool-call replies and their streamed/buffered publication, moved out of protocol.rs.
use super::*;

const TWO_CALLS: &str = "<tool_call>\n<function=lookup>\n<parameter=query>\na\n</parameter>\n</function>\n</tool_call>\n\
                         <tool_call>\n<function=compute>\n<parameter=expression>\n1+1\n</parameter>\n</function>\n</tool_call>";

#[test]
fn native_buffered_reply_keeps_parallel_calls_with_unique_ids() {
    let (finish, message, text) = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        TWO_CALLS,
        None,
        true,
        false,
        "resp",
        ChoiceFrame::Open,
    )
    .expect("native reply")
    .expect("native plan");
    assert_eq!(finish, "tool_calls");
    assert!(text.is_empty());
    assert_eq!(message["content"], serde_json::Value::Null);
    let calls = message["tool_calls"].as_array().expect("calls");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0]["function"]["name"], "lookup");
    assert_eq!(calls[0]["function"]["arguments"], "{\"query\":\"a\"}");
    assert_eq!(calls[1]["function"]["name"], "compute");
    let ids: std::collections::HashSet<_> = calls
        .iter()
        .map(|call| call["id"].as_str().expect("id"))
        .collect();
    assert_eq!(ids.len(), 2, "ids are unique");
    for (index, call) in calls.iter().enumerate() {
        assert_eq!(call["id"], format!("call_resp_{index}"));
    }
}

#[test]
fn native_long_response_call_ids_match_buffered_capped_and_streamed() {
    let partial = &TWO_CALLS[..TWO_CALLS.rfind("\n</parameter>").unwrap()];
    let frontend = native_qwen_frontend();
    let request = native_tool_request(true, "auto");
    let plan = crate::grammar_serve::tool_plan(&request).unwrap().unwrap();
    let config = native_parser_config(&plan, frontend.native_format().unwrap(), ChoiceFrame::Open);
    let (tokenizer, char_ids) = char_tokenizer(TWO_CALLS);
    let mut unique = std::collections::HashSet::new();

    // TP4 response identities share the epoch and wave; only the last lane digit differs.
    for lane in [0, 1] {
        let response_id = format!("chatcmpl-ember-0123456789abcdef0000000000000001{lane:08x}");
        let mut complete_ids = Vec::new();
        for (fixture, capped) in [(TWO_CALLS, false), (partial, true)] {
            let (finish, message, _) = native_tool_reply(
                &frontend,
                &request,
                fixture,
                None,
                !capped,
                false,
                &response_id,
                ChoiceFrame::Open,
            )
            .unwrap()
            .unwrap();
            assert_eq!(finish, if capped { "length" } else { "tool_calls" });
            let calls = message["tool_calls"].as_array().expect("parallel calls");
            assert_eq!(calls.len(), 2);
            if capped {
                let args = calls[1]["function"]["arguments"].as_str().unwrap();
                let complete = r#"{"expression":"1+1"}"#;
                assert!(
                    !args.is_empty() && args.len() < complete.len() && complete.starts_with(args)
                );
            }

            let (conn, client) = pair();
            let mut live = test_live(conn);
            live.req = request.clone().into();
            live.chunk.id = response_id.clone();
            live.native = Some(NativeStream::new(config.clone(), &response_id));
            live.out = fixture.chars().map(|ch| char_ids[&ch]).collect();
            live.generated = live.out.len();
            live.budget = live.generated as u32 + u32::from(!capped);
            stream_native_delta(&mut live, &tokenizer, true).expect("native stream");
            drop(live);

            let frames = data_frames(&read_reply(client));
            let begins: Vec<_> = frames
                .iter()
                .filter_map(|frame| frame["choices"][0]["delta"]["tool_calls"].as_array())
                .flatten()
                .filter(|call| call.get("id").is_some())
                .collect();
            assert_eq!(begins.len(), calls.len());
            for (index, (begin, call)) in begins.iter().zip(calls).enumerate() {
                assert_eq!(begin["index"], index);
                assert_eq!(begin["id"], call["id"], "SSE and buffered IDs differ");
                let id = call["id"].as_str().expect("tool call ID");
                assert!(!id.is_empty() && id.len() <= 40, "invalid wire ID: {id}");
                if capped {
                    assert_eq!(id, complete_ids[index], "the cap must not change the ID");
                } else {
                    assert!(unique.insert(id.to_owned()), "duplicate wire ID: {id}");
                    complete_ids.push(id.to_owned());
                }
            }
        }
    }
}

#[test]
fn native_finish_reason_tracks_stop_eos_and_cap() {
    let front = native_qwen_frontend();
    let request = native_tool_request(true, "auto");
    // EOS, a client stop, and the cap: a complete call stays executable.
    for (stopped, stop_hit) in [(true, false), (false, true), (false, false)] {
        let (finish, _, _) = native_tool_reply(
            &front,
            &request,
            qwen_one_call(),
            None,
            stopped,
            stop_hit,
            "r",
            ChoiceFrame::Open,
        )
        .unwrap()
        .unwrap();
        assert_eq!(finish, "tool_calls", "stopped {stopped} stop {stop_hit}");
    }
}

#[test]
fn native_eos_inside_a_call_is_a_partial_call_with_length() {
    let partial = "<tool_call>\n<function=lookup>\n<parameter=query>\nx\n</parameter>\n</function>";
    let reply = native_tool_reply_observed(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        partial,
        None,
        true,
        false,
        "r",
        ChoiceFrame::Open,
    )
    .expect("an unclosed declared frame is the published call prefix")
    .expect("native plan");
    assert_eq!(reply.finish, "length");
    assert_eq!(
        reply.anomaly,
        Some(ember_core::tool_parser::NativeAnomaly::StoppedIncompleteCall)
    );
    let calls = reply.message["tool_calls"].as_array().expect("the call");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["name"], "lookup");
}

#[test]
fn native_eos_after_only_a_frame_opener_keeps_the_typed_refusal() {
    let opener = "<tool_call>";
    let error = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        opener,
        None,
        true,
        false,
        "resp",
        ChoiceFrame::Open,
    )
    .expect_err("an opener alone published no call to recover");
    let refusal = error
        .downcast_ref::<NativeToolRefusal>()
        .expect("typed refusal");
    assert_eq!(refusal.status, 500);
    assert_eq!(refusal.code, "native_tool_frame_malformed");
    assert_eq!(refusal.raw_completion.as_deref(), Some(opener));
}

#[test]
fn native_stopped_wire_reply_matches_schema_typed_sse_argument_prefix() {
    let fixture = "<tool_call>\n<function=lookup>\n<parameter=flag>\nTrue\n</parameter>";
    let (tokenizer, char_ids) = char_tokenizer(fixture);
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.req = native_tool_request(true, "auto").into();
    std::sync::Arc::get_mut(&mut live.req).unwrap()["tools"][0]["function"]["parameters"]["properties"] =
        serde_json::json!({"flag": {"type": "boolean"}});
    let mut serving = replay_serving(false, &[], false);
    serving.chat = native_qwen_frontend();
    let plan = crate::grammar_serve::tool_plan(&live.req).unwrap().unwrap();
    let config = native_parser_config(
        &plan,
        serving.chat.native_format().unwrap(),
        ChoiceFrame::Open,
    );
    live.native = Some(NativeStream::new(config, "resp"));
    let (prefix, parameter) = fixture.split_at(fixture.find("True").unwrap());
    for part in [prefix, parameter] {
        live.out.extend(part.chars().map(|ch| char_ids[&ch]));
        stream_native_delta(&mut live, &tokenizer, false).expect("incremental publication");
    }
    stream_native_delta(&mut live, &tokenizer, true).expect("final publication");
    let wire = chat_reply_wire(
        &serving,
        &tokenizer,
        &live.req,
        "resp",
        &live.stamp,
        &live.ids,
        &live.out,
        &live.resume,
        true,
        live.eos,
        live.out.len(),
        None,
        &[],
        0.0,
        &crate::modality::MediaSpans::default(),
        live.native.as_ref().map(|s| s.parser.shared_config()),
        live.reasoning_expected,
    )
    .expect("buffered EOS after the parameter closed");
    drop(live);
    let (_, streamed, _) = super::super::native::native_sse_channels(&read_reply(client));
    assert_eq!(
        streamed,
        [r#"{"flag":true"#],
        "no quotes or invented closing brace"
    );
    let choice = &wire.body["choices"][0];
    assert_eq!(choice["finish_reason"], "length");
    let calls = choice["message"]["tool_calls"]
        .as_array()
        .expect("published call");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["name"], "lookup");
    assert_eq!(calls[0]["function"]["arguments"], streamed[0]);
    assert_eq!(
        wire.anomaly,
        Some(ember_core::tool_parser::NativeAnomaly::StoppedIncompleteCall)
    );
}

#[test]
fn buffered_dsml_preserves_plain_sibling_text_but_rejects_a_real_duplicate() {
    const PREAMBLE: &str = "consider <｜DSML｜ calls> as text";
    const OPEN: &str = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">A";
    const SIBLING: &str = "</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"q\" string=\"true\">";
    const CLOSE: &str = "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let (tokenizer, _) = replay_tokenizer();
    let plain = |text: &str| -> Vec<u32> {
        text.chars()
            .flat_map(|ch| tokenizer.encode(ch.encode_utf8(&mut [0; 4])).unwrap())
            .collect()
    };
    let reply = |real_sibling: bool, with_close: bool, stop: &str| {
        let mut ids = plain(PREAMBLE);
        if with_close {
            ids.extend(plain("</think>\n\n"));
        }
        ids.extend(tokenizer.encode(OPEN).unwrap());
        ids.extend(if real_sibling {
            tokenizer.encode(SIBLING).unwrap()
        } else {
            plain(SIBLING)
        });
        ids.extend(tokenizer.encode(&format!("BC{CLOSE}STOP tail")).unwrap());
        let mut serving = replay_dsv41_serving(&ids, true);
        serving.backed.as_mut().unwrap().pages = 256;
        let body = serde_json::json!({
            "messages": [{"role": "user", "content": "look it up"}],
            "tools": [{"type":"function","function":{"name":"lookup","parameters":{
                "type":"object","properties":{"q":{"type":"string"}}}}}],
            "thinking": {"type": "enabled"},
            "max_tokens": 400, "stop": stop
        });
        let (server, client) = pair();
        let _ = serving.handle(
            server.stream,
            "POST".into(),
            "/v1/chat/completions".into(),
            serde_json::to_vec(&body).unwrap(),
            String::new(),
            Some(std::time::Instant::now()),
        );
        read_reply(client)
    };

    let complete = reply(false, true, "STOP");
    assert!(
        status_line(&complete).starts_with("HTTP/1.1 200"),
        "{complete}"
    );
    let choice = &json_body(&complete)["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    let message = &choice["message"];
    assert_eq!(message["reasoning_content"], PREAMBLE);
    assert!(message["content"].is_null());
    let calls = message["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["name"], "lookup");
    let args: serde_json::Value =
        serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, serde_json::json!({"q":format!("A{SIBLING}BC")}));

    // Without a reasoning close only the real opener ends the preamble.
    // Stopping inside the value must replay its literal bytes, not its tags.
    let partial = reply(false, false, "C</");
    assert!(
        status_line(&partial).starts_with("HTTP/1.1 200"),
        "{partial}"
    );
    let choice = &json_body(&partial)["choices"][0];
    assert_eq!(choice["finish_reason"], "length");
    assert_eq!(choice["message"]["reasoning_content"], PREAMBLE);
    let args = &choice["message"]["tool_calls"][0]["function"]["arguments"];
    let quoted = serde_json::to_string(&format!("A{SIBLING}B")).unwrap();
    assert_eq!(
        args.as_str().unwrap(),
        format!("{{\"q\": {}", &quoted[..quoted.len() - 1])
    );

    let duplicate = reply(true, true, "STOP");
    assert!(
        status_line(&duplicate).starts_with("HTTP/1.1 500"),
        "{duplicate}"
    );
    let error = &json_body(&duplicate)["error"];
    assert_eq!(error["code"], "native_tool_frame_malformed");
    assert!(error["message"]
        .as_str()
        .unwrap()
        .contains("duplicate parameter"));
}

/// A client stop can cut inside a native tool call. The surviving fragment is
/// the same partial call the cap publishes, with the truncation reason; the
/// started stream is not retried as a 500.
#[test]
fn native_stop_inside_a_call_is_a_partial_call_with_length() {
    let partial = "<tool_call>\n<function=lookup>\n<parameter=query>\nx";
    let reply = native_tool_reply_observed(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        partial,
        None,
        false,
        true,
        "r",
        ChoiceFrame::Open,
    )
    .expect("a stop-truncated declared frame is a partial call")
    .expect("native plan");
    assert_eq!(reply.finish, "length");
    assert_eq!(
        reply.anomaly,
        Some(ember_core::tool_parser::NativeAnomaly::StoppedIncompleteCall)
    );
}

#[test]
fn native_cap_inside_a_call_is_length_with_the_partial_call() {
    let partial = "<tool_call>\n<function=lookup>\n<parameter=query>\nx";
    let (finish, message, _) = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        partial,
        None,
        false,
        false,
        "r",
        ChoiceFrame::Open,
    )
    .unwrap()
    .unwrap();
    assert_eq!(finish, "length");
    assert_eq!(message["content"], serde_json::Value::Null);
    let calls = message["tool_calls"].as_array().expect("the partial call");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["name"], "lookup");
    // The stream published the object open, the key and the colon; the
    // value itself was still being parsed, so it was never published.
    assert_eq!(calls[0]["function"]["arguments"], "{\"query\":");
    assert!(!message.to_string().contains("<tool_call>"));
}

#[test]
fn native_cap_keeps_a_prose_answer() {
    let (finish, message, text) = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        "plain prose",
        None,
        false,
        false,
        "r",
        ChoiceFrame::Open,
    )
    .unwrap()
    .unwrap();
    assert_eq!(finish, "length");
    assert_eq!(message["content"], "plain prose");
    assert_eq!(text, "plain prose");
    assert!(message.get("tool_calls").is_none());
}

#[test]
fn native_parallel_opt_out_keeps_the_first_call_and_refusals_are_typed() {
    // Official #333: `parallel_tool_calls: false` discards the second call
    // and completes normally with the first.
    let two = format!("{}\n{}", qwen_one_call(), qwen_one_call());
    let (finish, message, _) = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(false, "auto"),
        &two,
        None,
        true,
        false,
        "r",
        ChoiceFrame::Open,
    )
    .expect("parallel false keeps the first call")
    .expect("native plan");
    assert_eq!(finish, "tool_calls");
    let calls = message["tool_calls"].as_array().expect("tool_calls");
    assert_eq!(calls.len(), 1, "{message}");
    assert_eq!(calls[0]["function"]["name"], "lookup");

    let wrong = "<tool_call>\n<function=missing__lookup>\n<parameter=query>\nx\n</parameter>\n</function>\n</tool_call>";
    let reply = native_tool_reply_observed(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        wrong,
        None,
        true,
        false,
        "r",
        ChoiceFrame::Open,
    )
    .expect("auto publishes an undeclared frame as text")
    .expect("native plan");
    assert_eq!(reply.finish, "stop");
    assert_eq!(
        reply.anomaly,
        Some(ember_core::tool_parser::NativeAnomaly::UndeclaredFrameAsText)
    );
    assert!(
        reply.message.get("tool_calls").is_none(),
        "an example is not a call: {}",
        reply.message
    );
    assert!(
        reply.message["content"]
            .as_str()
            .is_some_and(|content| content.contains("missing__lookup")),
        "the frame is content verbatim: {}",
        reply.message
    );

    // A forced choice still refuses the same output.
    let error = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "required"),
        wrong,
        None,
        true,
        false,
        "r",
        ChoiceFrame::Open,
    )
    .expect_err("required must refuse an undeclared name");
    let refusal = error
        .downcast_ref::<NativeToolRefusal>()
        .expect("a typed refusal");
    assert_eq!(refusal.code, "invalid_tool_call");
    assert!(
        refusal.message.contains("undeclared tool missing__lookup"),
        "{error}"
    );

    let error = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "required"),
        "plain prose",
        None,
        true,
        false,
        "r",
        ChoiceFrame::Open,
    )
    .expect_err("required zero calls must fail");
    assert_eq!(
        error
            .downcast_ref::<NativeToolRefusal>()
            .expect("a typed refusal")
            .code,
        NativeToolRefusal::unsatisfied().code
    );
}

#[test]
fn native_history_renders_through_the_glm_template_not_im_start() {
    let messages = vec![
        ember_core::Message::user("Find it"),
        ember_core::Message {
            role: "assistant".into(),
            content: String::new(),
            reasoning: None,
            tool_calls: vec![ember_core::chat::ToolCallMessage {
                id: Some("c1".into()),
                name: "lookup".into(),
                arguments: serde_json::json!({"query": "x"}),
            }],
            tool_call_id: None,
        },
        ember_core::Message {
            role: "tool".into(),
            content: "found".into(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: Some("c1".into()),
        },
    ];
    let rendered = native_glm_frontend()
        .render(&messages, None, &ember_core::RenderOptions::default())
        .expect("GLM history renders");
    assert!(rendered.starts_with("[gMASK]<sop>"), "{rendered}");
    assert!(rendered.contains("<|observation|>"), "{rendered}");
    assert!(
        rendered.contains(
            "<tool_call>lookup<arg_key>query</arg_key><arg_value>x</arg_value></tool_call>"
        ),
        "{rendered}"
    );
    assert!(!rendered.contains("<|im_start|>"), "{rendered}");
}

/// Review 2114: docs/114 §4's explicit `tools: []` refusal is the
/// `chat_input` check, extracted so it is executable without a device.
#[test]
fn chat_input_refuses_empty_tools_only_on_a_native_package() {
    let request = serde_json::json!({"tools": [], "tool_choice": "auto"});
    let plan = crate::grammar_serve::tool_plan(&request)
        .expect("neutral tools parse")
        .expect("neutral plan");
    assert!(plan.neutral());
    let refusal = native_empty_tools_refusal(Some(&plan), true)
        .expect_err("a native package must refuse an empty declaration");
    assert_eq!(
        refusal.message(),
        "tools must declare at least one function"
    );
    assert_eq!(refusal.code(), "invalid_request");
    assert!(
        native_empty_tools_refusal(Some(&plan), false).is_ok(),
        "a package with no tool surface keeps its capability refusal"
    );
    assert!(
        native_empty_tools_refusal(None, true).is_ok(),
        "a request with no tools key is not an empty declaration"
    );
}

/// Review 2114: `parallel_tool_calls: false` owns the first system turn.
#[test]
fn parallel_tool_calls_false_states_the_policy_in_the_first_system_turn() {
    let request = serde_json::json!({
        "tools": [{
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}}
        }],
        "parallel_tool_calls": false,
    });
    let plan = crate::grammar_serve::tool_plan(&request)
        .expect("tool plan")
        .expect("constraining plan");
    assert_eq!(plan.parallel, Some(false));

    let mut messages = vec![ember_core::Message::user("hi")];
    apply_native_parallel_policy(&mut messages, &plan);
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].role, "system");
    assert_eq!(messages[0].content, "Call at most one function.");
    assert_eq!(messages[1].role, "user");

    let mut with_system = vec![
        ember_core::Message::system("be brief"),
        ember_core::Message::user("hi"),
    ];
    apply_native_parallel_policy(&mut with_system, &plan);
    assert_eq!(with_system.len(), 2);
    assert_eq!(
        with_system[0].content,
        "Call at most one function.\n\nbe brief"
    );

    let parallel = serde_json::json!({
        "tools": [{
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}}
        }],
        "parallel_tool_calls": true,
    });
    let plan = crate::grammar_serve::tool_plan(&parallel)
        .expect("tool plan")
        .expect("constraining plan");
    let mut untouched = vec![ember_core::Message::user("hi")];
    apply_native_parallel_policy(&mut untouched, &plan);
    assert_eq!(untouched.len(), 1);
    assert_eq!(untouched[0].role, "user");
}

/// Review 2114 B2: the single-request sink used by `handle()` must own a
/// native lane. This drives that sink (not `chat_reply()`) with the exact
/// production parser configuration and asserts that no marker byte is
/// published as content, the argument fragments are incremental, and their
/// concatenation is byte-identical to the buffered call.
#[test]
fn handle_single_request_native_sse_is_incremental_without_markers() {
    let fixture = "<tool_call>\n<function=lookup>\n<parameter=query>\nx\n</parameter>\n\
                       <parameter=data>\n{\"a\":[1,true,null]}\n</parameter>\n\
                       <parameter=options>\n{\"scale\":1.5,\"nullable\":null}\n</parameter>\n\
                       </function>\n</tool_call>";
    let request = serde_json::json!({
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "data": {},
                        "options": {
                            "type": "object",
                            "properties": {
                                "scale": {"type": "number"},
                                "nullable": {"type": "string"}
                            }
                        }
                    }
                }
            }
        }],
        "tool_choice": "auto",
        "parallel_tool_calls": true,
    });
    let plan = crate::grammar_serve::tool_plan(&request)
        .expect("tool plan")
        .expect("constraining plan");
    let config = native_parser_config(
        &plan,
        ember_core::tool_parser::NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec!["<tool_call>".into()],
        },
        ChoiceFrame::Open,
    );
    assert!(
        config
            .schemas
            .as_ref()
            .is_some_and(|schemas| schemas.contains_key("lookup")),
        "the single-request lane uses the production schema map"
    );
    let (tokenizer, char_ids) = char_tokenizer(fixture);
    let ids: Vec<u32> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    let mut conn = conn;
    conn.begin_sse().expect("SSE headers");
    let chunk = ChunkMeta {
        id: "resp".into(),
        model: "test-model".into(),
        created: 0,
    };
    let mut native = Some(NativeStream::new(config, chunk.id.as_str()));
    let mut role_sent = false;
    let mut saw_tool = false;
    let mut out = Vec::new();
    for id in &ids {
        out.push(*id);
        assert!(
            stream_single_request_native(
                &mut conn.stream,
                &request,
                &out,
                false,
                &mut native,
                false,
                &mut role_sent,
                &chunk,
                &tokenizer,
                false,
                false,
                &mut saw_tool,
                None,
            )
            .expect("single-request native sink"),
            "a native lane must own every publication"
        );
    }
    assert!(
        stream_single_request_native(
            &mut conn.stream,
            &request,
            &out,
            false,
            &mut native,
            false,
            &mut role_sent,
            &chunk,
            &tokenizer,
            true,
            false,
            &mut saw_tool,
            None,
        )
        .expect("single-request native finalization"),
        "the final flush still belongs to the native lane"
    );
    assert!(
        native.as_ref().expect("lane").parser.is_complete(),
        "the fixture closes its call"
    );
    assert!(
        saw_tool,
        "the single-request sink reports the streamed ToolBegin"
    );
    let mut absent_native = None;
    let mut gated_role = false;
    let mut gated_saw_tool = false;
    assert!(
        !stream_single_request_native(
            &mut conn.stream,
            &request,
            &out,
            true,
            &mut absent_native,
            false,
            &mut gated_role,
            &chunk,
            &tokenizer,
            true,
            false,
            &mut gated_saw_tool,
            None,
        )
        .expect("legacy tool gate"),
        "a legacy JSON-grammar tool lane never enters the native sink"
    );

    let (_, buffered, _) = native_tool_reply(
        &native_qwen_frontend(),
        &request,
        fixture,
        None,
        true,
        false,
        "resp",
        ChoiceFrame::Open,
    )
    .expect("buffered native reply")
    .expect("native plan");
    let buffered_arguments = buffered["tool_calls"][0]["function"]["arguments"]
        .as_str()
        .expect("buffered arguments");
    assert_eq!(
        buffered_arguments,
        r#"{"query":"x","data":{"a":[1,true,null]},"options":{"scale":1.5,"nullable":"null"}}"#,
        "untyped nested JSON keeps its native type; explicit string null becomes \"null\""
    );

    // `handle()` suppresses the terminal blob when the native lane has
    // already published a ToolBegin. Emit the same tail here and assert it
    // does not repeat the call.
    let response = serde_json::json!({
        "choices": [{
            "finish_reason": "tool_calls",
            "message": buffered,
        }],
    });
    write_sse_tail(
        &mut conn.stream,
        &response,
        &chunk,
        role_sent,
        false,
        false,
        native.as_ref().is_some_and(|native| native.saw_tool),
    );
    reply_done(&mut conn.stream);
    drop(conn);

    let reply = read_reply(client);
    assert!(
        !reply.contains("<tool_call>") && !reply.contains("</tool_call>"),
        "no native marker byte may appear as content: {reply}"
    );
    let frames = data_frames(&reply);
    let mut arguments = String::new();
    let mut fragments = 0usize;
    let mut name = None;
    for frame in &frames {
        let Some(call) = frame["choices"][0]["delta"]["tool_calls"]
            .as_array()
            .and_then(|calls| calls.first())
        else {
            continue;
        };
        if let Some(part) = call["function"]["arguments"].as_str() {
            arguments.push_str(part);
            if !part.is_empty() {
                fragments += 1;
            }
        }
        if let Some(got) = call["function"]["name"].as_str() {
            name = Some(got.to_string());
        }
    }
    assert_eq!(name.as_deref(), Some("lookup"));
    assert_eq!(arguments, buffered_arguments);
    assert!(
        fragments >= 2,
        "single-request arguments are incremental, not one blob: {reply}"
    );
    assert!(
        !frames.iter().any(|frame| {
            frame["choices"][0]["delta"]["tool_calls"]
                .as_array()
                .is_some_and(|calls| {
                    calls.iter().any(|call| {
                        call["function"]["arguments"].as_str() == Some(buffered_arguments)
                    })
                })
        }),
        "the tail must not repeat the streamed call as one terminal blob: {reply}"
    );
    assert!(
        frames
            .iter()
            .any(|frame| { frame["choices"][0]["finish_reason"] == "tool_calls" }),
        "the single-request stream still carries the success finish: {reply}"
    );
    assert!(
        reply.contains("data: [DONE]"),
        "the single-request stream closes with [DONE]: {reply}"
    );
}

/// The fixed B2-T contract: a required no-call answer has already published
/// content, but the single-request finalizer must answer `chat_reply`'s
/// finish-time refusal with one typed terminal frame and no success tail.
#[test]
fn handle_single_request_required_no_call_has_one_terminal_error() {
    let request = native_tool_request(true, "required");
    let fixture = "plain prose";
    let mut forced = force_single_request_native(&request, fixture);
    assert!(!forced.native.saw_tool, "prose has no open tool frame");
    assert!(
        forced.native.parser.is_complete(),
        "the required contract is finish-only, so the incomplete guard misses this case"
    );
    let error = native_tool_reply(
        &native_qwen_frontend(),
        &request,
        fixture,
        None,
        true,
        false,
        "resp",
        ChoiceFrame::Open,
    )
    .expect_err("required choice with no call must fail at finish");
    assert!(
        error
            .to_string()
            .contains("required tool choice was not satisfied"),
        "{error}"
    );
    let mut metrics = Metrics::default();
    let mut context_dead = false;
    let reply_result = finish_single_request_chat_stream(
        &mut forced.conn,
        &mut metrics,
        &mut context_dead,
        Err(error),
        true,
        false,
        &forced.chunk,
        forced.role_sent,
        false,
        false,
        forced.native.saw_tool,
    );
    assert!(
        reply_result.is_err(),
        "the finish contract must fail the request"
    );
    drop(forced.conn);
    let reply = read_reply(forced.client);
    let frames = data_frames(&reply);
    let errors: Vec<_> = frames
        .iter()
        .filter(|frame| frame.get("error").is_some())
        .collect();
    assert_eq!(errors.len(), 1, "exactly one terminal error: {reply}");
    assert_eq!(
        errors[0]["error"]["code"], "tool_choice_unsatisfied",
        "{reply}"
    );
    let streamed: String = frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(
        streamed, fixture,
        "the prose was already published before the finish contract: {reply}"
    );
    assert!(
        !reply.contains("data: [DONE]"),
        "a failed stream has no success terminator: {reply}"
    );
    assert!(
        !frames.iter().any(|frame| {
            frame["choices"][0]
                .get("finish_reason")
                .is_some_and(|finish| !finish.is_null())
        }),
        "a failed stream has no success finish: {reply}"
    );
    assert!(
        !reply.contains("<tool_call>") && !reply.contains("</tool_call>"),
        "{reply}"
    );
    assert_eq!(metrics.errors, 1);
}

/// The selected-tool shape takes the same finish-only path as `required`.
#[test]
fn handle_single_request_selected_no_call_has_one_terminal_error() {
    let mut request = native_tool_request(true, "auto");
    request["tool_choice"] = serde_json::json!({
        "type": "function",
        "function": {"name": "lookup"},
    });
    let fixture = "plain prose";
    let mut forced = force_single_request_native(&request, fixture);
    assert!(!forced.native.saw_tool);
    assert!(forced.native.parser.is_complete());
    let error = native_tool_reply(
        &native_qwen_frontend(),
        &request,
        fixture,
        None,
        true,
        false,
        "resp",
        ChoiceFrame::Open,
    )
    .expect_err("selected tool with no call must fail at finish");
    assert!(
        error
            .to_string()
            .contains("required tool choice was not satisfied"),
        "{error}"
    );
    let mut metrics = Metrics::default();
    let mut context_dead = false;
    let reply_result = finish_single_request_chat_stream(
        &mut forced.conn,
        &mut metrics,
        &mut context_dead,
        Err(error),
        true,
        false,
        &forced.chunk,
        forced.role_sent,
        false,
        false,
        forced.native.saw_tool,
    );
    assert!(
        reply_result.is_err(),
        "the selected contract must fail the request"
    );
    drop(forced.conn);
    let reply = read_reply(forced.client);
    let frames = data_frames(&reply);
    assert_eq!(
        frames
            .iter()
            .filter(|frame| frame.get("error").is_some())
            .count(),
        1,
        "exactly one terminal error: {reply}"
    );
    assert!(!reply.contains("data: [DONE]"), "{reply}");
    assert!(
        !frames.iter().any(|frame| {
            frame["choices"][0]
                .get("finish_reason")
                .is_some_and(|finish| !finish.is_null())
        }),
        "no success finish after the error: {reply}"
    );
    assert_eq!(metrics.errors, 1);
}

/// A required plan that does produce a call keeps the success tail: one
/// `tool_calls` finish, `[DONE]`, no error and no raw marker content.
#[test]
fn handle_single_request_required_call_keeps_the_success_tail() {
    let request = native_tool_request(true, "required");
    let fixture = qwen_one_call();
    let mut forced = force_single_request_native(&request, fixture);
    assert!(forced.native.saw_tool);
    assert!(forced.native.parser.is_complete());
    let (finish, message, _) = native_tool_reply(
        &native_qwen_frontend(),
        &request,
        fixture,
        None,
        true,
        false,
        "resp",
        ChoiceFrame::Open,
    )
    .expect("required call")
    .expect("native plan");
    assert_eq!(finish, "tool_calls");
    let arguments = message["tool_calls"][0]["function"]["arguments"]
        .as_str()
        .expect("arguments")
        .to_string();
    let response = serde_json::json!({
        "choices": [{"finish_reason": finish, "message": message}],
    });
    let mut metrics = Metrics::default();
    let mut context_dead = false;
    let delivered = finish_single_request_chat_stream(
        &mut forced.conn,
        &mut metrics,
        &mut context_dead,
        Ok(response),
        true,
        false,
        &forced.chunk,
        forced.role_sent,
        false,
        false,
        forced.native.saw_tool,
    )
    .expect("a successful required call");
    assert_eq!(delivered["choices"][0]["finish_reason"], "tool_calls");
    drop(forced.conn);
    let reply = read_reply(forced.client);
    let frames = data_frames(&reply);
    assert!(
        !frames.iter().any(|frame| frame.get("error").is_some()),
        "a successful call has no terminal error: {reply}"
    );
    assert!(
        frames
            .iter()
            .any(|frame| frame["choices"][0]["finish_reason"] == "tool_calls"),
        "the success finish remains: {reply}"
    );
    assert!(reply.contains("data: [DONE]"), "{reply}");
    assert!(
        !reply.contains("<tool_call>") && !reply.contains("</tool_call>"),
        "{reply}"
    );
    let mut streamed = String::new();
    for frame in &frames {
        if let Some(part) = frame["choices"][0]["delta"]["tool_calls"]
            .as_array()
            .and_then(|calls| calls.first())
            .and_then(|call| call["function"]["arguments"].as_str())
        {
            streamed.push_str(part);
        }
    }
    assert_eq!(streamed, arguments);
}

/// A forced-choice terminal remains one error: a later finalizer call must
/// not append a second error after it.
#[test]
fn handle_single_request_forced_choice_failure_keeps_one_terminal_error() {
    let full = qwen_one_call();
    let cut = full
        .find("</parameter>")
        .expect("the fixture has a parameter close");
    let request = native_tool_request(true, "required");
    let mut forced = force_single_request_native(&request, &full[..cut]);
    assert!(forced.native.saw_tool);
    assert!(!forced.native.parser.is_complete());
    let error = anyhow::Error::new(NativeToolRefusal::unsatisfied());
    assert!(write_chat_stream_failure(&mut forced.conn, &error, false));
    let mut metrics = Metrics::default();
    let mut context_dead = false;
    let repeated = finish_single_request_chat_stream(
        &mut forced.conn,
        &mut metrics,
        &mut context_dead,
        Err(error),
        true,
        false,
        &forced.chunk,
        forced.role_sent,
        false,
        false,
        forced.native.saw_tool,
    );
    assert!(
        repeated.is_err(),
        "the forced choice remains a request failure"
    );
    drop(forced.conn);
    let reply = read_reply(forced.client);
    let frames = data_frames(&reply);
    let errors: Vec<_> = frames
        .iter()
        .filter(|frame| frame.get("error").is_some())
        .collect();
    assert_eq!(
        errors.len(),
        1,
        "the forced-choice terminal is not repeated: {reply}"
    );
    assert_eq!(errors[0]["error"]["code"], "tool_choice_unsatisfied");
    assert!(!reply.contains("data: [DONE]"), "{reply}");
    assert!(
        !frames.iter().any(|frame| {
            frame["choices"][0]
                .get("finish_reason")
                .is_some_and(|finish| !finish.is_null())
        }),
        "no success finish after a forced-choice failure: {reply}"
    );
    assert_eq!(metrics.errors, 1);
}

/// A streaming lane whose model stops inside a native tool frame is the cap's
/// shape: the published call prefix and one success terminal reach the client,
/// the request line says `finish length`, and no error counter moves. The
/// truncation is named `native_tool_stopped_incomplete` in the replay bundle.
#[test]
fn a_stopped_incomplete_frame_streaming_lane_publishes_one_request_line_and_its_counters() {
    let full = qwen_one_call();
    let cut = full
        .find("</parameter>")
        .expect("the fixture has a parameter close");
    let partial = &full[..cut];
    let (tokenizer, char_ids) = replay_tokenizer();
    let ids: Vec<u32> = partial.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.sink.begin_sse().expect("SSE header");
    live.req = native_tool_request(true, "auto").into();
    // The last fixture token is held back: the record must report the
    // published prefix, not the whole prompt fixture.
    let published = ids.len() - 1;
    live.out = ids[..published].to_vec();
    live.native = Some(NativeStream::new(
        ember_core::tool_parser::ParserConfig::new(
            ember_core::tool_parser::NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                terminal_markers: vec!["<tool_call>".into()],
            },
        ),
        "resp",
    ));
    stream_native_delta(&mut live, &tokenizer, true).expect("partial native stream");
    assert!(
        !live.native.as_ref().unwrap().parser.is_complete(),
        "the frame the stop closed is incomplete"
    );
    live.stopped = true;
    live.timing.note(published, std::time::Instant::now());
    let mut serving = replay_serving(false, &ids, false);
    serving.chat = native_qwen_frontend();
    let mut first_error = None;
    assert!(
        serving.finish_lane(live, &mut first_error).is_none(),
        "the partial call is answered on its lane"
    );
    assert!(
        first_error.is_none(),
        "a stop inside an emitted call is not a failed turn: {first_error:?}"
    );
    let line = crate::serve_log::take_last_request_line()
        .expect("an answered lane publishes its one [ request ] line");
    assert!(
        line.contains(&format!("out {published}")),
        "the published tokens are the request's completion count: {line}"
    );
    assert!(
        !line.contains(&format!("out {}", ids.len())),
        "the record must not count the held-back token: {line}"
    );
    assert!(
        line.contains("finish length"),
        "the truncation is named `length`: {line}"
    );
    assert_eq!(serving.metrics.requests, 1, "the request is counted once");
    assert_eq!(
        serving.metrics.time_to_first_token_seconds.count, 1,
        "its TTFT is sampled"
    );
    assert_eq!(
        serving.metrics.request_cached_tokens.count, 1,
        "its cached sample is counted"
    );
    assert_eq!(serving.metrics.errors, 0, "no error counter moves");
    drop(serving);
    let reply = read_reply(client);
    assert!(
        reply.starts_with("HTTP/1.1 200"),
        "the committed stream keeps its 200: {reply:?}"
    );
    let frames = data_frames(&reply);
    let errors: Vec<_> = frames
        .iter()
        .filter(|frame| frame.get("error").is_some())
        .collect();
    assert!(errors.is_empty(), "no terminal error frame: {reply}");
    assert!(
        reply.contains("data: [DONE]"),
        "a partial call closes with the success sentinel: {reply}"
    );
    assert_eq!(
        frames
            .iter()
            .find_map(|frame| frame["choices"][0]["finish_reason"].as_str()),
        Some("length"),
        "the terminal names the truncation: {reply}"
    );
}

/// A buffered (non-streaming) lane that fails publishes no record: the
/// client receives the JSON error body, so no token ever reached it and
/// the request belongs to `ember_errors_total` only (docs/35
/// `ember_requests_total`).
#[test]
fn a_failed_buffered_lane_publishes_no_request_record() {
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.streaming = false;
    live.out = vec![1, 2, 3];
    live.failure = Some(anyhow::Error::new(SamplingNoPublication::decode(0)));
    let mut serving = replay_serving(false, &[1, 2, 3], false);
    let mut first_error = None;
    assert!(
        serving.finish_lane(live, &mut first_error).is_none(),
        "a failed lane with no pending world fact is answered"
    );
    assert!(first_error.is_some(), "the typed failure is reported");
    assert_eq!(
        crate::serve_log::take_last_request_line(),
        None,
        "a lane whose tokens never reached the client publishes no record"
    );
    assert_eq!(serving.metrics.requests, 0, "it is not an answered request");
    assert_eq!(
        serving.metrics.completion_tokens, 0,
        "no completion token is counted"
    );
    assert_eq!(
        serving.metrics.time_to_first_token_seconds.count, 0,
        "no TTFT is sampled"
    );
    assert_eq!(
        serving.metrics.request_cached_tokens.count, 0,
        "no cached sample is counted"
    );
    assert_eq!(serving.metrics.errors, 1, "the failure is counted once");
    drop(serving);
    let reply = read_reply(client);
    assert!(reply.starts_with("HTTP/1.1 500"), "{reply:?}");
}

/// A streaming lane that fails before its 200 is committed takes the same
/// JSON error path, even though the terminal marks the connection started
/// afterwards; the gate reads the state before that write.
#[test]
fn a_failed_uncommitted_stream_publishes_no_request_record() {
    let (conn, client) = pair();
    let mut live = test_live(conn);
    assert!(live.streaming, "the lane is a streaming lane");
    assert!(!live.sink.started(), "the header is not committed yet");
    live.out = vec![1, 2, 3];
    live.failure = Some(anyhow::Error::new(SamplingNoPublication::decode(0)));
    let mut serving = replay_serving(false, &[1, 2, 3], false);
    let mut first_error = None;
    assert!(
        serving.finish_lane(live, &mut first_error).is_none(),
        "a failed lane with no pending world fact is answered"
    );
    assert!(first_error.is_some(), "the typed failure is reported");
    assert!(
        crate::serve_log::take_last_request_line().is_none(),
        "an uncommitted stream publishes no record"
    );
    assert_eq!(serving.metrics.requests, 0, "it is not an answered request");
    assert_eq!(
        serving.metrics.completion_tokens, 0,
        "no completion token is counted"
    );
    assert_eq!(serving.metrics.errors, 1, "the failure is counted once");
    drop(serving);
    let reply = read_reply(client);
    assert!(reply.starts_with("HTTP/1.1 500"), "{reply:?}");
}

/// A streaming lane that already carries a JSON error status has
/// `started() == true` but no SSE framing; the finalizer must not publish
/// an answer record for it.
#[test]
fn a_started_json_error_is_not_a_committed_stream_record() {
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.sink.reply(
        LaneReplyRoute::ChatFinal,
        "500 Internal Server Error",
        r#"{"error":{"message":"already answered"}}"#,
    );
    assert!(live.sink.started(), "the JSON status line is committed");
    assert!(!live.sink.is_sse(), "the response is not an SSE stream");
    live.failure = Some(anyhow::anyhow!("the late failure"));
    let mut serving = replay_serving(false, &[], false);
    let mut first_error = None;
    assert!(
        serving.finish_lane(live, &mut first_error).is_none(),
        "a failed lane with no pending world fact is answered"
    );
    assert!(first_error.is_some(), "the typed failure is reported");
    assert!(
        crate::serve_log::take_last_request_line().is_none(),
        "a JSON error is not a committed stream record"
    );
    assert_eq!(serving.metrics.requests, 0, "it is not an answered request");
    assert_eq!(
        serving.metrics.errors, 1,
        "the late failure is counted once"
    );
    drop(serving);
    let reply = read_reply(client);
    assert!(reply.starts_with("HTTP/1.1 500"), "{reply:?}");
    assert!(
        !reply.contains("data: "),
        "a JSON error gets no SSE terminal frame: {reply:?}"
    );
}

#[test]
fn native_stream_publishes_incremental_arguments_and_no_terminal_blob() {
    let fixture = qwen_one_call();
    let (tokenizer, char_ids) = char_tokenizer(fixture);
    let ids: Vec<u32> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.req = native_tool_request(true, "auto").into();
    live.out = ids;
    let mut config = ember_core::tool_parser::ParserConfig::new(
        ember_core::tool_parser::NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec!["<tool_call>".into()],
        },
    );
    config.declared_tools = Some(vec!["lookup".into()]);
    live.native = Some(NativeStream::new(config, "resp"));
    stream_native_delta(&mut live, &tokenizer, true).expect("native stream");
    drop(live);

    let (_, buffered, _) = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        fixture,
        None,
        true,
        false,
        "resp",
        ChoiceFrame::Open,
    )
    .expect("buffered native reply")
    .expect("native plan");
    let buffered_calls = buffered["tool_calls"].as_array().expect("buffered calls");

    let reply = read_reply(client);
    let frames = data_frames(&reply);
    assert!(
        frames.len() >= 3,
        "role, begin, argument fragments: {reply}"
    );
    assert_eq!(frames[0]["choices"][0]["delta"]["role"], "assistant");
    assert!(
        !reply.contains("<tool_call>") && !reply.contains("</tool_call>"),
        "no native frame byte is published as content: {reply}"
    );
    let mut arguments = String::new();
    let mut fragments = 0usize;
    let mut name = None;
    for frame in &frames {
        let Some(call) = frame["choices"][0]["delta"]["tool_calls"]
            .as_array()
            .and_then(|calls| calls.first())
        else {
            continue;
        };
        if let Some(part) = call["function"]["arguments"].as_str() {
            arguments.push_str(part);
            if !part.is_empty() {
                fragments += 1;
            }
        }
        if let Some(got) = call["function"]["name"].as_str() {
            name = Some(got.to_string());
        }
    }
    assert_eq!(name.as_deref(), Some("lookup"));
    assert_eq!(arguments, r#"{"query":"x"}"#);
    assert!(
        fragments >= 2,
        "arguments are incremental, not one terminal blob: {reply}"
    );
    // Buffered and streaming are two projections of one parse: same id,
    // same name, same append-only argument string.
    assert_eq!(buffered_calls.len(), 1);
    assert_eq!(buffered_calls[0]["id"], "call_resp_0");
    assert_eq!(buffered_calls[0]["function"]["name"], "lookup");
    assert_eq!(
        buffered_calls[0]["function"]["arguments"], arguments,
        "the streamed fragments reconstruct the buffered arguments"
    );
}

#[test]
fn native_scalar_whitespace_is_identical_buffered_and_streamed() {
    // Review 2029's exact fixture: the trailing space commits a string,
    // so buffered and SSE must both reconstruct `{"n":"42 "}`. The old
    // close re-parsed the raw bytes and silently published the number 42.
    let fixture = "<tool_call>\n<function=lookup>\n<parameter=n>\n42 \n</parameter>\n</function>\n</tool_call>";
    let expected = r#"{"n":"42 "}"#;
    let (tokenizer, char_ids) = char_tokenizer(fixture);
    let ids: Vec<u32> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.req = native_tool_request(true, "auto").into();
    live.out = ids;
    let mut config = ember_core::tool_parser::ParserConfig::new(
        ember_core::tool_parser::NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec!["<tool_call>".into()],
        },
    );
    config.declared_tools = Some(vec!["lookup".into()]);
    live.native = Some(NativeStream::new(config, "resp"));
    stream_native_delta(&mut live, &tokenizer, true).expect("native scalar stream");
    drop(live);

    let (_, buffered, _) = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        fixture,
        None,
        true,
        false,
        "resp",
        ChoiceFrame::Open,
    )
    .expect("buffered native reply")
    .expect("native plan");
    let buffered_arguments = buffered["tool_calls"][0]["function"]["arguments"]
        .as_str()
        .expect("buffered arguments");
    assert_eq!(buffered_arguments, expected);

    let reply = read_reply(client);
    let frames = data_frames(&reply);
    let mut arguments = String::new();
    for frame in &frames {
        if let Some(part) = frame["choices"][0]["delta"]["tool_calls"]
            .as_array()
            .and_then(|calls| calls.first())
            .and_then(|call| call["function"]["arguments"].as_str())
        {
            arguments.push_str(part);
        }
    }
    assert_eq!(arguments, buffered_arguments, "SSE vs buffered: {reply}");
    assert_eq!(arguments, expected, "no string<->number coercion: {reply}");
}
