//! Request surfaces: grammar/logprob refusals, scored prefill, finish flush, stop strings, and conversation turns.
use super::*;

/// The logprob surface refusals are pre-admission `invalid_request` 400s,
/// and they are decided before the capability parse: on a template-replay
/// server with no logprob buffers the parse alone would answer
/// `logprobs_unavailable`, so the surface message winning is the regression
/// pin for the ordering (docs/35).
#[test]
fn grammar_requests_are_refused_by_surface_then_capability() {
    let template = grammar_request_refusal(false, true, Speculation::Off).unwrap();
    assert_eq!(template.code(), "invalid_request");
    assert!(template.message().contains("--contract"));
    let missing = grammar_request_refusal(true, false, Speculation::Off).unwrap();
    assert_eq!(missing.code(), "grammar_unsupported");
    assert!(missing
        .message()
        .contains("unconstrained requests are still served"));
    let mtp = grammar_request_refusal(true, true, Speculation::On).unwrap();
    assert_eq!(mtp.code(), "invalid_request");
    assert!(mtp.message().contains("speculative serving path"));
    // A package with no dense graphs names the reason, not a retired flag.
    let only = grammar_request_refusal(true, true, Speculation::Only).unwrap();
    assert_eq!(only.code(), "invalid_request");
    assert!(!only.message().contains("--no-mtp"), "{}", only.message());
    assert!(
        only.message().contains("no dense decode graphs"),
        "{}",
        only.message()
    );
    assert!(grammar_request_refusal(true, true, Speculation::Off).is_none());
}

#[test]
fn logprob_surface_refusals_are_typed_400s_before_the_capability_parse() {
    let req = serde_json::json!({"logprobs": true});
    assert!(
        crate::logprobs_serve::parse_chat_logprobs(&req, None).is_err(),
        "the capability parse alone refuses a package with no logprob buffers"
    );
    let cases = [
        ("/v1/completions", true, "chat completions"),
        ("/v1/chat/completions", false, "--contract"),
    ];
    for (path, contract, expected) in cases {
        let err = chat_input_logprobs_with_surface(
            path,
            &req,
            contract,
            None,
            &PromptLogprobSurface::Absent,
        )
        .err()
        .unwrap_or_else(|| panic!("{path}: logprobs must be refused"));
        let message = format!("{err:#}");
        assert!(
            message.contains(expected),
            "{path}: the surface refusal must win: {message}"
        );
        let (mut conn, client) = pair();
        let mut metrics = Metrics::default();
        reject_chat_input(&mut conn, &mut metrics, &err);
        drop(conn);
        let reply = read_reply(client);
        assert!(
            status_line(&reply).starts_with("HTTP/1.1 400"),
            "{path}: {reply}"
        );
        let body = json_body(&reply);
        assert_eq!(body["error"]["type"], "invalid_request_error", "{path}");
        assert_eq!(body["error"]["code"], "invalid_request", "{path}");
        assert_eq!(metrics.errors, 1, "{path}: the refusal is counted once");
    }

    // A request carrying no logprob control is not this seam's business. Nor
    // is the boot's speculative flag: an MTP boot serves the request on the
    // dense arm, so the surface has nothing to refuse.
    assert!(chat_input_logprobs_with_surface(
        "/v1/chat/completions",
        &serde_json::json!({}),
        true,
        None,
        &PromptLogprobSurface::Absent,
    )
    .is_ok());
}

#[test]
fn a_complete_scored_prefill_surface_is_recognised() {
    let surface = declared_prompt_surface();
    let PromptLogprobSurface::Declared(geometry) = &surface else {
        panic!("expected a declared surface, got {surface:?}");
    };
    assert_eq!(geometry.capacity, 64);
    assert_eq!(geometry.frames, 2);
    assert_eq!(geometry.fields, 43);
    assert_eq!(geometry.top_k, 20);
    assert_eq!(geometry.graphs, ["logprob64"]);
    assert_eq!(
        PromptLogprobSurface::from_parts(&[], &[]),
        PromptLogprobSurface::Absent
    );
    // The PR #49 receipt shape: capacity 256, fields 43, top_k 20.
    let real = PromptLogprobSurface::from_parts(
        &[
            prompt_buffer(PROMPT_TARGET_BUFFER, "int32", &[256], 1024),
            prompt_buffer(PROMPT_LOGPROBS_BUFFER, "int32", &[2, 256, 43], 88_064),
        ],
        &[prompt_graph("logprob256", PROMPT_TARGET_SOURCE)],
    );
    let PromptLogprobSurface::Declared(real) = real else {
        panic!("the receipt shape must be declared");
    };
    assert_eq!((real.capacity, real.fields, real.top_k), (256, 43, 20));
}

#[test]
fn a_half_present_scored_prefill_surface_is_malformed_by_name() {
    let target = prompt_buffer(PROMPT_TARGET_BUFFER, "int32", &[64], 256);
    let output = prompt_buffer(PROMPT_LOGPROBS_BUFFER, "int32", &[2, 64, 43], 22_016);
    let malformed = |surface: PromptLogprobSurface, needle: &str| {
        let PromptLogprobSurface::Malformed(detail) = surface else {
            panic!("expected malformed, got {surface:?}");
        };
        assert!(detail.contains(needle), "{detail}");
    };
    malformed(
        PromptLogprobSurface::from_parts(std::slice::from_ref(&target), &[]),
        PROMPT_LOGPROBS_BUFFER,
    );
    malformed(
        PromptLogprobSurface::from_parts(std::slice::from_ref(&output), &[]),
        PROMPT_TARGET_BUFFER,
    );
    malformed(
        PromptLogprobSurface::from_parts(&[target.clone(), output.clone()], &[]),
        "without a logprob{capacity} graph",
    );
    malformed(
        PromptLogprobSurface::from_parts(
            &[target.clone(), output.clone()],
            &[prompt_graph("logprob64", 0)],
        ),
        "ValueSource 39",
    );
    let mut wide = output.clone();
    wide.shape = vec![2, 64, 44];
    malformed(
        PromptLogprobSurface::from_parts(
            &[target, wide],
            &[prompt_graph("logprob64", PROMPT_TARGET_SOURCE)],
        ),
        "not 3 + 2*top_k",
    );
}

#[test]
fn scored_prefill_refusals_are_named_and_ordered() {
    let surface = declared_prompt_surface();
    let parse = |body: serde_json::Value| {
        chat_input_logprobs_with_surface("/v1/chat/completions", &body, true, None, &surface)
    };
    let code = |body: serde_json::Value| {
        let error = parse(body).expect_err("the scored surface must refuse");
        if let Some(prompt) = error.downcast_ref::<PromptLogprobRefusal>() {
            prompt.code()
        } else if let Some(generation) = error.downcast_ref::<LogprobHttpError>() {
            generation.code()
        } else {
            panic!("not a typed refusal: {error:#}")
        }
    };
    assert_eq!(
        code(serde_json::json!({"logprobs": true, "top_logprobs": 0})),
        "top_logprobs_must_be_positive"
    );
    assert_eq!(
        code(serde_json::json!({"logprobs": true, "top_logprobs": 21})),
        "invalid_request"
    );
    assert_eq!(
        code(serde_json::json!({"logprobs": true, "top_logprobs": -1})),
        "invalid_request"
    );
    assert_eq!(
        code(serde_json::json!({"logprobs": true, "prompt_logprobs": 21})),
        "invalid_request"
    );
    assert_eq!(
        code(serde_json::json!({"logprobs": true, "top_logprobs": "twenty"})),
        "invalid_request"
    );
    assert_eq!(
        code(serde_json::json!({"logprobs": true})),
        "top_logprobs_required"
    );
    assert_eq!(
        code(serde_json::json!({"logprobs": true, "top_logprobs": 20})),
        "logprobs_surface_unproduced"
    );
    assert_eq!(
        code(serde_json::json!({
            "logprobs": true,
            "top_logprobs": 20,
            "response_format": {"type": "json_object"}
        })),
        "logprobs_grammar_unsupported"
    );
    assert_eq!(
        code(serde_json::json!({"prompt_logprobs": 5})),
        "logprobs_surface_unproduced"
    );
    assert_eq!(
        code(serde_json::json!({"prompt_logprobs": 0})),
        "top_logprobs_must_be_positive"
    );
    assert_eq!(
        code(serde_json::json!({
            "logprobs": true,
            "logprob_token_ids": [1, 2]
        })),
        "logprob_token_ids_unavailable"
    );
    assert!(
        parse(serde_json::json!({})).expect("no control").is_none(),
        "a request without a logprob control is not this seam's business"
    );
}

#[test]
fn a_package_without_any_logprob_surface_keeps_the_generation_refusal() {
    let err = chat_input_logprobs_with_surface(
        "/v1/chat/completions",
        &serde_json::json!({"logprobs": true}),
        true,
        None,
        &PromptLogprobSurface::Absent,
    )
    .expect_err("no surface means no logprobs");
    assert_eq!(
        err.downcast_ref::<LogprobHttpError>()
            .expect("the generation refusal type")
            .code(),
        "logprobs_unavailable"
    );
    // The same package still serves an ordinary request.
    assert!(chat_input_logprobs_with_surface(
        "/v1/chat/completions",
        &serde_json::json!({"messages": []}),
        true,
        None,
        &PromptLogprobSurface::Absent,
    )
    .expect("no logprob control")
    .is_none());
}

#[test]
fn a_generation_surface_keeps_its_own_path_when_the_prompt_surface_is_also_declared() {
    let geometry = LogprobGeometry {
        frames: 2,
        lanes: 1,
        positions: 8,
        fields: 42,
        top_k: 20,
        selection_ids: false,
    };
    let request = chat_input_logprobs_with_surface(
        "/v1/chat/completions",
        &serde_json::json!({"logprobs": true, "top_logprobs": 20}),
        true,
        Some(&geometry),
        &declared_prompt_surface(),
    )
    .expect("the generation surface is the supported one");
    assert_eq!(request.expect("a plan").plan.top, 20);
}

#[test]
fn a_scored_prefill_refusal_is_a_typed_400_on_the_wire() {
    let surface = declared_prompt_surface();
    let err = chat_input_logprobs_with_surface(
        "/v1/chat/completions",
        &serde_json::json!({"logprobs": true, "top_logprobs": 20}),
        true,
        None,
        &surface,
    )
    .expect_err("the scored surface must refuse");
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    reject_chat_input(&mut conn, &mut metrics, &err);
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    let body = json_body(&reply);
    assert_eq!(body["error"]["type"], "invalid_request_error", "{reply}");
    assert_eq!(
        body["error"]["code"], "logprobs_surface_unproduced",
        "{reply}"
    );
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains(PROMPT_LOGPROBS_BUFFER)),
        "{reply}"
    );
    assert_eq!(metrics.errors, 1, "the refusal is counted once");
}

#[test]
fn the_finish_flush_only_runs_for_a_live_stream() {
    assert!(logprob_flush_enabled(true, false));
    assert!(
        !logprob_flush_enabled(false, false),
        "JSON replies have no SSE stream"
    );
    assert!(
        !logprob_flush_enabled(true, true),
        "a gone client gets no write"
    );
    assert!(!logprob_flush_enabled(false, true));
}

#[test]
fn the_finish_flush_sends_held_text_and_entries_on_a_stream() {
    use ember_core::logprobs::{LogprobPlan, TokenLogprob};
    let tokenizer = ember_core::Tokenizer::from_json(
        br#"{
              "version":"1.0",
              "added_tokens":[{"id":90,"content":"<special>","special":true}],
              "model":{"vocab":{"hel":1,"loSTOP":2,"tail":3},"merges":[],"byte_fallback":true},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
    )
    .unwrap();
    let out = [1u32, 2, 3];
    let entries: Vec<TokenLogprob> = out
        .iter()
        .map(|&token| TokenLogprob {
            token,
            logprob: -1.0,
            top: Vec::new(),
        })
        .collect();
    let (mut conn, client) = pair();
    let chunk = ChunkMeta::new("test-model");
    let request = ChatLogprobRequest {
        plan: LogprobPlan {
            top: 0,
            selection: false,
        },
        tokens_as_token_ids: true,
        logprob_token_ids: Vec::new(),
    };
    let mut stream = StreamLogprobs::default();
    // A reasoning-gated stream that sent nothing yet.
    stream
        .offer(&tokenizer, &out[..1], &entries[..1], 0, None)
        .unwrap();
    let (mut sent, mut role_sent, mut gone) = (0usize, false, false);
    flush_logprob_stream(
        &mut conn.stream,
        &tokenizer,
        &out,
        &entries,
        &mut sent,
        &mut role_sent,
        &mut gone,
        &chunk,
        Some(&request),
        &mut stream,
        true,
        &["STOP".to_string()],
        None,
    )
    .expect("flush");
    drop(conn); // EOF, not a quiet live stream, ends the reply.
    let reply = read_reply(client);
    assert!(reply.contains("\"content\":\"hello\""), "{reply}");
    assert!(reply.contains("\"token_id:1\""), "{reply}");
    assert!(reply.contains("\"token_id:2\""), "{reply}");
    assert!(
        !reply.contains("tail"),
        "text past the stop must not be sent: {reply}"
    );
}

/// The final logprob frame must queue behind the published deltas. Behind
/// `--decode-wave batched` a direct socket write could overtake queued frames
/// and block the step thread on a slow reader, so the finish path writes
/// through the lane's bounded writer like every normal delta.
#[test]
fn the_logprob_finish_flush_queues_behind_published_deltas() {
    use ember_core::logprobs::{LogprobPlan, TokenLogprob};
    let tokenizer = ember_core::Tokenizer::from_json(
        br#"{
              "version":"1.0",
              "added_tokens":[{"id":90,"content":"<special>","special":true}],
              "model":{"vocab":{"hel":1,"loSTOP":2,"tail":3},"merges":[],"byte_fallback":true},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
    )
    .unwrap();
    let out = [1u32, 2, 3];
    let entries: Vec<TokenLogprob> = out
        .iter()
        .map(|&token| TokenLogprob {
            token,
            logprob: -1.0,
            top: Vec::new(),
        })
        .collect();
    let chunk = ChunkMeta::new("test-model");
    let request = ChatLogprobRequest {
        plan: LogprobPlan {
            top: 0,
            selection: false,
        },
        tokens_as_token_ids: true,
        logprob_token_ids: Vec::new(),
    };
    let mut stream = StreamLogprobs::default();
    stream
        .offer(&tokenizer, &out[..1], &entries[..1], 0, None)
        .unwrap();
    let (mut sent, mut role_sent, mut gone) = (0usize, false, false);
    let recorded = std::sync::Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
    let sink = std::sync::Arc::clone(&recorded);
    let mut queue = StreamOut::spawn_with(8, move |frame: &[u8]| {
        sink.lock().expect("record").extend_from_slice(frame);
        Ok(())
    });
    queue
        .write_all(b"data: delta\n\n")
        .expect("the queue accepts a normal delta");
    flush_logprob_stream(
        &mut queue,
        &tokenizer,
        &out,
        &entries,
        &mut sent,
        &mut role_sent,
        &mut gone,
        &chunk,
        Some(&request),
        &mut stream,
        true,
        &["STOP".to_string()],
        None,
    )
    .expect("flush");
    queue
        .write_all(b"data: [DONE]\n\n")
        .expect("the queue accepts the sentinel");
    // Dropping the queue closes it; the writer task drains in order and the
    // drop joins it, so the recording is complete here.
    drop(queue);
    let body = String::from_utf8(recorded.lock().expect("record").clone())
        .expect("the writer records UTF-8 frames");
    let delta = body.find("data: delta\n\n").expect("the delta frame");
    let flush = body
        .find("\"content\":\"hello\"")
        .expect("the finish frame carries the held text");
    let done = body.find("data: [DONE]\n\n").expect("the sentinel");
    assert!(delta < flush, "the delta publishes first: {body}");
    assert!(
        flush < done,
        "the finish frame queues behind the delta: {body}"
    );
    assert!(body.ends_with("data: [DONE]\n\n"), "[DONE] is last: {body}");
}

#[test]
fn stop_strings_cut_the_answer_at_the_first_match() {
    let cut = |req: &serde_json::Value, text: &str| {
        cut_at_stop(&stop_strings(req), text).map(str::to_string)
    };
    // A string, an array, the earliest match winning across the list.
    assert_eq!(
        cut(
            &serde_json::json!({"stop": "Paris"}),
            "The capital of France is **Paris**."
        ),
        Some("The capital of France is **".to_string())
    );
    assert_eq!(
        cut(
            &serde_json::json!({"stop": ["zzz", "capital"]}),
            "The capital of France"
        ),
        Some("The ".to_string())
    );
    // A stop at position zero empties the answer — that is a cut, not a no-op.
    assert_eq!(
        cut(
            &serde_json::json!({"stop": ["The"]}),
            "The capital of France"
        ),
        Some(String::new())
    );
    // No stop, no stop key, no match: the text stands.
    assert_eq!(cut(&serde_json::json!({}), "hello"), None);
    assert_eq!(cut(&serde_json::json!({"stop": ["x"]}), "hello"), None);
}

/// The official string-stop surface: four nonempty strings / 4096 bytes,
/// and no stop on a grammar answer (`helios/src/server/stops.rs:63-90`).
/// Token stops are a named route control (#410 owns the hold-back), not
/// part of this validation; `stop_sequences` is the Messages field and
/// the chat decoder never reads it (`server/protocol/decode.rs:429-433`).
#[test]
fn the_stop_surface_matches_the_official_limits() {
    let ok = |req: &serde_json::Value| validate_stop_surface(req, false);
    let refused = |req: &serde_json::Value| {
        validate_stop_surface(req, false)
            .expect_err("refused")
            .to_string()
    };
    assert!(ok(&serde_json::json!({"stop": ["a", "b", "c", "d"]})).is_ok());
    assert!(
        refused(&serde_json::json!({"stop": ["a", "b", "c", "d", "e"]}))
            .contains("at most four nonempty strings")
    );
    assert!(refused(&serde_json::json!({"stop": [""]})).contains("nonempty"));
    let long = "x".repeat(4097);
    assert!(refused(&serde_json::json!({"stop": [long]})).contains("4096"));
    assert!(ok(&serde_json::json!({"stop": ["x".repeat(4096)]})).is_ok());
    assert!(
        validate_stop_surface(&serde_json::json!({"stop": ["END"]}), true)
            .expect_err("grammar + string stop")
            .to_string()
            .contains("structured output")
    );
    // A chat `stop_sequences` is ignored by the official chat decoder, so
    // neither its shape nor its size is a refusal here.
    assert!(ok(&serde_json::json!({"stop_sequences": ["END"]})).is_ok());
    assert!(ok(&serde_json::json!({"stop_sequences": [""]})).is_ok());
    let many: Vec<_> = (0..5).map(|_| serde_json::json!("x")).collect();
    assert!(ok(&serde_json::json!({"stop_sequences": many})).is_ok());
}

/// A chat request carries the whole conversation; reading only the last turn
/// answers as if the earlier ones never happened.
#[test]
fn the_conversation_is_read_in_order() {
    let req = serde_json::json!({
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": [{"type": "text", "text": "again"}]}
        ]
    });
    let msgs = request_messages_with_audio(&req, "fallback", None, false).expect("messages");
    assert_eq!(msgs.len(), 4);
    assert_eq!(msgs[0].role, "system");
    assert_eq!(msgs[1].content, "hi");
    assert_eq!(msgs[2].role, "assistant");
    assert_eq!(msgs[3].content, "again");
}

/// The official lowering joins content parts with `\n\n`, keeps an image
/// placeholder at its part position, and merges system+developer turns
/// into one labelled leading system turn
/// (`helios/src/server/inference.rs:225-260`, `frontend/deepseek.rs:29-79`).
#[test]
fn dsml_messages_keep_part_positions_and_normalize_developer_turns() {
    let req = serde_json::json!({
        "messages": [
            {"role": "system", "content": "Base."},
            {"role": "developer", "content": "Be concise."},
            {"role": "user", "content": [
                {"type": "text", "text": "What is here?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "text", "text": "Describe it."}
            ]}
        ]
    });
    let msgs = request_messages_for_dsml(&req, "", None, true).expect("messages");
    assert_eq!(msgs.len(), 2);
    assert_eq!(msgs[0].role, "system");
    assert_eq!(
        msgs[0].content,
        "System instructions:\nBase.\n\nDeveloper instructions:\nBe concise."
    );
    assert_eq!(
        msgs[1].content,
        format!(
            "What is here?\n\n{}\n\nDescribe it.",
            ember_core::chat::image_placeholder(0)
        )
    );

    let image_instruction = serde_json::json!({
        "messages": [
            {"role": "developer", "content": [
                {"type": "text", "text": "Look."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
            ]},
            {"role": "user", "content": "Hi"}
        ]
    });
    let error = request_messages_for_dsml(&image_instruction, "", None, true)
        .expect_err("an image instruction is not text");
    assert!(
        error
            .to_string()
            .contains("system and developer instructions require text"),
        "{error}"
    );
}

/// An empty or absent `messages` still leaves one turn to answer.
#[test]
fn an_empty_request_still_has_a_turn() {
    let msgs = request_messages_with_audio(&serde_json::json!({}), "hello", None, false)
        .expect("messages");
    assert_eq!(msgs.len(), 1);
    assert_eq!(msgs[0].content, "hello");
}

#[test]
fn chat_render_uses_literal_fallback_only_when_no_message_is_retained() {
    let serving = replay_serving(false, &[1], false);
    let ids = |content: serde_json::Value, fallback: Option<&str>| {
        let mut req = serde_json::json!({"messages": [{"role": "user", "content": content}]});
        if let Some(fallback) = fallback {
            req["prompt"] = fallback.into();
        }
        chat_input(&serving, &serving.tokenizer, &req, "/v1/chat/completions")
            .expect("valid text request")
            .ids
    };
    let explicit = ids("hi".into(), None);
    assert_eq!(ids(serde_json::Value::Null, Some("hi")), explicit);
    assert_eq!(ids("hi".into(), Some("unused")), explicit);
}
/// The DSML renderer needs an empty assistant turn; every other frontend
/// keeps the historical drop, so its prompt is byte-identical.
#[test]
fn an_empty_assistant_turn_is_kept_only_for_the_dsml_frontend() {
    let req = serde_json::json!({
        "messages": [
            {"role": "user", "content": "One."},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "Two."}
        ]
    });
    let dropped = request_messages_with_audio(&req, "", None, false).expect("messages");
    assert_eq!(
        dropped.iter().map(|m| m.role.as_str()).collect::<Vec<_>>(),
        vec!["user", "user"]
    );
    let kept = request_messages_with_audio(&req, "", None, true).expect("messages");
    assert_eq!(
        kept.iter().map(|m| m.role.as_str()).collect::<Vec<_>>(),
        vec!["user", "assistant", "user"]
    );
    assert!(kept[1].content.is_empty());
}

/// The legacy merge folds the leading system turns into one slot; a
/// whitespace-only run keeps its original turns rather than inserting an
/// empty system slot (Gemma 4 reads a system turn as a thinking carrier).
#[test]
fn the_legacy_system_merge_folds_only_non_empty_turns() {
    let mut messages = vec![
        ember_core::Message::system("base"),
        ember_core::Message::system("reminder"),
        ember_core::Message::user("hi"),
    ];
    merge_legacy_system_turns(&mut messages);
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].role, "system");
    assert_eq!(messages[0].content, "base\n\nreminder");
    assert_eq!(messages[1].role, "user");

    let mut empty = vec![
        ember_core::Message::system(" "),
        ember_core::Message::system("\n"),
        ember_core::Message::user("hi"),
    ];
    merge_legacy_system_turns(&mut empty);
    assert_eq!(empty.len(), 3, "no empty system slot is inserted");
    assert!(empty[..2].iter().all(|message| message.role == "system"));
}

#[test]
fn dsml_chat_input_raw_render_cache_matches_cold_full_conversion() {
    let make_dsml_serving = |reply_continue: bool| {
        let mut s = replay_serving(false, &[1], false);
        s.tokenizer = Arc::new(crate::recipe_conformance::tokenizer());
        s.chat = crate::recipe_conformance::dsml_frontend();
        s.render = ember_core::RenderOptions {
            enable_thinking: Some(true),
            style: s.chat.style,
            ..ember_core::RenderOptions::default()
        };
        s.page_tokens = 16;
        s.exact_continue = true;
        s.reply_continue = reply_continue;
        s
    };

    let tools = serde_json::json!([{
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Edit a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"}
                },
                "required": ["path", "target"]
            }
        }
    }]);

    let turn1 = serde_json::json!({
        "tools": tools,
        "messages": [
            {"role": "system", "content": "Base instructions."},
            {"role": "system", "content": "Workspace rules."},
            {"role": "user", "content": "Fix the bug."},
            {
                "role": "assistant",
                "content": ".",
                "reasoning_content": "Inspecting module.",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "edit_file",
                        "arguments": "{\"path\":\"src/lib.rs\",\"target\":\"old\"}"
                    }
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "patched"}
        ]
    });

    let mut turn2_msgs = turn1["messages"].as_array().unwrap().clone();
    turn2_msgs.push(serde_json::json!({
        "role": "assistant",
        "content": "Checking second file\n\n",
        "reasoning_content": "Verify callsite.",
        "tool_calls": [{
            "id": "call_2",
            "type": "function",
            "function": {
                "name": "edit_file",
                "arguments": "{\"path\":\"src/main.rs\",\"target\":\"foo\"}"
            }
        }]
    }));
    turn2_msgs.push(serde_json::json!({
        "role": "tool",
        "tool_call_id": "call_2",
        "content": "clean"
    }));
    let turn2 = serde_json::json!({"tools": tools, "messages": turn2_msgs});

    let mut turn3_msgs = turn2["messages"].as_array().unwrap().clone();
    turn3_msgs.push(serde_json::json!({
        "role": "assistant",
        "content": "One more edit",
        "tool_calls": [{
            "id": "call_3",
            "type": "function",
            "function": {
                "name": "edit_file",
                "arguments": "{\"path\":\"src/util.rs\",\"target\":\"bar\"}"
            }
        }]
    }));
    turn3_msgs.push(serde_json::json!({
        "role": "tool",
        "tool_call_id": "call_3",
        "content": "ok"
    }));
    let turn3 = serde_json::json!({"tools": tools, "messages": turn3_msgs});

    let mut reformatted_msgs = turn2["messages"].as_array().unwrap().clone();
    reformatted_msgs[3]["tool_calls"][0]["function"]["arguments"] =
        serde_json::json!("{ \"path\": \"src/lib.rs\", \"target\": \"old\" }");
    let reformatted = serde_json::json!({"tools": tools, "messages": reformatted_msgs});

    let mut dropped_suffix_msgs = turn2["messages"].as_array().unwrap().clone();
    dropped_suffix_msgs.push(serde_json::json!({"role": "user", "content": ""}));
    let dropped_suffix = serde_json::json!({"tools": tools, "messages": dropped_suffix_msgs});

    let parallel_false = serde_json::json!({
        "tools": tools,
        "parallel_tool_calls": false,
        "messages": turn2["messages"]
    });

    let mut dev_msgs = turn1["messages"].as_array().unwrap().clone();
    dev_msgs.insert(
        1,
        serde_json::json!({"role": "developer", "content": "Be brief."}),
    );
    let dev_turn = serde_json::json!({"tools": tools, "messages": dev_msgs});

    let mut bad_suffix_msgs = turn2["messages"].as_array().unwrap().clone();
    bad_suffix_msgs.push(serde_json::json!({
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "call_bad",
            "type": "function",
            "function": {"name": "edit_file", "arguments": "{broken"}
        }]
    }));
    let bad_suffix = serde_json::json!({"tools": tools, "messages": bad_suffix_msgs});

    for reply_continue in [false, true] {
        let warm = make_dsml_serving(reply_continue);
        let assert_matches_cold = |label: &str, req: &serde_json::Value| {
            let cold = make_dsml_serving(reply_continue);
            let got = chat_input(&warm, &warm.tokenizer, req, "/v1/chat/completions")
                .unwrap_or_else(|e| {
                    panic!("{label} (reply_continue={reply_continue}) warm err: {e:#}")
                });
            let want = chat_input(&cold, &cold.tokenizer, req, "/v1/chat/completions")
                .unwrap_or_else(|e| {
                    panic!("{label} (reply_continue={reply_continue}) cold err: {e:#}")
                });
            assert_eq!(got.ids, want.ids, "{label}: ids mismatch");
            assert_eq!(
                got.session_boundary, want.session_boundary,
                "{label}: session_boundary mismatch"
            );
            assert_eq!(
                got.exact_end_ok, want.exact_end_ok,
                "{label}: exact_end_ok mismatch"
            );
            assert_eq!(
                got.shared_head, want.shared_head,
                "{label}: shared_head mismatch"
            );
            assert_eq!(
                got.reasoning_expected, want.reasoning_expected,
                "{label}: reasoning_expected mismatch"
            );
        };

        assert_matches_cold("turn1_cold", &turn1);
        assert_matches_cold("turn1_exact_hit", &turn1);
        assert_matches_cold("turn2_prefix_hit", &turn2);
        assert_matches_cold("turn2_exact_hit", &turn2);
        assert_matches_cold("turn3_chained_hit", &turn3);
        assert_matches_cold("reformatted_args_fallback", &reformatted);
        assert_matches_cold("dropped_empty_suffix_fallback", &dropped_suffix);
        assert_matches_cold("parallel_false_fallback", &parallel_false);
        assert_matches_cold("developer_turn_fallback", &dev_turn);

        let stats = warm.prompt_tokens.lock().unwrap().stats();
        assert!(
            stats.render_hits >= 4,
            "expected warm render hits (got {stats:?})"
        );

        let cold_err = make_dsml_serving(reply_continue);
        let warm_e = chat_input(&warm, &warm.tokenizer, &bad_suffix, "/v1/chat/completions")
            .err()
            .expect("malformed suffix must fail")
            .to_string();
        let cold_e = chat_input(
            &cold_err,
            &cold_err.tokenizer,
            &bad_suffix,
            "/v1/chat/completions",
        )
        .err()
        .expect("malformed suffix must fail cold")
        .to_string();
        assert_eq!(
            warm_e, cold_e,
            "malformed suffix error text must match cold"
        );
    }
}

#[test]
fn native_jinja_chat_input_plain_token_cache_matches_cold_full_encode() {
    let tok = Arc::new(crate::recipe_conformance::tokenizer());
    let tools = serde_json::json!([{
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Edit a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"}
                },
                "required": ["path", "target"]
            }
        }
    }]);

    let turn1 = serde_json::json!({
        "tools": tools,
        "messages": [
            {"role": "system", "content": "Base instructions."},
            {"role": "user", "content": "Fix the bug."},
            {
                "role": "assistant",
                "content": "Checking first file.",
                "reasoning_content": "Inspecting module.",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "edit_file",
                        "arguments": "{\"path\":\"src/lib.rs\",\"target\":\"old\"}"
                    }
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "patched"}
        ]
    });
    let mut turn2_msgs = turn1["messages"].as_array().unwrap().clone();
    turn2_msgs.push(serde_json::json!({
        "role": "assistant",
        "content": "Checking second file.",
        "reasoning_content": "Verify callsite.",
        "tool_calls": [{
            "id": "call_2",
            "type": "function",
            "function": {
                "name": "edit_file",
                "arguments": "{\"path\":\"src/main.rs\",\"target\":\"foo\"}"
            }
        }]
    }));
    turn2_msgs.push(serde_json::json!({
        "role": "tool",
        "tool_call_id": "call_2",
        "content": "clean"
    }));
    let turn2 = serde_json::json!({"tools": tools, "messages": turn2_msgs});

    let mut turn3_msgs = turn2["messages"].as_array().unwrap().clone();
    turn3_msgs.push(serde_json::json!({
        "role": "assistant",
        "content": "All checks passed."
    }));
    turn3_msgs.push(serde_json::json!({
        "role": "user",
        "content": "Summarize the patch."
    }));
    let turn3 = serde_json::json!({"tools": tools, "messages": turn3_msgs});

    for (family, make_frontend) in [
        (
            "qwen38",
            crate::serve::tests::native_qwen_frontend as fn() -> crate::chat_frontend::ChatFrontend,
        ),
        (
            "glm53",
            crate::serve::tests::native_glm_frontend as fn() -> crate::chat_frontend::ChatFrontend,
        ),
    ] {
        let make_serving = || {
            let mut s = replay_serving(false, &[1], false);
            s.tokenizer = Arc::clone(&tok);
            s.chat = make_frontend();
            s.render = ember_core::RenderOptions {
                enable_thinking: Some(true),
                style: s.chat.style,
                ..ember_core::RenderOptions::default()
            };
            s.contracts.model.frontend.image_token = None;
            s.max_tokens = 262_144;
            s.backed = None;
            s
        };
        let warm = make_serving();
        for (label, req) in [
            ("turn1_cold", &turn1),
            ("turn1_exact", &turn1),
            ("turn2_prefix", &turn2),
            ("turn3_prefix", &turn3),
        ] {
            let cold = make_serving();
            let got = chat_input(&warm, &warm.tokenizer, req, "/v1/chat/completions")
                .unwrap_or_else(|e| panic!("{family}/{label} warm: {e}"));
            let want = chat_input(&cold, &cold.tokenizer, req, "/v1/chat/completions")
                .unwrap_or_else(|e| panic!("{family}/{label} cold: {e}"));
            assert_eq!(got.ids, want.ids, "{family}/{label} ids mismatch");
        }
        let stats = warm.prompt_tokens.lock().unwrap().stats();
        assert!(
            stats.hits >= 3 && stats.reused_tokens > 0,
            "{family}: expected plain cache hits and token reuse, got {stats:?}"
        );

        // Exercise raw-JSON fallback cases, error-index parity, and distinct
        // `PromptTokenCache` isolation on the same compiled `JinjaChatTemplate`.
        let mut reformatted_msgs = turn2["messages"].as_array().unwrap().clone();
        reformatted_msgs[2]["tool_calls"][0]["function"]["arguments"] =
            serde_json::json!("{ \"path\": \"src/lib.rs\", \"target\": \"old\" }");
        let reformatted = serde_json::json!({"tools": tools, "messages": reformatted_msgs});

        let mut dropped_suffix_msgs = turn2["messages"].as_array().unwrap().clone();
        dropped_suffix_msgs.push(serde_json::json!({"role": "user", "content": ""}));
        let dropped_suffix = serde_json::json!({"tools": tools, "messages": dropped_suffix_msgs});

        let parallel_false = serde_json::json!({
            "tools": tools,
            "parallel_tool_calls": false,
            "messages": turn2["messages"]
        });

        let alt_tools = serde_json::json!([{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
            }
        }]);
        let changed_tools = serde_json::json!({"tools": alt_tools, "messages": turn2["messages"]});

        for (label, req) in [
            ("reformatted_args", &reformatted),
            ("dropped_empty_suffix", &dropped_suffix),
            ("parallel_false", &parallel_false),
            ("changed_tools", &changed_tools),
        ] {
            let cold = make_serving();
            let got = chat_input(&warm, &warm.tokenizer, req, "/v1/chat/completions")
                .unwrap_or_else(|e| panic!("{family}/{label} warm: {e}"));
            let want = chat_input(&cold, &cold.tokenizer, req, "/v1/chat/completions")
                .unwrap_or_else(|e| panic!("{family}/{label} cold: {e}"));
            assert_eq!(got.ids, want.ids, "{family}/{label} ids mismatch");
        }

        // Malformed suffix must keep exact 0-based message index parity.
        let mut bad_suffix_msgs = turn2["messages"].as_array().unwrap().clone();
        bad_suffix_msgs.push(serde_json::json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_bad",
                "type": "function",
                "function": {"name": "edit_file", "arguments": "{broken"}
            }]
        }));
        let bad_suffix = serde_json::json!({"tools": tools, "messages": bad_suffix_msgs});
        let cold_err = make_serving();
        let warm_e = chat_input(&warm, &warm.tokenizer, &bad_suffix, "/v1/chat/completions")
            .err()
            .expect("malformed suffix must fail")
            .to_string();
        let cold_e = chat_input(
            &cold_err,
            &cold_err.tokenizer,
            &bad_suffix,
            "/v1/chat/completions",
        )
        .err()
        .expect("malformed suffix must fail cold")
        .to_string();
        assert_eq!(warm_e, cold_e, "{family}: malformed suffix error mismatch");

        // Sharing the exact same `ChatFrontend` (`Arc<JinjaChatTemplate>`) with
        // a second `Serving` holding a distinct `PromptTokenCache` must never
        // alias cached token ids across caches.
        let mut peer = make_serving();
        peer.chat = warm.chat.clone();
        let got_peer = chat_input(&peer, &peer.tokenizer, &turn2, "/v1/chat/completions")
            .unwrap_or_else(|e| panic!("{family}/peer: {e}"));
        let cold2 = make_serving();
        let want2 = chat_input(&cold2, &cold2.tokenizer, &turn2, "/v1/chat/completions").unwrap();
        assert_eq!(got_peer.ids, want2.ids, "{family}: peer cache ids mismatch");
        assert_eq!(
            peer.prompt_tokens.lock().unwrap().stats().misses,
            1,
            "{family}: fresh peer PromptTokenCache must encode rather than alias warm cache"
        );
    }
}

#[test]
fn single_pass_type_errors_preserves_canonical_order_and_null_handling() {
    // Send malformed keys in reverse canonical order to prove output still
    // follows canonical slot order.
    let req: serde_json::Value = serde_json::from_str(
        r#"{
            "web_search_options": 1,
            "modalities": [],
            "reasoning": "yes",
            "prompt_logprobs": 1.5,
            "top_logprobs": "3",
            "logprobs": 1,
            "stream_options": [],
            "response_format": "json",
            "function_call": 42,
            "functions": {},
            "return_token_ids": "true",
            "store": 0,
            "service_tier": 1,
            "prompt_cache_key": 2,
            "metadata": "x",
            "user": 3,
            "model": 4,
            "messages": {},
            "stop": [123],
            "parallel_tool_calls": "no",
            "tool_choice": 5,
            "tools": {},
            "logit_bias": [],
            "min_tokens": -1,
            "continue_final_message": 1,
            "ignore_eos": "yes",
            "chat_template_kwargs": [],
            "reasoning_effort": {},
            "stream": "true",
            "min_p": "0.1",
            "repetition_penalty": true,
            "presence_penalty": [],
            "frequency_penalty": {},
            "top_k": 1.5,
            "top_p": "0.9",
            "temperature": "0.5",
            "max_completion_tokens": 1.2,
            "max_tokens": "10",
            "n": 1.5,
            "unknown_field": [1, 2, 3]
        }"#,
    )
    .unwrap();
    let errors = crate::serve::type_errors(&req);
    assert_eq!(
        errors,
        vec![
            "n must be an integer",
            "max_tokens must be an integer",
            "max_completion_tokens must be an integer",
            "temperature must be a number",
            "top_p must be a number",
            "top_k must be an integer",
            "frequency_penalty must be a number",
            "presence_penalty must be a number",
            "repetition_penalty must be a number",
            "min_p must be a number",
            "stream must be a boolean",
            "reasoning_effort must be a string or a number",
            "chat_template_kwargs must be an object",
            "ignore_eos must be a boolean",
            "continue_final_message must be a boolean",
            "min_tokens must be a non-negative integer",
            "logit_bias must be an object",
            "tools must be an array",
            "tool_choice must be a string or an object",
            "parallel_tool_calls must be a boolean",
            "stop must be a string or an array of strings",
            "messages must be an array",
            "model must be a string",
            "user must be a string",
            "metadata must be an object",
            "prompt_cache_key must be a string",
            "service_tier must be a string",
            "store must be a boolean",
            "return_token_ids must be a boolean",
            "functions must be an array",
            "function_call must be a string or an object",
            "response_format must be an object",
            "stream_options must be an object",
            "logprobs must be a boolean",
            "top_logprobs must be an integer",
            "prompt_logprobs must be an integer",
            "reasoning must be an object",
            "modalities must be an array of strings",
            "web_search_options must be an object",
        ]
    );
    // Nulls and non-object roots stay accepted.
    assert!(crate::serve::type_errors(&serde_json::json!({
        "n": null,
        "max_tokens": null,
        "stop": null,
        "modalities": null
    }))
    .is_empty());
    assert!(crate::serve::type_errors(&serde_json::json!([1, 2, 3])).is_empty());
}
