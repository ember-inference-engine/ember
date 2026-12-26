use super::*;
use crate::serve::agent_conformance;
use crate::serve::{chat_input, chat_input_with_raw, Serving};
use serde_json::json;
use std::sync::atomic::AtomicBool;
use std::sync::Mutex;

const GEMMA4_TEMPLATE: &str =
    include_str!("../../../../../fixtures/chat-templates/gemma4-canonical-12b-26b.jinja");

fn native_qwen_frontend() -> crate::chat_frontend::ChatFrontend {
    crate::chat_frontend::ChatFrontend::select(
        Some(include_str!(
            "../../../../ember-core/tests/chat_templates/qwen38.jinja"
        )),
        "<|im_start|>assistant\n",
        None,
    )
}

fn native_glm_frontend() -> crate::chat_frontend::ChatFrontend {
    crate::chat_frontend::ChatFrontend::select(
        Some(include_str!(
            "../../../../ember-core/tests/chat_templates/glm53.jinja"
        )),
        "<|assistant|>",
        None,
    )
}

fn sample_tools() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read lines from a source file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start": {"type": "integer"},
                        "end": {"type": "integer"}
                    },
                    "required": ["path"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Replace a target block in a file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "target": {"type": "string"},
                        "replacement": {"type": "string"}
                    },
                    "required": ["path", "target", "replacement"]
                }
            }
        }),
    ]
}

fn jinja_serving(frontend: crate::chat_frontend::ChatFrontend) -> Serving {
    let (mut serving, _) = agent_conformance::trace_serving_at_dsv41(128);
    serving.chat = frontend;
    serving.render = ember_core::RenderOptions {
        add_generation_prompt: true,
        enable_thinking: Some(false),
        ..ember_core::RenderOptions::default()
    };
    serving.contracts.model.vocabulary = 0;
    serving
}

fn admit_full_and_record(
    serving: &Serving,
    body: &[u8],
    path: &str,
) -> Result<(Value, ChatInput), anyhow::Error> {
    let req = parse_batch_json(body)?;
    let (input, hint) =
        match chat_input_with_raw(serving, &serving.tokenizer, &req, path, None, true)? {
            ChatInputRawOutcome::Admitted(input, hint) => (input, hint),
            ChatInputRawOutcome::Fallback => unreachable!("full path never returns Fallback"),
        };
    if let Some(hint) = hint.as_ref() {
        record_chat_raw_body_from_full(serving.raw_body_cache(), body, &req, hint, &input, false);
    }
    Ok((req, input))
}

fn assert_inputs_identical(fast: &ChatInput, expected: &ChatInput) {
    assert_eq!(fast.ids, expected.ids);
    assert_eq!(fast.budget, expected.budget);
    assert_eq!(fast.session_boundary, expected.session_boundary);
    assert_eq!(fast.own_session_boundary, expected.own_session_boundary);
    assert_eq!(fast.replay_anchor, expected.replay_anchor);
    assert_eq!(fast.exact_end_ok, expected.exact_end_ok);
    assert_eq!(fast.shared_head, expected.shared_head);
    assert_eq!(fast.reasoning_expected, expected.reasoning_expected);
    assert_eq!(fast.streaming, expected.streaming);
    assert_eq!(fast.include_usage, expected.include_usage);
    assert_eq!(fast.tool, expected.tool);
    match (&fast.native, &expected.native) {
        (Some(a), Some(b)) => {
            assert_eq!(a.format, b.format);
            assert_eq!(a.declared_tools, b.declared_tools);
            assert_eq!(a.selected_tool, b.selected_tool);
            assert_eq!(a.require_call, b.require_call);
            assert_eq!(a.allow_parallel, b.allow_parallel);
            assert_eq!(a.schemas, b.schemas);
            assert_eq!(a.starts_in_tool_calls, b.starts_in_tool_calls);
        }
        (None, None) => {}
        _ => panic!("native parser presence diverged"),
    }
}

#[test]
fn scanner_rejects_escaped_and_duplicate_keys_and_trailing_garbage() {
    let cache = RawChatPrefixCache::new();
    let seed_inner = br#"{"role":"user","content":"hello"}"#;
    let (serving, _) = agent_conformance::trace_serving_at_dsv41(128);
    let req1 = json!({
        "model": "test",
        "messages": [{"role": "user", "content": "hello"}],
        "tools": sample_tools(),
    });
    let b1 = serde_json::to_vec(&req1).unwrap();
    let _ = admit_full_and_record(&serving, &b1, "/v1/chat/completions").unwrap();
    assert_eq!(serving.raw_body_cache().stats(), (1, 1));
    let _ = (cache, seed_inner);

    let cid = serving.prompt_tokens().lock().unwrap().id();
    // Escaped top-level key `\u006dessages` must fail closed.
    let escaped = br#"{"model":"test","\u006dessages":[{"role":"user","content":"hello"}]}"#;
    assert!(scan_and_splice_chat_body(serving.raw_body_cache(), escaped, cid, true).is_none());

    // Duplicate top-level `messages` key must fail closed.
    let dup_msgs = br#"{"model":"test","messages":[{"role":"user","content":"hello"}],"messages":[{"role":"user","content":"override"}]}"#;
    assert!(scan_and_splice_chat_body(serving.raw_body_cache(), dup_msgs, cid, true).is_none());

    // Duplicate top-level `tools` key must fail closed.
    let tools_str = serde_json::to_string(&sample_tools()).unwrap();
    let dup_tools = format!(
        r#"{{"model":"test","tools":{tools_str},"tools":[],"messages":[{{"role":"user","content":"hello"}}]}}"#
    );
    assert!(
        scan_and_splice_chat_body(serving.raw_body_cache(), dup_tools.as_bytes(), cid, true)
            .is_none()
    );

    // Trailing comma in suffix must fail closed.
    let trailing_comma = br#"{"model":"test","messages":[{"role":"user","content":"hello"},]}"#;
    assert!(
        scan_and_splice_chat_body(serving.raw_body_cache(), trailing_comma, cid, true).is_none()
    );

    // Trailing garbage after root object must fail closed.
    let trailing_junk = br#"{"model":"test","messages":[{"role":"user","content":"hello"}]} extra"#;
    assert!(
        scan_and_splice_chat_body(serving.raw_body_cache(), trailing_junk, cid, true).is_none()
    );

    // Non-object root must fail closed.
    assert!(scan_and_splice_chat_body(serving.raw_body_cache(), b"[1,2,3]", cid, true).is_none());
}

#[test]
fn dead_prompt_cache_entries_are_pruned_and_never_shadow_live_prefix() {
    let (mut serving, _) = agent_conformance::trace_serving_at_dsv41(128);
    let (reference, _) = agent_conformance::trace_serving_at_dsv41(128);
    let turns = agent_conformance::trace_bodies("real-01");
    let prev = serde_json::to_vec(&turns[0]).unwrap();
    let next = serde_json::to_vec(&turns[1]).unwrap();
    let expected = chat_input(
        &reference,
        &reference.tokenizer,
        &turns[1],
        "/v1/chat/completions",
    )
    .unwrap();

    // Pass 1: seed turn 0, continue to turn 1 (cache now stores turn 1 for cache #1).
    let _ = admit_full_and_record(&serving, &prev, "/v1/chat/completions").unwrap();
    match admit_chat_raw_bytes(
        &serving,
        &serving.tokenizer,
        "",
        &next,
        "/v1/chat/completions",
        false,
        false,
    ) {
        RawAdmit::Admitted { input, .. } => assert_inputs_identical(&input, &expected),
        _ => panic!("pass 1 turn 1 missed raw body cache"),
    }

    // Swap to a fresh PromptTokenCache (simulating eviction / reset). The dead
    // longer turn 1 handle must not shadow the live shorter turn 0 prefix.
    serving.prompt_tokens = Arc::new(Mutex::new(
        crate::prompt_token_cache::PromptTokenCache::new(),
    ));
    let _ = admit_full_and_record(&serving, &prev, "/v1/chat/completions").unwrap();
    assert_eq!(serving.raw_body_cache().stats().0, 1);
    match admit_chat_raw_bytes(
        &serving,
        &serving.tokenizer,
        "",
        &next,
        "/v1/chat/completions",
        false,
        false,
    ) {
        RawAdmit::Admitted { input, .. } => assert_inputs_identical(&input, &expected),
        _ => panic!("pass 2 turn 1 was shadowed by dead cache entry"),
    }
}

#[test]
fn raw_byte_parity_across_all_native_families_and_legacy_fallback() {
    let families: Vec<(&str, Serving, Serving)> = vec![
        (
            "dsv41",
            agent_conformance::trace_serving_at_dsv41(128).0,
            agent_conformance::trace_serving_at_dsv41(128).0,
        ),
        (
            "qwen38",
            jinja_serving(native_qwen_frontend()),
            jinja_serving(native_qwen_frontend()),
        ),
        (
            "glm53",
            jinja_serving(native_glm_frontend()),
            jinja_serving(native_glm_frontend()),
        ),
    ];
    let tools = sample_tools();
    let path = "/v1/chat/completions";

    // Non-native legacy frontend (e.g. Gemma 4 legacy renderer) must fail closed cleanly.
    let gemma4 =
        crate::chat_frontend::ChatFrontend::select(Some(GEMMA4_TEMPLATE), "<|turn>model\n", None);
    let legacy_serving = jinja_serving(gemma4);
    let legacy_body = serde_json::to_vec(&json!({
        "model": "gemma4",
        "messages": [{"role": "user", "content": "Hello"}],
    }))
    .unwrap();
    assert!(matches!(
        admit_chat_raw_bytes(
            &legacy_serving,
            &legacy_serving.tokenizer,
            "",
            &legacy_body,
            path,
            false,
            true,
        ),
        RawAdmit::Fallback
    ));

    for (label, serving, reference) in families {
        let mut msgs = vec![
            json!({"role": "system", "content": "You are a coding assistant."}),
            json!({"role": "user", "content": "Inspect main.rs and fix the bug."}),
            json!({
                "role": "assistant",
                "content": "Reading the file.",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": "{\"path\":\"src/main.rs\",\"start\":1,\"end\":40}"
                    }
                }]
            }),
            json!({"role": "tool", "tool_call_id": "call_1", "content": "fn main() {}\n"}),
        ];

        // Turn 1: cold full admission populates raw body cache.
        let body1 = serde_json::to_vec(&json!({
            "model": label,
            "messages": msgs,
            "tools": tools,
            "max_tokens": 64,
            "stream": true,
        }))
        .unwrap();
        let (_, expected1) = admit_full_and_record(&serving, &body1, path).unwrap();
        assert_eq!(serving.raw_body_cache().stats(), (1, 1), "{label} seed");

        // Exact repeat of Turn 1 must hit raw-byte cache (both elided and retained tools).
        for allow_elide in [true, false] {
            match admit_chat_raw_bytes(
                &serving,
                &serving.tokenizer,
                "",
                &body1,
                path,
                false,
                allow_elide,
            ) {
                RawAdmit::Admitted { req, input, elided } => {
                    assert_inputs_identical(&input, &expected1);
                    assert!(elided.messages);
                    if allow_elide {
                        assert_eq!(req["tools"], json!([]));
                        assert_eq!(elided.tools_declared, Some(tools.len() as u32));
                    } else {
                        assert_eq!(req["tools"], json!(tools));
                        assert_eq!(elided.tools_declared, None);
                    }
                }
                other => panic!(
                    "{label} exact repeat (elide={allow_elide}) did not hit: {}",
                    matches!(other, RawAdmit::Fallback)
                ),
            }
        }

        // Turn 2 & Turn 3: multi-turn continuations (assistant + tool result, then user).
        msgs.push(json!({
            "role": "assistant",
            "content": "Patching main.rs.",
            "tool_calls": [{
                "id": "call_2",
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "arguments": "{\"path\":\"src/main.rs\",\"target\":\"{}\",\"replacement\":\"{ println!(\\\"ok\\\"); }\"}"
                }
            }]
        }));
        msgs.push(json!({"role": "tool", "tool_call_id": "call_2", "content": "applied"}));
        let turn2_val = json!({
            "model": label,
            "messages": msgs,
            "tools": tools,
            "max_tokens": 64,
            "stream": false,
        });
        let body2 = serde_json::to_vec(&turn2_val).unwrap();
        let expected2 = chat_input(&reference, &reference.tokenizer, &turn2_val, path).unwrap();

        let mut ref_prompt_ids = expected2.ids.clone();
        match admit_chat_raw_bytes(&serving, &serving.tokenizer, "", &body2, path, false, true) {
            RawAdmit::Admitted { input, .. } => {
                assert_inputs_identical(&input, &expected2);
                assert_eq!(input.ids, ref_prompt_ids);
            }
            _ => panic!("{label} turn 2 continuation missed raw body cache"),
        }
        // In-place replacement keeps 1 resident message slot for this session.
        assert_eq!(
            serving.raw_body_cache().stats().0,
            1,
            "{label} in-place replace"
        );

        // Turn 3: user follow-up on top of Turn 2.
        msgs.push(json!({"role": "assistant", "content": "Done!"}));
        msgs.push(json!({"role": "user", "content": "Add a unit test too."}));
        let turn3_val = json!({
            "model": label,
            "messages": msgs,
            "tools": tools,
            "max_tokens": 64,
            "stream": true,
        });
        let body3 = serde_json::to_vec(&turn3_val).unwrap();
        let expected3 = chat_input(&reference, &reference.tokenizer, &turn3_val, path).unwrap();
        match admit_chat_raw_bytes(&serving, &serving.tokenizer, "", &body3, path, false, false) {
            RawAdmit::Admitted { req, input, elided } => {
                assert_inputs_identical(&input, &expected3);
                assert_eq!(req["tools"], json!(tools));
                assert!(elided.messages);
                assert_eq!(elided.tools_declared, None);
            }
            _ => panic!("{label} turn 3 continuation missed raw body cache"),
        }

        // Cold Turn 1 of a DIFFERENT session sharing the same `tools` hits tools cache.
        let other_val = json!({
            "model": label,
            "messages": [
                {"role": "system", "content": "Different session."},
                {"role": "user", "content": "Check status."}
            ],
            "tools": tools,
            "max_tokens": 32,
        });
        let other_body = serde_json::to_vec(&other_val).unwrap();
        let expected_other =
            chat_input(&reference, &reference.tokenizer, &other_val, path).unwrap();
        match admit_chat_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            &other_body,
            path,
            false,
            true,
        ) {
            RawAdmit::Admitted { input, .. } => {
                assert_inputs_identical(&input, &expected_other);
            }
            _ => panic!("{label} cold Turn 1 with cached tools missed"),
        }
        assert_eq!(
            serving.raw_body_cache().stats(),
            (2, 1),
            "{label} two sessions"
        );
        ref_prompt_ids = expected_other.ids;
        assert!(!ref_prompt_ids.is_empty());
    }
}

#[test]
fn real_dsv41_recorded_traces_parity_across_turns() {
    let (serving, _) = agent_conformance::trace_serving_at_dsv41(128);
    let (reference, _) = agent_conformance::trace_serving_at_dsv41(128);
    let path = "/v1/chat/completions";

    for trace in ["real-01", "real-34"] {
        let turns = agent_conformance::trace_bodies(trace);
        assert!(turns.len() >= 4);
        let b0 = serde_json::to_vec(&turns[0]).unwrap();
        let (_, e0) = admit_full_and_record(&serving, &b0, path).unwrap();
        let r0 = chat_input(&reference, &reference.tokenizer, &turns[0], path).unwrap();
        assert_inputs_identical(&e0, &r0);

        for turn in &turns[1..4] {
            let body = serde_json::to_vec(turn).unwrap();
            let expected = chat_input(&reference, &reference.tokenizer, turn, path).unwrap();
            match admit_chat_raw_bytes(&serving, &serving.tokenizer, "", &body, path, false, false)
            {
                RawAdmit::Admitted { req, input, elided } => {
                    assert_inputs_identical(&input, &expected);
                    assert!(elided.messages);
                    assert_eq!(elided.tools_declared, None);
                    let mut expected_controls = turn.clone();
                    expected_controls
                        .as_object_mut()
                        .unwrap()
                        .shift_remove("messages");
                    let mut compact_req = req;
                    compact_req
                        .as_object_mut()
                        .unwrap()
                        .shift_remove("messages");
                    assert_eq!(compact_req, expected_controls);
                }
                _ => panic!("{trace} turn did not hit raw-byte prefix cache"),
            }
        }
    }
}

#[test]
fn suffix_validation_errors_and_fail_closed_cases_match_full_path() {
    let serving = jinja_serving(native_qwen_frontend());
    let path = "/v1/chat/completions";
    let tools = sample_tools();

    let base_msgs = vec![
        json!({"role": "system", "content": "Sys"}),
        json!({"role": "user", "content": "Run"}),
        json!({
            "role": "assistant",
            "content": "Calling",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}
            }]
        }),
        json!({"role": "tool", "tool_call_id": "call_1", "content": "ok"}),
    ];
    let body1 = serde_json::to_vec(&json!({
        "model": "qwen38",
        "messages": base_msgs,
        "tools": tools,
    }))
    .unwrap();
    let _ = admit_full_and_record(&serving, &body1, path).unwrap();

    // 1. Duplicate tool_call_id against cached prefix -> identical error string!
    let mut dup_id_msgs = base_msgs.clone();
    dup_id_msgs.push(json!({
        "role": "assistant",
        "content": "Dup",
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "read_file", "arguments": "{\"path\":\"b.rs\"}"}
        }]
    }));
    let dup_val = json!({"model": "qwen38", "messages": dup_id_msgs, "tools": tools});
    let dup_body = serde_json::to_vec(&dup_val).unwrap();
    let expected_err = chat_input(&serving, &serving.tokenizer, &dup_val, path)
        .err()
        .unwrap()
        .to_string();
    match admit_chat_raw_bytes(
        &serving,
        &serving.tokenizer,
        "",
        &dup_body,
        path,
        false,
        true,
    ) {
        RawAdmit::Rejected(err) => assert_eq!(err.to_string(), expected_err),
        _ => panic!("expected identical duplicate tool_call_id rejection"),
    }

    // 2. Unknown tool_call_id in suffix -> identical error string with exact index 4!
    let mut bad_tool_msgs = base_msgs.clone();
    bad_tool_msgs.push(json!({"role": "tool", "tool_call_id": "missing_99", "content": "x"}));
    let bad_tool_val = json!({"model": "qwen38", "messages": bad_tool_msgs, "tools": tools});
    let bad_tool_body = serde_json::to_vec(&bad_tool_val).unwrap();
    let expected_err = chat_input(&serving, &serving.tokenizer, &bad_tool_val, path)
        .err()
        .unwrap()
        .to_string();
    match admit_chat_raw_bytes(
        &serving,
        &serving.tokenizer,
        "",
        &bad_tool_body,
        path,
        false,
        true,
    ) {
        RawAdmit::Rejected(err) => assert_eq!(err.to_string(), expected_err),
        _ => panic!("expected identical unknown tool_call_id rejection"),
    }

    // 3. Invalid content part in suffix -> identical `message_index` (4:0)!
    let mut bad_part_msgs = base_msgs.clone();
    bad_part_msgs.push(json!({
        "role": "user",
        "content": [{"type": "video", "url": "x"}]
    }));
    let bad_part_val = json!({"model": "qwen38", "messages": bad_part_msgs, "tools": tools});
    let bad_part_body = serde_json::to_vec(&bad_part_val).unwrap();
    let expected_err = chat_input(&serving, &serving.tokenizer, &bad_part_val, path)
        .err()
        .unwrap()
        .to_string();
    match admit_chat_raw_bytes(
        &serving,
        &serving.tokenizer,
        "",
        &bad_part_body,
        path,
        false,
        true,
    ) {
        RawAdmit::Rejected(err) => assert_eq!(err.to_string(), expected_err),
        _ => panic!("expected identical content-part rejection"),
    }

    // 4. Suffix with image_url -> fails closed (Fallback), never admits with dropped image!
    let mut img_msgs = base_msgs.clone();
    img_msgs.push(json!({
        "role": "user",
        "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]
    }));
    let img_body =
        serde_json::to_vec(&json!({"model": "qwen38", "messages": img_msgs, "tools": tools}))
            .unwrap();
    assert!(matches!(
        admit_chat_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            &img_body,
            path,
            false,
            true
        ),
        RawAdmit::Fallback
    ));

    // 5. `tool_choice: "none"` with `allow_elide_tools = true` -> fails closed (Fallback)!
    let tc_none = serde_json::to_vec(&json!({
        "model": "qwen38",
        "messages": base_msgs,
        "tools": tools,
        "tool_choice": "none",
    }))
    .unwrap();
    assert!(matches!(
        admit_chat_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            &tc_none,
            path,
            false,
            true
        ),
        RawAdmit::Fallback
    ));

    // 6. `parallel_tool_calls: false` -> fails closed (Fallback)!
    let no_par = serde_json::to_vec(&json!({
        "model": "qwen38",
        "messages": base_msgs,
        "tools": tools,
        "parallel_tool_calls": false,
    }))
    .unwrap();
    assert!(matches!(
        admit_chat_raw_bytes(&serving, &serving.tokenizer, "", &no_par, path, false, true),
        RawAdmit::Fallback
    ));

    // 7. `keep_payload = true` -> always Fallback!
    assert!(matches!(
        admit_chat_raw_bytes(&serving, &serving.tokenizer, "", &body1, path, true, true),
        RawAdmit::Fallback
    ));

    // 8. Stream resume header + `stream: true` -> RawAdmit::StreamResume!
    let stream_body = serde_json::to_vec(&json!({
        "model": "qwen38",
        "messages": base_msgs,
        "tools": tools,
        "stream": true,
    }))
    .unwrap();
    assert!(matches!(
        admit_chat_raw_bytes(
            &serving,
            &serving.tokenizer,
            "Last-Event-ID: 1\r\n",
            &stream_body,
            path,
            false,
            true,
        ),
        RawAdmit::StreamResume
    ));

    // 9. Turn 1 with a single dropped empty user message (synthetic fallback)
    //    must NOT be cached as a prefix so Turn 2 matches full conversion!
    let serving_empty = jinja_serving(native_qwen_frontend());
    let empty_t1 = serde_json::to_vec(&json!({
        "model": "qwen38",
        "messages": [{"role": "user", "content": ""}],
    }))
    .unwrap();
    let _ = admit_full_and_record(&serving_empty, &empty_t1, path).unwrap();
    assert_eq!(serving_empty.raw_body_cache().stats().0, 0);
}

#[test]
fn concurrent_multithreaded_raw_admission_matches_reference() {
    let serving = jinja_serving(native_qwen_frontend());
    let path = "/v1/chat/completions";
    let tools = sample_tools();

    let seed_msgs = vec![
        json!({"role": "system", "content": "Shared system prompt."}),
        json!({"role": "user", "content": "Seed turn."}),
    ];
    let seed_body = serde_json::to_vec(&json!({
        "model": "qwen38",
        "messages": seed_msgs,
        "tools": tools,
    }))
    .unwrap();
    let _ = admit_full_and_record(&serving, &seed_body, path).unwrap();

    let env = Arc::new(serving.batch_prep_env(Arc::new(AtomicBool::new(false))));
    let ref_serving = jinja_serving(native_qwen_frontend());
    let ref_env = Arc::new(ref_serving.batch_prep_env(Arc::new(AtomicBool::new(false))));
    let tok = Arc::clone(&serving.tokenizer);

    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for tid in 0..4usize {
            let env = Arc::clone(&env);
            let ref_env = Arc::clone(&ref_env);
            let tok = Arc::clone(&tok);
            let base = seed_msgs.clone();
            let t = tools.clone();
            handles.push(scope.spawn(move || {
                for step in 0..8usize {
                    let mut m = base.clone();
                    m.push(json!({"role": "assistant", "content": format!("Reply {tid}-{step}")}));
                    m.push(json!({"role": "user", "content": format!("Follow-up {tid}-{step}")}));
                    let val = json!({"model": "qwen38", "messages": m, "tools": t});
                    let body = serde_json::to_vec(&val).unwrap();
                    let expected =
                        crate::serve::chat_input_with(ref_env.as_ref(), &tok, &val, path).unwrap();
                    match admit_chat_raw_bytes(env.as_ref(), &tok, "", &body, path, false, true) {
                        RawAdmit::Admitted { input, .. } => {
                            assert_inputs_identical(&input, &expected);
                        }
                        RawAdmit::Fallback => {
                            // Allowed if another thread replaced the shared parent entry first.
                            let req = parse_batch_json(&body).unwrap();
                            let (got, hint) = match chat_input_with_raw(
                                env.as_ref(),
                                &tok,
                                &req,
                                path,
                                None,
                                true,
                            )
                            .unwrap()
                            {
                                ChatInputRawOutcome::Admitted(input, hint) => (input, hint),
                                ChatInputRawOutcome::Fallback => unreachable!(),
                            };
                            if let Some(hint) = hint.as_ref() {
                                record_chat_raw_body_from_full(
                                    env.raw_body_cache(),
                                    &body,
                                    &req,
                                    hint,
                                    &got,
                                    false,
                                );
                            }
                            assert_inputs_identical(&got, &expected);
                        }
                        other => panic!(
                            "unexpected outcome on thread {tid} step {step}: {}",
                            matches!(other, RawAdmit::StreamResume)
                        ),
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });
}

#[test]
fn structural_alignment_rejects_equal_count_drop_plus_synthetic_insert() {
    // Equal length (2 == 2), but raw[0] was dropped and a synthetic system
    // preamble was prepended: count-only checks would accept this, while
    // structural comparison must reject it.
    let raw = vec![
        json!({"role": "user", "content": "first"}),
        json!({"role": "assistant", "content": "second"}),
    ];
    let synthetic = vec![
        ember_core::Message::system("synthetic preamble"),
        ember_core::Message::assistant("second"),
    ];
    assert!(!raw_messages_structurally_aligned(
        &raw, &synthetic, true, true
    ));
    assert!(!raw_messages_structurally_aligned(
        &raw, &synthetic, false, false
    ));

    // Same roles and count, but mutated system content (e.g. appended
    // instruction) must also be rejected.
    let raw_sys = vec![
        json!({"role": "system", "content": "base"}),
        json!({"role": "user", "content": "hi"}),
    ];
    let mutated_sys = vec![
        ember_core::Message::system("base\n\nextra instruction"),
        ember_core::Message::user("hi"),
    ];
    assert!(!raw_messages_structurally_aligned(
        &raw_sys,
        &mutated_sys,
        true,
        false
    ));

    // Genuine 1:1 conversion (including normalise_replayed_replies on
    // assistant tool_calls) must pass.
    let raw_aligned = vec![
        json!({"role": "system", "content": "base"}),
        json!({
            "role": "assistant",
            "content": "checking\n\n",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}
            }]
        }),
        json!({"role": "tool", "tool_call_id": "call_1", "content": "ok"}),
    ];
    let converted = vec![
        ember_core::Message::system("base"),
        ember_core::Message {
            role: "assistant".into(),
            content: "checking".into(),
            reasoning: None,
            tool_calls: vec![ember_core::chat::ToolCallMessage {
                id: Some("call_1".into()),
                name: "read_file".into(),
                arguments: json!({"path": "a.rs"}),
            }],
            tool_call_id: None,
        },
        ember_core::Message {
            role: "tool".into(),
            content: "ok".into(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: Some("call_1".into()),
        },
    ];
    assert!(raw_messages_structurally_aligned(
        &raw_aligned,
        &converted,
        true,
        true
    ));
    assert!(!raw_messages_structurally_aligned(
        &raw_aligned,
        &converted,
        true,
        false
    ));
}

#[test]
fn fallback_paths_do_not_skew_prompt_token_cache_counters() {
    let (serving, _) = agent_conformance::trace_serving_at_dsv41(128);
    let path = "/v1/chat/completions";
    let tools = sample_tools();
    let base_msgs = vec![
        json!({"role": "system", "content": "Sys"}),
        json!({"role": "user", "content": "Run"}),
        json!({
            "role": "assistant",
            "content": "Calling",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}
            }]
        }),
        json!({"role": "tool", "tool_call_id": "call_1", "content": "ok"}),
    ];
    let seed_body = serde_json::to_vec(&json!({
        "model": "dsv41",
        "messages": base_msgs,
        "tools": tools,
    }))
    .unwrap();
    let _ = admit_full_and_record(&serving, &seed_body, path).unwrap();

    let snap = || {
        let s = serving.prompt_tokens().lock().unwrap().stats();
        (
            s.hits,
            s.reused_tokens,
            s.render_hits,
            s.render_reused_bytes,
        )
    };

    // Fail-closed cases that match the cached raw prefix/tools must leave
    // PromptTokenCache counters strictly untouched.
    let mut dev_msgs = base_msgs.clone();
    dev_msgs.push(json!({"role": "developer", "content": "override"}));
    let mut empty_suffix = base_msgs.clone();
    empty_suffix.push(json!({"role": "user", "content": ""}));
    let cases = [
        serde_json::to_vec(&json!({
            "model": "dsv41",
            "messages": base_msgs,
            "tools": tools,
            "tool_choice": "none",
        }))
        .unwrap(),
        serde_json::to_vec(&json!({
            "model": "dsv41",
            "messages": base_msgs,
            "tools": tools,
            "parallel_tool_calls": false,
        }))
        .unwrap(),
        serde_json::to_vec(&json!({
            "model": "dsv41",
            "messages": dev_msgs,
            "tools": tools,
        }))
        .unwrap(),
        serde_json::to_vec(&json!({
            "model": "dsv41",
            "messages": empty_suffix,
            "tools": tools,
        }))
        .unwrap(),
    ];

    for (idx, body) in cases.iter().enumerate() {
        let before = snap();
        assert!(
            matches!(
                admit_chat_raw_bytes(&serving, &serving.tokenizer, "", body, path, false, true),
                RawAdmit::Fallback
            ),
            "case {idx} should fail closed to Fallback"
        );
        assert_eq!(
            snap(),
            before,
            "case {idx} must not skew PromptTokenCache counters on Fallback"
        );
    }
}

fn coding_agent_tools(count: usize, non_canonical: bool) -> Vec<Value> {
    (0..count)
        .map(|i| {
            let mut props = serde_json::Map::new();
            for p in 0..6 {
                props.insert(
                    format!("arg_{p}"),
                    json!({
                        "type": if p % 3 == 0 { "string" } else { "integer" },
                        "description": format!("Parameter {p} for coding tool {i} controlling workspace path or range.")
                    }),
                );
            }
            let mut fn_obj = serde_json::Map::new();
            if non_canonical {
                fn_obj.insert(
                    "description".into(),
                    json!(format!(
                        "Coding tool {i}: inspect, edit, or search workspace files."
                    )),
                );
                fn_obj.insert("name".into(), json!(format!("tool_{i:02}")));
                if i == 0 {
                    fn_obj.insert("parameters".into(), json!({}));
                } else {
                    fn_obj.insert(
                        "parameters".into(),
                        json!({
                            "type": "object",
                            "properties": props,
                            "required": ["arg_0"]
                        }),
                    );
                }
            } else {
                fn_obj.insert("name".into(), json!(format!("tool_{i:02}")));
                fn_obj.insert(
                    "description".into(),
                    json!(format!(
                        "Coding tool {i}: inspect, edit, or search workspace files."
                    )),
                );
                fn_obj.insert(
                    "parameters".into(),
                    json!({
                        "type": "object",
                        "properties": props,
                        "required": ["arg_0"]
                    }),
                );
            }
            let mut outer = serde_json::Map::new();
            outer.insert("type".into(), json!("function"));
            outer.insert("function".into(), Value::Object(fn_obj));
            Value::Object(outer)
        })
        .collect()
}

#[test]
fn qwen38_and_glm53_non_canonical_tools_c32_and_long_context_parity() {
    let path = "/v1/chat/completions";
    let tools_noncanon = coding_agent_tools(8, true);
    let tools_changed = coding_agent_tools(9, true);

    // 1. Non-canonical tools + C32 round-robin on both Qwen 3.8 and GLM 5.3 (raw + DOM).
    for (label, serving, oracle) in [
        (
            "qwen38",
            jinja_serving(native_qwen_frontend()),
            jinja_serving(native_qwen_frontend()),
        ),
        (
            "glm53",
            jinja_serving(native_glm_frontend()),
            jinja_serving(native_glm_frontend()),
        ),
    ] {
        let mut sessions: Vec<Vec<Value>> = (0..32)
            .map(|sid| {
                vec![
                    json!({"role": "system", "content": "You are a coding assistant."}),
                    json!({"role": "user", "content": format!("Agent {sid:02}: inspect lib.rs")}),
                ]
            })
            .collect();

        for turn in 0..3usize {
            for (sid, msgs) in sessions.iter_mut().enumerate() {
                if turn > 0 {
                    let cid = format!("s{sid}_t{turn}");
                    msgs.push(json!({
                        "role": "assistant",
                        "content": format!("Checking file {sid}-{turn}"),
                        "tool_calls": [{
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": "tool_01",
                                "arguments": format!("{{\"arg_0\":\"src/m_{sid}_{turn}.rs\"}}")
                            }
                        }]
                    }));
                    msgs.push(json!({
                        "role": "tool",
                        "tool_call_id": format!("s{sid}_t{turn}"),
                        "content": format!("fn m_{sid}_{turn}() {{}}")
                    }));
                }
                let req_val = json!({
                    "model": label,
                    "messages": msgs,
                    "tools": tools_noncanon,
                    "max_tokens": 32,
                });
                let body = serde_json::to_vec(&req_val).unwrap();
                let input = if turn == 0 {
                    admit_full_and_record(&serving, &body, path).unwrap().1
                } else {
                    match admit_chat_raw_bytes(
                        &serving,
                        &serving.tokenizer,
                        "",
                        &body,
                        path,
                        false,
                        true,
                    ) {
                        RawAdmit::Admitted { input, elided, .. } => {
                            assert!(elided.messages);
                            assert_eq!(elided.tools_declared, Some(8));
                            input
                        }
                        _ => panic!("{label} agent {sid} turn {turn} missed raw cache"),
                    }
                };
                if sid % 8 == 0 {
                    let expected = chat_input(&oracle, &oracle.tokenizer, &req_val, path).unwrap();
                    assert_inputs_identical(&input, &expected);
                    // Also verify DOM path (`chat_input` directly, skipping raw_body_cache).
                    let dom_got = chat_input(&serving, &serving.tokenizer, &req_val, path).unwrap();
                    assert_inputs_identical(&dom_got, &expected);
                }
            }
        }

        // Mid-session tool menu change must fail closed cleanly and match oracle.
        let mut changed_msgs = sessions[0].clone();
        changed_msgs.push(json!({"role": "assistant", "content": "Done."}));
        changed_msgs.push(json!({"role": "user", "content": "Use tool_08."}));
        let changed_val = json!({
            "model": label,
            "messages": changed_msgs,
            "tools": tools_changed,
            "max_tokens": 32,
        });
        let changed_body = serde_json::to_vec(&changed_val).unwrap();
        let expected = chat_input(&oracle, &oracle.tokenizer, &changed_val, path).unwrap();
        let got = match admit_chat_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            &changed_body,
            path,
            false,
            true,
        ) {
            RawAdmit::Admitted { input, .. } => input,
            RawAdmit::Fallback => {
                admit_full_and_record(&serving, &changed_body, path)
                    .unwrap()
                    .1
            }
            _ => panic!("unexpected rejection on tool menu change"),
        };
        assert_inputs_identical(&got, &expected);
    }

    // 2. Long-context Qwen 3.8 session > 400 KB (charge > 1.2 MiB, crossing old 1 MiB cliff)
    //    must stay cached in BOTH RenderOutputCache and RawChatPrefixCache.
    let long_serving = jinja_serving(native_qwen_frontend());
    let long_oracle = jinja_serving(native_qwen_frontend());
    let tools = coding_agent_tools(8, false);
    let big_file = "pub fn compute_block(idx: usize) -> usize { idx ^ 0x55aa }\n".repeat(7_500);
    assert!(big_file.len() > 400_000);
    let mut long_msgs = vec![
        json!({"role": "system", "content": "Long-context systems engineer."}),
        json!({"role": "user", "content": big_file}),
    ];
    let body0 = serde_json::to_vec(&json!({
        "model": "qwen38",
        "messages": long_msgs,
        "tools": tools,
        "max_tokens": 32,
    }))
    .unwrap();
    let _ = admit_full_and_record(&long_serving, &body0, path).unwrap();
    assert_eq!(long_serving.raw_body_cache().stats().0, 1);

    long_msgs.push(json!({"role": "assistant", "content": "Reviewed all lines."}));
    long_msgs.push(json!({"role": "user", "content": "Check line 10."}));
    let val1 = json!({
        "model": "qwen38",
        "messages": long_msgs,
        "tools": tools,
        "max_tokens": 32,
    });
    let body1 = serde_json::to_vec(&val1).unwrap();
    match admit_chat_raw_bytes(
        &long_serving,
        &long_serving.tokenizer,
        "",
        &body1,
        path,
        false,
        true,
    ) {
        RawAdmit::Admitted { input, elided, .. } => {
            assert!(elided.messages);
            let expected = chat_input(&long_oracle, &long_oracle.tokenizer, &val1, path).unwrap();
            assert_inputs_identical(&input, &expected);
        }
        _ => panic!("long-context > 400 KB turn fell off the raw/render cache cliff"),
    }
}

#[test]
#[ignore]
fn bench_jinja_multiturn_c1_c32_c64_and_long_context() {
    use sha2::{Digest, Sha256};
    use std::time::Instant;

    fn tokenizer_with_markers(markers: &[&str]) -> Arc<ember_core::Tokenizer> {
        let mut doc: Value = serde_json::from_slice(&crate::recipe_conformance::fixture_bytes(
            "tokenizer.json.zst",
        ))
        .unwrap();
        let added = doc["added_tokens"].as_array_mut().unwrap();
        let mut next_id = added
            .iter()
            .filter_map(|t| t.get("id").and_then(Value::as_u64))
            .max()
            .unwrap_or(130_000)
            + 1;
        for &marker in markers {
            if !added
                .iter()
                .any(|t| t.get("content").and_then(Value::as_str) == Some(marker))
            {
                added.push(json!({
                    "id": next_id,
                    "content": marker,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                }));
                next_id += 1;
            }
        }
        Arc::new(ember_core::Tokenizer::from_json(&serde_json::to_vec(&doc).unwrap()).unwrap())
    }

    let qwen_tok = tokenizer_with_markers(&["<|im_start|>", "<|im_end|>", "<think>", "</think>"]);
    let glm_tok = tokenizer_with_markers(&[
        "[gMASK]",
        "<sop>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|observation|>",
        "<think>",
        "</think>",
    ]);
    let qwen_serving = || {
        let mut s = jinja_serving(native_qwen_frontend());
        s.tokenizer = Arc::clone(&qwen_tok);
        s
    };
    let glm_serving = || {
        let mut s = jinja_serving(native_glm_frontend());
        s.tokenizer = Arc::clone(&glm_tok);
        s
    };

    let path = "/v1/chat/completions";
    let tools_canon = coding_agent_tools(20, false);
    let tools_noncanon = coding_agent_tools(20, true);
    let tools_flat: Vec<Value> = tools_canon
        .iter()
        .map(|t| {
            let f = &t["function"];
            json!({
                "type": "function",
                "name": f["name"],
                "description": f["description"],
                "parameters": f["parameters"],
            })
        })
        .collect();
    let stamp = crate::serve::RequestStamp::from_headers("X-Ember-Request-Stamp: 1.01\r\n");

    let mut hasher = Sha256::new();
    let mut feed_ids = |tag: &str, step: usize, ids: &[u32]| {
        hasher.update(tag.as_bytes());
        hasher.update((step as u64).to_le_bytes());
        hasher.update((ids.len() as u64).to_le_bytes());
        for &id in ids {
            hasher.update(id.to_le_bytes());
        }
    };

    let admit_chat_or_fallback = |serving: &Serving, body: &[u8]| -> (ChatInput, bool) {
        match admit_chat_raw_bytes(serving, &serving.tokenizer, "", body, path, false, true) {
            RawAdmit::Admitted { input, .. } => (input, true),
            RawAdmit::Fallback => (admit_full_and_record(serving, body, path).unwrap().1, false),
            _ => panic!("unexpected rejection in benchmark"),
        }
    };

    let admit_responses_or_fallback = |serving: &Serving, body: &[u8]| -> (ChatInput, bool) {
        match admit_responses_raw_bytes(serving, &serving.tokenizer, "", body, &stamp, false, true)
        {
            RawResponsesAdmit::Admitted { input, .. } => (input, true),
            RawResponsesAdmit::Fallback => {
                let req = parse_batch_json(body).unwrap();
                let parsed = crate::serve::responses_input_with_raw(
                    serving,
                    &serving.tokenizer,
                    &req,
                    &stamp,
                    true,
                )
                .unwrap();
                if let Some(hint) = parsed.hint.as_ref() {
                    record_responses_raw_body_from_full(
                        serving.raw_body_cache(),
                        body,
                        &req,
                        &parsed.chat,
                        hint,
                        parsed.cached_tools,
                        &parsed.input,
                        parsed.fast_ok,
                        false,
                    );
                }
                (parsed.input, false)
            }
            RawResponsesAdmit::Rejected(e) => panic!("unexpected responses rejection: {e:?}"),
        }
    };

    let initial_ctx =
        "pub fn inspect_module(idx: usize, mask: u64) -> u64 { mask.rotate_left(idx as u32) }\n"
            .repeat(1_800);
    let turn_output =
        "pub fn handle_turn(step: usize, acc: u64) -> u64 { acc.wrapping_add(step as u64) }\n"
            .repeat(6);

    // 1 & 2. C1 30-turn warm `/v1/chat/completions` (canonical + non-canonical 20 tools, ~160 KB history).
    for (name, tools) in [
        ("qwen38_c1_30turn_raw_warm", &tools_canon),
        ("qwen38_c1_30turn_noncanon_raw_warm", &tools_noncanon),
    ] {
        let serving = qwen_serving();
        let mut msgs = vec![
            json!({"role": "system", "content": "You are an expert Rust coding agent."}),
            json!({"role": "user", "content": format!("Audit the runtime admission pipeline.\n{initial_ctx}")}),
        ];
        let mut bodies = Vec::with_capacity(30);
        for t in 0..30usize {
            if t > 0 {
                let cid = format!("call_{t}");
                msgs.push(json!({
                    "role": "assistant",
                    "content": format!("Inspecting module {t}."),
                    "tool_calls": [{
                        "id": cid,
                        "type": "function",
                        "function": {
                            "name": format!("tool_{:02}", t % 20),
                            "arguments": format!("{{\"arg_0\":\"src/mod_{t}.rs\",\"arg_1\":{t}}}")
                        }
                    }]
                }));
                msgs.push(json!({
                    "role": "tool",
                    "tool_call_id": format!("call_{t}"),
                    "content": format!("// file mod_{t}.rs\n{turn_output}")
                }));
            }
            bodies.push(
                serde_json::to_vec(&json!({
                    "model": "qwen38",
                    "messages": msgs,
                    "tools": tools,
                    "max_tokens": 64,
                }))
                .unwrap(),
            );
        }
        let (in0, _) = admit_chat_or_fallback(&serving, &bodies[0]);
        feed_ids(name, 0, &in0.ids);
        let t0 = Instant::now();
        let mut hits = 0usize;
        for (idx, body) in bodies.iter().enumerate().skip(1) {
            let (inp, hit) = admit_chat_or_fallback(&serving, body);
            hits += usize::from(hit);
            feed_ids(name, idx, &inp.ids);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / 29.0;
        eprintln!("BENCH_ROW workload={name} turns=29 us_per_turn={us:.2} raw_hits={hits}");
    }

    // 3. C1 30-turn warm `/v1/responses` (20 flat tools, Qwen 3.8, ~160 KB history).
    {
        let name = "qwen38_c1_30turn_responses_warm";
        let serving = qwen_serving();
        let mut items = vec![json!({
            "role": "user",
            "content": format!("Audit the runtime.\n{initial_ctx}")
        })];
        let mut bodies = Vec::with_capacity(30);
        for t in 0..30usize {
            if t > 0 {
                let cid = format!("resp_{t}");
                items.push(json!({
                    "type": "function_call",
                    "call_id": cid,
                    "name": format!("tool_{:02}", t % 20),
                    "arguments": format!("{{\"arg_0\":\"src/r_{t}.rs\",\"arg_1\":{t}}}")
                }));
                items.push(json!({
                    "type": "function_call_output",
                    "call_id": format!("resp_{t}"),
                    "output": format!("// resp file {t}\n{turn_output}")
                }));
            }
            bodies.push(
                serde_json::to_vec(&json!({
                    "model": "qwen38",
                    "instructions": "You are an expert Rust coding agent.",
                    "input": items,
                    "tools": tools_flat,
                    "max_output_tokens": 64,
                }))
                .unwrap(),
            );
        }
        let (in0, _) = admit_responses_or_fallback(&serving, &bodies[0]);
        feed_ids(name, 0, &in0.ids);
        let t0 = Instant::now();
        let mut hits = 0usize;
        for (idx, body) in bodies.iter().enumerate().skip(1) {
            let (inp, hit) = admit_responses_or_fallback(&serving, body);
            hits += usize::from(hit);
            feed_ids(name, idx, &inp.ids);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / 29.0;
        eprintln!("BENCH_ROW workload={name} turns=29 us_per_turn={us:.2} raw_hits={hits}");
    }

    // 4. C1 long-context 420 KB+ warm Qwen 3.8 (crosses old 1 MiB RenderOutputCache cliff).
    {
        let name = "qwen38_c1_long_context_420kb_warm";
        let serving = qwen_serving();
        let big_doc =
            "pub fn verify_page(slot: usize) -> usize { slot.rotate_left(3) }\n".repeat(6_400);
        let mut msgs = vec![
            json!({"role": "system", "content": "Long-context Rust code auditor."}),
            json!({"role": "user", "content": big_doc}),
            json!({"role": "assistant", "content": "Loaded workspace context."}),
            json!({"role": "user", "content": "Begin auditing sections."}),
        ];
        let mut bodies = Vec::with_capacity(11);
        for t in 0..11usize {
            if t > 0 {
                let cid = format!("lc_{t}");
                msgs.push(json!({
                    "role": "assistant",
                    "content": format!("Checking section {t}."),
                    "tool_calls": [{
                        "id": cid,
                        "type": "function",
                        "function": {
                            "name": "tool_00",
                            "arguments": format!("{{\"arg_0\":\"section_{t}.rs\"}}")
                        }
                    }]
                }));
                msgs.push(json!({
                    "role": "tool",
                    "tool_call_id": format!("lc_{t}"),
                    "content": format!("fn section_{t}() {{}}\n")
                }));
            }
            bodies.push(
                serde_json::to_vec(&json!({
                    "model": "qwen38",
                    "messages": msgs,
                    "tools": tools_canon,
                    "max_tokens": 64,
                }))
                .unwrap(),
            );
        }
        let (in0, _) = admit_chat_or_fallback(&serving, &bodies[0]);
        feed_ids(name, 0, &in0.ids);
        let t0 = Instant::now();
        let mut hits = 0usize;
        for (idx, body) in bodies.iter().enumerate().skip(1) {
            let (inp, hit) = admit_chat_or_fallback(&serving, body);
            hits += usize::from(hit);
            feed_ids(name, idx, &inp.ids);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / 10.0;
        eprintln!("BENCH_ROW workload={name} turns=10 us_per_turn={us:.2} raw_hits={hits}");
    }

    // 5 & 8. C32 and C64 round-robin raw warm Qwen 3.8 (~40 KB/session).
    let agent_ctx =
        "pub fn route_lane(id: usize) -> usize { id.wrapping_mul(2654435761) }\n".repeat(450);
    for (name, agents, turns) in [
        ("qwen38_c32_round_robin_raw_warm", 32usize, 5usize),
        ("qwen38_c64_round_robin_raw_warm", 64usize, 3usize),
    ] {
        let serving = qwen_serving();
        let mut histories: Vec<Vec<Value>> = (0..agents)
            .map(|sid| {
                vec![
                    json!({"role": "system", "content": "You are a coding agent."}),
                    json!({"role": "user", "content": format!("Agent {sid:03}: inspect crate.\n{agent_ctx}")}),
                    json!({"role": "assistant", "content": format!("Ready for agent {sid:03}.")}),
                    json!({"role": "user", "content": "Start loop."}),
                ]
            })
            .collect();
        let mut rounds: Vec<Vec<Vec<u8>>> = Vec::with_capacity(turns);
        for t in 0..turns {
            let mut round_bodies = Vec::with_capacity(agents);
            for (sid, msgs) in histories.iter_mut().enumerate() {
                if t > 0 {
                    let cid = format!("a{sid}_t{t}");
                    msgs.push(json!({
                        "role": "assistant",
                        "content": format!("Agent {sid} step {t}."),
                        "tool_calls": [{
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": format!("tool_{:02}", (sid + t) % 20),
                                "arguments": format!("{{\"arg_0\":\"a{sid}_f{t}.rs\"}}")
                            }
                        }]
                    }));
                    msgs.push(json!({
                        "role": "tool",
                        "tool_call_id": format!("a{sid}_t{t}"),
                        "content": format!("// agent {sid} turn {t}\n{turn_output}")
                    }));
                }
                round_bodies.push(
                    serde_json::to_vec(&json!({
                        "model": "qwen38",
                        "messages": msgs,
                        "tools": tools_canon,
                        "max_tokens": 64,
                    }))
                    .unwrap(),
                );
            }
            rounds.push(round_bodies);
        }
        for (sid, body) in rounds[0].iter().enumerate() {
            let (inp, _) = admit_chat_or_fallback(&serving, body);
            feed_ids(name, sid, &inp.ids);
        }
        let t0 = Instant::now();
        let mut hits = 0usize;
        let mut warm_turns = 0usize;
        for (t, round) in rounds.iter().enumerate().skip(1) {
            for (sid, body) in round.iter().enumerate() {
                let (inp, hit) = admit_chat_or_fallback(&serving, body);
                hits += usize::from(hit);
                warm_turns += 1;
                feed_ids(name, t * agents + sid, &inp.ids);
            }
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / warm_turns as f64;
        eprintln!(
            "BENCH_ROW workload={name} turns={warm_turns} us_per_turn={us:.2} raw_hits={hits}"
        );
    }

    // 6 & 7. C32 round-robin DOM (`chat_input` / `lookup_raw`, e.g. `keep_payload = true`) on Qwen 3.8 & GLM 5.3.
    for (name, make_serving) in [
        (
            "qwen38_c32_round_robin_dom_warm",
            &qwen_serving as &dyn Fn() -> Serving,
        ),
        (
            "glm53_c32_round_robin_dom_warm",
            &glm_serving as &dyn Fn() -> Serving,
        ),
    ] {
        let serving = make_serving();
        let agents = 32usize;
        let turns = 5usize;
        let mut histories: Vec<Vec<Value>> = (0..agents)
            .map(|sid| {
                vec![
                    json!({"role": "system", "content": "You are a coding agent."}),
                    json!({"role": "user", "content": format!("Agent {sid:03}: inspect crate.\n{agent_ctx}")}),
                    json!({"role": "assistant", "content": format!("Ready for agent {sid:03}.")}),
                    json!({"role": "user", "content": "Start loop."}),
                ]
            })
            .collect();
        let mut rounds: Vec<Vec<Value>> = Vec::with_capacity(turns);
        for t in 0..turns {
            let mut round_reqs = Vec::with_capacity(agents);
            for (sid, msgs) in histories.iter_mut().enumerate() {
                if t > 0 {
                    let cid = format!("d{sid}_t{t}");
                    msgs.push(json!({
                        "role": "assistant",
                        "content": format!("Agent {sid} step {t}."),
                        "tool_calls": [{
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": format!("tool_{:02}", (sid + t) % 20),
                                "arguments": format!("{{\"arg_0\":\"d{sid}_f{t}.rs\"}}")
                            }
                        }]
                    }));
                    msgs.push(json!({
                        "role": "tool",
                        "tool_call_id": format!("d{sid}_t{t}"),
                        "content": format!("// dom agent {sid} turn {t}\n{turn_output}")
                    }));
                }
                round_reqs.push(json!({
                    "model": name,
                    "messages": msgs,
                    "tools": tools_canon,
                    "max_tokens": 64,
                }));
            }
            rounds.push(round_reqs);
        }
        for (sid, req) in rounds[0].iter().enumerate() {
            let inp = chat_input(&serving, &serving.tokenizer, req, path).unwrap();
            feed_ids(name, sid, &inp.ids);
        }
        let t0 = Instant::now();
        let mut warm_turns = 0usize;
        for (t, round) in rounds.iter().enumerate().skip(1) {
            for (sid, req) in round.iter().enumerate() {
                let inp = chat_input(&serving, &serving.tokenizer, req, path).unwrap();
                warm_turns += 1;
                feed_ids(name, t * agents + sid, &inp.ids);
            }
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / warm_turns as f64;
        eprintln!("BENCH_ROW workload={name} turns={warm_turns} us_per_turn={us:.2} raw_hits=0");
    }

    // 9. Honest cold Turn 0 measurement (Qwen 3.8, 20 tools).
    {
        let name = "qwen38_c1_cold_turn0";
        let bodies: Vec<Vec<u8>> = (0..16usize)
            .map(|i| {
                serde_json::to_vec(&json!({
                    "model": "qwen38",
                    "messages": [
                        {"role": "system", "content": "You are an expert Rust coding agent."},
                        {"role": "user", "content": format!("Cold turn {i}: review module {i}.\n{turn_output}")}
                    ],
                    "tools": tools_canon,
                    "max_tokens": 64,
                }))
                .unwrap()
            })
            .collect();
        let t0 = Instant::now();
        for (i, body) in bodies.iter().enumerate() {
            let fresh = qwen_serving();
            let (_, inp) = admit_full_and_record(&fresh, body, path).unwrap();
            feed_ids(name, i, &inp.ids);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / bodies.len() as f64;
        eprintln!(
            "BENCH_ROW workload={name} turns={} us_per_turn={us:.2} raw_hits=0",
            bodies.len()
        );
    }

    // 10. Honest untouched-path DSML C1 30-turn warm `/v1/chat/completions`.
    {
        let name = "dsv41_c1_30turn_raw_warm";
        let (serving, _) = agent_conformance::trace_serving_at_dsv41(128);
        let mut msgs = vec![
            json!({"role": "system", "content": "You are an expert Rust coding agent."}),
            json!({"role": "user", "content": format!("Audit the runtime admission pipeline.\n{initial_ctx}")}),
        ];
        let mut bodies = Vec::with_capacity(30);
        for t in 0..30usize {
            if t > 0 {
                let cid = format!("ds_{t}");
                msgs.push(json!({
                    "role": "assistant",
                    "content": format!("Inspecting module {t}."),
                    "tool_calls": [{
                        "id": cid,
                        "type": "function",
                        "function": {
                            "name": format!("tool_{:02}", t % 20),
                            "arguments": format!("{{\"arg_0\":\"src/ds_{t}.rs\",\"arg_1\":{t}}}")
                        }
                    }]
                }));
                msgs.push(json!({
                    "role": "tool",
                    "tool_call_id": format!("ds_{t}"),
                    "content": format!("// dsml file {t}\n{turn_output}")
                }));
            }
            bodies.push(
                serde_json::to_vec(&json!({
                    "model": "dsv41",
                    "messages": msgs,
                    "tools": tools_canon,
                    "max_tokens": 64,
                }))
                .unwrap(),
            );
        }
        let (in0, _) = admit_chat_or_fallback(&serving, &bodies[0]);
        feed_ids(name, 0, &in0.ids);
        let t0 = Instant::now();
        let mut hits = 0usize;
        for (idx, body) in bodies.iter().enumerate().skip(1) {
            let (inp, hit) = admit_chat_or_fallback(&serving, body);
            hits += usize::from(hit);
            feed_ids(name, idx, &inp.ids);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / 29.0;
        eprintln!("BENCH_ROW workload={name} turns=29 us_per_turn={us:.2} raw_hits={hits}");
    }

    let digest = hasher.finalize();
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    eprintln!("BENCH_PARITY_SHA256={hex}");
}

#[test]
fn admit_chat_raw_bytes_shared_controls_shell_hit_donor_key_order_and_bounds() {
    let path = "/v1/chat/completions";
    let (serving, _) = agent_conformance::trace_serving_at_dsv41(128);
    let (reference, _) = agent_conformance::trace_serving_at_dsv41(128);
    let tools = sample_tools();

    // Turn 0: non-alphabetical top-level key order so wire key-order preservation is proven.
    let mut msgs = vec![
        json!({"role": "system", "content": "DeepSeek Flash coding agent."}),
        json!({"role": "user", "content": "Inspect src/lib.rs."}),
    ];
    let turn0_val = json!({
        "temperature": 0.6,
        "model": "deepseek-flash",
        "tools": tools,
        "messages": msgs,
        "max_tokens": 128,
        "stream": false
    });
    let body0 = serde_json::to_vec(&turn0_val).unwrap();
    let req0 = parse_batch_json(&body0).unwrap();
    let (input0, hint0) =
        match chat_input_with_raw(&serving, &serving.tokenizer, &req0, path, None, true).unwrap() {
            ChatInputRawOutcome::Admitted(input, hint) => (input, hint),
            ChatInputRawOutcome::Fallback => unreachable!(),
        };
    let shared0 = record_chat_raw_body_and_compact(
        serving.raw_body_cache(),
        &body0,
        req0,
        hint0.as_ref(),
        &input0,
        false,
    );
    let expected0 = crate::serve::batch::compact_shared_req(turn0_val.clone(), false);
    assert_eq!(shared0.as_ref(), expected0.as_ref());
    assert_eq!(
        serde_json::to_string(shared0.as_ref()).unwrap(),
        serde_json::to_string(expected0.as_ref()).unwrap(),
        "compacted controls+tools JSON key order must match wire order"
    );

    // Turn 1: identical controls (max_tokens = 128) -> exact controls-shell Arc hit!
    msgs.push(json!({
        "role": "assistant",
        "content": "Reading.",
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "read_file", "arguments": "{\"path\":\"src/lib.rs\"}"}
        }]
    }));
    msgs.push(json!({"role": "tool", "tool_call_id": "call_1", "content": "fn main() {}"}));
    let turn1_val = json!({
        "temperature": 0.6,
        "model": "deepseek-flash",
        "tools": tools,
        "messages": msgs,
        "max_tokens": 128,
        "stream": false
    });
    let body1 = serde_json::to_vec(&turn1_val).unwrap();
    let expected_in1 = chat_input(&reference, &reference.tokenizer, &turn1_val, path).unwrap();
    let shared1 =
        match admit_chat_raw_bytes_shared(&serving, &serving.tokenizer, "", &body1, path, false) {
            RawAdmitShared::Admitted { req, input, elided } => {
                assert!(elided.messages);
                assert_eq!(elided.tools_declared, None);
                assert_inputs_identical(&input, &expected_in1);
                req
            }
            _ => panic!("Turn 1 must hit shared controls shell"),
        };
    assert!(
        Arc::ptr_eq(&shared0, &shared1),
        "identical controls+tools must share the exact same Arc<Value>"
    );

    // Turn 2: changed max_tokens (128 -> 256) -> ToolsDonor path preserves exact key order.
    msgs.push(json!({"role": "assistant", "content": "Done."}));
    msgs.push(json!({"role": "user", "content": "Add a doc comment."}));
    let turn2_val = json!({
        "temperature": 0.6,
        "model": "deepseek-flash",
        "tools": tools,
        "messages": msgs,
        "max_tokens": 256,
        "stream": false
    });
    let body2 = serde_json::to_vec(&turn2_val).unwrap();
    let expected_in2 = chat_input(&reference, &reference.tokenizer, &turn2_val, path).unwrap();
    let expected_req2 = crate::serve::batch::compact_shared_req(turn2_val.clone(), false);
    let shared2 =
        match admit_chat_raw_bytes_shared(&serving, &serving.tokenizer, "", &body2, path, false) {
            RawAdmitShared::Admitted { req, input, elided } => {
                assert!(elided.messages);
                assert_eq!(elided.tools_declared, None);
                assert_inputs_identical(&input, &expected_in2);
                req
            }
            _ => panic!("Turn 2 must hit matched messages + donor tools"),
        };
    assert!(!Arc::ptr_eq(&shared0, &shared2));
    assert_eq!(shared2.as_ref(), expected_req2.as_ref());
    assert_eq!(
        serde_json::to_string(shared2.as_ref()).unwrap(),
        serde_json::to_string(expected_req2.as_ref()).unwrap(),
        "donor-materialized shell must preserve exact wire key order"
    );

    // Path B: sibling cold session sharing the exact same tools + controls reuses shared0 Arc.
    let sibling_val = json!({
        "temperature": 0.6,
        "model": "deepseek-flash",
        "tools": tools,
        "messages": [
            {"role": "system", "content": "Different agent session."},
            {"role": "user", "content": "Run checks."}
        ],
        "max_tokens": 128,
        "stream": false
    });
    let sibling_body = serde_json::to_vec(&sibling_val).unwrap();
    let expected_sib = chat_input(&reference, &reference.tokenizer, &sibling_val, path).unwrap();
    let shared_sib = match admit_chat_raw_bytes_shared(
        &serving,
        &serving.tokenizer,
        "",
        &sibling_body,
        path,
        false,
    ) {
        RawAdmitShared::Admitted { req, input, elided } => {
            assert!(!elided.messages);
            assert_eq!(elided.tools_declared, None);
            assert_inputs_identical(&input, &expected_sib);
            req
        }
        _ => panic!("Path B cold sibling with cached tools must admit via shared shell"),
    };
    assert!(
        Arc::ptr_eq(&shared0, &shared_sib),
        "Path B sibling with matching controls+tools must reuse Turn 0's Arc<Value>"
    );

    // Path A with tool_choice: "none" changes the rendered system turn (no tool
    // block), so render_lookup_prematched must fail closed to `Fallback`.
    let tc_none_val = json!({
        "temperature": 0.6,
        "model": "deepseek-flash",
        "tools": tools,
        "messages": msgs,
        "tool_choice": "none",
        "max_tokens": 128,
        "stream": false
    });
    let tc_none_body = serde_json::to_vec(&tc_none_val).unwrap();
    assert!(
        matches!(
            admit_chat_raw_bytes_shared(
                &serving,
                &serving.tokenizer,
                "",
                &tc_none_body,
                path,
                false,
            ),
            RawAdmitShared::Fallback
        ),
        "switching from tool_choice=auto to tool_choice=none must fail closed to re-render"
    );

    // Disqualifying key (`response_format`) must fail closed to `Fallback`.
    let rf_body = serde_json::to_vec(&json!({
        "model": "deepseek-flash",
        "messages": msgs,
        "response_format": {"type": "json_object"},
        "max_tokens": 128
    }))
    .unwrap();
    assert!(matches!(
        admit_chat_raw_bytes_shared(&serving, &serving.tokenizer, "", &rf_body, path, false),
        RawAdmitShared::Fallback
    ));

    // Path C: changed uncached tools carrying an inverted exact-decimal numeric bound
    // must never be admitted (either failing closed to `Fallback` where the full path
    // runs `validate_raw_request_schema_bounds` or returning `Rejected` directly).
    let bad_tools_raw = format!(
        "{{\"model\":\"deepseek-flash\",\"messages\":{},\"tools\":[{{\"type\":\"function\",\"function\":{{\"name\":\"f\",\"parameters\":{{\"type\":\"object\",\"properties\":{{\"x\":{{\"type\":\"number\",\"minimum\":1000000000000000000001,\"maximum\":1000000000000000000000}}}}}}}}}}],\"max_tokens\":128}}",
        serde_json::to_string(&msgs).unwrap(),
    );
    assert!(matches!(
        admit_chat_raw_bytes_shared(
            &serving,
            &serving.tokenizer,
            "",
            bad_tools_raw.as_bytes(),
            path,
            false,
        ),
        RawAdmitShared::Fallback | RawAdmitShared::Rejected(_)
    ));
    let bad_val = parse_batch_json(bad_tools_raw.as_bytes()).unwrap();
    assert!(
        ember_core::grammar_schema::validate_raw_request_schema_bounds(
            &bad_val,
            bad_tools_raw.as_bytes(),
        )
        .is_err()
    );
}

#[test]
fn chunked_raw_byte_prefix_flattens_and_msg_meta_scales_past_512_entries() {
    // 1. Cross MAX_PREFIX_CHUNKS (32) and verify tail-first and full equality at every step.
    let mut flat = b"{\"role\":\"system\",\"content\":\"base\"}".to_vec();
    let mut prefix = RawBytePrefix::from_slice(&flat);
    for turn in 1..=40usize {
        let suffix = format!(",{{\"role\":\"user\",\"content\":\"turn-{turn:03}\"}}");
        flat.extend_from_slice(suffix.as_bytes());
        prefix = prefix.extended(suffix.as_bytes());
        assert_eq!(prefix.len(), flat.len());
        assert!(prefix.matches(&flat), "turn {turn} exact match");
        assert!(
            prefix.chunks.len() <= MAX_PREFIX_CHUNKS,
            "chunk count must stay bounded after flattening"
        );
        // Flip last byte (tail chunk) and first byte (head chunk).
        let mut bad_tail = flat.clone();
        *bad_tail.last_mut().unwrap() ^= 1;
        assert!(!prefix.matches(&bad_tail), "turn {turn} tail mismatch");
        let mut bad_head = flat.clone();
        bad_head[0] ^= 1;
        assert!(!prefix.matches(&bad_head), "turn {turn} head mismatch");
        assert!(!prefix.matches(&flat[..flat.len() - 1]), "length mismatch");
    }

    // 2. Populate 600 distinct entries in RawChatPrefixCache (C512 scale) and verify
    //    msg_meta filtering finds the exact entry and ignores dead DSML weak handles.
    let cache = RawChatPrefixCache::new();
    let live_prefix = Arc::new(crate::prompt_token_cache::SharedRenderedPrefix::test_dummy());
    let dead_weak = {
        let tmp = Arc::new(crate::prompt_token_cache::SharedRenderedPrefix::test_dummy());
        Arc::downgrade(&tmp)
    };
    assert_eq!(dead_weak.strong_count(), 0);
    for i in 0..600usize {
        let raw = format!(
            "{{\"role\":\"system\",\"content\":\"shared-preamble-0123456789012345678901234567890123456789\"}},{{\"role\":\"user\",\"content\":\"session-{i:04}-payload\"}}"
        );
        let handle = RawRenderHandle::Dsml {
            prefix: if i % 2 == 0 {
                Arc::downgrade(&live_prefix)
            } else {
                dead_weak.clone()
            },
            msg_len: 2,
            normalise_replies: true,
        };
        if handle.is_live() {
            cache.record_messages_full(raw.as_bytes(), 2, 7, HashSet::new(), handle, None);
        }
    }
    assert_eq!(cache.stats().0, 300);
    let probe = format!(
        "{{\"messages\":[{{\"role\":\"system\",\"content\":\"shared-preamble-0123456789012345678901234567890123456789\"}},{{\"role\":\"user\",\"content\":\"session-{:04}-payload\"}},{{\"role\":\"assistant\",\"content\":\"ok\"}}]}}",
        298
    );
    let inner_start = probe.find("[{\"role").unwrap() + 1;
    let (cands, count) = cache.message_candidates(probe.as_bytes(), inner_start, 7);
    assert_eq!(count, 1);
    let hit = cands[0].as_ref().unwrap();
    assert!(hit
        .raw_inner
        .matches(&probe.as_bytes()[inner_start..inner_start + hit.raw_inner.len()]));
    // Drop live_prefix -> all handles become dead and candidates must return 0.
    drop(live_prefix);
    let (_, dead_count) = cache.message_candidates(probe.as_bytes(), inner_start, 7);
    assert_eq!(dead_count, 0);
}

#[test]
fn raw_body_cache_shared_system_burst_matches_cold_chat_input_bit_for_bit() {
    const P: &str = "/v1/chat/completions";
    let (s, _) = agent_conformance::trace_serving_at_dsv41(128);
    let (r, _) = agent_conformance::trace_serving_at_dsv41(128);
    let bodies: Vec<Vec<u8>> = ["real-01", "real-02", "real-03", "real-04"]
        .iter()
        .map(|id| serde_json::to_vec(&agent_conformance::trace_bodies(id)[0]).unwrap())
        .collect();
    let admit = |b: &[u8]| admit_chat_raw_bytes_shared(&s, &s.tokenizer, "", b, P, false);
    let cold = |v: &Value| chat_input(&r, &r.tokenizer, v, P).unwrap();

    assert!(matches!(admit(&bodies[0]), RawAdmitShared::Fallback));
    let req0 = parse_batch_json(&bodies[0]).unwrap();
    let ChatInputRawOutcome::Admitted(in0, h0) =
        chat_input_with_raw(&s, &s.tokenizer, &req0, P, None, true).unwrap()
    else {
        panic!("expected cold admit");
    };
    let _ = record_chat_raw_body_and_compact(
        s.raw_body_cache(),
        &bodies[0],
        req0,
        h0.as_ref(),
        &in0,
        false,
    );
    assert_eq!(s.raw_body_cache().stats().0, 1);

    for (idx, body) in bodies.iter().enumerate().skip(1) {
        let exp_req = parse_batch_json(body).unwrap();
        let exp = cold(&exp_req);
        let mut exp_ctrl = exp_req.clone();
        exp_ctrl.as_object_mut().unwrap().shift_remove("messages");
        let RawAdmitShared::Admitted { req, input, elided } = admit(body) else {
            panic!("sibling {idx} must hit shared-system Path A");
        };
        assert!(elided.messages);
        assert_eq!(req.as_ref(), &exp_ctrl);
        assert_eq!(input.ids, exp.ids);
        assert_eq!(input.session_boundary, exp.session_boundary);
        assert_eq!(input.shared_head, exp.shared_head);
        assert_eq!(input.exact_end_ok, exp.exact_end_ok);
    }
    assert_eq!(s.raw_body_cache().stats().0, 4);

    let b5 = serde_json::to_vec(&agent_conformance::trace_bodies("real-05")[0]).unwrap();
    let exp5 = cold(&parse_batch_json(&b5).unwrap());
    let RawAdmit::Admitted { input, elided, .. } =
        admit_chat_raw_bytes(&s, &s.tokenizer, "", &b5, P, false, true)
    else {
        panic!("single-rank sibling must hit shared system");
    };
    assert!(elided.messages);
    assert_eq!(input.ids, exp5.ids);
    assert_eq!(input.session_boundary, exp5.session_boundary);

    let t1_req = agent_conformance::trace_bodies("real-02")[1].clone();
    let exp_t1 = cold(&t1_req);
    let t1_body = serde_json::to_vec(&t1_req).unwrap();
    let RawAdmitShared::Admitted { input, elided, .. } = admit(&t1_body) else {
        panic!("real-02 turn 1 must hit Path A");
    };
    assert!(elided.messages);
    assert_eq!(input.ids, exp_t1.ids);
    assert_eq!(input.session_boundary, exp_t1.session_boundary);

    let mut sys_only = parse_batch_json(&bodies[0]).unwrap();
    sys_only["messages"].as_array_mut().unwrap().truncate(2);
    match admit(&serde_json::to_vec(&sys_only).unwrap()) {
        RawAdmitShared::Admitted { elided, input, .. } => {
            assert!(!elided.messages);
            assert_eq!(input.ids, cold(&sys_only).ids);
        }
        RawAdmitShared::Fallback => {}
        _ => panic!("unexpected refusal on system-only body"),
    }

    let mut low_effort = parse_batch_json(&bodies[1]).unwrap();
    low_effort["reasoning_effort"] = json!("low");
    let low_effort_body = serde_json::to_vec(&low_effort).unwrap();
    assert!(matches!(admit(&low_effort_body), RawAdmitShared::Fallback));
    assert_ne!(
        cold(&low_effort).ids,
        cold(&parse_batch_json(&bodies[1]).unwrap()).ids
    );
}

fn tiny_packed_grammar_request() -> ember_core::grammar::GrammarRequest {
    let tok = Arc::new(
        ember_core::Tokenizer::from_json(
            br#"{
              "version":"1.0",
              "added_tokens":[],
              "model":{"vocab":{"{":1,"}":2,"\"":3,":":4,",":5,"a":6,"0":7," ":8,"<eos>":9},"merges":[]}
            }"#,
        )
        .expect("tiny grammar tokenizer"),
    );
    let words = tok.id_bound().div_ceil(32);
    let eng = ember_core::grammar::GrammarEngine::from_tokenizer(&tok, &[9], words)
        .expect("grammar engine");
    crate::grammar_serve::compile_speculative_grammar(&eng, json!({"type": "object"}))
        .expect("compile packed grammar")
}

#[test]
fn raw_body_cache_rejects_inverted_exact_bounds_and_packed_grammar_skips_caching() {
    const PATH: &str = "/v1/chat/completions";
    let (mut serving, _) = agent_conformance::trace_serving_at_dsv41(128);
    let body0 = serde_json::to_vec(&agent_conformance::trace_bodies("real-01")[0]).unwrap();
    let req0 = parse_batch_json(&body0).unwrap();
    let ChatInputRawOutcome::Admitted(mut in0, h0) =
        chat_input_with_raw(&serving, &serving.tokenizer, &req0, PATH, None, true).unwrap()
    else {
        panic!("expected cold admit");
    };

    // 1. A packed_grammar-constrained request (`grammar == None && packed_grammar == Some(..)`)
    //    must neither populate RawChatPrefixCache nor strip `"messages"` during compaction.
    in0.packed_grammar = Some(tiny_packed_grammar_request());
    assert!(in0.has_grammar());
    record_chat_raw_body_from_full(
        serving.raw_body_cache(),
        &body0,
        &req0,
        h0.as_ref().expect("hint"),
        &in0,
        false,
    );
    assert_eq!(
        serving.raw_body_cache().stats(),
        (0, 0),
        "record_chat_raw_body_from_full must skip packed_grammar requests"
    );
    let compacted_packed = record_chat_raw_body_and_compact(
        serving.raw_body_cache(),
        &body0,
        req0.clone(),
        h0.as_ref(),
        &in0,
        false,
    );
    assert_eq!(
        serving.raw_body_cache().stats(),
        (0, 0),
        "record_chat_raw_body_and_compact must skip packed_grammar requests"
    );
    assert!(
        compacted_packed.get("messages").is_some(),
        "compact_shared_req must preserve payload when packed_grammar is active"
    );
    in0.packed_grammar = None;

    // 2. Seed cache with the unconstrained Turn-0 request (caches both messages and tools).
    record_chat_raw_body_from_full(
        serving.raw_body_cache(),
        &body0,
        &req0,
        h0.as_ref().expect("hint"),
        &in0,
        false,
    );
    let (msgs_cached, tools_cached) = serving.raw_body_cache().stats();
    assert_eq!((msgs_cached, tools_cached), (1, 1));

    // 3. Single-path `admit_chat_raw_bytes` hitting cached `tools` with an
    //    inverted exact-decimal numeric bound in `response_format` must reject
    //    (not silently admit with f64-rounded bounds).
    let words = serving.tokenizer.id_bound().div_ceil(32);
    let eng = ember_core::grammar::GrammarEngine::from_tokenizer(&serving.tokenizer, &[1], words)
        .expect("dsv41 grammar engine");
    let mut masks = crate::serve::mtp::packed_mask::PackedMasks::new(
        crate::packed_mask_contract::Layout {
            drafts_va: 0x1000_0000,
            mask_va: 0x2000_0000,
            batch: 4,
            depth: 1,
            width: 2,
            words,
        },
        Arc::clone(&serving.tokenizer),
    )
    .expect("packed masks");
    masks.attach_grammar_engine(eng);
    serving.packed_masks = Some(masks);
    serving.mtp_catalog = Some(crate::serve::tests::mtp_seam_catalog());
    serving.mtp = true;
    serving.contract = true;

    let model = req0["model"].as_str().unwrap_or("deepseek-flash");
    let tools_range = scan_chat_raw_spans(&body0)
        .and_then(|s| s.tools_range)
        .expect("trace body0 has tools span");
    let cached_tools_json = std::str::from_utf8(&body0[tools_range]).expect("utf8 tools");
    let bad_rf_raw = format!(
        "{{\"model\":\"{model}\",\"messages\":[{{\"role\":\"user\",\"content\":\"return json\"}}],\"tools\":{cached_tools_json},\"response_format\":{{\"type\":\"json_schema\",\"json_schema\":{{\"name\":\"s\",\"schema\":{{\"type\":\"object\",\"properties\":{{\"x\":{{\"type\":\"number\",\"minimum\":1000000000000000000001,\"maximum\":1000000000000000000000}}}}}}}}}},\"max_tokens\":32}}"
    );
    match admit_chat_raw_bytes(
        &serving,
        &serving.tokenizer,
        "",
        bad_rf_raw.as_bytes(),
        PATH,
        false,
        true,
    ) {
        RawAdmit::Rejected(err) => {
            let refusal = err
                .downcast_ref::<crate::grammar_serve::GrammarRefusal>()
                .unwrap_or_else(|| {
                    panic!("must reject with GrammarRefusal::unsupported_schema, got: {err:#}")
                });
            assert_eq!(refusal.code(), "unsupported_schema");
        }
        RawAdmit::Admitted { .. } => {
            panic!(
                "admit_chat_raw_bytes must reject inverted exact decimal bounds in response_format"
            )
        }
        RawAdmit::Fallback => panic!("cached tools path should hit and reject directly"),
        RawAdmit::StreamResume => panic!("unexpected StreamResume"),
    }
    assert_eq!(
        serving.raw_body_cache().stats(),
        (1, 1),
        "rejected schema-bounds request must not pollute RawChatPrefixCache"
    );

    // 4. A valid packed_grammar structured-output request hitting cached `tools`
    //    must admit with `packed_grammar.is_some()` and NOT insert its
    //    response_format-rendered messages into RawChatPrefixCache.
    let ok_rf_raw = format!(
        "{{\"model\":\"{model}\",\"messages\":[{{\"role\":\"user\",\"content\":\"return valid json\"}}],\"tools\":{cached_tools_json},\"response_format\":{{\"type\":\"json_schema\",\"json_schema\":{{\"name\":\"s\",\"schema\":{{\"type\":\"object\",\"properties\":{{\"x\":{{\"type\":\"integer\",\"minimum\":1,\"maximum\":10}}}}}}}}}},\"max_tokens\":32}}"
    );
    match admit_chat_raw_bytes(
        &serving,
        &serving.tokenizer,
        "",
        ok_rf_raw.as_bytes(),
        PATH,
        false,
        true,
    ) {
        RawAdmit::Admitted { input, .. } => {
            assert!(input.grammar.is_none());
            assert!(input.packed_grammar.is_some());
        }
        RawAdmit::Fallback => {}
        RawAdmit::Rejected(err) => panic!("valid response_format must admit: {err:#}"),
        RawAdmit::StreamResume => panic!("unexpected StreamResume"),
    }
    assert_eq!(
        serving.raw_body_cache().stats(),
        (1, 1),
        "packed_grammar response_format admission must not pollute RawChatPrefixCache"
    );
}

#[test]
fn side_table_record_fast_exits_stay_read_parallel_and_promote_cold_entries() {
    use std::sync::mpsc;
    use std::time::Duration;

    let make_draft = |name: &str| -> (Vec<u8>, CachedToolsDraft) {
        let req = json!({
            "tools": [{
                "type": "function",
                "function": {"name": name, "parameters": {"type": "object"}}
            }]
        });
        let raw = serde_json::to_vec(&req["tools"]).unwrap();
        let plan = crate::grammar_serve::tool_plan(&req).unwrap().unwrap();
        let draft = CachedToolsDraft::from_native_plan(&plan, Arc::new(serde_json::Map::new()));
        (raw, draft)
    };

    let cache = Arc::new(RawChatPrefixCache::default());

    // Seed 3 controls shells and 3 tools entries (all hot: pos < SIDE_TABLE_PROMOTE_MIN_POS).
    let mut shells = Vec::new();
    let mut tools = Vec::new();
    for i in 0..3usize {
        let shell_bytes =
            format!("{{\"model\":\"dsv41\",\"temperature\":0.{i},\"stream\":true}}").into_bytes();
        let shell_fp = xxhash_rust::xxh3::xxh3_64(&shell_bytes);
        let compacted = Arc::new(json!({"model": "dsv41", "stream": true}));
        cache.record_controls_shell(&shell_bytes, shell_fp, (i + 1) as u64, compacted);
        shells.push((shell_bytes, shell_fp, (i + 1) as u64));

        let (raw_tools, draft) = make_draft(&format!("hot_tool_{i}"));
        let id = cache
            .record_tools_draft(&raw_tools, draft)
            .expect("insert hot tool");
        tools.push((raw_tools, id, format!("hot_tool_{i}")));
    }

    let (shell0_ptr, shell2_ptr, tool0_ptr, tool2_ptr, shells_bytes_before, tools_bytes_before) = {
        let g = cache.state.read().unwrap();
        assert_eq!(g.controls_shells.len(), 3);
        assert_eq!(g.tools.len(), 3);
        (
            Arc::as_ptr(&g.controls_shells[0]),
            Arc::as_ptr(&g.controls_shells[2]),
            Arc::as_ptr(&g.tools[0]),
            Arc::as_ptr(&g.tools[2]),
            g.controls_shells_bytes,
            g.tools_bytes,
        )
    };

    // Hold a shared read lock on this thread while a worker calls both record
    // methods on MRU-front (pos=0) and hot non-front (pos=2) entries. Any
    // exclusive write-lock escalation would block until timeout.
    let reader = cache.state.read().unwrap();
    let (tx, rx) = mpsc::channel();
    let worker_cache = Arc::clone(&cache);
    let hot_shells = shells.clone();
    let hot_tools = tools.clone();
    let worker = std::thread::spawn(move || {
        for idx in [0usize, 2usize] {
            let (ref sb, fp, tid) = hot_shells[idx];
            worker_cache.record_controls_shell(
                sb,
                fp,
                tid,
                Arc::new(json!({"model": "dsv41", "stream": true})),
            );
            let (ref raw_t, expected_id, ref name) = hot_tools[idx];
            let (_, draft) = make_draft(name);
            let got_id = worker_cache
                .record_tools_draft(raw_t, draft)
                .expect("hot tool hit");
            assert_eq!(got_id, expected_id);
        }
        let _ = tx.send(());
    });
    let completed = rx.recv_timeout(Duration::from_secs(2));
    drop(reader);
    worker.join().expect("worker joined cleanly");
    assert!(
        completed.is_ok(),
        "hot record_controls_shell/record_tools_draft must stay read-parallel without write locks"
    );

    // Order, Arc identity, and byte charges stayed untouched on hot hits.
    {
        let g = cache.state.read().unwrap();
        assert_eq!(Arc::as_ptr(&g.controls_shells[0]), shell0_ptr);
        assert_eq!(Arc::as_ptr(&g.controls_shells[2]), shell2_ptr);
        assert_eq!(Arc::as_ptr(&g.tools[0]), tool0_ptr);
        assert_eq!(Arc::as_ptr(&g.tools[2]), tool2_ptr);
        assert_eq!(g.controls_shells_bytes, shells_bytes_before);
        assert_eq!(g.tools_bytes, tools_bytes_before);
    }

    // Push enough newer entries so entry 0 becomes cold (pos >= SIDE_TABLE_PROMOTE_MIN_POS).
    for i in 3..=SIDE_TABLE_PROMOTE_MIN_POS {
        let sb =
            format!("{{\"model\":\"dsv41\",\"temperature\":0.{i},\"stream\":true}}").into_bytes();
        let fp = xxhash_rust::xxh3::xxh3_64(&sb);
        cache.record_controls_shell(
            &sb,
            fp,
            (i + 1) as u64,
            Arc::new(json!({"model": "dsv41", "stream": true})),
        );
        let (raw_t, draft) = make_draft(&format!("hot_tool_{i}"));
        cache.record_tools_draft(&raw_t, draft).expect("insert");
    }
    let (cold_shell_ptr, cold_tool_ptr, shells_bytes_cold, tools_bytes_cold) = {
        let g = cache.state.read().unwrap();
        let last = SIDE_TABLE_PROMOTE_MIN_POS;
        (
            Arc::as_ptr(&g.controls_shells[last]),
            Arc::as_ptr(&g.tools[last]),
            g.controls_shells_bytes,
            g.tools_bytes,
        )
    };

    // Re-recording the cold entry promotes it to MRU head without reallocating.
    let (ref cold_sb, cold_fp, cold_tid) = shells[0];
    cache.record_controls_shell(
        cold_sb,
        cold_fp,
        cold_tid,
        Arc::new(json!({"model": "dsv41", "stream": true})),
    );
    let (ref cold_raw_t, cold_expected_id, ref cold_name) = tools[0];
    let (_, cold_draft) = make_draft(cold_name);
    assert_eq!(
        cache.record_tools_draft(cold_raw_t, cold_draft),
        Some(cold_expected_id)
    );
    {
        let g = cache.state.read().unwrap();
        assert_eq!(Arc::as_ptr(&g.controls_shells[0]), cold_shell_ptr);
        assert_eq!(Arc::as_ptr(&g.tools[0]), cold_tool_ptr);
        assert_eq!(g.controls_shells_bytes, shells_bytes_cold);
        assert_eq!(g.tools_bytes, tools_bytes_cold);
    }
}
