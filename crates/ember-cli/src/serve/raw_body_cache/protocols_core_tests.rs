use super::*;
use crate::serve::tests::pair;
use crate::serve::{
    agent_conformance, chat_input_with, messages_plan_stamped, prepare_batch_lane,
    responses_input_with, responses_input_with_raw, Serving,
};
use serde_json::json;
use std::sync::atomic::AtomicBool;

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

fn native_gemma4_frontend() -> crate::chat_frontend::ChatFrontend {
    crate::chat_frontend::ChatFrontend::select(Some(GEMMA4_TEMPLATE), "<|turn>model\n", None)
}

pub(in super::super) fn family_serving(family: &str) -> Serving {
    let (mut serving, _) = agent_conformance::trace_serving_at_dsv41(128);
    match family {
        "dsv41" => serving,
        "qwen38" => {
            serving.chat = native_qwen_frontend();
            serving.render = ember_core::RenderOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                ..ember_core::RenderOptions::default()
            };
            serving.contracts.model.vocabulary = 0;
            serving
        }
        "glm53" => {
            serving.chat = native_glm_frontend();
            serving.render = ember_core::RenderOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                ..ember_core::RenderOptions::default()
            };
            serving.contracts.model.vocabulary = 0;
            serving
        }
        "gemma4" => {
            serving.chat = native_gemma4_frontend();
            serving.render = ember_core::RenderOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                ..ember_core::RenderOptions::default()
            };
            serving.contracts.model.vocabulary = 0;
            serving
        }
        other => panic!("unknown family {other}"),
    }
}

pub(in super::super) fn flat_responses_tools() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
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
        }),
        json!({
            "type": "function",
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
        }),
        json!({
            "type": "function",
            "name": "run_command",
            "description": "Run a shell command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "cmd": {"type": "string"},
                    "timeout_ms": {"type": "integer"}
                },
                "required": ["cmd"]
            }
        }),
        json!({
            "type": "function",
            "name": "search_repo",
            "description": "Search workspace files with ripgrep.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "glob": {"type": "string"}
                },
                "required": ["pattern"]
            }
        }),
    ]
}

pub(in super::super) fn assert_chat_inputs_equal(fast: &ChatInput, expected: &ChatInput) {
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
    assert_eq!(fast.include_timings, expected.include_timings);
    assert_eq!(fast.tool, expected.tool);
    assert_eq!(fast.n, expected.n);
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

pub(in super::super) fn assert_responses_plans_equal(
    fast: &ResponsesPlan,
    expected: &ResponsesPlan,
) {
    assert_eq!(fast.id, expected.id);
    assert_eq!(fast.created_at, expected.created_at);
    assert_eq!(fast.metadata, expected.metadata);
    assert_eq!(fast.tools.as_deref(), expected.tools.as_deref());
    assert_eq!(fast.parallel_tool_calls, expected.parallel_tool_calls);
    assert_eq!(fast.tool_choice, expected.tool_choice);
}

pub(in super::super) fn admit_responses_full_and_record<C: ChatInputContext>(
    serving: &C,
    tokenizer: &ember_core::Tokenizer,
    body: &[u8],
    stamp: &RequestStamp,
) -> Result<(Value, ChatInput, ResponsesPlan), ProtocolError> {
    let req = parse_batch_json(body).expect("valid JSON");
    let parsed = responses_input_with_raw(serving, tokenizer, &req, stamp, true)?;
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
    Ok((parsed.chat, parsed.input, parsed.plan))
}

pub(in super::super) fn admit_messages_full_and_record<C: ChatInputContext>(
    serving: &C,
    tokenizer: &ember_core::Tokenizer,
    body: &[u8],
    stamp: &RequestStamp,
    deepseek_surface: bool,
) -> Result<(Value, ChatInput, MessagesPlan), anyhow::Error> {
    let req = parse_batch_json(body)?;
    let (canonical, plan) = messages_plan_stamped(&req, stamp, deepseek_surface)
        .map_err(|e| anyhow::anyhow!("{}", e.message))?;
    let (input, hint) =
        match chat_input_with_raw(serving, tokenizer, &canonical, "/v1/messages", None, true)? {
            ChatInputRawOutcome::Admitted(input, hint) => (input, hint),
            ChatInputRawOutcome::Fallback => unreachable!(),
        };
    if let Some(hint) = hint.as_ref() {
        record_messages_raw_body_from_full(
            serving.raw_body_cache(),
            body,
            &canonical,
            hint,
            &input,
            deepseek_surface,
            true,
            false,
        );
    }
    Ok((canonical, input, plan))
}

#[test]
fn responses_multiturn_exact_parity_all_native_families() {
    let tools = flat_responses_tools();
    let instructions = "You are a careful systems engineer. Always verify with tests.";
    let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.42\r\n");

    for family in ["dsv41", "qwen38", "glm53"] {
        let serving = family_serving(family);
        let oracle = family_serving(family);

        let mut items = vec![json!({
            "role": "user",
            "content": "Inspect crates/ember-cli/src/serve/handle.rs lines 1-40."
        })];
        let turn1 = serde_json::to_vec(&json!({
            "model": "test-model",
            "instructions": instructions,
            "input": items,
            "tools": tools,
            "tool_choice": "auto",
            "parallel_tool_calls": true,
            "max_output_tokens": 64,
            "stream": true,
            "metadata": {"session": family}
        }))
        .unwrap();

        // Cold Turn 1 returns Fallback, then populates cache.
        assert!(matches!(
            admit_responses_raw_bytes(
                &serving,
                &serving.tokenizer,
                "",
                &turn1,
                &stamp,
                false,
                true,
            ),
            RawResponsesAdmit::Fallback
        ));
        let (full_req1, full_in1, full_plan1) =
            admit_responses_full_and_record(&serving, &serving.tokenizer, &turn1, &stamp).unwrap();
        let (oracle_req1, oracle_in1, oracle_plan1) = responses_input_with(
            &oracle,
            &oracle.tokenizer,
            &parse_batch_json(&turn1).unwrap(),
            &stamp,
        )
        .unwrap();
        assert_eq!(full_req1, oracle_req1);
        assert_chat_inputs_equal(&full_in1, &oracle_in1);
        assert_responses_plans_equal(&full_plan1, &oracle_plan1);
        assert_eq!(serving.raw_body_cache().protocol_stats(), (1, 1, 0));

        // Turn 2: append assistant message + function_call + function_call_output.
        items.push(json!({"role": "assistant", "content": "Reading handle.rs now."}));
        items.push(json!({
            "type": "function_call",
            "call_id": "call_1",
            "name": "read_file",
            "arguments": "{\"path\":\"crates/ember-cli/src/serve/handle.rs\",\"start\":1,\"end\":40}"
        }));
        items.push(json!({
            "type": "function_call_output",
            "call_id": "call_1",
            "output": "1: //! HTTP request handler\n2: use super::*;"
        }));

        // Turn 3: parallel burst of two function_calls + two outputs.
        let mut items3 = items.clone();
        items3.push(json!({
            "type": "function_call",
            "call_id": "call_2",
            "name": "search_repo",
            "arguments": "{\"pattern\":\"admit_responses\"}"
        }));
        items3.push(json!({
            "type": "function_call",
            "call_id": "call_3",
            "name": "run_command",
            "arguments": "{\"cmd\":\"git status -sb\"}"
        }));
        items3.push(json!({
            "type": "function_call_output",
            "call_id": "call_2",
            "output": "crates/ember-cli/src/serve/handle.rs:841"
        }));
        items3.push(json!({
            "type": "function_call_output",
            "call_id": "call_3",
            "output": "## main"
        }));

        // Turn 4: exact replay of Turn 3 (no suffix).
        let items4 = items3.clone();

        // Turn 5: another tool call + output continuing the agent loop (hits on all families).
        let mut items5 = items4.clone();
        items5.push(json!({
            "type": "function_call",
            "call_id": "call_4",
            "name": "read_file",
            "arguments": "{\"path\":\"crates/ember-cli/src/serve/raw_body_cache.rs\"}"
        }));
        items5.push(json!({
            "type": "function_call_output",
            "call_id": "call_4",
            "output": "//! Zero-DOM raw-byte cache"
        }));

        // Turn 6: assistant closes the tool loop and a new user turn begins.
        // On DSML this resets the tool-history window (`Fallback` -> full parity),
        // while Jinja hits directly.
        let mut items6 = items5.clone();
        items6.push(json!({
            "role": "assistant",
            "content": "I inspected both files."
        }));
        items6.push(json!({
            "role": "user",
            "content": "Now run the tests."
        }));

        // Turn 7: continuing the new tool loop after Turn 6 hits again on all families.
        let mut items7 = items6.clone();
        items7.push(json!({
            "type": "function_call",
            "call_id": "call_5",
            "name": "run_command",
            "arguments": "{\"cmd\":\"cargo test\"}"
        }));
        items7.push(json!({
            "type": "function_call_output",
            "call_id": "call_5",
            "output": "test result: ok."
        }));

        let turns: Vec<(Vec<Value>, Value, bool)> = vec![
            (items, json!("auto"), true),
            (items3, json!("auto"), true),
            (items4, json!("auto"), true),
            (items5, json!("auto"), true),
            (items6, json!("auto"), family != "dsv41"),
            (items7.clone(), json!("auto"), true),
            // Changing `tool_choice` to `required` / named function changes
            // the DSML `RenderKey` (fail closed to full path on DSML, exact
            // parity on every family).
            (items7.clone(), json!("required"), family != "dsv41"),
            (
                items7,
                json!({"type": "function", "name": "read_file"}),
                family != "dsv41",
            ),
        ];

        for (turn_idx, (turn_items, tc, must_hit)) in turns.into_iter().enumerate() {
            let body = serde_json::to_vec(&json!({
                "model": "test-model",
                "instructions": instructions,
                "input": turn_items,
                "tools": tools,
                "tool_choice": tc,
                "parallel_tool_calls": true,
                "max_output_tokens": 64,
                "stream": true,
                "metadata": {"session": family, "turn": turn_idx + 2}
            }))
            .unwrap();

            let (oracle_req, oracle_in, oracle_plan) = responses_input_with(
                &oracle,
                &oracle.tokenizer,
                &parse_batch_json(&body).unwrap(),
                &stamp,
            )
            .unwrap();

            match admit_responses_raw_bytes(
                &serving,
                &serving.tokenizer,
                "",
                &body,
                &stamp,
                false,
                true,
            ) {
                RawResponsesAdmit::Admitted {
                    req,
                    input,
                    plan,
                    elided,
                } => {
                    assert!(elided.messages, "family={family} turn={}", turn_idx + 2);
                    assert_eq!(
                        elided.tools_declared,
                        Some(tools.len() as u32),
                        "family={family} turn={}",
                        turn_idx + 2
                    );
                    assert!(req.get("tools").is_none());
                    assert_chat_inputs_equal(&input, &oracle_in);
                    assert_responses_plans_equal(&plan, &oracle_plan);
                    let mut fast_shape =
                        crate::serve_log::RequestShape::from_body("responses", &req, None);
                    if let Some(count) = elided.tools_declared {
                        fast_shape.tools_declared = count;
                    }
                    let oracle_shape =
                        crate::serve_log::RequestShape::from_body("responses", &oracle_req, None);
                    assert_eq!(fast_shape.tools_declared, oracle_shape.tools_declared);
                    assert_eq!(fast_shape.tool_choice, oracle_shape.tool_choice);
                    assert_eq!(fast_shape.max_tokens, oracle_shape.max_tokens);
                    assert_eq!(fast_shape.stream, oracle_shape.stream);
                }
                RawResponsesAdmit::Rejected(err) => {
                    panic!(
                        "unexpected rejection on {family} turn {}: {err:?}",
                        turn_idx + 2
                    );
                }
                RawResponsesAdmit::Fallback => {
                    assert!(
                        !must_hit,
                        "expected raw-byte hit on {family} turn {}",
                        turn_idx + 2
                    );
                    let (full_req, full_in, full_plan) = admit_responses_full_and_record(
                        &serving,
                        &serving.tokenizer,
                        &body,
                        &stamp,
                    )
                    .unwrap();
                    assert_eq!(full_req, oracle_req);
                    assert_chat_inputs_equal(&full_in, &oracle_in);
                    assert_responses_plans_equal(&full_plan, &oracle_plan);
                }
            }
        }
        // In-place continuation keeps one entry for this session + one tool menu.
        assert_eq!(serving.raw_body_cache().protocol_stats(), (1, 1, 0));
    }

    // Non-native legacy frontend (Gemma 4 legacy renderer) must fail closed
    // and never populate the raw-byte cache.
    let legacy = family_serving("gemma4");
    assert!(!legacy.chat().is_native());
    let legacy_body = serde_json::to_vec(&json!({
        "model": "gemma4",
        "input": [{"role": "user", "content": "Hello"}],
        "max_output_tokens": 16
    }))
    .unwrap();
    let _ =
        admit_responses_full_and_record(&legacy, &legacy.tokenizer, &legacy_body, &stamp).unwrap();
    assert_eq!(legacy.raw_body_cache().protocol_stats(), (0, 0, 0));
    assert!(matches!(
        admit_responses_raw_bytes(
            &legacy,
            &legacy.tokenizer,
            "",
            &legacy_body,
            &stamp,
            false,
            true,
        ),
        RawResponsesAdmit::Fallback
    ));
}

#[test]
fn responses_new_session_hits_cached_tools_and_records_input() {
    let tools = flat_responses_tools();
    let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.7\r\n");
    let serving = family_serving("dsv41");
    let oracle = family_serving("dsv41");

    let s1_t1 = serde_json::to_vec(&json!({
        "model": "m",
        "instructions": "Session one system.",
        "input": [{"role": "user", "content": "Hello from session 1"}],
        "tools": tools,
        "max_output_tokens": 32
    }))
    .unwrap();
    admit_responses_full_and_record(&serving, &serving.tokenizer, &s1_t1, &stamp).unwrap();
    assert_eq!(serving.raw_body_cache().protocol_stats(), (1, 1, 0));

    // Session 2 Turn 1: brand-new instructions & input, SAME tools -> hits tools cache!
    let s2_t1 = serde_json::to_vec(&json!({
        "model": "m",
        "instructions": "Session two system.",
        "input": [{"role": "user", "content": "Hello from session 2"}],
        "tools": tools,
        "max_output_tokens": 32
    }))
    .unwrap();
    let (_, oracle_in1, oracle_plan1) = responses_input_with(
        &oracle,
        &oracle.tokenizer,
        &parse_batch_json(&s2_t1).unwrap(),
        &stamp,
    )
    .unwrap();
    match admit_responses_raw_bytes(
        &serving,
        &serving.tokenizer,
        "",
        &s2_t1,
        &stamp,
        false,
        true,
    ) {
        RawResponsesAdmit::Admitted {
            input,
            plan,
            elided,
            ..
        } => {
            assert!(!elided.messages);
            assert_eq!(elided.tools_declared, Some(tools.len() as u32));
            assert_chat_inputs_equal(&input, &oracle_in1);
            assert_responses_plans_equal(&plan, &oracle_plan1);
        }
        _ => panic!("expected cached-tools hit on Session 2 Turn 1"),
    }
    // Session 2 Turn 1 also recorded its input prefix!
    assert_eq!(serving.raw_body_cache().protocol_stats(), (2, 1, 0));

    // Session 2 Turn 2 hits BOTH input prefix and tools!
    let s2_t2 = serde_json::to_vec(&json!({
        "model": "m",
        "instructions": "Session two system.",
        "input": [
            {"role": "user", "content": "Hello from session 2"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "Next question."}
        ],
        "tools": tools,
        "max_output_tokens": 32
    }))
    .unwrap();
    let (_, oracle_in2, oracle_plan2) = responses_input_with(
        &oracle,
        &oracle.tokenizer,
        &parse_batch_json(&s2_t2).unwrap(),
        &stamp,
    )
    .unwrap();
    match admit_responses_raw_bytes(
        &serving,
        &serving.tokenizer,
        "",
        &s2_t2,
        &stamp,
        false,
        true,
    ) {
        RawResponsesAdmit::Admitted {
            input,
            plan,
            elided,
            ..
        } => {
            assert!(elided.messages);
            assert_eq!(elided.tools_declared, Some(tools.len() as u32));
            assert_chat_inputs_equal(&input, &oracle_in2);
            assert_responses_plans_equal(&plan, &oracle_plan2);
        }
        _ => panic!("expected full prefix + tools hit on Session 2 Turn 2"),
    }
}

#[test]
fn responses_last_absorbs_fc_coalescing_boundary_fails_closed() {
    let tools = flat_responses_tools();
    let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.9\r\n");

    // Case A: Turn 1 ends with a plain assistant message; Turn 2 appends a
    // function_call (both directly and after a skipped empty user message).
    let serving = family_serving("dsv41");
    let t1_plain_asst = serde_json::to_vec(&json!({
        "model": "m",
        "input": [
            {"role": "user", "content": "Check repo"},
            {"role": "assistant", "content": "Let me inspect."}
        ],
        "tools": tools,
        "max_output_tokens": 32
    }))
    .unwrap();
    admit_responses_full_and_record(&serving, &serving.tokenizer, &t1_plain_asst, &stamp).unwrap();

    let t2_attach_fc = serde_json::to_vec(&json!({
        "model": "m",
        "input": [
            {"role": "user", "content": "Check repo"},
            {"role": "assistant", "content": "Let me inspect."},
            {"type": "function_call", "call_id": "c1", "name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}
        ],
        "tools": tools,
        "max_output_tokens": 32
    }))
    .unwrap();
    assert!(matches!(
        admit_responses_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            &t2_attach_fc,
            &stamp,
            false,
            true,
        ),
        RawResponsesAdmit::Fallback
    ));

    let t2_empty_then_fc = serde_json::to_vec(&json!({
        "model": "m",
        "input": [
            {"role": "user", "content": "Check repo"},
            {"role": "assistant", "content": "Let me inspect."},
            {"role": "user", "content": ""},
            {"type": "function_call", "call_id": "c1", "name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}
        ],
        "tools": tools,
        "max_output_tokens": 32
    }))
    .unwrap();
    assert!(matches!(
        admit_responses_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            &t2_empty_then_fc,
            &stamp,
            false,
            true,
        ),
        RawResponsesAdmit::Fallback
    ));

    // Case B: Turn 1 ends with a function_call; Turn 2 appends a second
    // function_call that must coalesce into Turn 1's tool_calls array.
    let serving_b = family_serving("dsv41");
    let t1_fc = serde_json::to_vec(&json!({
        "model": "m",
        "input": [
            {"role": "user", "content": "Check repo"},
            {"type": "function_call", "call_id": "c1", "name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}
        ],
        "tools": tools,
        "max_output_tokens": 32
    }))
    .unwrap();
    admit_responses_full_and_record(&serving_b, &serving_b.tokenizer, &t1_fc, &stamp).unwrap();

    let t2_coalesce_fc = serde_json::to_vec(&json!({
        "model": "m",
        "input": [
            {"role": "user", "content": "Check repo"},
            {"type": "function_call", "call_id": "c1", "name": "read_file", "arguments": "{\"path\":\"a.rs\"}"},
            {"type": "function_call", "call_id": "c2", "name": "read_file", "arguments": "{\"path\":\"b.rs\"}"},
            {"type": "function_call_output", "call_id": "c1", "output": "ok1"},
            {"type": "function_call_output", "call_id": "c2", "output": "ok2"}
        ],
        "tools": tools,
        "max_output_tokens": 32
    }))
    .unwrap();
    assert!(matches!(
        admit_responses_raw_bytes(
            &serving_b,
            &serving_b.tokenizer,
            "",
            &t2_coalesce_fc,
            &stamp,
            false,
            true,
        ),
        RawResponsesAdmit::Fallback
    ));
}

#[test]
fn responses_instructions_keying_and_arbitrary_key_order() {
    let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.11\r\n");
    let serving = family_serving("dsv41");
    let oracle = family_serving("dsv41");

    // Two sessions with identical first user message but different instructions.
    let a_t1 = br#"{"instructions":"You are Alpha.","input":[{"role":"user","content":"Hi"}],"max_output_tokens":16}"#;
    let b_t1 = br#"{"input":[{"role":"user","content":"Hi"}],"instructions":"You are Beta.","max_output_tokens":16}"#;
    let none_t1 = br#"{"input":[{"role":"user","content":"Hi"}],"max_output_tokens":16}"#;

    admit_responses_full_and_record(&serving, &serving.tokenizer, a_t1, &stamp).unwrap();
    admit_responses_full_and_record(&serving, &serving.tokenizer, b_t1, &stamp).unwrap();
    admit_responses_full_and_record(&serving, &serving.tokenizer, none_t1, &stamp).unwrap();
    assert_eq!(serving.raw_body_cache().protocol_stats(), (3, 0, 0));

    // Turn 2 with reversed key order ("input" before "instructions") hits the
    // matching instructions entry without cross-contamination, and `null`,
    // `""`, and omitted `instructions` continue the same session seamlessly.
    let cases: [&[u8]; 5] = [
        br#"{"input":[{"role":"user","content":"Hi"},{"role":"assistant","content":"A"},{"role":"user","content":"Next"}],"instructions":"You are Alpha.","max_output_tokens":16}"#,
        br#"{"instructions":"You are Beta.","input":[{"role":"user","content":"Hi"},{"role":"assistant","content":"B"},{"role":"user","content":"Next"}],"max_output_tokens":16}"#,
        br#"{"instructions":null,"input":[{"role":"user","content":"Hi"},{"role":"assistant","content":"N"},{"role":"user","content":"Next"}],"max_output_tokens":16}"#,
        br#"{"instructions":"","input":[{"role":"user","content":"Hi"},{"role":"assistant","content":"N"},{"role":"user","content":"Next"},{"role":"assistant","content":"E"},{"role":"user","content":"Next2"}],"max_output_tokens":16}"#,
        br#"{"input":[{"role":"user","content":"Hi"},{"role":"assistant","content":"N"},{"role":"user","content":"Next"},{"role":"assistant","content":"E"},{"role":"user","content":"Next2"},{"role":"assistant","content":"O"},{"role":"user","content":"Next3"}],"max_output_tokens":16}"#,
    ];
    for body in cases {
        let (_, oracle_in, oracle_plan) = responses_input_with(
            &oracle,
            &oracle.tokenizer,
            &parse_batch_json(body).unwrap(),
            &stamp,
        )
        .unwrap();
        match admit_responses_raw_bytes(&serving, &serving.tokenizer, "", body, &stamp, false, true)
        {
            RawResponsesAdmit::Admitted {
                input,
                plan,
                elided,
                ..
            } => {
                assert!(elided.messages);
                assert_chat_inputs_equal(&input, &oracle_in);
                assert_responses_plans_equal(&plan, &oracle_plan);
            }
            _ => panic!("expected hit for {}", std::str::from_utf8(body).unwrap()),
        }
    }

    // Changing instructions to an unseen string must miss cleanly.
    let changed_inst = br#"{"instructions":"You are Gamma.","input":[{"role":"user","content":"Hi"},{"role":"assistant","content":"G"},{"role":"user","content":"Next"}],"max_output_tokens":16}"#;
    assert!(matches!(
        admit_responses_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            changed_inst,
            &stamp,
            false,
            true,
        ),
        RawResponsesAdmit::Fallback
    ));
}

#[test]
fn responses_fail_closed_edge_cases_and_no_counter_skew() {
    let tools = flat_responses_tools();
    let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.13\r\n");
    let serving = family_serving("dsv41");
    let oracle = family_serving("dsv41");

    let t1 = serde_json::to_vec(&json!({
        "model": "m",
        "instructions": "Sys",
        "input": [{"role": "user", "content": "start"}],
        "tools": tools,
        "max_output_tokens": 32
    }))
    .unwrap();
    admit_responses_full_and_record(&serving, &serving.tokenizer, &t1, &stamp).unwrap();

    // `keep_payload = true` -> Fallback.
    assert!(matches!(
        admit_responses_raw_bytes(&serving, &serving.tokenizer, "", &t1, &stamp, true, true),
        RawResponsesAdmit::Fallback
    ));

    // `tool_choice: "none"` with elided tools -> Fallback BEFORE touching
    // PromptTokenCache counters.
    let tc_none = serde_json::to_vec(&json!({
        "model": "m",
        "instructions": "Sys",
        "input": [
            {"role": "user", "content": "start"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "no tools"}
        ],
        "tools": tools,
        "tool_choice": "none",
        "max_output_tokens": 32
    }))
    .unwrap();
    let before_stats = serving.prompt_tokens().lock().unwrap().stats();
    assert!(matches!(
        admit_responses_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            &tc_none,
            &stamp,
            false,
            true,
        ),
        RawResponsesAdmit::Fallback
    ));
    let after_stats = serving.prompt_tokens().lock().unwrap().stats();
    assert_eq!(before_stats, after_stats);

    // `Last-Event-ID` + `stream: true` -> Fallback.
    let t2_stream = serde_json::to_vec(&json!({
        "model": "m",
        "instructions": "Sys",
        "input": [
            {"role": "user", "content": "start"},
            {"role": "user", "content": "next"}
        ],
        "stream": true,
        "max_output_tokens": 32
    }))
    .unwrap();
    assert!(matches!(
        admit_responses_raw_bytes(
            &serving,
            &serving.tokenizer,
            "Last-Event-ID: 1\r\n",
            &t2_stream,
            &stamp,
            false,
            true,
        ),
        RawResponsesAdmit::Fallback
    ));

    // Duplicate/escaped keys, trailing comma, trailing garbage, late system,
    // image in suffix, empty-only suffix, parallel_tool_calls: false.
    let fallbacks: [&[u8]; 9] = [
        br#"{"instructions":"Sys","input":[{"role":"user","content":"start"}],"input":[{"role":"user","content":"other"}]}"#,
        br#"{"instructions":"Sys","instructions":"Sys","input":[{"role":"user","content":"start"}]}"#,
        br#"{"instructions":"Sys","\u0069nput":[{"role":"user","content":"start"}]}"#,
        br#"{"instructions":"Sys","input":[{"role":"user","content":"start"},]}"#,
        br#"{"instructions":"Sys","input":[{"role":"user","content":"start"}]} trailing"#,
        br#"{"instructions":"Sys","input":[{"role":"user","content":"start"},{"role":"system","content":"late"}]}"#,
        br#"{"instructions":"Sys","input":[{"role":"user","content":"start"},{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,AA=="}]}]}"#,
        br#"{"instructions":"Sys","input":[{"role":"user","content":"start"},{"role":"user","content":""}]}"#,
        br#"{"instructions":"Sys","input":[{"role":"user","content":"start"},{"role":"user","content":"next"}],"parallel_tool_calls":false,"tools":[{"type":"function","name":"read_file","description":"Read lines from a source file.","parameters":{"type":"object","properties":{"path":{"type":"string"},"start":{"type":"integer"},"end":{"type":"integer"}},"required":["path"]}}]}"#,
    ];
    for body in fallbacks {
        assert!(
            matches!(
                admit_responses_raw_bytes(
                    &serving,
                    &serving.tokenizer,
                    "",
                    body,
                    &stamp,
                    false,
                    true,
                ),
                RawResponsesAdmit::Fallback
            ),
            "expected Fallback for {}",
            std::str::from_utf8(body).unwrap()
        );
    }

    // Deterministic `Rejected` error parity on duplicate `tool_call_id` in suffix.
    let t1_with_call = serde_json::to_vec(&json!({
        "model": "m",
        "instructions": "Sys",
        "input": [
            {"role": "user", "content": "start"},
            {"type": "function_call", "call_id": "dup_1", "name": "read_file", "arguments": "{\"path\":\"a\"}"},
            {"type": "function_call_output", "call_id": "dup_1", "output": "ok"}
        ],
        "tools": tools,
        "max_output_tokens": 32
    }))
    .unwrap();
    admit_responses_full_and_record(&serving, &serving.tokenizer, &t1_with_call, &stamp).unwrap();

    let t2_dup_id = serde_json::to_vec(&json!({
        "model": "m",
        "instructions": "Sys",
        "input": [
            {"role": "user", "content": "start"},
            {"type": "function_call", "call_id": "dup_1", "name": "read_file", "arguments": "{\"path\":\"a\"}"},
            {"type": "function_call_output", "call_id": "dup_1", "output": "ok"},
            {"type": "function_call", "call_id": "dup_1", "name": "read_file", "arguments": "{\"path\":\"b\"}"},
            {"type": "function_call_output", "call_id": "dup_1", "output": "ok2"}
        ],
        "tools": tools,
        "max_output_tokens": 32
    }))
    .unwrap();
    let expected_err = responses_input_with(
        &oracle,
        &oracle.tokenizer,
        &parse_batch_json(&t2_dup_id).unwrap(),
        &stamp,
    )
    .err()
    .expect("oracle must reject duplicate tool_call_id");
    match admit_responses_raw_bytes(
        &serving,
        &serving.tokenizer,
        "",
        &t2_dup_id,
        &stamp,
        false,
        true,
    ) {
        RawResponsesAdmit::Rejected(err) => assert_eq!(err, expected_err),
        _ => panic!("expected Rejected matching oracle"),
    }
}

#[test]
fn messages_multiturn_exact_parity_all_native_families_and_deepseek_surface() {
    let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.21\r\n");

    for family in ["dsv41", "qwen38", "glm53"] {
        let serving = family_serving(family);
        let oracle = family_serving(family);

        // Multi-turn with block-array `system` and multi-block `content`.
        let sys_blocks = json!([
            {"type": "text", "text": "You are a concise Rust assistant."},
            {"type": "text", "text": "Prefer zero-copy slices."}
        ]);
        let mut msgs = vec![json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Explain Arc::make_mut."},
                {"type": "text", "text": "Give one short example."}
            ]
        })];
        let t1 = serde_json::to_vec(&json!({
            "model": "m",
            "max_tokens": 64,
            "system": sys_blocks,
            "messages": msgs,
            "stop_sequences": ["END"],
            "stream": true
        }))
        .unwrap();
        assert!(matches!(
            admit_messages_raw_bytes(
                &serving,
                &serving.tokenizer,
                "",
                &t1,
                &stamp,
                false,
                true,
                false,
            ),
            RawMessagesAdmit::Fallback
        ));
        admit_messages_full_and_record(&serving, &serving.tokenizer, &t1, &stamp, false).unwrap();
        assert_eq!(serving.raw_body_cache().protocol_stats(), (0, 0, 1));

        // Turn 2: append assistant + user turns.
        msgs.push(json!({"role": "assistant", "content": "Arc::make_mut clones on write."}));
        msgs.push(json!({"role": "user", "content": "What if strong count is 1?"}));
        let t2 = serde_json::to_vec(&json!({
            "model": "m",
            "max_tokens": 64,
            "system": sys_blocks,
            "messages": msgs,
            "stop_sequences": ["END"],
            "stream": true
        }))
        .unwrap();

        // Turn 3: exact replay with reversed key order (`messages` before `system`).
        let t3_str = format!(
            "{{\"messages\":{},\"system\":{},\"model\":\"m\",\"max_tokens\":64,\"stop_sequences\":[\"END\"],\"stream\":true}}",
            serde_json::to_string(&msgs).unwrap(),
            serde_json::to_string(&sys_blocks).unwrap(),
        );

        for body in [t2.as_slice(), t3_str.as_bytes()] {
            let (oracle_canon, oracle_plan) =
                messages_plan_stamped(&parse_batch_json(body).unwrap(), &stamp, false).unwrap();
            let oracle_in =
                chat_input_with(&oracle, &oracle.tokenizer, &oracle_canon, "/v1/messages").unwrap();

            match admit_messages_raw_bytes(
                &serving,
                &serving.tokenizer,
                "",
                body,
                &stamp,
                false,
                true,
                false,
            ) {
                RawMessagesAdmit::Admitted {
                    input,
                    plan,
                    elided,
                    ..
                } => {
                    assert!(elided.messages);
                    assert_eq!(elided.tools_declared, None);
                    assert_chat_inputs_equal(&input, &oracle_in);
                    assert_eq!(plan.id, oracle_plan.id);
                    assert_eq!(plan.stop_sequences, oracle_plan.stop_sequences);
                }
                RawMessagesAdmit::Rejected(e) => {
                    panic!("unexpected rejection on {family}: {e:#}")
                }
                RawMessagesAdmit::Fallback => panic!("expected raw-byte hit on {family}"),
            }
        }
        assert_eq!(serving.raw_body_cache().protocol_stats(), (0, 0, 1));
    }

    // Non-native legacy frontend (Gemma 4 legacy renderer) must fail closed
    // on `/v1/messages` and never populate the cache.
    let legacy = family_serving("gemma4");
    let legacy_msg = serde_json::to_vec(&json!({
        "model": "gemma4",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "Hello"}]
    }))
    .unwrap();
    let _ = admit_messages_full_and_record(&legacy, &legacy.tokenizer, &legacy_msg, &stamp, false)
        .unwrap();
    assert_eq!(legacy.raw_body_cache().protocol_stats(), (0, 0, 0));
    assert!(matches!(
        admit_messages_raw_bytes(
            &legacy,
            &legacy.tokenizer,
            "",
            &legacy_msg,
            &stamp,
            false,
            true,
            false,
        ),
        RawMessagesAdmit::Fallback
    ));

    // DeepSeek `/anthropic/v1/messages` surface: `latest_reminder`, omitted
    // `max_tokens`, and DeepSeek server tools + strict surface isolation.
    let ds_serving = family_serving("dsv41");
    let ds_oracle = family_serving("dsv41");
    let ds_t1 = serde_json::to_vec(&json!({
        "model": "deepseek-v4.1",
        "system": "System preamble.",
        "tools": [{"type": "deepseek_web_search", "name": "deepseek_web_search"}],
        "messages": [
            {"role": "latest_reminder", "content": "2026-12-08,Monday,UTC"},
            {"role": "user", "content": "Hello"}
        ]
    }))
    .unwrap();
    admit_messages_full_and_record(&ds_serving, &ds_serving.tokenizer, &ds_t1, &stamp, true)
        .unwrap();

    let ds_t2 = serde_json::to_vec(&json!({
        "model": "deepseek-v4.1",
        "system": "System preamble.",
        "tools": [{"type": "deepseek_web_search", "name": "deepseek_web_search"}],
        "messages": [
            {"role": "latest_reminder", "content": "2026-12-08,Monday,UTC"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi!"},
            {"role": "user", "content": "Follow up"}
        ]
    }))
    .unwrap();
    // Non-deepseek surface MUST NOT match the deepseek_surface cache entry!
    assert!(matches!(
        admit_messages_raw_bytes(
            &ds_serving,
            &ds_serving.tokenizer,
            "",
            &ds_t2,
            &stamp,
            false,
            true,
            false,
        ),
        RawMessagesAdmit::Fallback
    ));
    // Deepseek surface hits and matches oracle bit-for-bit!
    let (oracle_canon, oracle_plan) =
        messages_plan_stamped(&parse_batch_json(&ds_t2).unwrap(), &stamp, true).unwrap();
    let oracle_in = chat_input_with(
        &ds_oracle,
        &ds_oracle.tokenizer,
        &oracle_canon,
        "/v1/messages",
    )
    .unwrap();
    match admit_messages_raw_bytes(
        &ds_serving,
        &ds_serving.tokenizer,
        "",
        &ds_t2,
        &stamp,
        true,
        true,
        false,
    ) {
        RawMessagesAdmit::Admitted { input, plan, .. } => {
            assert_chat_inputs_equal(&input, &oracle_in);
            assert_eq!(plan.id, oracle_plan.id);
            assert_eq!(plan.stop_sequences, oracle_plan.stop_sequences);
        }
        _ => panic!("expected deepseek_surface raw-byte hit"),
    }
}

#[test]
fn messages_fail_closed_edge_cases() {
    let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.31\r\n");
    let serving = family_serving("dsv41");

    let t1_sys = serde_json::to_vec(&json!({
        "model": "m",
        "max_tokens": 32,
        "system": "Sys A",
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    let t1_nosys = serde_json::to_vec(&json!({
        "model": "m",
        "max_tokens": 32,
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    admit_messages_full_and_record(&serving, &serving.tokenizer, &t1_sys, &stamp, false).unwrap();
    admit_messages_full_and_record(&serving, &serving.tokenizer, &t1_nosys, &stamp, false).unwrap();

    // `files_empty = false` or `keep_payload = true` -> Fallback.
    assert!(matches!(
        admit_messages_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            &t1_sys,
            &stamp,
            false,
            false,
            false,
        ),
        RawMessagesAdmit::Fallback
    ));
    assert!(matches!(
        admit_messages_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            &t1_sys,
            &stamp,
            false,
            true,
            true,
        ),
        RawMessagesAdmit::Fallback
    ));

    let fallbacks: [&[u8]; 10] = [
        // `system: ""` must NEVER alias `system: null` / absent!
        br#"{"model":"m","max_tokens":32,"system":"","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"a"},{"role":"user","content":"b"}]}"#,
        // Changed system string must miss.
        br#"{"model":"m","max_tokens":32,"system":"Sys B","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"a"},{"role":"user","content":"b"}]}"#,
        // Trailing assistant prefill must fail closed to Anthropic 400.
        br#"{"model":"m","max_tokens":32,"system":"Sys A","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"prefill"}]}"#,
        // `cache_control` in suffix block.
        br#"{"model":"m","max_tokens":32,"system":"Sys A","messages":[{"role":"user","content":"hi"},{"role":"user","content":[{"type":"text","text":"x","cache_control":{"type":"ephemeral"}}]}]}"#,
        // Document block in suffix.
        br#"{"model":"m","max_tokens":32,"system":"Sys A","messages":[{"role":"user","content":"hi"},{"role":"user","content":[{"type":"document","source":{"type":"file","file_id":"f1"}}]}]}"#,
        // Image block in suffix.
        br#"{"model":"m","max_tokens":32,"system":"Sys A","messages":[{"role":"user","content":"hi"},{"role":"user","content":[{"type":"image","source":{"type":"base64","data":"AA=="}}]}]}"#,
        // Tool-use block in suffix.
        br#"{"model":"m","max_tokens":32,"system":"Sys A","messages":[{"role":"user","content":"hi"},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"ok"}]}]}"#,
        // Structured output `output_config`.
        br#"{"model":"m","max_tokens":32,"system":"Sys A","output_config":{"format":{"type":"json_schema","schema":{"type":"object"}}},"messages":[{"role":"user","content":"hi"}]}"#,
        // Duplicate `messages` key.
        br#"{"model":"m","max_tokens":32,"system":"Sys A","messages":[{"role":"user","content":"hi"}],"messages":[{"role":"user","content":"hi"}]}"#,
        // Escaped top-level key.
        br#"{"model":"m","max_tokens":32,"system":"Sys A","\u006dessages":[{"role":"user","content":"hi"}]}"#,
    ];
    for body in fallbacks {
        assert!(
            matches!(
                admit_messages_raw_bytes(
                    &serving,
                    &serving.tokenizer,
                    "",
                    body,
                    &stamp,
                    false,
                    true,
                    false,
                ),
                RawMessagesAdmit::Fallback
            ),
            "expected Fallback for {}",
            std::str::from_utf8(body).unwrap()
        );
    }

    // Absent `system` and `system: null` DO match each other identically.
    let null_sys_t2 = br#"{"model":"m","max_tokens":32,"system":null,"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ok"},{"role":"user","content":"next"}]}"#;
    assert!(matches!(
        admit_messages_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            null_sys_t2,
            &stamp,
            false,
            true,
            false,
        ),
        RawMessagesAdmit::Admitted { .. }
    ));
}

#[test]
fn responses_and_messages_batch_lane_parity() {
    let tools = flat_responses_tools();
    let world = crate::rank_group::RankWorld::new(vec![0, 1]).unwrap();
    let (mut serving, _) = agent_conformance::trace_serving_at_dsv41(128);
    serving.world = true;
    serving.test_world = Some(Arc::clone(&world));
    serving.prompt_tokens = world.prompt_tokens();
    let oracle = family_serving("dsv41");
    let (mut conn, _client) = pair();

    let resp_t1 = serde_json::to_vec(&json!({
        "model": "m",
        "instructions": "Batch sys.",
        "input": [{"role": "user", "content": "turn 1"}],
        "tools": tools,
        "max_output_tokens": 32
    }))
    .unwrap();
    let resp_t2 = serde_json::to_vec(&json!({
        "model": "m",
        "instructions": "Batch sys.",
        "input": [
            {"role": "user", "content": "turn 1"},
            {"type": "function_call", "call_id": "b1", "name": "read_file", "arguments": "{\"path\":\"x\"}"},
            {"type": "function_call_output", "call_id": "b1", "output": "done"}
        ],
        "tools": tools,
        "max_output_tokens": 32
    }))
    .unwrap();

    let hdr1 = "X-Ember-Request-Stamp: 1.50\r\n";
    let hdr2 = "X-Ember-Request-Stamp: 1.51\r\n";
    let lane1 =
        prepare_batch_lane(&mut serving, &mut conn, hdr1, &resp_t1, "/v1/responses").unwrap();
    assert_eq!(serving.raw_body_cache().protocol_stats(), (1, 1, 0));
    let lane2 =
        prepare_batch_lane(&mut serving, &mut conn, hdr2, &resp_t2, "/v1/responses").unwrap();
    let (_, oracle_in2, oracle_plan2) = responses_input_with(
        &oracle,
        &oracle.tokenizer,
        &parse_batch_json(&resp_t2).unwrap(),
        &RequestStamp::from_headers(hdr2),
    )
    .unwrap();
    assert_chat_inputs_equal(&lane2.input, &oracle_in2);
    match &lane2.reply {
        crate::serve::LaneReply::Responses { plan, .. } => {
            assert_responses_plans_equal(plan, &oracle_plan2);
            assert_eq!(plan.tools.as_deref().map(<[Value]>::len), Some(tools.len()));
        }
        _ => panic!("expected Responses reply"),
    }
    // `lane1` retained tools in canonical body; `lane2` elided tools and
    // `publication.rs` recovers `tools_declared` from `plan.tools`.
    assert!(lane1.req.get("tools").is_some());
    assert!(lane2.req.get("tools").is_none());

    // Messages batch lane on `/anthropic/v1/messages` Turn 1 (cold) + Turn 2 (warm).
    let msg_t1 = serde_json::to_vec(&json!({
        "model": "m",
        "system": "Anthropic batch sys.",
        "messages": [{"role": "user", "content": "hello"}]
    }))
    .unwrap();
    let msg_t2 = serde_json::to_vec(&json!({
        "model": "m",
        "system": "Anthropic batch sys.",
        "messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "world"},
            {"role": "user", "content": "again"}
        ]
    }))
    .unwrap();
    let hdr3 = "X-Ember-Request-Stamp: 1.52\r\n";
    let hdr4 = "X-Ember-Request-Stamp: 1.53\r\n";
    let _mlane1 = prepare_batch_lane(
        &mut serving,
        &mut conn,
        hdr3,
        &msg_t1,
        "/anthropic/v1/messages",
    )
    .unwrap();
    assert_eq!(serving.raw_body_cache().protocol_stats(), (1, 1, 1));
    let mlane2 = prepare_batch_lane(
        &mut serving,
        &mut conn,
        hdr4,
        &msg_t2,
        "/anthropic/v1/messages",
    )
    .unwrap();
    let (oracle_mcanon, _) = messages_plan_stamped(
        &parse_batch_json(&msg_t2).unwrap(),
        &RequestStamp::from_headers(hdr4),
        true,
    )
    .unwrap();
    let oracle_min =
        chat_input_with(&oracle, &oracle.tokenizer, &oracle_mcanon, "/v1/messages").unwrap();
    assert_chat_inputs_equal(&mlane2.input, &oracle_min);
}

#[test]
fn concurrent_4_threads_responses_and_messages_parity() {
    let serving = family_serving("dsv41");
    let tokenizer = Arc::clone(&serving.tokenizer);
    let env = Arc::new(serving.batch_prep_env(Arc::new(AtomicBool::new(false))));
    let tools = Arc::new(flat_responses_tools());
    let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.77\r\n");

    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for tid in 0..4usize {
            let env = Arc::clone(&env);
            let tokenizer = Arc::clone(&tokenizer);
            let tools = Arc::clone(&tools);
            let stamp = stamp.clone();
            handles.push(scope.spawn(move || {
                let oracle = family_serving("dsv41");
                let mut resp_items = vec![json!({
                    "role": "user",
                    "content": format!("worker {tid} initial task")
                })];
                let mut msg_turns = vec![json!({
                    "role": "user",
                    "content": format!("worker {tid} messages task")
                })];
                for turn in 0..6usize {
                    if turn > 0 {
                        let cid = format!("t{tid}_c{turn}");
                        resp_items.push(json!({
                            "type": "function_call",
                            "call_id": cid,
                            "name": "read_file",
                            "arguments": format!("{{\"path\":\"file_{tid}_{turn}.rs\"}}")
                        }));
                        resp_items.push(json!({
                            "type": "function_call_output",
                            "call_id": format!("t{tid}_c{turn}"),
                            "output": format!("contents {tid} {turn}")
                        }));
                        msg_turns.push(json!({
                            "role": "assistant",
                            "content": format!("reply {tid} {turn}")
                        }));
                        msg_turns.push(json!({
                            "role": "user",
                            "content": format!("next {tid} {turn}")
                        }));
                    }

                    // Responses turn
                    let rbody = serde_json::to_vec(&json!({
                        "model": "m",
                        "instructions": format!("Worker {tid} instructions."),
                        "input": resp_items,
                        "tools": *tools,
                        "max_output_tokens": 32
                    }))
                    .unwrap();
                    let (_, r_oracle_in, r_oracle_plan) = responses_input_with(
                        &oracle,
                        &oracle.tokenizer,
                        &parse_batch_json(&rbody).unwrap(),
                        &stamp,
                    )
                    .unwrap();
                    let (r_in, r_plan) = match admit_responses_raw_bytes(
                        env.as_ref(),
                        &tokenizer,
                        "",
                        &rbody,
                        &stamp,
                        false,
                        true,
                    ) {
                        RawResponsesAdmit::Admitted { input, plan, .. } => (input, plan),
                        RawResponsesAdmit::Fallback => {
                            let (_, input, plan) = admit_responses_full_and_record(
                                env.as_ref(),
                                &tokenizer,
                                &rbody,
                                &stamp,
                            )
                            .unwrap();
                            (input, plan)
                        }
                        RawResponsesAdmit::Rejected(e) => {
                            panic!("unexpected responses rejection: {e:?}")
                        }
                    };
                    assert_chat_inputs_equal(&r_in, &r_oracle_in);
                    assert_responses_plans_equal(&r_plan, &r_oracle_plan);

                    // Messages turn
                    let mbody = serde_json::to_vec(&json!({
                        "model": "m",
                        "max_tokens": 32,
                        "system": format!("Worker {tid} system."),
                        "messages": msg_turns
                    }))
                    .unwrap();
                    let (m_oracle_canon, m_oracle_plan) =
                        messages_plan_stamped(&parse_batch_json(&mbody).unwrap(), &stamp, false)
                            .unwrap();
                    let m_oracle_in = chat_input_with(
                        &oracle,
                        &oracle.tokenizer,
                        &m_oracle_canon,
                        "/v1/messages",
                    )
                    .unwrap();
                    let (m_in, m_plan) = match admit_messages_raw_bytes(
                        env.as_ref(),
                        &tokenizer,
                        "",
                        &mbody,
                        &stamp,
                        false,
                        true,
                        false,
                    ) {
                        RawMessagesAdmit::Admitted { input, plan, .. } => (input, plan),
                        RawMessagesAdmit::Fallback => {
                            let (_, input, plan) = admit_messages_full_and_record(
                                env.as_ref(),
                                &tokenizer,
                                &mbody,
                                &stamp,
                                false,
                            )
                            .unwrap();
                            (input, plan)
                        }
                        RawMessagesAdmit::Rejected(e) => {
                            panic!("unexpected messages rejection: {e:#}")
                        }
                    };
                    assert_chat_inputs_equal(&m_in, &m_oracle_in);
                    assert_eq!(m_plan.id, m_oracle_plan.id);
                }
            }));
        }
        for h in handles {
            h.join().expect("worker thread panicked");
        }
    });
}

#[test]
#[ignore = "CPU microbenchmark; run with --release -- --ignored --nocapture"]
fn bench_protocols_preamble_suffix_and_concurrent_prep() {
    use std::hint::black_box;
    use std::time::Instant;

    fn bench5(label: &str, iters: usize, mut f: impl FnMut() -> usize) {
        let mut sink = 0usize;
        for _ in 0..(iters / 10).max(4) {
            sink ^= black_box(f());
        }
        let mut runs = [0.0f64; 5];
        for r in &mut runs {
            let t0 = Instant::now();
            for _ in 0..iters {
                sink ^= black_box(f());
            }
            *r = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        }
        runs.sort_by(f64::total_cmp);
        eprintln!("BENCH {label:48} median={:8.3} us  runs=[{:.2}, {:.2}, {:.2}, {:.2}, {:.2}] (sink={sink})", runs[2], runs[0], runs[1], runs[2], runs[3], runs[4]);
    }

    let preamble =
        "You are a DeepSeek-V4.1 coding agent.\nUse `read_file(\"src/main.rs\")` carefully.\n"
            .repeat(820);
    let tools = flat_responses_tools();
    let big_output =
        "pub fn handle_turn(x: u64) -> u64 { /* \"quoted\" \\n */ x.wrapping_mul(31) }\n"
            .repeat(220);
    let serving = family_serving("dsv41");
    let tokenizer = Arc::clone(&serving.tokenizer);
    let env = Arc::new(serving.batch_prep_env(Arc::new(AtomicBool::new(false))));
    let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.99\r\n");
    let t1_in = json!([
        {"role": "user", "content": "inspect the repo"},
        {"type": "function_call", "call_id": "c1", "name": "read_file", "arguments": "{\"path\":\"a.rs\"}"},
        {"type": "function_call_output", "call_id": "c1", "output": "fn a() {}"}
    ]);
    let resp_t1 = serde_json::to_vec(&json!({"model": "m", "instructions": preamble, "input": t1_in, "tools": tools, "max_output_tokens": 32})).unwrap();
    admit_responses_full_and_record(env.as_ref(), &tokenizer, &resp_t1, &stamp).unwrap();
    let mut t2_in = t1_in.as_array().unwrap().clone();
    t2_in.push(json!({"type": "function_call", "call_id": "c2", "name": "read_file", "arguments": "{\"path\":\"b.rs\"}"}));
    t2_in.push(json!({"type": "function_call_output", "call_id": "c2", "output": big_output}));
    let resp_t2 = serde_json::to_vec(&json!({"model": "m", "instructions": preamble, "input": t2_in, "tools": tools, "max_output_tokens": 32})).unwrap();
    let p_id = env.prompt_tokens().lock().unwrap().id();
    bench5("protocols scan_and_splice_responses 64K+16K", 1_000, || {
        let s = scan_and_splice_responses_body(env.raw_body_cache(), &resp_t2, p_id, true)
            .expect("hit");
        let sl = s.shell_buf.as_ref().map_or(0, |b| b.as_slice().len());
        let su = s
            .matched_input
            .as_ref()
            .and_then(|m| m.suffix_range.as_ref());
        sl + su.map_or(0, |r| r.len())
    });
    let m1 = json!([{"role": "user", "content": "inspect the repo"}, {"role": "assistant", "content": "checking"}, {"role": "user", "content": "continue"}]);
    let msg_t1 = serde_json::to_vec(
        &json!({"model": "m", "max_tokens": 32, "system": preamble, "messages": m1}),
    )
    .unwrap();
    admit_messages_full_and_record(env.as_ref(), &tokenizer, &msg_t1, &stamp, false).unwrap();
    let mut m2 = m1.as_array().unwrap().clone();
    m2.push(json!({"role": "assistant", "content": "working on it"}));
    m2.push(json!({"role": "user", "content": big_output}));
    let msg_t2 = serde_json::to_vec(
        &json!({"model": "m", "max_tokens": 32, "system": preamble, "messages": m2}),
    )
    .unwrap();
    bench5("protocols scan_and_splice_messages 64K+16K", 1_000, || {
        let s =
            scan_and_splice_messages_body(env.raw_body_cache(), &msg_t2, p_id, false).expect("hit");
        s.shell_buf.as_slice().len()
    });
    let shells: Vec<Vec<u8>> = (0..20usize)
        .map(|i| {
            format!(
                r#"{{"model":"m","instructions":"","input":[],"tools":[],"max_output_tokens":{}}}"#,
                32 + i
            )
            .into_bytes()
        })
        .collect();
    for s in &shells {
        env.raw_body_cache()
            .lookup_or_parse_protocol_shell(s)
            .unwrap();
    }
    bench5(
        "protocols 4-thread concurrent shell lookup x200",
        40,
        || {
            std::thread::scope(|sc| {
                let hs: Vec<_> = (0..4usize)
                    .map(|tid| {
                        let (cache, shells) = (env.raw_body_cache(), &shells);
                        sc.spawn(move || {
                            let mut acc = 0usize;
                            for k in 0..200usize {
                                let v =
                                    cache.lookup_or_parse_protocol_shell(&shells[(tid + k) & 7]);
                                acc += usize::from(v.unwrap().is_object());
                            }
                            acc
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).sum()
            })
        },
    );
}

#[test]
fn parse_json_comma_separated_values_matches_wrapped_array_oracle() {
    for &raw in &[
        &b""[..], b"   \t\r\n ", b", {}", b"{}, ", b"{}, , {}", b"{} {}", b"truefalse",
        b"123abc", b"123\x0b", b"{\"a\":1}", b"{\"bad\":",
        b"  {\"role\":\"user\",\"content\":\"hi\"} , {\"role\":\"assistant\",\"content\":[1,2,3]}  ",
        b"1, 2, true, false, null, \"a,b\", [{\"x\":\"}]}\"}]",
    ] {
        let wrapped = [b"[", raw, b"]"].concat();
        let oracle = serde_json::from_slice::<Vec<Value>>(&wrapped).ok().filter(|v| !v.is_empty());
        assert_eq!(parse_json_comma_separated_values(raw), oracle, "raw={raw:?}");
    }
}

#[test]
fn responses_side_table_record_fast_exits_stay_read_parallel_and_promote_cold() {
    use std::sync::atomic::Ordering;
    use std::sync::mpsc;
    use std::time::Duration;

    use crate::prompt_token_cache::SharedRenderedPrefix;
    use crate::protocols::lookup_or_validate_responses_tools;

    let make_resp_tool = |name: &str| {
        let resp_val = json!([{
            "type": "function",
            "name": name,
            "parameters": {"type": "object"}
        }]);
        let raw = serde_json::to_vec(&resp_val).unwrap();
        let resp_tools = lookup_or_validate_responses_tools(resp_val.as_array().unwrap()).unwrap();
        let chat_req = json!({
            "tools": [{
                "type": "function",
                "function": {"name": name, "parameters": {"type": "object"}}
            }]
        });
        let plan = crate::grammar_serve::tool_plan(&chat_req).unwrap().unwrap();
        let draft = CachedToolsDraft::from_native_plan(&plan, Arc::new(serde_json::Map::new()));
        (raw, resp_tools, draft)
    };

    let cache = Arc::new(RawChatPrefixCache::default());
    let tool_min_pos = (MAX_TOOLS_ENTRIES / 2).max(SIDE_TABLE_PROMOTE_MIN_POS);

    // Seed 3 responses tools (all hot: pos < tool_min_pos).
    let mut tool_names = Vec::new();
    for i in 0..3usize {
        let name = format!("resp_hot_{i}");
        let (raw, rt, draft) = make_resp_tool(&name);
        cache.record_responses_tools_draft(&raw, rt, draft);
        tool_names.push((raw, name));
    }

    // Seed 2 shared_responses_instructions entries (entry 1 at pos=0, entry 0 at pos=1).
    let live_prefix_a = Arc::new(SharedRenderedPrefix::test_dummy());
    let live_prefix_b = Arc::new(SharedRenderedPrefix::test_dummy());
    let handle_a = RawRenderHandle::Dsml {
        prefix: Arc::downgrade(&live_prefix_a),
        msg_len: 1,
        normalise_replies: false,
    };
    let handle_b = RawRenderHandle::Dsml {
        prefix: Arc::downgrade(&live_prefix_b),
        msg_len: 1,
        normalise_replies: false,
    };
    let inst_a = br#""system preamble alpha for responses""#;
    let inst_b = br#""system preamble beta for responses""#;
    cache.record_shared_responses_instructions_only(inst_a, 7, handle_a.clone());
    cache.record_shared_responses_instructions_only(inst_b, 7, handle_b.clone());

    let (tool0_ptr, tool2_ptr, tools_bytes_before, inst_b_ptr, inst_a_ptr) = {
        let g = cache.state.read().unwrap();
        let p = &g.protocols;
        assert_eq!(p.responses_tools.len(), 3);
        assert_eq!(p.shared_responses_instructions.len(), 2);
        (
            Arc::as_ptr(&p.responses_tools[0]),
            Arc::as_ptr(&p.responses_tools[2]),
            p.responses_tools_bytes,
            Arc::as_ptr(&p.shared_responses_instructions[0].raw_instructions),
            Arc::as_ptr(&p.shared_responses_instructions[1].raw_instructions),
        )
    };

    // Hold a shared read lock on this thread while a worker calls
    // `record_responses_tools_draft` on hot positions (0 and 2) and
    // `record_shared_responses_instructions_only` on MRU head (pos=0).
    let reader = cache.state.read().unwrap();
    let (tx, rx) = mpsc::channel();
    let worker_cache = Arc::clone(&cache);
    let hot_tools = tool_names.clone();
    let worker_handle_b = handle_b.clone();
    let worker = std::thread::spawn(move || {
        for idx in [0usize, 2usize] {
            let (ref raw, ref name) = hot_tools[idx];
            let (_, rt, draft) = make_resp_tool(name);
            worker_cache.record_responses_tools_draft(raw, rt, draft);
        }
        worker_cache.record_shared_responses_instructions_only(inst_b, 7, worker_handle_b);
        let _ = tx.send(());
    });
    let completed = rx.recv_timeout(Duration::from_secs(2));
    drop(reader);
    worker.join().expect("worker joined cleanly");
    assert!(
        completed.is_ok(),
        "hot responses tools and MRU-head shared instructions must stay read-parallel"
    );

    {
        let g = cache.state.read().unwrap();
        let p = &g.protocols;
        assert_eq!(Arc::as_ptr(&p.responses_tools[0]), tool0_ptr);
        assert_eq!(Arc::as_ptr(&p.responses_tools[2]), tool2_ptr);
        assert_eq!(p.responses_tools_bytes, tools_bytes_before);
        assert_eq!(
            Arc::as_ptr(&p.shared_responses_instructions[0].raw_instructions),
            inst_b_ptr
        );
        assert_eq!(
            p.shared_responses_instructions[0]
                .hits
                .load(Ordering::Relaxed),
            1
        );
    }

    // Re-recording non-front shared instructions (pos=1) promotes it to pos=0
    // without re-allocating its `Arc<[u8]>` payload.
    cache.record_shared_responses_instructions_only(inst_a, 7, handle_a);
    {
        let g = cache.state.read().unwrap();
        let p = &g.protocols;
        assert_eq!(
            Arc::as_ptr(&p.shared_responses_instructions[0].raw_instructions),
            inst_a_ptr
        );
        assert_eq!(
            p.shared_responses_instructions[0]
                .hits
                .load(Ordering::Relaxed),
            1
        );
    }

    // Fill responses_tools past `tool_min_pos` so `tool_names[0]` becomes cold,
    // then verify re-recording promotes it cleanly to pos=0 without reallocation.
    for i in 3..=tool_min_pos {
        let name = format!("resp_hot_{i}");
        let (raw, rt, draft) = make_resp_tool(&name);
        cache.record_responses_tools_draft(&raw, rt, draft);
    }
    let (cold_tool_ptr, tools_bytes_cold) = {
        let g = cache.state.read().unwrap();
        let p = &g.protocols;
        (
            Arc::as_ptr(&p.responses_tools[tool_min_pos]),
            p.responses_tools_bytes,
        )
    };
    let (ref cold_raw, ref cold_name) = tool_names[0];
    let (_, cold_rt, cold_draft) = make_resp_tool(cold_name);
    cache.record_responses_tools_draft(cold_raw, cold_rt, cold_draft);
    {
        let g = cache.state.read().unwrap();
        let p = &g.protocols;
        assert_eq!(Arc::as_ptr(&p.responses_tools[0]), cold_tool_ptr);
        assert_eq!(p.responses_tools_bytes, tools_bytes_cold);
    }
}
