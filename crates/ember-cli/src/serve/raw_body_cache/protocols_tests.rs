//! Parity, fail-closed, bounds, and DSV4.1 CPU benchmark tests for
//! [`super::protocols`] chunked raw prefixes, contiguous metadata filtering,
//! shared Turn-1 `instructions`/`system` preambles, and protocol shell caching.

use std::sync::Arc;

use serde_json::{json, Value};

use super::protocols::tests::{
    admit_messages_full_and_record, admit_responses_full_and_record, assert_chat_inputs_equal,
    assert_responses_plans_equal, family_serving, flat_responses_tools,
};
use super::protocols::MAX_PROTOCOL_SHELL_ENTRIES;
use super::{
    admit_messages_raw_bytes, admit_responses_raw_bytes, parse_batch_json, RawMessagesAdmit,
    RawResponsesAdmit, MAX_PREFIX_CHUNKS,
};
use crate::serve::dp_ep_prep::ChatInputContext;
use crate::serve::{
    chat_input_with, messages_plan_stamped, responses_input_with, ChatInput, RequestStamp, Serving,
};

#[test]
fn dsv41_responses_shared_instructions_turn1_parity_and_fail_closed() {
    let serving = family_serving("dsv41");
    let oracle = family_serving("dsv41");
    let tools = flat_responses_tools();
    let big_inst =
        "You are a DeepSeek V4.1 systems engineer. Follow strict verification.\n".repeat(40);
    let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.91\r\n");

    // Session 1 cold Turn 1 populates responses_inputs, responses_tools, and
    // shared_responses_instructions.
    let s1_t1 = serde_json::to_vec(&json!({
        "model": "dsv41",
        "instructions": big_inst,
        "input": [{"role": "user", "content": "Inspect alpha.rs"}],
        "tools": tools,
        "max_output_tokens": 64,
        "stream": true
    }))
    .unwrap();
    assert!(matches!(
        admit_responses_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            &s1_t1,
            &stamp,
            false,
            true
        ),
        RawResponsesAdmit::Fallback
    ));
    let (_, in1, plan1) =
        admit_responses_full_and_record(&serving, &serving.tokenizer, &s1_t1, &stamp).unwrap();
    let (_, o_in1, o_plan1) = responses_input_with(
        &oracle,
        &oracle.tokenizer,
        &parse_batch_json(&s1_t1).unwrap(),
        &stamp,
    )
    .unwrap();
    assert_chat_inputs_equal(&in1, &o_in1);
    assert_responses_plans_equal(&plan1, &o_plan1);

    // Session 2 Turn 1: arbitrary key order (input before instructions before tools)
    // hits shared_responses_instructions + cached tools + protocol_shells.
    let s2_t1_raw = format!(
        r#"{{"input":[{{"role":"user","content":"Inspect beta.rs"}}],"instructions":{},"tools":{},"max_output_tokens":64,"stream":true,"model":"dsv41"}}"#,
        serde_json::to_string(&big_inst).unwrap(),
        serde_json::to_string(&tools).unwrap(),
    );
    let RawResponsesAdmit::Admitted {
        input: in2,
        plan: plan2,
        elided: elided2,
        ..
    } = admit_responses_raw_bytes(
        &serving,
        &serving.tokenizer,
        "",
        s2_t1_raw.as_bytes(),
        &stamp,
        false,
        true,
    )
    else {
        panic!("Session 2 Turn 1 must hit shared_responses_instructions");
    };
    assert!(elided2.messages);
    assert_eq!(elided2.tools_declared, Some(tools.len() as u32));
    let (_, o_in2, o_plan2) = responses_input_with(
        &oracle,
        &oracle.tokenizer,
        &parse_batch_json(s2_t1_raw.as_bytes()).unwrap(),
        &stamp,
    )
    .unwrap();
    assert_chat_inputs_equal(&in2, &o_in2);
    assert_responses_plans_equal(&plan2, &o_plan2);
    assert!(serving
        .raw_body_cache()
        .protocol_responses_instructions_shared());

    // Session 2 Turn 2 hits the recorded Session 2 prefix via RawBytePrefix continuation.
    let s2_t2 = serde_json::to_vec(&json!({
        "model": "dsv41",
        "instructions": big_inst,
        "input": [
            {"role": "user", "content": "Inspect beta.rs"},
            {"type": "function_call", "call_id": "s2_c1", "name": "read_file", "arguments": "{\"path\":\"beta.rs\"}"},
            {"type": "function_call_output", "call_id": "s2_c1", "output": "fn beta() {}"}
        ],
        "tools": tools,
        "max_output_tokens": 64,
        "stream": true
    }))
    .unwrap();
    let RawResponsesAdmit::Admitted {
        input: in2_t2,
        plan: plan2_t2,
        ..
    } = admit_responses_raw_bytes(
        &serving,
        &serving.tokenizer,
        "",
        &s2_t2,
        &stamp,
        false,
        true,
    )
    else {
        panic!("Session 2 Turn 2 must hit recorded Session 2 prefix");
    };
    let (_, o_in2_t2, o_plan2_t2) = responses_input_with(
        &oracle,
        &oracle.tokenizer,
        &parse_batch_json(&s2_t2).unwrap(),
        &stamp,
    )
    .unwrap();
    assert_chat_inputs_equal(&in2_t2, &o_in2_t2);
    assert_responses_plans_equal(&plan2_t2, &o_plan2_t2);

    // Session 3 Turn 1 with string `input` hits shared instructions too.
    let s3_str = serde_json::to_vec(&json!({
        "model": "dsv41",
        "instructions": big_inst,
        "input": "Quick one-line string question.",
        "tools": tools,
        "max_output_tokens": 64,
        "stream": true
    }))
    .unwrap();
    let RawResponsesAdmit::Admitted {
        input: in3,
        plan: plan3,
        ..
    } = admit_responses_raw_bytes(
        &serving,
        &serving.tokenizer,
        "",
        &s3_str,
        &stamp,
        false,
        true,
    )
    else {
        panic!("string input must hit shared_responses_instructions");
    };
    let (_, o_in3, o_plan3) = responses_input_with(
        &oracle,
        &oracle.tokenizer,
        &parse_batch_json(&s3_str).unwrap(),
        &stamp,
    )
    .unwrap();
    assert_chat_inputs_equal(&in3, &o_in3);
    assert_responses_plans_equal(&plan3, &o_plan3);

    // Session 4 Turn 1 with multiple user messages (no assistant turn) hits
    // shared_responses_instructions and matches oracle bit-for-bit.
    let s4_multi_user = serde_json::to_vec(&json!({
        "model": "dsv41",
        "instructions": big_inst,
        "input": [
            {"role": "user", "content": "Context part 1 for gamma.rs"},
            {"role": "user", "content": "Context part 2 for gamma.rs"}
        ],
        "tools": tools,
        "max_output_tokens": 64,
        "stream": true
    }))
    .unwrap();
    let RawResponsesAdmit::Admitted { input: in4, .. } = admit_responses_raw_bytes(
        &serving,
        &serving.tokenizer,
        "",
        &s4_multi_user,
        &stamp,
        false,
        true,
    ) else {
        panic!("Session 4 multi-user Turn 1 must hit shared instructions");
    };
    let (_, o_in4, _) = responses_input_with(
        &oracle,
        &oracle.tokenizer,
        &parse_batch_json(&s4_multi_user).unwrap(),
        &stamp,
    )
    .unwrap();
    assert_chat_inputs_equal(&in4, &o_in4);

    // Non-first-turn cold input carrying historical assistant/function_call
    // items fails closed to Fallback (shared_systems is first-turn only).
    let s5_cold_history = serde_json::to_vec(&json!({
        "model": "dsv41",
        "instructions": big_inst,
        "input": [
            {"role": "user", "content": "Inspect omega.rs"},
            {"type": "function_call", "call_id": "g_1", "name": "read_file", "arguments": "{\"path\":\"omega.rs\"}"},
            {"type": "function_call_output", "call_id": "g_1", "output": "fn omega() {}"}
        ],
        "tools": tools,
        "max_output_tokens": 64,
        "stream": true
    }))
    .unwrap();
    assert!(matches!(
        admit_responses_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            &s5_cold_history,
            &stamp,
            false,
            true,
        ),
        RawResponsesAdmit::Fallback
    ));

    // Fail-closed cases: in-input developer/system item, different tools, empty/null
    // input, image input, and SSE Last-Event-ID resume MUST return Fallback.
    let with_dev = serde_json::to_vec(&json!({
        "model": "dsv41",
        "instructions": big_inst,
        "input": [
            {"role": "developer", "content": "Extra override."},
            {"role": "user", "content": "Inspect delta.rs"}
        ],
        "tools": tools,
        "max_output_tokens": 64
    }))
    .unwrap();
    assert!(matches!(
        admit_responses_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            &with_dev,
            &stamp,
            false,
            true
        ),
        RawResponsesAdmit::Fallback
    ));
    let diff_tools = serde_json::to_vec(&json!({
        "model": "dsv41",
        "instructions": big_inst,
        "input": [{"role": "user", "content": "No tools here"}],
        "max_output_tokens": 64
    }))
    .unwrap();
    assert!(matches!(
        admit_responses_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            &diff_tools,
            &stamp,
            false,
            true
        ),
        RawResponsesAdmit::Fallback
    ));
    for bad in [
        serde_json::to_vec(
            &json!({"model": "dsv41", "instructions": big_inst, "input": [], "tools": tools}),
        )
        .unwrap(),
        serde_json::to_vec(
            &json!({"model": "dsv41", "instructions": big_inst, "input": "", "tools": tools}),
        )
        .unwrap(),
        serde_json::to_vec(&json!({"model": "dsv41", "instructions": big_inst, "tools": tools}))
            .unwrap(),
        serde_json::to_vec(
            &json!({"model": "dsv41", "instructions": big_inst, "input": null, "tools": tools}),
        )
        .unwrap(),
        serde_json::to_vec(&json!({
            "model": "dsv41",
            "instructions": big_inst,
            "input": [{"role": "user", "content": [{"type": "input_image", "image_url": "data:image/png;base64,AA=="}]}],
            "tools": tools
        }))
        .unwrap(),
    ] {
        assert!(matches!(
            admit_responses_raw_bytes(
                &serving,
                &serving.tokenizer,
                "",
                &bad,
                &stamp,
                false,
                true
            ),
            RawResponsesAdmit::Fallback
        ));
    }
    assert!(matches!(
        admit_responses_raw_bytes(
            &serving,
            &serving.tokenizer,
            "Last-Event-ID: 1\r\n",
            s2_t1_raw.as_bytes(),
            &stamp,
            false,
            true,
        ),
        RawResponsesAdmit::Fallback
    ));

    // Poisoning guard: a cold request that merged `instructions` with a `developer`
    // input item MUST NOT populate shared_responses_instructions under `instructions`.
    let merged_inst = "Merged-only base instructions that must never be shared alone.";
    let merged_body = serde_json::to_vec(&json!({
        "model": "dsv41",
        "instructions": merged_inst,
        "input": [
            {"role": "developer", "content": "Appended developer rule."},
            {"role": "user", "content": "Hello"}
        ],
        "max_output_tokens": 32
    }))
    .unwrap();
    admit_responses_full_and_record(&serving, &serving.tokenizer, &merged_body, &stamp).unwrap();
    let plain_body = serde_json::to_vec(&json!({
        "model": "dsv41",
        "instructions": merged_inst,
        "input": [{"role": "user", "content": "Different prompt without developer"}],
        "max_output_tokens": 32
    }))
    .unwrap();
    assert!(matches!(
        admit_responses_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            &plain_body,
            &stamp,
            false,
            true
        ),
        RawResponsesAdmit::Fallback
    ));
}

#[test]
fn dsv41_messages_shared_system_turn1_parity_and_fail_closed() {
    let serving = family_serving("dsv41");
    let oracle = family_serving("dsv41");
    let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.92\r\n");

    let sys_str = json!("Shared Anthropic string system prompt.\n".repeat(30));
    let sys_blocks = json!([
        {"type": "text", "text": "Primary coding policy.\n".repeat(25)},
        {"type": "text", "text": "Secondary verification policy.\n".repeat(25)}
    ]);
    for (deepseek_surface, sys_val) in [(false, &sys_str), (true, &sys_blocks)] {
        let s1 = serde_json::to_vec(&json!({
            "model": "dsv41",
            "system": sys_val,
            "messages": [{"role": "user", "content": "First session question."}],
            "max_tokens": 64,
            "stream": true
        }))
        .unwrap();
        let (_, in1, _) = admit_messages_full_and_record(
            &serving,
            &serving.tokenizer,
            &s1,
            &stamp,
            deepseek_surface,
        )
        .unwrap();
        let (o_c1, _) =
            messages_plan_stamped(&parse_batch_json(&s1).unwrap(), &stamp, deepseek_surface)
                .unwrap();
        let o_in1 = chat_input_with(&oracle, &oracle.tokenizer, &o_c1, "/v1/messages").unwrap();
        assert_chat_inputs_equal(&in1, &o_in1);

        // Session 2 Turn 1 with `messages` before `system` hits shared_messages_systems.
        let s2_raw = format!(
            r#"{{"messages":[{{"role":"user","content":"Second session question."}}],"system":{},"max_tokens":64,"stream":true,"model":"dsv41"}}"#,
            serde_json::to_string(sys_val).unwrap(),
        );
        let RawMessagesAdmit::Admitted {
            input: in2,
            elided: elided2,
            ..
        } = admit_messages_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            s2_raw.as_bytes(),
            &stamp,
            deepseek_surface,
            true,
            false,
        )
        else {
            panic!("Session 2 Turn 1 must hit shared_messages_systems");
        };
        assert!(elided2.messages);
        let (o_c2, _) = messages_plan_stamped(
            &parse_batch_json(s2_raw.as_bytes()).unwrap(),
            &stamp,
            deepseek_surface,
        )
        .unwrap();
        let o_in2 = chat_input_with(&oracle, &oracle.tokenizer, &o_c2, "/v1/messages").unwrap();
        assert_chat_inputs_equal(&in2, &o_in2);

        // Cross-surface isolation: opposite `deepseek_surface` MUST miss.
        assert!(matches!(
            admit_messages_raw_bytes(
                &serving,
                &serving.tokenizer,
                "",
                s2_raw.as_bytes(),
                &stamp,
                !deepseek_surface,
                true,
                false,
            ),
            RawMessagesAdmit::Fallback
        ));

        // Session 2 Turn 2 continues from recorded Session 2 entry.
        let s2_t2 = serde_json::to_vec(&json!({
            "model": "dsv41",
            "system": sys_val,
            "messages": [
                {"role": "user", "content": "Second session question."},
                {"role": "assistant", "content": "Second session reply."},
                {"role": "user", "content": "Follow-up turn."}
            ],
            "max_tokens": 64,
            "stream": true
        }))
        .unwrap();
        let RawMessagesAdmit::Admitted { input: in2_t2, .. } = admit_messages_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            &s2_t2,
            &stamp,
            deepseek_surface,
            true,
            false,
        ) else {
            panic!("Session 2 Turn 2 must hit recorded messages_api prefix");
        };
        let (o_c2_t2, _) =
            messages_plan_stamped(&parse_batch_json(&s2_t2).unwrap(), &stamp, deepseek_surface)
                .unwrap();
        let o_in2_t2 =
            chat_input_with(&oracle, &oracle.tokenizer, &o_c2_t2, "/v1/messages").unwrap();
        assert_chat_inputs_equal(&in2_t2, &o_in2_t2);
    }

    for bad in [
        serde_json::to_vec(
            &json!({"model": "dsv41", "system": sys_str, "messages": [], "max_tokens": 64}),
        )
        .unwrap(),
        serde_json::to_vec(&json!({"model": "dsv41", "system": sys_str, "messages": [{"role": "assistant", "content": "prefill"}], "max_tokens": 64})).unwrap(),
        serde_json::to_vec(&json!({"model": "dsv41", "system": sys_str, "messages": [{"role": "user", "content": [{"type": "text", "text": "x", "cache_control": {"type": "ephemeral"}}]}], "max_tokens": 64})).unwrap(),
        serde_json::to_vec(
            &json!({"model": "dsv41", "system": sys_str, "messages": [{"role": "user", "content": "no max_tokens"}]}),
        )
        .unwrap(),
    ] {
        assert!(matches!(
            admit_messages_raw_bytes(
                &serving,
                &serving.tokenizer,
                "",
                &bad,
                &stamp,
                false,
                true,
                false
            ),
            RawMessagesAdmit::Fallback
        ));
    }
}

#[test]
fn protocols_chunked_prefix_flattening_metadata_and_shell_bounds() {
    let serving = family_serving("dsv41");
    let oracle = family_serving("dsv41");
    let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.93\r\n");
    let tools = flat_responses_tools();

    // 35-turn Responses & Messages sessions cross MAX_PREFIX_CHUNKS (32) and
    // flatten cleanly while preserving Arc::ptr_eq on instructions/system.
    let mut r_items = vec![json!({"role": "user", "content": "turn 0"})];
    let mut m_turns = vec![json!({"role": "user", "content": "turn 0"})];
    let mut first_inst_arc: Option<Arc<[u8]>> = None;
    let mut first_sys_arc: Option<Arc<[u8]>> = None;
    for t in 0..35usize {
        if t > 0 {
            r_items.push(json!({"type": "function_call", "call_id": format!("c{t}"), "name": "read_file", "arguments": format!("{{\"path\":\"f{t}.rs\"}}")}));
            r_items.push(json!({"type": "function_call_output", "call_id": format!("c{t}"), "output": format!("out {t}")}));
            m_turns.push(json!({"role": "assistant", "content": format!("reply {t}")}));
            m_turns.push(json!({"role": "user", "content": format!("next {t}")}));
        }
        let rbody = serde_json::to_vec(&json!({
            "model": "dsv41",
            "instructions": "Long-lived instructions.",
            "input": r_items,
            "tools": tools,
            "max_output_tokens": 32
        }))
        .unwrap();
        let r_in = if t == 0 {
            admit_responses_full_and_record(&serving, &serving.tokenizer, &rbody, &stamp)
                .unwrap()
                .1
        } else {
            match admit_responses_raw_bytes(
                &serving,
                &serving.tokenizer,
                "",
                &rbody,
                &stamp,
                false,
                true,
            ) {
                RawResponsesAdmit::Admitted { input, .. } => input,
                _ => panic!("expected warm responses hit at turn {t}"),
            }
        };
        let mbody = serde_json::to_vec(&json!({
            "model": "dsv41",
            "system": "Long-lived system.",
            "messages": m_turns,
            "max_tokens": 32
        }))
        .unwrap();
        let m_in = if t == 0 {
            admit_messages_full_and_record(&serving, &serving.tokenizer, &mbody, &stamp, false)
                .unwrap()
                .1
        } else {
            match admit_messages_raw_bytes(
                &serving,
                &serving.tokenizer,
                "",
                &mbody,
                &stamp,
                false,
                true,
                false,
            ) {
                RawMessagesAdmit::Admitted { input, .. } => input,
                _ => panic!("expected warm messages hit at turn {t}"),
            }
        };
        if t == 0 || t == 32 || t == 34 {
            let (_, ro, _) = responses_input_with(
                &oracle,
                &oracle.tokenizer,
                &parse_batch_json(&rbody).unwrap(),
                &stamp,
            )
            .unwrap();
            assert_chat_inputs_equal(&r_in, &ro);
            let (mc, _) =
                messages_plan_stamped(&parse_batch_json(&mbody).unwrap(), &stamp, false).unwrap();
            let mo = chat_input_with(&oracle, &oracle.tokenizer, &mc, "/v1/messages").unwrap();
            assert_chat_inputs_equal(&m_in, &mo);
        }
        let (r_len, r_meta_len, r_inst, r_chunks) =
            serving.raw_body_cache().protocol_responses_head_meta();
        let (m_len, m_meta_len, m_sys, m_chunks) =
            serving.raw_body_cache().protocol_messages_head_meta();
        assert_eq!(r_len, r_meta_len);
        assert_eq!(m_len, m_meta_len);
        let r_inst = r_inst.expect("instructions stored");
        let m_sys = m_sys.expect("system stored");
        if let Some(ref prev) = first_inst_arc {
            assert!(Arc::ptr_eq(prev, &r_inst));
        } else {
            first_inst_arc = Some(r_inst);
        }
        if let Some(ref prev) = first_sys_arc {
            assert!(Arc::ptr_eq(prev, &m_sys));
        } else {
            first_sys_arc = Some(m_sys);
        }
        assert!(r_chunks <= MAX_PREFIX_CHUNKS);
        assert!(m_chunks <= MAX_PREFIX_CHUNKS);
    }

    let cache = serving.raw_body_cache();
    for i in 0..(MAX_PROTOCOL_SHELL_ENTRIES + 8) {
        let shell = format!(r#"{{"model":"m","max_tokens":{},"messages":[]}}"#, i + 1);
        let (ok, count) = cache.protocol_shell_cache_probe(shell.as_bytes());
        assert!(ok);
        assert!(count <= MAX_PROTOCOL_SHELL_ENTRIES);
    }
    let (bad_ok, count) = cache.protocol_shell_cache_probe(b"{not json");
    assert!(!bad_ok);
    assert!(count <= MAX_PROTOCOL_SHELL_ENTRIES);
}

#[test]
#[ignore = "DSV4.1 protocols raw-cache CPU benchmark; run with --release --ignored --nocapture"]
fn bench_dsv41_protocols_responses_and_messages_raw_cache() {
    use sha2::{Digest, Sha256};
    use std::time::Instant;

    let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.99\r\n");
    let tools_flat: Vec<Value> = (0..20usize)
        .map(|i| {
            json!({
                "type": "function",
                "name": format!("workspace_tool_{i:02}"),
                "description": format!("Perform workspace action {i:02} with structured arguments and deterministic output."),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative repository path"},
                        "line": {"type": "integer", "description": "1-based line offset"},
                        "mode": {"type": "string", "enum": ["read", "check", "apply"]}
                    },
                    "required": ["path"]
                }
            })
        })
        .collect();
    let shared_inst =
        "You are a DeepSeek V4.1 systems engineer auditing ember serving paths. Always preserve exact parity.\n"
            .repeat(200);
    let shared_sys_blocks = json!([
        {"type": "text", "text": "DeepSeek V4.1 repository policy block A.\n".repeat(250)},
        {"type": "text", "text": "DeepSeek V4.1 repository policy block B.\n".repeat(250)}
    ]);
    let initial_ctx =
        "pub fn inspect_slot(idx: usize, mask: u64) -> u64 { mask.rotate_left(idx as u32) }\n"
            .repeat(1_600);
    let turn_output =
        "pub fn apply_step(step: usize, acc: u64) -> u64 { acc.wrapping_add(step as u64) }\n"
            .repeat(6);

    let admit_resp = |serving: &Serving, body: &[u8]| -> (ChatInput, bool) {
        match admit_responses_raw_bytes(serving, &serving.tokenizer, "", body, &stamp, false, true)
        {
            RawResponsesAdmit::Admitted { input, .. } => (input, true),
            RawResponsesAdmit::Fallback => (
                admit_responses_full_and_record(serving, &serving.tokenizer, body, &stamp)
                    .unwrap()
                    .1,
                false,
            ),
            RawResponsesAdmit::Rejected(e) => panic!("responses reject: {e:?}"),
        }
    };
    let admit_msg = |serving: &Serving, body: &[u8]| -> (ChatInput, bool) {
        match admit_messages_raw_bytes(
            serving,
            &serving.tokenizer,
            "",
            body,
            &stamp,
            false,
            true,
            false,
        ) {
            RawMessagesAdmit::Admitted { input, .. } => (input, true),
            RawMessagesAdmit::Fallback => (
                admit_messages_full_and_record(serving, &serving.tokenizer, body, &stamp, false)
                    .unwrap()
                    .1,
                false,
            ),
            RawMessagesAdmit::Rejected(e) => panic!("messages reject: {e:#}"),
        }
    };
    let mut digest = Sha256::new();
    let mut feed_all = |tag: &str, outputs: &[ChatInput]| {
        digest.update(tag.as_bytes());
        for (idx, inp) in outputs.iter().enumerate() {
            digest.update((idx as u64).to_le_bytes());
            digest.update((inp.ids.len() as u64).to_le_bytes());
            for &id in inp.ids.as_ref() {
                digest.update(id.to_le_bytes());
            }
        }
    };

    // 1. Responses C64 Turn-1 shared 20 KB instructions + 20 flat tools.
    {
        let name = "dsv41_responses_c64_turn1_shared_instructions";
        let serving = family_serving("dsv41");
        let bodies: Vec<Vec<u8>> = (0..65usize)
            .map(|sid| {
                serde_json::to_vec(&json!({
                    "model": "dsv41",
                    "instructions": shared_inst,
                    "input": [{"role": "user", "content": format!("Session {sid:03}: audit crates/ember-cli module {sid}.")}],
                    "tools": tools_flat,
                    "max_output_tokens": 64,
                    "stream": true
                }))
                .unwrap()
            })
            .collect();
        let (first, _) = admit_resp(&serving, &bodies[0]);
        let mut outs = Vec::with_capacity(65);
        outs.push(first);
        let t0 = Instant::now();
        let mut hits = 0usize;
        for body in &bodies[1..] {
            let (inp, hit) = admit_resp(&serving, body);
            hits += usize::from(hit);
            outs.push(inp);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / 64.0;
        feed_all(name, &outs);
        eprintln!("BENCH_ROW workload={name} turns=64 us_per_turn={us:.2} raw_hits={hits}");
    }

    // 2. Responses C1 30-turn growing warm session (~160 KB history + 20 KB instructions + 20 tools).
    {
        let name = "dsv41_responses_c1_30turn_growing_warm";
        let serving = family_serving("dsv41");
        let mut items =
            vec![json!({"role": "user", "content": format!("Audit runtime.\n{initial_ctx}")})];
        let mut bodies = Vec::with_capacity(30);
        for t in 0..30usize {
            if t > 0 {
                items.push(json!({
                    "type": "function_call",
                    "call_id": format!("r_{t}"),
                    "name": format!("workspace_tool_{:02}", t % 20),
                    "arguments": format!("{{\"path\":\"src/mod_{t}.rs\",\"line\":{t},\"mode\":\"read\"}}")
                }));
                items.push(json!({
                    "type": "function_call_output",
                    "call_id": format!("r_{t}"),
                    "output": format!("// file {t}\n{turn_output}")
                }));
            }
            bodies.push(
                serde_json::to_vec(&json!({
                    "model": "dsv41",
                    "instructions": shared_inst,
                    "input": items,
                    "tools": tools_flat,
                    "max_output_tokens": 64,
                    "stream": true
                }))
                .unwrap(),
            );
        }
        let (first, _) = admit_resp(&serving, &bodies[0]);
        let mut outs = Vec::with_capacity(30);
        outs.push(first);
        let t0 = Instant::now();
        let mut hits = 0usize;
        for body in &bodies[1..] {
            let (inp, hit) = admit_resp(&serving, body);
            hits += usize::from(hit);
            outs.push(inp);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / 29.0;
        feed_all(name, &outs);
        eprintln!("BENCH_ROW workload={name} turns=29 us_per_turn={us:.2} raw_hits={hits}");
    }

    // 3. Responses C256 concurrent round-robin warm (3 rounds = 512 warm turns).
    {
        let name = "dsv41_responses_c256_round_robin_warm";
        let serving = family_serving("dsv41");
        let session_ctx = "fn lane_check(v: u64) -> u64 { v.wrapping_mul(31) }\n".repeat(400);
        let mut histories: Vec<Vec<Value>> = (0..256usize)
            .map(|sid| {
                vec![json!({"role": "user", "content": format!("Agent {sid:03} ctx:\n{session_ctx}")})]
            })
            .collect();
        let mut rounds = Vec::with_capacity(3);
        for r in 0..3usize {
            let mut rb = Vec::with_capacity(256);
            for (sid, items) in histories.iter_mut().enumerate() {
                if r > 0 {
                    items.push(json!({
                        "type": "function_call",
                        "call_id": format!("a{sid}_r{r}"),
                        "name": format!("workspace_tool_{:02}", (sid + r) % 20),
                        "arguments": format!("{{\"path\":\"a{sid}/f{r}.rs\",\"line\":{r}}}")
                    }));
                    items.push(json!({
                        "type": "function_call_output",
                        "call_id": format!("a{sid}_r{r}"),
                        "output": format!("ok {sid} {r}\n{turn_output}")
                    }));
                }
                rb.push(
                    serde_json::to_vec(&json!({
                        "model": "dsv41",
                        "instructions": shared_inst,
                        "input": items,
                        "tools": tools_flat,
                        "max_output_tokens": 64,
                        "stream": true
                    }))
                    .unwrap(),
                );
            }
            rounds.push(rb);
        }
        let mut outs = Vec::with_capacity(768);
        for body in &rounds[0] {
            outs.push(admit_resp(&serving, body).0);
        }
        let t0 = Instant::now();
        let mut hits = 0usize;
        for round in &rounds[1..] {
            for body in round {
                let (inp, hit) = admit_resp(&serving, body);
                hits += usize::from(hit);
                outs.push(inp);
            }
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / 512.0;
        feed_all(name, &outs);
        eprintln!("BENCH_ROW workload={name} turns=512 us_per_turn={us:.2} raw_hits={hits}");
    }

    // 4. Messages C64 Turn-1 shared 20 KB block-array system.
    {
        let name = "dsv41_messages_c64_turn1_shared_system_blocks";
        let serving = family_serving("dsv41");
        let bodies: Vec<Vec<u8>> = (0..65usize)
            .map(|sid| {
                serde_json::to_vec(&json!({
                    "model": "dsv41",
                    "system": shared_sys_blocks,
                    "messages": [{"role": "user", "content": format!("Session {sid:03}: explain module {sid} invariants.")}],
                    "max_tokens": 64,
                    "stream": true
                }))
                .unwrap()
            })
            .collect();
        let (first, _) = admit_msg(&serving, &bodies[0]);
        let mut outs = Vec::with_capacity(65);
        outs.push(first);
        let t0 = Instant::now();
        let mut hits = 0usize;
        for body in &bodies[1..] {
            let (inp, hit) = admit_msg(&serving, body);
            hits += usize::from(hit);
            outs.push(inp);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / 64.0;
        feed_all(name, &outs);
        eprintln!("BENCH_ROW workload={name} turns=64 us_per_turn={us:.2} raw_hits={hits}");
    }

    // 5. Messages C1 30-turn growing warm session (~160 KB history + 20 KB system).
    {
        let name = "dsv41_messages_c1_30turn_growing_warm";
        let serving = family_serving("dsv41");
        let mut turns = vec![
            json!({"role": "user", "content": format!("Audit messages path.\n{initial_ctx}")}),
        ];
        let mut bodies = Vec::with_capacity(30);
        for t in 0..30usize {
            if t > 0 {
                turns.push(json!({"role": "assistant", "content": format!("Checked step {t}.\n{turn_output}")}));
                turns.push(json!({"role": "user", "content": format!("Continue with step {t}.") }));
            }
            bodies.push(
                serde_json::to_vec(&json!({
                    "model": "dsv41",
                    "system": shared_sys_blocks,
                    "messages": turns,
                    "max_tokens": 64,
                    "stream": true
                }))
                .unwrap(),
            );
        }
        let (first, _) = admit_msg(&serving, &bodies[0]);
        let mut outs = Vec::with_capacity(30);
        outs.push(first);
        let t0 = Instant::now();
        let mut hits = 0usize;
        for body in &bodies[1..] {
            let (inp, hit) = admit_msg(&serving, body);
            hits += usize::from(hit);
            outs.push(inp);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / 29.0;
        feed_all(name, &outs);
        eprintln!("BENCH_ROW workload={name} turns=29 us_per_turn={us:.2} raw_hits={hits}");
    }

    // 6. Messages C256 concurrent round-robin warm (3 rounds = 512 warm turns).
    {
        let name = "dsv41_messages_c256_round_robin_warm";
        let serving = family_serving("dsv41");
        let session_ctx = "fn msg_check(v: u64) -> u64 { v.wrapping_mul(17) }\n".repeat(400);
        let mut histories: Vec<Vec<Value>> = (0..256usize)
            .map(|sid| {
                vec![json!({"role": "user", "content": format!("Msg agent {sid:03}:\n{session_ctx}")})]
            })
            .collect();
        let mut rounds = Vec::with_capacity(3);
        for r in 0..3usize {
            let mut rb = Vec::with_capacity(256);
            for (sid, turns) in histories.iter_mut().enumerate() {
                if r > 0 {
                    turns.push(json!({"role": "assistant", "content": format!("Agent {sid} reply {r}.\n{turn_output}")}));
                    turns.push(
                        json!({"role": "user", "content": format!("Agent {sid} next {r}.") }),
                    );
                }
                rb.push(
                    serde_json::to_vec(&json!({
                        "model": "dsv41",
                        "system": shared_sys_blocks,
                        "messages": turns,
                        "max_tokens": 64,
                        "stream": true
                    }))
                    .unwrap(),
                );
            }
            rounds.push(rb);
        }
        let mut outs = Vec::with_capacity(768);
        for body in &rounds[0] {
            outs.push(admit_msg(&serving, body).0);
        }
        let t0 = Instant::now();
        let mut hits = 0usize;
        for round in &rounds[1..] {
            for body in round {
                let (inp, hit) = admit_msg(&serving, body);
                hits += usize::from(hit);
                outs.push(inp);
            }
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / 512.0;
        feed_all(name, &outs);
        eprintln!("BENCH_ROW workload={name} turns=512 us_per_turn={us:.2} raw_hits={hits}");
    }

    let hex: String = digest
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    eprintln!("BENCH_DIGEST sha256={hex}");
}

#[test]
fn shared_systems_resist_continuous_cold_churn_across_chat_responses_and_messages() {
    use super::{
        admit_chat_raw_bytes_shared, cold_chat_preamble_key, record_chat_raw_body_and_compact,
        ChatInputRawOutcome, RawAdmitShared, MAX_SHARED_SYSTEM_ENTRIES,
    };
    use crate::serve::chat_input_with_raw;

    let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 9.1\r\n");

    // 1. Chat `/v1/chat/completions`: reused warm system preamble survives 3x
    // capacity of unique salted one-shot cold-churn arrivals.
    {
        let serving = family_serving("dsv41");
        let warm_sys = "You are a DeepSeek V4.1 coding assistant. Verify every patch.\n".repeat(25);
        let mk_chat = |sys: &str, user: &str| {
            serde_json::to_vec(&json!({
                "model": "dsv41",
                "messages": [
                    {"role": "system", "content": sys},
                    {"role": "user", "content": user}
                ],
                "max_tokens": 64,
                "stream": true
            }))
            .unwrap()
        };
        let seed_body = mk_chat(&warm_sys, "Warm task 0");
        let req = parse_batch_json(&seed_body).unwrap();
        let ChatInputRawOutcome::Admitted(inp, hint) = chat_input_with_raw(
            &serving,
            &serving.tokenizer,
            &req,
            "/v1/chat/completions",
            None,
            true,
        )
        .unwrap() else {
            panic!("seed chat must admit");
        };
        record_chat_raw_body_and_compact(
            serving.raw_body_cache(),
            &seed_body,
            req,
            hint.as_ref(),
            &inp,
            false,
        );
        // Hit warm_sys once so it graduates from probationary (`hits == 0`).
        let warm_hit_body = mk_chat(&warm_sys, "Warm task 1");
        assert!(matches!(
            admit_chat_raw_bytes_shared(
                &serving,
                &serving.tokenizer,
                "",
                &warm_hit_body,
                "/v1/chat/completions",
                false,
            ),
            RawAdmitShared::Admitted { .. }
        ));

        // Flood 3x MAX_SHARED_SYSTEM_ENTRIES unique salted cold-churn Turn-0 prompts.
        for i in 0..(MAX_SHARED_SYSTEM_ENTRIES * 3) {
            let cold_sys = format!(
                "[cold-churn-chat-{i:04}] {}",
                "Unique cold-churn system preamble body.\n".repeat(22)
            );
            let cold_body = mk_chat(&cold_sys, &format!("Cold task {i}"));
            let req = parse_batch_json(&cold_body).unwrap();
            let ChatInputRawOutcome::Admitted(inp, hint) = chat_input_with_raw(
                &serving,
                &serving.tokenizer,
                &req,
                "/v1/chat/completions",
                None,
                true,
            )
            .unwrap() else {
                panic!("cold chat must admit");
            };
            record_chat_raw_body_and_compact(
                serving.raw_body_cache(),
                &cold_body,
                req,
                hint.as_ref(),
                &inp,
                false,
            );
        }

        // Warm system preamble must still hit directly on the zero-DOM raw path.
        let warm_after = mk_chat(&warm_sys, "Warm task after 24 cold-churn arrivals");
        assert!(
            matches!(
                admit_chat_raw_bytes_shared(
                    &serving,
                    &serving.tokenizer,
                    "",
                    &warm_after,
                    "/v1/chat/completions",
                    false,
                ),
                RawAdmitShared::Admitted { .. }
            ),
            "reused Chat shared_systems entry must survive continuous cold-churn flood"
        );
    }

    // 2. Responses `/v1/responses`: reused warm instructions survive 24 salted cold arrivals.
    {
        let serving = family_serving("dsv41");
        let warm_inst =
            "You are a DeepSeek V4.1 Responses engineer. Check every invariant.\n".repeat(25);
        let mk_resp = |inst: &str, user: &str| {
            serde_json::to_vec(&json!({
                "model": "dsv41",
                "instructions": inst,
                "input": [{"role": "user", "content": user}],
                "max_output_tokens": 64,
                "stream": true
            }))
            .unwrap()
        };
        let seed = mk_resp(&warm_inst, "Resp warm 0");
        admit_responses_full_and_record(&serving, &serving.tokenizer, &seed, &stamp).unwrap();
        let hit1 = mk_resp(&warm_inst, "Resp warm 1");
        assert!(matches!(
            admit_responses_raw_bytes(&serving, &serving.tokenizer, "", &hit1, &stamp, false, true),
            RawResponsesAdmit::Admitted { .. }
        ));
        for i in 0..(MAX_SHARED_SYSTEM_ENTRIES * 3) {
            let cold_inst = format!(
                "[cold-churn-resp-{i:04}] {}",
                "Unique cold-churn instructions block.\n".repeat(22)
            );
            let cold = mk_resp(&cold_inst, &format!("Resp cold {i}"));
            admit_responses_full_and_record(&serving, &serving.tokenizer, &cold, &stamp).unwrap();
        }
        let after = mk_resp(&warm_inst, "Resp warm after flood");
        assert!(
            matches!(
                admit_responses_raw_bytes(
                    &serving,
                    &serving.tokenizer,
                    "",
                    &after,
                    &stamp,
                    false,
                    true,
                ),
                RawResponsesAdmit::Admitted { .. }
            ),
            "reused Responses shared instructions must survive continuous cold-churn flood"
        );
    }

    // 3. Messages `/v1/messages`: reused warm system survives 24 salted cold arrivals.
    {
        let serving = family_serving("dsv41");
        let warm_sys =
            "You are a DeepSeek V4.1 Messages engineer. Return minimal diffs.\n".repeat(25);
        let mk_msg = |sys: &str, user: &str| {
            serde_json::to_vec(&json!({
                "model": "dsv41",
                "system": sys,
                "messages": [{"role": "user", "content": user}],
                "max_tokens": 64,
                "stream": true
            }))
            .unwrap()
        };
        let seed = mk_msg(&warm_sys, "Msg warm 0");
        admit_messages_full_and_record(&serving, &serving.tokenizer, &seed, &stamp, false).unwrap();
        let hit1 = mk_msg(&warm_sys, "Msg warm 1");
        assert!(matches!(
            admit_messages_raw_bytes(
                &serving,
                &serving.tokenizer,
                "",
                &hit1,
                &stamp,
                false,
                true,
                false,
            ),
            RawMessagesAdmit::Admitted { .. }
        ));
        for i in 0..(MAX_SHARED_SYSTEM_ENTRIES * 3) {
            let cold_sys = format!(
                "[cold-churn-msg-{i:04}] {}",
                "Unique cold-churn messages system prompt.\n".repeat(22)
            );
            let cold = mk_msg(&cold_sys, &format!("Msg cold {i}"));
            admit_messages_full_and_record(&serving, &serving.tokenizer, &cold, &stamp, false)
                .unwrap();
        }
        let after = mk_msg(&warm_sys, "Msg warm after flood");
        assert!(
            matches!(
                admit_messages_raw_bytes(
                    &serving,
                    &serving.tokenizer,
                    "",
                    &after,
                    &stamp,
                    false,
                    true,
                    false,
                ),
                RawMessagesAdmit::Admitted { .. }
            ),
            "reused Messages shared system must survive continuous cold-churn flood"
        );
    }

    // 4. `cold_chat_preamble_key` invariants: >= 512 B leading message with >= 2
    // messages, deterministic across distinct trailing users, sensitive to tools
    // and salt, and None on short or single-message bodies.
    let big_sys = "Large shared coding agent system prompt.\n".repeat(20);
    let body_a = serde_json::to_vec(&json!({
        "model": "dsv41",
        "messages": [
            {"role": "system", "content": big_sys},
            {"role": "user", "content": "Task A"}
        ],
        "tools": [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]
    }))
    .unwrap();
    let body_b = serde_json::to_vec(&json!({
        "model": "dsv41",
        "messages": [
            {"role": "system", "content": big_sys},
            {"role": "user", "content": "Completely different user task B"}
        ],
        "tools": [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]
    }))
    .unwrap();
    let body_diff_tools = serde_json::to_vec(&json!({
        "model": "dsv41",
        "messages": [
            {"role": "system", "content": big_sys},
            {"role": "user", "content": "Task A"}
        ],
        "tools": [{"type": "function", "function": {"name": "write", "parameters": {"type": "object"}}}]
    }))
    .unwrap();
    let body_salted = serde_json::to_vec(&json!({
        "model": "dsv41",
        "messages": [
            {"role": "system", "content": format!("[salt-1] {big_sys}")},
            {"role": "user", "content": "Task A"}
        ],
        "tools": [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]
    }))
    .unwrap();
    let body_short = serde_json::to_vec(&json!({
        "model": "dsv41",
        "messages": [
            {"role": "system", "content": "short"},
            {"role": "user", "content": "Task A"}
        ]
    }))
    .unwrap();
    let body_single = serde_json::to_vec(&json!({
        "model": "dsv41",
        "messages": [{"role": "system", "content": big_sys}]
    }))
    .unwrap();

    let ka = cold_chat_preamble_key(&body_a).expect("shared >= 512 B preamble key");
    let kb = cold_chat_preamble_key(&body_b).expect("sibling key");
    assert_eq!(
        ka, kb,
        "siblings sharing system + tools must share flight key"
    );
    assert_ne!(
        ka,
        cold_chat_preamble_key(&body_diff_tools).unwrap(),
        "different tool declarations must not coalesce"
    );
    assert_ne!(
        ka,
        cold_chat_preamble_key(&body_salted).unwrap(),
        "salted cold-churn prompt must get distinct flight key"
    );
    assert_eq!(cold_chat_preamble_key(&body_short), None);
    assert_eq!(cold_chat_preamble_key(&body_single), None);
}

#[test]
fn slru_places_cold_and_shared_system_turn0_in_probationary_and_continuations_in_protected() {
    use super::{
        admit_chat_raw_bytes_shared, record_chat_raw_body_and_compact, ChatInputRawOutcome,
        RawAdmitShared,
    };
    use crate::serve::chat_input_with_raw;

    let stamp = RequestStamp::now();
    let sys = "You are a DeepSeek V4.1 multi-turn agent. Keep state clean.\n".repeat(20);

    // 1. Chat API: cold Turn-0 -> probationary; sibling matching `shared_systems`
    //    MUST also enter probationary (cannot flood protected during Turn-0 storms);
    //    true Turn-1 continuation of an existing conversation -> protected.
    {
        let serving = family_serving("dsv41");
        let t0 = serde_json::to_vec(&json!({
            "model": "dsv41",
            "messages": [
                {"role": "system", "content": sys},
                {"role": "user", "content": "Chat session A turn 0"}
            ],
            "max_tokens": 32,
            "stream": true
        }))
        .unwrap();
        let req0: Value = serde_json::from_slice(&t0).unwrap();
        let ChatInputRawOutcome::Admitted(inp0, hint0) = chat_input_with_raw(
            &serving,
            &serving.tokenizer,
            &req0,
            "/v1/chat/completions",
            None,
            true,
        )
        .unwrap() else {
            panic!("seed chat turn 0");
        };
        let _ = record_chat_raw_body_and_compact(
            &serving.raw_body_cache,
            &t0,
            req0,
            hint0.as_ref(),
            &inp0,
            false,
        );
        {
            let guard = serving.raw_body_cache.state.read().unwrap();
            assert_eq!(guard.messages.probationary_len(), 1);
            assert_eq!(guard.messages.protected_len(), 0);
        }

        // Brand-new Turn-0 sibling hits `shared_systems` — must still enter probationary.
        let t0_sib = serde_json::to_vec(&json!({
            "model": "dsv41",
            "messages": [
                {"role": "system", "content": sys},
                {"role": "user", "content": "Chat session B turn 0"}
            ],
            "max_tokens": 32,
            "stream": true
        }))
        .unwrap();
        assert!(matches!(
            admit_chat_raw_bytes_shared(
                &serving,
                &serving.tokenizer,
                "",
                &t0_sib,
                "/v1/chat/completions",
                false,
            ),
            RawAdmitShared::Admitted { .. }
        ));
        {
            let guard = serving.raw_body_cache.state.read().unwrap();
            assert_eq!(
                guard.messages.probationary_len(),
                2,
                "shared-system Turn-0 sibling must enter probationary, not protected"
            );
            assert_eq!(guard.messages.protected_len(), 0);
        }

        // True Turn-1 continuation extending session A promotes into protected.
        let t1_a = serde_json::to_vec(&json!({
            "model": "dsv41",
            "messages": [
                {"role": "system", "content": sys},
                {"role": "user", "content": "Chat session A turn 0"},
                {"role": "assistant", "content": "Understood."},
                {"role": "user", "content": "Chat session A turn 1"}
            ],
            "max_tokens": 32,
            "stream": true
        }))
        .unwrap();
        assert!(matches!(
            admit_chat_raw_bytes_shared(
                &serving,
                &serving.tokenizer,
                "",
                &t1_a,
                "/v1/chat/completions",
                false,
            ),
            RawAdmitShared::Admitted { .. }
        ));
        {
            let guard = serving.raw_body_cache.state.read().unwrap();
            assert_eq!(guard.messages.protected_len(), 1);
            assert_eq!(guard.messages.probationary_len(), 1);
        }
    }

    // 2. Responses API: Turn-0 -> probationary; Turn-1 continuation -> protected.
    {
        let serving = family_serving("dsv41");
        let t0 = serde_json::to_vec(&json!({
            "model": "dsv41",
            "instructions": sys,
            "input": [{"role": "user", "content": "Resp session turn 0"}],
            "max_output_tokens": 32,
            "stream": true
        }))
        .unwrap();
        admit_responses_full_and_record(&serving, &serving.tokenizer, &t0, &stamp).unwrap();
        {
            let guard = serving.raw_body_cache.state.read().unwrap();
            assert_eq!(guard.protocols.tier_stats().0, (0, 1));
        }
        let t1 = serde_json::to_vec(&json!({
            "model": "dsv41",
            "instructions": sys,
            "input": [
                {"role": "user", "content": "Resp session turn 0"},
                {"role": "assistant", "content": "Done."},
                {"role": "user", "content": "Resp session turn 1"}
            ],
            "max_output_tokens": 32,
            "stream": true
        }))
        .unwrap();
        assert!(matches!(
            admit_responses_raw_bytes(&serving, &serving.tokenizer, "", &t1, &stamp, false, true),
            RawResponsesAdmit::Admitted { .. }
        ));
        {
            let guard = serving.raw_body_cache.state.read().unwrap();
            assert_eq!(guard.protocols.tier_stats().0, (1, 0));
        }
    }

    // 3. Messages API: Turn-0 -> probationary; Turn-1 continuation -> protected.
    {
        let serving = family_serving("dsv41");
        let t0 = serde_json::to_vec(&json!({
            "model": "dsv41",
            "system": sys,
            "messages": [{"role": "user", "content": "Messages session turn 0"}],
            "max_tokens": 32,
            "stream": true
        }))
        .unwrap();
        admit_messages_full_and_record(&serving, &serving.tokenizer, &t0, &stamp, false).unwrap();
        {
            let guard = serving.raw_body_cache.state.read().unwrap();
            assert_eq!(guard.protocols.tier_stats().1, (0, 1));
        }
        let t1 = serde_json::to_vec(&json!({
            "model": "dsv41",
            "system": sys,
            "messages": [
                {"role": "user", "content": "Messages session turn 0"},
                {"role": "assistant", "content": "Done."},
                {"role": "user", "content": "Messages session turn 1"}
            ],
            "max_tokens": 32,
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
            RawMessagesAdmit::Admitted { .. }
        ));
        {
            let guard = serving.raw_body_cache.state.read().unwrap();
            assert_eq!(guard.protocols.tier_stats().1, (1, 0));
        }
    }
}

#[test]
fn cache_salt_preserved_and_validated_across_raw_body_fast_paths() {
    use crate::prefix_cache::CacheSalt;
    use crate::serve::raw_body_cache::{
        admit_chat_raw_bytes_shared, record_chat_raw_body_and_compact,
        record_messages_raw_body_from_full, record_responses_raw_body_from_full,
        ChatInputRawOutcome, RawAdmitShared,
    };
    use crate::serve::{
        chat_input_with_raw, messages_plan_stamped, responses_input_with_raw, RequestStamp,
    };

    let serving = family_serving("dsv41");
    let stamp = RequestStamp::now();
    let salt_a = CacheSalt::from_raw("tenant-a").unwrap();
    let salt_b = CacheSalt::from_raw("tenant-b").unwrap();
    let warm_sys = "Shared system prompt for raw body cache salt isolation test.\n".repeat(25);

    // 1. Chat fast path: prime cache with salt A, then hit with salt B (different controls
    //    shell) and verify salt B is preserved (never poisoned by salt A).
    let chat_a = serde_json::to_vec(&serde_json::json!({
        "model": "dsv41",
        "cache_salt": "tenant-a",
        "max_tokens": 16,
        "messages": [
            {"role": "system", "content": warm_sys},
            {"role": "user", "content": "Turn one message."}
        ]
    }))
    .unwrap();
    let val_a: serde_json::Value = serde_json::from_slice(&chat_a).unwrap();
    let ChatInputRawOutcome::Admitted(in_a, hint_a) = chat_input_with_raw(
        &serving,
        &serving.tokenizer,
        &val_a,
        "/v1/chat/completions",
        None,
        true,
    )
    .unwrap() else {
        panic!("chat full path must admit");
    };
    assert_eq!(in_a.cache_salt, Some(salt_a));
    let _ = record_chat_raw_body_and_compact(
        &serving.raw_body_cache,
        &chat_a,
        val_a,
        hint_a.as_ref(),
        &in_a,
        false,
    );

    let chat_b = serde_json::to_vec(&serde_json::json!({
        "model": "dsv41",
        "cache_salt": "tenant-b",
        "max_tokens": 16,
        "messages": [
            {"role": "system", "content": warm_sys},
            {"role": "user", "content": "Turn one message."},
            {"role": "assistant", "content": "Reply one."},
            {"role": "user", "content": "Turn two message."}
        ]
    }))
    .unwrap();
    match admit_chat_raw_bytes_shared(
        &serving,
        &serving.tokenizer,
        "",
        &chat_b,
        "/v1/chat/completions",
        false,
    ) {
        RawAdmitShared::Admitted { input, .. } => assert_eq!(input.cache_salt, Some(salt_b)),
        _ => panic!("expected chat raw fast-path admit with salt B"),
    }

    // 2. Responses fast path: prime, hit with valid salt B, and fallback on non-string salt.
    let resp_a = serde_json::to_vec(&serde_json::json!({
        "model": "dsv41",
        "cache_salt": "tenant-a",
        "instructions": warm_sys,
        "input": [{"role": "user", "content": "Turn one."}]
    }))
    .unwrap();
    let resp_val_a: serde_json::Value = serde_json::from_slice(&resp_a).unwrap();
    let parsed_a =
        responses_input_with_raw(&serving, &serving.tokenizer, &resp_val_a, &stamp, true).unwrap();
    assert_eq!(parsed_a.input.cache_salt, Some(salt_a));
    if let Some(hint) = parsed_a.hint.as_ref() {
        record_responses_raw_body_from_full(
            &serving.raw_body_cache,
            &resp_a,
            &resp_val_a,
            &parsed_a.chat,
            hint,
            parsed_a.cached_tools,
            &parsed_a.input,
            parsed_a.fast_ok,
            false,
        );
    }
    let resp_b = serde_json::to_vec(&serde_json::json!({
        "model": "dsv41",
        "cache_salt": "tenant-b",
        "instructions": warm_sys,
        "input": [
            {"role": "user", "content": "Turn one."},
            {"role": "assistant", "content": "Ack."},
            {"role": "user", "content": "Turn two."}
        ]
    }))
    .unwrap();
    match admit_responses_raw_bytes(
        &serving,
        &serving.tokenizer,
        "",
        &resp_b,
        &stamp,
        false,
        true,
    ) {
        RawResponsesAdmit::Admitted { input, .. } => assert_eq!(input.cache_salt, Some(salt_b)),
        _ => panic!("expected responses raw fast-path admit with salt B"),
    }
    let resp_bad = serde_json::to_vec(&serde_json::json!({
        "model": "dsv41",
        "cache_salt": 999,
        "instructions": warm_sys,
        "input": [{"role": "user", "content": "Turn one."}]
    }))
    .unwrap();
    assert!(matches!(
        admit_responses_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            &resp_bad,
            &stamp,
            false,
            true,
        ),
        RawResponsesAdmit::Fallback
    ));

    // 3. Messages fast path: prime, hit with valid salt B, and fallback on non-string salt.
    let msg_a = serde_json::to_vec(&serde_json::json!({
        "model": "dsv41",
        "cache_salt": "tenant-a",
        "max_tokens": 16,
        "system": warm_sys,
        "messages": [{"role": "user", "content": "Turn one."}]
    }))
    .unwrap();
    let msg_val_a: serde_json::Value = serde_json::from_slice(&msg_a).unwrap();
    let (msg_canon_a, _) = messages_plan_stamped(&msg_val_a, &stamp, false).unwrap();
    let ChatInputRawOutcome::Admitted(msg_in_a, msg_hint_a) = chat_input_with_raw(
        &serving,
        &serving.tokenizer,
        &msg_canon_a,
        "/v1/messages",
        None,
        true,
    )
    .unwrap() else {
        panic!("messages full path must admit");
    };
    assert_eq!(msg_in_a.cache_salt, Some(salt_a));
    if let Some(hint) = msg_hint_a.as_ref() {
        record_messages_raw_body_from_full(
            &serving.raw_body_cache,
            &msg_a,
            &msg_canon_a,
            hint,
            &msg_in_a,
            false,
            true,
            false,
        );
    }
    let msg_b = serde_json::to_vec(&serde_json::json!({
        "model": "dsv41",
        "cache_salt": "tenant-b",
        "max_tokens": 16,
        "system": warm_sys,
        "messages": [
            {"role": "user", "content": "Turn one."},
            {"role": "assistant", "content": "Ack."},
            {"role": "user", "content": "Turn two."}
        ]
    }))
    .unwrap();
    match admit_messages_raw_bytes(
        &serving,
        &serving.tokenizer,
        "",
        &msg_b,
        &stamp,
        false,
        true,
        false,
    ) {
        RawMessagesAdmit::Admitted { input, .. } => assert_eq!(input.cache_salt, Some(salt_b)),
        _ => panic!("expected messages raw fast-path admit with salt B"),
    }
    let msg_bad = serde_json::to_vec(&serde_json::json!({
        "model": "dsv41",
        "cache_salt": 999,
        "max_tokens": 16,
        "system": warm_sys,
        "messages": [{"role": "user", "content": "Turn one."}]
    }))
    .unwrap();
    assert!(matches!(
        admit_messages_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            &msg_bad,
            &stamp,
            false,
            true,
            false,
        ),
        RawMessagesAdmit::Fallback
    ));
}

#[test]
fn responses_continuation_reuses_seen_tool_call_ids_without_cloning_hashset() {
    let serving = family_serving("dsv41");
    let oracle = family_serving("dsv41");
    let tools = flat_responses_tools();
    let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 2.01\r\n");
    let inst = "You are a strict coding agent.\n".repeat(32);

    let mut items =
        vec![json!({"role": "user", "content": "Audit every call_id across 32 turns."})];
    let body0 = serde_json::to_vec(&json!({
        "model": "dsv41",
        "instructions": inst,
        "input": items,
        "tools": tools,
        "max_output_tokens": 64,
        "stream": true
    }))
    .unwrap();
    let _ = admit_responses_full_and_record(&serving, &serving.tokenizer, &body0, &stamp).unwrap();
    let (initial_ptr, initial_len) = serving
        .raw_body_cache()
        .protocol_responses_head_seen_ptr()
        .expect("Turn 0 must populate responses_inputs");
    assert_eq!(initial_len, 0);

    for turn in 1..=32usize {
        items.push(json!({
            "type": "function_call",
            "call_id": format!("call_reuse_{turn:03}"),
            "name": "read_file",
            "arguments": format!("{{\"path\":\"file_{turn:03}.rs\"}}")
        }));
        items.push(json!({
            "type": "function_call_output",
            "call_id": format!("call_reuse_{turn:03}"),
            "output": format!("fn f_{turn}() {{}}")
        }));
        let body = serde_json::to_vec(&json!({
            "model": "dsv41",
            "instructions": inst,
            "input": items,
            "tools": tools,
            "max_output_tokens": 64,
            "stream": true
        }))
        .unwrap();
        let RawResponsesAdmit::Admitted { input, plan, .. } =
            admit_responses_raw_bytes(&serving, &serving.tokenizer, "", &body, &stamp, false, true)
        else {
            panic!("turn {turn} must hit raw responses continuation fast path");
        };
        let (ptr, len) = serving
            .raw_body_cache()
            .protocol_responses_head_seen_ptr()
            .expect("head entry must exist after continuation");
        assert_eq!(
            ptr, initial_ptr,
            "turn {turn}: seen_tool_call_ids Arc must mutate in place without cloning HashSet"
        );
        assert_eq!(len, turn);
        if turn == 1 || turn == 16 || turn == 32 {
            let (_, o_in, o_plan) = responses_input_with(
                &oracle,
                &oracle.tokenizer,
                &parse_batch_json(&body).unwrap(),
                &stamp,
            )
            .unwrap();
            assert_chat_inputs_equal(&input, &o_in);
            assert_responses_plans_equal(&plan, &o_plan);
        }
    }
}

#[test]
fn shared_element0_adaptive_anchor_partitions_chat_responses_and_messages_end_to_end() {
    use super::{
        admit_chat_raw_bytes_shared, record_chat_raw_body_from_full, ChatInputRawOutcome,
        RawAdmitShared,
    };
    use crate::serve::chat_input_with_raw;

    let serving = family_serving("dsv41");
    let oracle = family_serving("dsv41");
    let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 2.02\r\n");
    let shared_repo_ctx =
        "pub fn shared_repo_block(x: u64) -> u64 { x.wrapping_mul(17) }\n".repeat(64);
    const SESSIONS: usize = 16;

    // 1. Native Chat with shared element-0 (non-system user block so DSML
    //    shared_system does NOT set preferred_anchor; adaptive_post_elem0_anchor
    //    must partition all 16 sessions into 1-entry buckets).
    for sid in 0..SESSIONS {
        let body_t0 = serde_json::to_vec(&json!({
            "model": "dsv41",
            "messages": [
                {"role": "user", "content": shared_repo_ctx},
                {"role": "assistant", "content": format!("Ready for chat session {sid:03} — {}.", "A".repeat(72))}
            ],
            "max_tokens": 32,
            "stream": true
        }))
        .unwrap();
        let req_t0 = parse_batch_json(&body_t0).unwrap();
        let ChatInputRawOutcome::Admitted(inp, hint) = chat_input_with_raw(
            &serving,
            &serving.tokenizer,
            &req_t0,
            "/v1/chat/completions",
            None,
            true,
        )
        .unwrap() else {
            panic!("chat full path must admit");
        };
        record_chat_raw_body_from_full(
            serving.raw_body_cache(),
            &body_t0,
            &req_t0,
            hint.as_ref().unwrap(),
            &inp,
            false,
        );
    }
    // Turn 1 on every session hits raw fast path (and supersedes session 0 from off=0).
    for sid in 0..SESSIONS {
        let body_t1 = serde_json::to_vec(&json!({
            "model": "dsv41",
            "messages": [
                {"role": "user", "content": shared_repo_ctx},
                {"role": "assistant", "content": format!("Ready for chat session {sid:03} — {}.", "A".repeat(72))},
                {"role": "user", "content": format!("Proceed with chat task {sid:03}.")}
            ],
            "max_tokens": 32,
            "stream": true
        }))
        .unwrap();
        let RawAdmitShared::Admitted { input, .. } = admit_chat_raw_bytes_shared(
            &serving,
            &serving.tokenizer,
            "",
            &body_t1,
            "/v1/chat/completions",
            false,
        ) else {
            panic!("chat session {sid} turn 1 must hit raw fast path");
        };
        if sid == 0 || sid == SESSIONS - 1 {
            let o_in = chat_input_with(
                &oracle,
                &oracle.tokenizer,
                &parse_batch_json(&body_t1).unwrap(),
                "/v1/chat/completions",
            )
            .unwrap();
            assert_chat_inputs_equal(&input, &o_in);
        }
    }

    // 2. `/v1/responses` with shared element-0 user context item.
    for sid in 0..SESSIONS {
        let body_t0 = serde_json::to_vec(&json!({
            "model": "dsv41",
            "instructions": "Be concise.",
            "input": [
                {"role": "user", "content": shared_repo_ctx},
                {"role": "assistant", "content": format!("Ready for responses session {sid:03} — {}.", "R".repeat(72))}
            ],
            "max_output_tokens": 32,
            "stream": true
        }))
        .unwrap();
        let _ = admit_responses_full_and_record(&serving, &serving.tokenizer, &body_t0, &stamp)
            .unwrap();
    }
    for sid in 0..SESSIONS {
        let body_t1 = serde_json::to_vec(&json!({
            "model": "dsv41",
            "instructions": "Be concise.",
            "input": [
                {"role": "user", "content": shared_repo_ctx},
                {"role": "assistant", "content": format!("Ready for responses session {sid:03} — {}.", "R".repeat(72))},
                {"role": "user", "content": format!("Proceed with responses task {sid:03}.")}
            ],
            "max_output_tokens": 32,
            "stream": true
        }))
        .unwrap();
        let RawResponsesAdmit::Admitted { input, plan, .. } = admit_responses_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            &body_t1,
            &stamp,
            false,
            true,
        ) else {
            panic!("responses session {sid} turn 1 must hit raw fast path");
        };
        if sid == 0 || sid == SESSIONS - 1 {
            let (_, o_in, o_plan) = responses_input_with(
                &oracle,
                &oracle.tokenizer,
                &parse_batch_json(&body_t1).unwrap(),
                &stamp,
            )
            .unwrap();
            assert_chat_inputs_equal(&input, &o_in);
            assert_responses_plans_equal(&plan, &o_plan);
        }
    }

    // 3. `/v1/messages` with shared element-0 user context message.
    for sid in 0..SESSIONS {
        let body_t0 = serde_json::to_vec(&json!({
            "model": "dsv41",
            "max_tokens": 32,
            "system": "Be concise.",
            "messages": [
                {"role": "user", "content": shared_repo_ctx},
                {"role": "assistant", "content": format!("Ready for messages session {sid:03} — {}.", "M".repeat(72))},
                {"role": "user", "content": format!("Start messages task {sid:03}.")}
            ]
        }))
        .unwrap();
        let _ =
            admit_messages_full_and_record(&serving, &serving.tokenizer, &body_t0, &stamp, false)
                .unwrap();
    }
    for sid in 0..SESSIONS {
        let body_t1 = serde_json::to_vec(&json!({
            "model": "dsv41",
            "max_tokens": 32,
            "system": "Be concise.",
            "messages": [
                {"role": "user", "content": shared_repo_ctx},
                {"role": "assistant", "content": format!("Ready for messages session {sid:03} — {}.", "M".repeat(72))},
                {"role": "user", "content": format!("Start messages task {sid:03}.")},
                {"role": "assistant", "content": format!("Ack {sid:03}.")},
                {"role": "user", "content": format!("Proceed with messages task {sid:03}.")}
            ]
        }))
        .unwrap();
        let RawMessagesAdmit::Admitted { input, .. } = admit_messages_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            &body_t1,
            &stamp,
            false,
            true,
            false,
        ) else {
            panic!("messages session {sid} turn 1 must hit raw fast path");
        };
        if sid == 0 || sid == SESSIONS - 1 {
            let (canon, _) =
                messages_plan_stamped(&parse_batch_json(&body_t1).unwrap(), &stamp, false).unwrap();
            let o_in = chat_input_with(&oracle, &oracle.tokenizer, &canon, "/v1/messages").unwrap();
            assert_chat_inputs_equal(&input, &o_in);
        }
    }

    // All three prefix tables partitioned the 16 shared-element-0 sessions into
    // 1 single post-element-0 anchor with max bucket length 1!
    let (chat_sum, resp_sum, msg_sum) = serving.raw_body_cache().anchor_bucket_summaries();
    assert_eq!(
        chat_sum,
        (1, 1),
        "chat shared-elem0 must partition into 1-entry buckets"
    );
    assert_eq!(
        resp_sum,
        (1, 1),
        "responses shared-elem0 must partition into 1-entry buckets"
    );
    assert_eq!(
        msg_sum,
        (1, 1),
        "messages shared-elem0 must partition into 1-entry buckets"
    );
}

#[test]
#[ignore = "PR3 DSV4.1 64-turn responses tool_call_id zero-clone + C256 shared-elem0 release benchmark"]
fn bench_dsv41_responses_64turn_tool_ids_and_shared_elem0_ab() {
    use std::time::Instant;

    let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 2.03\r\n");
    let tools = flat_responses_tools();
    let inst = "You are a DeepSeek V4.1 systems engineer.\n".repeat(120);

    // 1. 64-turn `/v1/responses` growing session with 128 cumulative tool_call_ids.
    {
        let serving = family_serving("dsv41");
        let mut items = vec![json!({"role": "user", "content": "Run 64-turn tool audit."})];
        let mut bodies = Vec::with_capacity(65);
        bodies.push(
            serde_json::to_vec(&json!({
                "model": "dsv41",
                "instructions": inst,
                "input": items,
                "tools": tools,
                "max_output_tokens": 64,
                "stream": true
            }))
            .unwrap(),
        );
        for t in 1..=64usize {
            for k in 0..2usize {
                let cid = format!("call_{t:03}_{k}");
                items.push(json!({
                    "type": "function_call",
                    "call_id": cid,
                    "name": "read_file",
                    "arguments": format!("{{\"path\":\"src/m_{t}_{k}.rs\"}}")
                }));
                items.push(json!({
                    "type": "function_call_output",
                    "call_id": cid,
                    "output": format!("fn m_{t}_{k}() {{}}")
                }));
            }
            bodies.push(
                serde_json::to_vec(&json!({
                    "model": "dsv41",
                    "instructions": inst,
                    "input": items,
                    "tools": tools,
                    "max_output_tokens": 64,
                    "stream": true
                }))
                .unwrap(),
            );
        }
        let _ = admit_responses_full_and_record(&serving, &serving.tokenizer, &bodies[0], &stamp)
            .unwrap();
        let t0 = Instant::now();
        let mut hits = 0usize;
        for body in &bodies[1..] {
            match admit_responses_raw_bytes(
                &serving,
                &serving.tokenizer,
                "",
                body,
                &stamp,
                false,
                true,
            ) {
                RawResponsesAdmit::Admitted { .. } => hits += 1,
                other => panic!(
                    "expected raw hit, got {}",
                    matches!(other, RawResponsesAdmit::Fallback)
                ),
            }
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / 64.0;
        assert_eq!(hits, 64);
        eprintln!("PR3_BENCH dsv41_responses_64turn_128toolids us_per_turn={us:.2} hits={hits}/64");
    }

    // 2. C256 shared-element-0 `/v1/responses` warm turn (4 KB shared element-0).
    {
        const SESSIONS: usize = 256;
        let serving = family_serving("dsv41");
        let shared_ctx = "pub fn shared_ctx_line(v: u64) -> u64 { v.rotate_left(7) }\n".repeat(80);
        let mut turn0 = Vec::with_capacity(SESSIONS);
        let mut turn1 = Vec::with_capacity(SESSIONS);
        let mut turn2 = Vec::with_capacity(SESSIONS);
        for sid in 0..SESSIONS {
            let a0 = format!(
                "Session {sid:04} initialized with repo context {}.",
                "R".repeat(72)
            );
            let u1 = format!("Session {sid:04} step 1.");
            let a1 = format!("Session {sid:04} step 1 done.");
            let u2 = format!("Session {sid:04} step 2.");
            turn0.push(
                serde_json::to_vec(&json!({
                    "model": "dsv41",
                    "instructions": inst,
                    "input": [
                        {"role": "user", "content": shared_ctx},
                        {"role": "assistant", "content": a0}
                    ],
                    "tools": tools,
                    "max_output_tokens": 64,
                    "stream": true
                }))
                .unwrap(),
            );
            turn1.push(
                serde_json::to_vec(&json!({
                    "model": "dsv41",
                    "instructions": inst,
                    "input": [
                        {"role": "user", "content": shared_ctx},
                        {"role": "assistant", "content": a0},
                        {"role": "user", "content": u1}
                    ],
                    "tools": tools,
                    "max_output_tokens": 64,
                    "stream": true
                }))
                .unwrap(),
            );
            turn2.push(
                serde_json::to_vec(&json!({
                    "model": "dsv41",
                    "instructions": inst,
                    "input": [
                        {"role": "user", "content": shared_ctx},
                        {"role": "assistant", "content": a0},
                        {"role": "user", "content": u1},
                        {"role": "assistant", "content": a1},
                        {"role": "user", "content": u2}
                    ],
                    "tools": tools,
                    "max_output_tokens": 64,
                    "stream": true
                }))
                .unwrap(),
            );
        }
        for b in &turn0 {
            let _ =
                admit_responses_full_and_record(&serving, &serving.tokenizer, b, &stamp).unwrap();
        }
        let t0 = Instant::now();
        let mut hits = 0usize;
        for b in turn1.iter().chain(turn2.iter()) {
            match admit_responses_raw_bytes(
                &serving,
                &serving.tokenizer,
                "",
                b,
                &stamp,
                false,
                true,
            ) {
                RawResponsesAdmit::Admitted { .. } => hits += 1,
                _ => panic!("expected warm hit on shared-elem0 responses session"),
            }
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / (SESSIONS * 2) as f64;
        let (_, resp_sum, _) = serving.raw_body_cache().anchor_bucket_summaries();
        assert_eq!(resp_sum, (1, 1));
        assert_eq!(hits, SESSIONS * 2);
        eprintln!(
            "PR3_BENCH dsv41_responses_c256_shared_elem0 us_per_turn={us:.2} \
             anchors={} max_bucket={}",
            resp_sum.0, resp_sum.1
        );
    }
}

#[test]
fn protocols_raw_cache_guards_exact_tool_bounds_and_packed_grammar() {
    let serving = family_serving("dsv41");
    let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.99\r\n");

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
    let packed_req =
        crate::grammar_serve::compile_speculative_grammar(&eng, json!({"type": "object"}))
            .expect("packed grammar");

    let big_inst =
        "You are a DeepSeek V4.1 systems engineer. Follow strict verification.\n".repeat(40);

    // 1. `record_responses_raw_body_from_full` and `record_messages_raw_body_from_full`
    //    must skip caching when `input.packed_grammar` is active (`input.grammar == None`).
    let resp_body = serde_json::to_vec(&json!({
        "model": "dsv41",
        "instructions": big_inst,
        "input": [{"role": "user", "content": "Hello."}],
        "max_output_tokens": 32
    }))
    .unwrap();
    let resp_val = parse_batch_json(&resp_body).unwrap();
    let mut parsed_resp = crate::serve::responses_input_with_raw(
        &serving,
        &serving.tokenizer,
        &resp_val,
        &stamp,
        true,
    )
    .expect("cold responses admit");
    parsed_resp.input.packed_grammar = Some(packed_req.deep_clone());
    super::record_responses_raw_body_from_full(
        serving.raw_body_cache(),
        &resp_body,
        &resp_val,
        &parsed_resp.chat,
        parsed_resp.hint.as_ref().expect("responses hint"),
        parsed_resp.cached_tools.clone(),
        &parsed_resp.input,
        parsed_resp.fast_ok,
        false,
    );
    assert_eq!(
        serving.raw_body_cache().protocol_stats(),
        (0, 0, 0),
        "record_responses_raw_body_from_full must skip packed_grammar inputs"
    );

    let msg_body = serde_json::to_vec(&json!({
        "model": "dsv41",
        "system": big_inst,
        "messages": [{"role": "user", "content": "Hello."}],
        "max_tokens": 32
    }))
    .unwrap();
    let msg_val = parse_batch_json(&msg_body).unwrap();
    let (canonical_msg, _plan) = messages_plan_stamped(&msg_val, &stamp, false).unwrap();
    let super::ChatInputRawOutcome::Admitted(mut msg_in, msg_hint) =
        crate::serve::chat_input_with_raw(
            &serving,
            &serving.tokenizer,
            &canonical_msg,
            "/v1/messages",
            None,
            true,
        )
        .unwrap()
    else {
        panic!("cold messages admit");
    };
    msg_in.packed_grammar = Some(packed_req);
    super::record_messages_raw_body_from_full(
        serving.raw_body_cache(),
        &msg_body,
        &canonical_msg,
        msg_hint.as_ref().expect("messages hint"),
        &msg_in,
        false,
        true,
        false,
    );
    assert_eq!(
        serving.raw_body_cache().protocol_stats(),
        (0, 0, 0),
        "record_messages_raw_body_from_full must skip packed_grammar inputs"
    );

    // 2. Seed Responses cache cleanly (using a fresh user turn so
    //    `PromptTokenCache` doesn't return `ExactTokenized` from step 1),
    //    then send a returning Responses body carrying new uncached tools
    //    with inverted exact decimal bounds.
    let resp_seed_body = serde_json::to_vec(&json!({
        "model": "dsv41",
        "instructions": big_inst,
        "input": [{"role": "user", "content": "Seed turn."}],
        "max_output_tokens": 32
    }))
    .unwrap();
    let _ = admit_responses_full_and_record(&serving, &serving.tokenizer, &resp_seed_body, &stamp)
        .expect("seed responses");
    assert_eq!(serving.raw_body_cache().protocol_stats(), (1, 0, 0));

    let bad_resp_tools = format!(
        "{{\"model\":\"dsv41\",\"instructions\":{},\"input\":[{{\"role\":\"user\",\"content\":\"Seed turn.\"}},{{\"role\":\"user\",\"content\":\"Use tool.\"}}],\"tools\":[{{\"type\":\"function\",\"name\":\"calc\",\"parameters\":{{\"type\":\"object\",\"properties\":{{\"x\":{{\"type\":\"number\",\"minimum\":1000000000000000000001,\"maximum\":1000000000000000000000}}}}}}}}],\"max_output_tokens\":32}}",
        serde_json::to_string(&big_inst).unwrap(),
    );
    match admit_responses_raw_bytes(
        &serving,
        &serving.tokenizer,
        "",
        bad_resp_tools.as_bytes(),
        &stamp,
        false,
        true,
    ) {
        RawResponsesAdmit::Admitted { .. } => {
            panic!("admit_responses_raw_bytes must never admit inverted exact decimal tool bounds")
        }
        RawResponsesAdmit::Rejected(err) => {
            assert_eq!(err.code, Some("unsupported_schema"));
        }
        RawResponsesAdmit::Fallback => {}
    }
    assert_eq!(
        serving.raw_body_cache().protocol_stats().1,
        0,
        "invalid tool schema must not be cached in responses_tools"
    );
}

#[test]
fn responses_raw_cache_preserves_valid_priority_and_rejects_invalid_priority() {
    let serving = family_serving("dsv41");
    let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.88\r\n");
    let big_inst = "You are a helpful systems assistant. ".repeat(40);

    let seed = serde_json::to_vec(&json!({
        "model": "dsv41",
        "instructions": big_inst,
        "input": [{"role": "user", "content": "Seed conversation."}],
        "max_output_tokens": 32
    }))
    .unwrap();
    let _ = admit_responses_full_and_record(&serving, &serving.tokenizer, &seed, &stamp)
        .expect("seed responses");

    // Returning turns with interactive & background priorities must hit the raw
    // cache AND preserve distinct priority fields without protocol-shell aliasing.
    for (prio_str, expected) in [
        ("interactive", crate::serve::RequestPriority::Interactive),
        ("background", crate::serve::RequestPriority::Background),
    ] {
        let body = serde_json::to_vec(&json!({
            "model": "dsv41",
            "instructions": big_inst,
            "input": [
                {"role": "user", "content": "Seed conversation."},
                {"role": "user", "content": "Next turn."}
            ],
            "priority": prio_str,
            "max_output_tokens": 32
        }))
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
            RawResponsesAdmit::Admitted { req, .. } => {
                assert_eq!(
                    crate::serve::priority_from_req(&req),
                    expected,
                    "raw-cache hit must preserve priority={prio_str}"
                );
            }
            RawResponsesAdmit::Fallback => {
                panic!("expected raw-cache Admitted for priority={prio_str}, got Fallback")
            }
            RawResponsesAdmit::Rejected(err) => {
                panic!("expected raw-cache Admitted for priority={prio_str}, got Rejected({err:?})")
            }
        }
    }

    // Invalid priority values must fail closed to Fallback (never silently admit).
    for bad in [json!("ultra"), json!(42)] {
        let body = serde_json::to_vec(&json!({
            "model": "dsv41",
            "instructions": big_inst,
            "input": [
                {"role": "user", "content": "Seed conversation."},
                {"role": "user", "content": "Next turn."}
            ],
            "priority": bad,
            "max_output_tokens": 32
        }))
        .unwrap();
        assert!(
            matches!(
                admit_responses_raw_bytes(
                    &serving,
                    &serving.tokenizer,
                    "",
                    &body,
                    &stamp,
                    false,
                    true,
                ),
                RawResponsesAdmit::Fallback
            ),
            "invalid priority {bad} must fail closed to Fallback on raw-cache path"
        );
    }
}
