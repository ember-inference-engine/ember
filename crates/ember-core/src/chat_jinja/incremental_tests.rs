//! Exhaustive byte-for-byte parity tests for [`super::incremental::IncrementalPlan`].

use std::sync::Arc;

use serde_json::{json, Value as Json};

use crate::chat::{Message, RenderOptions, ToolCallMessage};
use crate::chat_jinja::raw_cache::JinjaRawLookup;
use crate::chat_jinja::{render_chat_template, JinjaChatTemplate, MAX_RENDER_OUTPUT_BYTES};

const QWEN38: &str = include_str!("../../tests/chat_templates/qwen38.jinja");
const GLM53: &str = include_str!("../../tests/chat_templates/glm53.jinja");
const GEMMA4_12B: &str =
    include_str!("../../../../fixtures/chat-templates/gemma4-canonical-12b-26b.jinja");
const GEMMA4_E2B: &str =
    include_str!("../../../../fixtures/chat-templates/gemma4-canonical-e2b.jinja");

fn coding_tools() -> Vec<Json> {
    (0..12)
        .map(|i| {
            json!({
                "type": "function",
                "function": {
                    "name": format!("tool_{i:02}"),
                    "description": format!("Perform coding operation {i} — café <b> & 'x'"),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Target path"},
                            "line": {"type": "integer"},
                            "dry_run": {"type": "boolean"}
                        },
                        "required": ["path"]
                    }
                }
            })
        })
        .collect()
}

fn oracle_render(
    source: &str,
    messages: &[Message],
    tools: Option<&[Json]>,
    opts: &RenderOptions,
) -> String {
    // Compile a fresh template with no prior cache and verify against direct
    // unmodified `"chat"` template evaluation.
    let tpl = JinjaChatTemplate::compile(source).unwrap();
    let mut no_inc = tpl;
    no_inc.incremental = None;
    no_inc.render(messages, tools, opts).unwrap()
}

#[test]
fn both_shipped_templates_install_incremental_plan_and_hit_resume() {
    let tools = coding_tools();
    for (label, source) in [("qwen38", QWEN38), ("glm53", GLM53)] {
        let tpl = JinjaChatTemplate::compile(source).unwrap();
        let plan = tpl
            .incremental
            .as_ref()
            .unwrap_or_else(|| panic!("{label}: expected IncrementalPlan::analyze + install"));
        assert!(
            plan.has_short_circuit_guard(),
            "{label}: expected short-circuit guard detection"
        );
        let opts = RenderOptions::default();

        // Turn 1 (cold tracked render)
        let mut msgs = vec![
            Message::system("You are a careful systems engineer."),
            Message::user("Inspect crates/ember-core and fix the bug."),
        ];
        let got1 = tpl.render(&msgs, Some(&tools), &opts).unwrap();
        let want1 = oracle_render(source, &msgs, Some(&tools), &opts);
        assert_eq!(got1, want1, "{label}: Turn 1 mismatch");
        assert_eq!(tpl.incremental.as_ref().unwrap().resume_hits(), 0);

        // Turn 2: append assistant tool call + tool response -> MUST hit resume!
        let mut call = Message::assistant("Reading file.");
        call.reasoning = Some("Let's inspect the module first.".into());
        call.tool_calls = vec![ToolCallMessage {
            id: Some("call_1".into()),
            name: "tool_00".into(),
            arguments: json!({"path": "src/lib.rs", "line": 42, "dry_run": false}),
        }];
        let mut resp = Message::user("fn main() {}\n");
        resp.role = "tool".into();
        resp.tool_call_id = Some("call_1".into());
        msgs.push(call);
        msgs.push(resp);

        let got2 = tpl.render(&msgs, Some(&tools), &opts).unwrap();
        let want2 = oracle_render(source, &msgs, Some(&tools), &opts);
        assert_eq!(got2, want2, "{label}: Turn 2 mismatch");
        assert_eq!(
            tpl.incremental.as_ref().unwrap().resume_hits(),
            1,
            "{label}: Turn 2 did not take incremental resume path"
        );

        // Turn 3: append new user turn -> MUST ALSO hit resume!
        let mut reply = Message::assistant("Found the root cause.");
        reply.reasoning = Some("Line 42 drops the prefix.".into());
        msgs.push(reply);
        msgs.push(Message::user("Apply the fix and run tests."));

        let got3 = tpl.render(&msgs, Some(&tools), &opts).unwrap();
        let want3 = oracle_render(source, &msgs, Some(&tools), &opts);
        assert_eq!(got3, want3, "{label}: Turn 3 mismatch");
        assert_eq!(
            tpl.incremental.as_ref().unwrap().resume_hits(),
            2,
            "{label}: Turn 3 did not take incremental resume path"
        );
    }
}

#[test]
fn multiturn_200_step_session_with_tools_thinking_and_raw_prefix_matches_oracle() {
    let tools = coding_tools();
    for (label, source) in [("qwen38", QWEN38), ("glm53", GLM53)] {
        for preserve_thinking in [None, Some(true), Some(false)] {
            for enable_thinking in [None, Some(false)] {
                let opts = RenderOptions {
                    add_generation_prompt: true,
                    enable_thinking,
                    preserve_thinking,
                    reasoning_effort: Some(if label == "qwen38" { "low" } else { "high" }.into()),
                    ..RenderOptions::default()
                };
                let tpl = JinjaChatTemplate::compile(source).unwrap();
                let mut msgs = vec![
                    Message::system("Follow instructions precisely."),
                    Message::user("Start multi-turn session."),
                ];
                let got = tpl.render(&msgs, Some(&tools), &opts).unwrap();
                assert_eq!(got, oracle_render(source, &msgs, Some(&tools), &opts));

                let mut expected_hits = 0usize;
                for turn in 1..=32usize {
                    if turn % 7 == 0 {
                        // Multi-tool parallel call + out-of-order tool responses
                        // appended incrementally across two separate turns!
                        let mut call = Message::assistant("");
                        call.reasoning = Some(format!("Parallel step {turn}"));
                        call.tool_calls = vec![
                            ToolCallMessage {
                                id: Some(format!("c_{turn}_a")),
                                name: "tool_01".into(),
                                arguments: json!({"path": "a.rs", "line": turn}),
                            },
                            ToolCallMessage {
                                id: Some(format!("c_{turn}_b")),
                                name: "tool_02".into(),
                                arguments: json!({"path": "b.rs", "line": turn + 1}),
                            },
                        ];
                        let mut r_b = Message::user(format!("output b {turn}"));
                        r_b.role = "tool".into();
                        r_b.tool_call_id = Some(format!("c_{turn}_b"));
                        msgs.push(call);
                        msgs.push(r_b);

                        let got = tpl.render(&msgs, Some(&tools), &opts).unwrap();
                        expected_hits += 1;
                        assert_eq!(
                            got,
                            oracle_render(source, &msgs, Some(&tools), &opts),
                            "{label} preserve={preserve_thinking:?} enable={enable_thinking:?} turn={turn} partial tool block"
                        );

                        // Append second tool response extending the open trailing tool run!
                        let mut r_a = Message::user(format!("output a {turn}"));
                        r_a.role = "tool".into();
                        r_a.tool_call_id = Some(format!("c_{turn}_a"));
                        msgs.push(r_a);

                        let got = tpl.render(&msgs, Some(&tools), &opts).unwrap();
                        expected_hits += 1;
                        assert_eq!(
                            got,
                            oracle_render(source, &msgs, Some(&tools), &opts),
                            "{label} preserve={preserve_thinking:?} enable={enable_thinking:?} turn={turn} extended tool block"
                        );
                    } else if turn % 5 == 0 {
                        // Assistant reply + new real user query (advances last_query/user_index!)
                        let mut reply = Message::assistant(format!("Completed phase {turn}."));
                        reply.reasoning = Some(format!("Reasoning for phase {turn}."));
                        msgs.push(reply);
                        msgs.push(Message::user(format!("Proceed to phase {}.", turn + 1)));

                        let got = tpl.render(&msgs, Some(&tools), &opts).unwrap();
                        expected_hits += 1;
                        assert_eq!(
                            got,
                            oracle_render(source, &msgs, Some(&tools), &opts),
                            "{label} preserve={preserve_thinking:?} enable={enable_thinking:?} turn={turn} user turn"
                        );
                    } else if turn % 9 == 0 {
                        // User message shaped like `<tool_response>...</tool_response>`
                        // (tests Qwen's exact reverse pre-scan predicate!)
                        msgs.push(Message::assistant("Ack."));
                        msgs.push(Message::user("<tool_response>inline</tool_response>"));

                        let got = tpl.render(&msgs, Some(&tools), &opts).unwrap();
                        expected_hits += 1;
                        assert_eq!(
                            got,
                            oracle_render(source, &msgs, Some(&tools), &opts),
                            "{label} preserve={preserve_thinking:?} enable={enable_thinking:?} turn={turn} pseudo tool_response"
                        );
                    } else {
                        // Standard single tool call + response (most frequent coding-agent turn)
                        let mut call = Message::assistant(format!("Checking {turn}."));
                        call.reasoning = Some(format!("Think {turn}."));
                        call.tool_calls = vec![ToolCallMessage {
                            id: Some(format!("c_{turn}")),
                            name: format!("tool_{:02}", turn % 12),
                            arguments: json!({"path": format!("file_{turn}.rs"), "line": turn}),
                        }];
                        let mut resp = Message::user(format!("result {turn}\n"));
                        resp.role = "tool".into();
                        resp.tool_call_id = Some(format!("c_{turn}"));
                        msgs.push(call);
                        msgs.push(resp);

                        let got = tpl.render(&msgs, Some(&tools), &opts).unwrap();
                        expected_hits += 1;
                        assert_eq!(
                            got,
                            oracle_render(source, &msgs, Some(&tools), &opts),
                            "{label} preserve={preserve_thinking:?} enable={enable_thinking:?} turn={turn}"
                        );
                    }
                }
                assert_eq!(
                    tpl.incremental.as_ref().unwrap().resume_hits(),
                    expected_hits,
                    "{label}: expected every continuation turn to hit incremental resume"
                );
            }
        }
    }
}

#[test]
fn raw_prefix_continuation_uses_incremental_resume_and_handles_changes() {
    let tools = coding_tools();
    let opts = RenderOptions::default();
    let cache_id = 42u64;

    for (label, source) in [("qwen38", QWEN38), ("glm53", GLM53)] {
        let tpl = JinjaChatTemplate::compile(source).unwrap();
        let raw1 = vec![
            json!({"role": "system", "content": "Be brief."}),
            json!({"role": "user", "content": "Check status."}),
        ];
        let msgs1 = vec![Message::system("Be brief."), Message::user("Check status.")];
        let (r1, h1) = tpl
            .render_with_raw_args(&msgs1, Some(vec![vec![], vec![]]), Some(&tools), &opts)
            .unwrap();
        assert_eq!(r1, oracle_render(source, &msgs1, Some(&tools), &opts));
        h1.unwrap()
            .attach_tokenized(cache_id, Arc::new(vec![1, 2, 3]), 3);

        let mut raw2 = raw1.clone();
        raw2.push(json!({
            "role": "assistant",
            "content": "Checking.",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "tool_00", "arguments": "{\"path\":\"x.rs\"}"}
            }]
        }));
        raw2.push(json!({"role": "tool", "tool_call_id": "call_1", "content": "ok"}));

        let hit = match tpl.lookup_raw(&raw2, Some(&tools), &opts, cache_id) {
            JinjaRawLookup::Prefix(hit) => hit,
            _ => panic!("{label}: expected raw Prefix hit"),
        };
        assert_eq!(hit.prefix_len(), 2);

        let mut call = Message::assistant("Checking.");
        call.tool_calls = vec![ToolCallMessage {
            id: Some("call_1".into()),
            name: "tool_00".into(),
            arguments: json!({"path": "x.rs"}),
        }];
        let mut resp = Message::user("ok");
        resp.role = "tool".into();
        resp.tool_call_id = Some("call_1".into());
        let suffix = vec![call, resp];
        let suffix_raw = vec![vec![Some("{\"path\":\"x.rs\"}".into())], vec![]];

        let (r2, _) = tpl
            .render_with_raw_prefix(&hit, &suffix, suffix_raw, Some(&tools), &opts)
            .unwrap();
        let mut full2 = msgs1.clone();
        full2.extend(suffix.clone());
        assert_eq!(r2, oracle_render(source, &full2, Some(&tools), &opts));
        assert_eq!(
            tpl.incremental.as_ref().unwrap().resume_hits(),
            1,
            "{label}: raw prefix render must hit incremental resume"
        );

        // Changing tools must NOT reuse the cached preamble!
        let alt_tools = vec![json!({
            "type": "function",
            "function": {"name": "brand_new_tool", "parameters": {"type": "object"}}
        })];
        let r2_alt = tpl.render(&full2, Some(&alt_tools), &opts).unwrap();
        assert_eq!(
            r2_alt,
            oracle_render(source, &full2, Some(&alt_tools), &opts)
        );
        assert_eq!(
            tpl.incremental.as_ref().unwrap().resume_hits(),
            1,
            "{label}: changed tools must not reuse old preamble"
        );

        // Changing RenderOptions must NOT reuse the cached preamble!
        let alt_opts = RenderOptions {
            enable_thinking: Some(false),
            ..opts.clone()
        };
        let r2_opt = tpl.render(&full2, Some(&tools), &alt_opts).unwrap();
        assert_eq!(
            r2_opt,
            oracle_render(source, &full2, Some(&tools), &alt_opts)
        );
        assert_eq!(
            tpl.incremental.as_ref().unwrap().resume_hits(),
            1,
            "{label}: changed opts must not reuse old preamble"
        );
    }
}

#[test]
fn errors_and_resource_bounds_remain_exact_on_continuation() {
    let opts = RenderOptions::default();

    // Mid-conversation system message and unknown role on Qwen 3.8
    let qwen = JinjaChatTemplate::compile(QWEN38).unwrap();
    let base = vec![Message::system("sys"), Message::user("hello")];
    let _ = qwen.render(&base, None, &opts).unwrap();

    let mut bad_sys = base.clone();
    bad_sys.push(Message::system("second system"));
    let got_err = qwen.render(&bad_sys, None, &opts).unwrap_err().to_string();
    let want_err = render_chat_template(QWEN38, &bad_sys, None, &opts)
        .unwrap_err()
        .to_string();
    assert_eq!(got_err, want_err);

    let mut bad_role = base.clone();
    let mut dev = Message::user("x");
    dev.role = "developer".into();
    bad_role.push(dev);
    let got_err = qwen.render(&bad_role, None, &opts).unwrap_err().to_string();
    let want_err = render_chat_template(QWEN38, &bad_role, None, &opts)
        .unwrap_err()
        .to_string();
    assert_eq!(got_err, want_err);

    // Output limit boundary on continuation
    let plain_src = "{% for m in messages %}{{ m.content }}{% endfor %}";
    let plain_tpl = JinjaChatTemplate::compile(plain_src).unwrap();
    assert!(plain_tpl.incremental.is_some());
    let m1 = vec![Message::user("a".repeat(1024))];
    let _ = plain_tpl.render(&m1, None, &opts).unwrap();
    let m2 = vec![
        Message::user("a".repeat(1024)),
        Message::user("b".repeat(MAX_RENDER_OUTPUT_BYTES)),
    ];
    let err = plain_tpl
        .render(&m2, None, &opts)
        .expect_err("over-limit continuation must refuse")
        .to_string();
    assert!(err.contains("limit"), "{err}");
}

#[test]
fn custom_templates_whitespace_outer_ns_and_fail_closed_cases() {
    let opts = RenderOptions::default();

    // 1. Whitespace-sensitive templates (`trim_blocks` + `lstrip_blocks`, no `-` trim)
    let ws_templates = [
        "{% for m in messages %}\n    {% set tag = m.role %}\n[{{ tag }}]={{ m.content }}\n{% endfor %}\n{% if add_generation_prompt %}END{% endif %}",
        "{%- for m in messages -%}  {{ m.role }}:{{ m.content }}|{%- endfor -%}  TAIL",
        "HEAD\n{% for m in messages %}  {{ m.content }}\r\n{% endfor %}  {% if add_generation_prompt %}GO{% endif %}",
    ];
    for (idx, src) in ws_templates.iter().enumerate() {
        let tpl = JinjaChatTemplate::compile(src).unwrap();
        assert!(
            tpl.incremental.is_some(),
            "ws template {idx} should analyze"
        );
        let mut msgs = vec![Message::user("first"), Message::assistant("second")];
        assert_eq!(
            tpl.render(&msgs, None, &opts).unwrap(),
            oracle_render(src, &msgs, None, &opts),
            "ws template {idx} turn 1"
        );
        msgs.push(Message::user("third"));
        assert_eq!(
            tpl.render(&msgs, None, &opts).unwrap(),
            oracle_render(src, &msgs, None, &opts),
            "ws template {idx} turn 2"
        );
        assert_eq!(tpl.incremental.as_ref().unwrap().resume_hits(), 1);
    }

    // 2. Scalar outer namespace mutated inside loop -> resumes incrementally with per-iter state!
    let mut_ns_src = "{%- set acc = namespace(n=0) -%}{%- for m in messages -%}{%- set acc.n = acc.n + 1 -%}{{ acc.n }}:{{ m.content }};{%- endfor -%}";
    let mut_tpl = JinjaChatTemplate::compile(mut_ns_src).unwrap();
    let mut msgs = vec![Message::user("a"), Message::user("b")];
    assert_eq!(
        mut_tpl.render(&msgs, None, &opts).unwrap(),
        oracle_render(mut_ns_src, &msgs, None, &opts)
    );
    msgs.push(Message::user("c"));
    assert_eq!(
        mut_tpl.render(&msgs, None, &opts).unwrap(),
        oracle_render(mut_ns_src, &msgs, None, &opts)
    );
    assert_eq!(
        mut_tpl.incremental.as_ref().map_or(0, |p| p.resume_hits()),
        1,
        "scalar outer namespace mutation should resume via per-iter snapshots"
    );

    // 2b. Non-scalar outer namespace mutation (list) -> fails closed, stays byte-exact!
    let list_ns_src = "{%- set acc = namespace(items=[]) -%}{%- for m in messages -%}{%- set acc.items = acc.items + [m.content] -%}{{ acc.items|length }}:{{ m.content }};{%- endfor -%}";
    let list_tpl = JinjaChatTemplate::compile(list_ns_src).unwrap();
    let mut list_msgs = vec![Message::user("a"), Message::user("b")];
    assert_eq!(
        list_tpl.render(&list_msgs, None, &opts).unwrap(),
        oracle_render(list_ns_src, &list_msgs, None, &opts)
    );
    list_msgs.push(Message::user("c"));
    assert_eq!(
        list_tpl.render(&list_msgs, None, &opts).unwrap(),
        oracle_render(list_ns_src, &list_msgs, None, &opts)
    );
    assert_eq!(
        list_tpl.incremental.as_ref().map_or(0, |p| p.resume_hits()),
        0,
        "non-scalar outer namespace mutation must fail closed"
    );

    // 3. Outer namespace unchanged on Turn 1, mutated on Turn 2 -> stays exact across all turns!
    let late_mut_src = "{%- set acc = namespace(n=0) -%}{%- for m in messages -%}{%- if m.content == 'bump' -%}{%- set acc.n = acc.n + 1 -%}{%- endif -%}{{ acc.n }}:{{ m.content }};{%- endfor -%}";
    let late_tpl = JinjaChatTemplate::compile(late_mut_src).unwrap();
    let mut msgs = vec![Message::user("a")];
    assert_eq!(late_tpl.render(&msgs, None, &opts).unwrap(), "0:a;");
    msgs.push(Message::user("bump"));
    assert_eq!(late_tpl.render(&msgs, None, &opts).unwrap(), "0:a;1:bump;");
    msgs.push(Message::user("after"));
    assert_eq!(
        late_tpl.render(&msgs, None, &opts).unwrap(),
        "0:a;1:bump;1:after;"
    );

    // 4. Unsupported constructs MUST fail closed at compile analysis (`incremental.is_none()`)
    let rejected = [
        "{% for m in messages %}{{ loop.revindex }}:{{ m.content }}{% endfor %}",
        "{% for m in messages %}{{ loop.length }}:{{ m.content }}{% endfor %}",
        "{{ messages[-1].content }}{% for m in messages %}{{ m.content }}{% endfor %}",
        "{% for m in messages %}{% if not loop.last %}{{ messages[loop.index0 + 1].content }}{% endif %}{% endfor %}",
        "{% for m in messages %}{% if m.content == 'x' %}{% break %}{% endif %}{{ m.content }}{% endfor %}",
        "{% set __ember_x = 1 %}{% for m in messages %}{{ m.content }}{% endfor %}",
        // Aliased sequence with unsupported slice offset or read in preamble
        "{% set lm = messages %}{% if lm %}{% set lm = messages[2:] %}{% endif %}{% for m in lm %}{{ m.content }}{% endfor %}",
        "{% set lm = messages %}{{ lm|length }}{% for m in lm %}{{ m.content }}{% endfor %}",
        "{% set lm = messages %}{% for m in lm %}{% set lm = [] %}{{ m.content }}{% endfor %}",
        // Shadowing outer namespace inside main loop
        "{% set ns = namespace(x=0) %}{% for m in messages %}{% set ns = namespace(x=1) %}{{ m.content }}{% endfor %}",
        // Forward-scan loop with non-empty stopped branch
        "{% for m in messages %}{% set s = namespace(stop=false) %}{% for k in range(loop.index0 + 1, messages|length) %}{% if s.stop %}X{% elif messages[k]['role'] != 'tool' %}{% set s.stop = true %}{% else %}{{ messages[k].content }}{% endif %}{% endfor %}{% endfor %}",
        // Forward-scan loop resetting stop flag in else branch
        "{% for m in messages %}{% set s = namespace(stop=false) %}{% for k in range(loop.index0 + 1, messages|length) %}{% if s.stop %}{% elif messages[k]['role'] != 'tool' %}{% set s.stop = true %}{% else %}{% set s.stop = false %}{{ messages[k].content }}{% endif %}{% endfor %}{% endfor %}",
        // Form B forward-scan missing unconditional stop-flag transition
        "{% for m in messages %}{% set s = namespace(found=false) %}{% for k in range(loop.index0 + 1, messages|length) %}{% if not s.found %}{% if messages[k]['role'] != 'tool' %}{% if messages[k].content %}{% set s.found = true %}{% endif %}{% endif %}{% endif %}{% endfor %}{% endfor %}",
        // Conflicting stop roles across two forward-scan loops
        "{% for m in messages %}{% set a = namespace(f=false) %}{% for k in range(loop.index0 + 1, messages|length) %}{% if not a.f %}{% if messages[k]['role'] != 'tool' %}{% set a.f = true %}{% endif %}{% endif %}{% endfor %}{% set b = namespace(f=false) %}{% for j in range(loop.index0 + 1, messages|length) %}{% if not b.f %}{% if messages[j]['role'] != 'user' %}{% set b.f = true %}{% endif %}{% endif %}{% endfor %}{% endfor %}",
        // Indexed prescan reading out-of-index element
        "{% set p = namespace(last=-1) %}{% for i in range(messages|length) %}{% if messages[i + 1] %}{% set p.last = i %}{% endif %}{% endfor %}{% for m in messages %}{{ m.content }}{% endfor %}",
        // Epilogue reassigning exported preamble scalar
        "{% set flag = true %}{% for m in messages %}{% if flag %}{{ m.content }}{% endif %}{% endfor %}{% set flag = false %}",
    ];
    for (idx, src) in rejected.iter().enumerate() {
        let tpl = JinjaChatTemplate::compile(src).unwrap();
        assert!(
            tpl.incremental.is_none(),
            "rejected template {idx} must fail closed: {src}"
        );
        let msgs = vec![Message::user("hello"), Message::user("world")];
        assert_eq!(
            tpl.render(&msgs, None, &opts).unwrap(),
            oracle_render(src, &msgs, None, &opts),
            "rejected template {idx} output mismatch"
        );
    }
}

#[test]
fn concurrent_incremental_continuations_stay_isolated_and_exact() {
    let tools = coding_tools();
    let opts = RenderOptions::default();
    for (label, source) in [("qwen38", QWEN38), ("glm53", GLM53)] {
        let shared = Arc::new(JinjaChatTemplate::compile(source).unwrap());
        let handles: Vec<_> = (0..6)
            .map(|tid| {
                let tpl = Arc::clone(&shared);
                let tools = tools.clone();
                let opts = opts.clone();
                std::thread::spawn(move || {
                    let mut msgs = vec![
                        Message::system(format!("Thread {tid} system")),
                        Message::user(format!("Thread {tid} start")),
                    ];
                    for step in 0..10usize {
                        let got = tpl.render(&msgs, Some(&tools), &opts).unwrap();
                        let want = oracle_render(source, &msgs, Some(&tools), &opts);
                        assert_eq!(got, want, "{label} tid={tid} step={step}");
                        let mut call = Message::assistant(format!("t{tid} s{step}"));
                        call.tool_calls = vec![ToolCallMessage {
                            id: Some(format!("id_{tid}_{step}")),
                            name: "tool_00".into(),
                            arguments: json!({"path": format!("f_{tid}_{step}.rs")}),
                        }];
                        let mut resp = Message::user(format!("res_{tid}_{step}"));
                        resp.role = "tool".into();
                        resp.tool_call_id = Some(format!("id_{tid}_{step}"));
                        msgs.push(call);
                        msgs.push(resp);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        assert!(
            shared.incremental.as_ref().unwrap().resume_hits() >= 30,
            "{label}: expected concurrent resume hits"
        );
    }
}

#[test]
fn gemma4_canonical_templates_install_incremental_plan_and_match_oracle_exhaustively() {
    let tools = coding_tools();
    for (label, source) in [("gemma4_12b", GEMMA4_12B), ("gemma4_e2b", GEMMA4_E2B)] {
        let compiled = JinjaChatTemplate::compile(source).unwrap();
        assert!(
            compiled.incremental.is_some(),
            "{label}: expected IncrementalPlan::analyze + install"
        );

        // Cover leading system (seq_offset=1), leading developer (seq_offset=1),
        // no leading system (seq_offset=0), and system-only Turn 1 (prefix_loop_len=0).
        for lead_kind in ["system", "developer", "none", "system_only_turn1"] {
            for enable_thinking in [None, Some(true), Some(false)] {
                for preserve_thinking in [None, Some(true), Some(false)] {
                    for add_generation_prompt in [true, false] {
                        let opts = RenderOptions {
                            add_generation_prompt,
                            enable_thinking,
                            preserve_thinking,
                            ..RenderOptions::default()
                        };
                        let tpl = JinjaChatTemplate::compile(source).unwrap();
                        let mut msgs: Vec<Message> = match lead_kind {
                            "system" => vec![
                                Message::system("You are a careful systems engineer."),
                                Message::user("Start task."),
                            ],
                            "developer" => {
                                let mut dev = Message::user("Follow tool policy strictly.");
                                dev.role = "developer".into();
                                vec![dev, Message::user("Start task.")]
                            }
                            "none" => vec![Message::user("Start task without system prompt.")],
                            "system_only_turn1" => {
                                vec![Message::system("System only on turn 1.")]
                            }
                            _ => unreachable!(),
                        };

                        let got0 = tpl.render(&msgs, Some(&tools), &opts).unwrap();
                        let want0 = oracle_render(source, &msgs, Some(&tools), &opts);
                        assert_eq!(
                            got0, want0,
                            "{label} lead={lead_kind} think={enable_thinking:?} preserve={preserve_thinking:?} gen={add_generation_prompt} turn 0"
                        );

                        let mut expected_hits = 0usize;
                        if lead_kind == "system_only_turn1" {
                            msgs.push(Message::user("First user turn after system-only cache."));
                            let got = tpl.render(&msgs, Some(&tools), &opts).unwrap();
                            expected_hits += 1;
                            assert_eq!(
                                got,
                                oracle_render(source, &msgs, Some(&tools), &opts),
                                "{label} system_only_turn1 -> user"
                            );
                        }

                        // Step 1: assistant tool call (open tool_call without response yet)
                        let mut call1 = Message::assistant("");
                        call1.reasoning = Some("Inspect workspace first.".into());
                        call1.tool_calls = vec![ToolCallMessage {
                            id: Some("g_call_1".into()),
                            name: "tool_00".into(),
                            arguments: json!({"path": "src/main.rs", "line": 10, "dry_run": true}),
                        }];
                        msgs.push(call1);
                        let got = tpl.render(&msgs, Some(&tools), &opts).unwrap();
                        expected_hits += 1;
                        assert_eq!(
                            got,
                            oracle_render(source, &msgs, Some(&tools), &opts),
                            "{label} lead={lead_kind} think={enable_thinking:?} preserve={preserve_thinking:?} gen={add_generation_prompt} step 1 open tool_call"
                        );

                        // Step 2: tool response arrives (closes tool_call -> tool_response)
                        let mut tr1 = Message::user("fn main() { println!(\"ok\"); }");
                        tr1.role = "tool".into();
                        tr1.tool_call_id = Some("g_call_1".into());
                        msgs.push(tr1);
                        let got = tpl.render(&msgs, Some(&tools), &opts).unwrap();
                        expected_hits += 1;
                        assert_eq!(
                            got,
                            oracle_render(source, &msgs, Some(&tools), &opts),
                            "{label} lead={lead_kind} think={enable_thinking:?} preserve={preserve_thinking:?} gen={add_generation_prompt} step 2 tool_response"
                        );

                        // Step 3: assistant continuation after tool response (same model turn!)
                        // plus parallel tool calls
                        let mut call2 = Message::assistant("Running two checks.");
                        call2.reasoning = Some("Check both files in parallel.".into());
                        call2.tool_calls = vec![
                            ToolCallMessage {
                                id: Some("g_call_2a".into()),
                                name: "tool_01".into(),
                                arguments: json!({"path": "a.rs", "line": 1}),
                            },
                            ToolCallMessage {
                                id: Some("g_call_2b".into()),
                                name: "tool_02".into(),
                                arguments: json!({"path": "b.rs", "line": 2}),
                            },
                        ];
                        msgs.push(call2);
                        let got = tpl.render(&msgs, Some(&tools), &opts).unwrap();
                        expected_hits += 1;
                        assert_eq!(
                            got,
                            oracle_render(source, &msgs, Some(&tools), &opts),
                            "{label} lead={lead_kind} think={enable_thinking:?} preserve={preserve_thinking:?} gen={add_generation_prompt} step 3 continued model parallel tool_calls"
                        );

                        // Step 4: first of two parallel tool responses
                        let mut tr2a = Message::user("ok a");
                        tr2a.role = "tool".into();
                        tr2a.tool_call_id = Some("g_call_2a".into());
                        msgs.push(tr2a);
                        let got = tpl.render(&msgs, Some(&tools), &opts).unwrap();
                        expected_hits += 1;
                        assert_eq!(
                            got,
                            oracle_render(source, &msgs, Some(&tools), &opts),
                            "{label} lead={lead_kind} step 4 partial parallel tool response"
                        );

                        // Step 5: second parallel tool response extends the trailing tool run
                        let mut tr2b = Message::user("ok b");
                        tr2b.role = "tool".into();
                        tr2b.tool_call_id = Some("g_call_2b".into());
                        msgs.push(tr2b);
                        let got = tpl.render(&msgs, Some(&tools), &opts).unwrap();
                        expected_hits += 1;
                        assert_eq!(
                            got,
                            oracle_render(source, &msgs, Some(&tools), &opts),
                            "{label} lead={lead_kind} step 5 extended parallel tool response"
                        );

                        // Step 6: final assistant answer (continues same model turn) + new user turn
                        // (advances `last_user_idx` prescan!)
                        let mut ans = Message::assistant("Both files look clean.");
                        ans.reasoning = Some("Summarize both tool outputs.".into());
                        msgs.push(ans);
                        msgs.push(Message::user("Now run the next phase."));
                        let got = tpl.render(&msgs, Some(&tools), &opts).unwrap();
                        expected_hits += 1;
                        assert_eq!(
                            got,
                            oracle_render(source, &msgs, Some(&tools), &opts),
                            "{label} lead={lead_kind} think={enable_thinking:?} preserve={preserve_thinking:?} gen={add_generation_prompt} step 6 user turn advances prescan"
                        );

                        assert_eq!(
                            tpl.incremental.as_ref().unwrap().resume_hits(),
                            expected_hits,
                            "{label} lead={lead_kind}: expected every continuation to hit resume"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn gemma4_raw_prefix_and_concurrent_sessions_hit_resume_and_match_oracle() {
    let tools = coding_tools();
    let opts = RenderOptions {
        add_generation_prompt: true,
        enable_thinking: Some(true),
        preserve_thinking: Some(false),
        ..RenderOptions::default()
    };
    let cache_id = 77u64;

    for (label, source) in [("gemma4_12b", GEMMA4_12B), ("gemma4_e2b", GEMMA4_E2B)] {
        let tpl = Arc::new(JinjaChatTemplate::compile(source).unwrap());
        let raw1 = vec![
            json!({"role": "system", "content": "Be brief."}),
            json!({"role": "user", "content": "Check status."}),
        ];
        let msgs1 = vec![Message::system("Be brief."), Message::user("Check status.")];
        let (r1, h1) = tpl
            .render_with_raw_args(&msgs1, Some(vec![vec![], vec![]]), Some(&tools), &opts)
            .unwrap();
        assert_eq!(r1, oracle_render(source, &msgs1, Some(&tools), &opts));
        h1.unwrap()
            .attach_tokenized(cache_id, Arc::new(vec![10, 20, 30]), 30);

        let mut raw2 = raw1.clone();
        raw2.push(json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_g1",
                "type": "function",
                "function": {"name": "tool_00", "arguments": "{\"path\":\"g.rs\"}"}
            }]
        }));
        raw2.push(json!({"role": "tool", "tool_call_id": "call_g1", "content": "clean"}));

        let hit = match tpl.lookup_raw(&raw2, Some(&tools), &opts, cache_id) {
            JinjaRawLookup::Prefix(hit) => hit,
            _ => panic!("{label}: expected raw Prefix hit"),
        };
        assert_eq!(hit.prefix_len(), 2);

        let mut call = Message::assistant("");
        call.tool_calls = vec![ToolCallMessage {
            id: Some("call_g1".into()),
            name: "tool_00".into(),
            arguments: json!({"path": "g.rs"}),
        }];
        let mut resp = Message::user("clean");
        resp.role = "tool".into();
        resp.tool_call_id = Some("call_g1".into());
        let suffix = vec![call, resp];
        let suffix_raw = vec![vec![Some("{\"path\":\"g.rs\"}".into())], vec![]];

        let (r2, _) = tpl
            .render_with_raw_prefix(&hit, &suffix, suffix_raw, Some(&tools), &opts)
            .unwrap();
        let mut full2 = msgs1.clone();
        full2.extend(suffix);
        assert_eq!(r2, oracle_render(source, &full2, Some(&tools), &opts));
        assert_eq!(
            tpl.incremental.as_ref().unwrap().resume_hits(),
            1,
            "{label}: raw prefix render must hit incremental resume"
        );

        // Concurrent isolated sessions across 6 threads
        let handles: Vec<_> = (0..6)
            .map(|tid| {
                let tpl = Arc::clone(&tpl);
                let tools = tools.clone();
                let opts = opts.clone();
                std::thread::spawn(move || {
                    let mut msgs = vec![
                        Message::system(format!("Thread {tid} sys")),
                        Message::user(format!("Thread {tid} start")),
                    ];
                    for step in 0..8usize {
                        let got = tpl.render(&msgs, Some(&tools), &opts).unwrap();
                        let want = oracle_render(source, &msgs, Some(&tools), &opts);
                        assert_eq!(got, want, "{label} tid={tid} step={step}");
                        let mut call = Message::assistant("");
                        call.tool_calls = vec![ToolCallMessage {
                            id: Some(format!("gid_{tid}_{step}")),
                            name: "tool_00".into(),
                            arguments: json!({"path": format!("g_{tid}_{step}.rs")}),
                        }];
                        let mut tr = Message::user(format!("out_{tid}_{step}"));
                        tr.role = "tool".into();
                        tr.tool_call_id = Some(format!("gid_{tid}_{step}"));
                        msgs.push(call);
                        msgs.push(tr);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        assert!(
            tpl.incremental.as_ref().unwrap().resume_hits() >= 30,
            "{label}: expected concurrent resume hits"
        );
    }
}
