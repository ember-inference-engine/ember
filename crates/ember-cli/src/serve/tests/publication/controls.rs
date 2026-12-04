use super::*;

/// The reasoning gate must follow what the renderer did, not the request's
/// silence. The DSML native tool turn now follows the request control; a
/// literal prompt, a legacy grammar, and a non-DSML native tool turn stay
/// non-reasoning. Explicit `thinking: false` and `--no-thinking` stay off;
/// a normal turn with no control follows the thinking-on default.
#[test]
fn the_reasoning_gate_follows_the_rendered_control() {
    let asset = include_str!("../../../../../../fixtures/deepseek/encoder/deepseek_encoder.json");
    let chat =
        crate::chat_frontend::ChatFrontend::select(None, "<｜Assistant｜>", Some(asset.as_bytes()));
    let thinking_true = serde_json::json!({"thinking": true});
    let thinking_false = serde_json::json!({"thinking": false});
    let no_control = serde_json::json!({});
    assert!(chat.prompt_opens_thinking(None));
    assert!(
        reasoning_preamble_expected(&chat, false, false, false, &no_control, None)
            .expect("no effort control")
    );
    assert!(
        reasoning_preamble_expected(&chat, false, false, false, &thinking_true, None)
            .expect("thinking:true")
    );
    assert!(
        !reasoning_preamble_expected(&chat, false, false, false, &no_control, Some(false))
            .expect("boot thinking off")
    );
    assert!(
        !reasoning_preamble_expected(&chat, false, false, false, &thinking_false, None)
            .expect("thinking:false")
    );
    // The top-level `thinking` object is a control on every route. The
    // NVIDIA Chat decoder ignores it, but DeepSeek's own Chat Completions
    // API documents it and every deployment client sends it for off
    // .
    assert!(!reasoning_preamble_expected(
        &chat,
        false,
        false,
        false,
        &serde_json::json!({"thinking": {"type": "disabled"}}),
        None,
    )
    .expect("thinking.type=disabled"));
    assert!(reasoning_preamble_expected(
        &chat,
        false,
        false,
        false,
        &serde_json::json!({"thinking": {"type": "enabled"}}),
        None,
    )
    .expect("thinking.type=enabled"));
    // `thinking.type` takes precedence over the effort for the mode.
    assert!(!reasoning_preamble_expected(
        &chat,
        false,
        false,
        false,
        &serde_json::json!({
            "thinking": {"type": "disabled"},
            "reasoning_effort": "high"
        }),
        None,
    )
    .expect("explicit thinking wins over effort"));
    assert!(!reasoning_preamble_expected(
        &chat,
        false,
        false,
        false,
        &serde_json::json!({"enable_thinking": false}),
        None,
    )
    .expect("enable_thinking still controls"));
    for (literal, legacy) in [(true, false), (false, true)] {
        assert!(
            !reasoning_preamble_expected(&chat, literal, legacy, false, &thinking_true, None)
                .expect("a forced-off branch parses its controls"),
            "literal={literal} legacy={legacy} must not expect reasoning"
        );
    }
    // A DSML native tool turn follows the request control, the DSML-recipe
    // effort control and the thinking-on default; thinking:false or
    // effort:none turns it off.
    assert!(
        reasoning_preamble_expected(&chat, false, false, true, &thinking_true, None)
            .expect("DSML tool turn")
    );
    assert!(
        reasoning_preamble_expected(&chat, false, false, true, &no_control, None)
            .expect("DSML tool turn default")
    );
    assert!(
        !reasoning_preamble_expected(&chat, false, false, true, &thinking_false, None)
            .expect("DSML tool turn thinking:false")
    );
    assert!(reasoning_preamble_expected(
        &chat,
        false,
        false,
        true,
        &serde_json::json!({"reasoning_effort": "high"}),
        Some(false)
    )
    .expect("DSML high effort"));
    assert!(!reasoning_preamble_expected(
        &chat,
        false,
        false,
        true,
        &serde_json::json!({"enable_thinking": false}),
        Some(true)
    )
    .expect("DSML explicit thinking off"));
    // Every other native family keeps its historical non-reasoning tool
    // turn. A non-tool Qwen turn now follows the mapped effort control
    // instead of silently using the template default.
    let qwen = native_qwen_frontend();
    assert!(
        !reasoning_preamble_expected(&qwen, false, false, true, &thinking_true, None)
            .expect("Qwen tool turn")
    );
    assert!(reasoning_preamble_expected(
        &qwen,
        false,
        false,
        false,
        &serde_json::json!({"reasoning_effort": "high"}),
        Some(false)
    )
    .expect("Qwen high effort"));
    assert!(!reasoning_preamble_expected(
        &qwen,
        false,
        false,
        false,
        &serde_json::json!({"reasoning_effort": "none"}),
        Some(true)
    )
    .expect("Qwen none effort"));
}

#[test]
fn a_named_tool_choice_filters_declarations_only_for_dsml() {
    let request = serde_json::json!({
        "tools": [
            {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "compute", "parameters": {"type": "object"}}}
        ],
        "tool_choice": {"type": "function", "function": {"name": "lookup"}}
    });
    let plan = crate::grammar_serve::tool_plan(&request)
        .expect("tool plan")
        .expect("constraining plan");
    let messages = vec![ember_core::Message::user("hi")];

    let qwen = native_qwen_frontend();
    let mut opts = ember_core::RenderOptions {
        style: qwen.style,
        ..ember_core::RenderOptions::default()
    };
    let qwen_prompt = render_native_prompt(&qwen, &messages, Some(&plan), &request, &mut opts)
        .expect("qwen renders")
        .text;
    assert!(qwen_prompt.contains("lookup"), "{qwen_prompt}");
    assert!(
        qwen_prompt.contains("compute"),
        "a non-DSML template keeps every declaration: {qwen_prompt}"
    );

    let asset = include_str!("../../../../../../fixtures/deepseek/encoder/deepseek_encoder.json");
    let dsml =
        crate::chat_frontend::ChatFrontend::select(None, "<｜Assistant｜>", Some(asset.as_bytes()));
    let mut opts = ember_core::RenderOptions {
        style: dsml.style,
        ..ember_core::RenderOptions::default()
    };
    let dsml_prompt = render_native_prompt(&dsml, &messages, Some(&plan), &request, &mut opts)
        .expect("dsml renders")
        .text;
    assert!(dsml_prompt.contains("lookup"), "{dsml_prompt}");
    assert!(
        !dsml_prompt.contains("compute"),
        "the named choice filters the DSML declaration: {dsml_prompt}"
    );
}

/// A non-DSML template has no effort alias table, so the OpenAI spellings
/// are normalized to the values its Jinja source renders: low, medium (no
/// preamble) and xhigh. `none` turns thinking off. The control used to be
/// silently ignored here; a client asking for less thinking got the
/// template default instead.
#[test]
fn non_dsml_reasoning_effort_is_mapped_not_ignored() {
    for (effort, enable, level) in [
        ("low", Some(true), Some("low")),
        ("minimal", Some(true), Some("low")),
        ("medium", Some(true), Some("medium")),
        ("high", Some(true), Some("xhigh")),
        ("max", Some(true), Some("xhigh")),
        ("ultra", Some(true), Some("xhigh")),
        ("none", Some(false), None),
        ("off", Some(false), None),
    ] {
        let mut opts = ember_core::RenderOptions::default();
        apply_reasoning_controls(
            &mut opts,
            &serde_json::json!({"reasoning_effort": effort}),
            false,
        )
        .expect("a supported effort");
        assert_eq!(opts.enable_thinking, enable, "{effort}");
        assert_eq!(opts.reasoning_effort.as_deref(), level, "{effort}");
    }
    let mut opts = ember_core::RenderOptions::default();
    let error = apply_reasoning_controls(
        &mut opts,
        &serde_json::json!({"reasoning_effort": "turbo"}),
        false,
    )
    .expect_err("an unknown effort is named");
    assert!(error.to_string().contains("turbo"), "{error}");
    assert!(error.to_string().contains("reasoning_effort"), "{error}");

    // A non-DSML native tool turn still forces thinking off after the
    // control is applied; the control must not reopen the preamble.
    let qwen = native_qwen_frontend();
    assert!(!reasoning_preamble_expected(
        &qwen,
        false,
        false,
        true,
        &serde_json::json!({"reasoning_effort": "high"}),
        None
    )
    .expect("a forced-off tool turn parses its controls"));
}

/// The three wire spellings one coding client may use are one value here.
/// Conflicts and unknown keys are named rather than resolved arbitrarily.
#[test]
fn reasoning_controls_accept_the_three_client_spellings() {
    let mut opts = ember_core::RenderOptions::default();
    apply_reasoning_controls(
        &mut opts,
        &serde_json::json!({"thinking": {"type": "enabled", "effort": "high", "keep": true}}),
        true,
    )
    .expect("DeepSeek's object form");
    assert_eq!(opts.enable_thinking, Some(true));
    assert_eq!(opts.reasoning_effort.as_deref(), Some("high"));
    assert_eq!(opts.preserve_thinking, Some(true));

    let mut opts = ember_core::RenderOptions::default();
    apply_reasoning_controls(
        &mut opts,
        &serde_json::json!({"chat_template_kwargs": {
            "enable_thinking": false,
            "reasoning_effort": "low",
            "preserve_thinking": true
        }}),
        false,
    )
    .expect("vLLM/SGLang's kwargs form reaches a template frontend");
    assert_eq!(opts.enable_thinking, Some(false));
    assert_eq!(opts.reasoning_effort.as_deref(), Some("low"));
    assert_eq!(opts.preserve_thinking, Some(true));

    let conflict = reasoning_control_errors(
        &serde_json::json!({
            "thinking": true,
            "chat_template_kwargs": {"enable_thinking": false}
        }),
        false,
    );
    assert_eq!(conflict.len(), 1, "{conflict:?}");
    assert!(conflict[0].contains("conflicts"), "{conflict:?}");

    let unknown = reasoning_control_errors(
        &serde_json::json!({"chat_template_kwargs": {"thinking_budget": 10}}),
        false,
    );
    assert_eq!(unknown.len(), 1, "{unknown:?}");
    assert!(
        unknown[0].contains("chat_template_kwargs.thinking_budget"),
        "{unknown:?}"
    );
}

#[test]
fn dsml_reasoning_effort_is_the_official_label_or_integer_set() {
    for effort in ["low", "high", "xhigh", "max"] {
        let mut opts = ember_core::RenderOptions::default();
        apply_reasoning_controls(
            &mut opts,
            &serde_json::json!({"reasoning_effort": effort}),
            true,
        )
        .unwrap_or_else(|error| panic!("{effort}: {error}"));
        assert_eq!(opts.enable_thinking, Some(true));
        assert_eq!(opts.reasoning_effort.as_deref(), Some(effort));
    }
    for effort in ["none", "off", "minimal", "medium", "ultra", "42"] {
        let mut opts = ember_core::RenderOptions::default();
        let error = apply_reasoning_controls(
            &mut opts,
            &serde_json::json!({"reasoning_effort": effort}),
            true,
        )
        .expect_err("an official alias refusal");
        assert!(
            error
                .to_string()
                .contains("integer from 1 through 100 or low, high, xhigh, or max"),
            "{effort}: {error}"
        );
    }
    for score in [1, 42, 100] {
        let mut opts = ember_core::RenderOptions::default();
        apply_reasoning_controls(
            &mut opts,
            &serde_json::json!({"reasoning_effort": score}),
            true,
        )
        .unwrap_or_else(|error| panic!("{score}: {error}"));
        assert_eq!(opts.enable_thinking, Some(true));
        assert_eq!(
            opts.reasoning_effort.as_deref(),
            Some(score.to_string().as_str())
        );
    }
    for score in [
        serde_json::json!(0),
        serde_json::json!(101),
        serde_json::json!(-1),
        serde_json::json!(1.5),
    ] {
        let mut opts = ember_core::RenderOptions::default();
        let error = apply_reasoning_controls(
            &mut opts,
            &serde_json::json!({"reasoning_effort": score}),
            true,
        )
        .expect_err("an out-of-range score");
        assert!(
            error
                .to_string()
                .contains("integer from 1 through 100 or low, high, xhigh, or max"),
            "{score}: {error}"
        );
    }
    assert!(
        reasoning_budget_refusal(&serde_json::json!({"reasoning_effort": 42}), true,).is_none(),
        "the DSML recipe renders the integer budget"
    );
    let refusal = reasoning_budget_refusal(&serde_json::json!({"reasoning_effort": 42}), false)
        .expect("a legacy frontend refuses the budget by name");
    assert!(
        refusal.to_string().contains("reasoning_effort"),
        "{refusal}"
    );
    assert!(refusal.to_string().contains("integer budget"), "{refusal}");

    // `thinking` is a protocol control for every frontend and still wins
    // over the effort default.
    let mut opts = ember_core::RenderOptions::default();
    apply_reasoning_controls(
        &mut opts,
        &serde_json::json!({"thinking": false, "reasoning_effort": "high"}),
        true,
    )
    .expect("the explicit switch wins");
    assert_eq!(opts.enable_thinking, Some(false));
    assert_eq!(opts.reasoning_effort.as_deref(), Some("high"));
}

/// The top-level `enable_thinking` is the official chat spelling
/// (`server/protocol/decode.rs:539-549`); `thinking_mode` is the native
/// spelling and wins when both are explicit.
#[test]
fn thinking_controls_read_the_official_spellings() {
    let mut opts = ember_core::RenderOptions::default();
    apply_reasoning_controls(
        &mut opts,
        &serde_json::json!({"enable_thinking": false}),
        true,
    )
    .expect("top-level enable_thinking");
    assert_eq!(opts.enable_thinking, Some(false));

    let mut opts = ember_core::RenderOptions::default();
    apply_reasoning_controls(
        &mut opts,
        &serde_json::json!({"chat_template_kwargs": {"thinking_mode": "chat"}}),
        true,
    )
    .expect("thinking_mode chat");
    assert_eq!(opts.enable_thinking, Some(false));

    let mut opts = ember_core::RenderOptions::default();
    apply_reasoning_controls(
        &mut opts,
        &serde_json::json!({
            "enable_thinking": false,
            "chat_template_kwargs": {"thinking_mode": "thinking"}
        }),
        true,
    )
    .expect("thinking_mode wins");
    assert_eq!(opts.enable_thinking, Some(true));

    let error = reasoning_control_errors(&serde_json::json!({"enable_thinking": "yes"}), false);
    assert_eq!(error.len(), 1, "{error:?}");
    assert!(
        error[0].contains("enable_thinking must be a boolean"),
        "{error:?}"
    );
    // The official DSV41 option list does not carry these two spellings,
    // so its null filter does not apply: a null value is refused with the
    // same text as a non-null one (`frontend/deepseek.rs:130-159`).
    for key in ["thinking", "preserve_thinking"] {
        let errors = reasoning_control_errors(
            &serde_json::json!({"chat_template_kwargs": {key: null}}),
            true,
        );
        assert_eq!(
            errors,
            vec![format!("unsupported DeepSeek prompt option: {key}")],
            "{key}"
        );
    }
    let error = reasoning_control_errors(
        &serde_json::json!({"chat_template_kwargs": {"thinking_mode": "auto"}}),
        false,
    );
    assert_eq!(error.len(), 1, "{error:?}");
    assert!(error[0].contains("thinking_mode"), "{error:?}");

    for kwargs in [
        serde_json::json!({"thinking_mode": null}),
        serde_json::json!({"reasoning_effort": null}),
        serde_json::json!({"enable_thinking": null}),
    ] {
        let mut opts = ember_core::RenderOptions::default();
        apply_reasoning_controls(
            &mut opts,
            &serde_json::json!({"chat_template_kwargs": kwargs}),
            true,
        )
        .unwrap_or_else(|error| panic!("{kwargs}: {error}"));
        assert_eq!(opts.enable_thinking, None);
        assert_eq!(opts.reasoning_effort, None);
    }

    for (key, value) in [
        ("thinking", serde_json::json!(false)),
        ("preserve_thinking", serde_json::json!(true)),
    ] {
        let mut opts = ember_core::RenderOptions::default();
        let error = apply_reasoning_controls(
            &mut opts,
            &serde_json::json!({"chat_template_kwargs": {key: value}}),
            true,
        )
        .expect_err("native DSV41 refuses a non-official kernel option");
        assert!(
            error
                .to_string()
                .contains(&format!("unsupported DeepSeek prompt option: {key}")),
            "{key}: {error}"
        );
        // Same request on a Jinja frontend: the template's own kwargs
        // surface, not the DSV41 option list.
        let mut opts = ember_core::RenderOptions::default();
        apply_reasoning_controls(
            &mut opts,
            &serde_json::json!({"chat_template_kwargs": {key: value}}),
            false,
        )
        .unwrap_or_else(|error| panic!("jinja {key}: {error}"));
    }
}
