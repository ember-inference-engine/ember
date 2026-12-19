//! The `publication` controls tests; split out of `publication.rs` unchanged.
use super::*;

/// The reasoning gate must follow what the renderer did, not the request's
/// silence. The DSML native tool turn now follows the request control; a
/// literal prompt, a legacy grammar, and a non-DSML native tool turn stay
/// non-reasoning. Explicit `thinking: false` and `--no-thinking` stay off;
/// a normal turn with no control follows the thinking-on default.
#[test]
fn the_reasoning_gate_follows_the_rendered_control() {
    let asset = include_str!("../../../../../../fixtures/deepseek-encoder/deepseek_encoder.json");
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
    // API documents it and every fleet client sends it for off
    // (`david/ember#456` row 23).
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
        false,
        &serde_json::json!({"reasoning_effort": "none"}),
        Some(true)
    )
    .expect("DSML none effort disables thinking"));
    assert!(!reasoning_preamble_expected(
        &chat,
        false,
        false,
        true,
        &serde_json::json!({"reasoning_effort": "none"}),
        Some(true)
    )
    .expect("DSML tool turn none effort disables thinking"));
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

    let asset = include_str!("../../../../../../fixtures/deepseek-encoder/deepseek_encoder.json");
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

/// The DSML effort surface matches Flare `708be5b64e`: top-level Chat
/// `reasoning_effort` normalizes `"none"` (disable thinking, withhold effort),
/// `"minimal"` -> `"low"`, and `"medium"` -> `"high"` alongside `"low"`,
/// `"high"`, `"xhigh"`, `"max"`, and integer `1..=100`, while explicit
/// `chat_template_kwargs.reasoning_effort` bypasses normalization and enforces
/// `helios/src/frontend/deepseek.rs:191-219` directly.
#[test]
fn dsml_reasoning_effort_is_the_official_label_or_integer_set() {
    for (effort, want_level) in [
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "high"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("max", "max"),
    ] {
        let mut opts = ember_core::RenderOptions::default();
        apply_reasoning_controls(
            &mut opts,
            &serde_json::json!({"reasoning_effort": effort}),
            true,
        )
        .unwrap_or_else(|error| panic!("{effort}: {error}"));
        assert_eq!(opts.enable_thinking, Some(true), "{effort}");
        assert_eq!(
            opts.reasoning_effort.as_deref(),
            Some(want_level),
            "{effort}"
        );
    }
    // Top-level `"none"` disables thinking (unless explicitly overridden) and
    // withholds `reasoning_effort` from the DSML encoder, matching Flare.
    let mut opts = ember_core::RenderOptions {
        enable_thinking: Some(true),
        reasoning_effort: Some("low".into()),
        ..ember_core::RenderOptions::default()
    };
    apply_reasoning_controls(
        &mut opts,
        &serde_json::json!({"reasoning_effort": "none"}),
        true,
    )
    .expect("top-level reasoning_effort none");
    assert_eq!(opts.enable_thinking, Some(false));
    assert_eq!(opts.reasoning_effort, None);

    // Explicit thinking controls still override top-level `"none"`, while
    // keeping `reasoning_effort` withheld (matching Flare decode.rs:2926-2936).
    for override_req in [
        serde_json::json!({"reasoning_effort": "none", "enable_thinking": true}),
        serde_json::json!({"reasoning_effort": "none", "thinking": true}),
        serde_json::json!({"reasoning_effort": "none", "thinking": {"type": "enabled"}}),
        serde_json::json!({
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": true}
        }),
        serde_json::json!({
            "reasoning_effort": "none",
            "chat_template_kwargs": {"thinking_mode": "thinking"}
        }),
    ] {
        let mut opts = ember_core::RenderOptions::default();
        apply_reasoning_controls(&mut opts, &override_req, true)
            .unwrap_or_else(|error| panic!("{override_req}: {error}"));
        assert_eq!(opts.enable_thinking, Some(true), "{override_req}");
        assert_eq!(opts.reasoning_effort, None, "{override_req}");
    }

    // `tool_choice: "required"` with `reasoning_effort: "none"` frames a
    // non-thinking call block just like `enable_thinking: false`.
    let asset = include_str!("../../../../../../fixtures/deepseek-encoder/deepseek_encoder.json");
    let dsml =
        crate::chat_frontend::ChatFrontend::select(None, "<｜Assistant｜>", Some(asset.as_bytes()));
    let tool_req = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
        "tool_choice": "required",
        "reasoning_effort": "none"
    });
    let plan = crate::grammar_serve::tool_plan(&tool_req)
        .expect("tool plan")
        .expect("required plan");
    let base_render = ember_core::RenderOptions {
        style: dsml.style,
        ..ember_core::RenderOptions::default()
    };
    assert_eq!(
        native_choice_frame(&dsml, &base_render, &plan, &tool_req).expect("choice frame"),
        ChoiceFrame::CallBlock
    );

    // Non-normalized labels and quoted integers stay refused at top level.
    for effort in ["off", "ultra", "42"] {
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

    // Explicit `chat_template_kwargs.reasoning_effort` bypasses protocol
    // normalization and enforces `frontend/deepseek.rs:191-219` directly.
    for effort in ["none", "off", "minimal", "medium", "ultra", "42"] {
        let mut opts = ember_core::RenderOptions::default();
        let error = apply_reasoning_controls(
            &mut opts,
            &serde_json::json!({"chat_template_kwargs": {"reasoning_effort": effort}}),
            true,
        )
        .expect_err("chat_template_kwargs bypasses protocol normalization");
        assert!(
            error
                .to_string()
                .contains("integer from 1 through 100 or low, high, xhigh, or max"),
            "kwargs {effort}: {error}"
        );
    }
    for effort in ["low", "high", "xhigh", "max"] {
        let mut opts = ember_core::RenderOptions::default();
        apply_reasoning_controls(
            &mut opts,
            &serde_json::json!({"chat_template_kwargs": {"reasoning_effort": effort}}),
            true,
        )
        .unwrap_or_else(|error| panic!("kwargs {effort}: {error}"));
        assert_eq!(opts.enable_thinking, Some(true), "kwargs {effort}");
        assert_eq!(
            opts.reasoning_effort.as_deref(),
            Some(effort),
            "kwargs {effort}"
        );
    }
    // Numeric JSON is the recipe's score spelling; the boundaries are the
    // official 1..=100 (`helios/src/frontend/deepseek.rs:203-211`).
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

    // A null recognized kwarg is absent, not a type error: the official
    // DSV41 encoder filters it (`helios/src/frontend/deepseek.rs:155-219`).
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

    // The two vLLM/SGLang spellings are not in the official DSV41 option
    // list; the official encoder refuses them by name rather than
    // silently ignoring them (`helios/src/frontend/deepseek.rs:130-159`).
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

/// Double-spelled `reasoning_effort` provenance follows Flare's merge order
/// (`helios/src/server/protocol/decode.rs:888-904`): `chat_template_kwargs`
/// overwrites top-level fields and carries its own JSON type (integer vs
/// string) into `frontend/deepseek.rs:191-219`. Non-normalized strings such as
/// `"off"` are not withheld by Flare's Chat decoder (`decode.rs:872-891`) and
/// stay a 400 on DSML while disabling thinking on legacy templates.
#[test]
fn double_spelled_effort_provenance_and_off_match_flare_precedence() {
    // Kwargs quoted string wins over top-level integer -> DSML refuses `"50"`.
    let mut opts = ember_core::RenderOptions::default();
    let error = apply_reasoning_controls(
        &mut opts,
        &serde_json::json!({
            "reasoning_effort": 50,
            "chat_template_kwargs": {"reasoning_effort": "50"}
        }),
        true,
    )
    .expect_err("chat_template_kwargs string \"50\" must override top-level integer 50");
    assert!(
        error
            .to_string()
            .contains("integer from 1 through 100 or low, high, xhigh, or max"),
        "{error}"
    );

    // Kwargs integer wins over top-level quoted string -> DSML accepts 50.
    let mut opts = ember_core::RenderOptions::default();
    apply_reasoning_controls(
        &mut opts,
        &serde_json::json!({
            "reasoning_effort": "50",
            "chat_template_kwargs": {"reasoning_effort": 50}
        }),
        true,
    )
    .expect("chat_template_kwargs integer 50 must override top-level string \"50\"");
    assert_eq!(opts.enable_thinking, Some(true));
    assert_eq!(opts.reasoning_effort.as_deref(), Some("50"));

    // Kwargs unnormalized alias wins over top-level normalized alias -> DSML refuses.
    for alias in ["none", "minimal", "medium"] {
        let mut opts = ember_core::RenderOptions::default();
        let error = apply_reasoning_controls(
            &mut opts,
            &serde_json::json!({
                "reasoning_effort": alias,
                "chat_template_kwargs": {"reasoning_effort": alias}
            }),
            true,
        )
        .expect_err("chat_template_kwargs alias must bypass top-level normalization");
        assert!(
            error
                .to_string()
                .contains("integer from 1 through 100 or low, high, xhigh, or max"),
            "{alias}: {error}"
        );
    }

    // Differing values between top-level `reasoning_effort` and
    // `chat_template_kwargs.reasoning_effort` let `chat_template_kwargs` win
    // (matching Flare's `options.template.extend(kwargs)`), while conflicting
    // non-kwargs spellings (`thinking.effort` vs top-level `reasoning_effort`)
    // still refuse with a 400 conflict.
    let mut opts = ember_core::RenderOptions::default();
    apply_reasoning_controls(
        &mut opts,
        &serde_json::json!({
            "reasoning_effort": "medium",
            "chat_template_kwargs": {"reasoning_effort": "high"}
        }),
        true,
    )
    .expect("chat_template_kwargs high must override differing top-level medium");
    assert_eq!(opts.enable_thinking, Some(true));
    assert_eq!(opts.reasoning_effort.as_deref(), Some("high"));

    let mut opts = ember_core::RenderOptions::default();
    let err = apply_reasoning_controls(
        &mut opts,
        &serde_json::json!({
            "reasoning_effort": "high",
            "chat_template_kwargs": {"reasoning_effort": "medium"}
        }),
        true,
    )
    .expect_err(
        "chat_template_kwargs medium must override top-level high and bypass normalization",
    );
    assert!(
        err.to_string()
            .contains("integer from 1 through 100 or low, high, xhigh, or max"),
        "{err}"
    );

    let mut opts = ember_core::RenderOptions::default();
    apply_reasoning_controls(
        &mut opts,
        &serde_json::json!({
            "reasoning_effort": "low",
            "chat_template_kwargs": {"reasoning_effort": 50}
        }),
        true,
    )
    .expect("chat_template_kwargs integer 50 must override differing top-level low");
    assert_eq!(opts.enable_thinking, Some(true));
    assert_eq!(opts.reasoning_effort.as_deref(), Some("50"));

    let conflict = reasoning_control_errors(
        &serde_json::json!({
            "thinking": {"type": "enabled", "effort": "low"},
            "reasoning_effort": "high"
        }),
        true,
    );
    assert_eq!(conflict.len(), 1, "{conflict:?}");
    assert!(
        conflict[0].contains("conflicts with another reasoning_effort"),
        "{conflict:?}"
    );

    // Top-level `"off"` is intentionally not normalized on DSML (matching
    // Flare `decode.rs:808-824,872-891` where `withheld_chat_effort = false`),
    // while legacy templates continue to map `"off"` to thinking disabled.
    let mut dsml_opts = ember_core::RenderOptions::default();
    let off_err = apply_reasoning_controls(
        &mut dsml_opts,
        &serde_json::json!({"reasoning_effort": "off"}),
        true,
    )
    .expect_err("DSML refuses top-level \"off\" for Flare decode.rs parity");
    assert!(
        off_err
            .to_string()
            .contains("integer from 1 through 100 or low, high, xhigh, or max"),
        "{off_err}"
    );
    let mut legacy_opts = ember_core::RenderOptions::default();
    apply_reasoning_controls(
        &mut legacy_opts,
        &serde_json::json!({"reasoning_effort": "off"}),
        false,
    )
    .expect("legacy templates still map \"off\" to thinking disabled");
    assert_eq!(legacy_opts.enable_thinking, Some(false));
    assert_eq!(legacy_opts.reasoning_effort, None);
}
