//! The `publication` serve tests; moved out of `serve.rs` unchanged (wave 3).
use super::protocol::status_line;
use super::*;

/// The reasoning gate must follow what the renderer did, not the request's
/// silence. The DSML native tool turn now follows the request control; a
/// literal prompt, a legacy grammar, and a non-DSML native tool turn stay
/// non-reasoning. Explicit `thinking: false` and `--no-thinking` stay off;
/// a normal turn with no control follows the thinking-on default.
#[test]
fn the_reasoning_gate_follows_the_rendered_control() {
    let asset = include_str!("../../../../../fixtures/deepseek/encoder/deepseek_encoder.json");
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

    let asset = include_str!("../../../../../fixtures/deepseek/encoder/deepseek_encoder.json");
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

/// The DSML effort surface is the official encoder's: `low`, `high`,
/// `xhigh`, `max`, or an integer 1..=100. The older recipe aliases are
/// refusals (`helios/src/frontend/deepseek.rs:191-219`).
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

pub(crate) fn incremental_text_tokenizer() -> ember_core::Tokenizer {
    ember_core::Tokenizer::from_json(
            br#"{
              "version":"1.0",
              "added_tokens":[{"id":90,"content":"<special>","special":true}],
              "model":{"vocab":{"h":1,"\u00c3":2,"\u00a9":3,"i":4,"\u00f0":5,"\u0141":6,"\u013a":7,"\u0122":8,"\ufffd":9,"\u00ff":10},"merges":[],"byte_fallback":true},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
        )
        .expect("fixture tokenizer")
}

pub(crate) fn reasoning_stop_tokenizer() -> ember_core::Tokenizer {
    ember_core::Tokenizer::from_json(
            br#"{
              "version":"1.0",
              "added_tokens":[],
              "model":{"vocab":{"reason":1,"STOP":2,"</think>":3,"answer":4},"merges":[],"byte_fallback":false},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
        )
        .expect("reasoning tokenizer fixture")
}

/// A tokenizer with the byte pieces, an invalid byte and the special
/// markers the close-event state machine reads.
pub(crate) fn publication_tokenizer() -> ember_core::Tokenizer {
    ember_core::Tokenizer::from_json(
            br#"{
              "version":"1.0",
              "added_tokens":[
                {"id":90,"content":"<special>","special":true},
                {"id":91,"content":"<|channel>","special":true},
                {"id":92,"content":"<channel|>","special":true}
              ],
              "model":{"vocab":{"h":1,"\u00c3":2,"\u00a9":3,"i":4,"\u00f0":5,"\u0141":6,"\u013a":7,"\u0122":8,"\ufffd":9,"\u00ff":10,"a":11,"</think>":12,"\n":13,"thought":14,"b":15,"<":16,"t":17,"hink":18,">":19,"STOP":20},"merges":[],"byte_fallback":true},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
        )
        .expect("publication tokenizer")
}

pub(crate) fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// The append-only decoder must produce exactly the bytes the whole-prefix
/// lossy decode does, at every prefix of a random token stream, with the
/// split-character hold-back and the one finalizing publication.
#[test]
fn incremental_visible_text_matches_full_decode_over_random_streams() {
    let tokenizer = publication_tokenizer();
    let pool = [
        1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 90, 91, 92,
    ];
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for case in 0..48 {
        let len = 1 + (xorshift(&mut seed) % 96) as usize;
        let mut ids = Vec::with_capacity(len);
        for _ in 0..len {
            ids.push(pool[(xorshift(&mut seed) % pool.len() as u64) as usize]);
        }
        let mut visible = IncrementalVisibleText::default();
        let mut end = 0;
        while end < ids.len() {
            let step = 1 + (xorshift(&mut seed) % 5) as usize;
            end = (end + step).min(ids.len());
            let expected = tokenizer.decode_visible(&ids[..end]).expect("whole decode");
            let expected = expected.strip_suffix('\u{FFFD}').unwrap_or(&expected);
            assert_eq!(
                visible.update(&tokenizer, &ids[..end], false).unwrap(),
                expected,
                "stream {case} prefix {end}: {ids:?}"
            );
        }
        let whole = tokenizer.decode_visible(&ids).expect("whole decode");
        assert_eq!(
            visible.update(&tokenizer, &ids, true).unwrap(),
            whole,
            "finalizing stream {case}: {ids:?}"
        );
    }
}

/// Every index the publication keeps must agree with the whole-prefix
/// projection it replaces, at every prefix of a random token stream.
#[test]
fn incremental_indexes_match_the_whole_prefix_projections() {
    let tokenizer = publication_tokenizer();
    let pool = [
        1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 91, 92,
    ];
    let stops = vec!["STOP".to_string(), "ink>".to_string(), "\n\n".to_string()];
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    for case in 0..48 {
        let len = 1 + (xorshift(&mut seed) % 72) as usize;
        let mut ids = Vec::with_capacity(len);
        for _ in 0..len {
            ids.push(pool[(xorshift(&mut seed) % pool.len() as u64) as usize]);
        }
        let mut visible = IncrementalVisibleText::default();
        let mut answer = AnswerTrack::default();
        let mut responses = AnswerTrack::default();
        let mut trimmed = TrimmedText::default();
        let mut stop = StopCursor::default();
        let mut marker = GrowingNeedles::default();
        let mut stripper = MarkerStripper::default();
        let mut end = 0;
        while end < ids.len() {
            let step = 1 + (xorshift(&mut seed) % 4) as usize;
            end = (end + step).min(ids.len());
            let ids = &ids[..end];
            visible.update(&tokenizer, ids, false).unwrap();
            let text = visible.text();
            trimmed.update(text);
            let state = answer.update(&tokenizer, ids, text, &trimmed).unwrap();
            let (whole_start, whole_seen) =
                answer_content_state(&tokenizer, ids).expect("whole answer state");
            // The whole-prefix projection decodes the held incomplete tail
            // with a replacement the publication has not released. Project
            // its answer onto the published bytes: the same suffix, minus
            // whatever of it is still held.
            let full = tokenizer.decode_visible(ids).expect("whole decode");
            let held = full.strip_suffix('\u{FFFD}').unwrap_or(&full);
            if held.len() == full.len() {
                assert_eq!(state.start, whole_start, "stream {case} prefix {end}");
            } else {
                // The buffered projection decodes the held incomplete tail
                // as a replacement; the publication will release the real
                // bytes at that offset, so the boundary cannot be mapped by
                // a string prefix. The next publication (no held tail)
                // checks it.
                assert!(state.start <= text.len(), "stream {case} prefix {end}");
            }
            assert_eq!(state.marker_seen, whole_seen, "stream {case} prefix {end}");
            assert_eq!(
                state.marker,
                earliest_text_marker(text),
                "stream {case} prefix {end}"
            );
            assert_eq!(
                marker.update(text, &RESPONSES_TEXT_MARKERS),
                earliest_text_marker(text)
            );
            let cut = stop.cut(text, &stops, state.start);
            let whole_cut = cut_at_stop(&stops, text.get(state.start..).unwrap_or(""));
            assert_eq!(
                cut.map(|at| at - state.start),
                whole_cut.map(str::len),
                "stream {case} prefix {end}"
            );
            for base in [0usize, state.start] {
                let answer_text = text.get(base..).unwrap_or("");
                let mut probe = StopCursor::default();
                let base_cut = probe.cut(text, &stops, base);
                let safe = stream_safe_end(text, &stops, base_cut, false, base);
                assert_eq!(
                    &text[base..safe],
                    crate::mtp_serve::streamable_text(answer_text, &stops, false),
                    "stream {case} prefix {end} base {base}"
                );
            }
            for at in [0usize, state.start, text.len()] {
                assert_eq!(
                    trimmed.before(at),
                    text[..at.min(text.len())].trim_end().len(),
                    "stream {case} prefix {end} trim {at}"
                );
            }
            let stripped = stripper.update(text, false);
            let whole = text_markers_removed(text);
            let held = held_marker_prefix(&whole).unwrap_or(whole.len());
            assert_eq!(stripped, &whole[..held], "stream {case} prefix {end}");
            // The protocol sink feeds this track, not `answer`: the
            // Responses projection is the earliest close event by token
            // position, so a marker after a channel close is text.
            let (source, close) = responses
                .update_responses(&tokenizer, ids, text, visible.ends(), false)
                .unwrap();
            let projected = match source {
                AnswerSource::Visible(start) => text.get(start..).unwrap_or(""),
                AnswerSource::Channel => responses.channel_suffix.text(),
            };
            let mut single_sent = 0usize;
            let single =
                responses_stream_delta(&tokenizer, ids, &[], true, false, &mut single_sent)
                    .expect("single-request protocol delta");
            let projected = if close { projected } else { "" };
            assert_eq!(projected, single, "responses stream {case} prefix {end}");
            assert_eq!(
                close,
                responses_close_seen(&tokenizer, ids, &full),
                "responses close {case} prefix {end}"
            );
        }
        // The final publication settles every cursor: a held marker prefix
        // is answer text then, and the channel suffix releases a held
        // character the same way the buffered decode does.
        visible.ingest(&tokenizer, &ids, true).unwrap();
        let text = visible.text();
        let (source, _) = responses
            .update_responses(&tokenizer, &ids, text, visible.ends(), true)
            .unwrap();
        let projected = match source {
            AnswerSource::Visible(start) => text.get(start..).unwrap_or(""),
            AnswerSource::Channel => responses.channel_suffix.text(),
        };
        let mut single_sent = 0usize;
        let single = responses_stream_delta(&tokenizer, &ids, &[], true, true, &mut single_sent)
            .expect("single-request final protocol delta");
        assert_eq!(projected, single, "responses final stream {case}");
        assert_eq!(
            stripper.update(text, true),
            text_markers_removed(text),
            "final strip {case}"
        );
    }
}

/// The regression pin: publishing round k of an 8k-token lane decodes one
/// token, not the prefix. `decoded_bytes` counts every token byte the
/// publication decoder touches; on the parent each round re-decoded the
/// whole output (`decode_visible(&live.out)`), so this bound failed by
/// construction.
#[test]
fn publication_decodes_new_tokens_only() {
    let tokenizer = publication_tokenizer();
    let ids: Vec<u32> = (0..8_192u32)
        .map(|at| match at % 7 {
            0 => 11,
            1 => 13,
            2 => 1,
            3 => 15,
            4 => 14,
            5 => 19,
            _ => 12,
        })
        .collect();
    let stops = vec!["STOP".to_string()];
    let mut state = PublicationState::default();
    let mut decoded_total = 0usize;
    for round in 0..ids.len() {
        let before = state.visible.decoded_bytes();
        let prefix = &ids[..=round];
        state.visible.ingest(&tokenizer, prefix, false).unwrap();
        let text = state.visible.text();
        let decoded = state.visible.decoded_bytes() - before;
        let token_bytes = tokenizer.token_bytes(ids[round]).unwrap().len();
        assert_eq!(
            decoded, token_bytes,
            "round {round} decoded {decoded} bytes for a {token_bytes}-byte token"
        );
        decoded_total += decoded;
        state.trimmed.update(text);
        state
            .answer
            .update(&tokenizer, prefix, text, &state.trimmed)
            .unwrap();
        let _ = state.stops.cut(text, &stops, 0);
        let _ = stream_safe_end(text, &stops, None, false, 0);
        if round % 512 == 0 || round + 1 == ids.len() {
            assert_eq!(
                text,
                tokenizer.decode_visible(prefix).unwrap(),
                "round {round} diverged from the whole decode"
            );
        }
    }
    assert_eq!(
        decoded_total,
        (0..ids.len())
            .map(|id| tokenizer.token_bytes(ids[id]).unwrap().len())
            .sum::<usize>(),
        "one pass over the stream, not one pass per round"
    );
}

/// Receipt harness for the STREAM O(N) inventory: the per-publication cost
/// of each whole-prefix step and of the append-only pipeline at 8k tokens.
/// `cargo test --release --bin ember -- --ignored --nocapture publication_cost_at_8k_tokens`
#[test]
#[ignore = "receipt harness; run with --release --ignored --nocapture"]
fn publication_cost_at_8k_tokens() {
    let tokenizer = publication_tokenizer();
    let ids: Vec<u32> = (0..8_192u32)
        .map(|at| match at % 7 {
            0 => 11,
            1 => 13,
            2 => 1,
            3 => 15,
            4 => 14,
            5 => 19,
            _ => 12,
        })
        .collect();
    let stops = vec!["STOP".to_string(), "thought".to_string()];
    // A width-8 speculative round publishes eight new tokens.
    let width = 8usize;
    let rounds = 100usize;
    let mut whole_decode = 0f64;
    let mut answer_state = 0f64;
    let mut stop_cut = 0f64;
    let mut stream_hold = 0f64;
    let mut append = 0f64;
    let entries: Vec<TokenLogprob> = ids
        .iter()
        .map(|&token| TokenLogprob {
            token,
            logprob: -0.5,
            top: vec![(token, -0.5)],
        })
        .collect();
    let mut old_logprobs = 0f64;
    let mut new_logprobs = 0f64;
    let mut old_logprobs_state = StreamLogprobs::default();
    let mut new_logprobs_state = StreamLogprobs::default();
    let mut state = PublicationState::default();
    let warm = ids.len() - width * rounds;
    state
        .visible
        .ingest(&tokenizer, &ids[..warm], false)
        .unwrap();
    for round in (warm..ids.len()).step_by(width) {
        let end = (round + width).min(ids.len());
        let prefix = &ids[..end];
        let start = std::time::Instant::now();
        let text = tokenizer.decode_visible(prefix).unwrap();
        whole_decode += start.elapsed().as_secs_f64() * 1e6;
        let start = std::time::Instant::now();
        let _ = answer_content_state(&tokenizer, prefix).unwrap();
        answer_state += start.elapsed().as_secs_f64() * 1e6;
        let start = std::time::Instant::now();
        let cut = cut_at_stop(&stops, &text);
        stop_cut += start.elapsed().as_secs_f64() * 1e6;
        let start = std::time::Instant::now();
        let _ = crate::mtp_serve::streamable_text(&text, &stops, false);
        stream_hold += start.elapsed().as_secs_f64() * 1e6;
        let start = std::time::Instant::now();
        old_logprobs_state
            .offer(
                &tokenizer,
                prefix,
                &entries[..end],
                text.len(),
                cut.map(str::len),
            )
            .unwrap();
        old_logprobs += start.elapsed().as_secs_f64() * 1e6;

        let start = std::time::Instant::now();
        state.visible.ingest(&tokenizer, prefix, false).unwrap();
        let text = state.visible.text();
        state.trimmed.update(text);
        state
            .answer
            .update(&tokenizer, prefix, text, &state.trimmed)
            .unwrap();
        let cut = state.stops.cut(text, &stops, 0);
        let _ = stream_safe_end(text, &stops, cut, false, 0);
        append += start.elapsed().as_secs_f64() * 1e6;
        let start = std::time::Instant::now();
        new_logprobs_state
            .offer_ends(
                &tokenizer,
                prefix,
                &entries[..end],
                text.len(),
                cut,
                state.visible.ends(),
            )
            .unwrap();
        new_logprobs += start.elapsed().as_secs_f64() * 1e6;
    }
    let per = |micros: f64| micros / rounds as f64;
    println!("rounds {rounds} at 8k tokens, per publication (µs):");
    println!("  decode_visible(whole prefix)   {:8.1}", per(whole_decode));
    println!("  answer_content_state           {:8.1}", per(answer_state));
    println!("  cut_at_stop(whole answer)      {:8.1}", per(stop_cut));
    println!("  streamable_text(whole answer)  {:8.1}", per(stream_hold));
    println!("  logprob offer (prefix/token)   {:8.1}", per(old_logprobs));
    println!("  append-only text+projections   {:8.1}", per(append));
    println!("  logprob offer_ends             {:8.1}", per(new_logprobs));
}

/// The logprob projection consumes the decoder's per-token boundaries and
/// owes exactly the entries the prefix-decoding form owes.
#[test]
fn incremental_logprob_offer_matches_the_decoding_form() {
    let tokenizer = publication_tokenizer();
    let ids = [11u32, 12, 13, 1, 12, 15, 90, 11];
    let entries: Vec<TokenLogprob> = ids
        .iter()
        .map(|&token| TokenLogprob {
            token,
            logprob: -0.5,
            top: vec![(token, -0.5f32)],
        })
        .collect();
    let mut visible = IncrementalVisibleText::default();
    let mut decoded = StreamLogprobs::default();
    let mut incremental = StreamLogprobs::default();
    for end in 1..=ids.len() {
        visible.update(&tokenizer, &ids[..end], false).unwrap();
        let text = visible.text();
        let content = 0usize;
        let stop = cut_at_stop(&["STOP".to_string()], text).map(str::len);
        decoded
            .offer(&tokenizer, &ids[..end], &entries[..end], content, stop)
            .unwrap();
        incremental
            .offer_ends(
                &tokenizer,
                &ids[..end],
                &entries[..end],
                content,
                stop,
                visible.ends(),
            )
            .unwrap();
        let owed_decoded: Vec<u32> = decoded
            .take_pending()
            .iter()
            .map(|entry| entry.token)
            .collect();
        let owed_incremental: Vec<u32> = incremental
            .take_pending()
            .iter()
            .map(|entry| entry.token)
            .collect();
        assert_eq!(owed_decoded, owed_incremental, "prefix {end}");
        decoded.restart();
        incremental.restart();
    }
}

#[test]
fn incremental_visible_text_holds_split_utf8_and_matches_whole_decode() {
    let tokenizer = incremental_text_tokenizer();
    let ids = [1, 90, 2, 3, 4, 5, 6, 7, 8];
    let mut incremental = IncrementalVisibleText::default();
    for end in 1..=ids.len() {
        let expected = tokenizer.decode_visible(&ids[..end]).expect("whole decode");
        let expected = expected.strip_suffix('\u{FFFD}').unwrap_or(&expected);
        assert_eq!(
            incremental
                .update(&tokenizer, &ids[..end], false)
                .expect("incremental decode"),
            expected,
            "prefix through token {end}"
        );
    }
    assert_eq!(
        incremental.update(&tokenizer, &ids, false).unwrap(),
        "héi😀"
    );
    assert_eq!(
        incremental.update(&tokenizer, &ids, false).unwrap(),
        "héi😀"
    );
}

#[test]
fn incremental_visible_text_accepts_multi_token_publication() {
    let tokenizer = incremental_text_tokenizer();
    let mut incremental = IncrementalVisibleText::default();
    assert_eq!(
        incremental
            .update(&tokenizer, &[1, 2, 3, 4], false)
            .unwrap(),
        "héi"
    );
    assert_eq!(
        incremental
            .update(&tokenizer, &[1, 2, 3, 4, 5, 6], false)
            .unwrap(),
        "héi",
        "a multi-token update can still end in an incomplete character"
    );
    assert_eq!(
        incremental
            .update(&tokenizer, &[1, 2, 3, 4, 5, 6, 7, 8], false)
            .unwrap(),
        "héi😀"
    );
}

#[test]
fn incremental_visible_text_preserves_real_and_invalid_replacements_before_split_utf8() {
    let tokenizer = incremental_text_tokenizer();
    for ids in [&[9u32, 2, 3][..], &[10, 2, 3][..]] {
        let mut incremental = IncrementalVisibleText::default();
        for end in 1..=ids.len() {
            let expected = tokenizer.decode_visible(&ids[..end]).expect("whole decode");
            let expected = expected.strip_suffix('\u{FFFD}').unwrap_or(&expected);
            assert_eq!(
                incremental
                    .update(&tokenizer, &ids[..end], false)
                    .expect("incremental decode"),
                expected,
                "replacement before split character, prefix {end}: {ids:?}"
            );
        }
        assert_eq!(incremental.update(&tokenizer, ids, false).unwrap(), "�é");
    }
}

/// The final sink call releases the held replacement (and an incomplete
/// tail) so the stream ends with exactly the bytes the buffered reply has.
#[test]
fn incremental_visible_text_finalizes_the_buffered_tail() {
    let tokenizer = incremental_text_tokenizer();
    for ids in [&[9u32][..], &[10][..], &[2][..]] {
        let mut incremental = IncrementalVisibleText::default();
        let whole = tokenizer.decode_visible(ids).expect("whole decode");
        let before = incremental.update(&tokenizer, ids, false).unwrap();
        assert_eq!(before, whole.strip_suffix('\u{FFFD}').unwrap_or(&whole));
        assert!(incremental.has_held_tail(), "{ids:?}");
        assert_eq!(incremental.update(&tokenizer, ids, true).unwrap(), whole);
        assert!(!incremental.has_held_tail());
    }
}

pub(crate) fn streamed_content(frames: &[serde_json::Value]) -> String {
    frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect()
}

/// C13 staging: every copy is issued in block order on one stream, the
/// sources stay alive through the join, and a rejected copy still joins
/// before those sources can drop.
#[test]
fn staged_copies_keep_order_and_join_the_stream_once() {
    let staged = vec![
        (0x1000u64, vec![1u8], "first".to_string()),
        (0x2000, vec![2, 3], "second".into()),
    ];
    let events = std::cell::RefCell::new(Vec::new());
    let counts = staging::stage_async_copies(
        &staged,
        |va, data, label| {
            events
                .borrow_mut()
                .push(format!("copy {label} {va:#x} {}", data.len()));
            Ok(())
        },
        || {
            events.borrow_mut().push("sync".into());
            Ok(())
        },
    )
    .expect("staging");
    assert_eq!((counts.calls(), counts.bytes()), (2, 3));
    assert_eq!(
        events.into_inner(),
        ["copy first 0x1000 1", "copy second 0x2000 2", "sync"]
    );
}

#[test]
fn a_rejected_staged_copy_still_joins_the_stream() {
    let staged = vec![
        (0x1000u64, vec![1u8], "first".to_string()),
        (0x2000, vec![2, 3], "second".into()),
    ];
    let events = std::cell::RefCell::new(Vec::new());
    let error = staging::stage_async_copies(
        &staged,
        |_, _, label| {
            events.borrow_mut().push(format!("copy {label}"));
            if label == "second" {
                Err(anyhow::anyhow!("device fault"))
            } else {
                Ok(())
            }
        },
        || {
            events.borrow_mut().push("sync".into());
            Ok(())
        },
    )
    .expect_err("the copy failure propagates");
    assert!(error.to_string().contains("device fault"), "{error:#}");
    assert_eq!(events.into_inner(), ["copy first", "copy second", "sync"]);
}

#[test]
fn launch_staging_assembles_pending_tokens_and_joins_once() {
    let write = |buffer: &str, len: usize, data: Option<Vec<u8>>| ember_core::frame::FrameWrite {
        launch: 3,
        buffer: buffer.to_string(),
        offset: 0,
        alloc: None,
        data,
        len,
        addr: 0,
        synchronous: false,
        stream: None,
    };
    let block = [
        write("weights", 2, Some(vec![7, 8])),
        write("pending_token_ids", 4, Some(vec![0xff; 4])),
        write("pending_token_ids", 8, Some(vec![0xff; 8])),
        write("zero_fill", 3, None),
    ];
    let refs: Vec<&ember_core::frame::FrameWrite> = block.iter().collect();
    let events = std::cell::RefCell::new(Vec::new());
    let counts = staging::stage_launch_block(
        &refs,
        3,
        "decode1",
        0x0102_0304,
        false,
        |w| {
            Ok(match w.buffer.as_str() {
                "weights" => 0x1000,
                "pending_token_ids" => 0x2000,
                _ => 0x3000,
            })
        },
        |va, data, label| {
            events
                .borrow_mut()
                .push(format!("copy {label} {va:#x} {data:?}"));
            Ok(())
        },
        || {
            events.borrow_mut().push("sync".into());
            Ok(())
        },
    )
    .expect("staging");
    assert_eq!((counts.calls(), counts.bytes()), (4, 17));
    assert_eq!(
        events.into_inner(),
        [
            "copy weights 0x1000 [7, 8]",
            "copy pending_token_ids 0x2000 [4, 3, 2, 1]",
            "copy pending_token_ids 0x2000 [4, 3, 2, 1, 0, 0, 0, 0]",
            "copy zero_fill 0x3000 [0, 0, 0]",
            "sync",
        ]
    );
}

/// C13 batch publication: growing publications of complete UTF-8
/// concatenate to the same visible bytes the buffered reply decodes, with
/// no early replacement character. This exercises the batch helper
/// `stream_delta`, not an SSE handler.
#[test]
fn batch_streamed_visible_text_matches_the_buffered_answer_for_complete_utf8() {
    let (conn, client) = pair();
    let tokenizer = incremental_text_tokenizer();
    let ids = [1u32, 2, 3, 4];
    let mut live = test_live(conn);
    live.req = serde_json::json!({});
    for end in 1..=ids.len() {
        live.out = ids[..end].to_vec();
        stream_delta(&mut live, &tokenizer, end == ids.len()).expect("stream delta");
    }
    drop(live);
    let reply = read_reply(client);
    let content = streamed_content(&data_frames(&reply));
    let (reasoning, answer) = split_answer(&tokenizer, &ids).expect("buffered split");
    assert!(reasoning.is_none(), "an ordinary answer has no reasoning");
    let stops = stop_strings(&serde_json::json!({}));
    let buffered = cut_at_stop(&stops, &answer).unwrap_or(&answer);
    assert_eq!(content, buffered);
    assert!(!content.contains('\u{FFFD}'), "{content:?}");
}

/// C13 terminal replacement: a batch lane whose answer ends in an
/// incomplete UTF-8 tail must publish the lossy decode's U+FFFD on its
/// final publication, not hold it forever. This is the terminal edge of the
/// batch helper, not an SSE handler.
#[test]
fn batch_streamed_visible_text_finalizes_the_terminal_replacement() {
    let (conn, client) = pair();
    let tokenizer = incremental_text_tokenizer();
    let ids = [9u32];
    let mut live = test_live(conn);
    live.req = serde_json::json!({});
    live.out = ids.to_vec();
    stream_delta(&mut live, &tokenizer, false).expect("non-final stream delta");
    stream_delta(&mut live, &tokenizer, true).expect("final stream delta");
    drop(live);
    let reply = read_reply(client);
    let frames = data_frames(&reply);
    let published: Vec<&str> = frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(
        published,
        vec!["\u{FFFD}"],
        "the non-final call sends nothing; the final call sends the replacement"
    );
    let content = streamed_content(&frames);
    let (reasoning, answer) = split_answer(&tokenizer, &ids).expect("buffered split");
    assert!(reasoning.is_none(), "an ordinary answer has no reasoning");
    let stops = stop_strings(&serde_json::json!({}));
    let buffered = cut_at_stop(&stops, &answer).unwrap_or(&answer);
    assert_eq!(buffered, "\u{FFFD}", "the whole decode is one replacement");
    assert_eq!(content, buffered);
}

/// The predicate that gates the final publication: every streaming
/// transform needs it, and the plain visible sink needs it unless the
/// answer is a tool call or a logprob stream.
#[test]
fn final_flush_requires_streaming_and_a_transform() {
    let plain = final_flush(true, false, false, false, false, false, true, false);
    assert!(plain.is_some(), "the plain visible sink finalizes");
    assert!(
        final_flush(true, false, false, false, false, false, true, true).is_none(),
        "a tool call's JSON is a tail delta, never this sink"
    );
    assert!(
        final_flush(true, false, false, false, false, false, false, false).is_none(),
        "a logprob stream cuts in the answer itself"
    );
    assert!(final_flush(true, true, false, false, false, false, false, false).is_some());
    assert!(final_flush(true, false, true, false, false, false, false, false).is_some());
    assert!(final_flush(true, false, false, true, false, false, false, false).is_some());
    assert!(final_flush(true, false, false, false, true, false, false, false).is_some());
    assert!(
        final_flush(true, false, false, false, false, true, false, false).is_some(),
        "a native lane finalizes its held parser tail even without logprobs"
    );
    assert!(
        final_flush(false, true, true, true, true, false, true, false).is_none(),
        "a non-streaming request has nothing to flush"
    );
}

/// The plain visible sink's real wire path (`visible_stream_text` into
/// `write_sse_delta`): a UTF-8 character split across tokens and a terminal
/// incomplete byte both concatenate to the buffered answer, and neither
/// holds its replacement forever. This is the sink transform the handlers
/// use; it is not the batch helper.
#[test]
fn sse_visible_text_finalizes_split_utf8_and_matches_the_buffered_answer() {
    let cases: [&[u32]; 2] = [&[1, 2, 3, 4, 5, 6], &[9]];
    for ids in cases {
        let (mut conn, client) = pair();
        let tokenizer = incremental_text_tokenizer();
        let meta = ChunkMeta::new("test-model");
        let mut visible = IncrementalVisibleText::default();
        let mut sent = 0usize;
        let mut sent_role = false;
        for end in 1..=ids.len() {
            let piece =
                visible_stream_text(&mut visible, &tokenizer, &ids[..end], false, false, false)
                    .expect("visible stream text");
            let delta = piece.get(sent..).unwrap_or("");
            sent = piece.len();
            if !delta.is_empty() {
                write_sse_delta(&mut conn.stream, delta, &meta, !sent_role, None)
                    .expect("write delta");
                sent_role = true;
            }
        }
        let piece = visible_stream_text(&mut visible, &tokenizer, ids, false, false, true)
            .expect("final visible stream text");
        let delta = piece.get(sent..).unwrap_or("");
        if !delta.is_empty() {
            write_sse_delta(&mut conn.stream, delta, &meta, !sent_role, None)
                .expect("write final delta");
        }
        drop(conn);
        let reply = read_reply(client);
        let content = streamed_content(&data_frames(&reply));
        let (reasoning, answer) = split_answer(&tokenizer, ids).expect("buffered split");
        assert!(reasoning.is_none(), "an ordinary answer has no reasoning");
        let stops = stop_strings(&serde_json::json!({}));
        let buffered = cut_at_stop(&stops, &answer).unwrap_or(&answer);
        assert_eq!(content, buffered, "case {ids:?}");
        assert_eq!(
            tokenizer.decode_visible(ids).expect("whole decode"),
            content,
            "case {ids:?}"
        );
    }
    // The terminal incomplete byte is released, not held forever.
    assert_eq!(
        incremental_text_tokenizer()
            .decode_visible(&[9])
            .expect("whole decode"),
        "\u{FFFD}"
    );
}

/// C13 stop semantics with a reasoning preamble: a client stop that occurs
/// in the reasoning text must not truncate the stream. The batch lane
/// withholds the preamble until the close marker and cuts only the answer,
/// exactly as `split_answer` does for the buffered reply.
#[test]
fn batch_stop_in_reasoning_does_not_drop_the_answer() {
    let (conn, client) = pair();
    let tokenizer = reasoning_stop_tokenizer();
    let ids = [1u32, 2, 3, 4];
    let mut live = test_live(conn);
    live.reasoning_expected = true;
    live.req = serde_json::json!({"stop": ["STOP"]});
    let stops = stop_strings(&live.req);
    let (reasoning, answer) = split_answer(&tokenizer, &ids).expect("buffered split");
    assert_eq!(reasoning.as_deref(), Some("reasonSTOP"));
    assert_eq!(answer, "answer");
    for end in 1..=ids.len() {
        live.out = ids[..end].to_vec();
        stream_delta(&mut live, &tokenizer, end == ids.len()).expect("stream delta");
    }
    drop(live);
    let reply = read_reply(client);
    let content = streamed_content(&data_frames(&reply));
    let expected = cut_at_stop(&stops, &answer).unwrap_or(&answer);
    assert_eq!(content, expected, "the answer survives a stop in reasoning");
    assert!(!content.contains("STOP"), "{content:?}");
    assert!(!content.contains("reason"), "{content:?}");
}

/// Usage attribution is region membership, per lane. The close delimiter
/// belongs to reasoning, the tokens after it are answer content, and an
/// ordinary lane reports zero rather than borrowing its sibling's count.
#[test]
fn reasoning_token_count_credits_published_regions_only() {
    let tokenizer = reasoning_stop_tokenizer();
    // reason + STOP + `</think>` + answer
    assert_eq!(reasoning_token_count(&tokenizer, &[1, 2, 3, 4], false), 3);
    assert_eq!(reasoning_token_count(&tokenizer, &[1, 2, 3, 4], true), 3);
    assert_eq!(
        reasoning_token_count(&tokenizer, &[1, 4], false),
        0,
        "a stream with no close marker publishes no reasoning region"
    );
    assert_eq!(
        reasoning_token_count(&tokenizer, &[3, 4], false),
        0,
        "a close delimiter with no preamble credits nothing"
    );
    let lanes = [vec![1u32, 2, 3, 4], vec![1, 4]];
    let counts: Vec<usize> = lanes
        .iter()
        .map(|ids| reasoning_token_count(&tokenizer, ids, false))
        .collect();
    assert_eq!(counts, [3, 0], "one lane's count never leaks into another");

    let channel = ember_core::Tokenizer::from_json(
            br#"{
              "version":"1.0",
              "added_tokens":[
                {"id":91,"content":"<|channel>","special":true},
                {"id":92,"content":"<channel|>","special":true}
              ],
              "model":{"vocab":{"h":1,"i":2,"thought":4,"answer":6},"merges":[],"byte_fallback":false},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
        )
        .unwrap();
    assert_eq!(
        reasoning_token_count(&channel, &[91, 4, 92, 6], false),
        3,
        "the channel open, thought and close are reasoning; the answer is not"
    );
    assert_eq!(
        reasoning_token_count(&channel, &[91, 4], false),
        2,
        "an open channel with no close publishes its thought as reasoning"
    );
    assert_eq!(
        reasoning_token_count(&channel, &[1, 2, 91, 4, 92, 6], false),
        3,
        "content before the channel is not part of the reasoning region"
    );

    // The reply's published reasoning_content is the Chat authority: a tool
    // call that publishes no reasoning reports zero even if a marker was
    // generated before the call.
    assert_eq!(
        chat_reasoning_tokens_for_reply(&tokenizer, &[1, 2, 3, 4], None),
        0
    );
    assert_eq!(
        chat_reasoning_tokens_for_reply(&tokenizer, &[1, 2, 3, 4], Some("reasonSTOP")),
        3
    );
    // A native parser can flush an unclosed prefix from finish(); its
    // published text is locatable even though split_answer has no marker.
    let (native, native_ids) = replay_tokenizer();
    for reasoning in ["why", "hi", "think"] {
        let native_tokens = format!("<think>{reasoning}")
            .chars()
            .map(|ch| native_ids[&ch])
            .collect::<Vec<_>>();
        assert_eq!(
            chat_reasoning_tokens_for_reply(&native, &native_tokens, Some(reasoning)),
            native_tokens.len() as u64,
            "terminal-flushed native reasoning is credited: {reasoning}"
        );
    }

    // Responses counts a reasoning region only when its projection expected
    // one; a marker in a thinking-disabled request stays answer content.
    let prompt = [1u32, 2];
    let disabled = responses_usage_for(&tokenizer, &prompt, &[1, 2, 3, 4], 0, false);
    assert_eq!(
        disabled["output_tokens_details"]["reasoning_tokens"], 0,
        "a thinking-disabled Responses projection reports no reasoning"
    );
    let enabled = responses_usage_for(&tokenizer, &prompt, &[1, 2, 3, 4], 0, true);
    assert_eq!(
        enabled["output_tokens_details"]["reasoning_tokens"], 3,
        "an expected Responses region is counted"
    );
}

/// C13 stop semantics: a batch lane cuts where the buffered reply cuts and
/// publishes nothing past the first client stop string.
#[test]
fn streamed_visible_text_cuts_at_the_client_stop_like_the_buffered_answer() {
    let (conn, client) = pair();
    let tokenizer = wire_tokenizer();
    let ids = [1u32, 2, 3];
    let mut live = test_live(conn);
    live.req = serde_json::json!({"stop": ["STOP"]});
    let stops = stop_strings(&live.req);
    let (reasoning, answer) = split_answer(&tokenizer, &ids).expect("buffered split");
    assert!(reasoning.is_none(), "an ordinary answer has no reasoning");
    let expected = cut_at_stop(&stops, &answer).expect("the stop cuts");
    for end in 1..=ids.len() {
        live.out = ids[..end].to_vec();
        stream_delta(&mut live, &tokenizer, end == ids.len()).expect("stream delta");
    }
    drop(live);
    let reply = read_reply(client);
    let content = streamed_content(&data_frames(&reply));
    assert_eq!(content, expected);
    assert!(!content.contains("STOP"), "{content:?}");
}

/// A stop sequence can straddle publication boundaries. The dense stream
/// must hold a suffix that is still a proper prefix of the stop, or it
/// publishes bytes the buffered answer cuts away. Before the holdback this
/// case streamed `hi STO`, while the buffered reply was `hi `.
#[test]
fn streamed_stop_across_tokens_is_withheld_until_it_fires() {
    let text = "hi STOP tail";
    let (tokenizer, ids_by_char) = char_tokenizer(text);
    let ids: Vec<u32> = text.chars().map(|ch| ids_by_char[&ch]).collect();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.req = serde_json::json!({"stop": ["STOP"]});
    for end in 1..=ids.len() {
        live.out = ids[..end].to_vec();
        stream_delta(&mut live, &tokenizer, end == ids.len()).expect("stream delta");
    }
    let (_, buffered) = split_answer(&tokenizer, &ids).expect("buffered split");
    assert_eq!(
        cut_at_stop(&stop_strings(&live.req), &buffered),
        Some("hi ")
    );
    drop(live);
    let reply = read_reply(client);
    let content = streamed_content(&data_frames(&reply));
    assert_eq!(content, "hi ", "no partial stop bytes were published");
    assert!(
        !content.contains('S'),
        "the stop prefix was held: {content:?}"
    );
}

/// Holding a possible stop prefix must not lose ordinary trailing text: the
/// final flush releases a suffix that never became a stop.
#[test]
fn streamed_unmatched_stop_prefix_is_released_at_finalization() {
    let text = "hi ST";
    let (tokenizer, ids_by_char) = char_tokenizer(text);
    let ids: Vec<u32> = text.chars().map(|ch| ids_by_char[&ch]).collect();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.req = serde_json::json!({"stop": ["STOP"]});
    for end in 1..=ids.len() {
        live.out = ids[..end].to_vec();
        stream_delta(&mut live, &tokenizer, end == ids.len()).expect("stream delta");
    }
    drop(live);
    let reply = read_reply(client);
    assert_eq!(streamed_content(&data_frames(&reply)), "hi ST");
}

/// What one real single-request sink run emitted: the parsed SSE frames,
/// their concatenated chat content, the terminal finish reason, and the
/// buffered answer it must match.
pub(crate) struct SingleRequestSinkRun {
    pub(crate) frames: Vec<serde_json::Value>,
    pub(crate) content: String,
    pub(crate) finish: Option<String>,
    pub(crate) buffered: String,
}

/// One token per UTF-8 byte, with SentencePiece byte-fallback spelling, so
/// a multi-byte character can split across real publications and the
/// incremental decoder has to hold it correctly.
pub(crate) fn byte_tokenizer(text: &str) -> (ember_core::Tokenizer, Vec<u32>) {
    let mut ids_by_byte: std::collections::BTreeMap<u8, u32> = std::collections::BTreeMap::new();
    for byte in text.bytes() {
        let next = ids_by_byte.len() as u32;
        ids_by_byte.entry(byte).or_insert(next);
    }
    let vocab: serde_json::Map<String, serde_json::Value> = ids_by_byte
        .iter()
        .map(|(byte, id)| (format!("<0x{byte:02x}>"), serde_json::json!(id)))
        .collect();
    let doc = serde_json::json!({
        "version": "1.0",
        "added_tokens": [],
        "model": {"vocab": vocab, "merges": [], "byte_fallback": true},
        "normalizer": {"pattern": {"String": " "}, "content": "\u{2581}"}
    });
    let tokenizer = ember_core::Tokenizer::from_json(doc.to_string().as_bytes())
        .expect("byte tokenizer fixture");
    let ids = text.bytes().map(|byte| ids_by_byte[&byte]).collect();
    (tokenizer, ids)
}

/// Drive the production `SingleRequestNonLogprobSink` over one-token
/// publications and a real loopback SSE socket, then emit the production
/// `write_sse_tail`/`reply_done` terminal frames. This is the same
/// projection and delta publisher the contract sink calls; it is not a
/// test-only reimplementation of it.
pub(crate) fn run_single_request_sink(text: &str, stops: &[String]) -> SingleRequestSinkRun {
    let (tokenizer, ids) = byte_tokenizer(text);
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE headers");
    let chunk = ChunkMeta::new("test-model");
    let stop_final = std::cell::Cell::new(None);
    let mut visible = IncrementalVisibleText::default();
    let mut sent = 0usize;
    let mut role_sent = false;
    let mut reasoning_sent = 0usize;
    let mut responses_sent = 0usize;
    let mut messages_sent = 0usize;
    let publications = if ids.is_empty() {
        vec![0]
    } else {
        (1..=ids.len()).collect::<Vec<_>>()
    };
    for end in publications {
        let mut publish = SingleRequestNonLogprobSink {
            stream: &mut conn.stream,
            tokenizer: &tokenizer,
            chunk: &chunk,
            stops,
            stop_final: &stop_final,
            visible: &mut visible,
            sent: &mut sent,
            role_sent: &mut role_sent,
            reasoning_sent: &mut reasoning_sent,
            reasoning_expected: false,
            responses_stream: None,
            messages_stream: None,
            completion_plan: None,
            responses_sent: &mut responses_sent,
            messages_sent: &mut messages_sent,
            prompt_len: ids.len(),
        };
        publish
            .publish(&ids[..end])
            .expect("single-request sink publication");
    }
    if let Some(flush) = final_flush(true, false, false, false, false, true, false, false) {
        stop_final.set(Some(flush));
        let mut publish = SingleRequestNonLogprobSink {
            stream: &mut conn.stream,
            tokenizer: &tokenizer,
            chunk: &chunk,
            stops,
            stop_final: &stop_final,
            visible: &mut visible,
            sent: &mut sent,
            role_sent: &mut role_sent,
            reasoning_sent: &mut reasoning_sent,
            reasoning_expected: false,
            responses_stream: None,
            messages_stream: None,
            completion_plan: None,
            responses_sent: &mut responses_sent,
            messages_sent: &mut messages_sent,
            prompt_len: ids.len(),
        };
        publish
            .publish(&ids)
            .expect("single-request sink final flush");
    }
    let (_, answer) = split_answer(&tokenizer, &ids).expect("buffered split");
    let buffered = cut_at_stop(stops, &answer).unwrap_or(&answer).to_string();
    let finish = if cut_at_stop(stops, &answer).is_some() {
        "stop"
    } else {
        "length"
    };
    let resp = serde_json::json!({
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": buffered},
            "text": buffered,
            "finish_reason": finish,
        }],
    });
    write_sse_tail(&mut conn.stream, &resp, &chunk, role_sent, false, false);
    reply_done(&mut conn.stream);
    drop(conn);
    let reply = read_reply(client);
    let frames = data_frames(&reply);
    let content = streamed_content(&frames);
    let finish = frames.iter().find_map(|frame| {
        frame["choices"][0]["finish_reason"]
            .as_str()
            .map(str::to_string)
    });
    SingleRequestSinkRun {
        frames,
        content,
        finish,
        buffered,
    }
}

/// `stop: ""` is a complete stop on the contract single-request sink. It
/// must cut at byte 0 before the MTP-style holdback runs, so the real
/// emitted content is the buffered empty answer and the terminal frame
/// reports stop - not the whole decoded answer as the holdback-only
/// projection would publish.
#[test]
fn single_request_sink_empty_stop_matches_the_buffered_answer() {
    let text = "hi STOP tail";
    let stops = stop_strings(&serde_json::json!({"stop": ""}));
    assert_eq!(stops, vec![String::new()]);
    let run = run_single_request_sink(text, &stops);
    assert_eq!(
        run.buffered, "",
        "empty stop cuts the buffered answer at zero"
    );
    assert_eq!(
        run.content, run.buffered,
        "the emitted frames publish exactly the buffered empty answer"
    );
    assert_eq!(run.finish.as_deref(), Some("stop"));
    assert!(
        run.frames.iter().all(|frame| {
            frame["choices"][0]["delta"]["content"]
                .as_str()
                .is_none_or(str::is_empty)
        }),
        "no content delta bypassed the empty stop: {:?}",
        run.frames
    );
}

/// A list containing the empty stop behaves like the empty stop alone: the
/// empty string is the earliest match at byte 0, before any other entry or
/// any partial-prefix holdback.
#[test]
fn single_request_sink_empty_stop_in_a_list_cuts_before_holdback() {
    for stops in [
        stop_strings(&serde_json::json!({"stop": ["", "STOP"]})),
        stop_strings(&serde_json::json!({"stop": ["STOP", ""]})),
    ] {
        let text = "hi STOP tail";
        let run = run_single_request_sink(text, &stops);
        assert_eq!(
            run.buffered, "",
            "the empty entry wins at byte 0: {stops:?}"
        );
        assert_eq!(
            run.content, run.buffered,
            "emitted frames and buffered answer agree for {stops:?}"
        );
        assert_eq!(run.finish.as_deref(), Some("stop"), "{stops:?}");
    }
}

/// An ordinary stop split across publications is still withheld until it
/// completes, then cuts where the buffered reply cuts. A cut-only sink
/// publishes `hi STO`; the holdback-only sink publishes `hi STOP tail` for
/// an empty entry. This path must do both in the right order.
#[test]
fn single_request_sink_holds_an_ordinary_cross_token_stop() {
    let text = "hi STOP tail";
    let stops = stop_strings(&serde_json::json!({"stop": ["STOP"]}));
    let run = run_single_request_sink(text, &stops);
    assert_eq!(run.buffered, "hi ");
    assert_eq!(
        run.content, run.buffered,
        "no partial stop bytes reached the wire"
    );
    assert!(
        !run.content.contains('S'),
        "the prefix was held: {:?}",
        run.content
    );
    assert_eq!(run.finish.as_deref(), Some("stop"));
}

/// The final flush releases a suffix that never became a stop, so ordinary
/// trailing text is not lost by the new holdback.
#[test]
fn single_request_sink_releases_an_unmatched_prefix_at_finalization() {
    let text = "hi ST";
    let stops = stop_strings(&serde_json::json!({"stop": ["STOP"]}));
    assert_eq!(cut_at_stop(&stops, text), None);
    let run = run_single_request_sink(text, &stops);
    assert_eq!(
        run.content, text,
        "an unmatched prefix is ordinary answer text at the flush"
    );
    assert_eq!(run.finish.as_deref(), Some("length"));
}

/// A multi-byte unicode stop in a multi-stop list is matched on character
/// boundaries: its prefix is held, the earliest match wins, and the
/// streamed bytes equal the buffered cut.
#[test]
fn single_request_sink_unicode_multi_stop_boundary_matches_buffered() {
    let cases = [
        (
            "h\u{e9}\u{2603} tail STOP",
            vec!["STOP", "\u{e9}\u{2603}"],
            "h",
        ),
        ("a STOP b END", vec!["END", "STOP"], "a "),
    ];
    for (text, entries, expected) in cases {
        let stops: Vec<String> = entries.iter().map(|stop| (*stop).to_string()).collect();
        let run = run_single_request_sink(text, &stops);
        assert_eq!(run.buffered, expected, "buffered cut for {stops:?}");
        assert_eq!(run.content, run.buffered, "streamed cut for {stops:?}");
        assert_eq!(run.finish.as_deref(), Some("stop"), "{stops:?}");
    }
}

/// The legacy single-choice completion on the single staging path uses the
/// same stop projection: its buffered choice text is empty with
/// `finish_reason: stop`, and the real sink publishes that empty text.
#[test]
fn an_empty_stop_is_refused_before_the_completion_sink() {
    let text = "hi STOP tail";
    let (tokenizer, ids_by_char) = char_tokenizer(text);
    let request = serde_json::json!({
        "prompt": "hi", "max_tokens": 8, "stream": true, "stop": [""]
    });
    let error = completion_plan(&tokenizer, &request)
        .expect_err("an empty stop is the official validation error");
    assert!(
        error.message.contains("at most four nonempty strings"),
        "{}",
        error.message
    );
    let _ = ids_by_char;
}

/// Contract image chat goes through the same single-request sink. The
/// image is read and admitted by the production ingress, then the real
/// sink emits the empty-stop frames and terminal stop reason.
#[test]
fn single_request_sink_contract_image_chat_emits_stop_frames() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/api/quad64.png");
    let req = serde_json::json!({
        "messages": [{"role": "user", "content": "describe"}],
        "image_path": path,
        "stop": ["STOP"]
    });
    let images = request_images(&req, true, 4, false, "/v1/chat/completions")
        .expect("contract image chat admits its image");
    assert_eq!(images.len(), 1);
    let run = run_single_request_sink("hi STOP tail", &stop_strings(&req));
    assert_eq!(run.content, "hi ");
    assert_eq!(run.finish.as_deref(), Some("stop"));
}

/// Contract audio chat also reuses the contract single-request sink. The
/// audio is parsed and admitted by the production ingress, and the real
/// sink holds the cross-token stop before publishing.
#[test]
fn single_request_sink_contract_audio_chat_emits_cross_token_stop_frames() {
    let cap = audio_capacity(1_600);
    let wav = audio_wav_pcm(&audible_pcm(1_600), 16_000, 1);
    let mut req = audio_request(vec![
        serde_json::json!({"type": "text", "text": "transcribe"}),
        audio_part(&wav, "wav"),
    ]);
    req["stop"] = serde_json::json!(["STOP"]);
    assert!(request_audio(&req, Some(&cap))
        .expect("contract audio chat admits its audio")
        .is_some());
    let run = run_single_request_sink("hi STOP tail", &stop_strings(&req));
    assert_eq!(run.content, "hi ");
    assert_eq!(run.finish.as_deref(), Some("stop"));
}

// ---- Production `Serving::handle_request` contract replay ---------------
//
// These tests do not call a projection helper. They build the real
// `Serving` (with no CUDA session), post a real HTTP body through
// `Serving::handle_request`, and let the production contract ingress,
// admission, `SingleRequestNonLogprobSink`, `chat_reply` and SSE terminal
// writers run over a loopback socket. Only the CUDA ladder is replaced by a
// deterministic token script, exactly as the existing CPU lane harness
// replaces stage/prepare/decode. Removing the production sink call site
// therefore fails these tests.

/// A tokenizer whose text tokens are single characters plus the Gemma 4
/// image/audio markers. One-character output tokens make every publication
/// boundary explicit, so a cross-token stop is genuinely cross-token.
pub(crate) fn replay_tokenizer() -> (ember_core::Tokenizer, std::collections::HashMap<char, u32>) {
    replay_tokenizer_with_image_marker("<｜image｜>")
}

/// The live DSV41 checkpoint's added vocabulary: the declared placeholder id
/// 129264 is spelled `<｜deepseek_image｜>`, while the recipe fixture spells
/// the same id `<｜image｜>`. Serving must resolve the placeholder by the
/// contract's id, so a synthetic tokenizer that only carries the recipe
/// spelling cannot exercise the live package.
pub(crate) fn replay_live_dsv41_tokenizer(
) -> (ember_core::Tokenizer, std::collections::HashMap<char, u32>) {
    replay_tokenizer_with_image_marker("<｜deepseek_image｜>")
}

fn replay_tokenizer_with_image_marker(
    image_marker: &str,
) -> (ember_core::Tokenizer, std::collections::HashMap<char, u32>) {
    let mut vocab = serde_json::Map::new();
    let mut ids = std::collections::HashMap::new();
    let mut next = 1u32;
    for byte in 0x20u8..=0x7e {
        let ch = byte as char;
        let rendered = ch.to_string();
        let token = if ch == ' ' {
            "\u{2581}"
        } else {
            rendered.as_str()
        }
        .to_string();
        vocab.insert(token.clone(), serde_json::json!(next));
        ids.insert(ch, next);
        next += 1;
    }
    for (ch, token) in [('\n', "\n"), ('\r', "\r"), ('\t', "\t")] {
        vocab.insert(token.to_string(), serde_json::json!(next));
        ids.insert(ch, next);
        next += 1;
    }
    // The byte-fallback spelling of a symbol the char map does not carry.
    for byte in 0u16..=255 {
        vocab.insert(
            format!("<0x{byte:02X}>"),
            serde_json::json!(1000 + byte as u32),
        );
    }
    let mut added = vec![
        ("<|image>", 200u32),
        ("<|image|>", 201),
        ("<image|>", 202),
        ("<|turn>", 210),
        ("<turn|>", 211),
        ("<bos>", 212),
        ("<|audio>", 256_000),
        ("<|audio|>", 258_881),
        ("<audio|>", 258_883),
        // DeepSeek V4.1 markers; the internal image ids (129280..129283)
        // are produced by expansion, never tokenized from text.
        ("<｜begin▁of▁sentence｜>", 129_000),
        ("<｜User｜>", 129_001),
        ("<｜Assistant｜>", 129_002),
        ("<think>", 129_003),
        ("</think>", 129_004),
        // The two markers the DeepSeek-compatible Messages surface needs:
        // a system turn and the client's `latest_reminder` preamble.
        ("<｜System｜>", 129_005),
        ("<｜latest_reminder｜>", 129_006),
    ];
    added.push((image_marker, 129_264));
    let added_json: Vec<serde_json::Value> = added
        .iter()
        .map(|(content, id)| serde_json::json!({"id": id, "content": content, "special": true}))
        .collect();
    let json = serde_json::json!({
        "version": "1.0",
        "added_tokens": added_json,
        "model": {"vocab": vocab, "merges": [], "byte_fallback": true},
        "normalizer": {"pattern": {"String": " "}, "content": "\u{2581}"}
    });
    (
        ember_core::Tokenizer::from_json(json.to_string().as_bytes()).expect("replay tokenizer"),
        ids,
    )
}

pub(crate) fn replay_input(
    name: &str,
    source: u64,
    indexing: u64,
) -> ember_core::contract::ContractInput {
    ember_core::contract::ContractInput {
        name: name.to_string(),
        source,
        indexing,
        value_offset: 0,
        padding: 0,
        tensor: None,
    }
}

/// A package contract with the Gemma 4 frontend and both media surfaces.
/// The audio side carries exactly the version-1 geometry and bindings
/// `contract_stage::validate_audio_request` requires.
pub(crate) fn replay_contracts(with_audio: bool) -> crate::contract_stage::PackageContracts {
    let graph = |name: &str, kind: u64, inputs: Vec<ember_core::contract::ContractInput>| {
        ember_core::GraphContract {
            pending_token: None,
            name: name.to_string(),
            kind,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs,
        }
    };
    let mut graphs = vec![
        graph("init1", 1, Vec::new()),
        graph("prefill64", 4, Vec::new()),
        graph("decode1", 5, Vec::new()),
        graph("vision4096", 7, Vec::new()),
    ];
    let audio = if with_audio {
        let cap = ember_core::AudioCapacity {
            version: 1,
            feature_slots: 4,
            soft_tokens_per_request: 750,
            mel_frames_per_request: 2_999,
            mel_bins: 128,
            samples_per_request: 480_000,
            sample_rate: 16_000,
            soft_token_buckets: vec![64, 128, 256, 512, 750],
            audio_token: 258_881,
            boa_token: 256_000,
            eoa_token: 258_883,
        };
        let audio_inputs = || {
            [
                "audio_input_features_mask",
                "audio_num_frames",
                "audio_feature_slot",
                "audio_feature_offset",
                "audio_num_tokens",
                "audio_generation",
            ]
            .iter()
            .map(|name| replay_input(name, 40, 1))
            .chain(std::iter::once(replay_input("audio_input_features", 40, 1)))
            .collect::<Vec<_>>()
        };
        for bucket in [64, 128, 256, 512, 750] {
            graphs.push(graph(&format!("audio{bucket}"), 13, audio_inputs()));
        }
        // Every prefill of an audio package scatters the tower output.
        if let Some(prefill) = graphs.iter_mut().find(|g| g.name == "prefill64") {
            prefill.inputs = [
                "audio_token_indices",
                "audio_feature_slot",
                "audio_feature_offset",
            ]
            .iter()
            .map(|name| replay_input(name, 40, if *name == "audio_token_indices" { 4 } else { 1 }))
            .collect();
        }
        Some(cap)
    } else {
        None
    };
    crate::contract_stage::PackageContracts {
        path: std::path::PathBuf::from("/test/replay-package"),
        model: ember_core::ModelContract {
            version: 1,
            // Zero means "use the tokenizer's id bound"; the replay
            // tokenizer carries the 256k audio ids.
            vocabulary: 0,
            vision: ember_core::VisionCapacity {
                features_per_request: 4096,
                max_images: 4,
                patches_per_feature: 4,
                patch_capacities: vec![4096],
                feature_slots: 1,
            },
            cache: ember_core::CacheContract {
                page_tokens: 16,
                ..ember_core::CacheContract::default()
            },
            frontend: ember_core::FrontendContract {
                image_token: Some(201),
                assistant_marker: "<|turn>model\n".to_string(),
                ..ember_core::FrontendContract::default()
            },
            audio,
            graphs,
        },
        frontend: ember_core::FrontendSettings::default(),
        max_sequence_tokens: 4096,
        serving_page_tokens: 16,
        serving_concurrency: 1,
        serving_model_id: "replay-model".to_string(),
        serving_snapshots: 8,
        prefill_chunk_size: 0,
    }
}

/// A DSV41 contract with the layout-7 row-major profile and the declared
/// span. Reuses the replay graph names so the production ingress and sink
/// run unchanged; only the frontend and vision declaration are DSV41's.
pub(crate) fn replay_dsv41_contracts() -> crate::contract_stage::PackageContracts {
    let mut contracts = replay_contracts(false);
    contracts.model.vocabulary = 129_280;
    contracts.model.frontend.image_layout = Some(7);
    contracts.model.frontend.image_preparation = Some(7);
    contracts.model.frontend.image_token = Some(129_281);
    contracts.model.frontend.image_span = Some(ember_core::contract::ImageSpanContract {
        start_token: 129_280,
        end_token: 129_283,
        max_tokens: 1024,
        interior_tokens: vec![129_282],
        unscoped_tokens: Vec::new(),
    });
    contracts.model.vision = ember_core::VisionCapacity {
        features_per_request: 4096,
        max_images: 4,
        patches_per_feature: 9,
        patch_capacities: vec![576, 1152, 2304, 4608, 9216],
        feature_slots: 1,
    };
    contracts
        .model
        .graphs
        .retain(|graph| !graph.name.starts_with("vision"));
    for capacity in [576u64, 1152, 2304, 4608, 9216] {
        contracts.model.graphs.push(ember_core::GraphContract {
            pending_token: None,
            name: format!("vision{capacity}"),
            kind: 7,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        });
    }
    contracts.frontend = ember_core::FrontendSettings {
        image_placeholder_token: Some(129_264),
        image: Some(ember_core::contract::ImageSettings {
            deepseek_row_major: Some(ember_core::contract::DeepseekRowMajorImage {
                min_pixels: 3_136,
                max_tokens: 1024,
                max_width_height_ratio: None,
            }),
            ..Default::default()
        }),
        ..Default::default()
    };
    contracts
}

/// The live package's image profile: the same declared span and placeholder
/// id as [`replay_dsv41_contracts`], with the checkpoint's real min-pixel lift
/// .
pub(crate) fn replay_dsv41_live_contracts() -> crate::contract_stage::PackageContracts {
    let mut contracts = replay_dsv41_contracts();
    contracts
        .frontend
        .image
        .as_mut()
        .expect("the DSV41 fixture declares an image profile")
        .deepseek_row_major
        .as_mut()
        .expect("the DSV41 fixture declares the row-major profile")
        .min_pixels = 295_936;
    contracts
}

pub(crate) fn replay_dsv41_serving(tokens: &[u32], stopped: bool) -> Serving {
    let mut serving = replay_serving(false, tokens, stopped);
    serving.contracts = replay_dsv41_contracts();
    serving.image_bounds =
        crate::contract_stage::image_bounds(&serving.contracts).expect("dsv41 image bounds");
    serving.image_geometry =
        crate::contract_stage::image_geometry(&serving.contracts).expect("dsv41 image geometry");
    serving.chat = crate::chat_frontend::ChatFrontend::select(
        None,
        "<｜Assistant｜>",
        Some(include_bytes!(
            "../../../../../fixtures/deepseek/encoder/deepseek_encoder.json"
        )),
    );
    assert!(serving.chat.supports_images());
    assert!(
        serving.chat.refusal().is_none(),
        "{:?}",
        serving.chat.refusal()
    );
    serving.render = ember_core::RenderOptions {
        enable_thinking: Some(false),
        style: serving.chat.style,
        ..ember_core::RenderOptions::default()
    };
    serving
}

/// [`replay_dsv41_serving`] with the live checkpoint tokenizer's added-token
/// spellings. The declared placeholder id is the same 129264; only the
/// spelling differs, which is exactly the live package's shape.
pub(crate) fn replay_dsv41_live_serving(tokens: &[u32], stopped: bool) -> Serving {
    let mut serving = replay_dsv41_serving(tokens, stopped);
    serving.contracts = replay_dsv41_live_contracts();
    serving.image_bounds =
        crate::contract_stage::image_bounds(&serving.contracts).expect("live image bounds");
    serving.image_geometry =
        crate::contract_stage::image_geometry(&serving.contracts).expect("live image geometry");
    let (tokenizer, _ids) = replay_live_dsv41_tokenizer();
    serving.tokenizer = std::sync::Arc::new(tokenizer);
    serving
}

/// The exact buffers `validate_audio_request` shape-checks.
pub(crate) fn replay_plan() -> ember_core::LoadPlan {
    let buffer = |name: &str, capacity: u64, dtype: &str| ember_core::plan::BufferBinding {
        name: name.to_string(),
        capacity,
        dtype: dtype.to_string(),
        shape: Vec::new(),
        device: None,
        offset: None,
        arena_selector: None,
    };
    let buffers = vec![
        buffer("audio_input_features", 2_999 * 128 * 4, "float32"),
        buffer("audio_input_features_mask", 2_999 * 4, "int32"),
        buffer("audio_num_frames", 4, "int32"),
        buffer("audio_feature_slot", 4, "int32"),
        buffer("audio_feature_offset", 4, "int32"),
        buffer("audio_num_tokens", 4, "int32"),
        buffer("audio_generation", 8, "int64"),
        buffer("audio_token_indices", 4096, "int32"),
    ];
    ember_core::LoadPlan {
        reservations: Vec::new(),
        allocations: Vec::new(),
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 1,
        state_pool_bytes: 0,
        scheduler_buffers: 0,
        buffers,
        violations: Vec::new(),
        notes: Vec::new(),
    }
}

/// The real serving state `handle_request` needs, with no CUDA session.
pub(crate) fn replay_serving(with_audio: bool, tokens: &[u32], stopped: bool) -> Serving {
    let contracts = replay_contracts(with_audio);
    let (tokenizer, _ids) = replay_tokenizer();
    let chat = crate::chat_frontend::ChatFrontend::select(None, "<|turn>model\n", None);
    assert!(chat.supports_images(), "replay frontend must admit media");
    assert!(chat.refusal().is_none(), "replay frontend must render");
    let render = ember_core::RenderOptions {
        enable_thinking: Some(false),
        style: chat.style,
        ..ember_core::RenderOptions::default()
    };
    Serving {
        s: SessionSlot::empty(),
        logprob_geometry: None,
        logprob_surface_error: None,
        prompt_logprob_surface: PromptLogprobSurface::Absent,
        logits_dump: None,
        grammar: None,
        contract: true,
        image_bounds: crate::contract_stage::image_bounds(&contracts).expect("replay image bounds"),
        image_geometry: crate::contract_stage::image_geometry(&contracts)
            .expect("replay image geometry"),
        audio_silence_rms: 0.0,
        contracts,
        namespace: "replay",
        model_id: "replay-model".to_string(),
        discovery_created: 0,
        max_tokens: 4096,
        page_table_reach: 0,
        sse_keepalive: std::time::Duration::ZERO,
        prefill_chunk: 128,
        prefill_attn: PrefillAttn::Auto,
        prefill_batch: PrefillBatch::Auto,
        prefill_batches: Vec::new(),
        cohort_logged: false,
        decode_attn: DecodeAttn::Auto,
        decode_step: DecodeStep::Package,
        decode_state_base: DecodeStateBase::Package,
        decode_wave: DecodeWave::Serial,
        decode_exclude: DecodeExclusions::default(),
        decode_step_refusals: std::collections::BTreeSet::new(),
        lane_attn_available: false,
        feature_slots: FeatureSlotPool::new(1),
        defaults: Defaults {
            max_new_tokens: None,
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            prefix_tokens: None,
        },
        cached: std::collections::VecDeque::new(),
        slot_lo: 1,
        slot_hi: 8,
        next_slot: 1,
        snapshot_row_lo: 1,
        snapshot_pages: Vec::new(),
        reserved_snapshots: std::collections::BTreeSet::new(),
        generations: std::collections::HashMap::new(),
        last_admitted_epoch: std::collections::HashMap::new(),
        prefix_boot: None,
        prefix_hook: ServingPrefixHook::new(),
        prefix_seq: 0,
        cache_epoch: std::time::Instant::now(),
        #[cfg(test)]
        cache_now_override: None,
        page_tokens: 16,
        eos: Vec::new(),
        allow_ignore_eos: false,
        allow_test_requests: false,
        greedy: false,
        api_key: None,
        cors_origins: Vec::new(),
        files: files::FileStore::default(),
        prefix_cache: false,
        session_cache: false,
        mtp: false,
        mtp_catalog: None,
        mtp_policy: crate::mtp_serve::VerificationPolicy::default(),
        mtp_costs: crate::mtp_serve::DenseFallbackPolicy::default(),
        mtp_wide_profile: None,
        mtp_acceptance: crate::mtp_serve::AcceptanceEstimate::default(),
        mtp_round_costs: crate::mtp_serve::RoundCosts::new(),
        mtp_calibration: None,
        measured_round_costs: crate::mtp_serve::RoundCosts::new(),
        online_wide: None,
        spec_round: None,
        wide_round: None,
        legacy_round: None,
        fallback_round: false,
        stretch_step: 0,
        stretch_steps: 1,
        projected_wide: None,
        graph_builds: 0,
        mtp_forecast_prior: (0..7).map(|depth| 0.5f32.powi(depth + 1)).collect(),
        mtp_forecast_observed: false,
        mtp_confidence: false,
        spec_stage_us: 0,
        spec_sync_us: 0,
        spec_read_us: 0,
        prefill_split: 64,
        max_batch: 1,
        decode_costs: crate::decode_cover::CoverCosts::new(),
        deterministic: false,
        diagnostic_forced_decode: false,
        state_block_rows: 1,
        step_log: None,
        step_timeline: None,
        timeline_launch: std::cell::Cell::new(None),
        timeline_gate_ns: std::cell::Cell::new(0),
        timeline_events_ok: std::cell::Cell::new(false),
        retired_timeline_end: None,
        decode_graph: Some("decode1".to_string()),
        dense_inflight: None,
        spec_ready_at: None,
        spec_idle: IdleWindow::default(),
        round_trace: None,
        dense_launch_graphs: std::collections::BTreeMap::new(),
        prepared_step_plan: None,
        spec_staged: None,
        spec_fenced: Vec::new(),
        spec_boundary_waits: SpecBoundaryWaits::default(),
        spec_inflight: false,
        spec_inflight_round: None,
        spec_queue: Default::default(),
        spec_upload_stream: None,
        spec_consumer_event: None,
        spec_upload_event: None,
        spec_frame_probe: std::collections::BTreeMap::new(),
        spec_next_step: None,
        spec_next_pool: std::collections::BTreeSet::new(),
        spec_boundary_prepares: 0,
        spec_post_sync_tail: PostSyncTail::default(),
        spec_prepared_step_used: false,
        spec_post_sync_start: None,
        spec_frames_built_during_flight: 0,
        spec_frames_built_after_sync: 0,
        spec_post_sync_reads: 0,
        spec_post_sync_launches: 0,
        retired_launches: Vec::new(),
        abandoned_launch: false,
        stop_disposition: false,
        launch_fingerprint: None,
        current_plan: None,
        planned_prefill_slots: std::collections::BTreeSet::new(),
        prepared_joins: Vec::new(),
        join_preadmit: false,
        pre_admitting: false,
        generation: crate::launch_plan::UNTAGGED_GENERATION,
        rank: 0,
        world: false,
        #[cfg(test)]
        test_world: None,
        #[cfg(test)]
        prefix_refusal_log: Vec::new(),
        #[cfg(test)]
        join_cohorts: Vec::new(),
        #[cfg(test)]
        prefill_turns: Vec::new(),
        #[cfg(test)]
        deferred_drain_at: None,
        #[cfg(test)]
        scripted_decode: false,
        #[cfg(test)]
        scripted_dense_us: 0,
        scripted_sigint_at_step: None,
        #[cfg(test)]
        test_lookahead_session: None,
        plan_seq: 0,
        admission_mode: crate::continuous::AdmissionMode::Wave,
        admission_prefill_chunk: 1024,
        admission_join_active: false,
        decode_shared_sampling: false,
        submission: 0,
        backed: Some(BackedPages {
            pages: 64,
            page_bytes: 1024,
        }),
        kv_pool: None,
        hygiene: KvHygiene::Off,
        kv_planes: Vec::new(),
        warm_restart: None,
        checkpoint_store: None,
        pages_cleared_on_reuse: 0,
        alias_pages_cleared: 0,
        context_dead: false,
        ple: None,
        engram_mode: crate::engram_delivery::EngramMode::Full,
        engram_delivery: None,
        metrics: Metrics::default(),
        metrics_snapshot: None,
        prefill_launches: 0,
        graph_uploads: 0,
        tokenizer: std::sync::Arc::new(tokenizer),
        prompt_tokens: std::cell::RefCell::new(Default::default()),
        lane_witness: LaneWitnessTable::default(),
        model_defaults: ModelDefaults::default(),
        world_pages: None,
        built: std::collections::BTreeMap::new(),
        names: vec!["prefill64".to_string(), "decode1".to_string()],
        request_ready: false,
        graphs_ready: std::sync::Arc::new(GraphSeedStatus::default()),
        template: ember_core::Frame::default(),
        stream: 0,
        readback_stream: 0,
        hash_va: None,
        table: None,
        cache: None,
        prefix: Vec::new(),
        prefix_tokens: None,
        render,
        chat,
        profile_seq: 0,
        scripted: Some(ScriptedRun {
            tokens: tokens.to_vec(),
            stopped,
            seen_images: 0,
            seen_audio_tokens: 0,
            prefill_graphs: Vec::new(),
            stage_prefill: false,
            cache_boundary: 0,
            prefill_rows: Vec::new(),
            prefill_publications: Vec::new(),
            prefill_errors: Vec::new(),
        }),
        plan_override: Some(replay_plan()),
        clear_probe: None,
    }
}

/// A boot-seeded ladder must make `ensure_built` a pure cache hit for every
/// width a valid first wave can launch. `replay_serving` has no CUDA session,
/// so a key miss would panic in `SessionSlot::deref`; reaching the seeded
/// executable proves the builder was never entered.
#[test]
fn every_captured_width_hits_the_boot_seeded_cache_without_building() {
    let mut serving = replay_serving(false, &[], false);
    for width in [2usize, 4, 8, 16, 32] {
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                pending_token: None,
                name: format!("decode{width}"),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            });
    }
    let rungs = crate::decode_ladder::rungs(&serving.contracts.model, 32, DecodeWave::Batched);
    assert_eq!(
        rungs.iter().map(|rung| rung.width).collect::<Vec<_>>(),
        vec![1, 2, 4, 8, 16, 32]
    );
    let buckets = crate::decode_ladder::boot_buckets(serving.contracts.max_sequence_tokens);
    // These graphs have no split/combine nodes, so every bucket has the
    // same empty plan and the boot seeds all of them.
    let plans = vec![crate::decode_ladder::BucketPlan::Empty; buckets.len()];
    let (build_index, seeded_buckets) =
        crate::decode_ladder::boot_plan(&buckets, &plans).expect("empty plans");
    assert_eq!(build_index, buckets.len() - 1);
    assert_eq!(seeded_buckets, buckets);
    let boot_pos = buckets[build_index];
    for rung in &rungs {
        let exec = 1_000 + rung.width as u64;
        // Use the production helper so the test and the boot cannot drift
        // on which live-row and bucket keys one executable covers.
        let boot = crate::decode_attn::Request::new(boot_pos, rung.live_rows[0]);
        for key in crate::decode_ladder::rung_keys(
            &rung.name,
            Some(boot),
            &rung.live_rows,
            &seeded_buckets,
        ) {
            serving.built.insert(key, exec);
        }
    }
    for lanes in 1..=32usize {
        // A wide wave launches as the package's exact widths, not as one
        // wider graph. Drive the same groups the serving path selects.
        for group in dense_graph_groups(&serving.contracts.model, lanes) {
            let name = decode_graph_for(&serving.contracts.model, group).expect("a decode graph");
            let width: usize = name
                .trim_start_matches("decode")
                .parse()
                .expect("numeric width");
            for bucket in &seeded_buckets {
                let request = crate::decode_attn::Request::new(*bucket, group);
                let exec = serving
                    .ensure_built(&name, false, Some(request), None)
                    .expect("a boot-seeded ladder hit");
                assert_eq!(
                    exec,
                    1_000 + width as u64,
                    "no cold build for {name} at {group} lanes in bucket {bucket}"
                );
            }
        }
    }
}

/// The restore pre-build seeds exactly the key the resume ladder's first
/// launch reads. `replay_serving` has no CUDA session, so a key miss in
/// `ensure_built` would panic in `SessionSlot::deref` when the builder
/// ran; returning the seeded executable proves the request path never
/// rebuilds what the boot instantiated.
#[test]
fn the_restore_prebuild_key_is_the_one_the_resume_launch_reads() {
    let mut serving = replay_serving(false, &[], false);
    serving.prefix_cache = true;
    serving
        .contracts
        .model
        .graphs
        .push(ember_core::GraphContract {
            pending_token: None,
            name: "restore1".to_string(),
            kind: crate::contract_stage::kind::RESTORE,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        });
    let name = serving
        .restore_prebuild_target()
        .expect("a prefix-cache boot names its restore graph");
    assert_eq!(name, "restore1");
    // Seed the key exactly as the boot does, then read it back through the
    // production lookup the first resume takes: the restore launch reaches
    // `ensure_built` with no lane attention, no decode plan and no owned
    // rows (`prefill_launch`).
    let key = serving.restore_launch_key(&name);
    assert_eq!(key, "restore1");
    serving.built.insert(key, 7_001);
    let exec = serving
        .ensure_built(&name, false, None, None)
        .expect("the boot-seeded restore graph");
    assert_eq!(exec, 7_001, "the resume launch rebuilt the restore graph");
    // An MTP boot restores through `mtp_prefill_launch`, which reaches the
    // same graph with the same lane-less lookup; the seed key must agree
    // there too, or that boot pays the build inside its first cached turn.
    serving.mtp = true;
    assert_eq!(serving.restore_launch_key(&name), "restore1");
    serving.built.insert("restore1".to_string(), 7_002);
    let exec = serving
        .ensure_built(&name, false, None, None)
        .expect("the boot-seeded MTP restore graph");
    assert_eq!(
        exec, 7_002,
        "the MTP resume launch rebuilt the restore graph"
    );
}

/// The pre-build only exists where restores do: `--prefix-cache` (which
/// `--session-cache` implies), a contract boot, and a package that declares
/// a restore graph. `--mtp` is not a refusal: an MTP lane stores and
/// restores its publisher-resume row (`storable_span`, `prefix_store`) and
/// its resume ladder stages the same restore graph. Every other boot keeps
/// the lazy first-use build, exactly as before.
#[test]
fn the_restore_prebuild_targets_only_restoring_boots() {
    let mut serving = replay_serving(false, &[], false);
    // No restore graph: nothing to pre-instantiate even with the cache on.
    serving.prefix_cache = true;
    assert_eq!(serving.restore_prebuild_target(), None);
    serving
        .contracts
        .model
        .graphs
        .push(ember_core::GraphContract {
            pending_token: None,
            name: "restore1".to_string(),
            kind: crate::contract_stage::kind::RESTORE,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        });
    assert_eq!(
        serving.restore_prebuild_target(),
        Some("restore1".to_string())
    );
    // An MTP boot stores and restores through the same rung, so it seeds.
    serving.mtp = true;
    assert_eq!(
        serving.restore_prebuild_target(),
        Some("restore1".to_string())
    );
    // A boot without any prefix cache cannot hit at all.
    serving.mtp = false;
    serving.prefix_cache = false;
    assert_eq!(serving.restore_prebuild_target(), None);
    // Only a contract boot runs the resume ladder that reads the seed.
    serving.prefix_cache = true;
    serving.contract = false;
    assert_eq!(serving.restore_prebuild_target(), None);
}

/// The joiner ladder's rungs are exactly the package's plain PREFILL
/// buckets whose own name is at or under the admission cap, and only a
/// continuous boot has any: the wave path keeps the boot chunk everywhere,
/// so there is no capped ladder to pre-instantiate. The `-no-mtp` twins are
/// not the capped ladder's names while plain rungs exist, so they are not
/// seeded (doubling the boot's resident graphs for nothing), and a cap above
/// `MAX_SEEDED_PREFILL_CHUNK` does not widen the set: the reference
/// package's wide rungs are the ones records as never finishing
/// instantiation, so they stay on the lazy first-use path.
#[test]
fn the_joiner_ladder_names_the_capped_prefill_buckets_of_continuous_boots() {
    let mut serving = replay_serving(false, &[], false);
    let prefill = |name: &str| ember_core::GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind: crate::contract_stage::kind::PREFILL,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    };
    for name in [
        "prefill128",
        "prefill512",
        "prefill1024",
        "prefill4096",
        "prefill128-no-mtp",
        "prefill1024-no-mtp",
    ] {
        serving.contracts.model.graphs.push(prefill(name));
    }
    // The replay package's own prefill64 sits under every cap here.
    // A wave boot names nothing: no lane of it runs under the cap.
    serving.admission_mode = crate::continuous::AdmissionMode::Wave;
    assert!(serving.joiner_prefill_ladder().is_empty());
    serving.admission_mode = crate::continuous::AdmissionMode::Continuous;
    serving.admission_prefill_chunk = 1024;
    assert_eq!(
        serving.joiner_prefill_ladder(),
        vec![
            (64, "prefill64".to_string()),
            (128, "prefill128".to_string()),
            (512, "prefill512".to_string()),
            (1024, "prefill1024".to_string()),
        ],
        "the capped ladder's rungs are the plain prefill buckets at or under the cap"
    );
    serving.admission_prefill_chunk = 128;
    assert_eq!(
        serving.joiner_prefill_ladder(),
        vec![
            (64, "prefill64".to_string()),
            (128, "prefill128".to_string()),
        ]
    );
    serving.admission_prefill_chunk = 4096;
    assert_eq!(
        serving
            .joiner_prefill_ladder()
            .iter()
            .map(|(_, name)| name.as_str())
            .collect::<Vec<_>>(),
        vec!["prefill64", "prefill128", "prefill512", "prefill1024"],
        "a cap above the seed bound must not widen the set: the twins and the \
             2,048-and-wider rungs stay lazy"
    );
}

/// The speculative ladder's target set, pinned against the measured gb202
/// catalog: the one-lane family a serving round can launch, under the
/// resolved policy's width ceiling and verification budget.
#[test]
fn the_speculative_ladder_targets_the_one_lane_family_of_an_mtp_boot() {
    let mut serving = replay_serving(false, &[], false);
    // A --no-mtp boot (or a package whose preflight refused) holds no
    // catalog and must keep every speculative graph lazy.
    assert!(
        serving.speculative_ladder().is_empty(),
        "a boot without an MTP catalog seeds nothing"
    );
    serving.mtp = true;
    let catalog = mtp_seam_catalog();
    serving.mtp_policy = mtp_seam_policy(&catalog);
    serving.mtp_catalog = Some(catalog.clone());
    // The default policy's ceiling is the catalog's own max width, so the
    // family is every graph at the narrowest batch — exactly the shapes a
    // one-lane wave can launch — and nothing from a wider, padded batch.
    let narrowest = catalog
        .graphs()
        .iter()
        .map(|named| named.graph.batch)
        .min()
        .expect("the fixture declares speculative graphs");
    let expected: Vec<String> = catalog
        .graphs()
        .iter()
        .filter(|named| named.graph.batch == narrowest)
        .map(|named| named.name.clone())
        .collect();
    assert_eq!(serving.speculative_ladder(), expected);
    // A lower draft ceiling keeps exactly the shapes under it.
    serving.mtp_policy.draft_tokens = 2;
    assert_eq!(
        serving.speculative_ladder(),
        vec![
            "speculative1x1".to_string(),
            "speculative1x2".to_string(),
            "speculative1x3".to_string()
        ],
        "the width ceiling keeps the shapes above it lazy"
    );
    // A verification budget is a load-time catalog filter here too: an
    // over-budget shape stays lazy even under the full draft ceiling.
    serving.mtp_policy.draft_tokens = catalog.max_drafts();
    serving.mtp_policy.max_verification_tokens = 3;
    assert_eq!(
        serving.speculative_ladder(),
        vec![
            "speculative1x1".to_string(),
            "speculative1x2".to_string(),
            "speculative1x3".to_string()
        ],
        "an over-budget packed capacity stays lazy"
    );
    // A zero draft limit pins the boot to the width-one continuation.
    serving.mtp_policy.max_verification_tokens = 0;
    serving.mtp_policy.draft_tokens = 0;
    assert_eq!(
        serving.speculative_ladder(),
        vec!["speculative1x1".to_string()],
        "a zero draft limit seeds only the width-one continuation"
    );
}

/// The speculative seed's key is exactly the key the first speculative
/// round's `ensure_built` asks for, so that round never instantiates.
///
/// Before the seed, `built` held no speculative key on any boot: the
/// first speculative request after an `--mtp` boot entered the builder
/// inside its own round, the +0.419–0.891 s one-time term over its
/// steady-round model. `replay_serving` has no
/// CUDA session, so a key miss in `ensure_built` would panic in
/// `SessionSlot::deref` when the builder ran; every graph returning its
/// seeded executable proves the round finds the boot's graph and never
/// rebuilds it.
#[test]
fn the_first_speculative_round_hits_the_boot_seeded_cache_without_building() {
    let mut serving = replay_serving(false, &[], false);
    serving.mtp = true;
    let catalog = mtp_seam_catalog();
    serving.mtp_policy = mtp_seam_policy(&catalog);
    serving.mtp_catalog = Some(catalog);
    // Seed exactly as the boot does: every family graph under the launch
    // key the request path reads.
    let family = serving.speculative_ladder();
    assert!(
        family.contains(&"speculative1x6".to_string()),
        "the fixture's widest one-lane shape is in the seeded family"
    );
    for (index, name) in family.iter().enumerate() {
        let key = serving.speculative_launch_key(name);
        assert_eq!(key, *name, "a speculative launch reads the bare name");
        serving
            .built
            .insert(key, 7_100 + u64::try_from(index).expect("index"));
    }
    // Both spec launch sites (`run_mtp` and `stage_spec_wave`) reach
    // `ensure_built` with no lane attention, no decode plan and no owned
    // rows; this lookup is the first speculative round's.
    for (index, name) in family.iter().enumerate() {
        let exec = serving
            .ensure_built(name, false, None, None)
            .unwrap_or_else(|error| panic!("{name} left the boot-seeded cache: {error:#}"));
        assert_eq!(
            exec,
            7_100 + u64::try_from(index).expect("index"),
            "{name}: the first speculative round rebuilt the graph"
        );
    }
    // The shifted state base marker cannot decorate a speculative key on
    // the boots that launch them: `--mtp` turns the marker off in the key
    // both the request and this seed compute.
    serving.decode_state_base = DecodeStateBase::Shift;
    for name in &family {
        assert_eq!(
            serving.speculative_launch_key(name),
            *name,
            "an --mtp boot never decorates a speculative key"
        );
    }
}

/// The joiner seed's key is exactly the key the capped launch's
/// `ensure_built` asks for, in both shapes the lane selector produces.
/// `replay_serving` has no CUDA session, so a key miss in `ensure_built`
/// would panic in `SessionSlot::deref` when the builder ran; returning the
/// seeded executable proves the first capped join never rebuilds what the
/// boot instantiated.
#[test]
fn the_joiner_ladder_seeds_the_keys_the_capped_launch_reads() {
    let mut serving = replay_serving(false, &[], false);
    serving.admission_mode = crate::continuous::AdmissionMode::Continuous;
    serving.admission_prefill_chunk = 64;
    let name = "prefill64";
    // The production selector the joiner's `prefill_launch` runs: lane
    // attention for a package that declares it, the plain form without.
    for lane_attn_available in [false, true] {
        serving.lane_attn_available = lane_attn_available;
        let lane = lane_prefill_selected(
            serving.lane_attn_available,
            serving.prefill_attn,
            true,
            name,
        );
        let key = serving.joiner_prefill_launch_key(name);
        assert_eq!(
            key,
            if lane {
                format!("{name}#lane")
            } else {
                name.to_string()
            },
            "the seed key must spell the launch's key"
        );
        serving.built.insert(key, 9_001);
        let exec = serving
            .ensure_built(name, lane, None, None)
            .expect("the boot-seeded joiner rung");
        assert_eq!(
            exec, 9_001,
            "the capped launch rebuilt a rung the boot seeded (lane={lane})"
        );
    }
}

/// A package that ships no plain prefill rung (the Qwen3-0.6B dense shape)
/// seeds its `-no-mtp` twins: `prefill_buckets`' fallback is the capped
/// ladder's own bucket list, and the launch reads the same names and keys.
#[test]
fn a_twins_only_package_seeds_the_rungs_its_capped_ladder_launches() {
    let mut serving = replay_serving(false, &[], false);
    serving
        .contracts
        .model
        .graphs
        .retain(|graph| graph.kind != crate::contract_stage::kind::PREFILL);
    for name in ["prefill64-no-mtp", "prefill128-no-mtp"] {
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                pending_token: None,
                name: name.to_string(),
                kind: crate::contract_stage::kind::PREFILL,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            });
    }
    serving.admission_mode = crate::continuous::AdmissionMode::Continuous;
    serving.admission_prefill_chunk = 1024;
    assert_eq!(
        serving.joiner_prefill_ladder(),
        vec![
            (64, "prefill64-no-mtp".to_string()),
            (128, "prefill128-no-mtp".to_string()),
        ],
        "with no plain rung the twin is the ladder's bucket, so it is seeded"
    );
    for lane_attn_available in [false, true] {
        serving.lane_attn_available = lane_attn_available;
        let name = "prefill64-no-mtp";
        let lane = lane_prefill_selected(
            serving.lane_attn_available,
            serving.prefill_attn,
            true,
            name,
        );
        let key = serving.joiner_prefill_launch_key(name);
        serving.built.insert(key, 9_002);
        let exec = serving
            .ensure_built(name, lane, None, None)
            .expect("the boot-seeded twins-only rung");
        assert_eq!(
            exec, 9_002,
            "the capped launch rebuilt a twins-only rung the boot seeded (lane={lane})"
        );
    }
}

/// A rung can serve several live-row counts: on a package with no narrower
/// width, `decode4` is selected for one, two and three lanes as well as
/// four. Every one of those keys must be a boot hit; seeding only the first
/// row leaves a sparse package's short first waves on the lazy builder.
#[test]
fn every_live_row_of_a_sparse_rung_hits_the_boot_seeded_cache_without_building() {
    let mut serving = replay_serving(false, &[], false);
    serving
        .contracts
        .model
        .graphs
        .retain(|graph| !graph.name.starts_with("decode"));
    serving
        .contracts
        .model
        .graphs
        .push(ember_core::GraphContract {
            pending_token: None,
            name: "decode4".to_string(),
            kind: 5,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        });
    serving.max_batch = 4;
    serving.decode_graph = Some("decode4".to_string());

    let rungs = crate::decode_ladder::rungs(
        &serving.contracts.model,
        serving.max_batch,
        serving.decode_wave,
    );
    assert_eq!(rungs.len(), 1);
    assert_eq!(rungs[0].name, "decode4");
    assert_eq!(rungs[0].live_rows, vec![1, 2, 3, 4]);

    let buckets = crate::decode_ladder::boot_buckets(serving.contracts.max_sequence_tokens);
    // These graphs have no split/combine nodes, so every bucket has the
    // same empty plan and the boot seeds all of them.
    let plans = vec![crate::decode_ladder::BucketPlan::Empty; buckets.len()];
    let (build_index, seeded_buckets) =
        crate::decode_ladder::boot_plan(&buckets, &plans).expect("empty plans");
    let boot_pos = buckets[build_index];
    let boot = crate::decode_attn::Request::new(boot_pos, rungs[0].live_rows[0]);
    for key in crate::decode_ladder::rung_keys(
        &rungs[0].name,
        Some(boot),
        &rungs[0].live_rows,
        &seeded_buckets,
    ) {
        serving.built.insert(key, 1_004);
    }

    for lanes in 1..=serving.max_batch {
        for group in dense_graph_groups(&serving.contracts.model, lanes) {
            assert_eq!(group, lanes, "a lone decode4 keeps its live row count");
            for bucket in &seeded_buckets {
                let request = crate::decode_attn::Request::new(*bucket, group);
                let exec = serving
                    .ensure_built("decode4", false, Some(request), None)
                    .expect("a boot-seeded sparse-rung hit");
                assert_eq!(
                    exec, 1_004,
                    "no cold build for decode4 at {group} lanes in bucket {bucket}"
                );
            }
        }
    }
}

pub(crate) fn run_handle_request(
    serving: &mut Serving,
    path: &str,
    body: serde_json::Value,
) -> String {
    run_handle_request_with_headers(serving, path, body, "")
}

/// The production handler with a caller-chosen header block, used to drive
/// the world front's `X-Ember-Request-Stamp` without a world.
pub(crate) fn run_handle_request_with_headers(
    serving: &mut Serving,
    path: &str,
    body: serde_json::Value,
    headers: &str,
) -> String {
    let body = serde_json::to_vec(&body).expect("request json");
    run_handle_request_raw(serving, "POST", path, body, headers)
}

/// Drive the production handler with exact body bytes, method and header
/// block. `RequestReader` chunk framing is tested in `serve::front`; this
/// seam exercises content decoding and route/method decisions.
pub(crate) fn run_handle_request_raw(
    serving: &mut Serving,
    method: &str,
    path: &str,
    body: Vec<u8>,
    headers: &str,
) -> String {
    let (mut conn, client) = pair();
    serving
        .handle_request(
            &mut conn,
            method.to_string(),
            path.to_string(),
            body,
            headers.to_string(),
            None,
        )
        .expect("handle_request");
    drop(conn);
    read_reply(client)
}

/// Collect every `id`/`item_id`/`call_id`/`created`/`created_at` value the
/// renderers put in a buffered body, an NDJSON stream, or SSE frames.
pub(crate) fn minted_values(body: &str) -> Vec<String> {
    fn walk(value: &serde_json::Value, out: &mut Vec<String>) {
        match value {
            serde_json::Value::Object(map) => {
                for (key, value) in map {
                    if matches!(
                        key.as_str(),
                        "id" | "item_id" | "call_id" | "created" | "created_at"
                    ) {
                        out.push(format!("{key}={value}"));
                    }
                    walk(value, out);
                }
            }
            serde_json::Value::Array(items) => {
                for value in items {
                    walk(value, out);
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(body.trim()) {
        walk(&value, &mut out);
        return out;
    }
    let lines: Vec<&str> = body
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    if !lines.is_empty()
        && lines
            .iter()
            .all(|line| serde_json::from_str::<serde_json::Value>(line).is_ok())
    {
        for line in lines {
            walk(
                &serde_json::from_str::<serde_json::Value>(line).expect("a JSON line"),
                &mut out,
            );
        }
        return out;
    }
    for block in body.split("\n\n") {
        for line in block.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                continue;
            }
            if let Ok(value) = serde_json::from_str::<serde_json::Value>(data) {
                walk(&value, &mut out);
            }
        }
    }
    out
}

/// A front-assigned stamp is the sole source of every minted id and
/// wall-clock: independent rank runs render the same values, including the
/// nested Responses item id and the Ollama `created_at`.
#[test]
fn a_shared_front_stamp_makes_every_route_render_the_same_ids() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = "hi".chars().map(|ch| ids[&ch]).collect();
    let headers = "X-Ember-Request-Stamp: 1.abcdef\nanthropic-version: 2023-06-01\n";
    let cases = [
        (
            "/v1/chat/completions",
            serde_json::json!({
                "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8
            }),
            vec!["id=\"chatcmpl-ember-abcdef\"", "created=1"],
        ),
        (
            "/v1/completions",
            serde_json::json!({"prompt": "hi", "max_tokens": 8}),
            vec!["id=\"cmpl-ember-abcdef\"", "created=1"],
        ),
        (
            "/v1/responses",
            serde_json::json!({"input": "hi", "max_output_tokens": 8}),
            vec![
                "id=\"resp-ember-abcdef\"",
                "created_at=1",
                "id=\"item_resp-ember-abcdef_0\"",
            ],
        ),
        (
            "/v1/messages",
            serde_json::json!({
                "model": "replay-model", "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}]
            }),
            vec!["id=\"msg-ember-abcdef\""],
        ),
        (
            "/api/chat",
            serde_json::json!({
                "model": "replay-model",
                "messages": [{"role": "user", "content": "hi"}]
            }),
            vec!["created_at=\"1970-01-01T00:00:01.000000000Z\""],
        ),
        (
            "/api/generate",
            serde_json::json!({"model": "replay-model", "prompt": "hi"}),
            vec!["created_at=\"1970-01-01T00:00:01.000000000Z\""],
        ),
    ];
    for (path, mut body, expected) in cases {
        for stream in [false, true] {
            body["stream"] = serde_json::json!(stream);
            let mut first = replay_serving(false, &tokens, true);
            let mut second = replay_serving(false, &tokens, true);
            let first_reply =
                run_handle_request_with_headers(&mut first, path, body.clone(), headers);
            let second_reply =
                run_handle_request_with_headers(&mut second, path, body.clone(), headers);
            let (status, first_body) = first_reply
                .split_once("\r\n\r\n")
                .expect("headers and body");
            assert!(
                status.starts_with("HTTP/1.1 200"),
                "{path} stream={stream}: {first_reply}"
            );
            let (_, second_body) = second_reply.split_once("\r\n\r\n").expect("headers");
            let first_minted = minted_values(first_body);
            let second_minted = minted_values(second_body);
            assert!(
                !first_minted.is_empty(),
                "{path} stream={stream}: no minted fields in {first_body}"
            );
            assert_eq!(
                first_minted, second_minted,
                "{path} stream={stream}: the shared stamp must render deterministic ids"
            );
            for value in &expected {
                assert!(
                    first_minted.iter().any(|entry| entry == value),
                    "{path} stream={stream}: {value} missing from {first_minted:?}"
                );
            }
        }
    }

    // Without the header a direct client keeps the arrival-time mint, not
    // the front's token.
    let mut direct = replay_serving(false, &tokens, true);
    let reply = run_handle_request(
        &mut direct,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8
        }),
    );
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    assert!(
        !minted_values(body)
            .iter()
            .any(|entry| entry == "id=\"chatcmpl-ember-abcdef\""),
        "a direct client must not adopt the world front's stamp: {body}"
    );
}

/// The direct-client mint reads this process's clock at each mint site and
/// never adopts a fixed front token. That is the pre-stamp contract, so a
/// single-rank boot's ids and `created` stay byte-identical to the base.
#[test]
fn a_direct_stamp_mints_at_each_call_site_like_the_base_helper() {
    let stamp = RequestStamp::from_headers("");
    assert_eq!(stamp.fixed, None, "no header must be the direct mint");
    let before = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let (id, created) = stamp.request_id("chatcmpl");
    let after = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    assert!(id.starts_with("chatcmpl-ember-"), "{id}");
    assert!(
        id.trim_start_matches("chatcmpl-ember-")
            .bytes()
            .all(|b| b.is_ascii_hexdigit()),
        "{id}"
    );
    assert!(
        before <= created && created <= after,
        "direct created={created} outside [{before}, {after}]"
    );

    let fixed =
        RequestStamp::parse("X-Ember-Request-Stamp: 1.abcdef\n").expect("a valid front stamp");
    assert_eq!(
        fixed.request_id("chatcmpl"),
        ("chatcmpl-ember-abcdef".to_string(), 1)
    );
    assert_eq!(fixed.id("chatcmpl"), "chatcmpl-ember-abcdef");
    assert_eq!(fixed.created(), 1);
}

/// A client-chosen stamp with a `created` that
/// cannot be a `SystemTime` must not panic the production request path.
/// `parse` rejects it and the route falls back to the direct mint.
#[test]
fn a_client_stamp_with_an_overflowing_created_falls_back_to_the_direct_mint() {
    assert_eq!(
        RequestStamp::parse("X-Ember-Request-Stamp: ffffffffffffffff.abcdef\n"),
        None,
        "a seconds value that overflows UNIX_EPOCH is not a front identity"
    );
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = "hi".chars().map(|ch| ids[&ch]).collect();
    let mut serving = replay_serving(false, &tokens, true);
    let reply = run_handle_request_with_headers(
        &mut serving,
        "/api/chat",
        serde_json::json!({
            "model": "replay-model",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": false
        }),
        "X-Ember-Request-Stamp: ffffffffffffffff.abcdef\n",
    );
    let (status, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    assert!(status.starts_with("HTTP/1.1 200"), "{reply}");
    let created_at = serde_json::from_str::<serde_json::Value>(body).expect("an Ollama JSON body")
        ["created_at"]
        .as_str()
        .expect("created_at")
        .to_string();
    assert_ne!(
        created_at, "1970-01-01T00:00:01.000000000Z",
        "the rejected header must not reach the renderer: {body}"
    );
}

pub(crate) fn response_body(reply: &str) -> serde_json::Value {
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    serde_json::from_str(body).expect("a JSON body")
}

pub(crate) fn sse_frames(reply: &str) -> Vec<serde_json::Value> {
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    body.split("\n\n")
        .filter_map(|frame| frame.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("an SSE JSON frame"))
        .collect()
}

/// Parse a protocol stream's named SSE events, in publication order.
///
/// Anthropic and Responses frames carry both an `event:` name and a JSON
/// `data:` payload; unlike `sse_frames` the name is part of the shape a
/// client reads, so a test that orders two events needs it.
pub(crate) fn named_sse_events(reply: &str) -> Vec<(String, serde_json::Value)> {
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    body.split("\n\n")
        .filter(|block| !block.trim().is_empty())
        .map(|block| {
            let mut event = None;
            let mut data = None;
            for line in block.lines() {
                if let Some(name) = line.strip_prefix("event: ") {
                    event = Some(name.to_string());
                } else if let Some(payload) = line.strip_prefix("data: ") {
                    data = Some(payload.to_string());
                }
            }
            (
                event.expect("a named event"),
                serde_json::from_str(&data.expect("an event payload")).expect("event JSON"),
            )
        })
        .collect()
}

pub(crate) fn sse_content(frames: &[serde_json::Value]) -> String {
    frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect()
}

/// The legacy completions stream carries `choices[].text`, not chat's
/// `delta.content`; concatenate the per-choice delta text.
pub(crate) fn sse_completion_text(frames: &[serde_json::Value]) -> String {
    frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["text"].as_str())
        .collect()
}

pub(crate) fn sse_finish(frames: &[serde_json::Value]) -> Option<&str> {
    frames.iter().rev().find_map(|frame| {
        frame["choices"][0]["finish_reason"]
            .as_str()
            .filter(|reason| !reason.is_empty())
    })
}

/// Buffered and streamed bodies for one scripted production request. Both
/// runs use the same `Serving` and the same production `handle_request`.
pub(crate) fn handle_buffered_and_stream(
    serving: &mut Serving,
    path: &str,
    mut body: serde_json::Value,
) -> (
    serde_json::Value,
    String,
    Option<String>,
    Vec<serde_json::Value>,
) {
    let buffered = response_body(&run_handle_request(serving, path, body.clone()));
    body["stream"] = serde_json::json!(true);
    let streamed = run_handle_request(serving, path, body);
    let frames = sse_frames(&streamed);
    let content = sse_content(&frames);
    let finish = sse_finish(&frames).map(str::to_string);
    (buffered, content, finish, frames)
}

#[test]
fn production_handle_request_empty_stop_is_a_named_400() {
    // `helios/src/server/stops.rs:63-72`: an empty stop string is not a
    // stop; the official request is 400, not an immediate cut at byte 0.
    let (tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S", "T", "O", "P"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    for stop in [
        serde_json::json!(""),
        serde_json::json!(["", "STOP"]),
        serde_json::json!(["STOP", ""]),
    ] {
        let mut serving = replay_serving(false, &tokens, true);
        let reply = run_handle_request(
            &mut serving,
            "/v1/chat/completions",
            serde_json::json!({
                "messages": [{"role": "user", "content": "hi"}],
                "stop": stop.clone(),
                "max_tokens": 8
            }),
        );
        assert!(reply.starts_with("HTTP/1.1 400"), "{stop:?}: {reply}");
        assert!(
            reply.contains("stop allows at most four nonempty strings"),
            "{stop:?}: {reply}"
        );
    }
    let _ = tokenizer;
}

#[test]
fn production_handle_request_more_than_four_or_oversized_stops_is_a_400() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S", "T", "O", "P"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_serving(false, &tokens, true);
    for stop in [
        serde_json::json!(["a", "b", "c", "d", "e"]),
        serde_json::json!(["a".repeat(4097)]),
    ] {
        let reply = run_handle_request(
            &mut serving,
            "/v1/chat/completions",
            serde_json::json!({
                "messages": [{"role": "user", "content": "hi"}],
                "stop": stop,
                "max_tokens": 8
            }),
        );
        assert!(reply.starts_with("HTTP/1.1 400"), "{reply}");
        assert!(
            reply.contains("stop allows at most four nonempty strings"),
            "{reply}"
        );
    }
}

pub(crate) fn response_headers(reply: &str) -> &str {
    reply.split_once("\r\n\r\n").expect("headers").0
}

/// Whether a response carries any CORS grant at all. The tests assert the
/// header's absence, not only a status, because a browser refuses on the
/// missing header even when the server answered.
pub(crate) fn has_cors_grant(reply: &str) -> bool {
    response_headers(reply).lines().any(|line| {
        line.to_ascii_lowercase()
            .starts_with("access-control-allow-")
    })
}

#[test]
fn gzip_and_other_official_request_encodings_reach_the_route() {
    // Expected statuses and messages: `helios/src/server/http.rs:70-107`.
    // The body is decoded before JSON parsing, so a valid gzip chat body is
    // the same request as its identity spelling.
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = vec![ids[&'h'], ids[&'i']];
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4
    });
    let encoded = serde_json::to_vec(&body).expect("json");
    let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    use std::io::Write;
    gzip.write_all(&encoded).expect("gzip");
    let gzip = gzip.finish().expect("gzip finish");
    let mut serving = replay_serving(false, &tokens, true);
    let reply = run_handle_request_raw(
        &mut serving,
        "POST",
        "/v1/chat/completions",
        gzip,
        "Content-Encoding: gzip\r\n",
    );
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(reply.contains("chat.completion"), "{reply}");

    let reply = run_handle_request_raw(
        &mut serving,
        "POST",
        "/v1/chat/completions",
        encoded.clone(),
        "Content-Encoding: snappy\r\n",
    );
    assert!(reply.starts_with("HTTP/1.1 415"), "{reply}");
    assert!(reply.contains("unsupported Content-Encoding"), "{reply}");

    let reply = run_handle_request_raw(
        &mut serving,
        "POST",
        "/v1/chat/completions",
        b"not gzip".to_vec(),
        "Content-Encoding: gzip\r\n",
    );
    assert!(reply.starts_with("HTTP/1.1 400"), "{reply}");
    assert!(reply.contains("invalid compressed request"), "{reply}");
}

#[test]
fn chunked_gzip_request_is_decoded_by_the_front_and_the_route() {
    // The two layers compose: the front hands dispatch the decoded chunk
    // bytes and the header block; the handler then applies
    // `Content-Encoding: gzip`. Both sides cite the official transport
    // (`helios/src/server/http.rs:70-107,155-163`).
    use super::front::{Progress, RequestReader};
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = vec![ids[&'h'], ids[&'i']];
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4
    });
    let encoded = serde_json::to_vec(&body).expect("json");
    let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    use std::io::Write;
    gzip.write_all(&encoded).expect("gzip");
    let gzip = gzip.finish().expect("gzip finish");
    let mut raw = b"POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
                        Transfer-Encoding: chunked\r\nContent-Encoding: gzip\r\n\r\n"
        .to_vec();
    raw.extend_from_slice(format!("{:x}\r\n", gzip.len()).as_bytes());
    raw.extend_from_slice(&gzip);
    raw.extend_from_slice(b"\r\n0\r\n\r\n");
    let mut reader = RequestReader::new();
    let Progress::Complete(Some((method, path, body, headers))) =
        reader.feed(&raw).expect("chunked gzip request")
    else {
        panic!("the request must complete in one read");
    };
    let mut serving = replay_serving(false, &tokens, true);
    let reply = run_handle_request_raw(&mut serving, &method, &path, body, &headers);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(reply.contains("chat.completion"), "{reply}");
    assert!(
        response_headers(&reply)
            .lines()
            .any(|line| line.to_ascii_lowercase().starts_with("x-request-id: ")),
        "{reply}"
    );
}

#[test]
fn the_removed_chat_page_is_a_404() {
    // Ember is the API server: the page that used to answer `/index.html`
    // and `/favicon.ico` under `--webui` is gone with the flag, so these
    // paths are not routes at all (no invented 405 `Allow`).
    let (_tokenizer, ids) = replay_tokenizer();
    let mut serving = replay_serving(false, &ids.values().copied().collect::<Vec<_>>(), true);
    for path in ["/", "/index.html", "/favicon.ico"] {
        let reply = run_handle_request_raw(&mut serving, "GET", path, Vec::new(), "");
        assert!(reply.starts_with("HTTP/1.1 404"), "{path}: {reply}");
    }
    // With a bearer configured the bearer check answers first: the page's
    // exemption went with the page, so these are unauthorised like any
    // other path, and a browser without the key gets the typed body rather
    // than a route it could read.
    serving.api_key = Some("s3cr3t".to_string());
    for path in ["/", "/index.html", "/favicon.ico"] {
        let reply = run_handle_request_raw(&mut serving, "GET", path, Vec::new(), "");
        assert!(reply.starts_with("HTTP/1.1 401"), "{path}: {reply}");
    }
}

#[test]
fn cors_is_opt_in_and_preflights_only_listed_origins() {
    // Default off: an agent client sends no `Origin`, and an OPTIONS
    // request is not a route. Configuring an origin answers the browser
    // preflight for the headers chat-demo sends; an unlisted origin is
    // refused without a grant.
    let (_tokenizer, ids) = replay_tokenizer();
    let mut serving = replay_serving(false, &ids.values().copied().collect::<Vec<_>>(), true);
    let preflight = "Origin: http://ui.example\r\n\
                         Access-Control-Request-Method: POST\r\n\
                         Access-Control-Request-Headers: x-api-key,content-type,anthropic-beta\r\n";
    let off = run_handle_request_raw(
        &mut serving,
        "OPTIONS",
        "/v1/messages",
        Vec::new(),
        preflight,
    );
    assert!(off.starts_with("HTTP/1.1 405"), "{off}");
    assert!(!has_cors_grant(&off), "{off}");

    serving.cors_origins = vec!["http://ui.example".to_string()];
    let allowed = run_handle_request_raw(
        &mut serving,
        "OPTIONS",
        "/v1/messages",
        Vec::new(),
        preflight,
    );
    assert!(allowed.starts_with("HTTP/1.1 204"), "{allowed}");
    assert!(
            response_headers(&allowed)
                .lines()
                .any(|line| line
                    .eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")),
            "{allowed}"
        );
    let allow_headers = response_headers(&allowed).to_ascii_lowercase();
    for header in [
        "x-api-key",
        "content-type",
        "accept",
        "anthropic-version",
        "anthropic-beta",
        "authorization",
    ] {
        assert!(allow_headers.contains(header), "{header}: {allowed}");
    }
    assert!(
        response_headers(&allowed)
            .to_ascii_lowercase()
            .contains("access-control-allow-methods: get, head, post, delete, options"),
        "{allowed}"
    );

    let refused = run_handle_request_raw(
        &mut serving,
        "OPTIONS",
        "/v1/messages",
        Vec::new(),
        "Origin: http://other.example\r\n",
    );
    assert!(refused.starts_with("HTTP/1.1 403"), "{refused}");
    assert!(!has_cors_grant(&refused), "{refused}");
    // the refusal is the shared error envelope, not a bare status.
    let body = json_body(&refused);
    assert_eq!(body["error"]["code"], "cors_origin_refused", "{refused}");
    assert_eq!(body["error"]["type"], "invalid_request_error", "{refused}");
    assert_eq!(body["error"]["param"], serde_json::Value::Null, "{refused}");
}

#[test]
fn a_messages_stream_carries_cors_only_when_configured() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = vec![ids[&'h'], ids[&'i']];
    let mut serving = replay_serving(false, &tokens, true);
    let body = serde_json::json!({
        "model": "m",
        "max_tokens": 4,
        "stream": true,
        "messages": [{"role": "user", "content": "hi"}],
    });
    let headers = "Origin: http://ui.example\r\nanthropic-version: 2023-06-01\r\n";
    let off = run_handle_request_raw(
        &mut serving,
        "POST",
        "/v1/messages",
        serde_json::to_vec(&body).expect("json"),
        headers,
    );
    assert!(off.starts_with("HTTP/1.1 200"), "{off}");
    assert!(
        off.to_ascii_lowercase()
            .contains("content-type: text/event-stream"),
        "{off}"
    );
    assert!(!has_cors_grant(&off), "{off}");

    serving.cors_origins = vec!["http://ui.example".to_string()];
    let on = run_handle_request_raw(
        &mut serving,
        "POST",
        "/v1/messages",
        serde_json::to_vec(&body).expect("json"),
        headers,
    );
    assert!(on.starts_with("HTTP/1.1 200"), "{on}");
    assert!(
            response_headers(&on)
                .lines()
                .any(|line| line
                    .eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")),
            "{on}"
        );
    assert!(
        response_headers(&on)
            .lines()
            .any(|line| line.eq_ignore_ascii_case("Vary: Origin")),
        "{on}"
    );
}

/// Drive one `/v1/chat/completions` lane through the real batch seam.
///
/// `handle_batch_inner` builds the lane's `NetConn` from the row, so this
/// is the shape a `--world` boot always takes and a contract boot takes for
/// any wave of two or more jobs. Returns the client's whole response.
pub(crate) fn batch_chat_reply(
    tokens: &[u32],
    body: serde_json::Value,
    headers: &str,
    configure: impl FnOnce(&mut Serving),
) -> String {
    use std::sync::mpsc;

    let (server, client) = pair();
    let mut serving = replay_serving(false, tokens, false);
    serving.scripted_decode = true;
    configure(&mut serving);
    serving.begin_wave(1);
    let (_tx, work) = mpsc::channel::<Job>();
    let mut queue = crate::admission::Queue::new();
    serving
        .handle_batch(
            vec![BatchRow {
                stream: server.stream,
                method: "POST".to_string(),
                path: "/v1/chat/completions".to_string(),
                body: serde_json::to_vec(&body).expect("a chat body"),
                headers: headers.to_string(),
                enqueued_at: std::time::Instant::now(),
            }],
            &work,
            &mut queue,
            None,
        )
        .expect("one lane serves through the wave loop");
    read_reply(client)
}

/// The grant is a property of the request, and the batch seam answers on a
/// connection of its own: a listed `Origin` must reach the lane's JSON reply
/// and its typed refusal, not only the single path's. Before this, every
/// batched `/v1/chat/completions` answer — the only batchable route — was
/// written with no `Access-Control-Allow-Origin`, which a browser reports
/// as a network error.
#[test]
fn a_batch_lane_reply_carries_the_configured_cors_grant() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().expect("a char")])
        .collect();
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 2,
    });
    let listed = "Origin: http://ui.example\r\n";
    let reply = batch_chat_reply(&tokens, body.clone(), listed, |serving| {
        serving.cors_origins = vec!["http://ui.example".to_string()];
    });
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(
        response_headers(&reply).lines().any(|line| {
            line.eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")
        }),
        "{reply}"
    );
    assert!(
        response_headers(&reply)
            .lines()
            .any(|line| line.eq_ignore_ascii_case("Vary: Origin")),
        "{reply}"
    );

    // An unlisted origin and an absent one write no grant at all.
    for headers in ["Origin: http://other.example\r\n", ""] {
        let reply = batch_chat_reply(&tokens, body.clone(), headers, |serving| {
            serving.cors_origins = vec!["http://ui.example".to_string()];
        });
        assert!(reply.starts_with("HTTP/1.1 200"), "{headers}: {reply}");
        assert!(!has_cors_grant(&reply), "{headers}: {reply}");
    }

    // Batch admission refuses before the wave; that typed `401` is written
    // on the same connection and must be readable by the browser.
    let refused = batch_chat_reply(&tokens, body, "Origin: http://ui.example\r\n", |serving| {
        serving.cors_origins = vec!["http://ui.example".to_string()];
        serving.api_key = Some("s3cr3t".to_string());
    });
    assert!(refused.starts_with("HTTP/1.1 401"), "{refused}");
    assert!(
        response_headers(&refused).lines().any(|line| {
            line.eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")
        }),
        "{refused}"
    );
}

/// A streamed batch lane writes its SSE header through the lane sink, one
/// step after the connection the seam built: the grant must be on that
/// connection too, or a browser's `fetch` of the only batchable route fails
/// before the first event.
#[test]
fn a_batch_lane_stream_carries_the_configured_cors_grant() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().expect("a char")])
        .collect();
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 2,
        "stream": true,
    });
    let reply = batch_chat_reply(&tokens, body, "Origin: http://ui.example\r\n", |serving| {
        serving.cors_origins = vec!["http://ui.example".to_string()];
    });
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(
        reply
            .to_ascii_lowercase()
            .contains("content-type: text/event-stream"),
        "{reply}"
    );
    assert!(
        response_headers(&reply).lines().any(|line| {
            line.eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")
        }),
        "{reply}"
    );
}

#[test]
fn a_wrong_method_on_a_post_route_is_405_with_allow() {
    // Axum's router answers 405 before the handler
    // (`helios/src/server.rs:417-423`); its body is empty and `Allow` names
    // the one method the route defines.
    let (_tokenizer, ids) = replay_tokenizer();
    let mut serving = replay_serving(false, &ids.values().copied().collect::<Vec<_>>(), true);
    for (method, path, allow) in [
        ("GET", "/v1/chat/completions", "POST"),
        ("PUT", "/v1/messages", "POST"),
        ("DELETE", "/v1/completions", "POST"),
    ] {
        let reply = run_handle_request_raw(&mut serving, method, path, Vec::new(), "");
        assert!(
            reply.starts_with("HTTP/1.1 405"),
            "{method} {path}: {reply}"
        );
        assert!(
            response_headers(&reply)
                .lines()
                .any(|line| line.eq_ignore_ascii_case(&format!("Allow: {allow}"))),
            "{method} {path}: {reply}"
        );
        let (_, body) = reply.split_once("\r\n\r\n").expect("headers");
        assert!(body.is_empty(), "{method} {path}: {reply}");
    }
}

#[test]
fn get_on_an_ollama_generation_route_is_405_with_post_allow() {
    // `/api/chat` and `/api/generate` are POST handlers in this dispatch;
    // a known path with the wrong method is the router's empty 405 before
    // any handler (`helios/src/server.rs:417-425`), never the structured
    // 404 a missing route gets.
    let (_tokenizer, ids) = replay_tokenizer();
    let mut serving = replay_serving(false, &ids.values().copied().collect::<Vec<_>>(), true);
    for path in ["/api/chat", "/api/generate"] {
        let reply = run_handle_request_raw(&mut serving, "GET", path, Vec::new(), "");
        assert!(reply.starts_with("HTTP/1.1 405"), "{path}: {reply}");
        assert!(
            response_headers(&reply)
                .lines()
                .any(|line| line.eq_ignore_ascii_case("Allow: POST")),
            "{path}: {reply}"
        );
        let (_, body) = reply.split_once("\r\n\r\n").expect("headers");
        assert!(body.is_empty(), "{path}: {reply}");
    }
}

#[test]
fn head_borrows_the_get_headers_and_writes_no_body() {
    // `write_http_with_id` already suppressed a JSON body on `HEAD`; the
    // Prometheus text arm wrote status+body straight to the socket. It must
    // keep the GET header block (including `Content-Length`) and write no
    // body bytes.
    let (_tokenizer, ids) = replay_tokenizer();
    let mut serving = replay_serving(false, &ids.values().copied().collect::<Vec<_>>(), true);
    let header_lines = |reply: &str| -> Vec<String> {
        response_headers(reply)
            .lines()
            .filter(|line| !line.to_ascii_lowercase().starts_with("content-length:"))
            .map(str::to_string)
            .collect()
    };
    let content_length = |reply: &str| -> usize {
        response_headers(reply)
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.trim()
                    .eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse::<usize>().ok())
                    .flatten()
            })
            .expect("a Content-Length header")
    };
    let path = "/metrics";
    // A non-JSON `Accept` keeps `/metrics` on the Prometheus text arm; the
    // same header is sent to `HEAD` so both requests select it.
    let get = run_handle_request_raw(
        &mut serving,
        "GET",
        path,
        Vec::new(),
        "Accept: text/plain\r\n",
    );
    let head = run_handle_request_raw(
        &mut serving,
        "HEAD",
        path,
        Vec::new(),
        "Accept: text/plain\r\n",
    );
    assert!(get.starts_with("HTTP/1.1 200"), "{path}: {get}");
    assert!(head.starts_with("HTTP/1.1 200"), "{path}: {head}");
    assert_eq!(
        header_lines(&get),
        header_lines(&head),
        "{path}: HEAD must keep the GET headers"
    );
    // Other tests share the process-wide metrics counters, so compare the
    // length HEAD declares with the body GET produced. When the snapshot
    // did not move, that is byte-identical to GET's own Content-Length.
    let (_, get_body) = get.split_once("\r\n\r\n").expect("headers");
    assert_eq!(
        content_length(&head),
        get_body.len(),
        "{path}: HEAD must declare the GET body's length"
    );
    let (_, head_body) = head.split_once("\r\n\r\n").expect("headers");
    assert!(
        head_body.is_empty(),
        "{path}: HEAD must not write a body: {head}"
    );
}

#[test]
fn a_negative_seed_is_a_400_naming_the_nonnegative_integer_rule() {
    // `helios/src/server/request.rs:483,553-565` requires a nonnegative
    // integer; `chat_input` reads the seed with `as_u64()`, so without
    // this gate a negative seed would answer 200 as if it were unseeded.
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = vec![ids[&'h'], ids[&'i']];
    let mut serving = replay_serving(false, &tokens, true);
    for seed in [serde_json::json!(-1), serde_json::json!(i64::MIN)] {
        let reply = run_handle_request(
            &mut serving,
            "/v1/chat/completions",
            serde_json::json!({
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
                "seed": seed,
            }),
        );
        assert!(reply.starts_with("HTTP/1.1 400"), "seed {seed}: {reply}");
        let message = response_body(&reply);
        let message = message["error"]["message"].as_str().unwrap_or_default();
        assert!(
            message.contains("seed") && message.contains("non-negative integer"),
            "seed {seed}: {message}"
        );
    }
    // Zero is a valid seed and stays accepted.
    let reply = run_handle_request(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "seed": 0,
        }),
    );
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
}

#[test]
fn mis_typed_new_controls_are_a_400_on_chat() {
    //  accepts `return_token_ids`, `functions` and `function_call`, but
    // the acceptance is typed: a wrong JSON type must not look like an
    // honored control.
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = vec![ids[&'h'], ids[&'i']];
    let mut serving = replay_serving(false, &tokens, true);
    for (name, bad) in [
        ("return_token_ids", serde_json::json!("yes")),
        ("functions", serde_json::json!({})),
        ("function_call", serde_json::json!(3)),
    ] {
        let mut body = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
        });
        body[name] = bad.clone();
        let reply = run_handle_request(&mut serving, "/v1/chat/completions", body);
        assert!(reply.starts_with("HTTP/1.1 400"), "{name}: {reply}");
        let body = response_body(&reply);
        let message = body["error"]["message"].as_str().unwrap_or_default();
        assert!(
            message.contains(name) && message.contains("must be"),
            "{name}: {message}"
        );
    }
}

#[test]
fn a_seed_difference_does_not_split_a_cohort_or_refuse_a_wave() {
    // The official runtime seeds per slot
    // (`helios/src/server/request.rs:314-315`); Ember stages each lane's
    // resolved seed through its own `SamplingSeed` input rather than the
    // shared six-float block, so two lanes whose only difference is the
    // seed are one cohort. A difference in the shared block still refuses
    // the wave.
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = vec![ids[&'h']];
    let serving = replay_serving(false, &tokens, true);
    let temperature = ember_core::stage::Sampling::default().temperature;
    let (conn_a, _client_a) = pair();
    let mut first = test_live(conn_a);
    first.sampling = ember_core::stage::Sampling {
        seed: 7,
        ..ember_core::stage::Sampling::default()
    };
    let (conn_b, _client_b) = pair();
    let mut other_seed = test_live(conn_b);
    other_seed.sampling = ember_core::stage::Sampling {
        seed: 402,
        ..ember_core::stage::Sampling::default()
    };
    assert!(
        first.sampling.same_distribution(&other_seed.sampling),
        "the two lanes differ only on the per-lane seed input"
    );
    assert!(
        !matches!(
            serving.cohort_plan(&[first, other_seed]),
            Err(Refusal::SettingsDiffer)
        ),
        "a seed difference must not refuse the cohort"
    );
    let (conn_c, _client_c) = pair();
    let mut first = test_live(conn_c);
    first.sampling = ember_core::stage::Sampling {
        seed: 7,
        ..ember_core::stage::Sampling::default()
    };
    let (conn_d, _client_d) = pair();
    let mut other_temperature = test_live(conn_d);
    other_temperature.sampling = ember_core::stage::Sampling {
        seed: 7,
        temperature: temperature + 0.1,
        ..ember_core::stage::Sampling::default()
    };
    assert!(
        matches!(
            serving.cohort_plan(&[first, other_temperature]),
            Err(Refusal::SettingsDiffer)
        ),
        "a staged temperature difference must still refuse the cohort"
    );
}

#[test]
fn generation_responses_echo_or_generate_x_request_id() {
    // Official header: `helios/src/server/http.rs:39-43`; it is attached to
    // a buffered response and to the committed SSE response.
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = vec![ids[&'h'], ids[&'i']];
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4
    });
    let mut serving = replay_serving(false, &tokens, true);
    let reply = run_handle_request(&mut serving, "/v1/chat/completions", body.clone());
    let headers = response_headers(&reply);
    assert!(
        headers
            .lines()
            .any(|line| line.to_ascii_lowercase().starts_with("x-request-id: ")),
        "{reply}"
    );
    let echoed = run_handle_request_raw(
        &mut serving,
        "POST",
        "/v1/chat/completions",
        serde_json::to_vec(&body).expect("json"),
        "X-Request-Id: corr-402\r\n",
    );
    assert!(
        response_headers(&echoed)
            .lines()
            .any(|line| line.eq_ignore_ascii_case("x-request-id: corr-402")),
        "{echoed}"
    );
    let mut streamed = body;
    streamed["stream"] = serde_json::json!(true);
    let streamed = run_handle_request(&mut serving, "/v1/chat/completions", streamed);
    assert!(
        response_headers(&streamed)
            .lines()
            .any(|line| line.to_ascii_lowercase().starts_with("x-request-id: ")),
        "{streamed}"
    );
}

#[test]
fn row_32_controls_are_accepted_and_seed_reaches_sampling() {
    let (tokenizer, ids) = replay_tokenizer();
    let tokens = vec![ids[&'h'], ids[&'i']];
    let mut serving = replay_serving(false, &tokens, true);
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4,
        "seed": 402,
        "store": true,
        "return_token_ids": true,
        "stream_options": {
            "include_usage": true,
            "continuous_usage_stats": true
        }
    });
    let input = chat_input(&serving, &tokenizer, &body, "/v1/chat/completions")
        .expect("the official controls admit");
    assert_eq!(input.sampling.seed, 402, "seed is carried");
    let reply = run_handle_request(&mut serving, "/v1/chat/completions", body);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    let reply_body = response_body(&reply);
    assert!(reply_body["prompt_token_ids"].is_array(), "{reply_body}");
    assert!(
        reply_body["choices"][0]["token_ids"].is_array(),
        "{reply_body}"
    );
    assert!(
        reply_body["reused_prompt_tokens"].is_number(),
        "{reply_body}"
    );
}

#[test]
fn token_stops_are_validated_and_cut_the_answer() {
    // `helios/src/server/stops.rs:14-33,63-77`: sixteen nonempty sequences
    // of at most 64 in-vocabulary ids; a string stop and a token stop are
    // mutually exclusive. The generated script is "hi STOP".
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S", "T", "O", "P"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    for (stops, expected_content) in [
        (serde_json::json!({"stop_token_ids": [ids[&'S']]}), "hi "),
        (
            serde_json::json!({"stop_token_sequences": [[ids[&'S'], ids[&'T'], ids[&'O'], ids[&'P']]]}),
            "hi ",
        ),
    ] {
        let mut serving = replay_serving(false, &tokens, true);
        let mut body = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8
        });
        for (key, value) in stops.as_object().expect("stops object") {
            body[key.as_str()] = value.clone();
        }
        let reply = run_handle_request(&mut serving, "/v1/chat/completions", body);
        assert!(reply.starts_with("HTTP/1.1 200"), "{stops}: {reply}");
        let body = response_body(&reply);
        assert_eq!(
            body["choices"][0]["message"]["content"], expected_content,
            "{stops}: {body}"
        );
        assert_eq!(body["choices"][0]["finish_reason"], "stop", "{stops}");
    }

    let too_many = serde_json::json!({
        "stop_token_sequences": vec![vec![ids[&'h']]; 17]
    });
    let empty = serde_json::json!({"stop_token_sequences": [[]]});
    let long = serde_json::json!({"stop_token_sequences": [vec![ids[&'h']; 65]]});
    let outside = serde_json::json!({"stop_token_ids": [u32::MAX]});
    let mixed = serde_json::json!({
        "stop": ["STOP"],
        "stop_token_ids": [ids[&'S']]
    });
    for stops in [too_many, empty, long, outside, mixed] {
        let mut serving = replay_serving(false, &tokens, true);
        let mut body = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8
        });
        for (key, value) in stops.as_object().expect("stops object") {
            body[key.as_str()] = value.clone();
        }
        let reply = run_handle_request(&mut serving, "/v1/chat/completions", body);
        assert!(reply.starts_with("HTTP/1.1 400"), "{stops}: {reply}");
        assert!(
            reply.contains("stop") || reply.contains("token stops"),
            "{stops}: {reply}"
        );
    }
}

#[test]
fn prompt_logprobs_without_a_scored_prefill_graph_is_the_official_400() {
    // `helios/src/server/protocol/decode.rs:692-704` admits the control on
    // chat/completions and `helios/src/server/request.rs:100-105` refuses it
    // when the package has no `ScoredPrefill` graph. That is the same
    // package-surface decision Ember reports; producing the table needs a
    // graph that writes `prompt_logprobs`.
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = vec![ids[&'h'], ids[&'i']];
    let mut serving = replay_serving(false, &tokens, true);
    let reply = run_handle_request(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "prompt_logprobs": 5
        }),
    );
    assert!(reply.starts_with("HTTP/1.1 400"), "{reply}");
    let body = response_body(&reply);
    assert_eq!(body["error"]["type"], "invalid_request_error", "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("logprobs")),
        "{body}"
    );
}

#[test]
fn output_limits_above_i32_max_are_a_400_on_every_route() {
    // `helios/src/server/request.rs:438-452`: u32 narrowing then the
    // 1..=i32::MAX rule. Both 2^31 and 2^32 are outside it.
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = vec![ids[&'h'], ids[&'i']];
    let mut serving = replay_serving(false, &tokens, true);
    for limit in [i32::MAX as u64 + 1, u32::MAX as u64, u32::MAX as u64 + 1] {
        for path in ["/v1/chat/completions", "/v1/completions", "/v1/messages"] {
            let body = match path {
                "/v1/chat/completions" => serde_json::json!({
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": limit
                }),
                "/v1/completions" => serde_json::json!({
                    "prompt": "hi",
                    "max_tokens": limit
                }),
                _ => serde_json::json!({
                    "model": "replay",
                    "max_tokens": limit,
                    "messages": [{"role": "user", "content": "hi"}]
                }),
            };
            let reply = if path == "/v1/messages" {
                run_handle_request_raw(
                    &mut serving,
                    "POST",
                    path,
                    serde_json::to_vec(&body).expect("json"),
                    "anthropic-version: 2023-06-01\r\n",
                )
            } else {
                run_handle_request(&mut serving, path, body)
            };
            assert!(
                reply.starts_with("HTTP/1.1 400"),
                "{path} limit {limit}: {reply}"
            );
            assert!(
                reply.contains("output limit") || reply.contains("max_tokens"),
                "{path} limit {limit}: {reply}"
            );
        }
    }
}

#[test]
fn production_handle_request_cross_token_stop_matches_buffered_reply() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S", "T", "O", "P"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_serving(false, &tokens, true);
    let (buffered, content, finish, frames) = handle_buffered_and_stream(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["STOP"],
            "max_tokens": 8
        }),
    );
    assert_eq!(buffered["choices"][0]["message"]["content"], "hi ");
    assert_eq!(buffered["choices"][0]["finish_reason"], "stop");
    assert_eq!(content, "hi ", "no partial stop byte may reach the wire");
    assert!(!content.contains('S'), "{content}");
    assert_eq!(finish.as_deref(), Some("stop"));
    assert!(frames
        .iter()
        .any(|frame| { frame["choices"][0]["finish_reason"].as_str() == Some("stop") }));
}

#[test]
fn streamed_token_stop_sequence_never_publishes_the_stop() {
    // The earlier check's reproducer: a four-token `stop_token_sequences` over a
    // scripted "hi STOP" ladder with `stream: true`. Before the hold-back
    // the cut shrank the buffer the SSE sink had already consumed and the
    // rank panicked at `IncrementalVisibleText::update`; even clamped, the
    // four stop tokens had already reached the socket.
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S", "T", "O", "P"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_serving(false, &tokens, true);
    let (buffered, content, finish, frames) = handle_buffered_and_stream(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "stop_token_sequences": [[ids[&'S'], ids[&'T'], ids[&'O'], ids[&'P']]]
        }),
    );
    assert_eq!(buffered["choices"][0]["message"]["content"], "hi ");
    assert_eq!(buffered["choices"][0]["finish_reason"], "stop");
    assert_eq!(content, "hi ", "the stop prefix is never published");
    assert!(
        !content.contains('S') && !content.contains('T'),
        "{content}"
    );
    assert_eq!(finish.as_deref(), Some("stop"));
    assert!(frames
        .iter()
        .any(|frame| { frame["choices"][0]["finish_reason"].as_str() == Some("stop") }));
}

#[test]
fn streamed_token_stop_sequence_split_across_steps_is_held() {
    // The sequence starts at a token that is also ordinary content (`hi` +
    // space). Only the suffix that can still become the stop is withheld:
    // the space waits for `S`, `T`, the match at `T` drops the whole
    // sequence, and `O`/`P` are never sampled as content.
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S", "T", "O", "P"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_serving(false, &tokens, true);
    let (buffered, content, finish, _frames) = handle_buffered_and_stream(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "stop_token_sequences": [[ids[&' '], ids[&'S'], ids[&'T']]]
        }),
    );
    assert_eq!(buffered["choices"][0]["message"]["content"], "hi");
    assert_eq!(buffered["choices"][0]["finish_reason"], "stop");
    assert_eq!(content, "hi");
    assert_eq!(finish.as_deref(), Some("stop"));
}

#[test]
fn streamed_token_stop_almost_match_releases_the_held_prefix() {
    // `S T` is a prefix of the stop, `X` proves it is not the stop: the
    // held tokens are released, so the stream and the buffered body carry
    // ordinary content and the lane ends on the budget.
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S", "T", "X"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_serving(false, &tokens, false);
    let (buffered, content, finish, _frames) = handle_buffered_and_stream(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "stop_token_sequences": [[ids[&'S'], ids[&'T'], ids[&'O'], ids[&'P']]]
        }),
    );
    assert_eq!(buffered["choices"][0]["message"]["content"], "hi STX");
    assert_eq!(buffered["choices"][0]["finish_reason"], "length");
    assert_eq!(content, "hi STX", "the unmatched hold is released");
    assert_eq!(finish.as_deref(), Some("length"));
}

#[test]
fn streamed_completions_token_stop_sequence_holds_back() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S", "T", "O", "P"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let stops = serde_json::json!({
        "stop_token_sequences": [[ids[&'S'], ids[&'T'], ids[&'O'], ids[&'P']]]
    });
    let mut body = serde_json::json!({"prompt": "a", "max_tokens": 8});
    for (key, value) in stops.as_object().expect("stops") {
        body[key.as_str()] = value.clone();
    }
    let mut serving = replay_serving(false, &tokens, true);
    let buffered = response_body(&run_handle_request(
        &mut serving,
        "/v1/completions",
        body.clone(),
    ));
    assert_eq!(buffered["choices"][0]["text"], "hi ");
    assert_eq!(buffered["choices"][0]["finish_reason"], "stop");
    body["stream"] = serde_json::json!(true);
    let streamed = run_handle_request(&mut serving, "/v1/completions", body);
    let frames = sse_frames(&streamed);
    assert_eq!(sse_completion_text(&frames), "hi ");
    assert_eq!(sse_finish(&frames), Some("stop"));
}

#[test]
fn production_handle_request_releases_unmatched_stop_prefix_at_finalization() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i", " ", "S"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_serving(false, &tokens, false);
    let (buffered, content, finish, _frames) = handle_buffered_and_stream(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["STOP"],
            "max_tokens": 8
        }),
    );
    assert_eq!(buffered["choices"][0]["message"]["content"], "hi S");
    assert_eq!(buffered["choices"][0]["finish_reason"], "length");
    assert_eq!(
        content, "hi S",
        "the final flush releases the unmatched prefix"
    );
    assert_eq!(finish.as_deref(), Some("length"));
}

/// `/v1/completions` reclaims idle cached prefixes before its
/// full-window pool lease. The request needs three pages; an idle entry
/// holds two of the three pool pages, so without the eviction this is the
/// documented `503 kv_pool_exhausted` even though the entry is evictable.
#[test]
fn completions_admission_evicts_an_idle_prefix_before_kv_pool_503() {
    use crate::contract_stage::pending_page_cpu::completions;
    let completion = completions(4, &[], 1).pop().expect("one completion");
    let prompt = "a".repeat(30);
    let pool = PagePool::new(3);
    let mut serving = replay_serving(false, &completion.tokens, completion.stopped);
    serving.page_tokens = 16;
    serving.kv_pool = Some(pool.clone());
    // An idle prefix owns two of the three pages.
    let hold = pool.lease(2).expect("the idle prefix's pages");
    let mut entry = cached(&[1, 2, 3], 0, 0, 3);
    entry.pages = hold.pages().iter().map(|page| *page as i32).collect();
    entry.stored_pages = hold.len();
    entry.lease = Some(hold);
    entry.last_used = 0;
    entry.seq = 0;
    serving.cached.push_back(entry);
    assert_eq!(pool.free_pages(), 1);

    // The request's BOS + 30-token prompt + 4 answer tokens is 3 pages at
    // 16 tokens/page, so the full-window lease cannot fit one free page.
    let reply = run_handle_request(
        &mut serving,
        "/v1/completions",
        serde_json::json!({"prompt": prompt, "max_tokens": 4}),
    );
    assert!(status_line(&reply).starts_with("HTTP/1.1 200"), "{reply:?}");
    assert!(
        serving.cached.is_empty(),
        "the idle prefix was the admission victim"
    );
    assert_eq!(
        pool.free_pages(),
        3,
        "the finished request returns its lease"
    );

    // The control: a pinned entry is a live restore's source, never an idle
    // victim, so the same lease is the typed 503 even though the pages are
    // resident.
    let pinned_pool = PagePool::new(3);
    let mut control = replay_serving(false, &completion.tokens, completion.stopped);
    control.page_tokens = 16;
    control.kv_pool = Some(pinned_pool.clone());
    let hold = pinned_pool.lease(2).expect("the pinned prefix's pages");
    let mut pinned = cached(&[1, 2, 3], 0, 0, 3);
    pinned.pages = hold.pages().iter().map(|page| *page as i32).collect();
    pinned.stored_pages = hold.len();
    pinned.lease = Some(hold);
    pinned.in_use = true;
    control.cached.push_back(pinned);
    let reply = run_handle_request(
        &mut control,
        "/v1/completions",
        serde_json::json!({"prompt": "a".repeat(30), "max_tokens": 4}),
    );
    assert!(
        status_line(&reply).starts_with("HTTP/1.1 503"),
        "a pinned entry cannot be evicted: {reply:?}"
    );
    assert!(
        reply.contains("kv_pool_exhausted"),
        "the refusal is typed: {reply:?}"
    );
    assert_eq!(control.cached.len(), 1, "the pinned entry survived");
}

#[test]
fn production_handle_request_publishes_a_pending_page_completion() {
    use crate::contract_stage::pending_page_cpu::{completions, FIRST_TOKEN};
    // Nine tokens and a stop id on the tenth: the shape the DSV41 decode
    // produces once the pending page is no longer overwritten.
    let completion = completions(10, &[FIRST_TOKEN + 9], 1)
        .pop()
        .expect("one completion");
    assert!(completion.stopped);
    let mut serving = replay_serving(false, &completion.tokens, completion.stopped);
    let body = response_body(&run_handle_request(
        &mut serving,
        "/v1/completions",
        serde_json::json!({"prompt": "a", "max_tokens": 10}),
    ));
    assert_eq!(body["choices"][0]["text"], "abcdefghi");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
}

#[test]
fn production_handle_request_reports_length_for_a_pending_page_budget() {
    use crate::contract_stage::pending_page_cpu::completions;
    let completion = completions(9, &[], 1).pop().expect("one completion");
    assert!(!completion.stopped);
    let mut serving = replay_serving(false, &completion.tokens, completion.stopped);
    let body = response_body(&run_handle_request(
        &mut serving,
        "/v1/completions",
        serde_json::json!({"prompt": "a", "max_tokens": 9}),
    ));
    assert_eq!(body["choices"][0]["text"], "abcdefghi");
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(body["usage"]["completion_tokens"], 9);
}

/// The streaming publisher builds into the lane's buffer and moves it to the
/// writer: no `to_vec` on the hot path. The writer observes the publisher's
/// own allocation (a copy would need a second live allocation, which the
/// allocator cannot alias), and the bytes are the frame's.
#[test]
fn a_lane_frame_reaches_the_writer_without_a_copy() {
    let (seen_tx, seen_rx) = std::sync::mpsc::channel();
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.sink
        .set_writer(StreamOut::spawn_with(4, move |frame: &[u8]| {
            seen_tx
                .send((frame.as_ptr() as usize, frame.len(), frame.to_vec()))
                .expect("the test records the frame");
            Ok(())
        }));
    let mut frame = lane.sink.frame();
    frame.extend_from_slice(b"data: {\"choices\":[]}\n\n");
    let published = frame.as_ptr() as usize;
    let len = frame.len();
    lane.sink
        .send_frame(LaneReplyRoute::ChatDelta, frame)
        .expect("the frame queues");
    let (writer_ptr, writer_len, bytes) = seen_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("the writer receives the frame");
    assert_eq!(writer_len, len);
    assert_eq!(
        writer_ptr, published,
        "the writer must receive the publisher's allocation, not a second copy"
    );
    assert_eq!(bytes, b"data: {\"choices\":[]}\n\n");
}

/// One frame buffer per lane: after the writer drains a frame it returns the
/// allocation, and the next publication builds in that same buffer.
#[test]
fn a_published_frame_buffer_is_reused_by_the_next_publication() {
    let (seen_tx, seen_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.sink
        .set_writer(StreamOut::spawn_with(4, move |frame: &[u8]| {
            seen_tx
                .send((frame.as_ptr() as usize, frame.len()))
                .expect("the test records the frame");
            release_rx.recv().expect("the test releases the writer");
            Ok(())
        }));

    let mut first = lane.sink.frame();
    first.extend_from_slice(b"data: one\n\n");
    let first_ptr = first.as_ptr() as usize;
    lane.sink
        .send_frame(LaneReplyRoute::ChatDelta, first)
        .expect("the first frame queues");
    let (seen_ptr, _) = seen_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("the writer receives the first frame");
    assert_eq!(seen_ptr, first_ptr);

    // The writer holds the only returned buffer until the release.
    assert_eq!(
        lane.sink.frame().capacity(),
        0,
        "the writer has not returned the buffer yet"
    );
    release_tx.send(()).expect("release the writer");

    // The writer returns the allocation after the write; wait for the pool.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    let mut second = loop {
        let candidate = lane.sink.frame();
        if candidate.capacity() > 0 {
            break candidate;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the writer did not return the frame buffer"
        );
        std::hint::spin_loop();
    };
    assert_eq!(
        second.as_ptr() as usize,
        first_ptr,
        "the second publication reuses the first frame's allocation"
    );
    second.extend_from_slice(b"data: two\n\n");
    lane.sink
        .send_frame(LaneReplyRoute::ChatDelta, second)
        .expect("the second frame queues");
    let (seen_ptr, len) = seen_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("the writer receives the second frame");
    assert_eq!(seen_ptr, first_ptr);
    assert_eq!(len, b"data: two\n\n".len());
    // Release the writer's second call before the lane's writer is joined.
    release_tx.send(()).expect("release the writer");
}

/// The protocol publisher's per-lane bytes are exactly the concatenation of
/// `SseFrame::render()`, now built directly in one buffer and moved to the
/// writer.
#[test]
fn the_protocol_publisher_sends_the_rendered_frames_from_one_buffer() {
    let frames = [
        protocols::SseFrame::named(
            "message_start",
            serde_json::json!({"type": "message_start", "message": {"id": "msg_1"}}),
        ),
        protocols::SseFrame::named(
            "content_block_delta",
            serde_json::json!({
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": "héllo \"world\""}
            }),
        ),
    ];
    let expected: Vec<u8> = frames
        .iter()
        .flat_map(|frame| frame.render().into_bytes())
        .collect();

    let (seen_tx, seen_rx) = std::sync::mpsc::channel();
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.sink
        .set_writer(StreamOut::spawn_with(4, move |frame: &[u8]| {
            seen_tx
                .send(frame.to_vec())
                .expect("the test records the frame");
            Ok(())
        }));
    publish_lane_frames(&mut lane, LaneReplyRoute::ProtocolDelta, &frames)
        .expect("the protocol publication queues");
    let bytes = seen_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("the writer receives the publication");
    assert_eq!(bytes, expected, "the protocol frames' bytes changed");
}

/// The typed chat chunk serializer emits the exact bytes the insertion-ordered
/// `json!` payload did: same field order, role only on the first delta, and
/// `logprobs` after `delta`.
#[test]
fn the_chat_delta_frame_bytes_are_unchanged() {
    let meta = ChunkMeta {
        id: "chatcmpl-1".to_string(),
        model: "test-model".to_string(),
        created: 7,
    };
    let mut frame = Vec::new();
    write_sse_delta(&mut frame, "hello", &meta, false, None).expect("a chat delta");
    assert_eq!(
        String::from_utf8(frame).expect("UTF-8"),
        "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":7,\
         \"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"}}]}\n\n"
    );

    let mut frame = Vec::new();
    write_sse_delta(&mut frame, "hi", &meta, true, None).expect("the first chat delta");
    assert_eq!(
        String::from_utf8(frame).expect("UTF-8"),
        "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":7,\
         \"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\
         \"content\":\"hi\"}}]}\n\n"
    );

    let mut frame = Vec::new();
    write_sse_delta(
        &mut frame,
        "",
        &meta,
        false,
        Some(serde_json::json!({"content": []})),
    )
    .expect("a content-empty logprob delta");
    assert_eq!(
        String::from_utf8(frame).expect("UTF-8"),
        "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":7,\
         \"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\"},\
         \"logprobs\":{\"content\":[]}}]}\n\n"
    );

    let mut frame = Vec::new();
    write_sse_reasoning_delta(&mut frame, &meta, "hm", false).expect("a reasoning delta");
    assert_eq!(
        String::from_utf8(frame).expect("UTF-8"),
        "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":7,\
         \"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":\
         {\"reasoning_content\":\"hm\"}}]}\n\n"
    );
}

/// A full writer queue still cancels the lane instead of blocking the step
/// thread: moving the frame into the queue did not change the bound.
#[test]
fn a_full_frame_queue_is_a_cancellation_not_a_block() {
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let mut out = StreamOut::spawn_with(1, move |_frame: &[u8]| {
        started_tx
            .send(())
            .expect("the writer reports its first frame");
        release_rx.recv().expect("the test releases the writer");
        Ok(())
    });
    let mut first = out.frame();
    first.extend_from_slice(b"one");
    out.send_frame(first).expect("the first frame queues");
    started_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("the writer takes the first frame");
    let mut second = out.frame();
    second.extend_from_slice(b"two");
    out.send_frame(second)
        .expect("the second frame fills the one-slot queue");
    let mut third = out.frame();
    third.extend_from_slice(b"three");
    let error = out
        .send_frame(third)
        .expect_err("a full queue must not block or silently drop");
    assert_eq!(error.kind(), std::io::ErrorKind::BrokenPipe);
    // The writer holds the second (queued) frame and will call the closure
    // again; release that call before the writer is joined on drop.
    release_tx.send(()).expect("release the first queued frame");
    release_tx
        .send(())
        .expect("release the second queued frame");
}

/// Receipt harness for the 4-lane publication: one `stream_delta` frame per
/// chat lane and a two-frame protocol publication per lane. Run with
/// `cargo test --release --bin ember -- --ignored --nocapture four_lane_publication_cost`.
#[test]
#[ignore = "receipt harness; run with --release --ignored --nocapture"]
fn four_lane_publication_cost() {
    let (tokenizer, _) = replay_tokenizer();
    let piece = tokenizer
        .encode("the quick brown fox jumps over the lazy dog ")
        .expect("the replay tokenizer encodes");
    let tokens: Vec<u32> = piece.iter().copied().cycle().take(8).collect();
    let expected = tokenizer
        .decode_visible(&tokens)
        .expect("the replay tokenizer decodes");

    let (mut lanes, _records, _clients) = four_recording_lanes();
    for _ in 0..20 {
        for lane in lanes.iter_mut() {
            lane.out.extend_from_slice(&tokens);
        }
        for lane in lanes.iter_mut() {
            stream_delta(lane, &tokenizer, false).expect("warm chat publication");
        }
    }
    let mut samples = Vec::new();
    for _ in 0..300 {
        for lane in lanes.iter_mut() {
            lane.out.extend_from_slice(&tokens);
        }
        let started = std::time::Instant::now();
        for lane in lanes.iter_mut() {
            stream_delta(lane, &tokenizer, false).expect("chat publication");
        }
        samples.push(started.elapsed().as_nanos() as u64);
    }
    samples.sort_unstable();
    println!(
        "chat 4 lanes x 8 tokens: p50 {:.1} us, p90 {:.1} us ({} bytes)",
        samples[150] as f64 / 1000.0,
        samples[270] as f64 / 1000.0,
        expected.len()
    );

    let frames = [
        protocols::SseFrame::named(
            "message_start",
            serde_json::json!({"type": "message_start", "message": {"id": "msg_1"}}),
        ),
        protocols::SseFrame::named(
            "content_block_delta",
            serde_json::json!({
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": expected}
            }),
        ),
    ];
    let (mut lanes, _records, _clients) = four_recording_lanes();
    for _ in 0..20 {
        for lane in lanes.iter_mut() {
            publish_lane_frames(lane, LaneReplyRoute::ProtocolDelta, &frames)
                .expect("warm protocol publication");
        }
    }
    let mut samples = Vec::new();
    for _ in 0..300 {
        let started = std::time::Instant::now();
        for lane in lanes.iter_mut() {
            publish_lane_frames(lane, LaneReplyRoute::ProtocolDelta, &frames)
                .expect("protocol publication");
        }
        samples.push(started.elapsed().as_nanos() as u64);
    }
    samples.sort_unstable();
    println!(
        "protocol 4 lanes x 2 frames: p50 {:.1} us, p90 {:.1} us",
        samples[150] as f64 / 1000.0,
        samples[270] as f64 / 1000.0
    );
}

/// Four streaming chat lanes with recording writers. The client halves stay
/// alive for the lane's headers; the publication path after the first frame is
/// the bounded writer, exactly as production.
fn four_recording_lanes() -> (
    Vec<Live>,
    Vec<Arc<std::sync::Mutex<Vec<u8>>>>,
    Vec<TcpStream>,
) {
    let mut lanes = Vec::new();
    let mut records = Vec::new();
    let mut clients = Vec::new();
    for slot in 0..4i64 {
        let (conn, client) = pair();
        let mut lane = test_live(conn);
        lane.slot = slot;
        lane.state_slot = slot + 1;
        lane.streaming = true;
        lane.budget = 1_000_000;
        let record = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink_record = Arc::clone(&record);
        // The probe publishes as fast as it can, unlike a decode round; a
        // wide test queue keeps the harness from measuring its own back-pressure.
        lane.sink
            .set_writer(StreamOut::spawn_with(512, move |frame: &[u8]| {
                sink_record
                    .lock()
                    .expect("the test records the frame")
                    .extend_from_slice(frame);
                Ok(())
            }));
        lanes.push(lane);
        records.push(record);
        clients.push(client);
    }
    (lanes, records, clients)
}

/// The protocol publisher renders into its reused buffer; those bytes must be
/// exactly the ones `render()` produced, including the field order the
/// API-compatibility fixtures pin and JSON escaping of the payload.
#[test]
fn sse_frame_render_into_matches_render_byte_for_byte() {
    use protocols::SseFrame;
    let frames = [
        SseFrame::done(),
        SseFrame::data(serde_json::json!({"a": 1, "nested": {"z": [true, null, 3.5]}})),
        SseFrame::named(
            "content_block_delta",
            serde_json::json!({"text": "quote \" backslash \\ newline \n unicode \u{00e9}\u{4e16}"}),
        ),
        SseFrame::named("plain", serde_json::json!([])),
    ];
    for frame in frames {
        let expected = frame.render();
        let mut bytes = Vec::new();
        frame.render_into(&mut bytes);
        assert_eq!(
            String::from_utf8(bytes).expect("rendered bytes are UTF-8"),
            expected,
            "render_into changed the wire bytes: {expected:?}"
        );
    }
}
