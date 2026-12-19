//! Request-level reasoning and effort control parsing, validation, and
//! per-frontend application (DSML Flare-parity normalization and legacy Jinja
//! template mapping).

use anyhow::Result;

/// Provenance of the winning `reasoning_effort` spelling in a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EffortSource {
    /// Top-level `reasoning_effort` field.
    TopLevel,
    /// `thinking.effort` inside the DeepSeek `thinking` object.
    ThinkingObject,
    /// Explicit `chat_template_kwargs.reasoning_effort` (wins over top-level
    /// spellings and bypasses protocol-layer normalization, matching Flare's
    /// `options.template.extend(kwargs)` at `server/protocol/decode.rs:888-904`).
    ChatTemplateKwargs,
}

/// The reasoning controls a request may spell three ways.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ReasoningControls {
    /// `enable_thinking`, `thinking: bool`, `thinking: {"type":"enabled|disabled"}`,
    /// or `chat_template_kwargs.enable_thinking` / `.thinking`.
    pub(crate) enable_thinking: Option<bool>,
    /// `chat_template_kwargs.thinking_mode`: the native DeepSeek spelling.
    /// It wins over `enable_thinking` when both are explicit, as the official
    /// encoder prefers `thinking_mode` (`helios/src/frontend/deepseek.rs:181-190`).
    pub(crate) thinking_mode: Option<bool>,
    /// The raw wire effort. The DSML recipe accepts aliases the legacy
    /// templates do not, so normalization is per frontend.
    pub(crate) effort: Option<String>,
    /// Whether the winning effort arrived as a JSON integer. The official DSML
    /// encoder accepts a numeric score only as a number; the string `"42"` is
    /// not a label and is refused (`helios/src/frontend/deepseek.rs:191-219`).
    pub(crate) effort_is_integer: bool,
    /// Source of the winning `effort` spelling.
    pub(crate) effort_source: Option<EffortSource>,
    /// `thinking.keep` / `chat_template_kwargs.preserve_thinking`.
    pub(crate) preserve_thinking: Option<bool>,
}

impl ReasoningControls {
    #[inline]
    fn effort_from_raw_kwargs(&self) -> bool {
        self.effort_source == Some(EffortSource::ChatTemplateKwargs)
    }
}

pub(crate) fn reasoning_bool(value: &serde_json::Value, name: &str) -> Result<bool, String> {
    value
        .as_bool()
        .ok_or_else(|| format!("{name} must be a boolean"))
}

pub(crate) fn reasoning_effort_text(
    value: &serde_json::Value,
    name: &str,
) -> Result<(String, bool), String> {
    match value {
        serde_json::Value::String(text) => Ok((text.clone(), false)),
        // The DeepSeek recipe accepts an integer budget as well as aliases.
        serde_json::Value::Number(number) => Ok((number.to_string(), true)),
        _ => Err(format!("{name} must be a string or an integer budget")),
    }
}

pub(crate) fn merge_enable(
    controls: &mut ReasoningControls,
    value: bool,
    name: &str,
) -> Result<(), String> {
    if let Some(previous) = controls.enable_thinking {
        if previous != value {
            return Err(format!(
                "{name} = {value} conflicts with another thinking control in the same request"
            ));
        }
    }
    controls.enable_thinking = Some(value);
    Ok(())
}

pub(crate) fn merge_effort(
    controls: &mut ReasoningControls,
    value: String,
    numeric: bool,
    source: EffortSource,
    name: &str,
) -> Result<(), String> {
    if let Some(previous) = &controls.effort {
        // Flare merges `chat_template_kwargs` after top-level fields via
        // `options.template.extend(kwargs)` (`helios/src/server/protocol/decode.rs:888-904`),
        // so an explicit `chat_template_kwargs.reasoning_effort` wins over a
        // top-level or `thinking.effort` spelling (even when values or JSON
        // types differ) regardless of parse order.
        if controls.effort_source == Some(EffortSource::ChatTemplateKwargs)
            && source != EffortSource::ChatTemplateKwargs
        {
            return Ok(());
        }
        if source != EffortSource::ChatTemplateKwargs && previous != &value {
            return Err(format!(
                "{name} = {value:?} conflicts with another reasoning_effort in the same request"
            ));
        }
    }
    controls.effort = Some(value);
    controls.effort_is_integer = numeric;
    controls.effort_source = Some(source);
    Ok(())
}

/// Parse every supported spelling of the reasoning control into one value.
///
/// The accepted surface is the union real clients use: OpenAI's
/// `reasoning_effort`, DeepSeek's `thinking: {"type": ...}` and vLLM/SGLang's
/// `chat_template_kwargs`. A spelling this build cannot honour is a named
/// error, never a silent no-op.
pub(crate) fn reasoning_controls(req: &serde_json::Value) -> Result<ReasoningControls, String> {
    let mut controls = ReasoningControls::default();
    if let Some(value) = req
        .get("chat_template_kwargs")
        .filter(|value| !value.is_null())
    {
        let Some(object) = value.as_object() else {
            return Err("chat_template_kwargs must be an object".to_string());
        };
        for (key, value) in object {
            // The official DSV41 encoder merges the kwargs into the template
            // and filters a null value before using it
            // (`helios/src/frontend/deepseek.rs:155-219`): a null *recognised*
            // control is absent, not an error. `thinking` and `preserve_thinking`
            // are not in that option list, so a null one is refused like any
            // other value (the DSML gate reports the official text).
            if value.is_null()
                && matches!(
                    key.as_str(),
                    "enable_thinking" | "thinking_mode" | "reasoning_effort"
                )
            {
                continue;
            }
            match key.as_str() {
                "enable_thinking" => {
                    let enabled = reasoning_bool(value, "chat_template_kwargs.enable_thinking")?;
                    merge_enable(
                        &mut controls,
                        enabled,
                        "chat_template_kwargs.enable_thinking",
                    )?;
                }
                "thinking" => {
                    let enabled = reasoning_bool(value, "chat_template_kwargs.thinking")?;
                    merge_enable(&mut controls, enabled, "chat_template_kwargs.thinking")?;
                }
                "thinking_mode" => {
                    let text = value.as_str().ok_or_else(|| {
                        "chat_template_kwargs.thinking_mode must be \"thinking\" or \"chat\""
                            .to_string()
                    })?;
                    controls.thinking_mode = Some(match text {
                        "thinking" => true,
                        "chat" => false,
                        other => {
                            return Err(format!(
                                "chat_template_kwargs.thinking_mode {other:?} is not supported; use thinking or chat"
                            ))
                        }
                    });
                }
                "reasoning_effort" => {
                    let (effort, numeric) =
                        reasoning_effort_text(value, "chat_template_kwargs.reasoning_effort")?;
                    merge_effort(
                        &mut controls,
                        effort,
                        numeric,
                        EffortSource::ChatTemplateKwargs,
                        "chat_template_kwargs.reasoning_effort",
                    )?;
                }
                "preserve_thinking" => {
                    controls.preserve_thinking = Some(reasoning_bool(
                        value,
                        "chat_template_kwargs.preserve_thinking",
                    )?);
                }
                other => {
                    return Err(format!(
                        "chat_template_kwargs.{other} is not supported: only enable_thinking, \
                         thinking, reasoning_effort and preserve_thinking are read"
                    ))
                }
            }
        }
    }
    // DeepSeek's hosted Chat Completions API documents this top-level object
    // (`{"type": "enabled"|"disabled"}`, nullable) and gives `type` precedence
    // over `reasoning_effort` for selecting the mode
    // (`api-docs.deepseek.com/api/create-chat-completion`). The model's
    // reference encoder takes the same switch as `thinking_mode`
    // (`thinking` vs `chat`). The NVIDIA runtime reads the field only on
    // Messages (`server/protocol/decode.rs:501-510`); that is the baseline's
    // gap, not the model contract (`david/ember#456` row 23).
    if let Some(value) = req.get("thinking").filter(|value| !value.is_null()) {
        match value {
            serde_json::Value::Bool(enabled) => {
                merge_enable(&mut controls, *enabled, "thinking")?;
            }
            serde_json::Value::Object(object) => {
                let mut enabled = None;
                for (key, value) in object {
                    match key.as_str() {
                        "type" => {
                            let text = value.as_str().ok_or_else(|| {
                                "thinking.type must be \"enabled\" or \"disabled\"".to_string()
                            })?;
                            enabled = Some(match text {
                                "enabled" => true,
                                "disabled" => false,
                                other => {
                                    return Err(format!(
                                        "thinking.type {other:?} is not supported; use enabled \
                                         or disabled"
                                    ))
                                }
                            });
                        }
                        "effort" => {
                            let (effort, numeric) =
                                reasoning_effort_text(value, "thinking.effort")?;
                            merge_effort(
                                &mut controls,
                                effort,
                                numeric,
                                EffortSource::ThinkingObject,
                                "thinking.effort",
                            )?;
                        }
                        "keep" => {
                            controls.preserve_thinking =
                                Some(reasoning_bool(value, "thinking.keep")?);
                        }
                        other => {
                            return Err(format!(
                                "thinking.{other} is not supported: only type, effort and keep \
                                 are read"
                            ))
                        }
                    }
                }
                let enabled = enabled.ok_or_else(|| {
                    "thinking object requires type enabled or disabled".to_string()
                })?;
                merge_enable(&mut controls, enabled, "thinking")?;
            }
            _ => {
                return Err(
                    "thinking must be a boolean or an object with type enabled/disabled"
                        .to_string(),
                )
            }
        }
    }
    if let Some(value) = req.get("enable_thinking").filter(|value| !value.is_null()) {
        // The official chat decoder copies this top-level option straight into
        // the frontend's template options (`server/protocol/decode.rs:539-549`).
        let enabled = reasoning_bool(value, "enable_thinking")?;
        merge_enable(&mut controls, enabled, "enable_thinking")?;
    }
    if let Some(value) = req.get("reasoning_effort").filter(|value| !value.is_null()) {
        let (effort, numeric) = reasoning_effort_text(value, "reasoning_effort")?;
        merge_effort(
            &mut controls,
            effort,
            numeric,
            EffortSource::TopLevel,
            "reasoning_effort",
        )?;
    }
    // The official encoder resolves `thinking_mode` first and falls back to
    // `enable_thinking`; an explicit thinking_mode therefore wins.
    if let Some(mode) = controls.thinking_mode {
        controls.enable_thinking = Some(mode);
    }
    if let Some(effort) = &controls.effort {
        if !valid_reasoning_effort(effort) {
            return Err(format!(
                "reasoning_effort {effort:?} is not supported; use {}",
                REASONING_EFFORT_NAMES.join(", ")
            ));
        }
    }
    Ok(controls)
}

/// The named levels every frontend maps. One list drives both the accepted
/// set and the gate's error text, so an accepted spelling is never omitted
/// from the advice.
pub(crate) const REASONING_EFFORT_NAMES: [&str; 9] = [
    "none", "off", "minimal", "low", "medium", "high", "xhigh", "max", "ultra",
];

/// The union both renderers accept at admission: the protocol aliases plus
/// any numeric spelling. The range belongs to the frontend: the DSML recipe
/// accepts an integer 1..=100 and refuses the rest with the official text
/// (`helios/src/frontend/deepseek.rs:191-219`), while a legacy template maps
/// named levels only. Keeping the range out of this gate is what lets each
/// frontend refuse with its own message.
pub(crate) fn valid_reasoning_effort(effort: &str) -> bool {
    REASONING_EFFORT_NAMES.contains(&effort) || effort.parse::<f64>().is_ok()
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn reasoning_control_errors(req: &serde_json::Value, dsml: bool) -> Vec<String> {
    reasoning_control_errors_inner(req, dsml).0
}

pub(super) fn reasoning_control_errors_inner(
    req: &serde_json::Value,
    dsml: bool,
) -> (Vec<String>, Option<ReasoningControls>) {
    // A DSV41 package refuses both non-official spellings even when the value
    // is null (`helios/src/frontend/deepseek.rs:130-159`); the official encoder
    // filters null only for options it recognises. Report the official text
    // before the generic boolean check so the client sees the same refusal.
    if dsml {
        if let Some(object) = req
            .get("chat_template_kwargs")
            .and_then(serde_json::Value::as_object)
        {
            let refusals: Vec<String> = ["thinking", "preserve_thinking"]
                .into_iter()
                .filter(|key| object.contains_key(*key))
                .map(|key| format!("unsupported DeepSeek prompt option: {key}"))
                .collect();
            if !refusals.is_empty() {
                return (refusals, None);
            }
        }
    }
    match reasoning_controls(req) {
        Ok(controls) => (Vec::new(), Some(controls)),
        Err(error) => (vec![error], None),
    }
}

/// The integer budget is the DeepSeek recipe's spelling; the legacy templates
/// map named levels only. Refuse it by name on those frontends before the
/// render gate, rather than letting the legacy mapper reject it after
/// admission.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn reasoning_budget_refusal(
    req: &serde_json::Value,
    dsml: bool,
) -> Option<crate::grammar_serve::GrammarRefusal> {
    if dsml {
        return None;
    }
    let controls = reasoning_controls(req).ok()?;
    reasoning_budget_refusal_from(&controls, false)
}

pub(super) fn reasoning_budget_refusal_from(
    controls: &ReasoningControls,
    dsml: bool,
) -> Option<crate::grammar_serve::GrammarRefusal> {
    if dsml || !controls.effort_is_integer {
        return None;
    }
    let effort = controls.effort.as_deref()?;
    Some(crate::grammar_serve::GrammarRefusal::invalid(format!(
        "reasoning_effort {effort:?} is the DeepSeek recipe's integer budget; this package's \
         chat template takes {}",
        REASONING_EFFORT_NAMES.join(", ")
    )))
}

/// The legacy templates' effort mapping. Their Jinja source accepts only
/// xhigh/low; `medium` deliberately renders no preamble. The OpenAI aliases
/// are normalized here so `high`, `max` and `minimal` do not become a 400 on
/// a package whose template has the switch.
pub(crate) fn legacy_effort_level(effort: &str) -> Result<Option<&'static str>, String> {
    match effort {
        "none" | "off" => Ok(None),
        "minimal" | "low" => Ok(Some("low")),
        "medium" => Ok(Some("medium")),
        "high" | "xhigh" | "max" | "ultra" => Ok(Some("xhigh")),
        other => Err(format!(
            "reasoning_effort {other:?} is not supported; use {}",
            REASONING_EFFORT_NAMES.join(", ")
        )),
    }
}

/// Apply request-level thinking controls to the render options.
///
/// `reasoning_effort` is DeepSeek-recipe material: the DSML frontend forwards
/// its aliases and integer budgets. The other families previously ignored the
/// control; they now map it onto their template's thinking switch and the
/// xhigh/low preamble, so a coding agent's non-neutral control is never
/// silently dropped.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn apply_reasoning_controls(
    opts: &mut ember_core::RenderOptions,
    req: &serde_json::Value,
    dsml: bool,
) -> Result<()> {
    if dsml {
        // The official DSV41 encoder's option list carries `thinking_mode`,
        // `enable_thinking`, `reasoning_effort`, `add_generation_prompt`,
        // `continue_final_message`, `drop_thinking`, tools/format controls and
        // the token globals (`helios/src/frontend/deepseek.rs:130-159`). Every
        // other key that reaches it is refused by name, including a null
        // value: its null filter applies only to the options it recognises, and
        // `thinking`/`preserve_thinking` are not among them.
        if let Some(object) = req
            .get("chat_template_kwargs")
            .and_then(serde_json::Value::as_object)
        {
            for key in ["thinking", "preserve_thinking"] {
                if object.contains_key(key) {
                    anyhow::bail!("unsupported DeepSeek prompt option: {key}");
                }
            }
        }
    }
    let controls = reasoning_controls(req).map_err(|message| anyhow::anyhow!(message))?;
    apply_reasoning_controls_from(opts, &controls, dsml)
}

pub(super) fn apply_reasoning_controls_from(
    opts: &mut ember_core::RenderOptions,
    controls: &ReasoningControls,
    dsml: bool,
) -> Result<()> {
    if let Some(effort) = &controls.effort {
        if dsml {
            // Match Flare `708be5b64e` protocol-layer Chat effort normalization
            // (`helios/src/server/protocol/decode.rs:807-825,872-891` +
            // `server/request.rs:679-694`): top-level `"none"` disables thinking
            // (unless overridden) and withholds `reasoning_effort`, `"minimal"`
            // -> `"low"`, `"medium"` -> `"high"`. Non-normalized strings such as
            // `"off"` and `"ultra"` are NOT withheld by Flare's Chat decoder
            // (`withheld_chat_effort = false` at `decode.rs:872-891`), so they
            // reach `frontend/deepseek.rs:191-219` raw and return 400. Explicit
            // `chat_template_kwargs.reasoning_effort` likewise bypasses
            // normalization (`decode.rs:895-904`) and enforces
            // `frontend/deepseek.rs:191-219` directly.
            if !controls.effort_is_integer && !controls.effort_from_raw_kwargs() && effort == "none"
            {
                opts.reasoning_effort = None;
                if controls.enable_thinking.is_none() {
                    opts.enable_thinking = Some(false);
                }
            } else {
                let resolved = if controls.effort_is_integer {
                    effort
                        .parse::<u32>()
                        .ok()
                        .filter(|score| (1..=100).contains(score))
                        .map(|_| effort.as_str())
                } else if !controls.effort_from_raw_kwargs() {
                    match effort.as_str() {
                        "minimal" | "low" => Some("low"),
                        "medium" | "high" => Some("high"),
                        "xhigh" => Some("xhigh"),
                        "max" => Some("max"),
                        _ => None,
                    }
                } else {
                    match effort.as_str() {
                        "low" | "high" | "xhigh" | "max" => Some(effort.as_str()),
                        _ => None,
                    }
                };
                let Some(resolved) = resolved else {
                    anyhow::bail!(
                        "reasoning_effort must be an integer from 1 through 100 or low, high, \
                         xhigh, or max"
                    );
                };
                opts.reasoning_effort = Some(resolved.to_string());
                if controls.enable_thinking.is_none() {
                    opts.enable_thinking = Some(true);
                }
            }
        } else if let Some(level) =
            legacy_effort_level(effort).map_err(|message| anyhow::anyhow!(message))?
        {
            opts.reasoning_effort = Some(level.to_string());
            if controls.enable_thinking.is_none() {
                opts.enable_thinking = Some(true);
            }
        } else if controls.enable_thinking.is_none() {
            opts.enable_thinking = Some(false);
        }
    }
    if let Some(enabled) = controls.enable_thinking {
        opts.enable_thinking = Some(enabled);
    }
    if let Some(preserve) = controls.preserve_thinking {
        opts.preserve_thinking = Some(preserve);
    }
    Ok(())
}
