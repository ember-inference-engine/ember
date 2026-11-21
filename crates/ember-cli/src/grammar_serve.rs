//! Structured-output serving: the package capability, the HTTP surface and the
//! live grammar state machine.
//!
//! The mask compiler is `ember_core::grammar` (llguidance over the package's own
//! tokenizer). This module decides whether a package may advertise grammar, maps
//! `response_format`, and owns the per-request mask that is staged on every
//! sampling launch. The package contract is: an absent `Facts.f12` means
//! "no claim" (unconstrained serving only, typed 400 for grammar requests); a
//! claim requires the buffer trio and a real `grammar_mask_kernel` binding, and
//! any malformed or unbacked claim refuses the boot.

use std::collections::HashSet;

use anyhow::{Context, Result};
use ember_core::grammar::{GrammarEngine, GrammarRequest, GrammarStep};
use ember_core::grammar_claim::{self, GrammarClaimError, GrammarClaimView};
use ember_core::grammar_schema;
use ember_core::FrameWrite;
use serde_json::{json, Value};

use crate::contract_stage::PackageContracts;
use crate::Session;

/// One package's live grammar environment (built only for a valid claim).
pub(crate) struct GrammarBoot {
    pub engine: GrammarEngine,
    pub mask_words: usize,
}

/// A 400 refusal with a named code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GrammarRefusal {
    code: &'static str,
    message: String,
}

impl GrammarRefusal {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self {
            code: "invalid_request",
            message: message.into(),
        }
    }

    pub fn unsupported(message: impl Into<String>) -> Self {
        Self {
            code: "grammar_unsupported",
            message: message.into(),
        }
    }

    /// A template/frontend contract that cannot execute for this request.
    pub fn template(message: impl Into<String>) -> Self {
        Self {
            code: "template_required",
            message: message.into(),
        }
    }

    /// A native family whose external encoder asset is absent or malformed.
    pub fn external_encoder(message: impl Into<String>) -> Self {
        Self {
            code: "external_encoder_required",
            message: message.into(),
        }
    }

    /// A request schema outside the enforced subset. The payload comes from
    /// `ember_core::grammar_schema`, which names the offending keyword and its
    /// JSON-pointer path; this constructor keeps that detail in the 400 so a
    /// client can fix the request without guessing.
    pub fn unsupported_schema(refusal: &grammar_schema::SchemaRefusal) -> Self {
        Self {
            code: refusal.code(),
            message: format!(
                "unsupported JSON schema: keyword `{}` at `{}`: {}",
                refusal.keyword, refusal.path, refusal.reason
            ),
        }
    }

    pub fn status(&self) -> &'static str {
        "400 Bad Request"
    }

    pub fn code(&self) -> &'static str {
        self.code
    }

    pub fn message(&self) -> &str {
        &self.message
    }

    pub fn error_type(&self) -> &'static str {
        "invalid_request_error"
    }
}

impl std::fmt::Display for GrammarRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for GrammarRefusal {}

/// Parse the OpenAI `response_format` control into a JSON Schema, or `None` for
/// a text request. The schema is checked against the enforced subset
/// (`ember_core::grammar_schema`) here, before the grammar engine sees it.
pub(crate) fn response_format_schema(req: &Value) -> Result<Option<Value>, GrammarRefusal> {
    let Some(format) = req.get("response_format") else {
        return Ok(None);
    };
    if format.is_null() {
        return Ok(None);
    }
    let Some(object) = format.as_object() else {
        return Err(GrammarRefusal::invalid("response_format must be an object"));
    };
    match object.get("type").and_then(Value::as_str) {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(validated(json!({"type": "object"}))?)),
        Some("json_schema") => {
            let schema = object
                .get("json_schema")
                .and_then(|s| s.get("schema"))
                .ok_or_else(|| {
                    GrammarRefusal::invalid(
                        "response_format json_schema requires json_schema.schema",
                    )
                })?;
            if !schema.is_object() {
                return Err(GrammarRefusal::invalid(
                    "response_format json_schema.schema must be an object",
                ));
            }
            Ok(Some(validated(schema.clone())?))
        }
        Some(other) => Err(GrammarRefusal::invalid(format!(
            "response_format type {other:?} is not supported; use text, json_object or json_schema"
        ))),
        None => Err(GrammarRefusal::invalid("response_format requires a type")),
    }
}

/// The enforced-subset gate every request schema passes through before the
/// grammar compiler sees it.
fn validated(schema: Value) -> Result<Value, GrammarRefusal> {
    grammar_schema::validate(&schema)
        .map_err(|refusal| GrammarRefusal::unsupported_schema(&refusal))?;
    Ok(schema)
}

/// The largest `tools` array this surface accepts. OpenAI's own tool list is
/// small; a 32 MiB body must not turn validation into a quadratic scan or an
/// unbounded `anyOf`/preamble.
pub(crate) const MAX_TOOLS: usize = 128;

/// One declared function tool. `description` is prompt material only; the
/// grammar constrains `name` and `arguments`.
///
/// `parameters` is a schema document in its own right: its local `$ref`s are
/// relative to its root. [`tool_grammar`] rebases them when it embeds the
/// document under `properties.arguments` (or an `anyOf` alternative), so the
/// stored document is never rewritten.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ToolDecl {
    pub name: String,
    pub description: Option<String>,
    pub parameters: Value,
    /// The request carried a `parameters` member. The production encoder
    /// renders `{}` only when the member was absent; the grammar still gets
    /// the `{"type": "object"}` default.
    pub parameters_declared: bool,
    /// `function.strict` as accepted. The grammar is always enforced, but the
    /// declaration handed to the package template must preserve what the
    /// client wrote, including an explicit `false`.
    pub strict: Option<bool>,
}

/// Which declared tool a tool request may call. `None` (on [`ToolPlan`]) is
/// `tool_choice: "none"`: the tools are declared but not called, so no grammar
/// is enforced and no prompt preamble is added.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ToolChoicePlan {
    /// `auto` or `required`: exactly one of the declared tools.
    Any,
    /// A `{"type":"function","function":{"name":X}}` object: only that one.
    Only(usize),
}

/// A parsed and validated chat `tools`/`tool_choice` request.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ToolPlan {
    pub tools: Vec<ToolDecl>,
    /// `None` for `tool_choice: "none"` and for a neutral empty declaration.
    pub choice: Option<ToolChoicePlan>,
    /// `parallel_tool_calls` exactly as the request spelled it. `None` is the
    /// default (allowed); native parsers treat it as true, the legacy JSON
    /// grammar allows its usual one call but refuses an explicit `true`.
    pub parallel: Option<bool>,
    /// `tool_choice: "required"` (as opposed to `auto`).
    pub required: bool,
}

impl ToolPlan {
    /// Whether this request's answer is constrained to a tool call. A neutral
    /// `tools: []` is never constraining.
    pub fn constraining(&self) -> bool {
        !self.tools.is_empty() && self.choice.is_some()
    }

    /// Whether this request declared no functions at all.
    pub fn neutral(&self) -> bool {
        self.tools.is_empty()
    }

    /// The one function a named `tool_choice` selects.
    pub fn selected_name(&self) -> Option<&str> {
        match self.choice {
            Some(ToolChoicePlan::Only(index)) => {
                self.tools.get(index).map(|decl| decl.name.as_str())
            }
            _ => None,
        }
    }

    /// The `tools` array the package's own template receives. The OpenAI
    /// envelope is preserved: both template families unwrap `function`
    /// themselves.
    ///
    /// `dsml` selects the DeepSeek production encoder's declaration: an
    /// absent `parameters` member is omitted there, and the encoder writes
    /// `{}`. The other native templates keep the historical
    /// `{"type":"object"}` default, so their prompts do not change.
    pub fn declarations_json(&self, dsml: bool) -> Vec<Value> {
        self.tools
            .iter()
            .map(|decl| {
                let mut function = serde_json::Map::new();
                function.insert("name".into(), json!(decl.name));
                if let Some(description) = &decl.description {
                    function.insert("description".into(), json!(description));
                }
                if decl.parameters_declared || !dsml {
                    function.insert("parameters".into(), decl.parameters.clone());
                }
                if let Some(strict) = decl.strict {
                    function.insert("strict".into(), json!(strict));
                }
                json!({"type": "function", "function": function})
            })
            .collect()
    }

    /// The tools this request may actually call, in the order the grammar's
    /// alternatives use.
    pub fn callable(&self) -> impl Iterator<Item = &ToolDecl> {
        let only = match self.choice {
            Some(ToolChoicePlan::Only(index)) => Some(index),
            _ => None,
        };
        self.tools
            .iter()
            .enumerate()
            .filter(move |(index, _)| only.is_none_or(|only| only == *index))
            .map(|(_, decl)| decl)
    }
}

/// `^[A-Za-z0-9_-]{1,64}$`, checked without a regex engine.
fn valid_tool_name(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn invalid_tools(index: usize, reason: impl std::fmt::Display) -> GrammarRefusal {
    GrammarRefusal::invalid(format!("tools[{index}] {reason}"))
}

/// Parse one `tools[]` entry: `{"type":"function","function":{...}}` with the
/// function keys a strict tool declaration carries. Unknown keys anywhere are
/// refused rather than dropped, because a dropped field changes what the model
/// is told the function accepts.
fn parse_tool_entry(index: usize, entry: &Value) -> Result<ToolDecl, GrammarRefusal> {
    let Some(object) = entry.as_object() else {
        return Err(invalid_tools(index, "must be an object"));
    };
    for key in object.keys() {
        if key != "type" && key != "function" {
            return Err(invalid_tools(
                index,
                format!("has unknown key {key:?}; expected only type and function"),
            ));
        }
    }
    match object.get("type").and_then(Value::as_str) {
        Some("function") => {}
        Some(other) => {
            return Err(invalid_tools(
                index,
                format!("type {other:?} is not supported; only function tools are served"),
            ))
        }
        None => return Err(invalid_tools(index, "requires type: \"function\"")),
    }
    let Some(function) = object.get("function").and_then(Value::as_object) else {
        return Err(invalid_tools(index, "requires a function object"));
    };
    for key in function.keys() {
        if !matches!(
            key.as_str(),
            "name" | "description" | "parameters" | "strict"
        ) {
            return Err(invalid_tools(
                index,
                format!("function has unknown key {key:?}"),
            ));
        }
    }
    let name = function
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid_tools(index, "function.name must be a string"))?;
    if !valid_tool_name(name) {
        return Err(invalid_tools(
            index,
            format!("function.name {name:?} must match ^[A-Za-z0-9_-]{{1,64}}$"),
        ));
    }
    let description = match function.get("description") {
        None => None,
        Some(Value::String(description)) => Some(description.clone()),
        Some(_) => {
            return Err(invalid_tools(
                index,
                "function.description must be a string",
            ))
        }
    };
    let parameters_declared = function.get("parameters").is_some();
    let parameters = match function.get("parameters") {
        None => json!({"type": "object"}),
        Some(parameters @ Value::Object(object)) => {
            if object.is_empty() {
                json!({"type": "object"})
            } else {
                parameters.clone()
            }
        }
        Some(_) => {
            return Err(invalid_tools(
                index,
                "function.parameters must be an object",
            ))
        }
    };
    // The wire contract is a JSON object at ToolEnd. Refuse a schema whose root
    // is another JSON type at admission: the legacy grammar would otherwise
    // complete an array/string call that the parser must reject after
    // generation.
    if parameters.get("type").and_then(Value::as_str) != Some("object") {
        return Err(invalid_tools(
            index,
            "function.parameters must describe a JSON object (root type \"object\")",
        ));
    }
    // Validated as its own document: a local `$ref` here is relative to this
    // parameters root. `tool_grammar` rebases the refs when it embeds the
    // document in the call wrapper.
    grammar_schema::validate(&parameters)
        .map_err(|refusal| GrammarRefusal::unsupported_schema(&refusal))?;
    let strict = match function.get("strict") {
        None => None,
        // `strict` is accepted in both spellings: the grammar is always
        // enforced in this build, so `strict: false` does not widen it. Both
        // are preserved in the declaration the template renders.
        Some(Value::Bool(strict)) => Some(*strict),
        Some(_) => {
            return Err(invalid_tools(index, "function.strict must be a boolean"));
        }
    };
    Ok(ToolDecl {
        name: name.to_string(),
        description,
        parameters,
        parameters_declared,
        strict,
    })
}

/// The name a named `tool_choice` selects, or a refusal for any other object.
fn parse_tool_choice_object(choice: &Value) -> Result<String, GrammarRefusal> {
    let Some(object) = choice.as_object() else {
        return Err(GrammarRefusal::invalid(
            "tool_choice must be \"auto\", \"required\", \"none\" or {\"type\":\"function\",\
             \"function\":{\"name\":...}}",
        ));
    };
    for key in object.keys() {
        if key != "type" && key != "function" {
            return Err(GrammarRefusal::invalid(format!(
                "tool_choice has unknown key {key:?}"
            )));
        }
    }
    if object.get("type").and_then(Value::as_str) != Some("function") {
        return Err(GrammarRefusal::invalid(
            "tool_choice object must have type: \"function\"",
        ));
    }
    let Some(function) = object.get("function").and_then(Value::as_object) else {
        return Err(GrammarRefusal::invalid(
            "tool_choice requires a function object",
        ));
    };
    if function.keys().any(|key| key != "name") {
        return Err(GrammarRefusal::invalid(
            "tool_choice.function accepts only name",
        ));
    }
    function
        .get("name")
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| GrammarRefusal::invalid("tool_choice.function.name must be a string"))
}

/// Whether a `stop` control would cut an enforced tool-call document.
pub(crate) fn non_empty_stop(req: &Value) -> bool {
    match req.get("stop") {
        None | Some(Value::Null) => false,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(_) => false,
    }
}

/// Parse and validate a chat request's tool controls. Structural refusals are
/// decided here, before any capability check, so a malformed `tools` body names
/// its offender even on a package that cannot serve tools.
///
/// The cross-control refusals live here too because they are properties of the
/// request, not of the package: one grammar per request (`response_format`),
/// no stop string cutting the enforced JSON, no logprobs over a grammar lane,
/// and one call only (`parallel_tool_calls: true`).
pub(crate) fn tool_plan(req: &Value) -> Result<Option<ToolPlan>, GrammarRefusal> {
    let tools = req.get("tools").filter(|value| !value.is_null());
    let choice = req.get("tool_choice").filter(|value| !value.is_null());
    if tools.is_none() && choice.is_none() {
        return Ok(None);
    }
    let Some(tools) = tools else {
        // A `tool_choice` without a `tools` array is not a tool request. The
        // production converter accepts every shape here and resolves it to
        // `auto` with no definitions; only a malformed control is refused.
        if let Some(value) = req
            .get("parallel_tool_calls")
            .filter(|value| !value.is_null())
        {
            if !value.is_boolean() {
                return Err(GrammarRefusal::invalid(
                    "parallel_tool_calls must be a boolean",
                ));
            }
        }
        match choice {
            Some(Value::String(value)) => {
                if matches!(value.as_str(), "auto" | "required" | "none") {
                    return Ok(None);
                }
                return Err(GrammarRefusal::invalid(format!(
                    "tool_choice {value:?} is not supported; use auto, required, none or a \
                     named function"
                )));
            }
            Some(Value::Object(_)) => return Ok(None),
            _ => {
                return Err(GrammarRefusal::invalid(
                    "tool_choice must be a string or a function object",
                ))
            }
        }
    };
    let Some(entries) = tools.as_array() else {
        return Err(GrammarRefusal::invalid(
            "tools must be an array of function tools",
        ));
    };
    // Validate the control even on a neutral empty declaration: a non-boolean
    // value is malformed whether or not any function is offered.
    if let Some(value) = req
        .get("parallel_tool_calls")
        .filter(|value| !value.is_null())
    {
        if !value.is_boolean() {
            return Err(GrammarRefusal::invalid(
                "parallel_tool_calls must be a boolean",
            ));
        }
    }
    if entries.is_empty() {
        // A neutral `tools: []` is not an error: no function is offered and the
        // request follows the plain chat path. `auto` and `none` are neutral;
        // a required/named choice with nothing declared is unsatisfiable.
        let neutral = match choice {
            None => true,
            Some(Value::String(value)) => matches!(value.as_str(), "auto" | "none"),
            Some(_) => false,
        };
        if neutral {
            return Ok(Some(ToolPlan {
                tools: Vec::new(),
                choice: None,
                parallel: None,
                required: false,
            }));
        }
        return Err(GrammarRefusal::invalid(
            "tools must declare at least one function",
        ));
    }
    if entries.len() > MAX_TOOLS {
        return Err(GrammarRefusal::invalid(format!(
            "tools declares {} functions; at most {MAX_TOOLS} are accepted",
            entries.len()
        )));
    }
    let mut declared: Vec<ToolDecl> = Vec::with_capacity(entries.len());
    let mut names: HashSet<String> = HashSet::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        let decl = parse_tool_entry(index, entry)?;
        if !names.insert(decl.name.clone()) {
            return Err(invalid_tools(
                index,
                format!("duplicates the tool name {:?}", decl.name),
            ));
        }
        declared.push(decl);
    }
    let mut required = false;
    let selected = match choice {
        None => Some(ToolChoicePlan::Any),
        Some(Value::String(choice)) => match choice.as_str() {
            "auto" => Some(ToolChoicePlan::Any),
            "required" => {
                required = true;
                Some(ToolChoicePlan::Any)
            }
            "none" => None,
            other => {
                return Err(GrammarRefusal::invalid(format!(
                    "tool_choice {other:?} is not supported; use auto, required, none or a \
                     named function"
                )))
            }
        },
        Some(object @ Value::Object(_)) => {
            let name = parse_tool_choice_object(object)?;
            let index = declared
                .iter()
                .position(|decl| decl.name == name)
                .ok_or_else(|| {
                    GrammarRefusal::invalid(format!(
                        "tool_choice names {name:?}, which is not a declared function"
                    ))
                })?;
            Some(ToolChoicePlan::Only(index))
        }
        Some(_) => {
            return Err(GrammarRefusal::invalid(
                "tool_choice must be a string or a function object",
            ))
        }
    };
    let parallel = match req
        .get("parallel_tool_calls")
        .filter(|value| !value.is_null())
    {
        None => None,
        Some(Value::Bool(value)) => Some(*value),
        Some(_) => {
            return Err(GrammarRefusal::invalid(
                "parallel_tool_calls must be a boolean",
            ))
        }
    };
    if req
        .get("response_format")
        .is_some_and(|value| !value.is_null())
    {
        return Err(GrammarRefusal::invalid(
            "response_format and tools cannot be combined: a request has one output grammar",
        ));
    }
    let logprobs = req
        .get("logprobs")
        .is_some_and(|value| !value.is_null() && value != &Value::Bool(false));
    let top_logprobs = req.get("top_logprobs").and_then(Value::as_u64).unwrap_or(0);
    if logprobs || top_logprobs > 0 {
        return Err(GrammarRefusal::invalid(
            "logprobs cannot be combined with tools: tool-call frames are not projected \
             through the logprob sink",
        ));
    }
    Ok(Some(ToolPlan {
        tools: declared,
        choice: selected,
        parallel,
        required,
    }))
}

/// Validate the assistant/tool history that a tool request carries.
///
/// A duplicate assistant call id names the same result twice, and a tool
/// message that matches no earlier assistant call has no result slot. Both are
/// malformed conversations, not model output: refuse them before tokenization
/// or any device work. The pre-registered X2/X3 rows require a typed
/// `invalid_request` naming `tool_call_id`.
pub(crate) fn validate_tool_history(req: &Value) -> Result<(), GrammarRefusal> {
    let Some(messages) = req.get("messages").and_then(Value::as_array) else {
        return Ok(());
    };
    let mut seen: HashSet<&str> = HashSet::new();
    for (index, message) in messages.iter().enumerate() {
        let role = message.get("role").and_then(Value::as_str);
        if role == Some("assistant") {
            if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
                for (call_index, call) in calls.iter().enumerate() {
                    let Some(id) = call.get("id").and_then(Value::as_str) else {
                        return Err(GrammarRefusal::invalid(format!(
                            "messages[{index}].tool_calls[{call_index}].id must be a string"
                        )));
                    };
                    if id.is_empty() {
                        return Err(GrammarRefusal::invalid(format!(
                            "messages[{index}].tool_calls[{call_index}].id must be nonempty"
                        )));
                    }
                    if !seen.insert(id) {
                        return Err(GrammarRefusal::invalid(format!(
                            "messages[{index}].tool_calls[{call_index}] duplicates \
                             tool_call_id \"{id}\""
                        )));
                    }
                }
            }
        } else if role == Some("tool") {
            let Some(id) = message.get("tool_call_id").and_then(Value::as_str) else {
                return Err(GrammarRefusal::invalid(format!(
                    "messages[{index}].tool_call_id must be a string"
                )));
            };
            if !seen.contains(id) {
                return Err(GrammarRefusal::invalid(format!(
                    "messages[{index}].tool_call_id \"{id}\" does not match any earlier \
                     assistant tool call"
                )));
            }
        }
    }
    Ok(())
}

/// Whether this request's answer is a required tool call. `tool_choice: none`
/// and an absent control are not tool requests. Retained as the family-neutral
/// predicate its unit tests exercise; serving decides the native/legacy split.
#[allow(dead_code)]
pub(crate) fn tool_request(req: &Value) -> bool {
    tool_plan(req)
        .ok()
        .flatten()
        .is_some_and(|plan| plan.constraining())
}

/// Chat tools are served only on POST /v1/chat/completions; every other route
/// keeps the refusal it already had for these controls.
pub(crate) fn tool_route_refusal(path: &str) -> Option<GrammarRefusal> {
    let path = path.split('?').next().unwrap_or(path);
    (path != "/v1/chat/completions").then(|| {
        GrammarRefusal::invalid(
            "tools are supported only by the chat completions route; this server does not \
             execute tool calls on other routes",
        )
    })
}

/// Tool history cannot be re-rendered by this build's template path, so it is
/// refused instead of silently dropped: a request whose earlier turns carry
/// tool calls would otherwise be answered as if they never happened.
pub(crate) fn tool_history_refusal(req: &Value) -> Option<GrammarRefusal> {
    let messages = req.get("messages")?.as_array()?;
    messages.iter().find_map(|message| {
        let role = message.get("role").and_then(Value::as_str);
        let carried = message
            .get("tool_calls")
            .is_some_and(|value| !value.is_null())
            || message
                .get("tool_call_id")
                .is_some_and(|value| !value.is_null());
        (role == Some("tool") || carried).then(|| {
            GrammarRefusal::invalid(
                "tool history is not supported: this build does not render earlier tool calls \
                 or tool results into the prompt",
            )
        })
    })
}

/// The grammar one tool request enforces: a single call whose `name` is the
/// selected function's constant and whose `arguments` is that function's
/// declared `parameters` schema.
pub(crate) fn tool_grammar(plan: &ToolPlan) -> Value {
    // `parameters` was validated as its own document, so its local refs are
    // relative to that document. Embedding it under `arguments` moves its
    // root: rebase the cloned document's refs to the embed point.
    let schema = |decl: &ToolDecl, prefix: &str| {
        let mut wrapper = json!({
            "type": "object",
            "properties": {
                "name": {"const": decl.name},
                "arguments": decl.parameters,
            },
            "required": ["name", "arguments"],
            "additionalProperties": false,
        });
        let arguments = wrapper
            .get_mut("properties")
            .and_then(|properties| properties.get_mut("arguments"))
            .expect("the wrapper is built with a properties.arguments schema");
        grammar_schema::rebase_local_refs(arguments, prefix);
        wrapper
    };
    // `tool_plan` refuses an empty array and an unknown named tool, so a plan
    // built by it always has at least one callable tool.
    let callable: Vec<&ToolDecl> = plan.callable().collect();
    match callable.as_slice() {
        [only] => schema(only, "#/properties/arguments"),
        many => json!({
            "anyOf": many
                .iter()
                .enumerate()
                .map(|(index, decl)| {
                    schema(decl, &format!("#/anyOf/{index}/properties/arguments"))
                })
                .collect::<Vec<_>>()
        }),
    }
}

/// The system preamble a constraining tool request needs. The template has no
/// tool block (text-only rendering), so the server states the call contract in
/// a system message: the exact JSON shape and the declared functions.
pub(crate) fn tool_preamble(plan: &ToolPlan) -> String {
    let tools: Vec<Value> = plan
        .callable()
        .map(|decl| {
            json!({
                "name": decl.name,
                "description": decl.description,
                "parameters": decl.parameters,
            })
        })
        .collect();
    format!(
        "You have access to these functions:\n{tools}\n\nCall exactly one function and reply \
         with only JSON `{{\"name\":<function name>,\"arguments\":<JSON arguments>}}`, where \
         \"name\" is one of the function names above and \"arguments\" is a JSON value that \
         satisfies that function's \"parameters\" schema. Do not write prose or code fences.",
        tools = Value::Array(tools)
    )
}

/// Put the tool preamble in the system turn: appended to an existing first
/// system message, else inserted first. The rest of the conversation is
/// untouched.
pub(crate) fn apply_tool_preamble(messages: &mut Vec<ember_core::Message>, preamble: &str) {
    match messages.first_mut() {
        Some(first) if first.role == "system" => {
            if first.content.is_empty() {
                first.content = preamble.to_string();
            } else {
                first.content.push_str("\n\n");
                first.content.push_str(preamble);
            }
        }
        _ => messages.insert(0, ember_core::Message::system(preamble)),
    }
}

/// One parsed tool call from the model's answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ToolCall {
    pub name: String,
    /// The `arguments` value re-serialized compactly: it becomes the wire
    /// `function.arguments` string.
    pub arguments: String,
}

/// Parse the model answer the tool grammar produced. The answer must be one
/// object with exactly `name` and `arguments`, and `name` must be a function
/// this request declared; anything else (truncated JSON, prose, an extra key)
/// is `None` and left to the caller's finish-reason policy.
pub(crate) fn parse_tool_call(plan: &ToolPlan, answer: &str) -> Option<ToolCall> {
    let value: Value = serde_json::from_str(answer.trim()).ok()?;
    let object = value.as_object()?;
    if object.len() != 2 || !object.contains_key("name") || !object.contains_key("arguments") {
        return None;
    }
    let name = object.get("name")?.as_str()?;
    if !plan.callable().any(|decl| decl.name == name) {
        return None;
    }
    // Upstream's ToolEnd rejects a non-object `arguments`; accepting an array
    // here would put a shape on the wire the parser contract excludes.
    let arguments = object.get("arguments")?;
    if !arguments.is_object() {
        return None;
    }
    Some(ToolCall {
        name: name.to_string(),
        arguments: arguments.to_string(),
    })
}

/// The `choices[0].message` a tool call returns. `content` is explicitly null:
/// the whole assistant turn is the call.
pub(crate) fn tool_call_message(call: &ToolCall, id: &str) -> Value {
    json!({
        "role": "assistant",
        "content": Value::Null,
        "tool_calls": [{
            "id": id,
            "type": "function",
            "function": {
                "name": call.name,
                "arguments": call.arguments,
            },
        }],
    })
}

/// One request's grammar state: the mask for the *next* token, and whether the
/// grammar has already ended.
pub(crate) struct GrammarLane {
    request: GrammarRequest,
    pub mask: Vec<u32>,
    pub complete: bool,
}

impl GrammarLane {
    /// Start a request and compute its admission mask. A grammar that admits no
    /// token at admission (an empty document, a root `$ref` cycle, `false`) is
    /// refused: a chat answer is never zero bytes with `finish_reason: stop`,
    /// and no sampling launch can produce it.
    pub fn new(engine: &GrammarEngine, schema: Value) -> Result<Self, GrammarRefusal> {
        let request = engine
            .request(schema)
            .map_err(|e| GrammarRefusal::invalid(format!("invalid JSON schema grammar: {e}")))?;
        let mut lane = Self {
            request,
            mask: Vec::new(),
            complete: false,
        };
        lane.next_mask()?;
        if lane.complete {
            return Err(GrammarRefusal::invalid(
                "the grammar admits no token at admission; the request is unsatisfiable",
            ));
        }
        Ok(lane)
    }

    fn next_mask(&mut self) -> Result<(), GrammarRefusal> {
        match self.request.step() {
            Ok(GrammarStep::Tokens(row)) => {
                if row.iter().all(|word| *word == 0) {
                    return Err(GrammarRefusal::invalid(
                        "the grammar admits no token at admission; the request is unsatisfiable",
                    ));
                }
                self.mask = row;
                Ok(())
            }
            Ok(GrammarStep::Complete) => {
                self.complete = true;
                self.mask.clear();
                Ok(())
            }
            Err(e) => Err(GrammarRefusal::invalid(format!(
                "grammar mask computation failed: {e}"
            ))),
        }
    }

    /// Advance over exactly the accepted/published token stream, then compute the
    /// next mask. Completion after the last token ends the lane with `stop`.
    pub fn advance(&mut self, tokens: &[u32]) -> Result<(), GrammarRefusal> {
        for token in tokens {
            if self.complete {
                return Err(GrammarRefusal::invalid(
                    "a token was published after the grammar completed",
                ));
            }
            self.request.consume(*token).map_err(|e| {
                GrammarRefusal::invalid(format!(
                    "the sampler published a token the grammar rejects: {e}"
                ))
            })?;
        }
        self.next_mask()
    }

    /// The mask to stage for a sampling launch. A completed grammar never reaches
    /// a launch; this is the live row otherwise.
    pub fn launch_mask(&self) -> &[u32] {
        &self.mask
    }
}

/// All-ones is the package's "grammar disabled" row. A capable package stages it
/// for every unconstrained lane so a previous request's row can never leak.
pub(crate) fn disabled_mask(words: usize) -> Vec<u32> {
    vec![u32::MAX; words]
}

/// A mask write at one request row. `launch` is the frame block the write belongs
/// to, so the caller can stage a different row for every decode step.
pub(crate) fn mask_write(launch: usize, row: usize, words: usize, mask: &[u32]) -> FrameWrite {
    assert_eq!(
        mask.len(),
        words,
        "a grammar mask row has the declared width"
    );
    let mut data = Vec::with_capacity(words * 4);
    for word in mask {
        data.extend_from_slice(&word.to_le_bytes());
    }
    FrameWrite {
        launch,
        buffer: "sampling_grammar_mask".to_string(),
        offset: (row * words * 4) as u64,
        alloc: None,
        data: Some(data),
        len: words * 4,
        addr: 0,
        synchronous: false,
        stream: None,
    }
}

/// One admission-mask write at an active lane row (0 in the single/prepare lane).
pub(crate) fn admission_mask_write(
    launch: usize,
    lane: usize,
    words: usize,
    mask: &[u32],
) -> FrameWrite {
    assert_eq!(
        mask.len(),
        words,
        "a grammar mask row has the declared width"
    );
    let mut data = Vec::with_capacity(words * 4);
    for word in mask {
        data.extend_from_slice(&word.to_le_bytes());
    }
    FrameWrite {
        launch,
        buffer: "admission_grammar_mask".to_string(),
        offset: (lane * words * 4) as u64,
        alloc: None,
        data: Some(data),
        len: words * 4,
        addr: 0,
        synchronous: false,
        stream: None,
    }
}

/// The admission enable flag for one active lane.
pub(crate) fn admission_enabled_write(launch: usize, lane: usize, enabled: bool) -> FrameWrite {
    FrameWrite {
        launch,
        buffer: "admission_grammar_enabled".to_string(),
        offset: (lane * 4) as u64,
        alloc: None,
        data: Some((i32::from(enabled)).to_le_bytes().to_vec()),
        len: 4,
        addr: 0,
        synchronous: false,
        stream: None,
    }
}

/// Whether a graph contains the real consumer: a `grammar_mask_kernel` node that
/// binds the plan address of `sampling_grammar_mask` as one of its arguments.
fn graph_consumes_mask(
    graph: &ember_core::Graph,
    rows: &[ember_core::manifest::CatalogRow],
    mask_va: u64,
) -> bool {
    graph.nodes().any(|node| {
        rows.get(node.catalog as usize).is_some_and(|row| {
            row.function.contains("grammar_mask_kernel")
                && node
                    .args
                    .iter()
                    .any(|arg| arg.as_slice() == mask_va.to_le_bytes())
        })
    })
}

/// Decide the package's grammar support at boot.
///
/// * no `Facts.f12` -> `None`: unconstrained serving only, grammar requests 400.
/// * valid claim + trio + `mask_words` + a consumer node in **every** sampling
///   graph -> `Some(engine)`.
/// * malformed claim, missing trio, wrong width or missing consumer -> boot
///   error, never a silent unconstrained boot.
pub(crate) fn detect(
    session: &mut Session,
    contracts: &PackageContracts,
    namespace: &str,
) -> Result<Option<GrammarBoot>> {
    let meta = session.pkg.metadata_of(&session.man_raw)?;
    let facts = meta.facts()?;
    let Some(claim) = facts.grammar else {
        return Ok(None);
    };

    let sampling_graphs = contracts
        .model
        .graphs
        .iter()
        .filter(|graph| matches!(graph.kind, 4 | 5 | 8 | 12))
        .count();

    // The pure validator owns every buffer and pinned-schema check. The graphs
    // are read only when the plan can back the mask address at all, so a plan
    // that is already invalid reports its buffer error instead of a graph one.
    let mask_present = session
        .plan
        .buffers
        .iter()
        .any(|buffer| buffer.name == grammar_claim::SAMPLING_MASK);
    let mask_va = if mask_present {
        crate::session::buffer_va(session, grammar_claim::SAMPLING_MASK)
    } else {
        None
    };
    let missing_backing = mask_present && sampling_graphs > 0 && mask_va.is_none();
    let mut consumer_bound = mask_va.is_some();
    let mut unbound_graph = None;
    if let Some(mask_va) = mask_va {
        for graph in contracts
            .model
            .graphs
            .iter()
            .filter(|graph| matches!(graph.kind, 4 | 5 | 8 | 12))
        {
            let parsed = session
                .pkg
                .graph(&meta, &session.pk, namespace, &graph.name)
                .with_context(|| {
                    format!(
                        "reading sampling graph {} for the grammar claim",
                        graph.name
                    )
                })?;
            if !graph_consumes_mask(&parsed, &session.dir.catalog, mask_va) {
                consumer_bound = false;
                unbound_graph = Some(graph.name.as_str());
                break;
            }
        }
    }

    // The pinned schema is read only when the claim names one; a missing asset
    // is left to the validator so the rejection is the typed
    // `PinnedSchemaMissing`, not a bare "no asset".
    let pinned_schema = if claim.schema_sha256.is_some()
        && meta
            .asset_names()?
            .iter()
            .any(|name| name == grammar_claim::GRAMMAR_SCHEMA_ASSET)
    {
        Some(session.pkg.read_blob(grammar_claim::GRAMMAR_SCHEMA_ASSET)?)
    } else {
        None
    };

    let view = GrammarClaimView {
        capability: claim,
        buffers: &session.plan.buffers,
        vocabulary: contracts.model.vocabulary,
        plan_concurrency: session.plan.concurrency,
        sampling_graphs,
        consumer_bound,
        pinned_schema: pinned_schema.as_deref(),
    };
    grammar_claim::validate_claim(&view)
        .map_err(|error| claim_boot_error(error, unbound_graph, missing_backing))?;

    let words = session
        .plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == grammar_claim::SAMPLING_MASK)
        .map(|buffer| buffer.shape[1] as usize)
        .unwrap_or(0);
    let tokenizer = session.pkg.read_blob("tokenizer")?;
    let engine = GrammarEngine::from_package(&tokenizer, &contracts.eos_ids(), words)
        .context("building the grammar engine from the package tokenizer")?;
    Ok(Some(GrammarBoot {
        engine,
        mask_words: words,
    }))
}

/// Map a validation verdict to the boot error, keeping the message
/// text for the cases the runtime has always reported by name.
fn claim_boot_error(
    error: GrammarClaimError,
    unbound_graph: Option<&str>,
    missing_backing: bool,
) -> anyhow::Error {
    match &error {
        GrammarClaimError::NoConsumer => {
            if let Some(graph) = unbound_graph {
                anyhow::anyhow!(
                    "grammar capability claim has no grammar_mask_kernel binding \
                     sampling_grammar_mask in {graph}; refusing the boot"
                )
            } else if missing_backing {
                anyhow::anyhow!(
                    "grammar capability claim has no grammar_mask_kernel binding \
                     sampling_grammar_mask: sampling_grammar_mask has no device backing; \
                     refusing the boot"
                )
            } else {
                anyhow::anyhow!("{error}")
            }
        }
        GrammarClaimError::MissingBuffer(_)
        | GrammarClaimError::NoSamplingGraph
        | GrammarClaimError::PinnedSchemaMissing => anyhow::anyhow!("{error}"),
        _ => anyhow::anyhow!("grammar capability claim is invalid: {error}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ember_core::manifest::CatalogRow;
    use ember_core::{Graph, Node, Record};

    fn catalog(function: &str) -> Vec<CatalogRow> {
        vec![CatalogRow {
            module: "m".into(),
            function: function.into(),
            kinds: vec![8],
            attrs: Vec::new(),
        }]
    }

    fn node(catalog: u64, arg: [u8; 8]) -> Graph {
        Graph {
            records: vec![Record::Node(Node {
                catalog,
                grid: [1, 1, 1],
                block: [1, 1, 1],
                shared: 0,
                args: vec![arg.to_vec()],
                slots: Vec::new(),
            })],
        }
    }

    #[test]
    fn response_format_maps_to_the_documented_schemas() {
        assert_eq!(
            response_format_schema(&json!({"response_format": {"type": "text"}})).unwrap(),
            None
        );
        assert_eq!(
            response_format_schema(&json!({"response_format": {"type": "json_object"}}))
                .unwrap()
                .unwrap(),
            json!({"type": "object"})
        );
        assert_eq!(
            response_format_schema(&json!({
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "x", "schema": {"type": "object", "properties": {"a": {"type": "string"}}}}
                }
            }))
            .unwrap()
            .unwrap()["properties"]["a"]["type"],
            "string"
        );
        for bad in [
            json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x"}}}),
            json!({"response_format": {"type": "json_schema"}}),
            json!({"response_format": {"type": "regex"}}),
            json!({"response_format": {"type": "json_schema", "json_schema": {"schema": []}}}),
            json!({"response_format": "json"}),
        ] {
            let err = response_format_schema(&bad).unwrap_err();
            assert_eq!(err.code(), "invalid_request");
        }
    }

    #[test]
    fn the_consumer_node_must_bind_the_plan_mask_address() {
        let mask_va = 0x8118_0000_0000u64;
        let graph = node(0, mask_va.to_le_bytes());
        assert!(graph_consumes_mask(
            &graph,
            &catalog("grammar_mask_kernel"),
            mask_va
        ));
        assert!(!graph_consumes_mask(
            &graph,
            &catalog("sample_kernel"),
            mask_va
        ));
        assert!(!graph_consumes_mask(
            &graph,
            &catalog("grammar_mask_kernel"),
            mask_va + 8
        ));
    }

    #[test]
    fn mask_rows_are_lsb_first_and_bounded_by_words() {
        let row = vec![0x0000_0020, 1, 0x8000_0000u32];
        let write = mask_write(3, 2, 3, &row);
        assert_eq!(write.buffer, "sampling_grammar_mask");
        assert_eq!(write.offset, 2 * 3 * 4);
        assert_eq!(write.launch, 3);
        assert_eq!(
            write.data.unwrap(),
            [0x20, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0x80]
        );
        assert_eq!(admission_mask_write(0, 1, 3, &row).offset, 3 * 4);
        assert_eq!(admission_enabled_write(0, 1, true).offset, 4);
        assert_eq!(disabled_mask(2), vec![u32::MAX, u32::MAX]);
    }

    fn function_tool(name: &str, parameters: Value) -> Value {
        json!({
            "type": "function",
            "function": {
                "name": name,
                "description": format!("the {name} function"),
                "parameters": parameters,
            },
        })
    }

    fn weather(name: &str) -> Value {
        function_tool(
            name,
            json!({
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            }),
        )
    }

    fn city_tool(name: &str, city: &str) -> Value {
        function_tool(
            name,
            json!({
                "type": "object",
                "$defs": {"city": {"type": "string", "enum": [city]}},
                "properties": {"city": {"$ref": "#/$defs/city"}},
                "required": ["city"],
            }),
        )
    }

    #[test]
    fn tool_plan_ignores_thinking_on_a_tool_turn() {
        // The pre-registered MT1 body carries `thinking: true` and a tool
        // declaration. A tool-call turn is served without reasoning; it is not
        // a request error.
        let plan = tool_plan(&json!({"tools": [weather("a")], "thinking": true}))
            .expect("thinking + tools is accepted");
        assert!(plan.unwrap().constraining());
    }

    #[test]
    fn tool_history_rejects_duplicate_and_unmatched_call_ids() {
        let duplicate = json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
                {"id": "a", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "a", "content": "x"}
        ]});
        let error = validate_tool_history(&duplicate).unwrap_err();
        assert_eq!(error.code(), "invalid_request");
        assert!(error.message().contains("duplicates"));
        assert!(error.message().contains("tool_call_id"));
        assert!(error.message().contains("\"a\""));

        let unmatched = json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "missing", "content": "x"}
        ]});
        let error = validate_tool_history(&unmatched).unwrap_err();
        assert_eq!(error.code(), "invalid_request");
        assert!(error.message().contains("does not match"));
        assert!(error.message().contains("\"missing\""));

        let valid = json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "a", "content": "x"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "b", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "b", "content": "y"}
        ]});
        assert!(validate_tool_history(&valid).is_ok());
    }

    #[test]
    fn a_tool_request_needs_a_nonempty_well_formed_declaration() {
        let req = json!({"tools": [weather("weather")]});
        assert!(tool_request(&req));
        let plan = tool_plan(&req).unwrap().unwrap();
        assert_eq!(plan.tools.len(), 1);
        assert_eq!(plan.choice, Some(ToolChoicePlan::Any));

        // Two tools, auto/required/absent, are all one constrained call.
        let req = json!({"tools": [weather("a"), weather("b")], "tool_choice": "required"});
        assert!(tool_request(&req));
        let req = json!({"tools": [weather("a"), weather("b")], "tool_choice": "auto"});
        assert!(tool_request(&req));
        let req = json!({"tools": [weather("a"), weather("b")]});
        assert_eq!(tool_plan(&req).unwrap().unwrap().tools.len(), 2);

        // `tool_choice: none` declares but does not call: no grammar, no
        // capability, no preamble.
        let req = json!({"tools": [weather("a")], "tool_choice": "none"});
        assert!(!tool_request(&req));
        assert!(!tool_plan(&req).unwrap().unwrap().constraining());
        assert!(tool_plan(&json!({})).unwrap().is_none());
        let neutral = tool_plan(&json!({"tools": []})).unwrap().unwrap();
        assert!(neutral.neutral());
        assert!(!neutral.constraining());
        assert!(!tool_request(&json!({"tools": []})));
        assert!(tool_plan(&json!({"tools": [], "tool_choice": "auto"})).is_ok());
        assert!(tool_plan(&json!({"tools": [], "tool_choice": "required"})).is_err());
        // Without a `tools` array, every valid choice resolves to the neutral
        // path, as the production converter does.
        assert!(tool_plan(&json!({"tool_choice": "auto"}))
            .unwrap()
            .is_none());
        assert!(tool_plan(&json!({"tool_choice": "required"}))
            .unwrap()
            .is_none());
        assert!(tool_plan(&json!({"tool_choice": "none"}))
            .unwrap()
            .is_none());
        assert!(tool_plan(
            &json!({"tool_choice": {"type": "function", "function": {"name": "a"}}})
        )
        .unwrap()
        .is_none());
        assert!(tool_plan(&json!({"tool_choice": "sometimes"})).is_err());
        let empty_parameters = tool_plan(&json!({"tools": [function_tool("a", json!({}))]}))
            .unwrap()
            .unwrap();
        assert_eq!(
            empty_parameters.tools[0].parameters,
            json!({"type": "object"}),
            "an omitted/empty parameters document is normalized to an object schema"
        );

        // A named choice selects exactly that tool.
        let req = json!({
            "tools": [weather("a"), weather("b")],
            "tool_choice": {"type": "function", "function": {"name": "b"}},
        });
        assert!(tool_request(&req));
        let plan = tool_plan(&req).unwrap().unwrap();
        assert_eq!(
            plan.callable().map(|d| d.name.as_str()).collect::<Vec<_>>(),
            ["b"]
        );

        let too_many: Vec<Value> = (0..=MAX_TOOLS)
            .map(|index| function_tool(&format!("t{index}"), json!({})))
            .collect();
        let error = tool_plan(&json!({"tools": too_many})).unwrap_err();
        assert_eq!(error.code(), "invalid_request", "{error}");
        assert!(error.message().contains("at most"), "{error}");

        for (req, needle) in [
            (json!({"tools": [{"type": "function"}]}), "function object"),
            (
                json!({"tools": [{"function": weather("a")["function"].clone()}]}),
                "type",
            ),
            (
                json!({"tools": [{"type": "function", "function": {"name": "a", "extra": 1}}]}),
                "unknown key",
            ),
            (
                json!({"tools": [{"type": "function", "function": {"name": "a"}, "extra": 1}]}),
                "unknown key",
            ),
            (
                json!({"tools": [function_tool("a b", json!({}))]}),
                "must match",
            ),
            (
                json!({"tools": [function_tool(&"a".repeat(65), json!({}))]}),
                "must match",
            ),
            (
                json!({"tools": [weather("dup"), weather("dup")]}),
                "duplicates",
            ),
            (
                json!({"tools": [function_tool("a", json!([]))]}),
                "parameters must be an object",
            ),
            (
                json!({"tools": [function_tool("a", json!({"type": "array"}))]}),
                "must describe a JSON object",
            ),
            (
                json!({"tools": [{"type": "custom", "function": {"name": "a"}}]}),
                "only function",
            ),
            (
                json!({
                    "tools": [weather("a")],
                    "tool_choice": {"type": "function", "function": {"name": "missing"}},
                }),
                "not a declared function",
            ),
            (
                json!({"tools": [weather("a")], "tool_choice": {"type": "auto"}}),
                "type: \"function\"",
            ),
            (
                json!({"tools": [weather("a")], "tool_choice": "sometimes"}),
                "not supported",
            ),
        ] {
            let error = tool_plan(&req).expect_err(&format!("must refuse {req}"));
            assert_eq!(error.code(), "invalid_request", "{req}: {error}");
            assert!(error.message().contains(needle), "{req}: {error}");
            assert!(
                !tool_request(&req),
                "a refused request is not a tool request"
            );
        }
    }

    #[test]
    fn tool_parameters_are_gated_by_the_enforced_schema_subset() {
        let req = json!({"tools": [function_tool(
            "a",
            json!({"type": "object", "properties": {"x": {"$ref": "#/nope"}}}),
        )]});
        let error = tool_plan(&req).unwrap_err();
        assert_eq!(error.code(), "unsupported_schema", "{error}");
        assert!(error.message().contains("keyword `$ref`"), "{error}");
        assert!(
            error.message().contains("`#/properties/x/$ref`"),
            "the refusal names the path: {error}"
        );

        // The same gate now covers `response_format`.
        let req = json!({
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "x", "schema": {"type": "object", "unevaluatedProperties": false}
            }}
        });
        let error = response_format_schema(&req).unwrap_err();
        assert_eq!(error.code(), "unsupported_schema");
        assert!(
            error.message().contains("keyword `unevaluatedProperties`"),
            "{error}"
        );
    }

    #[test]
    fn an_absent_parameters_member_is_omitted_only_for_dsml() {
        let plan = tool_plan(&json!({"tools": [{
            "type": "function",
            "function": {"name": "ping", "description": "Ping."},
        }]}))
        .unwrap()
        .unwrap();
        let native = plan.declarations_json(false);
        assert_eq!(
            native[0]["function"]["parameters"],
            json!({"type": "object"}),
            "the other native templates keep their historical default"
        );
        let dsml = plan.declarations_json(true);
        assert!(
            dsml[0]["function"].get("parameters").is_none(),
            "the DSML encoder writes {{}} for an absent member"
        );

        let declared = tool_plan(&json!({"tools": [{
            "type": "function",
            "function": {"name": "ping", "parameters": {}},
        }]}))
        .unwrap()
        .unwrap();
        assert_eq!(
            declared.declarations_json(true)[0]["function"]["parameters"],
            json!({"type": "object"}),
            "an explicitly declared empty schema is still a member"
        );
    }

    #[test]
    fn tools_are_one_grammar_and_one_call() {
        for (extra, needle) in [
            (
                json!({"response_format": {"type": "json_object"}}),
                "response_format",
            ),
            (json!({"logprobs": true}), "logprobs"),
            (json!({"top_logprobs": 2}), "logprobs"),
        ] {
            let mut req = json!({"tools": [weather("a")]});
            req.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let error = tool_plan(&req).expect_err(&format!("must refuse {req}"));
            assert_eq!(error.code(), "invalid_request", "{req}: {error}");
            assert!(error.message().contains(needle), "{req}: {error}");
        }
        for extra in [
            json!({"stop": ["END"]}),
            json!({"stop": "END"}),
            json!({"parallel_tool_calls": true}),
            json!({"thinking": true}),
        ] {
            let mut req = json!({"tools": [weather("a")]});
            req.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            assert!(tool_plan(&req).is_ok(), "now accepted at plan level: {req}");
        }
        // Neutral spellings stay accepted.
        for extra in [
            json!({"response_format": null}),
            json!({"stop": []}),
            json!({"logprobs": false}),
            json!({"top_logprobs": 0}),
            json!({"thinking": false}),
            json!({"parallel_tool_calls": false}),
        ] {
            let mut req = json!({"tools": [weather("a")], "tool_choice": "none"});
            req.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            assert!(tool_plan(&req).is_ok(), "{req}");
        }
        // `strict` is accepted in both spellings; the grammar is always on.
        for strict in [json!(true), json!(false)] {
            let req = json!({"tools": [{
                "type": "function",
                "function": {"name": "a", "strict": strict, "parameters": {"type": "object"}},
            }]});
            let plan = tool_plan(&req).unwrap().unwrap();
            let declarations = plan.declarations_json(false);
            assert_eq!(
                declarations[0]["function"]["strict"], strict,
                "the accepted declaration is preserved for the template"
            );
        }
    }

    #[test]
    fn tool_grammar_is_one_call_object_or_an_anyof_of_tools() {
        let single = tool_plan(&json!({"tools": [weather("a")]}))
            .unwrap()
            .unwrap();
        let schema = tool_grammar(&single);
        assert_eq!(schema["type"], "object");
        assert_eq!(schema["properties"]["name"], json!({"const": "a"}));
        assert_eq!(schema["properties"]["arguments"]["type"], "object");
        assert_eq!(schema["required"], json!(["name", "arguments"]));
        assert_eq!(schema["additionalProperties"], false);
        assert!(schema.get("anyOf").is_none());

        let multi = tool_plan(&json!({"tools": [weather("a"), weather("b")]}))
            .unwrap()
            .unwrap();
        let schema = tool_grammar(&multi);
        let alternatives = schema["anyOf"].as_array().expect("anyOf for two tools");
        assert_eq!(alternatives.len(), 2);
        assert_eq!(alternatives[0]["properties"]["name"], json!({"const": "a"}));
        assert_eq!(alternatives[1]["properties"]["name"], json!({"const": "b"}));
        // Every alternative is validated by the same subset gate.
        grammar_schema::validate(&schema).expect("the tool grammar is a valid subset schema");

        let named = tool_plan(&json!({
            "tools": [weather("a"), weather("b")],
            "tool_choice": {"type": "function", "function": {"name": "b"}},
        }))
        .unwrap()
        .unwrap();
        let schema = tool_grammar(&named);
        assert_eq!(schema["properties"]["name"], json!({"const": "b"}));
        assert!(schema.get("anyOf").is_none());
    }

    #[test]
    fn tool_parameters_local_refs_resolve_in_the_wrapper() {
        let single = tool_plan(&json!({"tools": [city_tool("a", "Paris")]}))
            .unwrap()
            .unwrap();
        let schema = tool_grammar(&single);
        assert_eq!(
            schema["properties"]["arguments"]["properties"]["city"]["$ref"],
            json!("#/properties/arguments/$defs/city")
        );
        assert_eq!(
            schema["properties"]["arguments"]["$defs"]["city"]["enum"],
            json!(["Paris"])
        );
        grammar_schema::validate(&schema).expect("single tool resolves its local ref");

        let multi = tool_plan(&json!({
            "tools": [city_tool("a", "Paris"), city_tool("b", "Rome")]
        }))
        .unwrap()
        .unwrap();
        let schema = tool_grammar(&multi);
        let alternatives = schema["anyOf"].as_array().expect("anyOf for two tools");
        for (index, city) in ["Paris", "Rome"].iter().enumerate() {
            let prefix = format!("#/anyOf/{index}/properties/arguments");
            assert_eq!(
                alternatives[index]["properties"]["arguments"]["properties"]["city"]["$ref"],
                json!(format!("{prefix}/$defs/city"))
            );
            assert_eq!(
                alternatives[index]["properties"]["arguments"]["$defs"]["city"]["enum"],
                json!([city])
            );
        }
        grammar_schema::validate(&schema).expect("each alternative resolves its own $defs");

        // Construction is pure: the stored plan is not mutated.
        assert_eq!(tool_grammar(&multi), tool_grammar(&multi));
    }

    #[test]
    fn const_values_that_contain_ref_keys_are_not_rewritten() {
        let parameters = json!({
            "type": "object",
            "$defs": {"city": {"type": "string", "enum": ["Paris"]}},
            "properties": {
                "payload": {"const": {"$ref": "#/$defs/city"}},
                "city": {"$ref": "#/$defs/city"},
            },
            "required": ["payload", "city"],
        });
        let plan = tool_plan(&json!({"tools": [function_tool("a", parameters)]}))
            .unwrap()
            .unwrap();
        let schema = tool_grammar(&plan);
        assert_eq!(
            schema["properties"]["arguments"]["properties"]["payload"]["const"],
            json!({"$ref": "#/$defs/city"}),
            "const data is not a schema position"
        );
        assert_eq!(
            schema["properties"]["arguments"]["properties"]["city"]["$ref"],
            json!("#/properties/arguments/$defs/city")
        );
        grammar_schema::validate(&schema).expect("literal data does not affect resolution");
    }

    #[test]
    fn local_refs_compile_in_the_tool_grammar() {
        const TOKENIZER: &str = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {"vocab": {
                "{": 0, "}": 1, "\"": 2, ":": 3, ",": 4,
                "a": 5, "b": 6, "c": 7
            }},
            "added_tokens": [{"id": 8, "content": "<|end|>", "special": true}]
        }"#;
        let engine = GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), 8, 1)
            .expect("fixture tokenizer");
        for tools in [
            vec![city_tool("a", "a")],
            vec![city_tool("a", "a"), city_tool("b", "b")],
        ] {
            let plan = tool_plan(&json!({"tools": tools})).unwrap().unwrap();
            let mut request = engine
                .request(tool_grammar(&plan))
                .expect("local refs resolve in the compiled wrapper");
            match request.step().expect("the first mask") {
                GrammarStep::Tokens(row) => assert!(
                    ember_ref::grammar::allows(&row, 0),
                    "an object must open with `{{`: {row:?}"
                ),
                GrammarStep::Complete => panic!("a tool call cannot be empty"),
            }
        }
    }

    #[test]
    fn the_tool_preamble_states_the_call_contract_and_the_tools() {
        let multi = tool_plan(&json!({"tools": [weather("a"), weather("b")]}))
            .unwrap()
            .unwrap();
        let preamble = tool_preamble(&multi);
        assert!(
            preamble.contains("{\"name\":<function name>,\"arguments\":<JSON arguments>}"),
            "the exact call shape is stated: {preamble}"
        );
        assert!(preamble.contains("the a function"), "{preamble}");
        assert!(preamble.contains("the b function"), "{preamble}");
        assert!(
            preamble.contains("\"city\""),
            "the parameters travel: {preamble}"
        );

        // The selection narrows what the preamble asks for.
        let named = tool_plan(&json!({
            "tools": [weather("a"), weather("b")],
            "tool_choice": {"type": "function", "function": {"name": "b"}},
        }))
        .unwrap()
        .unwrap();
        let preamble = tool_preamble(&named);
        assert!(preamble.contains("the b function"), "{preamble}");
        assert!(!preamble.contains("the a function"), "{preamble}");

        // `tool_choice: none` declares without constraining, and the call site
        // only materializes a preamble for a constraining plan.
        let none = tool_plan(&json!({"tools": [weather("a")], "tool_choice": "none"}))
            .unwrap()
            .unwrap();
        assert!(!none.constraining());
    }

    #[test]
    fn the_tool_preamble_joins_an_existing_system_turn_or_leads() {
        let mut messages = vec![
            ember_core::Message::user("hi"),
            ember_core::Message::assistant("hello"),
        ];
        apply_tool_preamble(&mut messages, "PREAMBLE");
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0].role, "system");
        assert_eq!(messages[0].content, "PREAMBLE");
        assert_eq!(messages[1].content, "hi");

        let mut messages = vec![
            ember_core::Message::system("be brief"),
            ember_core::Message::user("hi"),
        ];
        apply_tool_preamble(&mut messages, "PREAMBLE");
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].content, "be brief\n\nPREAMBLE");
        assert_eq!(messages[1].content, "hi");
    }

    #[test]
    fn tool_history_is_refused_rather_than_dropped() {
        for req in [
            json!({"messages": [{"role": "tool", "content": "42"}]}),
            json!({"messages": [{"role": "assistant", "content": null, "tool_calls": [{"id": "c"}]}]}),
            json!({"messages": [{"role": "tool", "tool_call_id": "c", "content": "42"}]}),
        ] {
            let refusal = tool_history_refusal(&req).expect("tool history is refused");
            assert_eq!(refusal.code(), "invalid_request");
            assert!(refusal.message().contains("tool history"), "{refusal}");
        }
        assert!(tool_history_refusal(&json!({
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .is_none());
    }

    #[test]
    fn tools_are_routed_to_chat_completions_only() {
        assert!(tool_route_refusal("/v1/chat/completions?trace=1").is_none());
        assert!(tool_route_refusal("/v1/chat/completions").is_none());
        assert!(tool_route_refusal("/v1/chat/completions").is_none());
        for path in [
            "/v1/messages",
            "/v1/completions",
            "/v1/responses",
            "/api/chat",
        ] {
            let refusal = tool_route_refusal(path).expect(path);
            assert_eq!(refusal.code(), "invalid_request");
            assert!(refusal.message().contains("chat completions"), "{refusal}");
        }
    }

    #[test]
    fn a_tool_call_is_one_object_of_exactly_a_declared_name_and_arguments() {
        let plan = tool_plan(&json!({"tools": [weather("weather")]}))
            .unwrap()
            .unwrap();
        let call = parse_tool_call(&plan, r#"{"name":"weather","arguments":{"city":"Paris"}}"#)
            .expect("a valid call parses");
        assert_eq!(call.name, "weather");
        assert_eq!(call.arguments, r#"{"city":"Paris"}"#);
        // Whitespace in the arguments is not preserved: the wire string is the
        // compact serialization.
        let call = parse_tool_call(
            &plan,
            " {\"arguments\": { \"city\": \"Paris\" }, \"name\": \"weather\"} ",
        )
        .expect("a non-canonical call still parses");
        assert_eq!(call.arguments, r#"{"city":"Paris"}"#);

        for (answer, why) in [
            (r#"{"name":"other","arguments":{}}"#, "wrong name"),
            (
                r#"{"name":"weather","arguments":{},"extra":1}"#,
                "extra key",
            ),
            (r#"{"name":"weather"}"#, "missing arguments"),
            (
                r#"{"name":"weather","arguments":{},"arguments2":{}}"#,
                "third key",
            ),
            (r#"[{"name":"weather","arguments":{}}]"#, "non-object"),
            (r#"{"name":"weather","arguments":{}"#, "truncated JSON"),
            (r#"Sure! {"name":"weather","arguments":{}}"#, "prose"),
        ] {
            assert!(parse_tool_call(&plan, answer).is_none(), "{why}: {answer}");
        }

        // A named choice only admits its own tool.
        let only = tool_plan(&json!({
            "tools": [weather("a"), weather("b")],
            "tool_choice": {"type": "function", "function": {"name": "b"}},
        }))
        .unwrap()
        .unwrap();
        assert!(parse_tool_call(&only, r#"{"name":"a","arguments":{}}"#).is_none());
        assert!(parse_tool_call(&only, r#"{"name":"b","arguments":{}}"#).is_some());

        // `arguments` must be a JSON object. An array is not a call.
        assert!(
            parse_tool_call(&plan, r#"{"name":"weather","arguments":[1, 2]}"#).is_none(),
            "a non-object arguments value is refused"
        );
    }

    #[test]
    fn a_tool_grammar_accepts_a_real_call_and_the_lane_parses_it() {
        // A compact ByteLevel vocabulary for the exact call below. Single-byte
        // pieces keep the mask row one word and make the chosen id per target
        // character unambiguous.
        const TOKENIZER: &str = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {"vocab": {
                "{": 0, "}": 1, "\"": 2, ":": 3, ",": 4,
                "a": 5, "c": 6, "e": 7, "g": 8, "h": 9, "i": 10, "m": 11,
                "n": 12, "r": 13, "s": 14, "t": 15, "u": 16, "w": 17,
                "y": 18, "P": 19, "x": 20
            }},
            "added_tokens": [{"id": 21, "content": "<|end|>", "special": true}]
        }"#;
        let engine = GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), 21, 1)
            .expect("fixture tokenizer builds an engine");
        let plan = tool_plan(&json!({"tools": [weather("weather")]}))
            .unwrap()
            .unwrap();
        let target = r#"{"name":"weather","arguments":{"city":"Paris"}}"#;
        let id_of = |ch: char| -> u32 {
            match ch {
                '{' => 0,
                '}' => 1,
                '"' => 2,
                ':' => 3,
                ',' => 4,
                'a' => 5,
                'c' => 6,
                'e' => 7,
                'g' => 8,
                'h' => 9,
                'i' => 10,
                'm' => 11,
                'n' => 12,
                'r' => 13,
                's' => 14,
                't' => 15,
                'u' => 16,
                'w' => 17,
                'y' => 18,
                'P' => 19,
                'x' => 20,
                other => panic!("no fixture token for {other:?}"),
            }
        };

        let mut lane = GrammarLane::new(&engine, tool_grammar(&plan)).expect("tool lane");
        for ch in target.chars() {
            let token = id_of(ch);
            assert!(
                ember_ref::grammar::allows(lane.launch_mask(), token),
                "the tool grammar must admit {ch:?} ({token}) at this position"
            );
            lane.advance(&[token])
                .unwrap_or_else(|e| panic!("the tool grammar rejected {ch:?}: {e}"));
        }
        assert!(lane.complete, "the complete call ends the grammar");
        let call = parse_tool_call(&plan, target).expect("the lane's bytes are one parsed call");
        assert_eq!(call.name, "weather");
        assert_eq!(call.arguments, r#"{"city":"Paris"}"#);
    }

    #[test]
    fn an_empty_or_recursive_grammar_is_refused_at_admission() {
        const TOKENIZER: &str = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {"vocab": {"{": 0, "}": 1}},
            "added_tokens": [{"id": 2, "content": "<|end|>", "special": true}]
        }"#;
        let engine = GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), 2, 1)
            .expect("fixture tokenizer");
        // A normal object grammar still admits `{`.
        assert!(GrammarLane::new(&engine, json!({"type": "object"})).is_ok());

        for (schema, empty_grammar) in [
            (json!({"$ref": "#"}), true),
            (
                json!({"$ref": "#/$defs/x", "$defs": {"x": {"$ref": "#/$defs/x"}}}),
                true,
            ),
            (json!(false), false),
        ] {
            let error = GrammarLane::new(&engine, schema)
                .err()
                .expect("an empty grammar is refused at admission");
            assert_eq!(error.code(), "invalid_request", "{error}");
            if empty_grammar {
                assert!(
                    error.message().contains("admits no token"),
                    "the refusal names the cause: {error}"
                );
            }
        }
    }

    #[test]
    fn a_multi_tool_grammar_compiles_as_an_anyof_and_opens_with_a_brace() {
        const TOKENIZER: &str = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {"vocab": {
                "{": 0, "}": 1, "\"": 2, ":": 3, ",": 4,
                "a": 5, "b": 6, "c": 7
            }},
            "added_tokens": [{"id": 8, "content": "<|end|>", "special": true}]
        }"#;
        let engine = GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), 8, 1)
            .expect("fixture tokenizer");
        let plan = tool_plan(&json!({
            "tools": [function_tool("a", json!({})), function_tool("b", json!({}))],
            "tool_choice": "required",
        }))
        .unwrap()
        .unwrap();
        let schema = tool_grammar(&plan);
        assert_eq!(schema["anyOf"].as_array().unwrap().len(), 2);
        let mut req = engine
            .request(schema)
            .expect("the anyOf tool grammar compiles");
        match req.step().expect("the first mask") {
            GrammarStep::Tokens(row) => assert!(
                ember_ref::grammar::allows(&row, 0),
                "an object must open with `{{`: {row:?}"
            ),
            GrammarStep::Complete => panic!("a tool call cannot be empty"),
        }
    }

    #[test]
    fn a_tool_call_message_carries_a_null_content_and_the_call() {
        let call = ToolCall {
            name: "weather".into(),
            arguments: r#"{"city":"Paris"}"#.into(),
        };
        let message = tool_call_message(&call, "call-1");
        assert_eq!(
            message,
            json!({
                "role": "assistant",
                "content": Value::Null,
                "tool_calls": [{
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "arguments": "{\"city\":\"Paris\"}",
                    },
                }],
            })
        );
    }
}
