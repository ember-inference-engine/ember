//! Structured-output serving: the package capability, the HTTP surface and the
//! live grammar state machine.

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
    /// envelope is preserved: both shipped templates unwrap `function`
    /// themselves.
    ///
    /// `dsml` selects the DeepSeek production encoder's declaration: an
    /// absent `parameters` member is omitted there, and the encoder writes
    /// `{}`. The other native templates keep the historical
    /// `{"type":"object"}` default and the full declaration list. Only DSML
    /// renders a named choice with just the selected tool.
    pub fn declarations_json(&self, dsml: bool) -> Vec<Value> {
        let tools = match (dsml, self.choice) {
            (true, Some(ToolChoicePlan::Only(i))) => self
                .tools
                .get(i)
                .map_or(self.tools.as_slice(), std::slice::from_ref),
            _ => self.tools.as_slice(),
        };
        tools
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
                Value::Object(serde_json::Map::from_iter([
                    ("type".into(), Value::String("function".into())),
                    ("function".into(), Value::Object(function)),
                ]))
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
fn parse_tool_entry_opts(
    index: usize,
    entry: &Value,
    validate_schema: bool,
    include_description: bool,
    include_parameters: bool,
) -> Result<ToolDecl, GrammarRefusal> {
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
        Some(Value::String(description)) => include_description.then(|| description.clone()),
        Some(_) => {
            return Err(invalid_tools(
                index,
                "function.description must be a string",
            ))
        }
    };
    let parameters_declared = function.get("parameters").is_some();
    let raw_parameters = match function.get("parameters") {
        None => None,
        Some(parameters @ Value::Object(object)) => {
            if object.is_empty() {
                None
            } else {
                Some(parameters)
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
    if let Some(parameters) = raw_parameters {
        if parameters.get("type").and_then(Value::as_str) != Some("object") {
            return Err(invalid_tools(
                index,
                "function.parameters must describe a JSON object (root type \"object\")",
            ));
        }
        if validate_schema {
            // Validated as its own document: a local `$ref` here is relative to this
            // parameters root. `tool_grammar` rebases the refs when it embeds the
            // document in the call wrapper.
            grammar_schema::validate(parameters)
                .map_err(|refusal| GrammarRefusal::unsupported_schema(&refusal))?;
        }
    }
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
    let parameters = if include_parameters {
        match raw_parameters {
            Some(parameters) => parameters.clone(),
            None => json!({"type": "object"}),
        }
    } else {
        Value::Null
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
    tool_plan_inner(req, true, true, true)
}

/// Post-admission variant of [`tool_plan`] for reply construction: `chat_input`
/// has already validated every tool schema with `grammar_schema::validate`, so
/// reply formatting skips re-running recursive JSON Schema validation and
/// cloning unused `description` strings (and skips cloning `parameters` on
/// non-native routes that only check declared tool names).
pub(crate) fn tool_plan_admitted(
    req: &Value,
    include_parameters: bool,
) -> Result<Option<ToolPlan>, GrammarRefusal> {
    tool_plan_inner(req, false, false, include_parameters)
}

fn tool_plan_inner(
    req: &Value,
    validate_schema: bool,
    include_description: bool,
    include_parameters: bool,
) -> Result<Option<ToolPlan>, GrammarRefusal> {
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
    let mut names: HashSet<&str> = HashSet::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        let decl = parse_tool_entry_opts(
            index,
            entry,
            validate_schema,
            include_description,
            include_parameters,
        )?;
        let borrowed_name = entry
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str)
            .expect("validated function.name");
        if !names.insert(borrowed_name) {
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

/// Only routes that project a generated call into their own wire format can offer tools.
pub(crate) fn tool_route_refusal(path: &str) -> Option<GrammarRefusal> {
    let path = path.split('?').next().unwrap_or(path);
    (!matches!(path, "/v1/chat/completions" | "/v1/responses")).then(|| {
        GrammarRefusal::invalid("tools require the chat completions route or /v1/responses")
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
#[cfg(test)]
pub(crate) fn disabled_mask(words: usize) -> Vec<u32> {
    vec![u32::MAX; words]
}

/// Direct all-ones `sampling_grammar_mask` write without allocating an
/// intermediate `Vec<u32>` (`u32::MAX.to_le_bytes()` is `[0xFF; 4]`).
pub(crate) fn disabled_mask_write(launch: usize, row: usize, words: usize) -> FrameWrite {
    let byte_len = words * 4;
    FrameWrite {
        launch,
        buffer: "sampling_grammar_mask".to_string(),
        offset: (row * byte_len) as u64,
        alloc: None,
        data: Some(vec![0xFFu8; byte_len]),
        len: byte_len,
        addr: 0,
        synchronous: false,
        stream: None,
    }
}

/// Pack `u32` mask words to little-endian bytes in a single unzeroed allocation.
fn pack_mask_le_bytes(words: usize, mask: &[u32]) -> Vec<u8> {
    assert_eq!(
        mask.len(),
        words,
        "a grammar mask row has the declared width"
    );
    let byte_len = words * 4;
    #[cfg(target_endian = "little")]
    {
        let mut data = Vec::<u8>::with_capacity(byte_len);
        if byte_len != 0 {
            // SAFETY: `mask` has exactly `words` initialized `u32` values
            // (`byte_len` bytes) with no padding and little-endian byte order
            // under `target_endian = "little"`. `data` is a freshly allocated
            // buffer of capacity `>= byte_len`, non-overlapping with `mask`,
            // and all `byte_len` bytes are initialized before `set_len`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    mask.as_ptr().cast::<u8>(),
                    data.as_mut_ptr(),
                    byte_len,
                );
                data.set_len(byte_len);
            }
        }
        data
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut data = Vec::with_capacity(byte_len);
        for &word in mask {
            data.extend_from_slice(&word.to_le_bytes());
        }
        data
    }
}

/// A mask write at one request row. `launch` is the frame block the write belongs
/// to, so the caller can stage a different row for every decode step.
pub(crate) fn mask_write(launch: usize, row: usize, words: usize, mask: &[u32]) -> FrameWrite {
    assert_eq!(
        mask.len(),
        words,
        "a grammar mask row has the declared width"
    );
    let data = pack_mask_le_bytes(words, mask);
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
    let data = pack_mask_le_bytes(words, mask);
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

/// Precompute which catalog indices name a `grammar_mask_kernel` so boot-time
/// validation checks every sampling graph with an O(1) lookup instead of
/// rescanning mangled symbol strings per node.
fn grammar_catalog_flags(rows: &[ember_core::manifest::CatalogRow]) -> Vec<bool> {
    rows.iter()
        .map(|row| row.function.contains("grammar_mask_kernel"))
        .collect()
}

fn graph_consumes_mask_indexed(
    graph: &ember_core::Graph,
    is_grammar_cat: &[bool],
    mask_va_bytes: &[u8; 8],
) -> bool {
    graph.nodes().any(|node| {
        is_grammar_cat
            .get(node.catalog as usize)
            .copied()
            .unwrap_or(false)
            && node.args.iter().any(|arg| arg.as_slice() == mask_va_bytes)
    })
}

const DETECT_GRAPH_BATCH: usize = 16;

fn scan_dims(bytes: &[u8]) -> ember_core::Result<()> {
    let mut i = 0usize;
    let mut k = 0usize;
    while i < bytes.len() && k < 3 {
        let _ = ember_core::pb::read_varint(bytes, &mut i)?;
        k += 1;
    }
    Ok(())
}

/// Zero-allocation streaming scan of a canonical `NodeMsg` payload matching
/// `ember_core::Graph::parse`'s `parse_node` + [`graph_consumes_mask_indexed`].
/// Returns `Ok(None)` when field 5 precedes field 1 so the caller falls back to
/// `Graph::parse` for that single record.
fn scan_node_msg_for_mask(
    buf: &[u8],
    is_grammar_cat: &[bool],
    mask_va_bytes: &[u8; 8],
) -> ember_core::Result<Option<bool>> {
    let mut seen_catalog = false;
    let mut cat_matches = false;
    let mut seen_grid = false;
    let mut grid: &[u8] = &[];
    let mut seen_block = false;
    let mut block: &[u8] = &[];
    let mut arg_matched = false;
    for field in ember_core::pb::iter_fields(buf) {
        let field = field?;
        match field.num {
            1 if !seen_catalog => {
                seen_catalog = true;
                let catalog = field.as_u64().unwrap_or(0);
                cat_matches = is_grammar_cat
                    .get(catalog as usize)
                    .copied()
                    .unwrap_or(false);
            }
            2 if !seen_grid => {
                seen_grid = true;
                if let Some(b) = field.as_bytes() {
                    grid = b;
                }
            }
            3 if !seen_block => {
                seen_block = true;
                if let Some(b) = field.as_bytes() {
                    block = b;
                }
            }
            5 => {
                if let ember_core::pb::Val::Bytes(b) = field.value {
                    if !seen_catalog {
                        return Ok(None);
                    }
                    // Fast path for the common `{ 1: <bytes> }` argument wrapper
                    // whose length is a single-byte varint covering the whole submessage.
                    if b.len() >= 2 && b[0] == 0x0a {
                        let b1 = b[1];
                        if b1 < 0x80 && 2 + usize::from(b1) == b.len() {
                            if cat_matches && !arg_matched && &b[2..] == mask_va_bytes {
                                arg_matched = true;
                            }
                            continue;
                        }
                    }
                    let mut f1: Option<ember_core::pb::Val<'_>> = None;
                    for af in ember_core::pb::iter_fields(b) {
                        let af = af?;
                        if f1.is_none() && af.num == 1 {
                            f1 = Some(af.value);
                        }
                    }
                    if cat_matches && !arg_matched {
                        match f1 {
                            Some(ember_core::pb::Val::Bytes(bytes)) => {
                                if bytes == mask_va_bytes {
                                    arg_matched = true;
                                }
                            }
                            Some(ember_core::pb::Val::Varint(v)) => {
                                if v.to_le_bytes() == *mask_va_bytes {
                                    arg_matched = true;
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            6 => {
                if let ember_core::pb::Val::Bytes(b) = field.value {
                    for sf in ember_core::pb::iter_fields(b) {
                        let _ = sf?;
                    }
                }
            }
            _ => {}
        }
    }
    if !grid.is_empty() {
        scan_dims(grid)?;
    }
    if !block.is_empty() {
        scan_dims(block)?;
    }
    Ok(Some(cat_matches && arg_matched))
}

/// Streaming zero-allocation equivalent of `Graph::parse(blob)` followed by
/// [`graph_consumes_mask_indexed`]. Validates exact `[u32_le len][body]` framing
/// and protobuf record structure, skipping AST allocation on canonical edges
/// and kernel nodes while delegating rare non-canonical or non-node records to
/// `Graph::parse` on the single record slice.
fn blob_consumes_mask_indexed(
    blob: &[u8],
    is_grammar_cat: &[bool],
    mask_va_bytes: &[u8; 8],
) -> ember_core::Result<bool> {
    let mut found = false;
    let mut off = 0usize;
    while off + 4 <= blob.len() {
        let n = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap()) as usize;
        if n == 0 || off + 4 + n > blob.len() {
            return Err(ember_core::Error::Graph(format!(
                "bad record length {n} at byte {off} (remaining {})",
                blob.len() - off
            )));
        }
        let end = off + 4 + n;
        let body = &blob[off + 4..end];
        // Fast path 1: canonical Edge `{ 1: from, 2: to, 3: 8-byte tag }`.
        let mut handled = false;
        if body.first() == Some(&0x08) {
            let mut p = 1usize;
            if ember_core::pb::read_varint(body, &mut p).is_ok() && body.get(p) == Some(&0x10) {
                p += 1;
                if ember_core::pb::read_varint(body, &mut p).is_ok()
                    && body.len() == p + 10
                    && body[p] == 0x1a
                    && body[p + 1] == 0x08
                {
                    handled = true;
                }
            }
        }
        // Fast path 2: canonical Node wrapper `{ 1: NodeMsg }` covering all of `body`.
        if !handled && body.first() == Some(&0x0a) {
            let mut p = 1usize;
            if let Ok(node_len) = ember_core::pb::read_varint(body, &mut p) {
                if usize::try_from(node_len)
                    .ok()
                    .is_some_and(|len| p + len == body.len())
                {
                    if let Some(matched) =
                        scan_node_msg_for_mask(&body[p..], is_grammar_cat, mask_va_bytes)?
                    {
                        found |= matched;
                        handled = true;
                    }
                }
            }
        }
        if !handled {
            let rec_graph = ember_core::Graph::parse(&blob[off..end])?;
            if !found {
                found = graph_consumes_mask_indexed(&rec_graph, is_grammar_cat, mask_va_bytes);
            }
        }
        off = end;
    }
    if off != blob.len() {
        return Err(ember_core::Error::Graph(format!(
            "{} trailing bytes after last record",
            blob.len() - off
        )));
    }
    Ok(found)
}

/// Scan a batch of graph blobs in parallel with [`blob_consumes_mask_indexed`],
/// returning results in exact input index order (`Ok(false)` placeholder for
/// slots whose fetch already returned `Err`, which the caller reports first).
fn scan_blobs_consume_mask_parallel(
    blobs: &[ember_core::Result<Vec<u8>>],
    is_grammar_cat: &[bool],
    mask_va_bytes: &[u8; 8],
) -> Vec<ember_core::Result<bool>> {
    let scan_one = |res: &ember_core::Result<Vec<u8>>| match res {
        Ok(blob) => blob_consumes_mask_indexed(blob, is_grammar_cat, mask_va_bytes),
        Err(_) => Ok(false),
    };
    let workers = if blobs.len() <= 1 {
        1
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(16)
            .min(blobs.len())
    };
    if workers <= 1 {
        return blobs.iter().map(scan_one).collect();
    }
    let chunk_len = blobs.len().div_ceil(workers);
    let mut out = Vec::with_capacity(blobs.len());
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for chunk in blobs.chunks(chunk_len) {
            handles.push(scope.spawn(move || chunk.iter().map(scan_one).collect::<Vec<_>>()));
        }
        for handle in handles {
            out.extend(handle.join().expect("grammar boot scan worker panicked"));
        }
    });
    out
}

/// Whether a graph contains the real consumer: a `grammar_mask_kernel` node that
/// binds the plan address of `sampling_grammar_mask` as one of its arguments.
#[cfg(test)]
fn graph_consumes_mask(
    graph: &ember_core::Graph,
    rows: &[ember_core::manifest::CatalogRow],
    mask_va: u64,
) -> bool {
    let is_grammar_cat = grammar_catalog_flags(rows);
    let mask_va_bytes = mask_va.to_le_bytes();
    graph_consumes_mask_indexed(graph, &is_grammar_cat, &mask_va_bytes)
}

/// Decide the package's grammar support at boot.
///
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

    // A terminal export's encoder-only prefill samples nothing: it only runs
    // before a terminal chunk, so it is not a sampling graph and is not
    // required to bind the grammar mask (`is_ladder_prefill`).
    let samples = |graph: &&ember_core::GraphContract| {
        // A graph outside every served family is present/not used, so it is
        // not a sampling graph the grammar claim must cover.
        ember_core::is_served_graph_name(&graph.name)
            && match graph.kind {
                4 | 14 => crate::contract_stage::is_ladder_prefill(&contracts.model.graphs, graph),
                5 | 8 | 12 => true,
                _ => false,
            }
    };
    let sampling_graphs = contracts.model.graphs.iter().filter(samples).count();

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
    let mut unbound_graph: Option<String> = None;
    if let Some(mask_va) = mask_va {
        let is_grammar_cat = grammar_catalog_flags(&session.dir.catalog);
        let grammar_cat_indices: Vec<usize> = is_grammar_cat
            .iter()
            .enumerate()
            .filter_map(|(idx, &matched)| matched.then_some(idx))
            .collect();
        let mask_va_bytes = mask_va.to_le_bytes();
        let names: Vec<&str> = contracts
            .model
            .graphs
            .iter()
            .filter(samples)
            .map(|graph| graph.name.as_str())
            .collect();
        let mut run_scan = || -> Result<(bool, Option<String>)> {
            for chunk in names.chunks(DETECT_GRAPH_BATCH) {
                let blobs = session
                    .pkg
                    .graph_blobs_batch(&meta, &session.pk, namespace, chunk)
                    .with_context(|| {
                        format!("reading sampling graph {} for the grammar claim", chunk[0])
                    })?;
                let scanned =
                    scan_blobs_consume_mask_parallel(&blobs, &is_grammar_cat, &mask_va_bytes);
                for ((&name, blob_res), scan_res) in chunk.iter().zip(blobs).zip(scanned) {
                    let _blob = blob_res.with_context(|| {
                        format!("reading sampling graph {name} for the grammar claim")
                    })?;
                    let consumes = scan_res.with_context(|| {
                        format!("reading sampling graph {name} for the grammar claim")
                    })?;
                    if !consumes {
                        return Ok((false, Some(name.to_string())));
                    }
                }
            }
            Ok((true, None))
        };
        let (bound, missing) = if let Some(world) = crate::rank_group::installed() {
            world.boot_grammar_consumer_scan(namespace, mask_va, &grammar_cat_indices, run_scan)?
        } else {
            run_scan()?
        };
        consumer_bound = bound;
        unbound_graph = missing;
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
        .map_err(|error| claim_boot_error(error, unbound_graph.as_deref(), missing_backing))?;

    let words = session
        .plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == grammar_claim::SAMPLING_MASK)
        .map(|buffer| buffer.shape[1] as usize)
        .unwrap_or(0);
    let eos_ids = contracts.eos_ids();
    let mut build_engine = || -> Result<GrammarEngine> {
        let tokenizer = session.pkg.read_blob("tokenizer")?;
        GrammarEngine::from_package(&tokenizer, &eos_ids, words)
            .context("building the grammar engine from the package tokenizer")
    };
    let engine = if let Some(world) = crate::rank_group::installed() {
        world.boot_grammar_engine(words, &eos_ids, build_engine)?
    } else {
        build_engine()?
    };
    Ok(Some(GrammarBoot {
        engine,
        mask_words: words,
    }))
}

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
#[rustfmt::skip]
mod tests;

#[cfg(test)]
mod admitted_parity_tests {
    use super::*;

    #[test]
    fn tool_plan_admitted_matches_tool_plan_structure_and_refusals() {
        let req = json!({
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "description": "Long description text",
                        "parameters": {
                            "type": "object",
                            "properties": {"q": {"type": "string"}},
                            "required": ["q"]
                        },
                        "strict": true
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "ping",
                        "parameters": {}
                    }
                }
            ],
            "tool_choice": {"type": "function", "function": {"name": "lookup"}},
            "parallel_tool_calls": false
        });
        let full = tool_plan(&req).unwrap().unwrap();
        let with_params = tool_plan_admitted(&req, true).unwrap().unwrap();
        let no_params = tool_plan_admitted(&req, false).unwrap().unwrap();

        assert_eq!(with_params.choice, full.choice);
        assert_eq!(with_params.parallel, full.parallel);
        assert_eq!(with_params.required, full.required);
        assert_eq!(with_params.tools.len(), full.tools.len());
        for (a, b) in with_params.tools.iter().zip(&full.tools) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.parameters, b.parameters);
            assert_eq!(a.parameters_declared, b.parameters_declared);
            assert_eq!(a.strict, b.strict);
            assert!(a.description.is_none());
        }
        assert_eq!(no_params.tools[0].name, "lookup");
        assert_eq!(no_params.tools[0].parameters, Value::Null);
        assert_eq!(no_params.tools[1].parameters, Value::Null);

        // Duplicate name and non-object root refusals remain identical.
        let dup = json!({
            "tools": [
                {"type": "function", "function": {"name": "dup"}},
                {"type": "function", "function": {"name": "dup"}}
            ]
        });
        assert_eq!(
            tool_plan_admitted(&dup, true).unwrap_err().message,
            tool_plan(&dup).unwrap_err().message
        );
        let bad_root = json!({
            "tools": [
                {"type": "function", "function": {"name": "bad", "parameters": {"type": "array"}}}
            ]
        });
        assert_eq!(
            tool_plan_admitted(&bad_root, false).unwrap_err().message,
            tool_plan(&bad_root).unwrap_err().message
        );
    }

    #[test]
    fn pack_mask_le_bytes_matches_word_to_le_bytes() {
        for words in [0usize, 1, 7, 64, 4096] {
            let mask: Vec<u32> = (0..words)
                .map(|i| (i as u32).wrapping_mul(0x9e37_79b9) ^ 0xa5a5_5a5a)
                .collect();
            let expected: Vec<u8> = mask.iter().flat_map(|w| w.to_le_bytes()).collect();
            let w1 = mask_write(0, 3, words, &mask);
            assert_eq!(w1.data.as_deref(), Some(expected.as_slice()));
            assert_eq!(w1.len, expected.len());
            assert_eq!(w1.offset, (3 * expected.len()) as u64);
            let w2 = admission_mask_write(1, 2, words, &mask);
            assert_eq!(w2.data.as_deref(), Some(expected.as_slice()));
            assert_eq!(w2.offset, (2 * expected.len()) as u64);
        }
    }
}
