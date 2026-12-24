//! Structured-output serving: the package capability, the HTTP surface and the
//! live grammar state machine.
//!
//! The mask compiler is `ember_core::grammar` (llguidance over the package's own
//! tokenizer). This module decides whether a package may advertise grammar, maps
//! `response_format`, and owns the per-request mask that is staged on every
//! sampling launch. The package contract is docs/67: an absent `Facts.f12` means
//! "no claim" (unconstrained serving only, typed 400 for grammar requests); a
//! claim requires the buffer trio and a real `grammar_mask_kernel` binding, and
//! any malformed or unbacked claim refuses the boot.

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use ember_core::grammar::{GrammarEngine, GrammarRequest, GrammarStep};
use ember_core::grammar_claim::{self, GrammarClaimError, GrammarClaimView};
use ember_core::grammar_schema;
use ember_core::FrameWrite;
use serde_json::{json, Value};

use crate::contract_stage::PackageContracts;
use crate::Session;

/// One package's live grammar environment (built only for a valid claim).
#[derive(Clone)]
pub(crate) struct GrammarBoot {
    pub engine: GrammarEngine,
    pub mask_words: usize,
}

/// A 400 refusal with a named docs/35 code.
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
    pub description: Option<Arc<str>>,
    parameters: Value,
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
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ToolChoicePlan {
    /// `auto` or `required`: any of the declared tools.
    Any,
    /// A `{"type":"function","function":{"name":X}}` object: only that one.
    Only(usize),
    /// A `{"type":"allowed_tools", ...}` filter: keeps the full declared tool
    /// menu byte-identical in the rendered prompt (preserving KV prefix cache)
    /// while constraining grammar / DSML sampling-mask invocation strictly to
    /// these declared indices.
    Allowed(Vec<usize>),
}

/// A parsed and validated chat `tools`/`tool_choice` request.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ToolPlan {
    pub tools: Vec<ToolDecl>,
    /// Native admission moves parameter trees into the parser's immutable
    /// name map. All other declaration fields and controls are request-local.
    shared_schemas: Option<Arc<serde_json::Map<String, Value>>>,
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
    fn parameters<'a>(&'a self, decl: &'a ToolDecl) -> &'a Value {
        self.shared_schemas
            .as_ref()
            .map_or(&decl.parameters, |schemas| &schemas[&decl.name])
    }

    pub(crate) fn take_parser_schemas(&mut self) -> Arc<serde_json::Map<String, Value>> {
        self.shared_schemas.take().unwrap_or_else(|| {
            Arc::new(
                self.tools
                    .iter_mut()
                    .map(|decl| (decl.name.clone(), std::mem::take(&mut decl.parameters)))
                    .collect(),
            )
        })
    }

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
        match &self.choice {
            Some(ToolChoicePlan::Only(index)) => {
                self.tools.get(*index).map(|decl| decl.name.as_str())
            }
            _ => None,
        }
    }

    /// Whether `tool_choice` is an explicit `allowed_tools` subset filter that
    /// constrains callable tools at the grammar / sampling-mask layer while
    /// preserving the full declared menu in the prompt.
    pub fn enforces_allowed_subset(&self) -> bool {
        matches!(self.choice, Some(ToolChoicePlan::Allowed(_)))
    }

    fn rendered_tools<'a, T>(&self, dsml: bool, tools: &'a [T]) -> &'a [T] {
        match (dsml, &self.choice) {
            (true, Some(ToolChoicePlan::Only(i))) => {
                tools.get(*i).map_or(tools, std::slice::from_ref)
            }
            _ => tools,
        }
    }

    /// Declarations from the request that was validated into this plan. Avoid
    /// rebuilding its schema trees when the wire representation is already
    /// exactly what `declarations_json` would construct (including key order).
    /// The cache needs an owned copy only to intern a *new* key.
    pub fn render_declarations<'a>(&self, req: &'a Value, dsml: bool) -> Cow<'a, [Value]> {
        self.render_declarations_from_slice(
            req.get("tools")
                .and_then(Value::as_array)
                .map(Vec::as_slice),
            dsml,
        )
    }

    /// Slice variant of [`Self::render_declarations`] used when raw-byte tools
    /// caching already holds the validated `tools` array outside `req`.
    pub fn render_declarations_from_slice<'a>(
        &self,
        raw: Option<&'a [Value]>,
        dsml: bool,
    ) -> Cow<'a, [Value]> {
        if let Some(raw) = raw {
            let selected = self.rendered_tools(dsml, raw);
            let declarations = self.rendered_tools(dsml, &self.tools);
            if selected.len() == declarations.len()
                && selected.iter().zip(declarations).all(|(tool, decl)| {
                    let Some(envelope) = tool.as_object() else {
                        return false;
                    };
                    if envelope.len() != 2 {
                        return false;
                    }
                    let mut env_iter = envelope.iter();
                    let Some((k0, _)) = env_iter.next() else {
                        return false;
                    };
                    let Some((k1, func_val)) = env_iter.next() else {
                        return false;
                    };
                    if k0.as_str() != "type" || k1.as_str() != "function" {
                        return false;
                    }
                    let Some(function) = func_val.as_object() else {
                        return false;
                    };
                    let mut expected_fields = std::iter::once("name")
                        .chain(decl.description.as_ref().map(|_| "description"))
                        .chain((decl.parameters_declared || !dsml).then_some("parameters"))
                        .chain(decl.strict.map(|_| "strict"));
                    for (k, v) in function {
                        if expected_fields.next() != Some(k.as_str()) {
                            return false;
                        }
                        // An explicit null or {} was normalized to absent / {"type":"object"}.
                        if k.as_str() == "parameters"
                            && (v.is_null() || v.as_object().is_some_and(serde_json::Map::is_empty))
                        {
                            return false;
                        }
                    }
                    expected_fields.next().is_none()
                })
            {
                return Cow::Borrowed(selected);
            }
        }
        Cow::Owned(self.declarations_json(dsml))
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
        self.rendered_tools(dsml, &self.tools)
            .iter()
            .map(|decl| {
                let mut function = serde_json::Map::new();
                function.insert("name".into(), json!(decl.name));
                if let Some(description) = &decl.description {
                    function.insert(
                        "description".into(),
                        Value::String(description.as_ref().to_owned()),
                    );
                }
                if decl.parameters_declared || !dsml {
                    function.insert("parameters".into(), self.parameters(decl).clone());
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
        let choice = self.choice.as_ref();
        self.tools
            .iter()
            .enumerate()
            .filter(move |(index, _)| match choice {
                Some(ToolChoicePlan::Only(only)) => *only == *index,
                Some(ToolChoicePlan::Allowed(allowed)) => allowed.contains(index),
                _ => true,
            })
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
) -> Result<(ToolDecl, &str), GrammarRefusal> {
    let Some(object) = entry.as_object() else {
        return Err(invalid_tools(index, "must be an object"));
    };
    let mut kind: Option<&Value> = None;
    let mut function_val: Option<&Value> = None;
    for (key, value) in object {
        match key.as_str() {
            "type" => kind = Some(value),
            "function" => function_val = Some(value),
            other => {
                return Err(invalid_tools(
                    index,
                    format!("has unknown key {other:?}; expected only type and function"),
                ));
            }
        }
    }
    match kind.and_then(Value::as_str) {
        Some("function") => {}
        Some(other) => {
            return Err(invalid_tools(
                index,
                format!("type {other:?} is not supported; only function tools are served"),
            ))
        }
        None => return Err(invalid_tools(index, "requires type: \"function\"")),
    }
    let Some(function) = function_val.and_then(Value::as_object) else {
        return Err(invalid_tools(index, "requires a function object"));
    };
    let mut name_val: Option<&Value> = None;
    let mut desc_val: Option<&Value> = None;
    let mut params_val: Option<&Value> = None;
    let mut strict_val: Option<&Value> = None;
    for (key, value) in function {
        match key.as_str() {
            "name" => name_val = Some(value),
            "description" => desc_val = Some(value),
            "parameters" => params_val = Some(value),
            "strict" => strict_val = Some(value),
            other => {
                return Err(invalid_tools(
                    index,
                    format!("function has unknown key {other:?}"),
                ));
            }
        }
    }
    let name = name_val
        .and_then(Value::as_str)
        .ok_or_else(|| invalid_tools(index, "function.name must be a string"))?;
    if !valid_tool_name(name) {
        return Err(invalid_tools(
            index,
            format!("function.name {name:?} must match ^[A-Za-z0-9_-]{{1,64}}$"),
        ));
    }
    let description = match desc_val {
        None | Some(Value::Null) => None,
        Some(Value::String(description)) => {
            include_description.then(|| Arc::<str>::from(description.as_str()))
        }
        Some(_) => {
            return Err(invalid_tools(
                index,
                "function.description must be a string",
            ))
        }
    };
    let parameters_declared = params_val.is_some_and(|v| !v.is_null());
    let raw_parameters = match params_val {
        None | Some(Value::Null) => None,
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
    let strict = match strict_val {
        None | Some(Value::Null) => None,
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
    Ok((
        ToolDecl {
            name: name.to_string(),
            description,
            parameters,
            parameters_declared,
            strict,
        },
        name,
    ))
}

/// Fast path for a single `tools[]` entry whose `(name, parameters)` was
/// already proven identical to a validated cached schema entry. Preserves
/// every envelope, key, description and strict refusal in the exact same order
/// as [`parse_tool_entry_opts`], while reusing the cached `Arc<str>`
/// description when unchanged.
fn parse_cached_tool_entry(
    index: usize,
    entry: &Value,
    cached_name: &str,
    cached_description: Option<&Arc<str>>,
) -> Result<ToolDecl, GrammarRefusal> {
    let Some(object) = entry.as_object() else {
        return Err(invalid_tools(index, "must be an object"));
    };
    let mut kind: Option<&Value> = None;
    let mut function_val: Option<&Value> = None;
    for (key, value) in object {
        match key.as_str() {
            "type" => kind = Some(value),
            "function" => function_val = Some(value),
            other => {
                return Err(invalid_tools(
                    index,
                    format!("has unknown key {other:?}; expected only type and function"),
                ));
            }
        }
    }
    match kind.and_then(Value::as_str) {
        Some("function") => {}
        Some(other) => {
            return Err(invalid_tools(
                index,
                format!("type {other:?} is not supported; only function tools are served"),
            ))
        }
        None => return Err(invalid_tools(index, "requires type: \"function\"")),
    }
    let Some(function) = function_val.and_then(Value::as_object) else {
        return Err(invalid_tools(index, "requires a function object"));
    };
    let mut desc_val: Option<&Value> = None;
    let mut params_declared = false;
    let mut strict_val: Option<&Value> = None;
    for (key, value) in function {
        match key.as_str() {
            "name" => {}
            "description" => desc_val = Some(value),
            "parameters" => params_declared = !value.is_null(),
            "strict" => strict_val = Some(value),
            other => {
                return Err(invalid_tools(
                    index,
                    format!("function has unknown key {other:?}"),
                ));
            }
        }
    }
    let description = match desc_val {
        None | Some(Value::Null) => None,
        Some(Value::String(description)) => match cached_description {
            Some(cached) if cached.as_ref() == description.as_str() => Some(Arc::clone(cached)),
            _ => Some(Arc::<str>::from(description.as_str())),
        },
        Some(_) => {
            return Err(invalid_tools(
                index,
                "function.description must be a string",
            ))
        }
    };
    let strict = match strict_val {
        None | Some(Value::Null) => None,
        Some(Value::Bool(strict)) => Some(*strict),
        Some(_) => {
            return Err(invalid_tools(index, "function.strict must be a boolean"));
        }
    };
    Ok(ToolDecl {
        name: cached_name.to_owned(),
        description,
        parameters: Value::Null,
        parameters_declared: params_declared,
        strict,
    })
}

enum ParsedToolChoiceObject {
    Only(String),
    Allowed { required: bool, names: Vec<String> },
}

fn parse_allowed_tool_entry(index: usize, entry: &Value) -> Result<String, GrammarRefusal> {
    let Some(object) = entry.as_object() else {
        return Err(GrammarRefusal::invalid(format!(
            "tool_choice allowed_tools.tools[{index}] must be an object"
        )));
    };
    let mut kind: Option<&Value> = None;
    let mut function_val: Option<&Value> = None;
    let mut flat_name: Option<&Value> = None;
    for (key, value) in object {
        match key.as_str() {
            "type" => kind = Some(value),
            "function" => function_val = Some(value),
            "name" => flat_name = Some(value),
            other => {
                return Err(GrammarRefusal::invalid(format!(
                    "tool_choice allowed_tools.tools[{index}] has unknown key {other:?}"
                )));
            }
        }
    }
    if kind.and_then(Value::as_str) != Some("function") {
        return Err(GrammarRefusal::invalid(format!(
            "tool_choice allowed_tools.tools[{index}] must have type: \"function\""
        )));
    }
    if function_val.is_some() && flat_name.is_some() {
        return Err(GrammarRefusal::invalid(format!(
            "tool_choice allowed_tools.tools[{index}] cannot specify both function and name"
        )));
    }
    if let Some(function_val) = function_val {
        let Some(function) = function_val.as_object() else {
            return Err(GrammarRefusal::invalid(format!(
                "tool_choice allowed_tools.tools[{index}].function must be an object"
            )));
        };
        let mut name_val: Option<&Value> = None;
        for (key, value) in function {
            if key.as_str() == "name" {
                name_val = Some(value);
            } else {
                return Err(GrammarRefusal::invalid(format!(
                    "tool_choice allowed_tools.tools[{index}].function accepts only name"
                )));
            }
        }
        return name_val
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .map(str::to_string)
            .ok_or_else(|| {
                GrammarRefusal::invalid(format!(
                    "tool_choice allowed_tools.tools[{index}].function.name must be a non-empty \
                     string"
                ))
            });
    }
    flat_name
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .map(str::to_string)
        .ok_or_else(|| {
            GrammarRefusal::invalid(format!(
                "tool_choice allowed_tools.tools[{index}] requires a non-empty function name"
            ))
        })
}

fn parse_allowed_tools_body(
    mode_val: Option<&Value>,
    tools_val: Option<&Value>,
) -> Result<ParsedToolChoiceObject, GrammarRefusal> {
    let required = match mode_val.and_then(Value::as_str) {
        Some("auto") => false,
        Some("required") => true,
        _ => {
            return Err(GrammarRefusal::invalid(
                "tool_choice allowed_tools.mode must be \"auto\" or \"required\"",
            ));
        }
    };
    let Some(items) = tools_val.and_then(Value::as_array) else {
        return Err(GrammarRefusal::invalid(
            "tool_choice allowed_tools.tools must be an array",
        ));
    };
    if items.is_empty() {
        return Err(GrammarRefusal::invalid(
            "tool_choice allowed_tools.tools must be a non-empty array",
        ));
    }
    let mut names = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        names.push(parse_allowed_tool_entry(index, item)?);
    }
    Ok(ParsedToolChoiceObject::Allowed { required, names })
}

/// Parse an object `tool_choice`: either a named function object
/// (`{"type":"function","function":{"name":...}}`) or a cache-preserving
/// `allowed_tools` subset filter (OpenAI Chat Completions nested form or
/// Responses flat form).
fn parse_tool_choice_object(choice: &Value) -> Result<ParsedToolChoiceObject, GrammarRefusal> {
    let Some(object) = choice.as_object() else {
        return Err(GrammarRefusal::invalid(
            "tool_choice must be \"auto\", \"required\", \"none\", {\"type\":\"function\",\
             \"function\":{\"name\":...}} or {\"type\":\"allowed_tools\",...}",
        ));
    };
    let kind = object.get("type").and_then(Value::as_str);
    match kind {
        Some("function") => {
            let mut function_val: Option<&Value> = None;
            for (key, value) in object {
                match key.as_str() {
                    "type" => {}
                    "function" => function_val = Some(value),
                    other => {
                        return Err(GrammarRefusal::invalid(format!(
                            "tool_choice has unknown key {other:?}"
                        )));
                    }
                }
            }
            let Some(function) = function_val.and_then(Value::as_object) else {
                return Err(GrammarRefusal::invalid(
                    "tool_choice requires a function object",
                ));
            };
            let mut name_val: Option<&Value> = None;
            for (key, value) in function {
                if key.as_str() == "name" {
                    name_val = Some(value);
                } else {
                    return Err(GrammarRefusal::invalid(
                        "tool_choice.function accepts only name",
                    ));
                }
            }
            name_val
                .and_then(Value::as_str)
                .map(|name| ParsedToolChoiceObject::Only(name.to_string()))
                .ok_or_else(|| {
                    GrammarRefusal::invalid("tool_choice.function.name must be a string")
                })
        }
        Some("allowed_tools") => {
            let mut nested: Option<&Value> = None;
            let mut mode_val: Option<&Value> = None;
            let mut tools_val: Option<&Value> = None;
            for (key, value) in object {
                match key.as_str() {
                    "type" => {}
                    "allowed_tools" => nested = Some(value),
                    "mode" => mode_val = Some(value),
                    "tools" => tools_val = Some(value),
                    other => {
                        return Err(GrammarRefusal::invalid(format!(
                            "tool_choice has unknown key {other:?}"
                        )));
                    }
                }
            }
            if let Some(nested_val) = nested {
                if mode_val.is_some() || tools_val.is_some() {
                    return Err(GrammarRefusal::invalid(
                        "tool_choice cannot mix allowed_tools with top-level mode or tools",
                    ));
                }
                let Some(inner) = nested_val.as_object() else {
                    return Err(GrammarRefusal::invalid(
                        "tool_choice.allowed_tools must be an object",
                    ));
                };
                for (key, value) in inner {
                    match key.as_str() {
                        "mode" => mode_val = Some(value),
                        "tools" => tools_val = Some(value),
                        other => {
                            return Err(GrammarRefusal::invalid(format!(
                                "tool_choice.allowed_tools has unknown key {other:?}"
                            )));
                        }
                    }
                }
            }
            parse_allowed_tools_body(mode_val, tools_val)
        }
        _ => Err(GrammarRefusal::invalid(
            "tool_choice object must have type: \"function\" or \"allowed_tools\"",
        )),
    }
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
    tool_plan_inner(req, true, true, true, false)
}

/// Compile and validate a JSON schema into a speculative [`GrammarRequest`],
/// returning the same typed 400 [`GrammarRefusal`] as [`GrammarLane::new`] when
/// the schema is invalid or unsatisfiable.
pub(crate) fn compile_speculative_grammar(
    engine: &GrammarEngine,
    schema: Value,
) -> Result<GrammarRequest, GrammarRefusal> {
    let mut request = engine
        .request(schema)
        .map_err(|e| GrammarRefusal::invalid(format!("invalid JSON schema grammar: {e}")))?;
    let mut mask = vec![0u32; request.pad_words()];
    match request.write_mask_into(&mut mask) {
        Ok(ember_core::grammar::GrammarMaskWrite::Tokens) if mask.iter().any(|&w| w != 0) => {
            Ok(request)
        }
        Ok(_) => Err(GrammarRefusal::invalid(
            "the grammar admits no token at admission; the request is unsatisfiable",
        )),
        Err(e) => Err(GrammarRefusal::invalid(format!(
            "grammar mask computation failed: {e}"
        ))),
    }
}

/// Bounded LRU of validated native tool menus, storing only parameter schema
/// maps and deduplicated descriptions — never request bodies or parser
/// controls. Multiple concurrent agent tool menus stay resident without
/// thrashing, schema comparisons run outside the mutex, and a ghost ring
/// guards eviction against one-off menus when full.
#[derive(Default)]
pub(crate) struct NativeSchemaCache(Mutex<NativeSchemaLru>);

/// Maximum distinct native tool menus kept resident per serving rank.
/// Sized to hold C256 multi-tenant agentic tool fleets without thrashing.
const NATIVE_SCHEMA_CACHE_CAP: usize = 256;
/// Maximum byte charge for a single cached menu (matches the retention bound).
const MAX_SCHEMA_CHARGE: usize = 256 * 1024;
/// Maximum total byte charge across all resident cached menus.
const MAX_TOTAL_SCHEMA_BYTES: usize = 8 * 1024 * 1024;
/// Recent miss tags retained to guard LRU eviction when the cache is full.
const GHOST_RING_CAP: usize = 512;
/// Power-of-two bucket table width indexing resident menus by `names_hash`.
const NATIVE_SCHEMA_BUCKETS: usize = 512;
/// Inline candidate snapshot capacity before spilling to heap on hash collisions.
const INLINE_CANDIDATE_CAP: usize = 8;
const LRU_NONE: u32 = u32::MAX;
const GHOST_EMPTY: u16 = 0;

#[inline]
fn native_schema_process_seed() -> u64 {
    static SEED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SEED.get_or_init(|| {
        use std::hash::{BuildHasher, Hasher};
        std::collections::hash_map::RandomState::new()
            .build_hasher()
            .finish()
    })
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

struct CachedNativeMenu {
    names_hash: u64,
    schemas: Arc<serde_json::Map<String, Value>>,
    descriptions: Box<[Option<Arc<str>>]>,
    charge: usize,
}

struct NativeLruSlot {
    menu: Option<Arc<CachedNativeMenu>>,
    generation: u64,
    lru_prev: u32,
    lru_next: u32,
    bucket_prev: u32,
    bucket_next: u32,
    bucket: u16,
}

/// Bounded FIFO ghost ring with an open-addressed `O(1)` membership index.
///
/// Every live ring slot holds a distinct `u64` tag (guaranteed because
/// [`Self::record`] is idempotent), and `table` stores `ring_index + 1` so
/// `0` is empty and all `2^64` tag values (including `0` and `u64::MAX`) are
/// valid without sentinel collisions.
struct GhostRing {
    ring: Vec<u64>,
    table: Vec<u16>,
    cap: usize,
    cursor: usize,
    len: usize,
    seed: u64,
}

impl GhostRing {
    fn with_cap(cap: usize, seed: u64) -> Self {
        debug_assert!(cap > 0 && cap < usize::from(u16::MAX));
        Self {
            ring: Vec::new(),
            table: Vec::new(),
            cap,
            cursor: 0,
            len: 0,
            seed,
        }
    }

    #[inline]
    fn table_mask(&self) -> usize {
        self.table.len() - 1
    }

    fn ensure_allocated(&mut self) {
        if self.ring.is_empty() {
            let table_cap = (self.cap.saturating_mul(2)).next_power_of_two().max(4);
            self.ring = vec![0u64; self.cap];
            self.table = vec![GHOST_EMPTY; table_cap];
        }
    }

    #[inline]
    fn saw(&self, tag: u64) -> bool {
        if self.len == 0 {
            return false;
        }
        let mask = self.table_mask();
        let mut idx = (splitmix64(tag ^ self.seed) as usize) & mask;
        loop {
            let entry = self.table[idx];
            if entry == GHOST_EMPTY {
                return false;
            }
            if self.ring[usize::from(entry - 1)] == tag {
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }

    fn table_insert(&mut self, tag: u64, ring_idx: usize) {
        let mask = self.table_mask();
        let mut idx = (splitmix64(tag ^ self.seed) as usize) & mask;
        while self.table[idx] != GHOST_EMPTY {
            idx = (idx + 1) & mask;
        }
        self.table[idx] = (ring_idx + 1) as u16;
    }

    fn table_remove(&mut self, tag: u64, ring_idx: usize) {
        let target = (ring_idx + 1) as u16;
        let mask = self.table_mask();
        let mut idx = (splitmix64(tag ^ self.seed) as usize) & mask;
        loop {
            let entry = self.table[idx];
            if entry == GHOST_EMPTY {
                debug_assert!(false, "ghost ring index missing evicted entry");
                return;
            }
            if entry == target {
                break;
            }
            idx = (idx + 1) & mask;
        }
        // Backward-shift deletion preserves open-addressing probe invariants
        // without tombstones.
        let mut hole = idx;
        let mut cur = (hole + 1) & mask;
        loop {
            let entry = self.table[cur];
            if entry == GHOST_EMPTY {
                self.table[hole] = GHOST_EMPTY;
                return;
            }
            let entry_tag = self.ring[usize::from(entry - 1)];
            let home = (splitmix64(entry_tag ^ self.seed) as usize) & mask;
            let dist_cur = cur.wrapping_sub(home) & mask;
            let dist_hole = hole.wrapping_sub(home) & mask;
            if dist_hole < dist_cur {
                self.table[hole] = entry;
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
    }

    fn record(&mut self, tag: u64) {
        if self.saw(tag) {
            return;
        }
        self.ensure_allocated();
        let pos = self.cursor;
        if self.len == self.cap {
            let evicted = self.ring[pos];
            self.table_remove(evicted, pos);
        } else {
            self.len += 1;
        }
        self.ring[pos] = tag;
        self.table_insert(tag, pos);
        self.cursor += 1;
        if self.cursor == self.cap {
            self.cursor = 0;
        }
    }
}

struct NativeSchemaLru {
    slots: Vec<NativeLruSlot>,
    buckets: Vec<u32>,
    head: u32,
    tail: u32,
    free_head: u32,
    len: usize,
    total_bytes: usize,
    next_gen: u64,
    cap: usize,
    max_total_bytes: usize,
    seed: u64,
    ghosts: GhostRing,
}

impl Default for NativeSchemaLru {
    fn default() -> Self {
        Self::with_limits(
            NATIVE_SCHEMA_CACHE_CAP,
            MAX_TOTAL_SCHEMA_BYTES,
            GHOST_RING_CAP,
        )
    }
}

impl NativeSchemaLru {
    fn with_limits(cap: usize, max_total_bytes: usize, ghost_cap: usize) -> Self {
        let seed = native_schema_process_seed();
        Self {
            slots: Vec::new(),
            buckets: Vec::new(),
            head: LRU_NONE,
            tail: LRU_NONE,
            free_head: LRU_NONE,
            len: 0,
            total_bytes: 0,
            next_gen: 1,
            cap,
            max_total_bytes,
            seed,
            ghosts: GhostRing::with_cap(ghost_cap, seed ^ 0x517c_c1b7_2722_0a95),
        }
    }

    #[inline]
    fn bucket_idx(&self, names_hash: u64) -> usize {
        (splitmix64(names_hash ^ self.seed) as usize) & (self.buckets.len() - 1)
    }

    fn ensure_buckets(&mut self) {
        if self.buckets.is_empty() {
            let width = (self.cap.saturating_mul(2))
                .next_power_of_two()
                .clamp(16, NATIVE_SCHEMA_BUCKETS);
            self.buckets = vec![LRU_NONE; width];
        }
    }

    fn unlink_lru(&mut self, idx: u32) {
        let prev = self.slots[idx as usize].lru_prev;
        let next = self.slots[idx as usize].lru_next;
        if prev != LRU_NONE {
            self.slots[prev as usize].lru_next = next;
        } else {
            self.head = next;
        }
        if next != LRU_NONE {
            self.slots[next as usize].lru_prev = prev;
        } else {
            self.tail = prev;
        }
        self.slots[idx as usize].lru_prev = LRU_NONE;
        self.slots[idx as usize].lru_next = LRU_NONE;
    }

    fn push_lru_head(&mut self, idx: u32) {
        let old_head = self.head;
        self.slots[idx as usize].lru_prev = LRU_NONE;
        self.slots[idx as usize].lru_next = old_head;
        if old_head != LRU_NONE {
            self.slots[old_head as usize].lru_prev = idx;
        } else {
            self.tail = idx;
        }
        self.head = idx;
    }

    #[inline]
    fn move_to_head(&mut self, idx: u32) {
        if self.head == idx {
            return;
        }
        self.unlink_lru(idx);
        self.push_lru_head(idx);
    }

    #[inline]
    fn promote_if_live(&mut self, idx: u32, generation: u64) {
        let Some(slot) = self.slots.get(idx as usize) else {
            return;
        };
        if slot.generation == generation && slot.menu.is_some() {
            self.move_to_head(idx);
        }
    }

    fn unlink_bucket(&mut self, idx: u32) {
        let bucket = usize::from(self.slots[idx as usize].bucket);
        let prev = self.slots[idx as usize].bucket_prev;
        let next = self.slots[idx as usize].bucket_next;
        if prev != LRU_NONE {
            self.slots[prev as usize].bucket_next = next;
        } else {
            self.buckets[bucket] = next;
        }
        if next != LRU_NONE {
            self.slots[next as usize].bucket_prev = prev;
        }
        self.slots[idx as usize].bucket_prev = LRU_NONE;
        self.slots[idx as usize].bucket_next = LRU_NONE;
    }

    fn push_bucket_head(&mut self, idx: u32, bucket: usize) {
        let old_head = self.buckets[bucket];
        self.slots[idx as usize].bucket = bucket as u16;
        self.slots[idx as usize].bucket_prev = LRU_NONE;
        self.slots[idx as usize].bucket_next = old_head;
        if old_head != LRU_NONE {
            self.slots[old_head as usize].bucket_prev = idx;
        }
        self.buckets[bucket] = idx;
    }

    fn pop_lru_tail(&mut self) -> Option<Arc<CachedNativeMenu>> {
        let idx = self.tail;
        if idx == LRU_NONE {
            return None;
        }
        self.unlink_lru(idx);
        self.unlink_bucket(idx);
        let evicted = self.slots[idx as usize].menu.take();
        self.slots[idx as usize].generation = 0;
        self.slots[idx as usize].lru_next = self.free_head;
        self.free_head = idx;
        self.len -= 1;
        if let Some(ref menu) = evicted {
            self.total_bytes = self.total_bytes.saturating_sub(menu.charge);
        }
        evicted
    }

    fn find_slot_matching(
        &self,
        names_hash: u64,
        schemas: &serde_json::Map<String, Value>,
    ) -> Option<u32> {
        if self.len == 0 {
            return None;
        }
        let bucket = self.bucket_idx(names_hash);
        let mut cur = self.buckets[bucket];
        while cur != LRU_NONE {
            let slot = &self.slots[cur as usize];
            if let Some(existing) = slot.menu.as_ref() {
                if existing.names_hash == names_hash && same_schema_map(&existing.schemas, schemas)
                {
                    return Some(cur);
                }
            }
            cur = slot.bucket_next;
        }
        None
    }

    fn insert_menu(&mut self, menu: Arc<CachedNativeMenu>) {
        self.ensure_buckets();
        let bucket = self.bucket_idx(menu.names_hash);
        let generation = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        let charge = menu.charge;
        let idx = if self.free_head != LRU_NONE {
            let reused = self.free_head;
            self.free_head = self.slots[reused as usize].lru_next;
            let slot = &mut self.slots[reused as usize];
            slot.menu = Some(menu);
            slot.generation = generation;
            slot.lru_prev = LRU_NONE;
            slot.lru_next = LRU_NONE;
            slot.bucket_prev = LRU_NONE;
            slot.bucket_next = LRU_NONE;
            slot.bucket = bucket as u16;
            reused
        } else {
            let idx = self.slots.len() as u32;
            self.slots.push(NativeLruSlot {
                menu: Some(menu),
                generation,
                lru_prev: LRU_NONE,
                lru_next: LRU_NONE,
                bucket_prev: LRU_NONE,
                bucket_next: LRU_NONE,
                bucket: bucket as u16,
            });
            idx
        };
        self.total_bytes += charge;
        self.len += 1;
        self.push_lru_head(idx);
        self.push_bucket_head(idx, bucket);
    }

    fn remember_locked(
        &mut self,
        names_hash: u64,
        schemas: &Arc<serde_json::Map<String, Value>>,
        descriptions: Box<[Option<Arc<str>>]>,
        charge: usize,
    ) {
        if let Some(existing_idx) = self.find_slot_matching(names_hash, schemas) {
            self.move_to_head(existing_idx);
            return;
        }
        let needs_eviction =
            self.len >= self.cap || self.total_bytes.saturating_add(charge) > self.max_total_bytes;
        if needs_eviction {
            let ghost_tag = names_hash ^ (charge as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            if !self.ghosts.saw(ghost_tag) {
                self.ghosts.record(ghost_tag);
                return;
            }
            while self.len > 0
                && (self.len >= self.cap
                    || self.total_bytes.saturating_add(charge) > self.max_total_bytes)
            {
                let _ = self.pop_lru_tail();
            }
        }
        if self.len < self.cap && self.total_bytes.saturating_add(charge) <= self.max_total_bytes {
            self.insert_menu(Arc::new(CachedNativeMenu {
                names_hash,
                schemas: Arc::clone(schemas),
                descriptions,
                charge,
            }));
        }
    }
}

/// Fast order-sensitive per-process seeded hash of the declared
/// `tools[].function.name` sequence. Returns `None` if any entry is missing an
/// object/function/string name, so malformed bodies go straight to [`tool_plan`].
fn entries_names_hash(entries: &[Value]) -> Option<u64> {
    let mut h: u64 = splitmix64(native_schema_process_seed() ^ (entries.len() as u64));
    for entry in entries {
        let obj = entry.as_object()?;
        let mut function = None;
        for (k, v) in obj {
            if k.as_str() == "function" {
                function = v.as_object();
                break;
            }
        }
        let function = function?;
        let mut name = None;
        for (k, v) in function {
            if k.as_str() == "name" {
                name = v.as_str();
                break;
            }
        }
        let name = name?;
        let name_h = xxhash_rust::xxh3::xxh3_64_with_seed(name.as_bytes(), h);
        h = splitmix64(name_h ^ ((name.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
    }
    Some(h)
}

fn entries_match_schemas(entries: &[Value], schemas: &serde_json::Map<String, Value>) -> bool {
    if entries.len() != schemas.len() {
        return false;
    }
    for (entry, (expected_name, expected_schema)) in entries.iter().zip(schemas.iter()) {
        let Some(obj) = entry.as_object() else {
            return false;
        };
        let mut function = None;
        for (k, v) in obj {
            if k.as_str() == "function" {
                function = v.as_object();
                break;
            }
        }
        let Some(function) = function else {
            return false;
        };
        let mut name: Option<&str> = None;
        let mut parameters: Option<&Value> = None;
        for (k, v) in function {
            match k.as_str() {
                "name" => name = v.as_str(),
                "parameters" => parameters = Some(v),
                _ => {}
            }
        }
        if name != Some(expected_name.as_str()) {
            return false;
        }
        let params_match = match parameters {
            None | Some(Value::Null) => default_object_schema(expected_schema),
            Some(Value::Object(o)) if o.is_empty() => default_object_schema(expected_schema),
            Some(raw) => crate::prompt_token_cache::same_json(raw, expected_schema),
        };
        if !params_match {
            return false;
        }
    }
    true
}

fn same_schema_map(a: &serde_json::Map<String, Value>, b: &serde_json::Map<String, Value>) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|((ka, va), (kb, vb))| ka == kb && crate::prompt_token_cache::same_json(va, vb))
}

fn schema_charge(
    schemas: &serde_json::Map<String, Value>,
    descriptions: &[Option<Arc<str>>],
) -> usize {
    let schema_bytes: usize = schemas
        .iter()
        .map(|(name, doc)| {
            std::mem::size_of::<String>() + name.len() + crate::prompt_token_cache::json_bytes(doc)
        })
        .sum();
    let desc_bytes: usize = descriptions
        .iter()
        .map(|desc| std::mem::size_of::<Option<Arc<str>>>() + desc.as_ref().map_or(0, |s| s.len()))
        .sum();
    schema_bytes.saturating_add(desc_bytes)
}

impl NativeSchemaCache {
    #[cfg(test)]
    pub(crate) fn plan(&self, req: &Value) -> Result<Option<ToolPlan>, GrammarRefusal> {
        self.plan_for(req, false)
    }

    pub(crate) fn plan_for(
        &self,
        req: &Value,
        allow_response_format: bool,
    ) -> Result<Option<ToolPlan>, GrammarRefusal> {
        let Some(req_obj) = req.as_object() else {
            return Ok(None);
        };
        let controls = RequestToolControls::scan(req_obj);
        let Some(entries) = controls
            .tools
            .and_then(Value::as_array)
            .filter(|entries| !entries.is_empty() && entries.len() <= MAX_TOOLS)
        else {
            return tool_plan_with_controls(&controls, true, true, true, allow_response_format);
        };
        let Some(names_hash) = entries_names_hash(entries) else {
            return tool_plan_with_controls(&controls, true, true, true, allow_response_format);
        };

        // Snapshot matching candidate Arcs under a brief `try_lock` via the
        // O(1) bucket chain, then run structural `same_json` verification
        // outside the mutex so concurrent admissions never block on one another.
        let mut inline_candidates: [Option<(u32, u64, bool, Arc<CachedNativeMenu>)>;
            INLINE_CANDIDATE_CAP] = std::array::from_fn(|_| None);
        let mut inline_count = 0usize;
        let mut overflow_candidates: Vec<(u32, u64, bool, Arc<CachedNativeMenu>)> = Vec::new();
        let locked = if let Ok(cache) = self.0.try_lock() {
            if cache.len > 0 {
                let bucket = cache.bucket_idx(names_hash);
                let mut cur = cache.buckets[bucket];
                while cur != LRU_NONE {
                    let slot = &cache.slots[cur as usize];
                    if let Some(menu) = slot.menu.as_ref() {
                        if menu.schemas.len() == entries.len() && menu.names_hash == names_hash {
                            let item = (cur, slot.generation, cur == cache.head, Arc::clone(menu));
                            if inline_count < INLINE_CANDIDATE_CAP {
                                inline_candidates[inline_count] = Some(item);
                                inline_count += 1;
                            } else {
                                overflow_candidates.push(item);
                            }
                        }
                    }
                    cur = slot.bucket_next;
                }
            }
            true
        } else {
            false
        };

        for (slot_idx, generation, is_mru, menu) in inline_candidates
            .into_iter()
            .take(inline_count)
            .flatten()
            .chain(overflow_candidates)
        {
            if entries_match_schemas(entries, &menu.schemas) {
                if !is_mru {
                    if let Ok(mut cache) = self.0.try_lock() {
                        cache.promote_if_live(slot_idx, generation);
                    }
                }
                return tool_plan_from_cached_hit(&controls, entries, &menu, allow_response_format);
            }
        }

        if !locked {
            return tool_plan_with_controls(&controls, true, true, true, allow_response_format);
        }

        let mut plan = tool_plan_with_controls(&controls, true, true, true, allow_response_format)?;
        if let Some(plan) = plan.as_mut().filter(|plan| plan.constraining()) {
            let schemas = plan.take_parser_schemas();
            let descriptions: Box<[Option<Arc<str>>]> = plan
                .tools
                .iter()
                .map(|decl| decl.description.clone())
                .collect();
            self.remember(names_hash, &schemas, descriptions);
            plan.shared_schemas = Some(schemas);
        }
        Ok(plan)
    }

    fn remember(
        &self,
        names_hash: u64,
        schemas: &Arc<serde_json::Map<String, Value>>,
        descriptions: Box<[Option<Arc<str>>]>,
    ) {
        let charge = schema_charge(schemas, &descriptions);
        if charge > MAX_SCHEMA_CHARGE {
            return;
        }
        let Ok(mut cache) = self.0.try_lock() else {
            return;
        };
        cache.remember_locked(names_hash, schemas, descriptions, charge);
    }
}

fn default_object_schema(schema: &Value) -> bool {
    schema.as_object().is_some_and(|o| {
        o.len() == 1
            && o.iter()
                .next()
                .is_some_and(|(k, v)| k.as_str() == "type" && v.as_str() == Some("object"))
    })
}

/// Top-level tool-related fields extracted in a single linear pass over the
/// request JSON object.
struct RequestToolControls<'a> {
    tools: Option<&'a Value>,
    choice: Option<&'a Value>,
    parallel_tool_calls: Option<&'a Value>,
    response_format: Option<&'a Value>,
    logprobs: Option<&'a Value>,
    top_logprobs: Option<&'a Value>,
}

impl<'a> RequestToolControls<'a> {
    fn scan(obj: &'a serde_json::Map<String, Value>) -> Self {
        let mut out = Self {
            tools: None,
            choice: None,
            parallel_tool_calls: None,
            response_format: None,
            logprobs: None,
            top_logprobs: None,
        };
        for (k, v) in obj {
            match k.as_str() {
                "tools" if !v.is_null() => out.tools = Some(v),
                "tool_choice" if !v.is_null() => out.choice = Some(v),
                "parallel_tool_calls" if !v.is_null() => out.parallel_tool_calls = Some(v),
                "response_format" if !v.is_null() => out.response_format = Some(v),
                "logprobs" if !v.is_null() => out.logprobs = Some(v),
                "top_logprobs" => out.top_logprobs = Some(v),
                _ => {}
            }
        }
        out
    }
}

fn finish_tool_plan_controls(
    controls: &RequestToolControls<'_>,
    declared: Vec<ToolDecl>,
    shared_schemas: Option<Arc<serde_json::Map<String, Value>>>,
    allow_response_format: bool,
) -> Result<Option<ToolPlan>, GrammarRefusal> {
    let mut required = false;
    let selected = match controls.choice {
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
        Some(object @ Value::Object(_)) => match parse_tool_choice_object(object)? {
            ParsedToolChoiceObject::Only(name) => {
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
            ParsedToolChoiceObject::Allowed {
                required: allowed_required,
                names,
            } => {
                required = allowed_required;
                let mut indices = Vec::with_capacity(names.len());
                for name in names {
                    let index = declared
                        .iter()
                        .position(|decl| decl.name == name)
                        .ok_or_else(|| {
                            GrammarRefusal::invalid(format!(
                                "tool_choice names {name:?}, which is not a declared function"
                            ))
                        })?;
                    if !indices.contains(&index) {
                        indices.push(index);
                    }
                }
                indices.sort_unstable();
                Some(ToolChoicePlan::Allowed(indices))
            }
        },
        Some(_) => {
            return Err(GrammarRefusal::invalid(
                "tool_choice must be a string or a function object",
            ))
        }
    };
    let parallel = match controls.parallel_tool_calls {
        None => None,
        Some(Value::Bool(value)) => Some(*value),
        Some(_) => {
            return Err(GrammarRefusal::invalid(
                "parallel_tool_calls must be a boolean",
            ))
        }
    };
    if controls.response_format.is_some() && !allow_response_format {
        return Err(GrammarRefusal::invalid(
            "response_format and tools cannot be combined: a request has one output grammar",
        ));
    }
    let logprobs = controls
        .logprobs
        .is_some_and(|value| value != &Value::Bool(false));
    let top_logprobs = controls.top_logprobs.and_then(Value::as_u64).unwrap_or(0);
    if logprobs || top_logprobs > 0 {
        return Err(GrammarRefusal::invalid(
            "logprobs cannot be combined with tools: tool-call frames are not projected \
             through the logprob sink",
        ));
    }
    Ok(Some(ToolPlan {
        tools: declared,
        shared_schemas,
        choice: selected,
        parallel,
        required,
    }))
}

/// Lightweight validated native-tool metadata extracted at admission with zero
/// `serde_json::Value` cloning; promoted into a [`CachedToolsSpec`] only when
/// `RawChatPrefixCache` inserts a new raw tool-menu slice.
#[derive(Clone)]
pub(crate) struct CachedToolsDraft {
    declared: Arc<[ToolDecl]>,
    schemas: Arc<serde_json::Map<String, Value>>,
    dsml_declarations: Option<Arc<[Value]>>,
}

impl CachedToolsDraft {
    pub(crate) fn from_native_plan(
        plan: &ToolPlan,
        schemas: Arc<serde_json::Map<String, Value>>,
    ) -> Self {
        let declared: Vec<ToolDecl> = plan
            .tools
            .iter()
            .map(|decl| ToolDecl {
                name: decl.name.clone(),
                description: decl.description.clone(),
                parameters: Value::Null,
                parameters_declared: decl.parameters_declared,
                strict: decl.strict,
            })
            .collect();
        Self {
            declared: Arc::from(declared),
            schemas,
            dsml_declarations: None,
        }
    }

    pub(crate) fn with_dsml_declarations(mut self, decls: Option<Arc<[Value]>>) -> Self {
        self.dsml_declarations = decls;
        self
    }

    pub(crate) fn into_spec(self, raw_tools: Arc<[u8]>) -> CachedToolsSpec {
        let dsml_declarations = std::sync::OnceLock::new();
        if let Some(decls) = self.dsml_declarations {
            let _ = dsml_declarations.set(decls);
        }
        CachedToolsSpec {
            source: CachedToolsSource::ChatRaw(raw_tools),
            tools_json: std::sync::OnceLock::new(),
            dsml_declarations,
            jinja_declarations: std::sync::OnceLock::new(),
            jinja_tools_key: std::sync::OnceLock::new(),
            declared: self.declared,
            schemas: self.schemas,
        }
    }

    /// Build a [`CachedToolsSpec`] backed by an already-validated flat
    /// `/v1/responses` `echo_tools` slice. Cold Turn 1 pays only an `Arc::clone`
    /// (zero JSON DOM cloning); the Chat-nested `tools` array is materialized
    /// lazily in `OnceLock` on the first warm hit where `"tools"` is elided.
    pub(crate) fn into_responses_spec(self, flat_tools: Arc<[Value]>) -> CachedToolsSpec {
        let dsml_declarations = std::sync::OnceLock::new();
        if let Some(decls) = self.dsml_declarations {
            let _ = dsml_declarations.set(decls);
        }
        CachedToolsSpec {
            source: CachedToolsSource::ResponsesFlat(flat_tools),
            tools_json: std::sync::OnceLock::new(),
            dsml_declarations,
            jinja_declarations: std::sync::OnceLock::new(),
            jinja_tools_key: std::sync::OnceLock::new(),
            declared: self.declared,
            schemas: self.schemas,
        }
    }
}

enum CachedToolsSource {
    /// Exact validated raw JSON array bytes `[ ... ]` from `/v1/chat/completions`.
    ChatRaw(Arc<[u8]>),
    /// Validated flat `echo_tools` slice from `/v1/responses`.
    ResponsesFlat(Arc<[Value]>),
}

/// Pre-validated immutable `tools` array from an earlier native chat or
/// Responses request, cached beside its exact raw JSON slice in
/// `serve::raw_body_cache` so subsequent turns skip `serde_json::from_str`,
/// flat-to-chat cloning, and recursive schema validation of the tool menu.
pub(crate) struct CachedToolsSpec {
    source: CachedToolsSource,
    /// Lazily materialized Chat-nested `tools` JSON objects for zero-copy
    /// template rendering when `"tools"` was elided from `req`; never
    /// materialized on cold Turn 0 or when the caller retained `req["tools"]`.
    tools_json: std::sync::OnceLock<Option<Arc<[Value]>>>,
    /// Shared canonical DSML (`dsml = true`, full-menu `tool_choice != Only`)
    /// tool declarations, seeded from the interned `RenderKey` on Turn 0 or
    /// lazily materialized on first hit so `PromptTokenCache` proves DSML tool
    /// parity in O(1) via `Arc::ptr_eq` instead of walking the JSON AST.
    dsml_declarations: std::sync::OnceLock<Arc<[Value]>>,
    /// Lazily canonicalized non-DSML (`Qwen38`/`Glm53`/`Gemma4`) declarations
    /// shared across every warm turn matching this raw `tools` menu, avoiding
    /// per-turn field-order validation and schema cloning on non-canonical menus.
    jinja_declarations: std::sync::OnceLock<Arc<[Value]>>,
    /// Lazily computed canonical binary tools key for [`Self::jinja_declarations`]
    /// so `JinjaRenderHandle::resolve_prematched_with_key` proves tool parity in
    /// O(1) via `Arc::ptr_eq` instead of walking the JSON AST on every turn.
    jinja_tools_key: std::sync::OnceLock<Option<ember_core::chat_jinja::EncodedToolsKey>>,
    /// Pre-parsed [`ToolDecl`] entries (`parameters` is `Value::Null` because
    /// parameter trees live in `schemas`).
    declared: Arc<[ToolDecl]>,
    /// Shared validated parameter schemas keyed by tool name.
    schemas: Arc<serde_json::Map<String, Value>>,
}

impl CachedToolsSpec {
    pub(crate) fn declared_len(&self) -> u32 {
        u32::try_from(self.declared.len()).unwrap_or(u32::MAX)
    }

    pub(crate) fn tools_json(&self) -> Option<&[Value]> {
        self.tools_json
            .get_or_init(|| match &self.source {
                CachedToolsSource::ChatRaw(raw) => serde_json::from_slice::<Vec<Value>>(raw)
                    .ok()
                    .map(Arc::from),
                CachedToolsSource::ResponsesFlat(flat) => {
                    let nested: Vec<Value> = flat
                        .iter()
                        .map(crate::serve::responses_chat_tool_from_flat)
                        .collect();
                    Some(Arc::from(nested))
                }
            })
            .as_deref()
    }

    /// Return the shared canonical DSML (`dsml = true`) `tools` slice when the
    /// request renders the full declared menu (`tool_choice != Only`).
    pub(crate) fn dsml_declarations(&self, plan: &ToolPlan) -> Option<&Arc<[Value]>> {
        if plan.selected_name().is_some() {
            return None;
        }
        Some(self.dsml_declarations.get_or_init(|| {
            match plan.render_declarations_from_slice(self.tools_json(), true) {
                Cow::Borrowed(_) => self
                    .tools_json
                    .get()
                    .and_then(|opt| opt.as_ref())
                    .map(Arc::clone)
                    .unwrap_or_else(|| Arc::from(plan.declarations_json(true))),
                Cow::Owned(vec) => Arc::from(vec),
            }
        }))
    }

    /// Return the exact canonical non-DSML (`dsml = false`) `tools` slice for
    /// this pre-validated menu, materialized lazily once per cached menu.
    pub(crate) fn jinja_declarations(&self, plan: &ToolPlan) -> &[Value] {
        self.jinja_declarations.get_or_init(|| {
            match plan.render_declarations_from_slice(self.tools_json(), false) {
                Cow::Borrowed(_) => self
                    .tools_json
                    .get()
                    .and_then(|opt| opt.as_ref())
                    .map(Arc::clone)
                    .unwrap_or_else(|| Arc::from(plan.declarations_json(false))),
                Cow::Owned(vec) => Arc::from(vec),
            }
        })
    }

    /// Return the pre-encoded canonical Jinja tools key matching
    /// [`Self::jinja_declarations`], computed lazily once per cached menu.
    pub(crate) fn jinja_tools_key(
        &self,
        plan: &ToolPlan,
    ) -> Option<&ember_core::chat_jinja::EncodedToolsKey> {
        self.jinja_tools_key
            .get_or_init(|| {
                ember_core::chat_jinja::EncodedToolsKey::encode(self.jinja_declarations(plan))
            })
            .as_ref()
    }

    #[cfg(test)]
    pub(crate) fn plan_from_controls(
        &self,
        req: &Value,
    ) -> Result<Option<ToolPlan>, GrammarRefusal> {
        self.plan_from_controls_for(req, false)
    }

    pub(crate) fn plan_from_controls_for(
        &self,
        req: &Value,
        allow_response_format: bool,
    ) -> Result<Option<ToolPlan>, GrammarRefusal> {
        let Some(req_obj) = req.as_object() else {
            return Ok(None);
        };
        let controls = RequestToolControls::scan(req_obj);
        if let Some(value) = controls.parallel_tool_calls {
            if !value.is_boolean() {
                return Err(GrammarRefusal::invalid(
                    "parallel_tool_calls must be a boolean",
                ));
            }
        }
        finish_tool_plan_controls(
            &controls,
            self.declared.as_ref().to_vec(),
            Some(Arc::clone(&self.schemas)),
            allow_response_format,
        )
    }
}

fn tool_plan_from_cached_hit(
    controls: &RequestToolControls<'_>,
    entries: &[Value],
    menu: &CachedNativeMenu,
    allow_response_format: bool,
) -> Result<Option<ToolPlan>, GrammarRefusal> {
    if let Some(value) = controls.parallel_tool_calls {
        if !value.is_boolean() {
            return Err(GrammarRefusal::invalid(
                "parallel_tool_calls must be a boolean",
            ));
        }
    }
    let mut declared: Vec<ToolDecl> = Vec::with_capacity(entries.len());
    for (index, ((entry, cached_name), cached_desc)) in entries
        .iter()
        .zip(menu.schemas.keys())
        .zip(menu.descriptions.iter())
        .enumerate()
    {
        let decl = parse_cached_tool_entry(index, entry, cached_name, cached_desc.as_ref())?;
        declared.push(decl);
    }
    finish_tool_plan_controls(
        controls,
        declared,
        Some(Arc::clone(&menu.schemas)),
        allow_response_format,
    )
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
    tool_plan_inner(req, false, false, include_parameters, true)
}

fn tool_plan_inner(
    req: &Value,
    validate_schema: bool,
    include_description: bool,
    include_parameters: bool,
    allow_response_format: bool,
) -> Result<Option<ToolPlan>, GrammarRefusal> {
    let Some(req_obj) = req.as_object() else {
        return Ok(None);
    };
    let controls = RequestToolControls::scan(req_obj);
    tool_plan_with_controls(
        &controls,
        validate_schema,
        include_description,
        include_parameters,
        allow_response_format,
    )
}

fn tool_plan_with_controls(
    controls: &RequestToolControls<'_>,
    validate_schema: bool,
    include_description: bool,
    include_parameters: bool,
    allow_response_format: bool,
) -> Result<Option<ToolPlan>, GrammarRefusal> {
    if controls.tools.is_none() && controls.choice.is_none() {
        return Ok(None);
    }
    let Some(tools) = controls.tools else {
        // A `tool_choice` without a `tools` array is not a tool request. The
        // production converter accepts every shape here and resolves it to
        // `auto` with no definitions; only a malformed control is refused.
        if let Some(value) = controls.parallel_tool_calls {
            if !value.is_boolean() {
                return Err(GrammarRefusal::invalid(
                    "parallel_tool_calls must be a boolean",
                ));
            }
        }
        match controls.choice {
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
    if let Some(value) = controls.parallel_tool_calls {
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
        let neutral = match controls.choice {
            None => true,
            Some(Value::String(value)) => matches!(value.as_str(), "auto" | "none"),
            Some(_) => false,
        };
        if neutral {
            return Ok(Some(ToolPlan {
                tools: Vec::new(),
                shared_schemas: None,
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
    const INLINE_NAMES_CAP: usize = 16;
    let mut inline_names: [&str; INLINE_NAMES_CAP] = [""; INLINE_NAMES_CAP];
    let mut inline_len = 0usize;
    let mut overflow_names: Option<HashSet<&str, SeededXxh3Builder>> = None;
    for (index, entry) in entries.iter().enumerate() {
        let (decl, borrowed_name) = parse_tool_entry_opts(
            index,
            entry,
            validate_schema,
            include_description,
            include_parameters,
        )?;
        let is_dup = if let Some(set) = overflow_names.as_mut() {
            !set.insert(borrowed_name)
        } else if inline_names[..inline_len].contains(&borrowed_name) {
            true
        } else if inline_len < INLINE_NAMES_CAP {
            inline_names[inline_len] = borrowed_name;
            inline_len += 1;
            false
        } else {
            let mut set =
                HashSet::with_capacity_and_hasher(entries.len(), SeededXxh3Builder::new());
            for &name in &inline_names {
                set.insert(name);
            }
            let dup = !set.insert(borrowed_name);
            overflow_names = Some(set);
            dup
        };
        if is_dup {
            return Err(invalid_tools(
                index,
                format!("duplicates the tool name {:?}", decl.name),
            ));
        }
        declared.push(decl);
    }
    finish_tool_plan_controls(controls, declared, None, allow_response_format)
}

/// Validate the assistant/tool history that a tool request carries.
///
/// A duplicate assistant call id names the same result twice, and a tool
/// message that matches no earlier assistant call has no result slot. Both are
/// malformed conversations, not model output: refuse them before tokenization
/// or any device work. The pre-registered X2/X3 rows require a typed
/// `invalid_request` naming `tool_call_id`.
/// Fast per-call seeded `xxh3` `BuildHasher` for short-lived request string
/// sets (`validate_tool_history`), avoiding SipHash-1-3 overhead on 100+ tool
/// call IDs while remaining randomized per call against hash-flooding.
struct SeededXxh3Builder(u64);

impl SeededXxh3Builder {
    #[inline]
    fn new() -> Self {
        static SEED_BASE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let base = *SEED_BASE.get_or_init(|| {
            use std::hash::{BuildHasher, Hasher};
            std::collections::hash_map::RandomState::new()
                .build_hasher()
                .finish()
        });
        let step = COUNTER
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        Self(base ^ step)
    }
}

struct SeededXxh3Hasher {
    hash: u64,
}

impl std::hash::BuildHasher for SeededXxh3Builder {
    type Hasher = SeededXxh3Hasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        SeededXxh3Hasher { hash: self.0 }
    }
}

impl std::hash::Hasher for SeededXxh3Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        self.hash = xxhash_rust::xxh3::xxh3_64_with_seed(bytes, self.hash);
    }

    #[inline]
    fn write_u8(&mut self, byte: u8) {
        self.hash = (self.hash ^ u64::from(byte)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

pub(crate) fn validate_tool_history(req: &Value) -> Result<(), GrammarRefusal> {
    let Some(messages) = req.get("messages").and_then(Value::as_array) else {
        return Ok(());
    };
    let mut seen: HashSet<&str, SeededXxh3Builder> = HashSet::with_hasher(SeededXxh3Builder::new());
    // Recent call ids from the most recent assistant tool-call turn (always a
    // subset of `seen`), avoiding a SipHash lookup on the common case where
    // tool responses immediately follow the assistant turn that requested them.
    let mut recent: [&str; 4] = [""; 4];
    let mut recent_len: usize = 0;
    for (index, message) in messages.iter().enumerate() {
        let Some(obj) = message.as_object() else {
            continue;
        };
        let mut role: Option<&str> = None;
        let mut tool_calls: Option<&Value> = None;
        let mut tool_call_id: Option<&Value> = None;
        for (k, v) in obj {
            match k.as_str() {
                "role" => role = v.as_str(),
                "tool_calls" => tool_calls = Some(v),
                "tool_call_id" => tool_call_id = Some(v),
                _ => {}
            }
        }
        if role == Some("assistant") {
            if let Some(calls) = tool_calls.and_then(Value::as_array) {
                if seen.is_empty() && !calls.is_empty() {
                    seen.reserve((messages.len() / 2).max(calls.len()));
                }
                recent_len = 0;
                for (call_index, call) in calls.iter().enumerate() {
                    let id = call
                        .as_object()
                        .and_then(|c| c.iter().find(|(k, _)| k.as_str() == "id"))
                        .and_then(|(_, v)| v.as_str());
                    let Some(id) = id else {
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
                    if recent_len < recent.len() {
                        recent[recent_len] = id;
                        recent_len += 1;
                    }
                }
            }
        } else if role == Some("tool") {
            let Some(id) = tool_call_id.and_then(Value::as_str) else {
                return Err(GrammarRefusal::invalid(format!(
                    "messages[{index}].tool_call_id must be a string"
                )));
            };
            if !recent[..recent_len].contains(&id) && !seen.contains(id) {
                return Err(GrammarRefusal::invalid(format!(
                    "messages[{index}].tool_call_id \"{id}\" does not match any earlier \
                     assistant tool call"
                )));
            }
        }
    }
    Ok(())
}

/// Collect all assistant `tool_calls[].id` strings from an already-validated
/// `messages` prefix so multi-turn continuations can validate only newly
/// appended suffix messages without re-scanning history.
pub(crate) fn collect_tool_call_ids(messages: &[Value]) -> HashSet<Box<str>> {
    let mut seen: HashSet<Box<str>> = HashSet::new();
    for message in messages {
        let Some(obj) = message.as_object() else {
            continue;
        };
        let mut is_assistant = false;
        let mut tool_calls: Option<&Value> = None;
        for (k, v) in obj {
            match k.as_str() {
                "role" => is_assistant = v.as_str() == Some("assistant"),
                "tool_calls" => tool_calls = Some(v),
                _ => {}
            }
        }
        if is_assistant {
            if let Some(calls) = tool_calls.and_then(Value::as_array) {
                for call in calls {
                    if let Some(id) = call
                        .as_object()
                        .and_then(|c| c.iter().find(|(k, _)| k.as_str() == "id"))
                        .and_then(|(_, v)| v.as_str())
                    {
                        seen.insert(id.into());
                    }
                }
            }
        }
    }
    seen
}

/// Validate only the uncached `suffix` of a `messages` array starting at
/// `index_offset`, given the complete set of assistant `tool_calls[].id`
/// values already validated in `0..index_offset`.
///
/// Returns the newly declared assistant `tool_calls[].id` values in `suffix`
/// so callers can extend the cached ID set on continuation without rescanning
/// the prefix.
pub(crate) fn validate_tool_history_suffix(
    prefix_seen: &HashSet<Box<str>>,
    index_offset: usize,
    suffix: &[Value],
) -> Result<Vec<Box<str>>, GrammarRefusal> {
    const INLINE_SUFFIX_CAP: usize = 8;
    let mut new_ids: Vec<Box<str>> = Vec::new();
    let mut inline_seen: [&str; INLINE_SUFFIX_CAP] = [""; INLINE_SUFFIX_CAP];
    let mut inline_len = 0usize;
    let mut overflow_seen: Option<HashSet<&str, SeededXxh3Builder>> = None;
    for (offset, message) in suffix.iter().enumerate() {
        let index = index_offset + offset;
        let Some(obj) = message.as_object() else {
            continue;
        };
        let mut role: Option<&str> = None;
        let mut tool_calls: Option<&Value> = None;
        let mut tool_call_id: Option<&Value> = None;
        for (k, v) in obj {
            match k.as_str() {
                "role" => role = v.as_str(),
                "tool_calls" => tool_calls = Some(v),
                "tool_call_id" => tool_call_id = Some(v),
                _ => {}
            }
        }
        if role == Some("assistant") {
            if let Some(calls) = tool_calls.and_then(Value::as_array) {
                for (call_index, call) in calls.iter().enumerate() {
                    let id = call
                        .as_object()
                        .and_then(|c| c.iter().find(|(k, _)| k.as_str() == "id"))
                        .and_then(|(_, v)| v.as_str());
                    let Some(id) = id else {
                        return Err(GrammarRefusal::invalid(format!(
                            "messages[{index}].tool_calls[{call_index}].id must be a string"
                        )));
                    };
                    if id.is_empty() {
                        return Err(GrammarRefusal::invalid(format!(
                            "messages[{index}].tool_calls[{call_index}].id must be nonempty"
                        )));
                    }
                    let dup_in_suffix = if let Some(set) = overflow_seen.as_mut() {
                        !set.insert(id)
                    } else if inline_seen[..inline_len].contains(&id) {
                        true
                    } else if inline_len < INLINE_SUFFIX_CAP {
                        inline_seen[inline_len] = id;
                        inline_len += 1;
                        false
                    } else {
                        let mut set = HashSet::with_capacity_and_hasher(
                            INLINE_SUFFIX_CAP * 2,
                            SeededXxh3Builder::new(),
                        );
                        for &existing in &inline_seen {
                            set.insert(existing);
                        }
                        let dup = !set.insert(id);
                        overflow_seen = Some(set);
                        dup
                    };
                    if prefix_seen.contains(id) || dup_in_suffix {
                        return Err(GrammarRefusal::invalid(format!(
                            "messages[{index}].tool_calls[{call_index}] duplicates \
                             tool_call_id \"{id}\""
                        )));
                    }
                    new_ids.push(id.into());
                }
            }
        } else if role == Some("tool") {
            let Some(id) = tool_call_id.and_then(Value::as_str) else {
                return Err(GrammarRefusal::invalid(format!(
                    "messages[{index}].tool_call_id must be a string"
                )));
            };
            let in_suffix = if let Some(set) = overflow_seen.as_ref() {
                set.contains(id)
            } else {
                inline_seen[..inline_len].contains(&id)
            };
            if !in_suffix && !prefix_seen.contains(id) {
                return Err(GrammarRefusal::invalid(format!(
                    "messages[{index}].tool_call_id \"{id}\" does not match any earlier \
                     assistant tool call"
                )));
            }
        }
    }
    Ok(new_ids)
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
                "arguments": plan.parameters(decl),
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
                "description": decl.description.as_deref(),
                "parameters": plan.parameters(decl),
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

    /// Deep-clone a freshly admitted grammar lane so peer TP ranks share a
    /// `BatchPrepCache` entry while each rank advances an independent parser.
    pub(crate) fn clone_fresh(&self) -> Self {
        Self {
            request: self.request.deep_clone(),
            mask: self.mask.clone(),
            complete: self.complete,
        }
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

fn is_sampling_graph(
    graphs: &[ember_core::GraphContract],
    graph: &ember_core::GraphContract,
    dual_mode: bool,
) -> bool {
    if ember_core::is_cp_decode_graph_name(&graph.name) {
        dual_mode && matches!(graph.kind, 5 | 8 | 12)
    } else if dual_mode && ember_core::is_narrow_graph_name(&graph.name) {
        match graph.kind {
            4 | 14 => crate::contract_stage::is_narrow_ladder_prefill(graphs, graph),
            5 | 8 | 12 => true,
            _ => false,
        }
    } else if ember_core::is_served_graph_name(&graph.name) {
        match graph.kind {
            4 | 14 => crate::contract_stage::is_sampling_prefill(graphs, graph),
            5 | 8 | 12 => true,
            _ => false,
        }
    } else {
        false
    }
}

/// Decide the package's grammar support at boot, optionally consuming a
/// [`PrebuiltGrammarEngine`] whose background `GrammarEngine::from_package`
/// build was overlapped with boot-time cache mapping and graph validation.
///
/// * no `Facts.f12` -> `None`: unconstrained serving only, grammar requests 400.
/// * valid claim + trio + `mask_words` + a consumer node in **every** sampling
///   graph -> `Some(engine)`.
/// * malformed claim, missing trio, wrong width or missing consumer -> boot
///   error (docs/67 R1), never a silent unconstrained boot.
///
/// `grammar_claim::validate_claim` always runs before any prebuilt engine is
/// inspected or joined, so invalid-claim refusals keep exact precedence.
pub(crate) fn detect(
    session: &mut Session,
    contracts: &PackageContracts,
    namespace: &str,
    prebuilt_engine: &mut Option<crate::serve::boot_overlap::PrebuiltGrammarEngine>,
) -> Result<Option<GrammarBoot>> {
    let meta = session.pkg.metadata_of(&session.man_raw)?;
    let facts = meta.facts()?;
    let Some(claim) = facts.grammar else {
        return Ok(None);
    };
    let dual_mode = meta.parallelism()?.supports_narrow_mode();

    // A terminal export's encoder-only prefill samples nothing: it only runs
    // before a terminal chunk, so it is not a sampling graph and is not
    // required to bind the grammar mask. A CP4 terminal does sample.
    let samples = |graph: &&ember_core::GraphContract| {
        is_sampling_graph(&contracts.model.graphs, graph, dual_mode)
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
    let engine = match prebuilt_engine
        .as_mut()
        .and_then(|prebuilt| prebuilt.take_if_matching(words, &eos_ids))
    {
        Some(result) => result?,
        None => {
            let mut build_engine = || -> Result<GrammarEngine> {
                let tokenizer = session.pkg.read_blob("tokenizer")?;
                GrammarEngine::from_package(&tokenizer, &eos_ids, words)
                    .context("building the grammar engine from the package tokenizer")
            };
            if let Some(world) = crate::rank_group::installed() {
                world.boot_grammar_engine(words, &eos_ids, build_engine)?
            } else {
                build_engine()?
            }
        }
    };
    Ok(Some(GrammarBoot {
        engine,
        mask_words: words,
    }))
}

/// Map a validation verdict to the boot error, keeping the docs/67 message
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
    fn tool_null_optional_fields_match_absent_across_cold_cached_and_render_paths() {
        let omitted = json!({
            "tools": [
                {"type": "function", "function": {"name": "ping"}},
                {
                    "type": "function",
                    "function": {
                        "name": "read",
                        "description": "Read a file",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"]
                        }
                    }
                }
            ]
        });
        let with_nulls = json!({
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "ping",
                        "description": null,
                        "parameters": null,
                        "strict": null
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "read",
                        "description": "Read a file",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"]
                        },
                        "strict": null
                    }
                }
            ]
        });
        let only_null_params = json!({
            "tools": [
                {"type": "function", "function": {"name": "ping", "parameters": null}}
            ]
        });

        let expected = tool_plan(&omitted).unwrap().unwrap();
        let actual = tool_plan(&with_nulls).unwrap().unwrap();
        let admitted = tool_plan_admitted(&with_nulls, true).unwrap().unwrap();
        let cache = NativeSchemaCache::default();
        // Seed cache with omitted form, then verify warm hit on null-carrying form (and reverse).
        let cached_cold = cache.plan(&omitted).unwrap().unwrap();
        let cached_warm = cache.plan(&with_nulls).unwrap().unwrap();
        let cache_rev = NativeSchemaCache::default();
        let rev_cold = cache_rev.plan(&with_nulls).unwrap().unwrap();
        let rev_warm = cache_rev.plan(&omitted).unwrap().unwrap();

        for (label, plan) in [
            ("cold", &actual),
            ("admitted", &admitted),
            ("cached_cold", &cached_cold),
            ("cached_warm", &cached_warm),
            ("rev_cold", &rev_cold),
            ("rev_warm", &rev_warm),
        ] {
            assert_eq!(plan.tools.len(), expected.tools.len(), "{label}");
            for (got, want) in plan.tools.iter().zip(&expected.tools) {
                assert_eq!(got.name, want.name, "{label}");
                assert_eq!(
                    got.parameters_declared, want.parameters_declared,
                    "{label} {}",
                    got.name
                );
                assert_eq!(got.strict, want.strict, "{label} {}", got.name);
                if label != "admitted" {
                    assert_eq!(got.description, want.description, "{label} {}", got.name);
                }
            }
            if label != "admitted" {
                assert_eq!(
                    plan.declarations_json(true),
                    expected.declarations_json(true),
                    "{label} dsml declarations"
                );
                assert_eq!(
                    plan.declarations_json(false),
                    expected.declarations_json(false),
                    "{label} jinja declarations"
                );
            }
        }

        // Neither DSML nor Jinja borrowed render paths may leak `"parameters": null`.
        for dsml in [true, false] {
            assert_eq!(
                actual.render_declarations(&with_nulls, dsml).as_ref(),
                expected.declarations_json(dsml).as_slice(),
                "with_nulls render_declarations dsml={dsml}"
            );
            let single_null = tool_plan(&only_null_params).unwrap().unwrap();
            let rendered = single_null.render_declarations(&only_null_params, dsml);
            assert_eq!(
                rendered.as_ref(),
                single_null.declarations_json(dsml).as_slice(),
                "only_null_params render_declarations dsml={dsml}"
            );
            assert!(
                rendered[0]["function"].get("parameters") != Some(&Value::Null),
                "render_declarations leaked null parameters dsml={dsml}"
            );
        }

        // Non-null wrong types remain strictly rejected on cold and cached paths.
        for (bad, needle) in [
            (
                json!({"tools": [{"type": "function", "function": {"name": "ping", "description": 7}}]}),
                "function.description must be a string",
            ),
            (
                json!({"tools": [{"type": "function", "function": {"name": "ping", "parameters": []}}]}),
                "function.parameters must be an object",
            ),
            (
                json!({"tools": [{"type": "function", "function": {"name": "ping", "strict": "true"}}]}),
                "function.strict must be a boolean",
            ),
        ] {
            assert_eq!(
                tool_plan(&bad).unwrap_err().message,
                format!("tools[0] {needle}")
            );
            assert_eq!(
                cache.plan(&bad).unwrap_err().message,
                format!("tools[0] {needle}")
            );
        }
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
