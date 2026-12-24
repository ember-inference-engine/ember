//! `/v1/responses` types, parsing, validation, output and streaming.
use super::*;

// ---------------------------------------------------------------------------
// /v1/responses
// ---------------------------------------------------------------------------

/// Responses content parts after decoding. Images keep the URL/data string the
/// frontend would fetch or decode; this module does not read image bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResponsesContent {
    Text(String),
    ImageUrl(String),
}

/// The input items Flare renders into a conversation. Reasoning, calls and
/// results stay distinct so the serving layer can order them.
#[derive(Clone, Debug, PartialEq)]
pub enum ResponsesInputItem {
    Message {
        role: String,
        content: Vec<ResponsesContent>,
    },
    FunctionCall {
        call_id: String,
        name: String,
        namespace: Option<String>,
        arguments: Value,
    },
    CustomToolCall {
        call_id: String,
        name: String,
        namespace: Option<String>,
        input: String,
    },
    ToolOutput {
        call_id: String,
        output: Vec<ResponsesContent>,
    },
    CustomToolOutput {
        call_id: String,
        output: Vec<ResponsesContent>,
    },
    Reasoning {
        text: Vec<String>,
    },
}

/// Selected tool behaviour, mapped to Flare's neutral choice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResponsesToolChoice {
    Auto,
    None,
    Required,
    Function(String),
    Custom(String),
    AllowedTools { required: bool, tools: Vec<String> },
}

/// Parsed/validated state of one stateless Responses request.
///
/// `tools` retains the flat wire declarations for response echoing. Admission
/// translates supported functions to chat and checks the package capabilities.
#[derive(Clone, Debug, PartialEq)]
pub struct ResponsesRequest {
    pub instructions: Option<String>,
    pub input: Vec<ResponsesInputItem>,
    pub max_output_tokens: Option<u64>,
    pub stream: bool,
    pub metadata: Value,
    pub parallel_tool_calls: bool,
    pub tool_choice: ResponsesToolChoice,
    pub include: Vec<String>,
    pub top_logprobs: Option<u8>,
    pub logprob_token_ids: Vec<u32>,
    pub return_tokens_as_token_ids: bool,
    pub effort: Option<String>,
    pub tools: Vec<Value>,
    pub text_format: Option<Value>,
}

/// Parse `POST /v1/responses` per Flare's `decode::decode` and
/// `decode::responses_messages`.
///
/// **Statefulness decision:** this surface is stateless. `store: true`,
/// `previous_response_id`, `conversation`, `background`, and automatic
/// truncation are refused; clients replay returned output items. That is the
/// reference behaviour, not a limitation invented here.
pub fn parse_responses(body: &Value) -> Result<ResponsesRequest, ProtocolError> {
    let object = body
        .as_object()
        .ok_or_else(|| ProtocolError::bad_request("request must be a JSON object"))?;
    reject_unsupported(object, &["logit_bias", "guided_json"])?;
    reject_unsupported(
        object,
        &[
            "previous_response_id",
            "conversation",
            "background",
            "store",
        ],
    )?;
    if object
        .get("truncation")
        .is_some_and(|value| !value.is_null() && value != "disabled")
    {
        return Err(ProtocolError::bad_request(
            "automatic truncation is not supported",
        ));
    }
    if object
        .get("service_tier")
        .is_some_and(|value| !value.is_null() && value != "auto" && value != "default")
    {
        return Err(ProtocolError::bad_request(
            "service tiers are not supported",
        ));
    }

    let instructions = match object.get("instructions").filter(|value| !value.is_null()) {
        None => None,
        Some(value) => Some(
            value
                .as_str()
                .ok_or_else(|| ProtocolError::bad_request("instructions must be a string"))?
                .to_string(),
        ),
    };
    let input = parse_responses_input(object.get("input"))?;
    let max_output_tokens = match object
        .get("max_output_tokens")
        .filter(|value| !value.is_null())
    {
        None => None,
        Some(value) => {
            let limit = value.as_u64().ok_or_else(|| {
                ProtocolError::bad_request("output limit must be a nonnegative integer")
            })?;
            if limit == 0 || limit > i32::MAX as u64 {
                return Err(ProtocolError::bad_request(
                    "output limit must be between 1 and 2147483647 tokens",
                ));
            }
            Some(limit)
        }
    };
    let stream = flag(object.get("stream"), "stream")?;
    let metadata = object.get("metadata").cloned().unwrap_or_else(|| json!({}));
    if object.get("logprobs").is_some_and(|value| !value.is_null()) {
        return Err(ProtocolError::bad_request(
            "responses use include and top_logprobs",
        ));
    }
    if object
        .get("prompt_logprobs")
        .is_some_and(|value| !value.is_null())
    {
        return Err(ProtocolError::bad_request(
            "prompt_logprobs requires completions or chat completions",
        ));
    }
    let include = match object.get("include").filter(|value| !value.is_null()) {
        None => Vec::new(),
        Some(value) => value
            .as_array()
            .ok_or_else(|| ProtocolError::bad_request("include must be an array of strings"))?
            .iter()
            .map(|item| {
                item.as_str().map(str::to_string).ok_or_else(|| {
                    ProtocolError::bad_request("include must be an array of strings")
                })
            })
            .collect::<std::result::Result<Vec<String>, ProtocolError>>()?,
    };
    let logprobs_enabled = include
        .iter()
        .any(|item| item == "message.output_text.logprobs");
    let top_logprobs = match object.get("top_logprobs").filter(|value| !value.is_null()) {
        None => None,
        Some(value) => {
            let top = integer_top_logprobs(value, "top_logprobs")?;
            if top > 0 && !logprobs_enabled {
                return Err(ProtocolError::bad_request(
                    "top_logprobs requires include: [\"message.output_text.logprobs\"]",
                ));
            }
            Some(top)
        }
    };
    let logprob_token_ids = parse_logprob_token_ids(object)?;
    let return_tokens_as_token_ids = flag(
        object.get("return_tokens_as_token_ids"),
        "return_tokens_as_token_ids",
    )?;
    if !logprob_token_ids.is_empty() && !logprobs_enabled {
        return Err(ProtocolError::bad_request(
            "logprob_token_ids requires generation logprobs to be enabled",
        ));
    }
    let n = match object.get("n").filter(|value| !value.is_null()) {
        None => 1,
        Some(value) => value
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .filter(|value| *value > 0)
            .ok_or_else(|| ProtocolError::bad_request("n must be positive"))?,
    };
    if n != 1 {
        return Err(ProtocolError::bad_request("n must be 1"));
    }
    validate_best_of(object, n)?;
    let tool_choice = parse_responses_tool_choice(object.get("tool_choice"))?;
    let parallel_tool_calls = flag_default(
        object.get("parallel_tool_calls"),
        "parallel_tool_calls",
        true,
    )?;
    let disable_parallel = disable_parallel_tool_use(object.get("tool_choice"))?;
    let parallel_tool_calls = parallel_tool_calls && !disable_parallel;
    reject_global_controls(object)?;
    let effort = match object
        .get("reasoning")
        .and_then(|reasoning| reasoning.get("effort"))
        .filter(|value| !value.is_null())
    {
        None => None,
        Some(value) => {
            let effort = value.as_str().unwrap_or_default();
            if !["none", "minimal", "low", "medium", "high", "xhigh", "max"].contains(&effort) {
                return Err(ProtocolError::bad_request("unsupported reasoning effort"));
            }
            Some(effort.to_string())
        }
    };
    let tools = validate_responses_tools(object.get("tools"))?;
    validate_responses_tool_choice(&tool_choice, &tools)?;
    let text_format = object
        .get("text")
        .and_then(|text| text.get("format"))
        .filter(|value| !value.is_null())
        .cloned();

    Ok(ResponsesRequest {
        instructions,
        input,
        max_output_tokens,
        stream,
        metadata,
        parallel_tool_calls,
        tool_choice,
        include,
        top_logprobs,
        logprob_token_ids,
        return_tokens_as_token_ids,
        effort,
        tools,
        text_format,
    })
}

fn parse_responses_input(value: Option<&Value>) -> Result<Vec<ResponsesInputItem>, ProtocolError> {
    let value = value
        .filter(|value| !value.is_null())
        .ok_or_else(|| ProtocolError::bad_request("input must be an array"))?;
    if let Some(text) = value.as_str() {
        return Ok(vec![ResponsesInputItem::Message {
            role: "user".into(),
            content: vec![ResponsesContent::Text(text.to_string())],
        }]);
    }
    let items = value
        .as_array()
        .ok_or_else(|| ProtocolError::bad_request("input must be an array"))?;
    items.iter().map(parse_responses_item).collect()
}

fn parse_responses_item(item: &Value) -> Result<ResponsesInputItem, ProtocolError> {
    let kind = match item.get("type") {
        None => "message",
        Some(value) => value
            .as_str()
            .ok_or_else(|| ProtocolError::bad_request("input item type must be a string"))?,
    };
    if !matches!(kind, "function_call" | "custom_tool_call")
        && item.get("namespace").is_some_and(|v| !v.is_null())
    {
        return Err(ProtocolError::bad_request(
            "tool namespaces are not supported",
        ));
    }
    match kind {
        "message" => {
            if ["tool_calls", "function_call", "tool_call_id"]
                .iter()
                .any(|key| item.get(*key).is_some_and(|v| !v.is_null()))
            {
                return Err(ProtocolError::bad_request(
                    "use function_call and function_call_output items for Responses tool history",
                ));
            }
            let role = item
                .get("role")
                .and_then(Value::as_str)
                .filter(|role| ["system", "developer", "user", "assistant", "tool"].contains(role))
                .ok_or_else(|| ProtocolError::bad_request("invalid input role"))?;
            Ok(ResponsesInputItem::Message {
                role: role.to_string(),
                content: parse_responses_parts(item.get("content").unwrap_or(&Value::Null))?,
            })
        }
        "function_call" => {
            let call_id = nonempty_item_string(item, "call_id")?;
            let name = nonempty_item_string(item, "name")?;
            let arguments = parse_tool_arguments(item.get("arguments").unwrap_or(&Value::Null))?;
            Ok(ResponsesInputItem::FunctionCall {
                call_id,
                name,
                namespace: optional_string(item, "namespace")?,
                arguments,
            })
        }
        "custom_tool_call" => Ok(ResponsesInputItem::CustomToolCall {
            call_id: required_string(item, "call_id")?,
            name: required_string(item, "name")?,
            namespace: optional_string(item, "namespace")?,
            input: required_string(item, "input")?,
        }),
        "custom_tool_call_output" => Ok(ResponsesInputItem::CustomToolOutput {
            call_id: required_string(item, "call_id")?,
            output: parse_responses_parts(item.get("output").unwrap_or(&Value::Null))?,
        }),
        "function_call_output" => {
            let output = item.get("output").filter(|v| !v.is_null()).ok_or_else(|| {
                ProtocolError::bad_request("function_call_output requires output")
            })?;
            Ok(ResponsesInputItem::ToolOutput {
                call_id: nonempty_item_string(item, "call_id")?,
                output: parse_responses_parts(output)?,
            })
        }
        "reasoning" => {
            let source = item
                .get("content")
                .and_then(Value::as_array)
                .filter(|content| !content.is_empty())
                .or_else(|| item.get("summary").and_then(Value::as_array));
            let mut text = Vec::new();
            if let Some(source) = source {
                for part in source {
                    let value = required_string(part, "text")?;
                    if !value.is_empty() {
                        text.push(value);
                    }
                }
            }
            if text.is_empty()
                && item
                    .get("encrypted_content")
                    .is_some_and(|value| !value.is_null())
            {
                return Err(ProtocolError::bad_request(
                    "encrypted-only reasoning history cannot be rendered",
                ));
            }
            Ok(ResponsesInputItem::Reasoning { text })
        }
        other => Err(ProtocolError::bad_request(format!(
            "unsupported Responses input item {other}"
        ))),
    }
}

fn nonempty_item_string(item: &Value, field: &str) -> Result<String, ProtocolError> {
    let value = required_string(item, field)?;
    if value.is_empty() {
        return Err(ProtocolError::bad_request(format!(
            "{field} must be nonempty"
        )));
    }
    Ok(value)
}

fn parse_responses_parts(value: &Value) -> Result<Vec<ResponsesContent>, ProtocolError> {
    if value.is_null() {
        return Ok(Vec::new());
    }
    if let Some(text) = value.as_str() {
        return Ok(vec![ResponsesContent::Text(text.to_string())]);
    }
    let parts = value
        .as_array()
        .ok_or_else(|| ProtocolError::bad_request("content must be text or an array"))?;
    parts
        .iter()
        .map(|part| {
            let kind = part
                .get("type")
                .and_then(Value::as_str)
                .ok_or_else(|| ProtocolError::bad_request("type must be a string"))?;
            match kind {
                "text" | "input_text" | "output_text" => {
                    Ok(ResponsesContent::Text(required_string(part, "text")?))
                }
                "image_url" => Ok(ResponsesContent::ImageUrl(required_string(
                    part.get("image_url").unwrap_or(&Value::Null),
                    "url",
                )?)),
                "input_image" => Ok(ResponsesContent::ImageUrl(required_string(
                    part,
                    "image_url",
                )?)),
                other => Err(ProtocolError::bad_request(format!(
                    "unsupported content type {other}"
                ))),
            }
        })
        .collect()
}

pub(crate) fn parse_tool_arguments_fast(value: &Value) -> Result<Value, ProtocolError> {
    parse_tool_arguments(value)
}

fn parse_tool_arguments(value: &Value) -> Result<Value, ProtocolError> {
    let value = if let Some(text) = value.as_str() {
        serde_json::from_str(text).map_err(|error| {
            ProtocolError::bad_request(format!("invalid tool arguments JSON: {error}"))
        })?
    } else {
        value.clone()
    };
    if !value.is_object() {
        return Err(ProtocolError::bad_request(
            "tool arguments must be a JSON object",
        ));
    }
    Ok(value)
}

pub(crate) fn parse_responses_tool_choice_fast(
    value: Option<&Value>,
) -> Result<ResponsesToolChoice, ProtocolError> {
    parse_responses_tool_choice(value)
}

pub(crate) fn disable_parallel_tool_use_fast(value: Option<&Value>) -> Result<bool, ProtocolError> {
    disable_parallel_tool_use(value)
}

fn parse_responses_tool_choice(
    value: Option<&Value>,
) -> Result<ResponsesToolChoice, ProtocolError> {
    let Some(value) = value.filter(|value| !value.is_null()) else {
        return Ok(ResponsesToolChoice::Auto);
    };
    let kind = value.as_str().or_else(|| value.get("type")?.as_str());
    // Refuse unsupported kinds by name, not by an incidental member (e.g.
    // `name` on a custom tool).
    if let Some(kind) = kind {
        if !matches!(
            kind,
            "auto" | "none" | "required" | "function" | "custom" | "allowed_tools"
        ) {
            return Err(ProtocolError::bad_request(format!(
                "unsupported tool_choice type {kind:?}; only function tools are served"
            )));
        }
    }
    if let Some(object) = value.as_object() {
        if let Some(key) = object.keys().find(|key| {
            key.as_str() != "type"
                && key.as_str() != "disable_parallel_tool_use"
                && !(matches!(kind, Some("function" | "custom")) && key.as_str() == "name")
                && !(matches!(kind, Some("allowed_tools"))
                    && matches!(key.as_str(), "mode" | "tools"))
        }) {
            return Err(ProtocolError::bad_request(format!(
                "unsupported tool_choice field {key:?}"
            )));
        }
    }
    match kind {
        Some("auto") => Ok(ResponsesToolChoice::Auto),
        Some("none") => Ok(ResponsesToolChoice::None),
        Some("required") if value.is_string() => Ok(ResponsesToolChoice::Required),
        Some("function") if value.is_object() => Ok(ResponsesToolChoice::Function(
            nonempty_item_string(value, "name")?,
        )),
        Some("custom") if value.is_object() => Ok(ResponsesToolChoice::Custom(
            nonempty_item_string(value, "name")?,
        )),
        Some("allowed_tools") if value.is_object() => parse_responses_allowed_tools(value),
        _ => Err(ProtocolError::bad_request(
            "tool_choice supports auto, none, required, allowed_tools, or a named function",
        )),
    }
}

fn parse_responses_allowed_tools(value: &Value) -> Result<ResponsesToolChoice, ProtocolError> {
    let required = match value.get("mode").and_then(Value::as_str) {
        Some("auto") => false,
        Some("required") => true,
        _ => {
            return Err(ProtocolError::bad_request(
                "tool_choice allowed_tools.mode must be \"auto\" or \"required\"",
            ));
        }
    };
    let Some(items) = value.get("tools").and_then(Value::as_array) else {
        return Err(ProtocolError::bad_request(
            "tool_choice allowed_tools.tools must be a non-empty array",
        ));
    };
    if items.is_empty() {
        return Err(ProtocolError::bad_request(
            "tool_choice allowed_tools.tools must be a non-empty array",
        ));
    }
    let mut tools = Vec::with_capacity(items.len());
    for item in items {
        let Some(obj) = item.as_object() else {
            return Err(ProtocolError::bad_request(
                "tool_choice allowed_tools.tools entries must be objects",
            ));
        };
        if let Some(key) = obj
            .keys()
            .find(|k| !matches!(k.as_str(), "type" | "name"))
        {
            return Err(ProtocolError::bad_request(format!(
                "unsupported tool_choice allowed_tools entry field {key:?}"
            )));
        }
        if obj.get("type").and_then(Value::as_str) != Some("function") {
            return Err(ProtocolError::bad_request(
                "only function tools are supported in tool_choice allowed_tools",
            ));
        }
        let name = nonempty_item_string(item, "name")?;
        if !tools.contains(&name) {
            tools.push(name);
        }
    }
    Ok(ResponsesToolChoice::AllowedTools { required, tools })
}

/// The reference folds `tool_choice.disable_parallel_tool_use` into
/// `parallel_tool_calls`; a non-boolean flag is a 400 even on a string choice.
fn disable_parallel_tool_use(value: Option<&Value>) -> Result<bool, ProtocolError> {
    match value.and_then(Value::as_object) {
        None => Ok(false),
        Some(object) => flag(
            object.get("disable_parallel_tool_use"),
            "disable_parallel_tool_use",
        ),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct DeclaredTool<'a> {
    /// Namespace-qualified name: `namespace__name`, matching `Tool::native_name`.
    name: std::borrow::Cow<'a, str>,
    custom: bool,
}

fn declared_tools(tools: &[Value]) -> Vec<DeclaredTool<'_>> {
    fn collect<'a>(tools: &'a [Value], namespace: Option<&str>, out: &mut Vec<DeclaredTool<'a>>) {
        for tool in tools {
            if tool.get("type").and_then(Value::as_str) == Some("namespace") {
                let name = tool.get("name").and_then(Value::as_str).unwrap_or_default();
                if let Some(children) = tool.get("tools").and_then(Value::as_array) {
                    collect(children, Some(name), out);
                }
            } else {
                let name = tool.get("name").and_then(Value::as_str).unwrap_or_default();
                out.push(DeclaredTool {
                    name: match namespace {
                        Some(namespace) => format!("{namespace}__{name}").into(),
                        None => name.into(),
                    },
                    custom: tool.get("type").and_then(Value::as_str) == Some("custom"),
                });
            }
        }
    }
    let mut declared = Vec::with_capacity(tools.len());
    collect(tools, None, &mut declared);
    declared
}

/// Structural validation only: declared function/custom tools are retained for
/// the grammar/tool lane. Names must be nonempty, unique once namespace-
/// qualified, and function schemas must be objects.
fn validate_responses_tools(value: Option<&Value>) -> Result<Vec<Value>, ProtocolError> {
    let Some(value) = value.filter(|value| !value.is_null()) else {
        return Ok(Vec::new());
    };
    let tools = value
        .as_array()
        .ok_or_else(|| ProtocolError::bad_request("tools must be an array"))?;
    if tools.len() > crate::grammar_serve::MAX_TOOLS {
        return Err(ProtocolError::bad_request(format!(
            "tools declares {} entries; at most {} are accepted",
            tools.len(),
            crate::grammar_serve::MAX_TOOLS
        )));
    }
    for tool in tools {
        validate_responses_tool(tool, true)?;
    }
    Ok(tools.clone())
}

fn validate_responses_tool(tool: &Value, allow_namespace: bool) -> Result<(), ProtocolError> {
    let kind = tool.get("type").and_then(Value::as_str);
    // The reference never checks `strict` on a namespace wrapper, only on the
    // function/custom definitions it contains.
    if kind != Some("namespace") && flag(tool.get("strict"), "strict")? && kind != Some("function")
    {
        return Err(ProtocolError::bad_request(
            "strict tool schemas require constrained tool generation",
        ));
    }
    match kind {
        Some("function") => {
            if required_str(tool, "name")?.is_empty() {
                return Err(ProtocolError::bad_request(
                    "tool names must be nonempty and unambiguous, with object schemas",
                ));
            }
            if tool
                .get("parameters")
                .filter(|parameters| !parameters.is_null())
                .is_some_and(|parameters| !parameters.is_object())
            {
                return Err(ProtocolError::bad_request(
                    "tool names must be nonempty and unambiguous, with object schemas",
                ));
            }
        }
        Some("custom") => {
            if required_str(tool, "name")?.is_empty() {
                return Err(ProtocolError::bad_request(
                    "tool names must be nonempty and unambiguous, with object schemas",
                ));
            }
            validate_custom_tool_format(tool)?;
        }
        Some("namespace") if allow_namespace => {
            required_str(tool, "name")?;
            let nested = tool
                .get("tools")
                .and_then(Value::as_array)
                .ok_or_else(|| ProtocolError::bad_request("namespace tools must be an array"))?;
            for child in nested {
                validate_responses_tool(child, false)?;
            }
        }
        _ => {
            return Err(ProtocolError::bad_request(
                "only client function and text custom tools are supported",
            ));
        }
    }
    Ok(())
}

fn validate_custom_tool_format(tool: &Value) -> Result<(), ProtocolError> {
    let Some(format) = tool.get("format").filter(|value| !value.is_null()) else {
        return Ok(());
    };
    let kind = format.get("type").and_then(Value::as_str);
    if kind == Some("grammar") {
        let syntax = required_str(format, "syntax")?;
        if !matches!(syntax, "lark" | "regex") {
            return Err(ProtocolError::bad_request(
                "custom tool format must be text, Lark, or regex",
            ));
        }
        required_str(format, "definition")?;
        return Ok(());
    }
    if kind == Some("text") {
        return Ok(());
    }
    Err(ProtocolError::bad_request(
        "custom tool format must be text, Lark, or regex",
    ))
}

fn validate_responses_tool_choice(
    choice: &ResponsesToolChoice,
    tools: &[Value],
) -> Result<(), ProtocolError> {
    let declared = declared_tools(tools);
    let mut names = HashSet::with_capacity(declared.len());
    for tool in &declared {
        if !names.insert(tool.name.as_ref()) {
            return Err(ProtocolError::bad_request(
                "tool names must be nonempty and unambiguous, with object schemas",
            ));
        }
    }
    if choice == &ResponsesToolChoice::Required && declared.is_empty() {
        return Err(ProtocolError::bad_request(
            "required tool choice needs at least one tool",
        ));
    }
    match choice {
        ResponsesToolChoice::Function(name) | ResponsesToolChoice::Custom(name) => {
            let selected = declared
                .iter()
                .find(|tool| tool.name == name.as_str())
                .ok_or_else(|| {
                    ProtocolError::bad_request(format!(
                        "selected tool {name:?} is not declared in tools"
                    ))
                })?;
            if selected.custom != matches!(choice, ResponsesToolChoice::Custom(_)) {
                return Err(ProtocolError::bad_request(
                    "tool_choice type must match the selected tool definition",
                ));
            }
        }
        ResponsesToolChoice::AllowedTools { tools, .. } => {
            for name in tools {
                let selected = declared
                    .iter()
                    .find(|tool| tool.name == name.as_str())
                    .ok_or_else(|| {
                        ProtocolError::bad_request(format!(
                            "selected tool {name:?} is not declared in tools"
                        ))
                    })?;
                if selected.custom {
                    return Err(ProtocolError::bad_request(
                        "only function tools are supported in tool_choice allowed_tools",
                    ));
                }
            }
        }
        _ => {}
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Bounded validated Responses tools cache
// ---------------------------------------------------------------------------

const RESPONSES_TOOLS_CACHE_CAP: usize = 16;
const RESPONSES_TOOLS_CACHE_MAX_BYTES: usize = 4 * 1024 * 1024;
const RESPONSES_TOOLS_CACHE_MAX_ENTRY_BYTES: usize = 2 * 1024 * 1024;
const RESPONSES_TOOLS_GHOST_CAP: usize = 64;

/// Validated flat `/v1/responses` tool declarations plus their pre-serialized
/// compact JSON bytes for response echoing. Shared across multi-turn sessions
/// via `Arc` so repeating the same 20–128 tool schemas avoids re-validating,
/// re-cloning, and re-serializing `tools` on every turn and lifecycle event.
pub(crate) struct CachedResponsesTools {
    fingerprint: u64,
    pub(crate) echo_tools: std::sync::Arc<[Value]>,
    pub(crate) echo_tools_json: std::sync::Arc<[u8]>,
    pub(crate) all_functions: bool,
    declared: Box<[(Box<str>, bool)]>,
    charge: usize,
}

struct ResponsesToolsCacheInner {
    entries: Vec<std::sync::Arc<CachedResponsesTools>>,
    total_bytes: usize,
    version: u64,
    ghost_ring: [u64; RESPONSES_TOOLS_GHOST_CAP],
    ghost_next: usize,
    ghost_len: usize,
}

impl ResponsesToolsCacheInner {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
            total_bytes: 0,
            version: 0,
            ghost_ring: [0; RESPONSES_TOOLS_GHOST_CAP],
            ghost_next: 0,
            ghost_len: 0,
        }
    }

    fn saw_ghost(&self, tag: u64) -> bool {
        self.ghost_ring[..self.ghost_len].contains(&tag)
    }

    fn record_ghost(&mut self, tag: u64) {
        self.ghost_ring[self.ghost_next] = tag;
        self.ghost_next = (self.ghost_next + 1) % RESPONSES_TOOLS_GHOST_CAP;
        if self.ghost_len < RESPONSES_TOOLS_GHOST_CAP {
            self.ghost_len += 1;
        }
    }
}

/// One cache instance: the process-wide store behind
/// [`lookup_or_validate_responses_tools`], or a store a test owns outright via
/// [`TestResponsesToolsCache`]. Uses `RwLock` so concurrent `/v1/responses`
/// readers never contend with one another on cache hits or JSON echo lookups.
type ResponsesToolsStore = std::sync::RwLock<ResponsesToolsCacheInner>;

static RESPONSES_TOOLS_CACHE: ResponsesToolsStore =
    std::sync::RwLock::new(ResponsesToolsCacheInner::new());

fn empty_tools_json() -> std::sync::Arc<[u8]> {
    static EMPTY: std::sync::OnceLock<std::sync::Arc<[u8]>> = std::sync::OnceLock::new();
    std::sync::Arc::clone(EMPTY.get_or_init(|| std::sync::Arc::from(b"[]".as_slice())))
}

#[inline]
fn fnv1a_byte(h: u64, b: u8) -> u64 {
    (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
}

#[inline]
fn fnv1a_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Hash a string in O(1) by mixing its exact length plus up to 16 leading and
/// 16 trailing bytes (or the full slice when `<= 32` bytes), keeping
/// fingerprint computation sub-microsecond even on long tool descriptions.
#[inline]
fn fnv1a_str_summary(mut h: u64, s: &str) -> u64 {
    let bytes = s.as_bytes();
    h = fnv1a_bytes(h, &(bytes.len() as u64).to_le_bytes());
    if bytes.len() <= 32 {
        fnv1a_bytes(h, bytes)
    } else {
        h = fnv1a_bytes(h, &bytes[..16]);
        fnv1a_bytes(h, &bytes[bytes.len() - 16..])
    }
}

/// Fast order-sensitive structural fingerprint over a `/v1/responses` `tools`
/// slice: captures tool count, ordered top-level keys, scalar values, string
/// summaries, and ordered `parameters` / `properties` key structure without
/// recursing through arbitrarily deep schema trees. Full equality is always
/// confirmed outside the lock by [`responses_tools_match`] (`same_json`).
fn responses_tools_fingerprint(entries: &[Value]) -> Option<u64> {
    fn hash_slice(entries: &[Value], allow_namespace: bool, mut h: u64) -> Option<u64> {
        h = fnv1a_bytes(h, &(entries.len() as u64).to_le_bytes());
        for tool in entries {
            let obj = tool.as_object()?;
            h = fnv1a_bytes(h, &(obj.len() as u64).to_le_bytes());
            let mut kind: Option<&str> = None;
            let mut name: Option<&str> = None;
            let mut nested: Option<&[Value]> = None;
            for (k, v) in obj {
                h = fnv1a_bytes(h, &(k.len() as u64).to_le_bytes());
                h = fnv1a_bytes(h, k.as_bytes());
                match k.as_str() {
                    "type" => kind = v.as_str(),
                    "name" => name = v.as_str(),
                    "tools" => nested = v.as_array().map(Vec::as_slice),
                    _ => {}
                }
                match v {
                    Value::Null => h = fnv1a_byte(h, 0x01),
                    Value::Bool(b) => {
                        h = fnv1a_byte(h, 0x02);
                        h = fnv1a_byte(h, u8::from(*b));
                    }
                    Value::Number(n) => {
                        h = fnv1a_byte(h, 0x03);
                        if let Some(u) = n.as_u64() {
                            h = fnv1a_byte(h, 0x10);
                            h = fnv1a_bytes(h, &u.to_le_bytes());
                        } else if let Some(i) = n.as_i64() {
                            h = fnv1a_byte(h, 0x11);
                            h = fnv1a_bytes(h, &i.to_le_bytes());
                        } else if let Some(f) = n.as_f64() {
                            h = fnv1a_byte(h, 0x12);
                            h = fnv1a_bytes(h, &f.to_bits().to_le_bytes());
                        }
                    }
                    Value::String(s) => {
                        h = fnv1a_byte(h, 0x04);
                        h = fnv1a_str_summary(h, s);
                    }
                    Value::Array(arr) => {
                        h = fnv1a_byte(h, 0x05);
                        h = fnv1a_bytes(h, &(arr.len() as u64).to_le_bytes());
                    }
                    Value::Object(sub) => {
                        h = fnv1a_byte(h, 0x06);
                        h = fnv1a_bytes(h, &(sub.len() as u64).to_le_bytes());
                        for (sk, sv) in sub {
                            h = fnv1a_bytes(h, &(sk.len() as u64).to_le_bytes());
                            h = fnv1a_bytes(h, sk.as_bytes());
                            match sv {
                                Value::String(s) => {
                                    h = fnv1a_byte(h, 0x14);
                                    h = fnv1a_str_summary(h, s);
                                }
                                Value::Bool(b) => {
                                    h = fnv1a_byte(h, 0x12);
                                    h = fnv1a_byte(h, u8::from(*b));
                                }
                                Value::Array(arr) => {
                                    h = fnv1a_byte(h, 0x15);
                                    h = fnv1a_bytes(h, &(arr.len() as u64).to_le_bytes());
                                }
                                Value::Object(props) => {
                                    h = fnv1a_byte(h, 0x16);
                                    h = fnv1a_bytes(h, &(props.len() as u64).to_le_bytes());
                                    if sk == "properties" {
                                        for (pk, pv) in props {
                                            h = fnv1a_bytes(h, &(pk.len() as u64).to_le_bytes());
                                            h = fnv1a_bytes(h, pk.as_bytes());
                                            if let Some(pobj) = pv.as_object() {
                                                h = fnv1a_bytes(
                                                    h,
                                                    &(pobj.len() as u64).to_le_bytes(),
                                                );
                                                if let Some(pt) =
                                                    pobj.get("type").and_then(Value::as_str)
                                                {
                                                    h = fnv1a_bytes(h, pt.as_bytes());
                                                }
                                            }
                                        }
                                    }
                                }
                                _ => h = fnv1a_byte(h, 0x1f),
                            }
                        }
                    }
                }
            }
            let kind = kind?;
            let _name = name?;
            if kind == "namespace" {
                if !allow_namespace {
                    return None;
                }
                h = hash_slice(nested?, false, h)?;
            }
        }
        Some(h)
    }
    hash_slice(entries, true, 0xcbf2_9ce4_8422_2325)
}

fn responses_tools_match(a: &[Value], b: &[Value]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| crate::prompt_token_cache::same_json(x, y))
}

fn responses_tools_charge(
    entries: &[Value],
    declared: &[(Box<str>, bool)],
    json_len: usize,
) -> usize {
    let values_bytes: usize = entries
        .iter()
        .map(crate::prompt_token_cache::json_bytes)
        .sum();
    let declared_bytes: usize = declared
        .iter()
        .map(|(name, _)| std::mem::size_of::<(Box<str>, bool)>() + name.len())
        .sum();
    values_bytes
        .saturating_add(declared_bytes)
        .saturating_add(json_len)
}

/// Insert or promote `entry` without holding any lock across deep `same_json`
/// comparisons: candidate matching happens outside the lock after a shared
/// `try_read()` snapshot, and the `try_write()` critical section only mutates
/// the 16-entry `Vec` in O(1) when the cache version is unchanged.
fn remember_responses_tools(
    store: &ResponsesToolsStore,
    entry: &std::sync::Arc<CachedResponsesTools>,
) {
    if entry.charge > RESPONSES_TOOLS_CACHE_MAX_ENTRY_BYTES {
        return;
    }
    let mut candidates: [Option<std::sync::Arc<CachedResponsesTools>>; RESPONSES_TOOLS_CACHE_CAP] =
        std::array::from_fn(|_| None);
    let mut count = 0usize;
    let ver_before = {
        let Ok(cache) = store.try_read() else {
            return;
        };
        for item in &cache.entries {
            if item.fingerprint == entry.fingerprint
                && item.echo_tools.len() == entry.echo_tools.len()
            {
                candidates[count] = Some(std::sync::Arc::clone(item));
                count += 1;
            }
        }
        cache.version
    };
    let mut matched: Option<std::sync::Arc<CachedResponsesTools>> = None;
    for cand in candidates.into_iter().take(count).flatten() {
        if responses_tools_match(&cand.echo_tools, &entry.echo_tools) {
            matched = Some(cand);
            break;
        }
    }
    let Ok(mut cache) = store.try_write() else {
        return;
    };
    if let Some(existing) = matched {
        if let Some(pos) = cache
            .entries
            .iter()
            .position(|e| std::sync::Arc::ptr_eq(e, &existing))
        {
            if pos > 0 {
                let item = cache.entries.remove(pos);
                cache.entries.insert(0, item);
                cache.version = cache.version.wrapping_add(1);
            }
        }
        return;
    }
    if cache.version != ver_before {
        // Another writer updated the cache while we compared outside the lock;
        // bail out rather than re-running deep `same_json` inside the write lock.
        return;
    }
    let needs_eviction = cache.entries.len() >= RESPONSES_TOOLS_CACHE_CAP
        || cache.total_bytes.saturating_add(entry.charge) > RESPONSES_TOOLS_CACHE_MAX_BYTES;
    if needs_eviction {
        let ghost_tag =
            entry.fingerprint ^ (entry.charge as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        if !cache.saw_ghost(ghost_tag) {
            cache.record_ghost(ghost_tag);
            cache.version = cache.version.wrapping_add(1);
            return;
        }
        while !cache.entries.is_empty()
            && (cache.entries.len() >= RESPONSES_TOOLS_CACHE_CAP
                || cache.total_bytes.saturating_add(entry.charge) > RESPONSES_TOOLS_CACHE_MAX_BYTES)
        {
            if let Some(evicted) = cache.entries.pop() {
                cache.total_bytes = cache.total_bytes.saturating_sub(evicted.charge);
            }
        }
    }
    if cache.entries.len() < RESPONSES_TOOLS_CACHE_CAP
        && cache.total_bytes.saturating_add(entry.charge) <= RESPONSES_TOOLS_CACHE_MAX_BYTES
    {
        cache.total_bytes += entry.charge;
        cache.entries.insert(0, std::sync::Arc::clone(entry));
        cache.version = cache.version.wrapping_add(1);
    }
}

/// Match `entries` against an already-validated resident menu, promoting it to
/// MRU. Comparison stays outside the lock: readers use a shared `try_read()`,
/// and MRU promotion only acquires `try_write()` when the hit is not already
/// at index 0.
fn cached_responses_tools(
    store: &ResponsesToolsStore,
    entries: &[Value],
    fingerprint: u64,
) -> Option<std::sync::Arc<CachedResponsesTools>> {
    let mut candidates: [Option<(bool, std::sync::Arc<CachedResponsesTools>)>;
        RESPONSES_TOOLS_CACHE_CAP] = std::array::from_fn(|_| None);
    let mut count = 0usize;
    if let Ok(cache) = store.try_read() {
        for (idx, item) in cache.entries.iter().enumerate() {
            if item.fingerprint == fingerprint && item.echo_tools.len() == entries.len() {
                candidates[count] = Some((idx == 0, std::sync::Arc::clone(item)));
                count += 1;
            }
        }
    }
    for slot in candidates.into_iter().take(count) {
        let Some((is_mru, cand)) = slot else {
            continue;
        };
        if responses_tools_match(entries, &cand.echo_tools) {
            if !is_mru {
                if let Ok(mut cache) = store.try_write() {
                    if let Some(pos) = cache
                        .entries
                        .iter()
                        .position(|e| std::sync::Arc::ptr_eq(e, &cand))
                    {
                        if pos > 0 {
                            let item = cache.entries.remove(pos);
                            cache.entries.insert(0, item);
                            cache.version = cache.version.wrapping_add(1);
                        }
                    }
                }
            }
            return Some(cand);
        }
    }
    None
}

/// Validate a nonempty `/v1/responses` `tools` array and return a shared cache
/// entry carrying the flat wire declarations and pre-serialized JSON bytes.
pub(crate) fn lookup_or_validate_responses_tools(
    entries: &[Value],
) -> Result<std::sync::Arc<CachedResponsesTools>, ProtocolError> {
    lookup_or_validate_responses_tools_in(&RESPONSES_TOOLS_CACHE, entries)
}

fn lookup_or_validate_responses_tools_in(
    store: &ResponsesToolsStore,
    entries: &[Value],
) -> Result<std::sync::Arc<CachedResponsesTools>, ProtocolError> {
    if entries.len() > crate::grammar_serve::MAX_TOOLS {
        return Err(ProtocolError::bad_request(format!(
            "tools declares {} entries; at most {} are accepted",
            entries.len(),
            crate::grammar_serve::MAX_TOOLS
        )));
    }
    let fingerprint = responses_tools_fingerprint(entries);
    if let Some(hash) = fingerprint {
        if let Some(cand) = cached_responses_tools(store, entries, hash) {
            return Ok(cand);
        }
    }

    for tool in entries {
        validate_responses_tool(tool, true)?;
    }
    let declared_raw = declared_tools(entries);
    {
        let mut seen: HashSet<&str> = HashSet::with_capacity(declared_raw.len());
        for tool in &declared_raw {
            if !seen.insert(tool.name.as_ref()) {
                return Err(ProtocolError::bad_request(
                    "tool names must be nonempty and unambiguous, with object schemas",
                ));
            }
        }
    }
    let declared: Box<[(Box<str>, bool)]> = declared_raw
        .into_iter()
        .map(|tool| (tool.name.into_owned().into_boxed_str(), tool.custom))
        .collect();
    let all_functions = entries
        .iter()
        .all(|tool| tool.get("type").and_then(Value::as_str) == Some("function"));
    let echo_tools_json: std::sync::Arc<[u8]> = serde_json::to_vec(entries)
        .expect("validated tools serialise to compact JSON")
        .into();
    let charge = responses_tools_charge(entries, &declared, echo_tools_json.len());
    let echo_tools: std::sync::Arc<[Value]> = entries.to_vec().into();
    let entry = std::sync::Arc::new(CachedResponsesTools {
        fingerprint: fingerprint.unwrap_or(0),
        echo_tools,
        echo_tools_json,
        all_functions,
        declared,
        charge,
    });
    if fingerprint.is_some() {
        remember_responses_tools(store, &entry);
    }
    Ok(entry)
}

/// A validated-tools cache a caller owns outright.
///
/// Admission and eviction assertions need an isolated store: this binary's
/// tests run on parallel threads over one process-wide cache, and
/// `serve::responses` clears it, so an assertion against
/// [`RESPONSES_TOOLS_CACHE`] could observe another test's menus (or its reset)
/// between two calls.
#[cfg(test)]
pub(crate) struct TestResponsesToolsCache(ResponsesToolsStore);

#[cfg(test)]
impl TestResponsesToolsCache {
    pub(crate) fn new() -> Self {
        Self(std::sync::RwLock::new(ResponsesToolsCacheInner::new()))
    }

    pub(crate) fn lookup(
        &self,
        entries: &[Value],
    ) -> Result<std::sync::Arc<CachedResponsesTools>, ProtocolError> {
        lookup_or_validate_responses_tools_in(&self.0, entries)
    }

    pub(crate) fn cached_json(
        &self,
        tools: &std::sync::Arc<[Value]>,
    ) -> Option<std::sync::Arc<[u8]>> {
        cached_tools_json_for_arc_in(&self.0, tools)
    }

    pub(crate) fn fingerprint_of(entries: &[Value]) -> Option<u64> {
        responses_tools_fingerprint(entries)
    }
}

/// Validate `tool_choice` against an already-validated and deduplicated tool
/// menu without allocating a `HashSet` or re-walking nested namespaces.
pub(crate) fn validate_cached_tool_choice(
    choice: &ResponsesToolChoice,
    cached: Option<&CachedResponsesTools>,
) -> Result<(), ProtocolError> {
    let declared = cached.map_or(&[][..], |entry| entry.declared.as_ref());
    if choice == &ResponsesToolChoice::Required && declared.is_empty() {
        return Err(ProtocolError::bad_request(
            "required tool choice needs at least one tool",
        ));
    }
    match choice {
        ResponsesToolChoice::Function(name) | ResponsesToolChoice::Custom(name) => {
            let (_, is_custom) = declared
                .iter()
                .find(|(declared_name, _)| declared_name.as_ref() == name.as_str())
                .ok_or_else(|| {
                    ProtocolError::bad_request(format!(
                        "selected tool {name:?} is not declared in tools"
                    ))
                })?;
            if *is_custom != matches!(choice, ResponsesToolChoice::Custom(_)) {
                return Err(ProtocolError::bad_request(
                    "tool_choice type must match the selected tool definition",
                ));
            }
        }
        ResponsesToolChoice::AllowedTools { tools, .. } => {
            for name in tools {
                let (_, is_custom) = declared
                    .iter()
                    .find(|(declared_name, _)| declared_name.as_ref() == name.as_str())
                    .ok_or_else(|| {
                        ProtocolError::bad_request(format!(
                            "selected tool {name:?} is not declared in tools"
                        ))
                    })?;
                if *is_custom {
                    return Err(ProtocolError::bad_request(
                        "only function tools are supported in tool_choice allowed_tools",
                    ));
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Look up pre-serialized compact JSON bytes for a `ResponsesPlan.tools` slice
/// in O(1) via `Arc::ptr_eq`, avoiding re-serialization across lifecycle events.
pub(crate) fn cached_tools_json_for_arc(
    tools: &std::sync::Arc<[Value]>,
) -> Option<std::sync::Arc<[u8]>> {
    cached_tools_json_for_arc_in(&RESPONSES_TOOLS_CACHE, tools)
}

fn cached_tools_json_for_arc_in(
    store: &ResponsesToolsStore,
    tools: &std::sync::Arc<[Value]>,
) -> Option<std::sync::Arc<[u8]>> {
    let cache = store.try_read().ok()?;
    cache
        .entries
        .iter()
        .find(|entry| std::sync::Arc::ptr_eq(&entry.echo_tools, tools))
        .map(|entry| std::sync::Arc::clone(&entry.echo_tools_json))
}

#[cfg(test)]
pub(crate) fn clear_responses_tools_cache() {
    if let Ok(mut cache) = RESPONSES_TOOLS_CACHE.write() {
        cache.entries.clear();
        cache.total_bytes = 0;
        cache.version = cache.version.wrapping_add(1);
        cache.ghost_ring = [0; RESPONSES_TOOLS_GHOST_CAP];
        cache.ghost_next = 0;
        cache.ghost_len = 0;
    }
}

/// One Responses output item, before it is assigned its stable ID.
#[derive(Clone, Debug, PartialEq)]
pub enum ResponsesOutputKind {
    Text {
        text: String,
        logprobs: Option<Value>,
    },
    Reasoning {
        text: String,
    },
    FunctionCall {
        call_id: String,
        name: String,
        namespace: Option<String>,
        arguments: String,
    },
    CustomToolCall {
        call_id: String,
        name: String,
        namespace: Option<String>,
        input: String,
    },
}

/// Item lifecycle. Only `InProgress` hides its content, matching Flare's
/// `Encoder::item` (`incomplete` still carries the partial content).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResponsesItemStatus {
    InProgress,
    Completed,
    Incomplete,
}

impl ResponsesItemStatus {
    fn as_str(self) -> &'static str {
        match self {
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Incomplete => "incomplete",
        }
    }
}

/// Build one Responses output item. The ID is stable for a response:
/// `item_{response_id}_{index}`.
pub fn responses_output_item(
    response_id: &str,
    index: usize,
    status: ResponsesItemStatus,
    kind: &ResponsesOutputKind,
) -> Value {
    output_item_with_id(&format!("item_{response_id}_{index}"), status, kind)
}

fn output_item_with_id(
    item_id: &str,
    status: ResponsesItemStatus,
    kind: &ResponsesOutputKind,
) -> Value {
    let complete = status != ResponsesItemStatus::InProgress;
    let status = status.as_str();
    match kind {
        ResponsesOutputKind::Text { text, logprobs } => {
            let mut part = json!({"type": "output_text", "text": text, "annotations": []});
            if let Some(logprobs) = logprobs {
                part["logprobs"] = logprobs.clone();
            }
            json!({
                "id": item_id,
                "type": "message",
                "role": "assistant",
                "status": status,
                "content": if complete { json!([part]) } else { json!([]) },
            })
        }
        ResponsesOutputKind::Reasoning { text } => json!({
            "id": item_id,
            "type": "reasoning",
            "status": status,
            "summary": [],
            "content": if complete && !text.is_empty() {
                json!([{"type": "reasoning_text", "text": text}])
            } else {
                json!([])
            },
        }),
        ResponsesOutputKind::FunctionCall {
            call_id,
            name,
            namespace,
            arguments,
        } => {
            let mut item = json!({
                "id": item_id,
                "type": "function_call",
                "status": status,
                "call_id": call_id,
                "name": name,
                "arguments": if complete { arguments.as_str() } else { "" },
            });
            if let Some(namespace) = namespace {
                item["namespace"] = json!(namespace);
            }
            item
        }
        ResponsesOutputKind::CustomToolCall {
            call_id,
            name,
            namespace,
            input,
        } => {
            let mut item = json!({
                "id": item_id,
                "type": "custom_tool_call",
                "status": status,
                "call_id": call_id,
                "name": name,
                "input": if complete { input.as_str() } else { "" },
            });
            if let Some(namespace) = namespace {
                item["namespace"] = json!(namespace);
            }
            item
        }
    }
}

/// Response lifecycle. `Failed` requires `error`; the others ignore it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResponsesStatus {
    InProgress,
    Completed,
    Incomplete,
    Failed,
}

impl ResponsesStatus {
    fn as_str(self) -> &'static str {
        match self {
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Incomplete => "incomplete",
            Self::Failed => "failed",
        }
    }
}

/// Typed Responses usage counters for zero-DOM wire serialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResponsesUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cached_tokens: u64,
    pub reasoning_tokens: u64,
}

impl ResponsesUsage {
    /// Serialize directly to compact JSON matching [`responses_usage`]
    /// byte-for-byte.
    pub fn write_json_into(self, out: &mut Vec<u8>) {
        out.extend_from_slice(b"{\"input_tokens\":");
        super::write_u64_ascii(out, self.input_tokens);
        out.extend_from_slice(b",\"output_tokens\":");
        super::write_u64_ascii(out, self.output_tokens);
        out.extend_from_slice(b",\"total_tokens\":");
        super::write_u64_ascii(out, self.input_tokens + self.output_tokens);
        out.extend_from_slice(b",\"input_tokens_details\":{\"cached_tokens\":");
        super::write_u64_ascii(out, self.cached_tokens);
        out.extend_from_slice(b"},\"output_tokens_details\":{\"reasoning_tokens\":");
        super::write_u64_ascii(out, self.reasoning_tokens);
        out.extend_from_slice(b"}}");
    }
}

/// Responses usage. `cached_tokens` lives under `input_tokens_details` and the
/// schema-required `output_tokens_details` reports the generated tokens the
/// output pipeline published as reasoning. Responses always includes that
/// object, including a zero count when no reasoning region was published.
pub fn responses_usage(
    input_tokens: u64,
    output_tokens: u64,
    cached_tokens: u64,
    reasoning_tokens: u64,
) -> Value {
    json!({
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "input_tokens_details": {"cached_tokens": cached_tokens},
        "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
    })
}

fn write_responses_item_id_json(out: &mut Vec<u8>, response_id: &str, index: usize) {
    out.extend_from_slice(b"\"item_");
    super::write_json_str_body(out, response_id);
    out.push(b'_');
    super::write_u64_ascii(out, index as u64);
    out.push(b'"');
}

/// Serialize a `message` (`output_text`) output item directly into `out`,
/// matching [`responses_output_item`] byte-for-byte without intermediate DOMs.
pub fn write_responses_text_item_into(
    out: &mut Vec<u8>,
    response_id: &str,
    index: usize,
    status: ResponsesItemStatus,
    text: &str,
    logprobs: Option<&Value>,
) {
    let complete = status != ResponsesItemStatus::InProgress;
    out.extend_from_slice(b"{\"id\":");
    write_responses_item_id_json(out, response_id, index);
    out.extend_from_slice(b",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"");
    out.extend_from_slice(status.as_str().as_bytes());
    out.extend_from_slice(b"\",\"content\":[");
    if complete {
        out.extend_from_slice(b"{\"type\":\"output_text\",\"text\":");
        super::write_json_str(out, text);
        out.extend_from_slice(b",\"annotations\":[]");
        if let Some(lp) = logprobs {
            out.extend_from_slice(b",\"logprobs\":");
            serde_json::to_writer(&mut *out, lp).expect("logprobs serialises to a byte buffer");
        }
        out.push(b'}');
    }
    out.extend_from_slice(b"]}");
}

/// Serialize a `function_call` output item directly into `out`, matching
/// [`responses_output_item`] byte-for-byte without intermediate DOMs.
#[allow(clippy::too_many_arguments)]
pub fn write_responses_function_call_item_into(
    out: &mut Vec<u8>,
    response_id: &str,
    index: usize,
    status: ResponsesItemStatus,
    call_id: &str,
    name: &str,
    namespace: Option<&str>,
    arguments: &str,
) {
    let complete = status != ResponsesItemStatus::InProgress;
    out.extend_from_slice(b"{\"id\":");
    write_responses_item_id_json(out, response_id, index);
    out.extend_from_slice(b",\"type\":\"function_call\",\"status\":\"");
    out.extend_from_slice(status.as_str().as_bytes());
    out.extend_from_slice(b"\",\"call_id\":");
    super::write_json_str(out, call_id);
    out.extend_from_slice(b",\"name\":");
    super::write_json_str(out, name);
    out.extend_from_slice(b",\"arguments\":");
    if complete {
        super::write_json_str(out, arguments);
    } else {
        out.extend_from_slice(b"\"\"");
    }
    if let Some(ns) = namespace {
        out.extend_from_slice(b",\"namespace\":");
        super::write_json_str(out, ns);
    }
    out.push(b'}');
}

pub(super) fn write_output_item_with_id_into(
    out: &mut Vec<u8>,
    item_id: &str,
    status: ResponsesItemStatus,
    kind: &ResponsesOutputKind,
) {
    let complete = status != ResponsesItemStatus::InProgress;
    let status_bytes = status.as_str().as_bytes();
    out.extend_from_slice(b"{\"id\":");
    super::write_json_str(out, item_id);
    match kind {
        ResponsesOutputKind::Text { text, logprobs } => {
            out.extend_from_slice(b",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"");
            out.extend_from_slice(status_bytes);
            out.extend_from_slice(b"\",\"content\":[");
            if complete {
                out.extend_from_slice(b"{\"type\":\"output_text\",\"text\":");
                super::write_json_str(out, text);
                out.extend_from_slice(b",\"annotations\":[]");
                if let Some(lp) = logprobs {
                    out.extend_from_slice(b",\"logprobs\":");
                    serde_json::to_writer(&mut *out, lp)
                        .expect("logprobs serialises to a byte buffer");
                }
                out.push(b'}');
            }
            out.extend_from_slice(b"]}");
        }
        ResponsesOutputKind::Reasoning { text } => {
            out.extend_from_slice(b",\"type\":\"reasoning\",\"status\":\"");
            out.extend_from_slice(status_bytes);
            out.extend_from_slice(b"\",\"summary\":[],\"content\":[");
            if complete && !text.is_empty() {
                out.extend_from_slice(b"{\"type\":\"reasoning_text\",\"text\":");
                super::write_json_str(out, text);
                out.push(b'}');
            }
            out.extend_from_slice(b"]}");
        }
        ResponsesOutputKind::FunctionCall {
            call_id,
            name,
            namespace,
            arguments,
        } => {
            out.extend_from_slice(b",\"type\":\"function_call\",\"status\":\"");
            out.extend_from_slice(status_bytes);
            out.extend_from_slice(b"\",\"call_id\":");
            super::write_json_str(out, call_id);
            out.extend_from_slice(b",\"name\":");
            super::write_json_str(out, name);
            out.extend_from_slice(b",\"arguments\":");
            if complete {
                super::write_json_str(out, arguments);
            } else {
                out.extend_from_slice(b"\"\"");
            }
            if let Some(ns) = namespace {
                out.extend_from_slice(b",\"namespace\":");
                super::write_json_str(out, ns);
            }
            out.push(b'}');
        }
        ResponsesOutputKind::CustomToolCall {
            call_id,
            name,
            namespace,
            input,
        } => {
            out.extend_from_slice(b",\"type\":\"custom_tool_call\",\"status\":\"");
            out.extend_from_slice(status_bytes);
            out.extend_from_slice(b"\",\"call_id\":");
            super::write_json_str(out, call_id);
            out.extend_from_slice(b",\"name\":");
            super::write_json_str(out, name);
            out.extend_from_slice(b",\"input\":");
            if complete {
                super::write_json_str(out, input);
            } else {
                out.extend_from_slice(b"\"\"");
            }
            if let Some(ns) = namespace {
                out.extend_from_slice(b",\"namespace\":");
                super::write_json_str(out, ns);
            }
            out.push(b'}');
        }
    }
}

fn write_response_head_into(out: &mut Vec<u8>, id: &str, created_at: u64, model: &str) {
    out.extend_from_slice(b"{\"id\":");
    super::write_json_str(out, id);
    out.extend_from_slice(b",\"object\":\"response\",\"created_at\":");
    super::write_u64_ascii(out, created_at);
    out.extend_from_slice(b",\"model\":");
    super::write_json_str(out, model);
    out.extend_from_slice(b",\"status\":");
}

fn write_response_tail_before_tools_into(
    out: &mut Vec<u8>,
    metadata: &Value,
    parallel_tool_calls: bool,
    tool_choice: &ResponsesToolChoice,
) {
    out.extend_from_slice(b",\"store\":false,\"metadata\":");
    if metadata.as_object().is_some_and(Map::is_empty) {
        out.extend_from_slice(b"{}");
    } else {
        serde_json::to_writer(&mut *out, metadata)
            .expect("response metadata serialises to a byte buffer");
    }
    out.extend_from_slice(if parallel_tool_calls {
        b",\"parallel_tool_calls\":true,\"tool_choice\":"
    } else {
        b",\"parallel_tool_calls\":false,\"tool_choice\":"
    });
    match tool_choice {
        ResponsesToolChoice::Auto => out.extend_from_slice(b"\"auto\""),
        ResponsesToolChoice::None => out.extend_from_slice(b"\"none\""),
        ResponsesToolChoice::Required => out.extend_from_slice(b"\"required\""),
        ResponsesToolChoice::Function(name) => {
            out.extend_from_slice(b"{\"type\":\"function\",\"name\":");
            super::write_json_str(out, name);
            out.push(b'}');
        }
        ResponsesToolChoice::Custom(name) => {
            out.extend_from_slice(b"{\"type\":\"custom\",\"name\":");
            super::write_json_str(out, name);
            out.push(b'}');
        }
        ResponsesToolChoice::AllowedTools { required, tools } => {
            out.extend_from_slice(b"{\"type\":\"allowed_tools\",\"mode\":\"");
            out.extend_from_slice(if *required { b"required" } else { b"auto" });
            out.extend_from_slice(b"\",\"tools\":[");
            for (idx, name) in tools.iter().enumerate() {
                if idx > 0 {
                    out.push(b',');
                }
                out.extend_from_slice(b"{\"type\":\"function\",\"name\":");
                super::write_json_str(out, name);
                out.push(b'}');
            }
            out.extend_from_slice(b"]}");
        }
    }
    out.extend_from_slice(b",\"tools\":");
}

const RESPONSE_TEXT_SUFFIX: &[u8] = b",\"text\":{\"format\":{\"type\":\"text\"}}}";

fn resolve_tools_json(tools: Option<&std::sync::Arc<[Value]>>) -> std::sync::Arc<[u8]> {
    let Some(tools) = tools else {
        return empty_tools_json();
    };
    if tools.is_empty() {
        return empty_tools_json();
    }
    cached_tools_json_for_arc(tools).unwrap_or_else(|| {
        serde_json::to_vec(tools.as_ref())
            .expect("response tools serialise to a byte buffer")
            .into()
    })
}

/// Serialize a buffered `/v1/responses` response directly into `out`,
/// matching `serde_json::to_writer(&mut *out, &responses_response(...))`
/// byte-for-byte without constructing intermediate DOM trees or re-serializing
/// cached `tools` schemas.
#[allow(clippy::too_many_arguments)]
pub fn write_responses_response_into<E, F>(
    out: &mut Vec<u8>,
    id: &str,
    created_at: u64,
    model: &str,
    status: ResponsesStatus,
    usage: Option<ResponsesUsage>,
    metadata: &Value,
    parallel_tool_calls: bool,
    tool_choice: &ResponsesToolChoice,
    tools: Option<&std::sync::Arc<[Value]>>,
    error: Option<&Value>,
    write_output: F,
) -> Result<(), E>
where
    F: FnOnce(&mut Vec<u8>) -> Result<(), E>,
{
    let tools_json = resolve_tools_json(tools);
    out.reserve(256 + id.len() + model.len() + tools_json.len());
    write_response_head_into(out, id, created_at, model);
    out.push(b'"');
    out.extend_from_slice(status.as_str().as_bytes());
    out.extend_from_slice(b"\",\"error\":");
    if let Some(error) = error {
        serde_json::to_writer(&mut *out, error).expect("error serialises to a byte buffer");
    } else {
        out.extend_from_slice(b"null");
    }
    if status == ResponsesStatus::Incomplete {
        out.extend_from_slice(
            b",\"incomplete_details\":{\"reason\":\"max_output_tokens\"},\"output\":[",
        );
    } else {
        out.extend_from_slice(b",\"incomplete_details\":null,\"output\":[");
    }
    write_output(out)?;
    out.extend_from_slice(b"],\"usage\":");
    if let Some(usage) = usage {
        usage.write_json_into(out);
    } else {
        out.extend_from_slice(b"null");
    }
    write_response_tail_before_tools_into(out, metadata, parallel_tool_calls, tool_choice);
    out.extend_from_slice(&tools_json);
    out.extend_from_slice(RESPONSE_TEXT_SUFFIX);
    Ok(())
}

/// The `response` object returned by buffered `POST /v1/responses` and carried
/// by every lifecycle SSE event.
pub fn responses_response(
    id: &str,
    created_at: u64,
    model: &str,
    status: ResponsesStatus,
    output: &[Value],
    usage: Option<&Value>,
    metadata: &Value,
    parallel_tool_calls: bool,
    tool_choice: &ResponsesToolChoice,
    tools: &[Value],
    error: Option<&Value>,
) -> Value {
    let incomplete = status == ResponsesStatus::Incomplete;
    let tool_choice = match tool_choice {
        ResponsesToolChoice::Auto => json!("auto"),
        ResponsesToolChoice::None => json!("none"),
        ResponsesToolChoice::Required => json!("required"),
        ResponsesToolChoice::Function(name) => {
            json!({"type": "function", "name": name})
        }
        ResponsesToolChoice::Custom(name) => json!({"type": "custom", "name": name}),
        ResponsesToolChoice::AllowedTools { required, tools } => json!({
            "type": "allowed_tools",
            "mode": if *required { "required" } else { "auto" },
            "tools": tools
                .iter()
                .map(|name| json!({"type": "function", "name": name}))
                .collect::<Vec<_>>(),
        }),
    };
    json!({
        "id": id,
        "object": "response",
        "created_at": created_at,
        "model": model,
        "status": status.as_str(),
        "error": error.cloned().unwrap_or(Value::Null),
        "incomplete_details": if incomplete {
            json!({"reason": "max_output_tokens"})
        } else {
            Value::Null
        },
        "output": output,
        "usage": usage.cloned().unwrap_or(Value::Null),
        "store": false,
        "metadata": metadata,
        "parallel_tool_calls": parallel_tool_calls,
        "tool_choice": tool_choice,
        "tools": tools,
        "text": {"format": {"type": "text"}},
    })
}

/// The terminal Responses event for a final response: `completed`,
/// `incomplete`, or `failed`. Responses streams never use `[DONE]`.
pub fn responses_terminal_event(sequence: u64, response: Value) -> SseFrame {
    let name = match response["status"].as_str() {
        Some("incomplete") => "response.incomplete",
        Some("failed") => "response.failed",
        _ => "response.completed",
    };
    responses_event(name, sequence, json!({"response": response}))
}

#[derive(Clone, Debug)]
struct PreencodedEnvelope {
    /// `{"id":...,"object":"response","created_at":...,"model":...,"status":`
    head: Vec<u8>,
    /// `,"store":false,"metadata":...,"parallel_tool_calls":...,"tool_choice":...,"tools":`
    tail_before_tools: Vec<u8>,
    /// Compact JSON array bytes for `tools` (`[]` or shared cached `Arc<[u8]>`).
    tools_json: std::sync::Arc<[u8]>,
}

/// Items are announced in first-publication order. A native call ordinal is
/// not its output index: a message can precede or separate two calls.
#[derive(Clone, Debug)]
pub struct ResponsesStream {
    id: String,
    items: Vec<StreamItem>,
    text_index: Option<usize>,
    created_at: u64,
    model: String,
    metadata: Value,
    parallel_tool_calls: bool,
    tool_choice: ResponsesToolChoice,
    tools: Option<std::sync::Arc<[Value]>>,
    envelope: Option<PreencodedEnvelope>,
    sequence: u64,
    started: bool,
    finished: bool,
    finished_tool_calls: u32,
    finished_message_text: Option<String>,
    // The serving layer can set the buffered answer before announcing a message.
    pending_text: String,
}

#[derive(Clone, Debug)]
enum StreamItem {
    Open {
        id: String,
        kind: ResponsesOutputKind,
        /// Pre-encoded SSE prefix up to and including `"delta":` for steady-state
        /// text and function-argument deltas, avoiding per-token `serde_json`
        /// reflection and repeated `item_id` escaping.
        delta_prefix: Vec<u8>,
    },
    // Keep exactly the item sent in output_item.done for the terminal response.
    Done(Value),
    /// Direct wire path: pre-serialized compact JSON of the `output_item.done`
    /// item so the terminal response copies it verbatim without building DOMs.
    DoneJson {
        json: Vec<u8>,
        is_function_call: bool,
    },
}

fn build_responses_delta_prefix(id: &str, index: usize, kind: &ResponsesOutputKind) -> Vec<u8> {
    let mut prefix = Vec::with_capacity(96 + id.len());
    match kind {
        ResponsesOutputKind::Text { .. } => {
            prefix.extend_from_slice(b"event: response.output_text.delta\ndata: {\"item_id\":");
            super::write_json_str(&mut prefix, id);
            prefix.extend_from_slice(b",\"output_index\":");
            super::write_u64_ascii(&mut prefix, index as u64);
            prefix.extend_from_slice(b",\"content_index\":0,\"delta\":");
        }
        ResponsesOutputKind::FunctionCall { .. } => {
            prefix.extend_from_slice(
                b"event: response.function_call_arguments.delta\ndata: {\"item_id\":",
            );
            super::write_json_str(&mut prefix, id);
            prefix.extend_from_slice(b",\"output_index\":");
            super::write_u64_ascii(&mut prefix, index as u64);
            prefix.extend_from_slice(b",\"delta\":");
        }
        _ => {}
    }
    prefix
}

/// Shared wire shape of an answer-text or function-arguments delta. In the
/// latter case there is no content part (and thus no content_index).
#[derive(serde::Serialize)]
struct ItemDelta<'a> {
    item_id: &'a str,
    output_index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    content_index: Option<u8>,
    delta: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
}

impl ItemDelta<'_> {
    fn frame(&self) -> SseFrame {
        SseFrame::named(self.kind, json!(self))
    }
}

impl ResponsesStream {
    pub fn new(
        id: impl Into<String>,
        created_at: u64,
        model: impl Into<String>,
        metadata: Value,
        parallel_tool_calls: bool,
        tool_choice: ResponsesToolChoice,
    ) -> Self {
        let id = id.into();
        Self {
            id,
            items: Vec::new(),
            text_index: None,
            created_at,
            model: model.into(),
            metadata,
            parallel_tool_calls,
            tool_choice,
            tools: None,
            envelope: None,
            sequence: 0,
            started: false,
            finished: false,
            finished_tool_calls: 0,
            finished_message_text: None,
            pending_text: String::new(),
        }
    }

    pub fn with_tools(mut self, tools: std::sync::Arc<[Value]>) -> Self {
        self.tools = Some(tools);
        self.envelope = None;
        self
    }

    /// Number of `function_call` items emitted in the finished response.
    pub fn finished_tool_calls(&self) -> u32 {
        self.finished_tool_calls
    }

    /// First `message` output item's text when `tools` is non-empty and the
    /// text contained `<` (the only case where `count_frame_markers` can be
    /// nonzero).
    pub fn finished_message_text(&self) -> Option<&str> {
        self.finished_message_text.as_deref()
    }

    fn ensure_envelope(&mut self) -> &PreencodedEnvelope {
        if self.envelope.is_none() {
            let mut head = Vec::with_capacity(96 + self.id.len() + self.model.len());
            write_response_head_into(&mut head, &self.id, self.created_at, &self.model);
            let mut tail_before_tools = Vec::with_capacity(128);
            write_response_tail_before_tools_into(
                &mut tail_before_tools,
                &self.metadata,
                self.parallel_tool_calls,
                &self.tool_choice,
            );
            let tools_json = resolve_tools_json(self.tools.as_ref());
            self.envelope = Some(PreencodedEnvelope {
                head,
                tail_before_tools,
                tools_json,
            });
        }
        self.envelope.as_ref().expect("envelope initialized")
    }

    pub fn response(
        &self,
        status: ResponsesStatus,
        output: &[Value],
        usage: Option<&Value>,
    ) -> Value {
        responses_response(
            &self.id,
            self.created_at,
            &self.model,
            status,
            output,
            usage,
            &self.metadata,
            self.parallel_tool_calls,
            &self.tool_choice,
            self.tools.as_deref().unwrap_or_default(),
            None,
        )
    }

    /// Replace the accumulated streamed text.
    ///
    /// The serving layer buffers the upstream answer and uses it for the
    /// terminal events, so the `response.output_text.done`, item, and terminal
    /// response all agree with the buffered text even when the deltas were
    /// trimmed or rewritten while streaming.
    pub fn set_text(&mut self, text: impl Into<String>) {
        if let Some(index) = self.text_index {
            if let StreamItem::Open {
                kind: ResponsesOutputKind::Text { text: current, .. },
                ..
            } = &mut self.items[index]
            {
                *current = text.into();
            }
        } else {
            self.pending_text = text.into();
        }
    }

    fn next(&mut self, name: &str, data: Value) -> SseFrame {
        let frame = responses_event(name, self.sequence, data);
        self.sequence += 1;
        frame
    }

    /// `response.created` then `response.in_progress`. The reference sends both
    /// before any content, with the response object in progress.
    pub fn start(&mut self) -> Vec<SseFrame> {
        if self.started {
            return Vec::new();
        }
        self.started = true;
        let response = self.response(ResponsesStatus::InProgress, &[], None);
        vec![
            self.next("response.created", json!({"response": response})),
            self.next(
                "response.in_progress",
                json!({"response": self.response(ResponsesStatus::InProgress, &[], None)}),
            ),
        ]
    }

    /// Direct zero-DOM wire equivalent of [`Self::start`]: writes
    /// `response.created` and `response.in_progress` straight into `out`,
    /// copying the shared pre-serialized envelope and `tools` JSON without
    /// cloning tool schemas or building intermediate DOMs.
    pub fn write_start_into(&mut self, out: &mut Vec<u8>) {
        if self.started {
            return;
        }
        self.started = true;
        let seq_created = self.sequence;
        let seq_in_progress = seq_created + 1;
        self.sequence += 2;
        let env = self.ensure_envelope();
        let resp_est = env.head.len()
            + env.tail_before_tools.len()
            + env.tools_json.len()
            + RESPONSE_TEXT_SUFFIX.len()
            + 80;
        out.reserve(resp_est * 2 + 160);
        out.extend_from_slice(b"event: response.created\ndata: {\"response\":");
        let resp_start = out.len();
        out.extend_from_slice(&env.head);
        out.extend_from_slice(
            b"\"in_progress\",\"error\":null,\"incomplete_details\":null,\"output\":[],\"usage\":null",
        );
        out.extend_from_slice(&env.tail_before_tools);
        out.extend_from_slice(&env.tools_json);
        out.extend_from_slice(RESPONSE_TEXT_SUFFIX);
        let resp_end = out.len();
        out.extend_from_slice(b",\"type\":\"response.created\",\"sequence_number\":");
        super::write_u64_ascii(out, seq_created);
        out.extend_from_slice(b"}\n\nevent: response.in_progress\ndata: {\"response\":");
        out.extend_from_within(resp_start..resp_end);
        out.extend_from_slice(b",\"type\":\"response.in_progress\",\"sequence_number\":");
        super::write_u64_ascii(out, seq_in_progress);
        out.extend_from_slice(b"}\n\n");
    }

    fn open_item(&mut self, kind: ResponsesOutputKind, frames: &mut Vec<SseFrame>) -> usize {
        let index = self.items.len();
        let id = format!("item_{}_{index}", self.id);
        let item = output_item_with_id(&id, ResponsesItemStatus::InProgress, &kind);
        let delta_prefix = build_responses_delta_prefix(&id, index, &kind);
        frames.push(self.next(
            "response.output_item.added",
            json!({"output_index": index, "item": item}),
        ));
        self.items.push(StreamItem::Open {
            id,
            kind,
            delta_prefix,
        });
        index
    }

    fn write_open_item_into(&mut self, kind: ResponsesOutputKind, out: &mut Vec<u8>) -> usize {
        let index = self.items.len();
        let id = format!("item_{}_{index}", self.id);
        let delta_prefix = build_responses_delta_prefix(&id, index, &kind);
        let seq = self.sequence;
        self.sequence += 1;
        out.reserve(192 + id.len());
        out.extend_from_slice(b"event: response.output_item.added\ndata: {\"output_index\":");
        super::write_u64_ascii(out, index as u64);
        out.extend_from_slice(b",\"item\":");
        write_output_item_with_id_into(out, &id, ResponsesItemStatus::InProgress, &kind);
        out.extend_from_slice(b",\"type\":\"response.output_item.added\",\"sequence_number\":");
        super::write_u64_ascii(out, seq);
        out.extend_from_slice(b"}\n\n");
        self.items.push(StreamItem::Open {
            id,
            kind,
            delta_prefix,
        });
        index
    }

    fn open_text(&mut self) -> Vec<SseFrame> {
        let mut frames = self.start();
        if self.text_index.is_none() {
            let kind = ResponsesOutputKind::Text {
                text: std::mem::take(&mut self.pending_text),
                logprobs: None,
            };
            let index = self.open_item(kind, &mut frames);
            self.text_index = Some(index);
            let StreamItem::Open { id, .. } = &self.items[index] else {
                unreachable!("a new message is open");
            };
            let data = json!({
                "item_id": id,
                "output_index": index,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []},
            });
            frames.push(self.next("response.content_part.added", data));
        }
        frames
    }

    fn write_open_text_into(&mut self, out: &mut Vec<u8>) {
        self.write_start_into(out);
        if self.text_index.is_none() {
            let kind = ResponsesOutputKind::Text {
                text: std::mem::take(&mut self.pending_text),
                logprobs: None,
            };
            let index = self.write_open_item_into(kind, out);
            self.text_index = Some(index);
            let StreamItem::Open { id, .. } = &self.items[index] else {
                unreachable!("a new message is open");
            };
            let seq = self.sequence;
            self.sequence += 1;
            out.reserve(224 + id.len());
            out.extend_from_slice(b"event: response.content_part.added\ndata: {\"item_id\":");
            super::write_json_str(out, id);
            out.extend_from_slice(b",\"output_index\":");
            super::write_u64_ascii(out, index as u64);
            out.extend_from_slice(
                b",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]},\"type\":\"response.content_part.added\",\"sequence_number\":",
            );
            super::write_u64_ascii(out, seq);
            out.extend_from_slice(b"}\n\n");
        }
    }

    fn item_delta<'a>(&'a mut self, index: usize, delta: &'a str) -> ItemDelta<'a> {
        let StreamItem::Open { id, kind, .. } = &mut self.items[index] else {
            unreachable!("deltas precede the parser's end event");
        };
        let (buffer, content_index, kind) = match kind {
            ResponsesOutputKind::Text { text, .. } => (text, Some(0), "response.output_text.delta"),
            ResponsesOutputKind::FunctionCall { arguments, .. } => {
                (arguments, None, "response.function_call_arguments.delta")
            }
            _ => unreachable!("only text and function items accept deltas"),
        };
        buffer.push_str(delta);
        let sequence_number = self.sequence;
        self.sequence += 1;
        ItemDelta {
            item_id: id,
            output_index: index,
            content_index,
            delta,
            kind,
            sequence_number,
        }
    }

    fn write_item_delta_into(&mut self, index: usize, delta: &str, out: &mut Vec<u8>) {
        let StreamItem::Open {
            kind, delta_prefix, ..
        } = &mut self.items[index]
        else {
            unreachable!("deltas precede the parser's end event");
        };
        let (buffer, tail): (&mut String, &[u8]) = match kind {
            ResponsesOutputKind::Text { text, .. } => (
                text,
                b",\"type\":\"response.output_text.delta\",\"sequence_number\":",
            ),
            ResponsesOutputKind::FunctionCall { arguments, .. } => (
                arguments,
                b",\"type\":\"response.function_call_arguments.delta\",\"sequence_number\":",
            ),
            _ => unreachable!("only text and function items accept deltas"),
        };
        buffer.push_str(delta);
        let sequence_number = self.sequence;
        self.sequence += 1;
        out.reserve(delta_prefix.len() + delta.len() + tail.len() + 24);
        out.extend_from_slice(delta_prefix);
        super::write_json_str(out, delta);
        out.extend_from_slice(tail);
        super::write_u64_ascii(out, sequence_number);
        out.extend_from_slice(b"}\n\n");
    }

    pub fn delta(&mut self, delta: &str) -> Vec<SseFrame> {
        let mut frames = self.open_text();
        let index = self.text_index.expect("message opened");
        frames.push(self.item_delta(index, delta).frame());
        frames
    }

    /// Steady-state deltas serialize directly into the caller's byte buffer.
    pub fn write_delta_into(&mut self, delta: &str, out: &mut Vec<u8>) {
        if self.text_index.is_none() {
            self.write_open_text_into(out);
        }
        let index = self.text_index.expect("message opened");
        self.write_item_delta_into(index, delta, out);
    }

    pub fn begin_function(&mut self, call_id: &str, name: &str) -> Vec<SseFrame> {
        let mut frames = self.start();
        self.open_item(
            ResponsesOutputKind::FunctionCall {
                call_id: call_id.to_owned(),
                name: name.to_owned(),
                namespace: None,
                arguments: String::new(),
            },
            &mut frames,
        );
        frames
    }

    /// Direct zero-DOM wire equivalent of [`Self::begin_function`].
    pub fn write_begin_function_into(&mut self, call_id: &str, name: &str, out: &mut Vec<u8>) {
        self.write_start_into(out);
        self.write_open_item_into(
            ResponsesOutputKind::FunctionCall {
                call_id: call_id.to_owned(),
                name: name.to_owned(),
                namespace: None,
                arguments: String::new(),
            },
            out,
        );
    }

    fn function_index(&self, call_index: usize) -> usize {
        call_index + usize::from(self.text_index.is_some_and(|text| text <= call_index))
    }

    pub fn function_delta(&mut self, call_index: usize, delta: &str) -> Vec<SseFrame> {
        let index = self.function_index(call_index);
        vec![self.item_delta(index, delta).frame()]
    }

    pub fn write_function_delta_into(&mut self, call_index: usize, delta: &str, out: &mut Vec<u8>) {
        let index = self.function_index(call_index);
        self.write_item_delta_into(index, delta, out);
    }

    /// Close a complete call as soon as the parser recognizes its boundary.
    pub fn end_function(&mut self, call_index: usize) -> Vec<SseFrame> {
        let mut frames = Vec::with_capacity(2);
        self.close_item(
            self.function_index(call_index),
            ResponsesItemStatus::Completed,
            &mut frames,
        );
        frames
    }

    /// Direct zero-DOM wire equivalent of [`Self::end_function`].
    pub fn write_end_function_into(&mut self, call_index: usize, out: &mut Vec<u8>) {
        self.write_close_item_into(
            self.function_index(call_index),
            ResponsesItemStatus::Completed,
            out,
        );
    }

    fn close_item(
        &mut self,
        index: usize,
        status: ResponsesItemStatus,
        frames: &mut Vec<SseFrame>,
    ) {
        let has_tools = self.tools.as_deref().is_some_and(|t| !t.is_empty());
        let StreamItem::Open { id, kind, .. } = &mut self.items[index] else {
            return;
        };
        let item = output_item_with_id(id, status, kind);
        let (event, data) = match kind {
            ResponsesOutputKind::Text { text, .. } => {
                if has_tools
                    && self.finished_message_text.is_none()
                    && text.as_bytes().contains(&b'<')
                {
                    self.finished_message_text = Some(text.clone());
                }
                let mut data = json!({"item_id": id, "output_index": index, "content_index": 0});
                data["text"] = Value::String(std::mem::take(text));
                ("response.output_text.done", data)
            }
            ResponsesOutputKind::FunctionCall {
                name, arguments, ..
            } => {
                let mut data = json!({"item_id": id, "output_index": index});
                data["name"] = Value::String(std::mem::take(name));
                data["arguments"] = Value::String(std::mem::take(arguments));
                ("response.function_call_arguments.done", data)
            }
            _ => unreachable!("only text and function items are opened"),
        };
        frames.push(self.next(event, data));
        if self.text_index == Some(index) {
            frames.push(self.next(
                "response.content_part.done",
                json!({
                    "item_id": item["id"],
                    "output_index": index,
                    "content_index": 0,
                    "part": item["content"][0],
                }),
            ));
        }
        frames.push(self.next(
            "response.output_item.done",
            json!({"output_index": index, "item": item}),
        ));
        self.items[index] = StreamItem::Done(item);
    }

    fn write_close_item_into(
        &mut self,
        index: usize,
        status: ResponsesItemStatus,
        out: &mut Vec<u8>,
    ) {
        let is_text_index = self.text_index == Some(index);
        let has_tools = self.tools.as_deref().is_some_and(|t| !t.is_empty());
        let complete = status != ResponsesItemStatus::InProgress;
        let status_bytes = status.as_str().as_bytes();
        let StreamItem::Open { id, kind, .. } = &mut self.items[index] else {
            return;
        };
        match kind {
            ResponsesOutputKind::Text { text, logprobs } => {
                let seq_done = self.sequence;
                self.sequence += 1;
                out.reserve(256 + id.len() + text.len() * 2);
                out.extend_from_slice(b"event: response.output_text.done\ndata: {\"item_id\":");
                let id_start = out.len();
                super::write_json_str(out, id);
                let id_end = out.len();
                out.extend_from_slice(b",\"output_index\":");
                super::write_u64_ascii(out, index as u64);
                out.extend_from_slice(b",\"content_index\":0,\"text\":");
                let text_start = out.len();
                super::write_json_str(out, text);
                let text_end = out.len();
                out.extend_from_slice(
                    b",\"type\":\"response.output_text.done\",\"sequence_number\":",
                );
                super::write_u64_ascii(out, seq_done);
                out.extend_from_slice(b"}\n\n");

                let mut item_json =
                    Vec::with_capacity(128 + (id_end - id_start) + (text_end - text_start));
                item_json.extend_from_slice(b"{\"id\":");
                item_json.extend_from_slice(&out[id_start..id_end]);
                item_json.extend_from_slice(
                    b",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"",
                );
                item_json.extend_from_slice(status_bytes);
                item_json.extend_from_slice(b"\",\"content\":[");
                let part_start = item_json.len();
                if complete {
                    item_json.extend_from_slice(b"{\"type\":\"output_text\",\"text\":");
                    item_json.extend_from_slice(&out[text_start..text_end]);
                    item_json.extend_from_slice(b",\"annotations\":[]");
                    if let Some(lp) = logprobs {
                        item_json.extend_from_slice(b",\"logprobs\":");
                        serde_json::to_writer(&mut item_json, lp)
                            .expect("logprobs serialises to a byte buffer");
                    }
                    item_json.push(b'}');
                }
                let part_end = item_json.len();
                item_json.extend_from_slice(b"]}");

                if is_text_index {
                    let seq_part = self.sequence;
                    self.sequence += 1;
                    out.extend_from_slice(
                        b"event: response.content_part.done\ndata: {\"item_id\":",
                    );
                    out.extend_from_within(id_start..id_end);
                    out.extend_from_slice(b",\"output_index\":");
                    super::write_u64_ascii(out, index as u64);
                    out.extend_from_slice(b",\"content_index\":0,\"part\":");
                    if part_start < part_end {
                        out.extend_from_slice(&item_json[part_start..part_end]);
                    } else {
                        out.extend_from_slice(b"null");
                    }
                    out.extend_from_slice(
                        b",\"type\":\"response.content_part.done\",\"sequence_number\":",
                    );
                    super::write_u64_ascii(out, seq_part);
                    out.extend_from_slice(b"}\n\n");
                }

                let seq_item = self.sequence;
                self.sequence += 1;
                out.extend_from_slice(
                    b"event: response.output_item.done\ndata: {\"output_index\":",
                );
                super::write_u64_ascii(out, index as u64);
                out.extend_from_slice(b",\"item\":");
                out.extend_from_slice(&item_json);
                out.extend_from_slice(
                    b",\"type\":\"response.output_item.done\",\"sequence_number\":",
                );
                super::write_u64_ascii(out, seq_item);
                out.extend_from_slice(b"}\n\n");

                if has_tools
                    && self.finished_message_text.is_none()
                    && text.as_bytes().contains(&b'<')
                {
                    self.finished_message_text = Some(std::mem::take(text));
                }
                self.items[index] = StreamItem::DoneJson {
                    json: item_json,
                    is_function_call: false,
                };
            }
            ResponsesOutputKind::FunctionCall {
                call_id,
                name,
                namespace,
                arguments,
            } => {
                let seq_done = self.sequence;
                self.sequence += 1;
                out.reserve(256 + id.len() + name.len() + arguments.len() * 2);
                out.extend_from_slice(
                    b"event: response.function_call_arguments.done\ndata: {\"item_id\":",
                );
                let id_start = out.len();
                super::write_json_str(out, id);
                let id_end = out.len();
                out.extend_from_slice(b",\"output_index\":");
                super::write_u64_ascii(out, index as u64);
                out.extend_from_slice(b",\"name\":");
                let name_start = out.len();
                super::write_json_str(out, name);
                let name_end = out.len();
                out.extend_from_slice(b",\"arguments\":");
                let args_start = out.len();
                super::write_json_str(out, arguments);
                let args_end = out.len();
                out.extend_from_slice(
                    b",\"type\":\"response.function_call_arguments.done\",\"sequence_number\":",
                );
                super::write_u64_ascii(out, seq_done);
                out.extend_from_slice(b"}\n\n");

                let mut item_json = Vec::with_capacity(
                    128 + (id_end - id_start)
                        + call_id.len()
                        + (name_end - name_start)
                        + (args_end - args_start),
                );
                item_json.extend_from_slice(b"{\"id\":");
                item_json.extend_from_slice(&out[id_start..id_end]);
                item_json.extend_from_slice(b",\"type\":\"function_call\",\"status\":\"");
                item_json.extend_from_slice(status_bytes);
                item_json.extend_from_slice(b"\",\"call_id\":");
                super::write_json_str(&mut item_json, call_id);
                item_json.extend_from_slice(b",\"name\":");
                item_json.extend_from_slice(&out[name_start..name_end]);
                item_json.extend_from_slice(b",\"arguments\":");
                if complete {
                    item_json.extend_from_slice(&out[args_start..args_end]);
                } else {
                    item_json.extend_from_slice(b"\"\"");
                }
                if let Some(ns) = namespace {
                    item_json.extend_from_slice(b",\"namespace\":");
                    super::write_json_str(&mut item_json, ns);
                }
                item_json.push(b'}');

                let seq_item = self.sequence;
                self.sequence += 1;
                out.extend_from_slice(
                    b"event: response.output_item.done\ndata: {\"output_index\":",
                );
                super::write_u64_ascii(out, index as u64);
                out.extend_from_slice(b",\"item\":");
                out.extend_from_slice(&item_json);
                out.extend_from_slice(
                    b",\"type\":\"response.output_item.done\",\"sequence_number\":",
                );
                super::write_u64_ascii(out, seq_item);
                out.extend_from_slice(b"}\n\n");

                self.items[index] = StreamItem::DoneJson {
                    json: item_json,
                    is_function_call: true,
                };
            }
            _ => unreachable!("only text and function items are opened"),
        }
    }

    /// A capped or failed turn does not turn an open function into an
    /// executable call. Already completed items retain their status.
    pub fn finish(
        &mut self,
        status: ResponsesStatus,
        usage: Option<&Value>,
        error: Option<Value>,
    ) -> Vec<SseFrame> {
        if self.finished {
            return Vec::new();
        }
        let mut frames = self.start();
        if self.items.is_empty() || !self.pending_text.is_empty() {
            frames.extend(self.open_text());
        }
        for index in 0..self.items.len() {
            let item_status = match status {
                ResponsesStatus::Incomplete => ResponsesItemStatus::Incomplete,
                ResponsesStatus::Failed if self.text_index != Some(index) => {
                    ResponsesItemStatus::Incomplete
                }
                _ => ResponsesItemStatus::Completed,
            };
            self.close_item(index, item_status, &mut frames);
        }
        let mut tool_calls = 0u32;
        let output = self
            .items
            .drain(..)
            .map(|item| match item {
                StreamItem::Done(value) => {
                    if value["type"] == "function_call" {
                        tool_calls = tool_calls.saturating_add(1);
                    }
                    value
                }
                StreamItem::DoneJson {
                    json,
                    is_function_call,
                } => {
                    if is_function_call {
                        tool_calls = tool_calls.saturating_add(1);
                    }
                    serde_json::from_slice(&json).expect("direct wire item is valid JSON")
                }
                StreamItem::Open { .. } => unreachable!("all items have finished"),
            })
            .collect();
        self.finished_tool_calls = tool_calls;
        let mut response = self.response(status, &[], usage);
        response["output"] = Value::Array(output);
        if let Some(error) = error {
            response["error"] = error;
        }
        frames.push(responses_terminal_event(self.sequence, response));
        self.sequence += 1;
        self.finished = true;
        frames
    }

    /// Direct zero-DOM wire equivalent of [`Self::finish`] for completed or
    /// incomplete turns.
    pub fn write_finish_into(
        &mut self,
        status: ResponsesStatus,
        usage: Option<ResponsesUsage>,
        out: &mut Vec<u8>,
    ) {
        self.write_finish_with_error_into(status, usage, None, out);
    }

    /// Direct zero-DOM wire equivalent of [`Self::finish`] supporting an
    /// optional failure `error` payload.
    pub fn write_finish_with_error_into(
        &mut self,
        status: ResponsesStatus,
        usage: Option<ResponsesUsage>,
        error: Option<&Value>,
        out: &mut Vec<u8>,
    ) {
        if self.finished {
            return;
        }
        self.write_start_into(out);
        if self.items.is_empty() || !self.pending_text.is_empty() {
            self.write_open_text_into(out);
        }
        for index in 0..self.items.len() {
            let item_status = match status {
                ResponsesStatus::Incomplete => ResponsesItemStatus::Incomplete,
                ResponsesStatus::Failed if self.text_index != Some(index) => {
                    ResponsesItemStatus::Incomplete
                }
                _ => ResponsesItemStatus::Completed,
            };
            self.write_close_item_into(index, item_status, out);
        }
        let event_name: &[u8] = match status {
            ResponsesStatus::Incomplete => b"response.incomplete",
            ResponsesStatus::Failed => b"response.failed",
            ResponsesStatus::Completed | ResponsesStatus::InProgress => b"response.completed",
        };
        let seq = self.sequence;
        self.sequence += 1;
        let items = std::mem::take(&mut self.items);
        let env = self.ensure_envelope();
        let output_est: usize = items
            .iter()
            .map(|item| match item {
                StreamItem::DoneJson { json, .. } => json.len() + 1,
                StreamItem::Done(_) => 128,
                StreamItem::Open { .. } => 0,
            })
            .sum();
        out.reserve(
            env.head.len()
                + env.tail_before_tools.len()
                + env.tools_json.len()
                + RESPONSE_TEXT_SUFFIX.len()
                + output_est
                + 256,
        );
        out.extend_from_slice(b"event: ");
        out.extend_from_slice(event_name);
        out.extend_from_slice(b"\ndata: {\"response\":");
        out.extend_from_slice(&env.head);
        out.push(b'"');
        out.extend_from_slice(status.as_str().as_bytes());
        out.extend_from_slice(b"\",\"error\":");
        if let Some(error) = error {
            serde_json::to_writer(&mut *out, error).expect("error serialises to a byte buffer");
        } else {
            out.extend_from_slice(b"null");
        }
        if status == ResponsesStatus::Incomplete {
            out.extend_from_slice(
                b",\"incomplete_details\":{\"reason\":\"max_output_tokens\"},\"output\":[",
            );
        } else {
            out.extend_from_slice(b",\"incomplete_details\":null,\"output\":[");
        }
        let mut tool_calls = 0u32;
        for (i, item) in items.into_iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            match item {
                StreamItem::DoneJson {
                    json,
                    is_function_call,
                } => {
                    if is_function_call {
                        tool_calls = tool_calls.saturating_add(1);
                    }
                    out.extend_from_slice(&json);
                }
                StreamItem::Done(value) => {
                    if value["type"] == "function_call" {
                        tool_calls = tool_calls.saturating_add(1);
                    }
                    serde_json::to_writer(&mut *out, &value)
                        .expect("stream item serialises to a byte buffer");
                }
                StreamItem::Open { .. } => unreachable!("all items have finished"),
            }
        }
        out.extend_from_slice(b"],\"usage\":");
        if let Some(usage) = usage {
            usage.write_json_into(out);
        } else {
            out.extend_from_slice(b"null");
        }
        out.extend_from_slice(&env.tail_before_tools);
        out.extend_from_slice(&env.tools_json);
        out.extend_from_slice(RESPONSE_TEXT_SUFFIX);
        out.extend_from_slice(b",\"type\":\"");
        out.extend_from_slice(event_name);
        out.extend_from_slice(b"\",\"sequence_number\":");
        super::write_u64_ascii(out, seq);
        out.extend_from_slice(b"}\n\n");
        self.finished_tool_calls = tool_calls;
        self.finished = true;
    }
}
