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
}

/// Parsed/validated state of one stateless Responses request.
///
/// `tools` and `text_format` are retained verbatim: tool execution and
/// structured-output masks are another lane. Everything else is validated.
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
    let kind = item
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("message");
    match kind {
        "message" => {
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
            let call_id = required_string(item, "call_id")?;
            let name = required_string(item, "name")?;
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
        "function_call_output" | "custom_tool_call_output" => Ok(ResponsesInputItem::ToolOutput {
            call_id: required_string(item, "call_id")?,
            output: parse_responses_parts(item.get("output").unwrap_or(&Value::Null))?,
        }),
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

fn parse_responses_tool_choice(
    value: Option<&Value>,
) -> Result<ResponsesToolChoice, ProtocolError> {
    let Some(value) = value.filter(|value| !value.is_null()) else {
        return Ok(ResponsesToolChoice::Auto);
    };
    if value == "auto" || value.get("type").and_then(Value::as_str) == Some("auto") {
        Ok(ResponsesToolChoice::Auto)
    } else if value == "none" || value.get("type").and_then(Value::as_str) == Some("none") {
        Ok(ResponsesToolChoice::None)
    } else if value == "required" {
        Ok(ResponsesToolChoice::Required)
    } else if value.get("type").and_then(Value::as_str) == Some("function") {
        Ok(ResponsesToolChoice::Function(required_string(
            value, "name",
        )?))
    } else if value.get("type").and_then(Value::as_str) == Some("custom") {
        Ok(ResponsesToolChoice::Custom(required_string(value, "name")?))
    } else {
        Err(ProtocolError::bad_request(
            "tool_choice supports auto, none, required (Anthropic any), or a named tool",
        ))
    }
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
struct DeclaredTool {
    /// Namespace-qualified name: `namespace__name`, matching `Tool::native_name`.
    name: String,
    custom: bool,
}

fn declared_tools(tools: &[Value]) -> Vec<DeclaredTool> {
    fn collect(tools: &[Value], namespace: Option<&str>, out: &mut Vec<DeclaredTool>) {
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
                        Some(namespace) => format!("{namespace}__{name}"),
                        None => name.to_string(),
                    },
                    custom: tool.get("type").and_then(Value::as_str) == Some("custom"),
                });
            }
        }
    }
    let mut declared = Vec::new();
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
    for tool in tools {
        validate_responses_tool(tool, true)?;
    }
    let mut names = HashSet::new();
    for tool in declared_tools(tools) {
        if tool.name.is_empty() || !names.insert(tool.name) {
            return Err(ProtocolError::bad_request(
                "tool names must be nonempty and unambiguous, with object schemas",
            ));
        }
    }
    Ok(tools.clone())
}

fn validate_responses_tool(tool: &Value, allow_namespace: bool) -> Result<(), ProtocolError> {
    let kind = tool.get("type").and_then(Value::as_str);
    // The reference never checks `strict` on a namespace wrapper, only on the
    // function/custom definitions it contains.
    if kind != Some("namespace") && flag(tool.get("strict"), "strict")? {
        return Err(ProtocolError::bad_request(
            "strict tool schemas require constrained tool generation",
        ));
    }
    match kind {
        Some("function") => {
            if required_string(tool, "name")?.is_empty() {
                return Err(ProtocolError::bad_request(
                    "tool names must be nonempty and unambiguous, with object schemas",
                ));
            }
            if tool
                .get("parameters")
                .is_some_and(|parameters| !parameters.is_object())
            {
                return Err(ProtocolError::bad_request(
                    "tool names must be nonempty and unambiguous, with object schemas",
                ));
            }
        }
        Some("custom") => {
            if required_string(tool, "name")?.is_empty() {
                return Err(ProtocolError::bad_request(
                    "tool names must be nonempty and unambiguous, with object schemas",
                ));
            }
            validate_custom_tool_format(tool)?;
        }
        Some("namespace") if allow_namespace => {
            required_string(tool, "name")?;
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
    if format.get("type").and_then(Value::as_str) == Some("grammar") {
        let syntax = required_string(format, "syntax")?;
        if !["lark", "regex"].contains(&syntax.as_str()) {
            return Err(ProtocolError::bad_request(
                "custom tool format must be text, Lark, or regex",
            ));
        }
        required_string(format, "definition")?;
        return Ok(());
    }
    if format.get("type").and_then(Value::as_str) == Some("text") {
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
    if choice == &ResponsesToolChoice::Required && declared.is_empty() {
        return Err(ProtocolError::bad_request(
            "required tool choice needs at least one tool",
        ));
    }
    let name = match choice {
        ResponsesToolChoice::Function(name) | ResponsesToolChoice::Custom(name) => {
            Some(name.as_str())
        }
        _ => None,
    };
    if let Some(name) = name {
        let selected = declared
            .iter()
            .find(|tool| tool.name == name)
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
    Ok(())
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
    let item_id = format!("item_{response_id}_{index}");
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
            "content": if complete {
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
        "tools": [],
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

/// The buffered and streamed Responses lifecycle for one text output item.
///
/// This mirrors the reference encoder's `start`/`change`/`finish` path
/// (`helios/src/server/protocol/encode.rs:201-208`, `:243-296`, `:330-430`,
/// `:578-587`): two opening events, one message item, text deltas, the done
/// events, then exactly one terminal event. It produces frames only; the
/// serving layer owns the socket and the timestamps.
#[derive(Clone, Debug)]
pub struct ResponsesStream {
    id: String,
    created_at: u64,
    model: String,
    metadata: Value,
    parallel_tool_calls: bool,
    tool_choice: ResponsesToolChoice,
    sequence: u64,
    started: bool,
    item_started: bool,
    text: String,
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
        Self {
            id: id.into(),
            created_at,
            model: model.into(),
            metadata,
            parallel_tool_calls,
            tool_choice,
            sequence: 0,
            started: false,
            item_started: false,
            text: String::new(),
        }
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
        self.text = text.into();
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

    /// One text delta. The first delta also announces the message item and its
    /// output-text content part, so a stream that produces no text still has a
    /// well-formed item before its terminal event.
    pub fn delta(&mut self, delta: &str) -> Vec<SseFrame> {
        let mut frames = self.start();
        let item_id = format!("item_{}_0", self.id);
        if !self.item_started {
            self.item_started = true;
            let item = responses_output_item(
                &self.id,
                0,
                ResponsesItemStatus::InProgress,
                &ResponsesOutputKind::Text {
                    text: String::new(),
                    logprobs: None,
                },
            );
            frames.push(self.next(
                "response.output_item.added",
                json!({"output_index": 0, "item": item}),
            ));
            frames.push(self.next(
                "response.content_part.added",
                json!({
                    "item_id": item_id,
                    "output_index": 0,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                }),
            ));
        }
        self.text.push_str(delta);
        frames.push(self.next(
            "response.output_text.delta",
            json!({
                "item_id": item_id,
                "output_index": 0,
                "content_index": 0,
                "delta": delta,
            }),
        ));
        frames
    }

    /// Finish the item, then the response. `status` must be `Completed`,
    /// `Incomplete`, or `Failed`; `error` is carried only when failed.
    pub fn finish(
        &mut self,
        status: ResponsesStatus,
        usage: Option<&Value>,
        error: Option<Value>,
    ) -> Vec<SseFrame> {
        let mut frames = self.start();
        let item_id = format!("item_{}_0", self.id);
        if !self.item_started {
            self.item_started = true;
            frames.extend(self.empty_item());
        }
        let item_status = match status {
            ResponsesStatus::Incomplete => ResponsesItemStatus::Incomplete,
            _ => ResponsesItemStatus::Completed,
        };
        let item_kind = ResponsesOutputKind::Text {
            text: self.text.clone(),
            logprobs: None,
        };
        let item = responses_output_item(&self.id, 0, item_status, &item_kind);
        frames.push(self.next(
            "response.output_text.done",
            json!({
                "item_id": item_id,
                "output_index": 0,
                "content_index": 0,
                "text": self.text,
            }),
        ));
        frames.push(self.next(
            "response.content_part.done",
            json!({
                "item_id": item_id,
                "output_index": 0,
                "content_index": 0,
                "part": item["content"][0],
            }),
        ));
        frames.push(self.next(
            "response.output_item.done",
            json!({"output_index": 0, "item": item}),
        ));
        let output = [item];
        let mut response = self.response(status, &output, usage);
        if let Some(error) = error {
            response["error"] = error;
        }
        frames.push(responses_terminal_event(self.sequence, response));
        self.sequence += 1;
        frames
    }

    fn empty_item(&mut self) -> Vec<SseFrame> {
        let item_id = format!("item_{}_0", self.id);
        let item = responses_output_item(
            &self.id,
            0,
            ResponsesItemStatus::InProgress,
            &ResponsesOutputKind::Text {
                text: String::new(),
                logprobs: None,
            },
        );
        vec![
            self.next(
                "response.output_item.added",
                json!({"output_index": 0, "item": item}),
            ),
            self.next(
                "response.content_part.added",
                json!({
                    "item_id": item_id,
                    "output_index": 0,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                }),
            ),
        ]
    }
}
