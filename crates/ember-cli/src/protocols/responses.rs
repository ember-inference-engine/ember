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
    let kind = value.as_str().or_else(|| value.get("type")?.as_str());
    // Refuse unsupported kinds by name, not by an incidental member (e.g.
    // `name` on a custom tool, or `tools` on an allowed-tools filter).
    if let Some(kind) = kind {
        if !matches!(kind, "auto" | "none" | "required" | "function" | "custom") {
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
        _ => Err(ProtocolError::bad_request(
            "tool_choice supports auto, none, required, or a named function",
        )),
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
    sequence: u64,
    started: bool,
    finished: bool,
    // The serving layer can set the buffered answer before announcing a message.
    pending_text: String,
}

#[derive(Clone, Debug)]
enum StreamItem {
    Open {
        id: String,
        kind: ResponsesOutputKind,
    },
    // Keep exactly the item sent in output_item.done for the terminal response.
    Done(Value),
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

    fn write_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(b"event: ");
        out.extend_from_slice(self.kind.as_bytes());
        out.extend_from_slice(b"\ndata: ");
        serde_json::to_writer(&mut *out, self)
            .expect("a Responses delta serialises into a byte buffer");
        out.extend_from_slice(b"\n\n");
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
            sequence: 0,
            started: false,
            finished: false,
            pending_text: String::new(),
        }
    }

    pub fn with_tools(mut self, tools: std::sync::Arc<[Value]>) -> Self {
        self.tools = Some(tools);
        self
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

    fn open_item(&mut self, kind: ResponsesOutputKind, frames: &mut Vec<SseFrame>) -> usize {
        let index = self.items.len();
        let id = format!("item_{}_{index}", self.id);
        let item = output_item_with_id(&id, ResponsesItemStatus::InProgress, &kind);
        frames.push(self.next(
            "response.output_item.added",
            json!({"output_index": index, "item": item}),
        ));
        self.items.push(StreamItem::Open { id, kind });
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

    fn item_delta<'a>(&'a mut self, index: usize, delta: &'a str) -> ItemDelta<'a> {
        let StreamItem::Open { id, kind } = &mut self.items[index] else {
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

    pub fn delta(&mut self, delta: &str) -> Vec<SseFrame> {
        let mut frames = self.open_text();
        let index = self.text_index.expect("message opened");
        frames.push(self.item_delta(index, delta).frame());
        frames
    }

    /// Steady-state deltas serialize directly into the caller's byte buffer.
    pub fn write_delta_into(&mut self, delta: &str, out: &mut Vec<u8>) {
        if self.text_index.is_none() {
            for frame in self.open_text() {
                frame.render_into(out);
            }
        }
        let index = self.text_index.expect("message opened");
        self.item_delta(index, delta).write_into(out);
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

    fn function_index(&self, call_index: usize) -> usize {
        call_index + usize::from(self.text_index.is_some_and(|text| text <= call_index))
    }

    pub fn function_delta(&mut self, call_index: usize, delta: &str) -> Vec<SseFrame> {
        let index = self.function_index(call_index);
        vec![self.item_delta(index, delta).frame()]
    }

    pub fn write_function_delta_into(&mut self, call_index: usize, delta: &str, out: &mut Vec<u8>) {
        let index = self.function_index(call_index);
        self.item_delta(index, delta).write_into(out);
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

    fn close_item(
        &mut self,
        index: usize,
        status: ResponsesItemStatus,
        frames: &mut Vec<SseFrame>,
    ) {
        let StreamItem::Open { id, kind } = &self.items[index] else {
            return;
        };
        let item = output_item_with_id(id, status, kind);
        let (event, data) = match kind {
            ResponsesOutputKind::Text { text, .. } => (
                "response.output_text.done",
                json!({"item_id": id, "output_index": index, "content_index": 0, "text": text}),
            ),
            ResponsesOutputKind::FunctionCall {
                name, arguments, ..
            } => (
                "response.function_call_arguments.done",
                json!({"item_id": id, "output_index": index, "name": name, "arguments": arguments}),
            ),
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
        let output = self
            .items
            .drain(..)
            .map(|item| match item {
                StreamItem::Done(value) => value,
                StreamItem::Open { .. } => unreachable!("all items have finished"),
            })
            .collect();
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
}
