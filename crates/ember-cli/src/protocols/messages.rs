//! `/v1/messages`, `/count_tokens` and `MessagesStream`.
use super::*;

// ---------------------------------------------------------------------------
// /v1/messages and /v1/messages/count_tokens
// ---------------------------------------------------------------------------

/// One Anthropic message turn after content blocks have been decoded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MessageTurn {
    pub role: String,
    pub content: Vec<MessageContent>,
}

/// The content parts this runtime understands. Image parts are retained so the
/// serving layer can refuse them by name rather than silently dropping them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MessageContent {
    Text(String),
    Image,
}

/// A validated Anthropic Messages request.
///
/// `max_tokens` is `None` only for `/v1/messages/count_tokens`, whose schema has
/// no generation budget. It is required (and positive) for generation.
#[derive(Clone, Debug, PartialEq)]
pub struct MessagesRequest {
    pub model: String,
    pub system: Option<String>,
    pub turns: Vec<MessageTurn>,
    pub max_tokens: Option<u64>,
    pub stream: bool,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<i64>,
    pub stop_sequences: Vec<String>,
    pub thinking: Option<bool>,
    /// `output_config.format` in its canonical chat `response_format` shape, so
    /// the one grammar lane serves `/v1/chat/completions` and `/v1/messages`.
    pub output_format: Option<Value>,
}

/// Parse `POST /v1/messages` (and its `count_tokens` sibling) against the
/// Anthropic surface described by `docs/73`. `require_max_tokens` is true for
/// generation and false for token counting, which has no output budget.
pub fn parse_messages(
    body: &Value,
    require_max_tokens: bool,
) -> Result<MessagesRequest, ProtocolError> {
    parse_messages_with_surface(body, require_max_tokens, false)
}

/// [`parse_messages`] with the DeepSeek Anthropic-compatible surface's
/// extensions. That surface (`/anthropic/v1/messages`, the path DeepSeek's own
/// clients use) differs from Anthropic's in three request rules, all attested
/// by chat-demo's source: `max_tokens` may be omitted (the package default
/// applies), a `latest_reminder` turn may precede a user turn, and the two
/// server tool declarations (`deepseek_web_search`, `deepseek_read_url`) are
/// accepted without promising that this server executes them. Client tools
/// (`type: "function"`, `tool_use` blocks, `tool_choice`) are still refused:
/// accepting those would look like an honoured request.
pub fn parse_messages_with_surface(
    body: &Value,
    require_max_tokens: bool,
    deepseek_surface: bool,
) -> Result<MessagesRequest, ProtocolError> {
    let object = body
        .as_object()
        .ok_or_else(|| ProtocolError::bad_request("request must be a JSON object"))?;
    let model = object
        .get("model")
        .and_then(|value| value.as_str())
        .filter(|model| !model.is_empty())
        .ok_or_else(|| ProtocolError::bad_request("model is required"))?
        .to_string();
    let system = parse_message_system(object.get("system"))?;
    let turns = parse_message_turns(object.get("messages"), deepseek_surface)?;
    // The reference sets the packaged template's `continue_final_message` for a
    // trailing assistant turn (decode.rs: Messages prefill). This runtime's
    // template renders whole turns and refuses that option on the chat surface,
    // so accepting the prefill here would answer with a fresh assistant turn
    // instead of the requested continuation. Refuse it before staging.
    if turns.last().is_some_and(|turn| turn.role == "assistant") {
        return Err(ProtocolError::bad_request(
            "assistant-prefill (a trailing assistant message) is not supported: the chat \
             template renders whole turns, so a continuation would answer with a new turn",
        ));
    }
    let output_format = parse_output_config(object.get("output_config"))?;
    let max_tokens = match object.get("max_tokens").filter(|value| !value.is_null()) {
        // DeepSeek's compatible endpoint lets the client omit the budget;
        // Ember then uses the server's `--max-new-tokens` budget (64 by
        // default). Anthropic's own `/v1/messages` keeps the required field.
        None if require_max_tokens && !deepseek_surface => {
            return Err(ProtocolError::bad_request("max_tokens is required"))
        }
        None => None,
        Some(value) => {
            let limit = value.as_u64().ok_or_else(|| {
                ProtocolError::bad_request("max_tokens must be a positive integer")
            })?;
            if limit == 0 || limit > i32::MAX as u64 {
                return Err(ProtocolError::bad_request(
                    "max_tokens must be a positive integer of at most 2147483647",
                ));
            }
            Some(limit)
        }
    };
    let stream = flag(object.get("stream"), "stream")?;
    let number = |name: &str| -> Result<Option<f64>, ProtocolError> {
        match object.get(name).filter(|value| !value.is_null()) {
            None => Ok(None),
            Some(value) => value
                .as_f64()
                .filter(|value| value.is_finite())
                .map(Some)
                .ok_or_else(|| ProtocolError::bad_request(format!("{name} must be a number"))),
        }
    };
    let temperature = number("temperature")?;
    let top_p = number("top_p")?;
    let top_k = match object.get("top_k").filter(|value| !value.is_null()) {
        None => None,
        Some(value) => Some(
            value
                .as_i64()
                .or_else(|| {
                    value
                        .as_u64()
                        .map(|value| value.min(i64::MAX as u64) as i64)
                })
                .ok_or_else(|| ProtocolError::bad_request("top_k must be an integer"))?,
        ),
    };
    let stop_sequences = match object
        .get("stop_sequences")
        .filter(|value| !value.is_null())
    {
        None => Vec::new(),
        Some(value) => value
            .as_array()
            .ok_or_else(|| {
                ProtocolError::bad_request("stop_sequences must be an array of strings")
            })?
            .iter()
            .map(|item| {
                item.as_str().map(str::to_string).ok_or_else(|| {
                    ProtocolError::bad_request("stop_sequences must be an array of strings")
                })
            })
            .collect::<Result<Vec<_>, ProtocolError>>()?,
    };
    let thinking = match object.get("thinking").filter(|value| !value.is_null()) {
        None => None,
        Some(Value::Bool(enabled)) => Some(*enabled),
        Some(value) => {
            if value
                .get("budget_tokens")
                .is_some_and(|budget| !budget.is_null())
            {
                return Err(ProtocolError::bad_request(
                    "thinking.budget_tokens is not supported; the package's template decides the budget",
                ));
            }
            let kind = value
                .get("type")
                .and_then(|kind| kind.as_str())
                .ok_or_else(|| {
                    ProtocolError::bad_request(
                        "thinking must be a boolean or an object with a type",
                    )
                })?;
            match kind {
                "enabled" => Some(true),
                "disabled" => Some(false),
                _ => {
                    return Err(ProtocolError::bad_request(
                        "thinking.type must be enabled or disabled",
                    ))
                }
            }
        }
    };
    // DeepSeek's server-side tools are not client tools: the client declares
    // them so the *server* can search or read a page, and the answer arrives as
    // ordinary content plus server tool blocks. Ember has no web access, so it
    // accepts the declaration and emits no such blocks; the client degrades to
    // a plain answer. Any other declaration keeps the honest refusal below.
    if let Some(value) = object.get("tools").filter(|value| !value.is_null()) {
        let tools = value
            .as_array()
            .ok_or_else(|| ProtocolError::bad_request("tools must be an array"))?;
        if tools
            .iter()
            .any(|tool| !deepseek_surface || !is_deepseek_server_tool(tool))
        {
            return Err(ProtocolError::bad_request(
                "tools are not supported: this server does not execute tool calls",
            ));
        }
    }
    if object
        .get("tool_choice")
        .is_some_and(|value| !value.is_null())
    {
        return Err(ProtocolError::bad_request(
            "tool_choice requires tools, which this server does not execute",
        ));
    }
    // OpenAI-only controls do not exist on the Anthropic surface. If a client
    // sends one here, refusing it is honest; silently dropping it would look
    // accepted.
    for key in [
        "frequency_penalty",
        "presence_penalty",
        "repetition_penalty",
        "min_p",
        "logit_bias",
        "seed",
        "stop",
        "n",
        "logprobs",
        "top_logprobs",
        "response_format",
        "ignore_eos",
        "min_tokens",
        "return_token_ids",
        "max_completion_tokens",
        "service_tier",
    ] {
        if object.get(key).is_some_and(|value| !value.is_null()) {
            return Err(ProtocolError::bad_request(format!(
                "{key} is not an Anthropic Messages control"
            )));
        }
    }
    reject_global_controls(object)?;
    Ok(MessagesRequest {
        model,
        system,
        turns,
        max_tokens,
        stream,
        temperature,
        top_p,
        top_k,
        stop_sequences,
        thinking,
        output_format,
    })
}

/// Map the Anthropic `output_config` object onto the canonical chat
/// `response_format` control. The reference reads `output_config.format` into
/// the same generation constraint as chat (`decode.rs`, `Protocol::Messages =>
/// &body["output_config"]["format"]`) with the schema at `format.schema`;
/// `output_config.effort` is advisory request metadata (docs/api.md, Anthropic
/// histories), so it is validated but not forwarded — the package's template
/// still decides the thinking level.
fn parse_output_config(value: Option<&Value>) -> Result<Option<Value>, ProtocolError> {
    let Some(value) = value.filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let object = value
        .as_object()
        .ok_or_else(|| ProtocolError::bad_request("output_config must be an object"))?;
    for key in object.keys() {
        if key != "format" && key != "effort" {
            return Err(ProtocolError::bad_request(format!(
                "output_config.{key} is not supported"
            )));
        }
    }
    if let Some(effort) = object.get("effort").filter(|value| !value.is_null()) {
        if !effort.is_string() {
            return Err(ProtocolError::bad_request(
                "output_config.effort must be a string",
            ));
        }
    }
    let Some(format) = object.get("format").filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let format = format
        .as_object()
        .ok_or_else(|| ProtocolError::bad_request("output_config.format must be an object"))?;
    match format.get("type").and_then(Value::as_str) {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(json!({"type": "json_object"}))),
        Some("json_schema") => {
            let schema = format.get("schema").ok_or_else(|| {
                ProtocolError::bad_request("output_config.format json_schema requires a schema")
            })?;
            if !schema.is_object() {
                return Err(ProtocolError::bad_request(
                    "output_config.format json_schema schema must be an object",
                ));
            }
            Ok(Some(json!({
                "type": "json_schema",
                "json_schema": {"schema": schema},
            })))
        }
        Some(other) => Err(ProtocolError::bad_request(format!(
            "output_config.format type {other:?} is not supported; use text, json_object or \
             json_schema"
        ))),
        None => Err(ProtocolError::bad_request(
            "output_config.format requires a type",
        )),
    }
}

fn parse_message_system(value: Option<&Value>) -> Result<Option<String>, ProtocolError> {
    let Some(value) = value.filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    if let Some(text) = value.as_str() {
        return Ok(Some(text.to_string()));
    }
    let blocks = value.as_array().ok_or_else(|| {
        ProtocolError::bad_request("system must be a string or an array of blocks")
    })?;
    let mut parts = Vec::with_capacity(blocks.len());
    for block in blocks {
        if block
            .get("cache_control")
            .is_some_and(|value| !value.is_null())
        {
            return Err(ProtocolError::bad_request(
                "cache_control is not supported: this runtime does not cache prompt prefixes for clients",
            ));
        }
        let kind = block.get("type").and_then(|kind| kind.as_str());
        if kind != Some("text") {
            return Err(ProtocolError::bad_request(
                "system blocks must be text blocks",
            ));
        }
        parts.push(
            block
                .get("text")
                .and_then(|text| text.as_str())
                .ok_or_else(|| ProtocolError::bad_request("system text block needs text"))?,
        );
    }
    Ok(Some(parts.join("\n")))
}

/// The two DeepSeek server-side tool declarations chat-demo sends. They are
/// recognised by `type`; the client also repeats the same string in `name`.
fn is_deepseek_server_tool(tool: &Value) -> bool {
    matches!(
        tool.get("type").and_then(Value::as_str),
        Some("deepseek_web_search" | "deepseek_read_url")
    )
}

fn parse_message_turns(
    value: Option<&Value>,
    allow_latest_reminder: bool,
) -> Result<Vec<MessageTurn>, ProtocolError> {
    let turns = value
        .and_then(Value::as_array)
        .filter(|turns| !turns.is_empty())
        .ok_or_else(|| ProtocolError::bad_request("messages must be a nonempty array"))?;
    let mut parsed = Vec::with_capacity(turns.len());
    for turn in turns {
        let role = turn
            .get("role")
            .and_then(|role| role.as_str())
            .ok_or_else(|| ProtocolError::bad_request("each message needs a role"))?;
        if role != "user"
            && role != "assistant"
            && !(allow_latest_reminder && role == "latest_reminder")
        {
            return Err(ProtocolError::bad_request(
                "message role must be user or assistant",
            ));
        }
        let content = match turn.get("content") {
            Some(Value::String(text)) => vec![MessageContent::Text(text.clone())],
            Some(Value::Array(blocks)) => {
                let mut parts = Vec::with_capacity(blocks.len());
                for block in blocks {
                    if block
                        .get("cache_control")
                        .is_some_and(|value| !value.is_null())
                    {
                        return Err(ProtocolError::bad_request(
                            "cache_control is not supported: this runtime does not cache prompt prefixes for clients",
                        ));
                    }
                    let kind = block
                        .get("type")
                        .and_then(|kind| kind.as_str())
                        .ok_or_else(|| ProtocolError::bad_request("content blocks need a type"))?;
                    match kind {
                        "text" => parts.push(MessageContent::Text(
                            block
                                .get("text")
                                .and_then(|text| text.as_str())
                                .ok_or_else(|| {
                                    ProtocolError::bad_request("text content blocks need text")
                                })?
                                .to_string(),
                        )),
                        "image" => parts.push(MessageContent::Image),
                        "tool_use" | "tool_result" | "server_tool_use" | "web_search_tool_result" => {
                            return Err(ProtocolError::bad_request(
                                "tool use is not supported: this server does not execute tools",
                            ))
                        }
                        "thinking" | "redacted_thinking" => {
                            return Err(ProtocolError::bad_request(
                                "thinking history is not supported; the package decides its own preamble",
                            ))
                        }
                        other => {
                            return Err(ProtocolError::bad_request(format!(
                                "unsupported content block type {other}"
                            )))
                        }
                    }
                }
                parts
            }
            _ => {
                return Err(ProtocolError::bad_request(
                    "message content must be a string or an array of blocks",
                ))
            }
        };
        parsed.push(MessageTurn {
            role: role.to_string(),
            content,
        });
    }
    Ok(parsed)
}

/// Consume the validated prompt into the canonical chat body. The common
/// single-text turn moves its string buffer directly into the JSON tree.
pub fn messages_chat_body(request: MessagesRequest) -> Value {
    let chat_turn = |role: String, text: String| {
        let mut turn = serde_json::Map::with_capacity(2);
        turn.insert("role".into(), Value::String(role));
        turn.insert("content".into(), Value::String(text));
        Value::Object(turn)
    };
    let mut messages =
        Vec::with_capacity(request.turns.len() + usize::from(request.system.is_some()));
    if let Some(system) = request.system {
        messages.push(chat_turn("system".into(), system));
    }
    for turn in request.turns {
        // The reference's Anthropic template renders text blocks with `\n\n`
        // between them (decode.rs messages template); concatenating with no
        // separator would merge adjacent blocks into one run.
        let mut blocks = turn.content.into_iter().filter_map(|part| match part {
            MessageContent::Text(text) => Some(text),
            MessageContent::Image => None,
        });
        let mut text = blocks.next().unwrap_or_default();
        for block in blocks {
            text.reserve(2 + block.len());
            text.push_str("\n\n");
            text.push_str(&block);
        }
        messages.push(chat_turn(turn.role, text));
    }
    let mut body = Value::Object(serde_json::Map::new());
    body["messages"] = Value::Array(messages);
    body["stream"] = Value::Bool(request.stream);
    if let Some(format) = request.output_format {
        body["response_format"] = format;
    }
    if let Some(max_tokens) = request.max_tokens {
        body["max_tokens"] = json!(max_tokens);
    }
    if let Some(temperature) = request.temperature {
        body["temperature"] = json!(temperature);
    }
    if let Some(top_p) = request.top_p {
        body["top_p"] = json!(top_p);
    }
    if let Some(top_k) = request.top_k {
        body["top_k"] = json!(top_k);
    }
    if !request.stop_sequences.is_empty() {
        body["stop"] = Value::from(request.stop_sequences);
    }
    if let Some(thinking) = request.thinking {
        body["thinking"] = json!(thinking);
    }
    body
}

/// Whether this request carries an image part. Serving refuses it with an
/// Anthropic-shaped 400 before tokenization.
pub fn messages_has_image(request: &MessagesRequest) -> bool {
    request.turns.iter().any(|turn| {
        turn.content
            .iter()
            .any(|part| matches!(part, MessageContent::Image))
    })
}

/// Single-pass fused parser for `/v1/messages` generation requests: validates
/// every field and constructs the canonical chat body directly without
/// allocating intermediate `Vec<MessageTurn>` or `Vec<MessageContent>` trees or
/// running 30+ top-level `Map::get` lookups.
///
/// Any unsupported control, image block, or validation failure falls back to
/// [`parse_messages_with_surface`] + [`messages_has_image`] so refusal
/// precedence and public error wording remain 100% identical.
pub fn parse_messages_to_chat_body(
    body: &Value,
    require_max_tokens: bool,
    deepseek_surface: bool,
) -> Result<(Value, Vec<String>), ProtocolError> {
    if let Some(fast) = try_parse_messages_to_chat_body(body, require_max_tokens, deepseek_surface)
    {
        return Ok(fast);
    }
    let request = parse_messages_with_surface(body, require_max_tokens, deepseek_surface)?;
    if messages_has_image(&request) {
        return Err(ProtocolError::bad_request(
            "image content is not supported on /v1/messages; use /v1/chat/completions",
        ));
    }
    let stop_sequences = request.stop_sequences.clone();
    Ok((messages_chat_body(request), stop_sequences))
}

/// Validated top-level `/v1/messages` controls shared between full-DOM
/// [`try_parse_messages_to_chat_body`] and the zero-DOM raw-byte prefix cache.
pub(crate) struct MessagesFastControls<'a> {
    pub(crate) raw_system: Option<&'a Value>,
    pub(crate) raw_messages: Option<&'a Value>,
    pub(crate) output_format: Option<Value>,
    pub(crate) max_tokens: Option<u64>,
    pub(crate) stream: bool,
    pub(crate) temperature: Option<f64>,
    pub(crate) top_p: Option<f64>,
    pub(crate) top_k: Option<i64>,
    pub(crate) stop_sequences: Vec<String>,
    pub(crate) thinking: Option<bool>,
}

/// Validate every top-level `/v1/messages` control field without touching
/// `system` or `messages` payload values. Returns `None` on any unsupported
/// control or validation error so callers fail closed to the exact reference
/// error path.
pub(crate) fn parse_messages_fast_controls(
    body: &Value,
    require_max_tokens: bool,
    deepseek_surface: bool,
) -> Option<MessagesFastControls<'_>> {
    let object = body.as_object()?;
    let mut raw_model: Option<&Value> = None;
    let mut raw_system: Option<&Value> = None;
    let mut raw_messages: Option<&Value> = None;
    let mut raw_output_config: Option<&Value> = None;
    let mut raw_max_tokens: Option<&Value> = None;
    let mut raw_stream: Option<&Value> = None;
    let mut raw_temperature: Option<&Value> = None;
    let mut raw_top_p: Option<&Value> = None;
    let mut raw_top_k: Option<&Value> = None;
    let mut raw_stop_sequences: Option<&Value> = None;
    let mut raw_thinking: Option<&Value> = None;
    let mut raw_tools: Option<&Value> = None;

    for (k, v) in object {
        match k.as_str() {
            "model" => raw_model = Some(v),
            "system" => raw_system = Some(v),
            "messages" => raw_messages = Some(v),
            "output_config" => raw_output_config = Some(v),
            "max_tokens" => raw_max_tokens = Some(v),
            "stream" => raw_stream = Some(v),
            "temperature" => raw_temperature = Some(v),
            "top_p" => raw_top_p = Some(v),
            "top_k" => raw_top_k = Some(v),
            "stop_sequences" => raw_stop_sequences = Some(v),
            "thinking" => raw_thinking = Some(v),
            "tools" => raw_tools = Some(v),
            "tool_choice"
            | "frequency_penalty"
            | "presence_penalty"
            | "repetition_penalty"
            | "min_p"
            | "logit_bias"
            | "seed"
            | "stop"
            | "n"
            | "logprobs"
            | "top_logprobs"
            | "response_format"
            | "ignore_eos"
            | "min_tokens"
            | "return_token_ids"
            | "max_completion_tokens"
            | "service_tier"
            | "context_management" => {
                if !v.is_null() {
                    return None;
                }
            }
            "audio" | "mcp_servers" | "container" | "prediction" | "max_tool_calls" => {
                if !v.is_null() && *v != Value::Bool(false) {
                    return None;
                }
            }
            _ => {}
        }
    }

    // Validate model.
    if raw_model
        .and_then(Value::as_str)
        .is_none_or(str::is_empty)
    {
        return None;
    }

    // Validate scalar controls before allocating messages so bad requests bail
    // quickly to the slow path.
    let output_format = parse_output_config(raw_output_config).ok()?;
    let max_tokens = match raw_max_tokens.filter(|v| !v.is_null()) {
        None if require_max_tokens && !deepseek_surface => return None,
        None => None,
        Some(v) => {
            let limit = v.as_u64()?;
            if limit == 0 || limit > i32::MAX as u64 {
                return None;
            }
            Some(limit)
        }
    };
    let stream = flag(raw_stream, "stream").ok()?;
    let temperature = match raw_temperature.filter(|v| !v.is_null()) {
        None => None,
        Some(v) => Some(v.as_f64().filter(|n| n.is_finite())?),
    };
    let top_p = match raw_top_p.filter(|v| !v.is_null()) {
        None => None,
        Some(v) => Some(v.as_f64().filter(|n| n.is_finite())?),
    };
    let top_k = match raw_top_k.filter(|v| !v.is_null()) {
        None => None,
        Some(v) => Some(
            v.as_i64()
                .or_else(|| v.as_u64().map(|n| n.min(i64::MAX as u64) as i64))?,
        ),
    };
    let stop_sequences = match raw_stop_sequences.filter(|v| !v.is_null()) {
        None => Vec::new(),
        Some(v) => {
            let arr = v.as_array()?;
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(item.as_str()?.to_string());
            }
            out
        }
    };
    let thinking = match raw_thinking.filter(|v| !v.is_null()) {
        None => None,
        Some(Value::Bool(enabled)) => Some(*enabled),
        Some(v) => {
            if v.get("budget_tokens").is_some_and(|b| !b.is_null()) {
                return None;
            }
            match v.get("type").and_then(Value::as_str)? {
                "enabled" => Some(true),
                "disabled" => Some(false),
                _ => return None,
            }
        }
    };
    if let Some(v) = raw_tools.filter(|v| !v.is_null()) {
        let tools = v.as_array()?;
        if tools
            .iter()
            .any(|tool| !deepseek_surface || !is_deepseek_server_tool(tool))
        {
            return None;
        }
    }

    Some(MessagesFastControls {
        raw_system,
        raw_messages,
        output_format,
        max_tokens,
        stream,
        temperature,
        top_p,
        top_k,
        stop_sequences,
        thinking,
    })
}

/// Validate an Anthropic text-block array (no non-null `cache_control`, every
/// element `{"type": "text", "text": "..."}`) and concatenate all text blocks
/// with `sep` in a single exact-capacity allocation. Uses a stack slice for
/// `<= 8` blocks to avoid even a temporary `Vec<&str>` allocation.
fn join_text_blocks(blocks: &[Value], sep: &str) -> Option<String> {
    if blocks.is_empty() {
        return Some(String::new());
    }
    let mut inline = [""; 8];
    let mut heap: Vec<&str> = Vec::new();
    let use_inline = blocks.len() <= inline.len();
    if !use_inline {
        heap.reserve(blocks.len());
    }
    let mut total_len = sep.len().saturating_mul(blocks.len() - 1);
    for (idx, block) in blocks.iter().enumerate() {
        let bobj = block.as_object()?;
        let mut kind: Option<&str> = None;
        let mut btext: Option<&str> = None;
        for (bk, bv) in bobj {
            match bk.as_str() {
                "cache_control" if !bv.is_null() => return None,
                "type" => kind = bv.as_str(),
                "text" => btext = bv.as_str(),
                _ => {}
            }
        }
        if kind != Some("text") {
            return None;
        }
        let t = btext?;
        total_len = total_len.checked_add(t.len())?;
        if use_inline {
            inline[idx] = t;
        } else {
            heap.push(t);
        }
    }
    let parts: &[&str] = if use_inline {
        &inline[..blocks.len()]
    } else {
        &heap
    };
    if parts.len() == 1 {
        return Some(parts[0].to_string());
    }
    let mut joined = String::with_capacity(total_len);
    for (idx, &part) in parts.iter().enumerate() {
        if idx > 0 {
            joined.push_str(sep);
        }
        joined.push_str(part);
    }
    Some(joined)
}

/// Translate a slice of Anthropic wire `messages` turns into canonical chat
/// message objects, returning the final turn's `role`. Fails closed (`None`)
/// on any non-text block, `cache_control`, or invalid role/content.
pub(crate) fn translate_messages_turns_into<'a>(
    raw_turns: &'a [Value],
    deepseek_surface: bool,
    messages: &mut Vec<Value>,
) -> Option<&'a str> {
    let mut last_role = "";
    for raw_turn in raw_turns {
        let tobj = raw_turn.as_object()?;
        let mut role: Option<&str> = None;
        let mut content: Option<&Value> = None;
        for (tk, tv) in tobj {
            match tk.as_str() {
                "role" => role = tv.as_str(),
                "content" => content = Some(tv),
                _ => {}
            }
        }
        let role = role?;
        if role != "user"
            && role != "assistant"
            && !(deepseek_surface && role == "latest_reminder")
        {
            return None;
        }
        last_role = role;
        let text = match content? {
            Value::String(s) => s.clone(),
            Value::Array(blocks) => join_text_blocks(blocks, "\n\n")?,
            _ => return None,
        };
        let mut turn = Map::with_capacity(2);
        turn.insert("role".into(), Value::String(role.to_string()));
        turn.insert("content".into(), Value::String(text));
        messages.push(Value::Object(turn));
    }
    Some(last_role)
}

/// Assemble the canonical chat body from validated [`MessagesFastControls`] and
/// already-translated canonical `messages`.
pub(crate) fn build_messages_chat_body(
    controls: MessagesFastControls<'_>,
    messages: Vec<Value>,
) -> Option<(Value, Vec<String>)> {
    let mut map = Map::with_capacity(9);
    map.insert("messages".into(), Value::Array(messages));
    map.insert("stream".into(), Value::Bool(controls.stream));
    if let Some(format) = controls.output_format {
        map.insert("response_format".into(), format);
    }
    if let Some(limit) = controls.max_tokens {
        map.insert("max_tokens".into(), Value::Number(limit.into()));
    }
    if let Some(temp) = controls.temperature {
        map.insert(
            "temperature".into(),
            Value::Number(serde_json::Number::from_f64(temp)?),
        );
    }
    if let Some(tp) = controls.top_p {
        map.insert(
            "top_p".into(),
            Value::Number(serde_json::Number::from_f64(tp)?),
        );
    }
    if let Some(tk) = controls.top_k {
        map.insert("top_k".into(), Value::Number(tk.into()));
    }
    if !controls.stop_sequences.is_empty() {
        map.insert(
            "stop".into(),
            Value::Array(
                controls
                    .stop_sequences
                    .iter()
                    .cloned()
                    .map(Value::String)
                    .collect(),
            ),
        );
    }
    if let Some(th) = controls.thinking {
        map.insert("thinking".into(), Value::Bool(th));
    }
    Some((Value::Object(map), controls.stop_sequences))
}

fn try_parse_messages_to_chat_body(
    body: &Value,
    require_max_tokens: bool,
    deepseek_surface: bool,
) -> Option<(Value, Vec<String>)> {
    let controls = parse_messages_fast_controls(body, require_max_tokens, deepseek_surface)?;
    let raw_turns = controls.raw_messages?.as_array().filter(|t| !t.is_empty())?;
    let has_system = controls.raw_system.is_some_and(|v| !v.is_null());
    let mut messages = Vec::with_capacity(raw_turns.len() + usize::from(has_system));
    if let Some(sys_val) = controls.raw_system.filter(|v| !v.is_null()) {
        let sys_text = if let Some(text) = sys_val.as_str() {
            text.to_string()
        } else {
            join_text_blocks(sys_val.as_array()?, "\n")?
        };
        let mut turn = Map::with_capacity(2);
        turn.insert("role".into(), Value::String("system".into()));
        turn.insert("content".into(), Value::String(sys_text));
        messages.push(Value::Object(turn));
    }

    let last_role = translate_messages_turns_into(raw_turns, deepseek_surface, &mut messages)?;
    if last_role == "assistant" {
        return None;
    }
    build_messages_chat_body(controls, messages)
}

/// Anthropic usage. `input_tokens` excludes the prefix this request resumed
/// (`cache_read_input_tokens`); both are always present, including zeros.
pub fn messages_usage(input_tokens: u64, output_tokens: u64, cached_tokens: u64) -> Value {
    json!({
        "input_tokens": input_tokens.saturating_sub(cached_tokens),
        "output_tokens": output_tokens,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": cached_tokens,
    })
}

/// Serialize Anthropic usage directly into `out`, matching [`messages_usage`]
/// byte-for-byte without building a `serde_json::Value`.
pub(crate) fn write_messages_usage_into(
    out: &mut Vec<u8>,
    input_tokens: u64,
    output_tokens: u64,
    cached_tokens: u64,
) {
    out.extend_from_slice(b"{\"input_tokens\":");
    super::write_u64_ascii(out, input_tokens.saturating_sub(cached_tokens));
    out.extend_from_slice(b",\"output_tokens\":");
    super::write_u64_ascii(out, output_tokens);
    out.extend_from_slice(b",\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":");
    super::write_u64_ascii(out, cached_tokens);
    out.push(b'}');
}

/// Serialize a buffered Anthropic `message` response directly into `out`,
/// matching `serde_json::to_writer(&mut *out, &messages_response(...))`
/// byte-for-byte without building intermediate DOM trees.
#[allow(clippy::too_many_arguments)]
pub fn write_messages_response_into(
    out: &mut Vec<u8>,
    id: &str,
    model: &str,
    text: &str,
    stop_reason: &str,
    stop_sequence: Option<&str>,
    input_tokens: u64,
    output_tokens: u64,
    cached_tokens: u64,
) {
    out.reserve(256 + id.len() + model.len() + text.len() + stop_reason.len());
    out.extend_from_slice(b"{\"id\":");
    super::write_json_str(out, id);
    out.extend_from_slice(b",\"type\":\"message\",\"role\":\"assistant\",\"model\":");
    super::write_json_str(out, model);
    out.extend_from_slice(b",\"content\":[{\"type\":\"text\",\"text\":");
    super::write_json_str(out, text);
    out.extend_from_slice(b"}],\"stop_reason\":");
    super::write_json_str(out, stop_reason);
    out.extend_from_slice(b",\"stop_sequence\":");
    match stop_sequence {
        Some(seq) => super::write_json_str(out, seq),
        None => out.extend_from_slice(b"null"),
    }
    out.extend_from_slice(b",\"usage\":");
    write_messages_usage_into(out, input_tokens, output_tokens, cached_tokens);
    out.push(b'}');
}

/// Buffered Anthropic `message` object.
pub fn messages_response(
    id: &str,
    model: &str,
    text: &str,
    stop_reason: &str,
    stop_sequence: Option<&str>,
    usage: &Value,
) -> Value {
    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": stop_sequence,
        "usage": usage,
    })
}

/// `/v1/messages/count_tokens` body.
pub fn count_tokens_response(input_tokens: u64) -> Value {
    json!({"input_tokens": input_tokens})
}

/// The named Anthropic SSE lifecycle for one text block.
///
/// Frames are `message_start`, `content_block_start`, text deltas,
/// `content_block_stop`, `message_delta`, `message_stop`. Anthropic streams do
/// not use `[DONE]`.
#[derive(Clone, Debug)]
pub struct MessagesStream {
    id: String,
    model: String,
    input_tokens: u64,
    /// Shared with the run: a restore whose completion row is refused re-plans
    /// as a full prefill, and `message_start` (sent on the first delta) must
    /// report 0 cached tokens for it. `message_start` cannot be retracted, so
    /// the start frame is deferred until a delta or the finish actually needs
    /// it, after the first launch has decided the resume.
    ///
    /// An `AtomicU64` rather than a `Cell`: a batch lane owns one of these, and
    /// a lane must stay `Send` for the rank that holds it.
    cached_tokens: std::sync::Arc<std::sync::atomic::AtomicU64>,
    started: bool,
    block_started: bool,
}

const MESSAGES_BLOCK_START_FRAME: &[u8] = b"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";

impl MessagesStream {
    pub fn new(
        id: impl Into<String>,
        model: impl Into<String>,
        input_tokens: u64,
        cached_tokens: u64,
    ) -> Self {
        Self {
            id: id.into(),
            model: model.into(),
            input_tokens,
            cached_tokens: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(cached_tokens)),
            started: false,
            block_started: false,
        }
    }

    /// The cached-token count the start frame will report. The serving run
    /// holds this handle and writes 0 when a refused restore demotes the hit;
    /// `message_start` reads it at send time.
    pub fn cached_tokens_handle(&self) -> std::sync::Arc<std::sync::atomic::AtomicU64> {
        std::sync::Arc::clone(&self.cached_tokens)
    }

    pub fn start(&mut self) -> Vec<SseFrame> {
        if self.started {
            return Vec::new();
        }
        self.started = true;
        vec![SseFrame::named(
            "message_start",
            json!({
                "type": "message_start",
                "message": {
                    "id": self.id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": messages_usage(
                        self.input_tokens,
                        0,
                        self.cached_tokens
                            .load(std::sync::atomic::Ordering::Relaxed),
                    ),
                },
            }),
        )]
    }

    /// The first non-empty delta opens the text block before the delta frame.
    pub fn delta(&mut self, text: &str) -> Vec<SseFrame> {
        if text.is_empty() {
            return Vec::new();
        }
        // A streaming reply emits `message_start` lazily: the run may refuse
        // the admitted restore on its first launch, and the start frame must
        // report the resumed length only when it really is one.
        let mut frames = self.start();
        if !self.block_started {
            self.block_started = true;
            frames.push(SseFrame::named(
                "content_block_start",
                json!({
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                }),
            ));
        }
        frames.push(SseFrame::named(
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": text},
            }),
        ));
        frames
    }

    /// Direct zero-DOM wire equivalent of [`Self::start`].
    pub fn write_start_into(&mut self, out: &mut Vec<u8>) {
        if self.started {
            return;
        }
        self.started = true;
        let cached = self
            .cached_tokens
            .load(std::sync::atomic::Ordering::Relaxed);
        out.reserve(256 + self.id.len() + self.model.len());
        out.extend_from_slice(
            b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":",
        );
        super::write_json_str(out, &self.id);
        out.extend_from_slice(b",\"type\":\"message\",\"role\":\"assistant\",\"model\":");
        super::write_json_str(out, &self.model);
        out.extend_from_slice(
            b",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":",
        );
        write_messages_usage_into(out, self.input_tokens, 0, cached);
        out.extend_from_slice(b"}}\n\n");
    }

    /// Render [`Self::delta`] directly into a caller-owned SSE byte buffer.
    ///
    /// Opening events (`message_start`, `content_block_start`) and steady-state
    /// text deltas serialize straight into `out` with no intermediate
    /// `serde_json::Map`, `Value`, or `Vec<SseFrame>` allocations, preserving
    /// the exact `preserve_order` key sequence.
    pub fn write_delta_into(&mut self, text: &str, out: &mut Vec<u8>) {
        if text.is_empty() {
            return;
        }
        if !self.started {
            self.write_start_into(out);
        }
        if !self.block_started {
            self.block_started = true;
            out.extend_from_slice(MESSAGES_BLOCK_START_FRAME);
        }
        const MESSAGES_DELTA_PREFIX: &[u8] = b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":";
        out.reserve(MESSAGES_DELTA_PREFIX.len() + text.len() + 6);
        out.extend_from_slice(MESSAGES_DELTA_PREFIX);
        super::write_json_str(out, text);
        out.extend_from_slice(b"}}\n\n");
    }

    /// Direct zero-DOM wire equivalent of [`Self::finish`].
    pub fn write_finish_into(
        &mut self,
        stop_reason: &str,
        stop_sequence: Option<&str>,
        input_tokens: u64,
        output_tokens: u64,
        cached_tokens: u64,
        out: &mut Vec<u8>,
    ) {
        self.write_start_into(out);
        if !self.block_started {
            self.block_started = true;
            out.extend_from_slice(MESSAGES_BLOCK_START_FRAME);
        }
        out.reserve(320 + stop_reason.len() + stop_sequence.map_or(4, str::len));
        out.extend_from_slice(
            b"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\nevent: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":",
        );
        super::write_json_str(out, stop_reason);
        out.extend_from_slice(b",\"stop_sequence\":");
        match stop_sequence {
            Some(seq) => super::write_json_str(out, seq),
            None => out.extend_from_slice(b"null"),
        }
        out.extend_from_slice(b"},\"usage\":");
        write_messages_usage_into(out, input_tokens, output_tokens, cached_tokens);
        out.extend_from_slice(
            b"}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
        );
    }

    /// Close the block and the message with one terminal pair. An empty answer
    /// still opens and closes an empty text block, so every stream has the same
    /// named lifecycle.
    pub fn finish(
        &mut self,
        stop_reason: &str,
        stop_sequence: Option<&str>,
        usage: &Value,
    ) -> Vec<SseFrame> {
        // A zero-token stream still opens with `message_start`.
        let mut frames = self.start();
        if !self.block_started {
            self.block_started = true;
            frames.push(SseFrame::named(
                "content_block_start",
                json!({
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                }),
            ));
        }
        frames.push(SseFrame::named(
            "content_block_stop",
            json!({"type": "content_block_stop", "index": 0}),
        ));
        frames.push(SseFrame::named(
            "message_delta",
            json!({
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": stop_sequence},
                "usage": usage,
            }),
        ));
        frames.push(SseFrame::named(
            "message_stop",
            json!({"type": "message_stop"}),
        ));
        frames
    }
}
