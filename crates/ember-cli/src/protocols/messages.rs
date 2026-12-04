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
    /// Non-empty tool declarations are retained so serving can refuse them.
    pub tools: Vec<Value>,
    /// `output_config.format` in its canonical chat `response_format` shape, so
    /// the one grammar lane serves `/v1/chat/completions` and `/v1/messages`.
    pub output_format: Option<Value>,
}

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
    // Anthropic uses `tool_use` blocks and `tools` declarations. This runtime
    // has no tool executor, so carrying the declaration into serving would make
    // an accepted request look honoured. Refuse the declaration here; the
    // serving layer refuses `tool_choice` for the same reason.
    let tools = match object.get("tools").filter(|value| !value.is_null()) {
        None => Vec::new(),
        Some(value) => value
            .as_array()
            .ok_or_else(|| ProtocolError::bad_request("tools must be an array"))?
            .clone(),
    };
    // DeepSeek's server-side tools are not client tools: the client declares
    // them so the *server* can search or read a page, and the answer arrives as
    // ordinary content plus server tool blocks. Ember has no web access, so it
    // accepts the declaration and emits no such blocks; the client degrades to
    // a plain answer. Any other declaration keeps the honest refusal below.
    let tools: Vec<Value> = if deepseek_surface {
        tools
            .into_iter()
            .filter(|tool| !is_deepseek_server_tool(tool))
            .collect()
    } else {
        tools
    };
    if !tools.is_empty() {
        return Err(ProtocolError::bad_request(
            "tools are not supported: this server does not execute tool calls",
        ));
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
        tools,
        output_format,
    })
}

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
                .ok_or_else(|| ProtocolError::bad_request("system text block needs text"))?
                .to_string(),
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

/// The canonical chat body this runtime already knows how to render. Anthropic
/// text blocks are concatenated in order; images are retained only to be refused
/// before any GPU work.
pub fn messages_chat_body(request: &MessagesRequest) -> Value {
    let mut messages = Vec::with_capacity(request.turns.len() + 1);
    if let Some(system) = &request.system {
        messages.push(json!({"role": "system", "content": system}));
    }
    for turn in &request.turns {
        // The reference's Anthropic template renders text blocks with `\n\n`
        // between them (decode.rs messages template); concatenating with no
        // separator would merge adjacent blocks into one run.
        let text = turn
            .content
            .iter()
            .filter_map(|part| match part {
                MessageContent::Text(text) => Some(text.as_str()),
                MessageContent::Image => None,
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        messages.push(json!({"role": turn.role, "content": text}));
    }
    let mut body = json!({
        "messages": messages,
        "stream": request.stream,
    });
    if let Some(format) = &request.output_format {
        body["response_format"] = format.clone();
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
        body["stop"] = json!(request.stop_sequences);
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

    /// Render [`Self::delta`] directly into a caller-owned SSE byte buffer.
    ///
    /// Opening events (`message_start`, `content_block_start`) run once per
    /// stream; steady-state text deltas serialize straight into `out` with no
    /// intermediate `serde_json::Map`, `Value`, or `Vec<SseFrame>`
    /// allocations, preserving the exact `preserve_order` key sequence.
    pub fn write_delta_into(&mut self, text: &str, out: &mut Vec<u8>) {
        if text.is_empty() {
            return;
        }
        if !self.started || !self.block_started {
            for frame in self.start() {
                frame.render_into(out);
            }
            if !self.block_started {
                self.block_started = true;
                let block = SseFrame::named(
                    "content_block_start",
                    json!({
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "text", "text": ""},
                    }),
                );
                block.render_into(out);
            }
        }
        #[derive(serde::Serialize)]
        struct MessagesTextDelta<'a> {
            #[serde(rename = "type")]
            kind: &'static str,
            text: &'a str,
        }
        #[derive(serde::Serialize)]
        struct MessagesContentBlockDelta<'a> {
            #[serde(rename = "type")]
            kind: &'static str,
            index: u32,
            delta: MessagesTextDelta<'a>,
        }
        out.extend_from_slice(b"event: content_block_delta\ndata: ");
        serde_json::to_writer(
            &mut *out,
            &MessagesContentBlockDelta {
                kind: "content_block_delta",
                index: 0,
                delta: MessagesTextDelta {
                    kind: "text_delta",
                    text,
                },
            },
        )
        .expect("a Messages delta serialises into a byte buffer");
        out.extend_from_slice(b"\n\n");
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
