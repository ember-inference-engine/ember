//! Portions derived from NVIDIA hyperflare-inference (Apache-2.0), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES and Flare contributors; modified.
//!
//! Pure HTTP wire protocol for the client surface beyond chat/completions.
//!
//! Source of truth: `github.com/NVIDIA/flare-local-inference` at the pinned
//! commit `bce032c014bae34502ba22d3304fa084d5b40afe`:
//!
//! * — public route/schema prose;
//! * `helios/src/server.rs` — router, `authorize`, `status`, `error_code`;
//! * `helios/src/server/protocol/{mod,decode,encode}.rs` — wire adapters;
//! * `helios/src/server/models.rs` — `/api/tags`, `/api/show`, model cards.
//!
//! This module only parses/validates requests and maps responses. It opens no
//! sockets, performs no routing, and touches no device. The serving wire-up is a
//! separate change; records the decision and
//! non-goals.
#![allow(dead_code)] // pure layer: exercised by tests now, wired by serving later

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fmt;
use std::time::{SystemTime, UNIX_EPOCH};

#[rustfmt::skip]
mod messages;
#[rustfmt::skip]
mod ollama;
#[rustfmt::skip]
mod responses;
pub use messages::*;
pub use ollama::*;
pub use responses::*;

/// Flare's default `max_body_bytes` (`helios/src/server/config.rs`).
pub const DEFAULT_MAX_BODY_BYTES: usize = 32 * 1024 * 1024;

/// The largest alternative-token count any logprob control accepts.
pub const MAX_TOP_LOGPROBS: u8 = 20;

/// A request-side protocol failure: an HTTP status plus the public message.
///
/// The serving seam turns this into a protocol-specific body with
/// [`WireProtocol::error`]; the parser never chooses a body shape on its own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProtocolError {
    pub status: u16,
    pub message: String,
    /// The public error `code` when the refusal has a named contract (for
    /// example `logprobs_unavailable`). `None` keeps the old envelope where the
    /// protocol supplies its generic code.
    pub code: Option<&'static str>,
}

impl ProtocolError {
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: 400,
            message: message.into(),
            code: None,
        }
    }

    pub fn bad_request_code(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: 400,
            message: message.into(),
            code: Some(code),
        }
    }
}

impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for ProtocolError {}

/// The wire family selecting error envelopes and stream framing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireProtocol {
    Chat,
    Completions,
    Messages,
    Responses,
    /// Ollama routes (`/api/tags`, `/api/show`, `/api/generate`, `/api/chat`);
    /// errors are `{"error":...}`.
    Ollama,
}

impl WireProtocol {
    /// Flare's `Protocol::from_path`, plus the Ollama discovery routes.
    pub fn from_path(path: &str) -> Self {
        // The query is not part of the route: `/v1/messages?trace=1` is the
        // Messages protocol, and the same holds for the DeepSeek prefix.
        let path = path.split('?').next().unwrap_or(path);
        match path {
            "/v1/messages"
            | "/v1/messages/count_tokens"
            | "/anthropic/v1/messages"
            | "/anthropic/v1/messages/count_tokens" => Self::Messages,
            // The Files API errors use the Anthropic envelope chat-demo reads,
            // on both spellings: a refusal written by the accept or world front
            // sees only the raw path, before `canonical_route` runs.
            _ if path == "/v1/files"
                || path.starts_with("/v1/files/")
                || path == "/anthropic/v1/files"
                || path.starts_with("/anthropic/v1/files/") =>
            {
                Self::Messages
            }
            "/v1/responses" => Self::Responses,
            "/v1/completions" => Self::Completions,
            "/api/tags" | "/api/show" | "/api/generate" | "/api/chat" => Self::Ollama,
            _ => Self::Chat,
        }
    }

    /// The public error body. OpenAI routes carry `param`/`code`; Anthropic
    /// routes wrap the error in `type: "error"`; Ollama discovery errors are
    /// `{"error": "message"}`.
    pub fn error(self, status: u16, message: impl fmt::Display) -> Value {
        match self {
            Self::Messages => anthropic_error(status, message),
            Self::Ollama => ollama_error(message),
            Self::Chat | Self::Completions | Self::Responses => openai_error(status, message),
        }
    }

    /// The public failure body with Flare's typed `code` (generation routes).
    pub fn failure(self, status: u16, code: &str, message: impl fmt::Display) -> Value {
        match self {
            Self::Messages => anthropic_error(status, message),
            Self::Ollama => ollama_error(message),
            Self::Chat | Self::Completions | Self::Responses => {
                openai_failure(status, code, message)
            }
        }
    }
}

/// OpenAI's error envelope. `type` and `code` come from the status
/// (`helios/src/server/protocol/mod.rs::Protocol::error`).
pub fn openai_error(status: u16, message: impl fmt::Display) -> Value {
    let kind = openai_kind(status);
    openai_failure(status, kind, message)
}

/// OpenAI's error envelope with an explicit `code`.
pub fn openai_failure(status: u16, code: &str, message: impl fmt::Display) -> Value {
    json!({"error": {
        "message": message.to_string(),
        "type": openai_kind(status),
        "param": Value::Null,
        "code": code,
    }})
}

fn openai_kind(status: u16) -> &'static str {
    match status {
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        500..=599 => "server_error",
        _ => "invalid_request_error",
    }
}

/// Anthropic's error envelope. Server failures are `api_error`; no
/// `param`/`code` fields exist on this surface.
pub fn anthropic_error(status: u16, message: impl fmt::Display) -> Value {
    let kind = match status {
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        500..=599 => "api_error",
        _ => "invalid_request_error",
    };
    json!({"type": "error", "error": {"type": kind, "message": message.to_string()}})
}

/// Ollama discovery's error body: one message under `error`.
pub fn ollama_error(message: impl fmt::Display) -> Value {
    json!({"error": message.to_string()})
}

/// `GET /v1/models/{model}` for a name this server does not serve.
pub fn model_not_found(model: &str) -> (u16, Value) {
    (
        404,
        json!({"error": {
            "message": format!("The model `{model}` does not exist."),
            "type": "invalid_request_error",
            "param": "model",
            "code": "model_not_found",
        }}),
    )
}

/// Flare's bearer check (`helios/src/server.rs::authorize`), as a pure decision.
///
/// OpenAI routes require `Authorization: Bearer KEY`. Anthropic routes also
/// accept a bare `x-api-key`; supplying both requires both to match. A
/// non-Bearer `Authorization` header is invalid even if `x-api-key` matches.
///
/// Returns the public 401 body when the key is configured and the request does
/// not authenticate. `api_key: None` leaves the route open.
pub fn authorize(
    protocol: WireProtocol,
    api_key: Option<&str>,
    authorization: Option<&str>,
    x_api_key: Option<&str>,
) -> Result<(), Value> {
    let Some(key) = api_key else {
        return Ok(());
    };
    let bearer = authorization.and_then(|value| value.strip_prefix("Bearer "));
    let anthropic = if protocol == WireProtocol::Messages {
        x_api_key
    } else {
        None
    };
    let selected = bearer.or(anthropic);
    let valid = (authorization.is_none() || bearer.is_some())
        && selected.is_some_and(|value| constant_time_eq(value.as_bytes(), key.as_bytes()))
        && bearer
            .into_iter()
            .chain(anthropic)
            .all(|value| constant_time_eq(value.as_bytes(), key.as_bytes()));
    if valid {
        Ok(())
    } else {
        // Discovery routes keep OpenAI's auth envelope even though their own
        // errors are `{"error":...}`.
        let body = match protocol {
            WireProtocol::Messages => anthropic_error(401, "missing or invalid API key"),
            _ => openai_error(401, "missing or invalid API key"),
        };
        Err(body)
    }
}

fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .fold(0u8, |difference, (a, b)| difference | (a ^ b))
            == 0
}

/// One SSE frame. `render` is protocol text only; the caller writes the bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct SseFrame {
    pub event: Option<String>,
    pub data: Value,
    pub done: bool,
}

impl SseFrame {
    pub fn data(data: Value) -> Self {
        Self {
            event: None,
            data,
            done: false,
        }
    }

    pub fn named(event: impl Into<String>, data: Value) -> Self {
        Self {
            event: Some(event.into()),
            data,
            done: false,
        }
    }

    pub fn done() -> Self {
        Self {
            event: None,
            data: Value::Null,
            done: true,
        }
    }

    /// `event: NAME\ndata: {...}\n\n`, or `data: {...}\n\n`, or the chat/
    /// completions `[DONE]` sentinel. Responses and Anthropic streams never use
    /// `[DONE]`.
    pub fn render(&self) -> String {
        let mut bytes = Vec::with_capacity(32);
        self.render_into(&mut bytes);
        String::from_utf8(bytes).expect("an SSE frame is UTF-8")
    }

    /// [`Self::render`] into a caller-owned buffer. The bytes are identical;
    /// a streaming lane reuses one buffer across publications instead of
    /// allocating a payload `String`, a formatted frame `String` and their
    /// copies on every token.
    pub fn render_into(&self, out: &mut Vec<u8>) {
        if self.done {
            out.extend_from_slice(b"data: [DONE]\n\n");
            return;
        }
        if let Some(event) = &self.event {
            out.extend_from_slice(b"event: ");
            out.extend_from_slice(event.as_bytes());
            out.extend_from_slice(b"\ndata: ");
        } else {
            out.extend_from_slice(b"data: ");
        }
        // `Value`'s own `Display` is this serializer; writing straight into the
        // frame drops the intermediate payload `String` and its copy.
        serde_json::to_writer(&mut *out, &self.data)
            .expect("an SSE frame's JSON serialises into a byte buffer");
        out.extend_from_slice(b"\n\n");
    }
}

/// A Responses named event. Flare puts `type` and a monotonic
/// `sequence_number` in the data object; the SSE `event:` line repeats `type`.
pub fn responses_event(name: &str, sequence: u64, data: Value) -> SseFrame {
    let mut object = match data {
        Value::Object(map) => map,
        _ => Map::new(),
    };
    object.insert("type".into(), Value::String(name.into()));
    object.insert("sequence_number".into(), json!(sequence));
    SseFrame::named(name, Value::Object(object))
}

// ---------------------------------------------------------------------------
// /v1/completions
// ---------------------------------------------------------------------------

/// One raw completions prompt: text or explicit token IDs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompletionPrompt {
    Text(String),
    Tokens(Vec<u32>),
}

/// The parsed/validated part of a legacy completions request. Sampling
/// controls stay in the serving layer and are not re-modelled here.
#[derive(Clone, Debug, PartialEq)]
pub struct CompletionRequest {
    pub prompts: Vec<CompletionPrompt>,
    pub n: usize,
    pub max_tokens: Option<u64>,
    pub stream: bool,
    pub include_usage: bool,
    /// Only effective when `include_usage` is true, matching Flare.
    pub continuous_usage_stats: bool,
    pub echo: bool,
    pub stop: Vec<String>,
    /// Whether the request suppresses the package's EOS/end-of-turn id. Only
    /// honored when the server was started with `--allow-ignore-eos`
    /// .
    pub ignore_eos: bool,
    /// Minimum generated tokens before EOS may finish the request. Only
    /// honored under the same benchmark gate.
    pub min_tokens: usize,
    /// Legacy integer `logprobs: 0..=20`; `Some(0)` is an explicit request for
    /// the arrays without alternatives.
    pub logprobs: Option<u8>,
    pub prompt_logprobs: Option<u8>,
    /// Whether the body carried `prompt_logprobs` as a present, non-null
    /// control. An explicit `false` is neutral (it maps to `None` above), but
    /// validation still needs to know the client named the parameter: echo
    /// cannot use `prompt_logprobs:false` to suppress the prompt/generated
    /// offset conflict.
    pub prompt_logprobs_present: bool,
    /// Explicit token IDs whose logprobs the client asked for (deduplicated,
    /// at most 128). Retained for the serving layer.
    pub logprob_token_ids: Vec<u32>,
    /// Emit token IDs instead of token text in logprob payloads.
    pub return_tokens_as_token_ids: bool,
    /// Diagnostic teacher-forcing: the decode launch sequence consumes these
    /// ids in order instead of the model's own samples. Empty unless the
    /// server was started with `--diagnostic-forced-decode`; validation of that
    /// gate is in the serving layer.
    pub forced_tokens: Vec<u32>,
}

/// Parse `POST /v1/completions` per Flare's `decode::raw_prompts`,
/// `decode::options`, and `decode::generation_logprobs`.
pub fn parse_completions(body: &Value) -> Result<CompletionRequest, ProtocolError> {
    let object = body
        .as_object()
        .ok_or_else(|| ProtocolError::bad_request("request must be a JSON object"))?;
    reject_unsupported(object, &["logit_bias", "guided_json"])?;
    reject_unsupported(object, &["suffix"])?;
    reject_unsupported(object, &["tools", "tool_choice"])?;
    reject_global_controls(object)?;

    let prompts = parse_completion_prompts(object.get("prompt"))?;
    let n = match object.get("n").filter(|value| !value.is_null()) {
        None => 1,
        Some(value) => value
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .filter(|value| *value > 0)
            .ok_or_else(|| ProtocolError::bad_request("n must be positive"))?,
    };
    validate_best_of(object, n)?;
    let max_tokens = match object.get("max_tokens").filter(|value| !value.is_null()) {
        None => None,
        Some(value) => {
            let limit = value.as_u64().ok_or_else(|| {
                ProtocolError::bad_request("output limit must be a nonnegative integer")
            })?;
            // `helios/src/server/request.rs:438-452`: a limit above i32::MAX is
            // a 400. Zero is the completions-only tokenize/echo path
            // (`request.rs:332`), not an output budget.
            if limit > i32::MAX as u64 {
                return Err(ProtocolError::bad_request(
                    "output limit must be between 1 and 2147483647 tokens",
                ));
            }
            Some(limit)
        }
    };
    let stream = flag(object.get("stream"), "stream")?;
    let (include_usage, continuous_usage_stats) = parse_stream_options(object)?;
    let echo = flag(object.get("echo"), "echo")?;
    let stop = strings(object.get("stop"))?;
    let ignore_eos = flag(object.get("ignore_eos"), "ignore_eos")?;
    let min_tokens = match object.get("min_tokens").filter(|value| !value.is_null()) {
        None => 0,
        Some(value) => usize::try_from(value.as_u64().ok_or_else(|| {
            ProtocolError::bad_request("min_tokens must be a non-negative integer")
        })?)
        .unwrap_or(usize::MAX),
    };
    let logprobs = parse_completion_logprobs(object)?;
    let logprob_token_ids = parse_logprob_token_ids(object)?;
    let forced_tokens = parse_forced_tokens(object)?;
    let return_tokens_as_token_ids = flag(
        object.get("return_tokens_as_token_ids"),
        "return_tokens_as_token_ids",
    )?;
    if !logprob_token_ids.is_empty() && logprobs.is_none() {
        return Err(ProtocolError::bad_request(
            "logprob_token_ids requires generation logprobs to be enabled",
        ));
    }
    let prompt_logprobs_present = object
        .get("prompt_logprobs")
        .is_some_and(|value| !value.is_null());
    let prompt_logprobs = match object
        .get("prompt_logprobs")
        .filter(|value| !value.is_null())
    {
        Some(Value::Bool(false)) => None,
        None if echo => logprobs,
        None => None,
        Some(value) => {
            // An echo request with generation logprobs is refused by the
            // completion planner with `prompt_logprobs_unavailable`. Do not
            // mask that named refusal with the stream-specific message: the
            // prompt/generated offset conflict is the same buffered and SSE.
            if stream && !(echo && (logprobs.is_some() || prompt_logprobs_present)) {
                return Err(ProtocolError::bad_request(
                    "prompt_logprobs are not available when stream=true; use echo with logprobs",
                ));
            }
            Some(integer_top_logprobs(value, "prompt_logprobs")?)
        }
    };
    Ok(CompletionRequest {
        prompts,
        n,
        max_tokens,
        stream,
        include_usage,
        continuous_usage_stats: include_usage && continuous_usage_stats,
        echo,
        stop,
        ignore_eos,
        min_tokens,
        logprobs,
        prompt_logprobs,
        prompt_logprobs_present,
        logprob_token_ids,
        return_tokens_as_token_ids,
        forced_tokens,
    })
}

fn parse_completion_prompts(value: Option<&Value>) -> Result<Vec<CompletionPrompt>, ProtocolError> {
    let value = value.filter(|value| !value.is_null()).ok_or_else(|| {
        ProtocolError::bad_request("prompt must be text or a nonempty prompt/token array")
    })?;
    if let Some(text) = value.as_str() {
        return Ok(vec![CompletionPrompt::Text(text.to_string())]);
    }
    let items = value
        .as_array()
        .filter(|items| !items.is_empty())
        .ok_or_else(|| {
            ProtocolError::bad_request("prompt must be text or a nonempty prompt/token array")
        })?;
    if items[0].is_number() {
        let ids: Vec<u32> = serde_json::from_value(value.clone())
            .map_err(|_| ProtocolError::bad_request("prompt token IDs must be uint32"))?;
        return Ok(vec![CompletionPrompt::Tokens(ids)]);
    }
    if !items.iter().all(Value::is_string) && !items.iter().all(Value::is_array) {
        return Err(ProtocolError::bad_request(
            "prompt batch must contain either only strings or only token arrays",
        ));
    }
    items
        .iter()
        .map(|item| {
            if let Some(text) = item.as_str() {
                Ok(CompletionPrompt::Text(text.to_string()))
            } else {
                let ids: Vec<u32> = serde_json::from_value(item.clone()).map_err(|_| {
                    ProtocolError::bad_request(
                        "prompt batch must contain only text or token arrays",
                    )
                })?;
                if ids.is_empty() {
                    return Err(ProtocolError::bad_request("token prompts cannot be empty"));
                }
                Ok(CompletionPrompt::Tokens(ids))
            }
        })
        .collect()
}

fn parse_completion_logprobs(object: &Map<String, Value>) -> Result<Option<u8>, ProtocolError> {
    if object
        .get("top_logprobs")
        .is_some_and(|value| !value.is_null())
    {
        return Err(ProtocolError::bad_request(
            "completions use integer logprobs",
        ));
    }
    match object.get("logprobs").filter(|value| !value.is_null()) {
        None => Ok(None),
        // A `false` here is the neutral "no logprobs" value clients send; it
        // must not be read as an out-of-range integer.
        Some(Value::Bool(false)) => Ok(None),
        Some(value) => Ok(Some(integer_top_logprobs(value, "logprobs")?)),
    }
}

fn integer_top_logprobs(value: &Value, name: &str) -> Result<u8, ProtocolError> {
    value
        .as_u64()
        .filter(|value| *value <= u64::from(MAX_TOP_LOGPROBS))
        .map(|value| value as u8)
        .ok_or_else(|| {
            ProtocolError::bad_request(format!(
                "{name} must be an integer from 0 through {MAX_TOP_LOGPROBS}"
            ))
        })
}

/// A buffered completions choice.
#[derive(Clone, Debug, PartialEq)]
pub struct CompletionChoice {
    pub index: usize,
    pub text: String,
    pub finish_reason: Option<String>,
    pub logprobs: Value,
}

/// `text_completion` usage. `cached_tokens` is nested under
/// `prompt_tokens_details`, never at the top level.
pub fn completions_usage(
    prompt_tokens: u64,
    completion_tokens: u64,
    cached_tokens: u64,
    image_tokens: u64,
) -> Value {
    let mut details = json!({"cached_tokens": cached_tokens});
    if image_tokens > 0 {
        details["multimodal_tokens"] = json!({"image": image_tokens});
    }
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": details,
    })
}

/// Chat `completion` usage. Unlike raw `text_completion`, OpenAI Chat always
/// carries the `completion_tokens_details` object and reports the generated
/// tokens the output pipeline published as reasoning. A request with no
/// reasoning region still reports the field with a zero count, matching the
/// reference encoder.
pub fn chat_usage(
    prompt_tokens: u64,
    completion_tokens: u64,
    cached_tokens: u64,
    reasoning_tokens: u64,
) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {"cached_tokens": cached_tokens},
        "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
    })
}

/// Buffered `POST /v1/completions` response.
pub fn completions_response(
    id: &str,
    created: u64,
    model: &str,
    choices: &[CompletionChoice],
    usage: &Value,
) -> Value {
    json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": choices.iter().map(completion_choice).collect::<Vec<_>>(),
        "usage": usage,
    })
}

fn completion_choice(choice: &CompletionChoice) -> Value {
    json!({
        "index": choice.index,
        "text": choice.text,
        "logprobs": choice.logprobs,
        "finish_reason": choice.finish_reason,
    })
}

/// One streaming completions chunk. `usage` is `Some` only when the request
/// asked for cumulative usage on every chunk (`continuous_usage_stats`); with
/// `include_usage`, the key is present but null otherwise.
pub fn completions_chunk(
    id: &str,
    created: u64,
    model: &str,
    index: usize,
    text: &str,
    finish_reason: Option<&str>,
    include_usage: bool,
    usage: Option<&Value>,
) -> Value {
    let mut chunk = json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": index,
            "text": text,
            "logprobs": Value::Null,
            "finish_reason": finish_reason,
        }],
    });
    if include_usage {
        chunk["usage"] = usage.cloned().unwrap_or(Value::Null);
    }
    chunk
}

/// The terminal completions usage chunk: empty `choices`, final usage.
pub fn completions_usage_chunk(id: &str, created: u64, model: &str, usage: &Value) -> Value {
    json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [],
        "usage": usage,
    })
}

// ---------------------------------------------------------------------------
// Shared validation helpers
// ---------------------------------------------------------------------------

/// Controls the reference refuses on every protocol, plus any server-side
/// context edit. Only `/v1/messages` has the preserve-all form; the surfaces
/// parsed here never do, so any non-null `context_management` is refused.
fn reject_global_controls(object: &Map<String, Value>) -> Result<(), ProtocolError> {
    reject_unsupported(
        object,
        &[
            "audio",
            "mcp_servers",
            "container",
            "prediction",
            "max_tool_calls",
        ],
    )?;
    if object
        .get("context_management")
        .is_some_and(|value| !value.is_null())
    {
        return Err(ProtocolError::bad_request(
            "context_management supports only preserving all thinking; server-side context edits are not supported",
        ));
    }
    Ok(())
}

fn validate_best_of(object: &Map<String, Value>, n: usize) -> Result<(), ProtocolError> {
    if object.get("best_of").is_some_and(|value| !value.is_null())
        && object["best_of"].as_u64() != Some(n as u64)
    {
        return Err(ProtocolError::bad_request(
            "best_of must equal n; ranked sampling is not supported",
        ));
    }
    Ok(())
}

/// Parse and deduplicate the explicit token IDs whose logprobs were requested.
fn parse_logprob_token_ids(object: &Map<String, Value>) -> Result<Vec<u32>, ProtocolError> {
    let Some(value) = object
        .get("logprob_token_ids")
        .filter(|value| !value.is_null())
    else {
        return Ok(Vec::new());
    };
    let values = value.as_array().ok_or_else(|| {
        ProtocolError::bad_request("logprob_token_ids must be an array of integers")
    })?;
    if values.len() > 128 {
        return Err(ProtocolError::bad_request(
            "logprob_token_ids accepts at most 128 elements",
        ));
    }
    let mut ids = Vec::new();
    for value in values {
        let id = value
            .as_u64()
            .and_then(|id| i32::try_from(id).ok())
            .ok_or_else(|| {
                ProtocolError::bad_request(
                    "logprob_token_ids must contain nonnegative int32 integers",
                )
            })? as u32;
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    Ok(ids)
}

fn parse_forced_tokens(object: &Map<String, Value>) -> Result<Vec<u32>, ProtocolError> {
    let Some(value) = object.get("forced_tokens").filter(|value| !value.is_null()) else {
        return Ok(Vec::new());
    };
    let values = value
        .as_array()
        .ok_or_else(|| ProtocolError::bad_request("forced_tokens must be an array of integers"))?;
    if values.is_empty() || values.len() > 256 {
        return Err(ProtocolError::bad_request(
            "forced_tokens accepts 1 through 256 elements",
        ));
    }
    values
        .iter()
        .map(|value| {
            value
                .as_u64()
                .and_then(|id| i32::try_from(id).ok())
                .map(|id| id as u32)
                .ok_or_else(|| {
                    ProtocolError::bad_request(
                        "forced_tokens must contain nonnegative int32 integers",
                    )
                })
        })
        .collect()
}

fn reject_unsupported(object: &Map<String, Value>, keys: &[&str]) -> Result<(), ProtocolError> {
    for key in keys {
        // Flare's `reject` treats an explicit `false` as the neutral no-op.
        if object
            .get(*key)
            .is_some_and(|value| !value.is_null() && value != &Value::Bool(false))
        {
            return Err(ProtocolError::bad_request(format!(
                "{key} is not supported"
            )));
        }
    }
    Ok(())
}

fn flag(value: Option<&Value>, name: &str) -> Result<bool, ProtocolError> {
    flag_default(value, name, false)
}

fn flag_default(value: Option<&Value>, name: &str, default: bool) -> Result<bool, ProtocolError> {
    match value {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err(ProtocolError::bad_request(format!(
            "{name} must be boolean"
        ))),
    }
}

fn parse_stream_options(object: &Map<String, Value>) -> Result<(bool, bool), ProtocolError> {
    match object.get("stream_options") {
        None | Some(Value::Null) => Ok((false, false)),
        Some(Value::Object(options)) => {
            for key in options.keys() {
                if key != "include_usage" && key != "continuous_usage_stats" {
                    return Err(ProtocolError::bad_request(format!(
                        "stream_options.{key} is not supported: only include_usage and continuous_usage_stats are read"
                    )));
                }
            }
            Ok((
                flag(options.get("include_usage"), "stream_options.include_usage")?,
                flag(
                    options.get("continuous_usage_stats"),
                    "stream_options.continuous_usage_stats",
                )?,
            ))
        }
        Some(_) => Err(ProtocolError::bad_request(
            "stream_options must be an object or null",
        )),
    }
}

fn strings(value: Option<&Value>) -> Result<Vec<String>, ProtocolError> {
    match value {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(value)) => Ok(vec![value.clone()]),
        Some(Value::Array(values)) => values
            .iter()
            .map(|value| {
                value
                    .as_str()
                    .map(str::to_string)
                    .ok_or_else(|| ProtocolError::bad_request("stop strings must be strings"))
            })
            .collect(),
        Some(_) => Err(ProtocolError::bad_request(
            "stops must be a string or an array of strings",
        )),
    }
}

fn required_string(value: &Value, key: &str) -> Result<String, ProtocolError> {
    value
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| ProtocolError::bad_request(format!("{key} must be a string")))
}

fn optional_string(value: &Value, key: &str) -> Result<Option<String>, ProtocolError> {
    match value.get(key).filter(|value| !value.is_null()) {
        None => Ok(None),
        Some(_) => Ok(Some(required_string(value, key)?)),
    }
}

#[rustfmt::skip]
#[cfg(test)]
mod tests;
