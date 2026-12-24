//! Pure HTTP wire protocol for the client surface beyond chat/completions.
//!
//! The bodies here follow the public schemas of the surfaces Ember speaks:
//! OpenAI's `/v1` error object and text-completion request/response schema,
//! Anthropic's `/v1/messages` error and event schema, and Ollama's `/api/*`
//! discovery and generation objects. The exact bytes Ember emits are pinned by
//! `fixtures/api-compat` and the route matrix in `docs/85-route-matrix.md`.
//! Frames use the Server-Sent Events format (an optional `event:` line, one
//! `data:` line, then a blank line); only the OpenAI family uses the
//! `data: [DONE]` sentinel.
//!
//! Authentication is Ember's own decision: a boot lists the SHA-256 digests it
//! accepts (`serve::api_keys`), and every comparison goes through the
//! boot-owned constant-time scan rather than string equality here.
//!
//! This module only parses/validates requests and maps responses. It opens no
//! sockets, performs no routing, and touches no device. The serving wire-up is
//! a separate concern; `docs/73-http-client-compat.md` records the decision and
//! non-goals.
//!
//! The serving path wires the request parsers and the encoders it needs; the
//! remaining pure parse/encode helpers are contract fixtures exercised by this
//! module's tests, so the module keeps a dead-code allow.
#![allow(dead_code)]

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
mod wire_encode;
pub use messages::*;
pub use ollama::*;
pub use responses::*;
pub(crate) use wire_encode::{
    push_f64_display_str, push_f64_fixed6_str, push_i64_str, push_json_f64_str, push_json_str,
    push_json_str_body, push_json_value_str, push_u64_str, with_wire_buf, write_json_str,
    write_json_str_body, write_json_value_into, write_u64_ascii,
};

/// The largest request body Ember reads. A longer body is refused with the
/// route family's 413 `request_too_large` answer (`docs/85`).
pub const DEFAULT_MAX_BODY_BYTES: usize = 32 * 1024 * 1024;

/// The largest alternative-token count the logprob controls accept; the
/// OpenAI schema bounds `logprobs`/`top_logprobs` at 20 alternatives.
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
    /// example `logprobs_unavailable`). `None` lets the protocol supply its
    /// generic status-derived code.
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

    pub fn not_found(message: impl Into<String>) -> Self {
        Self {
            status: 404,
            message: message.into(),
            code: Some("not_found"),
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
    /// errors are `{"error": ...}`.
    Ollama,
}

impl WireProtocol {
    /// The wire family a request path selects.
    pub fn from_path(path: &str) -> Self {
        // The query is not part of the route: `/v1/messages?trace=1` is still
        // Messages, and the same holds for the DeepSeek prefix.
        let path = path.split('?').next().unwrap_or(path);
        match path {
            "/v1/messages"
            | "/v1/messages/count_tokens"
            | "/anthropic/v1/messages"
            | "/anthropic/v1/messages/count_tokens" => Self::Messages,
            // The Files routes answer with the Anthropic envelope on both
            // spellings: an accept-level or world-front refusal sees only the
            // raw path, before `canonical_route` runs.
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

    /// The public error body for this family: OpenAI's `error` object,
    /// Anthropic's `{"type":"error","error":...}` wrapper, or Ollama's
    /// `{"error": message}`.
    pub fn error(self, status: u16, message: impl fmt::Display) -> Value {
        match self {
            Self::Messages => anthropic_error(status, message),
            Self::Ollama => ollama_error(message),
            Self::Chat | Self::Completions | Self::Responses => openai_error(status, message),
        }
    }

    /// The public failure body with a named `code` for the generation routes.
    /// Anthropic's and Ollama's envelopes have no code slot, so the code is
    /// dropped there; the status still selects the error name.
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

// ---------------------------------------------------------------------------
// Error envelopes
// ---------------------------------------------------------------------------

/// OpenAI's error document: one `error` object with exactly the four schema
/// fields.
#[derive(serde::Serialize)]
struct OpenAiEnvelope {
    error: OpenAiErrorObject,
}

#[derive(serde::Serialize)]
struct OpenAiErrorObject {
    message: String,
    #[serde(rename = "type")]
    kind: &'static str,
    /// Always serialized, `null` unless the refusal names the offending field.
    param: Option<&'static str>,
    code: String,
}

/// Anthropic's error document: the outer `type` is the literal `error`; the
/// inner object has only `type` and `message`.
#[derive(serde::Serialize)]
struct AnthropicEnvelope {
    #[serde(rename = "type")]
    kind: &'static str,
    error: AnthropicErrorObject,
}

#[derive(serde::Serialize)]
struct AnthropicErrorObject {
    #[serde(rename = "type")]
    kind: &'static str,
    message: String,
}

/// Ollama's error document: one human-readable message under `error`.
#[derive(serde::Serialize)]
struct OllamaEnvelope {
    error: String,
}

fn envelope<T: serde::Serialize>(body: T) -> Value {
    serde_json::to_value(body).expect("an error envelope of strings is JSON")
}

/// The public error names for one status, as `(OpenAI, Anthropic)`. The 4xx
/// names agree; a server failure is OpenAI's `server_error` and Anthropic's
/// `api_error`, and every other status is a client-shape refusal.
fn status_kinds(status: u16) -> (&'static str, &'static str) {
    match status {
        401 => ("authentication_error", "authentication_error"),
        403 => ("permission_error", "permission_error"),
        404 => ("not_found_error", "not_found_error"),
        413 => ("request_too_large", "request_too_large"),
        429 => ("rate_limit_error", "rate_limit_error"),
        500..=599 => ("server_error", "api_error"),
        _ => ("invalid_request_error", "invalid_request_error"),
    }
}

fn openai_envelope(
    kind: &'static str,
    param: Option<&'static str>,
    code: &str,
    message: String,
) -> Value {
    envelope(OpenAiEnvelope {
        error: OpenAiErrorObject {
            message,
            kind,
            param,
            code: code.to_string(),
        },
    })
}

/// OpenAI's error envelope. The status selects `type`, and `code` repeats it
/// when the refusal has no more specific name.
pub fn openai_error(status: u16, message: impl fmt::Display) -> Value {
    let kind = status_kinds(status).0;
    openai_envelope(kind, None, kind, message.to_string())
}

/// OpenAI's error envelope with an explicit `code`; `type` still comes from
/// the status.
pub fn openai_failure(status: u16, code: &str, message: impl fmt::Display) -> Value {
    openai_envelope(status_kinds(status).0, None, code, message.to_string())
}

/// Anthropic's error envelope. The surface has no `param`/`code` fields, and
/// a server failure is `api_error` rather than `server_error`.
pub fn anthropic_error(status: u16, message: impl fmt::Display) -> Value {
    envelope(AnthropicEnvelope {
        kind: "error",
        error: AnthropicErrorObject {
            kind: status_kinds(status).1,
            message: message.to_string(),
        },
    })
}

/// Ollama discovery's error body: one message under `error`.
pub fn ollama_error(message: impl fmt::Display) -> Value {
    envelope(OllamaEnvelope {
        error: message.to_string(),
    })
}

/// `GET /v1/models/{model}` for a name this server does not serve. The OpenAI
/// models API keeps `type: invalid_request_error` on this 404 and names the
/// field (`param: "model"`) with `code: "model_not_found"`.
pub fn model_not_found(model: &str) -> (u16, Value) {
    (
        404,
        openai_envelope(
            "invalid_request_error",
            Some("model"),
            "model_not_found",
            format!("The model `{model}` does not exist."),
        ),
    )
}

/// Decide whether a request may use a key-guarded route.
///
/// With no configured keys (`api_keys: None`) every route is open and nothing
/// is attributed. Otherwise every route requires a credential:
///
/// * an OpenAI-shaped or Ollama route accepts only `Authorization: Bearer KEY`;
///   a bare `x-api-key` is not a credential there;
/// * `/v1/messages` also accepts Anthropic's native `x-api-key`; when a request
///   supplies both headers, both must name a configured token;
/// * an `Authorization` header that is not `Bearer …` is refused even beside a
///   valid `x-api-key`, because the header is present and does not
///   authenticate.
///
/// Every presented token goes through `ApiKeys::check`, the boot's
/// constant-time digest scan; this function never compares token bytes itself.
/// On success the value is the matched token's public name, so the serving
/// seam can attribute usage in `/metrics` without re-checking. When both
/// headers match, the Bearer token's name wins so attribution is stable.
///
/// A refusal is the route family's public 401 envelope with
/// `missing or invalid API key`. Ollama keeps the OpenAI-shaped auth body
/// discovery has always answered with, even though its own errors are
/// `{"error": ...}`.
pub fn authorize(
    protocol: WireProtocol,
    api_keys: Option<&crate::serve::api_keys::ApiKeys>,
    authorization: Option<&str>,
    x_api_key: Option<&str>,
) -> Result<Option<std::sync::Arc<str>>, Value> {
    let Some(keys) = api_keys else {
        return Ok(None);
    };
    // Only the Bearer form is a credential. A present header in another form
    // still counts as presented, so it can only make the request fail below.
    let bearer = authorization.and_then(|value| value.strip_prefix("Bearer "));
    // Anthropic's native header is honored on that surface only.
    let native = if protocol == WireProtocol::Messages {
        x_api_key
    } else {
        None
    };
    let bearer_name = bearer.and_then(|value| keys.check(value));
    let native_name = native.and_then(|value| keys.check(value));
    let bearer_ok = authorization.is_none() || bearer_name.is_some();
    let native_ok = native_name.is_some() == native.is_some();
    let presented = bearer.is_some() || native.is_some();
    if presented && bearer_ok && native_ok {
        // A request that presents both spellings of one token matches one name
        // either way; prefer the Bearer's so the choice is stable.
        Ok(bearer_name.or(native_name))
    } else {
        let body = match protocol {
            WireProtocol::Messages => anthropic_error(401, "missing or invalid API key"),
            _ => openai_error(401, "missing or invalid API key"),
        };
        Err(body)
    }
}

/// The OpenAI terminal sentinel. Anthropic and Responses streams end with
/// their own named terminal event and never send this.
const SSE_DONE: &[u8] = b"data: [DONE]\n\n";

/// One Server-Sent Events frame: an optional `event:` line, one `data:` line,
/// then a blank line. The caller owns the transport and writes the bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct SseFrame {
    /// The `event:` name; `None` sends only the data line.
    pub event: Option<String>,
    /// The JSON payload of the data line. Ignored when `done` is set.
    pub data: Value,
    /// Send the OpenAI `[DONE]` sentinel instead of a JSON payload.
    pub done: bool,
}

impl SseFrame {
    /// A data-only frame.
    pub fn data(data: Value) -> Self {
        Self {
            event: None,
            data,
            done: false,
        }
    }

    /// A named frame: one `event:` line and one data line.
    pub fn named(event: impl Into<String>, data: Value) -> Self {
        Self {
            event: Some(event.into()),
            data,
            done: false,
        }
    }

    /// The OpenAI terminal sentinel frame. Anthropic and Responses streams do
    /// not use it.
    pub fn done() -> Self {
        Self {
            event: None,
            data: Value::Null,
            done: true,
        }
    }

    /// The frame as protocol text: `event: NAME\ndata: {json}\n\n`,
    /// `data: {json}\n\n`, or `data: [DONE]\n\n`. The JSON is compact, and its
    /// own encoding is the only place a newline can appear inside the data
    /// line (as the two characters `\n`).
    pub fn render(&self) -> String {
        let cap = if self.done { SSE_DONE.len() } else { 256 };
        let mut bytes = Vec::with_capacity(cap);
        self.render_into(&mut bytes);
        String::from_utf8(bytes).expect("an SSE frame is UTF-8")
    }

    /// Write [`Self::render`] into a caller-owned buffer, appending. The bytes
    /// are identical; the streaming lanes reuse one buffer across
    /// publications instead of allocating and copying a frame `String` per
    /// token.
    pub fn render_into(&self, out: &mut Vec<u8>) {
        if self.done {
            out.extend_from_slice(SSE_DONE);
            return;
        }
        if let Some(event) = self.event.as_deref() {
            out.extend_from_slice(b"event: ");
            out.extend_from_slice(event.as_bytes());
            out.push(b'\n');
        }
        out.extend_from_slice(b"data: ");
        // Serialize straight into the frame; the JSON encoding itself escapes
        // any newline, so the data line cannot break the event framing.
        serde_json::to_writer(&mut *out, &self.data)
            .expect("an SSE frame's JSON serialises into a byte buffer");
        out.extend_from_slice(b"\n\n");
    }
}

/// A Responses named event. The public Responses stream carries `type` and a
/// monotonic `sequence_number` inside the data object and repeats `type` on
/// the SSE `event:` line.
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
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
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
    /// Only honored when `include_usage` is true; set alone it yields no
    /// usage object at all.
    pub continuous_usage_stats: bool,
    pub echo: bool,
    pub stop: Vec<String>,
    /// Whether the request suppresses the package's EOS/end-of-turn id. Only
    /// honored when the server was started with `--allow-ignore-eos`
    /// (`docs/186`).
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

/// Parse `POST /v1/completions` against the OpenAI text-completion schema.
///
/// Every control the serving layer honors is retained and validated; a control
/// Ember cannot apply is refused by name rather than silently ignored. The
/// order below is the public refusal order: a request with several problems
/// names the same one every time.
pub fn parse_completions(body: &Value) -> Result<CompletionRequest, ProtocolError> {
    let object = body
        .as_object()
        .ok_or_else(|| ProtocolError::bad_request("request must be a JSON object"))?;

    // Single pass over the request object to capture every control without
    // repeating 25+ `IndexMap::get` probes; refusals are then checked in the
    // exact public refusal order below.
    let mut raw_logit_bias: Option<&Value> = None;
    let mut raw_guided_json: Option<&Value> = None;
    let mut raw_suffix: Option<&Value> = None;
    let mut raw_tools: Option<&Value> = None;
    let mut raw_tool_choice: Option<&Value> = None;
    let mut raw_audio: Option<&Value> = None;
    let mut raw_mcp_servers: Option<&Value> = None;
    let mut raw_container: Option<&Value> = None;
    let mut raw_prediction: Option<&Value> = None;
    let mut raw_max_tool_calls: Option<&Value> = None;
    let mut raw_context_management: Option<&Value> = None;
    let mut raw_prompt: Option<&Value> = None;
    let mut raw_n: Option<&Value> = None;
    let mut raw_best_of: Option<&Value> = None;
    let mut raw_max_tokens: Option<&Value> = None;
    let mut raw_stream: Option<&Value> = None;
    let mut raw_stream_options: Option<&Value> = None;
    let mut raw_echo: Option<&Value> = None;
    let mut raw_stop: Option<&Value> = None;
    let mut raw_ignore_eos: Option<&Value> = None;
    let mut raw_min_tokens: Option<&Value> = None;
    let mut raw_top_logprobs: Option<&Value> = None;
    let mut raw_logprobs: Option<&Value> = None;
    let mut raw_logprob_token_ids: Option<&Value> = None;
    let mut raw_forced_tokens: Option<&Value> = None;
    let mut raw_return_tokens_as_token_ids: Option<&Value> = None;
    let mut raw_prompt_logprobs: Option<&Value> = None;

    for (key, value) in object {
        if value.is_null() {
            continue;
        }
        match key.as_str() {
            "logit_bias" => raw_logit_bias = Some(value),
            "guided_json" => raw_guided_json = Some(value),
            "suffix" => raw_suffix = Some(value),
            "tools" => raw_tools = Some(value),
            "tool_choice" => raw_tool_choice = Some(value),
            "audio" => raw_audio = Some(value),
            "mcp_servers" => raw_mcp_servers = Some(value),
            "container" => raw_container = Some(value),
            "prediction" => raw_prediction = Some(value),
            "max_tool_calls" => raw_max_tool_calls = Some(value),
            "context_management" => raw_context_management = Some(value),
            "prompt" => raw_prompt = Some(value),
            "n" => raw_n = Some(value),
            "best_of" => raw_best_of = Some(value),
            "max_tokens" => raw_max_tokens = Some(value),
            "stream" => raw_stream = Some(value),
            "stream_options" => raw_stream_options = Some(value),
            "echo" => raw_echo = Some(value),
            "stop" => raw_stop = Some(value),
            "ignore_eos" => raw_ignore_eos = Some(value),
            "min_tokens" => raw_min_tokens = Some(value),
            "top_logprobs" => raw_top_logprobs = Some(value),
            "logprobs" => raw_logprobs = Some(value),
            "logprob_token_ids" => raw_logprob_token_ids = Some(value),
            "forced_tokens" => raw_forced_tokens = Some(value),
            "return_tokens_as_token_ids" => raw_return_tokens_as_token_ids = Some(value),
            "prompt_logprobs" => raw_prompt_logprobs = Some(value),
            _ => {}
        }
    }

    for (key, value) in [
        ("logit_bias", raw_logit_bias),
        ("guided_json", raw_guided_json),
        ("suffix", raw_suffix),
        ("tools", raw_tools),
        ("tool_choice", raw_tool_choice),
        ("audio", raw_audio),
        ("mcp_servers", raw_mcp_servers),
        ("container", raw_container),
        ("prediction", raw_prediction),
        ("max_tool_calls", raw_max_tool_calls),
    ] {
        if value.is_some_and(|v| v != &Value::Bool(false)) {
            return Err(ProtocolError::bad_request(format!(
                "{key} is not supported"
            )));
        }
    }
    if raw_context_management.is_some() {
        return Err(ProtocolError::bad_request(
            "context_management supports only preserving all thinking; server-side context edits are not supported",
        ));
    }

    let prompts = parse_completion_prompts(raw_prompt)?;
    let n = match raw_n {
        None => 1,
        Some(value) => value
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .filter(|value| *value > 0)
            .ok_or_else(|| ProtocolError::bad_request("n must be positive"))?,
    };
    validate_best_of_value(raw_best_of, n)?;
    let max_tokens = match raw_max_tokens {
        None => None,
        Some(value) => {
            let limit = value.as_u64().ok_or_else(|| {
                ProtocolError::bad_request("output limit must be a nonnegative integer")
            })?;
            // Zero is the completions-only echo/tokenize request, not an
            // output budget. Ember's published budget is a signed 32-bit token
            // count, so a larger limit is refused instead of clamped.
            if limit > i32::MAX as u64 {
                return Err(ProtocolError::bad_request(
                    "output limit must be between 1 and 2147483647 tokens",
                ));
            }
            Some(limit)
        }
    };
    let stream = flag(raw_stream, "stream")?;
    let (include_usage, continuous_usage_stats) = parse_stream_options(raw_stream_options)?;
    let echo = flag(raw_echo, "echo")?;
    let stop = strings(raw_stop)?;
    let ignore_eos = flag(raw_ignore_eos, "ignore_eos")?;
    let min_tokens = match raw_min_tokens {
        None => 0,
        Some(value) => usize::try_from(value.as_u64().ok_or_else(|| {
            ProtocolError::bad_request("min_tokens must be a non-negative integer")
        })?)
        .unwrap_or(usize::MAX),
    };
    let logprobs = parse_completion_logprobs_values(raw_top_logprobs, raw_logprobs)?;
    let logprob_token_ids = parse_logprob_token_ids_value(raw_logprob_token_ids)?;
    let forced_tokens = parse_forced_tokens(raw_forced_tokens)?;
    let return_tokens_as_token_ids =
        flag(raw_return_tokens_as_token_ids, "return_tokens_as_token_ids")?;
    if !logprob_token_ids.is_empty() && logprobs.is_none() {
        return Err(ProtocolError::bad_request(
            "logprob_token_ids requires generation logprobs to be enabled",
        ));
    }
    let prompt_logprobs_present = raw_prompt_logprobs.is_some();
    let prompt_logprobs = match raw_prompt_logprobs {
        Some(Value::Bool(false)) => None,
        None if echo => logprobs,
        None => None,
        Some(value) => {
            // Prompt logprobs ride the buffered echo path: a stream would have
            // to place prompt positions and generated positions in one
            // response. Ember refuses that combination rather than dropping
            // the prompt side. An echo request with generation logprobs is
            // refused later by the planner with the named
            // `prompt_logprobs_unavailable` reason, so it passes this gate.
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
    const SHAPE: &str = "prompt must be text or a nonempty prompt/token array";
    let value = value.ok_or_else(|| ProtocolError::bad_request(SHAPE))?;
    if let Some(text) = value.as_str() {
        return Ok(vec![CompletionPrompt::Text(text.to_string())]);
    }
    let items = value
        .as_array()
        .filter(|items| !items.is_empty())
        .ok_or_else(|| ProtocolError::bad_request(SHAPE))?;
    // A leading number selects the single token-ID form; a leading string or
    // array selects the batch form.
    if items[0].is_number() {
        let ids = token_ids(value)
            .ok_or_else(|| ProtocolError::bad_request("prompt token IDs must be uint32"))?;
        return Ok(vec![CompletionPrompt::Tokens(ids)]);
    }
    if !items.iter().all(Value::is_string) && !items.iter().all(Value::is_array) {
        return Err(ProtocolError::bad_request(
            "prompt batch must contain either only strings or only token arrays",
        ));
    }
    items
        .iter()
        .map(|item| match item.as_str() {
            Some(text) => Ok(CompletionPrompt::Text(text.to_string())),
            None => {
                let ids = token_ids(item).ok_or_else(|| {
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

/// Decode a JSON array of uint32 token IDs. `None` covers a non-array, an
/// element that is not an integer (including JSON floats and negatives), and
/// a value outside `u32`.
fn token_ids(value: &Value) -> Option<Vec<u32>> {
    value
        .as_array()?
        .iter()
        .map(|item| item.as_u64().and_then(|id| u32::try_from(id).ok()))
        .collect()
}

fn parse_completion_logprobs_values(
    top_logprobs: Option<&Value>,
    logprobs: Option<&Value>,
) -> Result<Option<u8>, ProtocolError> {
    if top_logprobs.is_some() {
        // Chat and Responses spell the alternatives `top_logprobs`; the
        // legacy completions schema uses the integer `logprobs` form.
        return Err(ProtocolError::bad_request(
            "completions use integer logprobs",
        ));
    }
    match logprobs {
        None => Ok(None),
        // `false` is the neutral "no logprobs" spelling a typed client sends;
        // it is not an out-of-range integer.
        Some(Value::Bool(false)) => Ok(None),
        Some(value) => Ok(Some(integer_top_logprobs(value, "logprobs")?)),
    }
}

/// Decode an integer alternative count in `0..=MAX_TOP_LOGPROBS`. Booleans,
/// floats, negatives and larger counts are all refusals, never truncations.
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

/// Chat `completion` usage. Unlike raw `text_completion`, Chat's schema always
/// carries the `completion_tokens_details` object, reporting the generated
/// tokens the output pipeline published as reasoning. Ember emits the object
/// on every Chat answer, with a zero count when no reasoning region was
/// published, so the shape does not depend on the model's output.
///
/// DeepSeek's schema additionally requires the context-cache split at the top
/// level: `prompt_cache_hit_tokens` and `prompt_cache_miss_tokens`, whose sum
/// is `prompt_tokens`. `cached_tokens` is the same hit count nested under
/// `prompt_tokens_details`.
pub fn chat_usage(
    prompt_tokens: u64,
    completion_tokens: u64,
    cached_tokens: u64,
    reasoning_tokens: u64,
) -> Value {
    // Give the ordered usage map its final size before inserting the fields.
    Value::from_iter([
        ("prompt_tokens", prompt_tokens.into()),
        ("completion_tokens", completion_tokens.into()),
        ("total_tokens", (prompt_tokens + completion_tokens).into()),
        (
            "prompt_tokens_details",
            Value::from_iter([("cached_tokens", Value::from(cached_tokens))]),
        ),
        ("prompt_cache_hit_tokens", cached_tokens.into()),
        (
            "prompt_cache_miss_tokens",
            prompt_tokens.saturating_sub(cached_tokens).into(),
        ),
        (
            "completion_tokens_details",
            Value::from_iter([("reasoning_tokens", Value::from(reasoning_tokens))]),
        ),
    ])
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
// JSON controls
// ---------------------------------------------------------------------------
//
// One reader set for every request parser in this module. Each reader treats
// an absent field and an explicit JSON `null` alike, names the offending field
// in the public message, and refuses a wrong JSON type instead of coercing it.
// Boolean-shaped controls also accept the neutral `false`, but an integer
// control does not: `logprobs: false` means "no logprobs", while
// `logprobs: true` is a refusal.

/// The value of `key`, or `None` when the field is absent or JSON `null`.
fn field<'a>(object: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    object.get(key).filter(|value| !value.is_null())
}

/// Controls Ember refuses on every protocol it serves, plus any server-side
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
    if field(object, "context_management").is_some() {
        return Err(ProtocolError::bad_request(
            "context_management supports only preserving all thinking; server-side context edits are not supported",
        ));
    }
    Ok(())
}

/// `best_of` is OpenAI's ranked-sampling count. Ember does not rank, so it is
/// neutral when absent or null and accepted only when it equals `n`.
fn validate_best_of(object: &Map<String, Value>, n: usize) -> Result<(), ProtocolError> {
    validate_best_of_value(field(object, "best_of"), n)
}

fn validate_best_of_value(value: Option<&Value>, n: usize) -> Result<(), ProtocolError> {
    match value {
        None => Ok(()),
        Some(value) if value.as_u64() == Some(n as u64) => Ok(()),
        Some(_) => Err(ProtocolError::bad_request(
            "best_of must equal n; ranked sampling is not supported",
        )),
    }
}

/// Parse and deduplicate the explicit token IDs whose logprobs were requested,
/// preserving the first occurrence order. The cap bounds the readback work one
/// request can ask for.
fn parse_logprob_token_ids(object: &Map<String, Value>) -> Result<Vec<u32>, ProtocolError> {
    parse_logprob_token_ids_value(field(object, "logprob_token_ids"))
}

fn parse_logprob_token_ids_value(value: Option<&Value>) -> Result<Vec<u32>, ProtocolError> {
    let Some(value) = value else {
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
    let mut ids = Vec::with_capacity(values.len());
    if values.len() <= 16 {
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
    } else {
        // Every validated ID fits in `0..=i32::MAX`, so `u32::MAX` is an exact
        // empty sentinel in a 256-slot stack open-addressed table (load <= 0.5).
        let mut seen = [u32::MAX; 256];
        for value in values {
            let id = value
                .as_u64()
                .and_then(|id| i32::try_from(id).ok())
                .ok_or_else(|| {
                    ProtocolError::bad_request(
                        "logprob_token_ids must contain nonnegative int32 integers",
                    )
                })? as u32;
            let mut slot = (id.wrapping_mul(0x9E37_79B1) >> 24) as usize;
            loop {
                let entry = seen[slot];
                if entry == id {
                    break;
                }
                if entry == u32::MAX {
                    seen[slot] = id;
                    ids.push(id);
                    break;
                }
                slot = (slot + 1) & 255;
            }
        }
    }
    Ok(ids)
}

/// The diagnostic teacher-forcing sequence. Its public bound is 1..=256 IDs;
/// duplicates are kept because a repeated token is a legitimate forcing plan.
fn parse_forced_tokens(value: Option<&Value>) -> Result<Vec<u32>, ProtocolError> {
    let Some(value) = value else {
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

/// Refuse any of `keys` that the request actually sets. `null` and `false`
/// are the neutral spellings for a boolean control; every other value is
/// refused by name.
fn reject_unsupported(object: &Map<String, Value>, keys: &[&str]) -> Result<(), ProtocolError> {
    for key in keys {
        if field(object, key).is_some_and(|value| value != &Value::Bool(false)) {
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

/// A boolean control: absent/null takes `default`; a JSON boolean is the
/// value; any other type is refused with the field's public name.
fn flag_default(value: Option<&Value>, name: &str, default: bool) -> Result<bool, ProtocolError> {
    match value {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err(ProtocolError::bad_request(format!(
            "{name} must be boolean"
        ))),
    }
}

/// `stream_options` carries the usage opt-ins. Only the two implemented keys
/// are read; an unknown key is refused by name rather than ignored, and
/// `continuous_usage_stats` takes effect only under `include_usage`.
fn parse_stream_options(value: Option<&Value>) -> Result<(bool, bool), ProtocolError> {
    match value {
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

/// A stop control: one string or an array of strings; absent/null is empty.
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

fn required_str<'a>(value: &'a Value, key: &str) -> Result<&'a str, ProtocolError> {
    value
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| ProtocolError::bad_request(format!("{key} must be a string")))
}

fn required_string(value: &Value, key: &str) -> Result<String, ProtocolError> {
    required_str(value, key).map(str::to_string)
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
