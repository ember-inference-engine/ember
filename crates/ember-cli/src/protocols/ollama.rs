//! Ollama discovery/generation and the `/v1/models` card.
use super::*;

// ---------------------------------------------------------------------------
// Ollama discovery
// ---------------------------------------------------------------------------

/// `/api/show` request. Unknown fields are refused, as Flare's
/// `deny_unknown_fields` does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OllamaShowRequest {
    pub model: String,
    pub verbose: bool,
}

impl OllamaShowRequest {
    pub fn parse(body: &Value) -> Result<Self, ProtocolError> {
        let object = body
            .as_object()
            .ok_or_else(|| ProtocolError::bad_request("request must be a JSON object"))?;
        for key in object.keys() {
            if key != "model" && key != "verbose" {
                return Err(ProtocolError::bad_request(format!("unknown field `{key}`")));
            }
        }
        let model = object
            .get("model")
            .ok_or_else(|| ProtocolError::bad_request("missing field `model`"))?
            .as_str()
            .ok_or_else(|| ProtocolError::bad_request("model must be a string"))?
            .to_string();
        let verbose = flag(object.get("verbose"), "verbose")?;
        Ok(Self { model, verbose })
    }
}

/// The served identity and advertised metadata for Ollama discovery.
///
/// `model_id` is the checkpoint identifier. This runtime has no served alias
/// configuration (`docs/78`), so the advertised `id` is always that identifier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OllamaDiscovery {
    pub model_id: String,
    pub context_length: u64,
    pub vocab_size: u64,
    pub vision: bool,
    /// The package declares Ember's versioned `AudioCapacity` and this boot can
    /// stage an `input_audio` segment (contract serving). Discovery reports the
    /// declaration; admission still validates the version and geometry.
    pub audio: bool,
    pub tools: bool,
    pub thinking: bool,
    /// The prepared model identity bytes hashed into the discovery digest.
    pub identity: Vec<u8>,
}

impl OllamaDiscovery {
    pub fn id(&self) -> &str {
        &self.model_id
    }

    fn details(&self) -> Value {
        json!({
            "parent_model": "",
            "format": "flare",
            "family": "",
            "families": [],
            "parameter_size": "",
            "quantization_level": "",
        })
    }

    fn info(&self) -> Value {
        let mut capabilities = vec!["completion"];
        if self.vision {
            capabilities.push("vision");
        }
        if self.audio {
            capabilities.push("audio");
        }
        if self.tools {
            capabilities.push("tools");
        }
        if self.thinking {
            capabilities.push("thinking");
        }
        json!({
            "details": self.details(),
            "capabilities": capabilities,
            "model_info": {
                "general.name": self.id(),
                "flare.context_length": self.context_length,
                "flare.vocab_size": self.vocab_size,
            },
        })
    }

    /// `sha256(identity || info.to_string())`. It is a cache key for discovery,
    /// not an Ollama manifest digest.
    pub fn digest(&self) -> String {
        let mut digest = Sha256::new();
        digest.update(&self.identity);
        digest.update(self.info().to_string().as_bytes());
        format!("{:x}", digest.finalize())
    }

    fn model(&self) -> Value {
        json!({
            "name": self.id(),
            "model": self.id(),
            "modified_at": "0001-01-01T00:00:00Z",
            "size": 0,
            "digest": self.digest(),
            "details": self.details(),
        })
    }

    /// `GET /api/tags`.
    pub fn tags(&self) -> Value {
        json!({"models": [self.model()]})
    }

    /// `POST /api/show`, including the reference's 400/404 decisions and
    /// `{"error": "message"}` bodies. Authentication is checked before this.
    pub fn show(&self, body: &Value) -> (u16, Value) {
        let request = match OllamaShowRequest::parse(body) {
            Ok(request) => request,
            Err(error) => return (400, ollama_error(error.message)),
        };
        if request.model.is_empty() {
            return (400, ollama_error("model is required"));
        }
        if request.model == self.model_id {
            (200, self.info())
        } else {
            (
                404,
                ollama_error(format!("model '{}' not found", request.model)),
            )
        }
    }
}

// ---------------------------------------------------------------------------
// Ollama generation (/api/generate, /api/chat)
// ---------------------------------------------------------------------------

/// Which generation route an Ollama request belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OllamaGenerationRoute {
    Generate,
    Chat,
}

impl OllamaGenerationRoute {
    fn path(self) -> &'static str {
        match self {
            Self::Generate => "/api/generate",
            Self::Chat => "/api/chat",
        }
    }
}

/// A parsed/validated `POST /api/generate` or `POST /api/chat` request.
///
/// `body` is the canonical chat/completions-shaped body this runtime already
/// knows how to render. The model is *not* checked against the served names
/// here; the serving layer owns that decision.
#[derive(Clone, Debug, PartialEq)]
pub struct OllamaGeneration {
    pub route: OllamaGenerationRoute,
    pub model: String,
    pub stream: bool,
    pub body: Value,
    pub created_at: String,
}

impl OllamaGeneration {
    pub fn parse(
        body: &Value,
        route: OllamaGenerationRoute,
        now: SystemTime,
    ) -> Result<Self, ProtocolError> {
        let object = body
            .as_object()
            .ok_or_else(|| ProtocolError::bad_request("request must be a JSON object"))?;
        let (route_fields, refused): (&[&str], &[&str]) = match route {
            OllamaGenerationRoute::Generate => (
                &["prompt", "tools"],
                &[
                    "system",
                    "raw",
                    "suffix",
                    "images",
                    "template",
                    "keep_alive",
                    "think",
                    "logprobs",
                    "top_logprobs",
                ],
            ),
            OllamaGenerationRoute::Chat => (
                &["messages", "think", "tools"],
                &["keep_alive", "logprobs", "top_logprobs"],
            ),
        };
        // `ember_test` is the serving contract's request-level test object
        // (`serve/test_requests.rs`, docs/49): the serving handler carries it
        // from the original body onto this route's canonical body, so the wire
        // parser admits it and the one boot gate decides.
        for key in object.keys() {
            if !["model", "stream", "options", "format", "ember_test"].contains(&key.as_str())
                && !route_fields.contains(&key.as_str())
                && !refused.contains(&key.as_str())
            {
                return Err(ProtocolError::bad_request(format!("unknown field `{key}`")));
            }
        }
        for key in refused {
            if object.contains_key(*key) {
                return Err(ProtocolError::bad_request(format!(
                    "{key} is not supported"
                )));
            }
        }
        ollama_tools(object.get("tools"))?;
        let model = match object.get("model") {
            None => return Err(ProtocolError::bad_request("missing field `model`")),
            Some(Value::String(model)) if model.is_empty() => {
                return Err(ProtocolError::bad_request("model is required"))
            }
            Some(Value::String(model)) => model.clone(),
            Some(_) => return Err(ProtocolError::bad_request("model must be a string")),
        };
        let stream = match object.get("stream") {
            None | Some(Value::Null) => true,
            Some(Value::Bool(stream)) => *stream,
            Some(_) => return Err(ProtocolError::bad_request("stream must be a boolean")),
        };
        let mut canonical = ollama_options(object.get("options"))?;
        if let Some(format) = ollama_format(object.get("format"))? {
            canonical.insert("response_format".to_string(), format);
        }
        match route {
            OllamaGenerationRoute::Generate => {
                let prompt = match object.get("prompt") {
                    None => return Err(ProtocolError::bad_request("missing field `prompt`")),
                    Some(Value::String(prompt)) if prompt.is_empty() => {
                        return Err(ProtocolError::bad_request(
                            "prompt must be a nonempty string",
                        ))
                    }
                    Some(Value::String(prompt)) => prompt.clone(),
                    Some(_) => return Err(ProtocolError::bad_request("prompt must be a string")),
                };
                canonical.insert("prompt".to_string(), json!(prompt));
            }
            OllamaGenerationRoute::Chat => {
                ollama_think(object.get("think"))?;
                if object.get("think") == Some(&Value::Bool(false)) {
                    // `false` is a real control: the package template's thinking
                    // default must not override the client's request.
                    canonical.insert("thinking".to_string(), json!(false));
                }
                canonical.insert(
                    "messages".to_string(),
                    Value::Array(ollama_chat_messages(object.get("messages"))?),
                );
            }
        }
        canonical.insert("stream".to_string(), json!(stream));
        Ok(Self {
            route,
            model,
            stream,
            body: Value::Object(canonical),
            created_at: ollama_created_at(now),
        })
    }

    /// The canonical builder input path this request renders through.
    pub fn chat_input_path(&self) -> &'static str {
        self.route.path()
    }

    /// The public Ollama route this request arrived on.
    pub fn wire_path(&self) -> &'static str {
        self.route.path()
    }
}

/// The per-request timing fields Ollama reports on the terminal object.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OllamaTiming {
    pub total_duration_ns: u64,
    pub load_duration_ns: u64,
    pub prompt_eval_count: u64,
    pub prompt_eval_cached_count: u64,
    pub prompt_eval_duration_ns: u64,
    pub eval_count: u64,
    pub eval_duration_ns: u64,
}

/// Buffered `POST /api/generate` response.
pub fn ollama_generate_response(
    model: &str,
    created_at: &str,
    response: &str,
    done_reason: &str,
    timing: &OllamaTiming,
) -> Value {
    let mut body = ollama_done_body(model, created_at, done_reason, timing);
    body.insert("response".to_string(), json!(response));
    Value::Object(body)
}

/// Buffered `POST /api/chat` response.
pub fn ollama_chat_response(
    model: &str,
    created_at: &str,
    content: &str,
    done_reason: &str,
    timing: &OllamaTiming,
) -> Value {
    let mut body = ollama_done_body(model, created_at, done_reason, timing);
    body.insert("message".to_string(), ollama_message(content));
    Value::Object(body)
}

/// One nonterminal `POST /api/generate` NDJSON line.
pub fn ollama_generate_chunk(model: &str, created_at: &str, response: &str) -> Value {
    let mut body = ollama_base(model, created_at);
    body.insert("response".to_string(), json!(response));
    body.insert("done".to_string(), json!(false));
    Value::Object(body)
}

/// One nonterminal `POST /api/chat` NDJSON line.
pub fn ollama_chat_chunk(model: &str, created_at: &str, content: &str) -> Value {
    let mut body = ollama_base(model, created_at);
    body.insert("message".to_string(), ollama_message(content));
    body.insert("done".to_string(), json!(false));
    Value::Object(body)
}

/// Render one nonterminal `POST /api/generate` NDJSON line (including trailing
/// `\n`) directly into `out`, preserving exact `preserve_order` key order
/// without allocating intermediate `serde_json::Map` / `Value` objects.
pub fn write_ollama_generate_chunk_into(
    out: &mut Vec<u8>,
    model: &str,
    created_at: &str,
    response: &str,
) {
    out.reserve(48 + model.len() + created_at.len() + response.len());
    out.extend_from_slice(b"{\"model\":");
    super::write_json_str(out, model);
    out.extend_from_slice(b",\"created_at\":");
    super::write_json_str(out, created_at);
    out.extend_from_slice(b",\"response\":");
    super::write_json_str(out, response);
    out.extend_from_slice(b",\"done\":false}\n");
}

/// Render one nonterminal `POST /api/chat` NDJSON line (including trailing
/// `\n`) directly into `out`, preserving exact `preserve_order` key order
/// without allocating intermediate `serde_json::Map` / `Value` objects.
pub fn write_ollama_chat_chunk_into(
    out: &mut Vec<u8>,
    model: &str,
    created_at: &str,
    content: &str,
) {
    out.reserve(76 + model.len() + created_at.len() + content.len());
    out.extend_from_slice(b"{\"model\":");
    super::write_json_str(out, model);
    out.extend_from_slice(b",\"created_at\":");
    super::write_json_str(out, created_at);
    out.extend_from_slice(b",\"message\":{\"role\":\"assistant\",\"content\":");
    super::write_json_str(out, content);
    out.extend_from_slice(b"},\"done\":false}\n");
}

/// The terminal `POST /api/generate` NDJSON line.
pub fn ollama_generate_done(
    model: &str,
    created_at: &str,
    done_reason: &str,
    timing: &OllamaTiming,
) -> Value {
    let mut body = ollama_done_body(model, created_at, done_reason, timing);
    body.insert("response".to_string(), json!(""));
    Value::Object(body)
}

/// The terminal `POST /api/chat` NDJSON line.
pub fn ollama_chat_done(
    model: &str,
    created_at: &str,
    done_reason: &str,
    timing: &OllamaTiming,
) -> Value {
    let mut body = ollama_done_body(model, created_at, done_reason, timing);
    body.insert("message".to_string(), ollama_message(""));
    Value::Object(body)
}

fn write_ollama_done_prefix_into(
    out: &mut Vec<u8>,
    model: &str,
    created_at: &str,
    done_reason: &str,
    timing: &OllamaTiming,
) {
    out.extend_from_slice(b"{\"model\":");
    super::write_json_str(out, model);
    out.extend_from_slice(b",\"created_at\":");
    super::write_json_str(out, created_at);
    out.extend_from_slice(b",\"done\":true,\"done_reason\":");
    super::write_json_str(out, done_reason);
    out.extend_from_slice(b",\"total_duration\":");
    super::write_u64_ascii(out, timing.total_duration_ns);
    out.extend_from_slice(b",\"load_duration\":");
    super::write_u64_ascii(out, timing.load_duration_ns);
    out.extend_from_slice(b",\"prompt_eval_count\":");
    super::write_u64_ascii(out, timing.prompt_eval_count);
    out.extend_from_slice(b",\"prompt_eval_cached_count\":");
    super::write_u64_ascii(out, timing.prompt_eval_cached_count);
    out.extend_from_slice(b",\"prompt_eval_duration\":");
    super::write_u64_ascii(out, timing.prompt_eval_duration_ns);
    out.extend_from_slice(b",\"eval_count\":");
    super::write_u64_ascii(out, timing.eval_count);
    out.extend_from_slice(b",\"eval_duration\":");
    super::write_u64_ascii(out, timing.eval_duration_ns);
}

fn push_ollama_done_prefix_str(
    out: &mut String,
    model: &str,
    created_at: &str,
    done_reason: &str,
    timing: &OllamaTiming,
) {
    out.push_str("{\"model\":");
    super::push_json_str(out, model);
    out.push_str(",\"created_at\":");
    super::push_json_str(out, created_at);
    out.push_str(",\"done\":true,\"done_reason\":");
    super::push_json_str(out, done_reason);
    out.push_str(",\"total_duration\":");
    super::push_u64_str(out, timing.total_duration_ns);
    out.push_str(",\"load_duration\":");
    super::push_u64_str(out, timing.load_duration_ns);
    out.push_str(",\"prompt_eval_count\":");
    super::push_u64_str(out, timing.prompt_eval_count);
    out.push_str(",\"prompt_eval_cached_count\":");
    super::push_u64_str(out, timing.prompt_eval_cached_count);
    out.push_str(",\"prompt_eval_duration\":");
    super::push_u64_str(out, timing.prompt_eval_duration_ns);
    out.push_str(",\"eval_count\":");
    super::push_u64_str(out, timing.eval_count);
    out.push_str(",\"eval_duration\":");
    super::push_u64_str(out, timing.eval_duration_ns);
}

/// Render the buffered `POST /api/generate` JSON body directly into a `String`,
/// matching `ollama_generate_response(...).to_string()` byte-for-byte without
/// allocating an intermediate `serde_json::Map` DOM tree.
pub fn ollama_generate_response_json(
    model: &str,
    created_at: &str,
    response: &str,
    done_reason: &str,
    timing: &OllamaTiming,
) -> String {
    let mut out = String::with_capacity(
        280 + model.len() + created_at.len() + done_reason.len() + response.len(),
    );
    push_ollama_done_prefix_str(&mut out, model, created_at, done_reason, timing);
    out.push_str(",\"response\":");
    super::push_json_str(&mut out, response);
    out.push('}');
    out
}

/// Render the buffered `POST /api/chat` JSON body directly into a `String`,
/// matching `ollama_chat_response(...).to_string()` byte-for-byte without
/// allocating an intermediate `serde_json::Map` DOM tree.
pub fn ollama_chat_response_json(
    model: &str,
    created_at: &str,
    content: &str,
    done_reason: &str,
    timing: &OllamaTiming,
) -> String {
    let mut out = String::with_capacity(
        312 + model.len() + created_at.len() + done_reason.len() + content.len(),
    );
    push_ollama_done_prefix_str(&mut out, model, created_at, done_reason, timing);
    out.push_str(",\"message\":{\"role\":\"assistant\",\"content\":");
    super::push_json_str(&mut out, content);
    out.push_str("}}");
    out
}

/// Render the terminal `POST /api/generate` NDJSON line (including trailing
/// `\n`) directly into `out`, matching `ollama_generate_done(...)` byte-for-byte
/// without allocating intermediate `serde_json::Map` / `Value` objects.
pub fn write_ollama_generate_done_into(
    out: &mut Vec<u8>,
    model: &str,
    created_at: &str,
    done_reason: &str,
    timing: &OllamaTiming,
) {
    out.reserve(296 + model.len() + created_at.len() + done_reason.len());
    write_ollama_done_prefix_into(out, model, created_at, done_reason, timing);
    out.extend_from_slice(b",\"response\":\"\"}\n");
}

/// Render the terminal `POST /api/chat` NDJSON line (including trailing `\n`)
/// directly into `out`, matching `ollama_chat_done(...)` byte-for-byte without
/// allocating intermediate `serde_json::Map` / `Value` objects.
pub fn write_ollama_chat_done_into(
    out: &mut Vec<u8>,
    model: &str,
    created_at: &str,
    done_reason: &str,
    timing: &OllamaTiming,
) {
    out.reserve(328 + model.len() + created_at.len() + done_reason.len());
    write_ollama_done_prefix_into(out, model, created_at, done_reason, timing);
    out.extend_from_slice(b",\"message\":{\"role\":\"assistant\",\"content\":\"\"}}\n");
}

/// One Ollama error line: JSON-escaped, terminated with `\n`.
pub fn ollama_error_line(message: impl fmt::Display) -> String {
    let mut line = ollama_error(message).to_string();
    line.push('\n');
    line
}

fn ollama_base(model: &str, created_at: &str) -> Map<String, Value> {
    let mut body = Map::new();
    body.insert("model".to_string(), json!(model));
    body.insert("created_at".to_string(), json!(created_at));
    body
}

fn ollama_message(content: &str) -> Value {
    json!({"role": "assistant", "content": content})
}

fn ollama_done_body(
    model: &str,
    created_at: &str,
    done_reason: &str,
    timing: &OllamaTiming,
) -> Map<String, Value> {
    let mut body = ollama_base(model, created_at);
    body.insert("done".to_string(), json!(true));
    body.insert("done_reason".to_string(), json!(done_reason));
    body.insert(
        "total_duration".to_string(),
        json!(timing.total_duration_ns),
    );
    body.insert("load_duration".to_string(), json!(timing.load_duration_ns));
    body.insert(
        "prompt_eval_count".to_string(),
        json!(timing.prompt_eval_count),
    );
    body.insert(
        "prompt_eval_cached_count".to_string(),
        json!(timing.prompt_eval_cached_count),
    );
    body.insert(
        "prompt_eval_duration".to_string(),
        json!(timing.prompt_eval_duration_ns),
    );
    body.insert("eval_count".to_string(), json!(timing.eval_count));
    body.insert("eval_duration".to_string(), json!(timing.eval_duration_ns));
    body
}

/// Map the Ollama `options` object onto canonical chat controls. Every key is
/// either mapped or refused; nothing is silently dropped.
fn ollama_options(value: Option<&Value>) -> Result<Map<String, Value>, ProtocolError> {
    let object = match value {
        None | Some(Value::Null) => return Ok(Map::new()),
        Some(Value::Object(object)) => object,
        Some(_) => return Err(ProtocolError::bad_request("options must be an object")),
    };
    let refused = [
        "num_ctx",
        "num_keep",
        "num_batch",
        "num_gpu",
        "num_thread",
        "repeat_last_n",
        "typical_p",
        "tfs_z",
        "mirostat",
        "mirostat_tau",
        "mirostat_eta",
    ];
    let mut canonical = Map::new();
    for (key, value) in object {
        if refused.contains(&key.as_str()) {
            return Err(ProtocolError::bad_request(format!(
                "{key} is not supported"
            )));
        }
        match key.as_str() {
            "temperature" | "top_p" | "min_p" | "repeat_penalty" => {
                if value.is_null() {
                    continue;
                }
                let number = value
                    .as_f64()
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| {
                        ProtocolError::bad_request(format!("{key} must be a finite number"))
                    })?;
                let target = if key == "repeat_penalty" {
                    "repetition_penalty"
                } else {
                    key.as_str()
                };
                // Emit a float even when the client wrote an integer (`0`,
                // `1`): the shared request type gate distinguishes JSON
                // integers from floats, and a cooperative client sending
                // `temperature: 0` must be served, not rejected.
                canonical.insert(target.to_string(), json!(number));
            }
            "top_k" => {
                if value.is_null() {
                    continue;
                }
                // Any JSON integer; the package range (or the fallback clamp)
                // decides the staged count, and `-1` is the keep-all sentinel.
                let top_k = value
                    .as_i64()
                    .or_else(|| {
                        value
                            .as_u64()
                            .map(|value| value.min(i64::MAX as u64) as i64)
                    })
                    .ok_or_else(|| ProtocolError::bad_request("top_k must be an integer"))?;
                canonical.insert("top_k".to_string(), json!(top_k));
            }
            "seed" => {
                if value.is_null() {
                    continue;
                }
                let seed = value.as_u64().ok_or_else(|| {
                    ProtocolError::bad_request("seed must be a non-negative integer")
                })?;
                canonical.insert("seed".to_string(), json!(seed));
            }
            "num_predict" => {
                if value.is_null() {
                    continue;
                }
                let max_tokens = value.as_i64().filter(|value| *value > 0).ok_or_else(|| {
                    ProtocolError::bad_request("num_predict must be a positive integer")
                })?;
                canonical.insert("max_tokens".to_string(), json!(max_tokens));
            }
            "stop" => {
                if value.is_null() {
                    continue;
                }
                canonical.insert("stop".to_string(), json!(ollama_stop_strings(value)?));
            }
            other => {
                return Err(ProtocolError::bad_request(format!(
                    "unknown option `{other}`"
                )))
            }
        }
    }
    Ok(canonical)
}

fn ollama_stop_strings(value: &Value) -> Result<Vec<String>, ProtocolError> {
    match value {
        Value::String(stop) => Ok(vec![stop.clone()]),
        Value::Array(stops) => stops
            .iter()
            .map(|stop| {
                stop.as_str().map(str::to_string).ok_or_else(|| {
                    ProtocolError::bad_request("stop must be a string or an array of strings")
                })
            })
            .collect(),
        _ => Err(ProtocolError::bad_request(
            "stop must be a string or an array of strings",
        )),
    }
}

/// Map Ollama's `format` onto the canonical chat `response_format` grammar lane.
fn ollama_format(value: Option<&Value>) -> Result<Option<Value>, ProtocolError> {
    let Some(value) = value.filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    match value {
        Value::String(format) if format == "json" => Ok(Some(json!({"type": "json_object"}))),
        Value::Object(schema) => Ok(Some(json!({
            "type": "json_schema",
            "json_schema": {"name": "ollama", "schema": schema},
        }))),
        other => Err(ProtocolError::bad_request(format!(
            "format must be \"json\" or a JSON schema object, got {other}"
        ))),
    }
}

/// `/api/chat` and `/api/generate` accept an omitted, `null` or empty `tools`
/// array only: ollama-python sends `tools: []` on every chat call by default.
/// A nonempty array would promise tool execution this runtime never performs,
/// so it is refused with the historical message; any other type is a shape
/// error rather than a capability refusal.
fn ollama_tools(value: Option<&Value>) -> Result<(), ProtocolError> {
    match value {
        None | Some(Value::Null) => Ok(()),
        Some(Value::Array(tools)) if tools.is_empty() => Ok(()),
        Some(Value::Array(_)) => Err(ProtocolError::bad_request("tools is not supported")),
        Some(_) => Err(ProtocolError::bad_request("tools must be an array")),
    }
}

/// `/api/chat` accepts `think: false`/`null` only: this runtime never returns a
/// `thinking` field, so `true` or a level string would be a false promise.
fn ollama_think(value: Option<&Value>) -> Result<(), ProtocolError> {
    match value {
        None | Some(Value::Null) | Some(Value::Bool(false)) => Ok(()),
        Some(Value::Bool(true)) => Err(ProtocolError::bad_request(
            "think is not supported: this runtime does not return a thinking field",
        )),
        Some(_) => Err(ProtocolError::bad_request(
            "think must be a boolean or null",
        )),
    }
}

/// Decode `/api/chat` messages. Only `{role, content}` survives; images, tool
/// calls, tool roles and assistant prefills are refused by name.
fn ollama_chat_messages(value: Option<&Value>) -> Result<Vec<Value>, ProtocolError> {
    let messages = value
        .and_then(Value::as_array)
        .filter(|messages| !messages.is_empty())
        .ok_or_else(|| ProtocolError::bad_request("messages must be a nonempty array"))?;
    let mut parsed = Vec::with_capacity(messages.len());
    for message in messages {
        let object = message
            .as_object()
            .ok_or_else(|| ProtocolError::bad_request("each message must be an object"))?;
        for key in object.keys() {
            match key.as_str() {
                "role" | "content" => {}
                "images" => {
                    return Err(ProtocolError::bad_request(
                        "message images are not supported on /api/chat",
                    ))
                }
                "tool_calls" => {
                    return Err(ProtocolError::bad_request(
                        "message tool_calls are not supported on /api/chat",
                    ))
                }
                other => {
                    return Err(ProtocolError::bad_request(format!(
                        "unknown message field `{other}`"
                    )))
                }
            }
        }
        let role = object
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| ProtocolError::bad_request("message role must be a string"))?;
        if role == "tool" {
            return Err(ProtocolError::bad_request(
                "tool messages are not supported: this runtime does not execute tools",
            ));
        }
        if !["system", "user", "assistant"].contains(&role) {
            return Err(ProtocolError::bad_request(
                "message role must be system, user, assistant, or tool",
            ));
        }
        let content = object
            .get("content")
            .and_then(Value::as_str)
            .ok_or_else(|| ProtocolError::bad_request("message content must be a string"))?;
        parsed.push(json!({"role": role, "content": content}));
    }
    if parsed
        .last()
        .and_then(|message| message.get("role"))
        .and_then(Value::as_str)
        == Some("assistant")
    {
        return Err(ProtocolError::bad_request(
            "assistant prefill is not supported on /api/chat",
        ));
    }
    Ok(parsed)
}

/// `created_at` in RFC 3339 UTC with nanosecond precision, using only `std`.
pub fn ollama_created_at(when: SystemTime) -> String {
    let (seconds, nanos) = match when.duration_since(UNIX_EPOCH) {
        Ok(elapsed) => (elapsed.as_secs() as i64, elapsed.subsec_nanos()),
        Err(error) => {
            let elapsed = error.duration();
            let mut seconds = -(elapsed.as_secs() as i64);
            let nanos = elapsed.subsec_nanos();
            if nanos == 0 {
                (seconds, 0)
            } else {
                seconds -= 1;
                (seconds, 1_000_000_000 - nanos)
            }
        }
    };
    let days = seconds.div_euclid(86_400);
    let seconds_of_day = seconds.rem_euclid(86_400);
    let hour = seconds_of_day / 3_600;
    let minute = (seconds_of_day % 3_600) / 60;
    let second = seconds_of_day % 60;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{nanos:09}Z")
}

/// Howard Hinnant's `civil_from_days`: days since 1970-01-01 to a civil date.
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = year + i64::from(month <= 2);
    (year, month, day)
}

// ---------------------------------------------------------------------------
// /v1/models card
// ---------------------------------------------------------------------------

/// The sampling record `/v1/models` publishes under `flare`.
///
/// `ranges` is `Some` only when the package declares a
/// `DefaultSamplingParameters` record. Ember's generation-config/CLI fallback
/// keeps a client value instead of pinning it, so publishing an all-null range
/// block there would claim a pinning rule the server does not apply
/// (review 416 N3).
pub struct SamplingCard {
    /// The eight scalar defaults; never carries the ranges.
    pub defaults: Value,
    /// The declared inclusive ranges, `None` when there is no package record.
    pub ranges: Option<Value>,
    /// `--greedy` is on: every request stages `top_k = 1`.
    pub greedy: bool,
}

/// The served model card. The `flare` block is what the reference publishes;
/// the `permission` block is the single model permission it synthesises.
#[allow(clippy::too_many_arguments)]
pub fn model_card(
    id: &str,
    created: u64,
    max_model_len: u64,
    vocab_size: u64,
    max_top_logprobs: u64,
    max_concurrency: u64,
    prefill_chunk_size: u64,
    default_max_tokens: u64,
    sampling: SamplingCard,
    image_limits: &ImageLimits,
    audio: bool,
    output_modalities: Vec<&str>,
    tools: bool,
    structured_output: bool,
    // `full` or `skip`; the model card must say which model it serves.
    engram: &str,
    // Whether this boot computes the official model (`full`).
    engram_conformant: bool,
) -> Value {
    // Input modality order is part of the client contract: `text` stays index 0
    // for every package, then image, then audio. Output modalities are supplied
    // by the caller and keep their own truthful list (audio input is not audio
    // output).
    let mut input_modalities = vec!["text"];
    if image_limits.max_images > 0 {
        input_modalities.push("image");
    }
    if audio {
        input_modalities.push("audio");
    }
    let mut flare = json!({
        "vocab_size": vocab_size,
        "max_top_logprobs": max_top_logprobs,
        "max_concurrency": max_concurrency,
        "prefill_chunk_size": prefill_chunk_size,
        "default_max_tokens": default_max_tokens,
        "sampling_defaults": sampling.defaults,
        "sampling_declared": sampling.ranges.is_some(),
        // The card's control state, not a client control: a tool that compares
        // exact tokens reads this instead of assuming `temperature: 0`.
        "greedy": sampling.greedy,
        "max_images_per_prompt": image_limits.max_images,
        "max_image_tokens_per_prompt": image_limits.max_image_tokens,
        "image_feature_window_tokens": image_limits.feature_window,
        "max_image_tokens_per_image": image_limits.max_tokens_per_image,
        "max_image_pixels": image_limits.max_pixels,
        "max_image_bytes": image_limits.max_bytes,
        "input_modalities": input_modalities,
        "output_modalities": output_modalities,
        // Both are derived from the package's validated grammar claim; they are
        // false on a package that does not declare one.
        "tools": tools,
        "structured_output": structured_output,
        // The Engram arm is part of the served model's identity: `skip` is a
        // non-conformant no-Engram image, not a variant of the same model.
        "engram": engram,
        "engram_conformant": engram_conformant,
    });
    if flare["max_image_tokens_per_prompt"].is_null() {
        flare["max_image_tokens_per_prompt"] = json!(0);
    }
    // Ranges are published once, and only when the package declared them.
    if let Some(ranges) = sampling.ranges {
        flare["sampling_ranges"] = ranges;
    }
    json!({
        "id": id,
        "object": "model",
        "created": created,
        "owned_by": "local",
        "root": id,
        "parent": Value::Null,
        "max_model_len": max_model_len,
        // DeepSeek's model card names the same capacity `context_window`
        // ("the total token capacity of the context window, counting both
        // input and output tokens"); a DeepSeek-native client reads that
        // spelling, so the card publishes both.
        "context_window": max_model_len,
        "permission": [{
            "id": format!("modelperm-{created}-0"),
            "object": "model_permission",
            "created": created,
            "allow_create_engine": false,
            "allow_sampling": true,
            "allow_logprobs": max_top_logprobs > 0,
            "allow_search_indices": false,
            "allow_view": true,
            "allow_fine_tuning": false,
            "organization": "*",
            "group": Value::Null,
            "is_blocking": false,
        }],
        "flare": flare,
    })
}

/// Image admission limits advertised on the model card. All zero means text-only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageLimits {
    pub max_images: u64,
    pub max_image_tokens: u64,
    pub feature_window: u64,
    pub max_tokens_per_image: u64,
    pub max_pixels: u64,
    pub max_bytes: u64,
}
