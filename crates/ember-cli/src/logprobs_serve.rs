//! Serving-side logprob contract: request validation, response mapping, finite
//! enforcement, and logits-dump provenance.
//!
//! This module is deliberately pure: it does not own a socket, a CUDA context,
//! or the launch loop. It is the exact contract `serve.rs` will call when the
//! program owner opens the integration window (`docs/56-logprobs-implementation.md`
//! §6). The pure decoder, geometry, flag upload and OpenAI shape live in
//! `ember_core::logprobs`; this module turns them into the pieces a server
//! handler needs:
//!
//! * parse `logprobs` / `top_logprobs` (and the other chat logprob controls)
//!   **before** any SSE header, returning a status/code/body the existing
//!   `reject_request`/`error_response` plumbing can use;
//! * attach `choices[0].logprobs` for a non-streaming chat reply;
//! * produce the same `{"content": [...]}` object for an SSE chunk, aligned to
//!   the tokens that chunk publishes;
//! * reject NaN and ±Inf at the boundary — the reference's decoder rejects NaN,
//!   but an infinite value is just as unusable on the wire;
//! * record the acceptance dump's sha256, byte size and launch index, so no
//!   numerical receipt can cite an unpinned file.
//!
//! This is the `/v1/chat/completions` contract. Chat streaming and non-stream
//! replies carry the same `{"content": [...]}` object. The legacy completions
//! form (`tokens`, `token_logprobs`, `top_logprobs`, `text_offset`) is built
//! here as `legacy_logprobs_value` for the M24 proven-producer path
//! (`docs/56-logprobs-implementation.md` §3-4).
//!
//! No GPU, live endpoint or numerical-quality claim is made here. The tests are
//! CPU-only and pin exact strings, sizes and hashes.

use ember_core::logprobs::{
    chat_content, validate_chat_logprobs, validate_chat_logprobs_protocol, LogprobGeometry,
    LogprobPlan, LogprobRejection, ResponseOptions, TokenLogprob, MAX_TOP_LOGPROBS,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashSet;

/// HTTP status for every request-side logprob refusal. The server's existing
/// `400 Bad Request` path uses this exact string.
pub const STATUS_BAD_REQUEST: &str = "400 Bad Request";
/// HTTP status for a device/package output that cannot be represented as JSON.
pub const STATUS_INTERNAL_SERVER_ERROR: &str = "500 Internal Server Error";

/// A decoded table contained NaN or ±Inf. This is an output fault, not a
/// request the client can fix, hence 500 `server_error`.
pub const CODE_INVALID_LOGPROB_OUTPUT: &str = "invalid_logprob_output";

/// The serving request's logprob controls after validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatLogprobRequest {
    /// What the decoder must produce: chosen-only (`top = 0`) or `top`
    /// alternatives, and whether the request used explicit token ids.
    pub plan: LogprobPlan,
    /// `return_tokens_as_token_ids`: render `token` as `token_id:<id>` instead
    /// of the token's text. `bytes` is unaffected.
    pub tokens_as_token_ids: bool,
    /// `logprob_token_ids` in request order (empty for natural top-K). The
    /// caller uploads this per lane when non-empty.
    pub logprob_token_ids: Vec<u32>,
}

impl ChatLogprobRequest {
    /// The options the chat response mapping needs for this request.
    pub fn response_options(&self) -> ResponseOptions {
        ResponseOptions {
            top: self.plan.top,
            token_ids: self.tokens_as_token_ids,
            selection: self.plan.selection,
        }
    }
}

/// A request-side or output-side logprob failure, carrying the exact pieces the
/// server's error plumbing writes. `body()` is the OpenAI-shaped body; a
/// handler can also downcast this value and use `status()`/`error_type()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogprobHttpError {
    status: &'static str,
    code: &'static str,
    message: String,
}

impl LogprobHttpError {
    fn invalid(message: impl Into<String>) -> Self {
        Self {
            status: STATUS_BAD_REQUEST,
            code: "invalid_request",
            message: message.into(),
        }
    }

    /// Map the pure request contract's named rejection to the HTTP surface.
    pub fn from_rejection(rejection: &LogprobRejection) -> Self {
        Self {
            status: STATUS_BAD_REQUEST,
            code: rejection.code(),
            message: rejection.message(),
        }
    }

    /// A device table or tokenizer failure that the client cannot repair.
    pub fn invalid_output(message: impl Into<String>) -> Self {
        Self {
            status: STATUS_INTERNAL_SERVER_ERROR,
            code: CODE_INVALID_LOGPROB_OUTPUT,
            message: message.into(),
        }
    }

    /// A server-side invariant failed before any output could be written.
    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            status: STATUS_INTERNAL_SERVER_ERROR,
            code: "internal_error",
            message: message.into(),
        }
    }

    /// The package declares a surface Ember cannot prove or parse. This is a
    /// request-side 400 with the named package code, never a fabricated table.
    pub fn surface(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: STATUS_BAD_REQUEST,
            code,
            message: message.into(),
        }
    }

    pub fn status(&self) -> &'static str {
        self.status
    }

    pub fn code(&self) -> &'static str {
        self.code
    }

    pub fn message(&self) -> &str {
        &self.message
    }

    /// `invalid_request_error` for a 400, `server_error` for a 500. This is the
    /// `type` field in the OpenAI error body.
    pub fn error_type(&self) -> &'static str {
        if self.status == STATUS_BAD_REQUEST {
            "invalid_request_error"
        } else {
            "server_error"
        }
    }

    /// The public error body, matching `openai_error` in `serve.rs`.
    pub fn body(&self) -> String {
        json!({
            "error": {
                "message": self.message,
                "type": self.error_type(),
                "param": Value::Null,
                "code": self.code,
            }
        })
        .to_string()
    }
}

impl std::fmt::Display for LogprobHttpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for LogprobHttpError {}

fn optional_bool(req: &Value, name: &str) -> Result<Option<bool>, LogprobHttpError> {
    match req.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(LogprobHttpError::invalid(format!(
            "{name} must be a boolean"
        ))),
    }
}

fn optional_integer(
    req: &Value,
    name: &str,
    range_message: &str,
) -> Result<Option<i64>, LogprobHttpError> {
    match req.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(value)) => value
            .as_i64()
            .map(Some)
            .ok_or_else(|| LogprobHttpError::invalid(format!("{name} must be {range_message}"))),
        Some(_) => Err(LogprobHttpError::invalid(format!(
            "{name} must be {range_message}"
        ))),
    }
}

fn parse_token_ids(req: &Value) -> Result<Vec<u32>, LogprobHttpError> {
    const MESSAGE: &str = "logprob_token_ids must be an array of nonnegative int32 token ids";
    match req.get("logprob_token_ids") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => {
            let mut ids = Vec::with_capacity(items.len());
            let mut seen = HashSet::with_capacity(items.len());
            for item in items {
                let id = item
                    .as_u64()
                    .and_then(|id| i32::try_from(id).ok())
                    .ok_or_else(|| LogprobHttpError::invalid(MESSAGE))?
                    as u32;
                // First occurrence wins, as in the reference. De-duplicate
                // before the width check and before the id vector reaches the
                // selection buffers. A set keeps a large duplicate array
                // linear instead of scanning the vector for every element.
                if seen.insert(id) {
                    ids.push(id);
                }
            }
            Ok(ids)
        }
        Some(_) => Err(LogprobHttpError::invalid(MESSAGE)),
    }
}

/// Parse and validate the chat-completions logprob controls **before** a
/// streaming response starts.
///
/// `geometry` is the package capability from `LoadPlan::logprob_geometry()`;
/// `None` means the package has no logprob buffers (every flarepack pack today),
/// so any request that asks for logprobs is refused with
/// `logprobs_unavailable`. Type errors and protocol ranges are reported first,
/// matching the reference's parse order, then the package capability.
///
/// `Ok(None)` is the no-logprobs request (absent/false `logprobs` and no active
/// control); the caller leaves `choices[].logprobs` null as today.
///
/// `stream` is parsed here too, because the reference refuses
/// `prompt_logprobs` with `stream: true` before the capability check and with a
/// stream-specific message.
pub fn parse_chat_logprobs(
    req: &Value,
    geometry: Option<&LogprobGeometry>,
) -> Result<Option<ChatLogprobRequest>, LogprobHttpError> {
    parse_chat_logprobs_with_surface(req, geometry, None)
}

const TOP_LOGPROBS_RANGE_EXPECTED: &str = "an integer from 0 through 20";
const _: () = assert!(MAX_TOP_LOGPROBS == 20);

/// Validate only the protocol controls on a chat request, before any
/// package-surface decision. This is the shared entry the scored-prefill
/// refusal path uses so an out-of-range request keeps its `invalid_request`
/// class even when the package declares (or malforms) that other surface.
pub fn validate_chat_logprobs_protocol_request(req: &Value) -> Result<(), LogprobHttpError> {
    let logprobs = optional_bool(req, "logprobs")?;
    let stream = optional_bool(req, "stream")?.unwrap_or(false);
    let top_logprobs = optional_integer(req, "top_logprobs", TOP_LOGPROBS_RANGE_EXPECTED)?;
    let prompt_logprobs = optional_integer(req, "prompt_logprobs", TOP_LOGPROBS_RANGE_EXPECTED)?;
    if stream && prompt_logprobs.is_some() {
        return Err(LogprobHttpError::invalid(
            "prompt_logprobs are not available when stream=true; use echo with logprobs",
        ));
    }
    optional_bool(req, "return_tokens_as_token_ids")?;
    let logprob_token_ids = parse_token_ids(req)?;
    let selection_width = Some(logprob_token_ids.len()).filter(|width| *width > 0);
    validate_chat_logprobs_protocol(logprobs, top_logprobs, selection_width, prompt_logprobs)
        .map_err(|rejection| LogprobHttpError::from_rejection(&rejection))
}

/// [`parse_chat_logprobs`] with the boot's typed package-surface verdict.
///
/// `surface` distinguishes "this package declares no generation surface"
/// (`None`, the historical `logprobs_unavailable`) from "it declares one that
/// is malformed or whose signed producer could not be proven" (a named 400).
/// Protocol type/range errors are still reported first.
pub fn parse_chat_logprobs_with_surface(
    req: &Value,
    geometry: Option<&LogprobGeometry>,
    surface: Option<&crate::logprobs_claim::SurfaceError>,
) -> Result<Option<ChatLogprobRequest>, LogprobHttpError> {
    let logprobs = optional_bool(req, "logprobs")?;
    let stream = optional_bool(req, "stream")?.unwrap_or(false);
    let top_logprobs = optional_integer(req, "top_logprobs", TOP_LOGPROBS_RANGE_EXPECTED)?;
    let prompt_logprobs = optional_integer(req, "prompt_logprobs", TOP_LOGPROBS_RANGE_EXPECTED)?;
    if stream && prompt_logprobs.is_some() {
        return Err(LogprobHttpError::invalid(
            "prompt_logprobs are not available when stream=true; use echo with logprobs",
        ));
    }
    let tokens_as_token_ids = optional_bool(req, "return_tokens_as_token_ids")?.unwrap_or(false);
    let logprob_token_ids = parse_token_ids(req)?;
    let selection_width = Some(logprob_token_ids.len()).filter(|width| *width > 0);
    // Protocol ranges and relationships precede the package-surface verdict:
    // `top_logprobs=21` is an invalid request on every package, including one
    // whose declared producer is malformed or unproven.
    validate_chat_logprobs_protocol(logprobs, top_logprobs, selection_width, prompt_logprobs)
        .map_err(|rejection| LogprobHttpError::from_rejection(&rejection))?;
    if geometry.is_none() {
        if let Some(surface) = surface {
            let asks_generation = logprobs == Some(true)
                || top_logprobs.unwrap_or(0) > 0
                || !logprob_token_ids.is_empty();
            if asks_generation {
                return Err(LogprobHttpError::surface(
                    surface.code,
                    surface.detail.clone(),
                ));
            }
        }
    }
    let (package_top, package_selection_ids) = geometry.map_or((0, false), |geometry| {
        (geometry.top_k, geometry.selection_ids)
    });
    let plan = validate_chat_logprobs(
        package_top,
        package_selection_ids,
        logprobs,
        top_logprobs,
        selection_width,
        prompt_logprobs,
    )
    .map_err(|rejection| LogprobHttpError::from_rejection(&rejection))?;
    Ok(plan.map(|plan| ChatLogprobRequest {
        plan,
        tokens_as_token_ids,
        logprob_token_ids,
    }))
}

/// Reject a decoded value that cannot be put on the wire. The reference decoder
/// already rejects NaN; an infinite chosen or alternative value is rejected
/// here because it serializes as an unusable number and no finite logprob can be
/// larger than zero or smaller than `-inf` in a sampled distribution.
pub fn ensure_finite(entries: &[TokenLogprob]) -> Result<(), LogprobHttpError> {
    for (position, entry) in entries.iter().enumerate() {
        if !entry.logprob.is_finite() {
            return Err(LogprobHttpError::invalid_output(format!(
                "generation logprob at position {position} is not finite"
            )));
        }
        for (alternative, &(id, logprob)) in entry.top.iter().enumerate() {
            if !logprob.is_finite() {
                return Err(LogprobHttpError::invalid_output(format!(
                    "generation logprob alternative {alternative} (token {id}) at position \
                     {position} is not finite"
                )));
            }
        }
    }
    Ok(())
}

/// Slice a lane's decoded positions down to the tokens the caller actually
/// published. A record can carry up to eight positions while `max_tokens` (or a
/// stop) publishes fewer; the entries beyond the published prefix must not
/// reach the wire. A short decode or an id mismatch is a wrong-frame/stale read
/// and fails instead of returning a plausible-looking entry.
pub fn published_entries<'a>(
    decoded: &'a [TokenLogprob],
    published: &[u32],
) -> Result<&'a [TokenLogprob], LogprobHttpError> {
    if published.len() > decoded.len() {
        return Err(LogprobHttpError::invalid_output(format!(
            "published {} tokens but only {} logprob positions were decoded",
            published.len(),
            decoded.len()
        )));
    }
    for (position, (&token, entry)) in published.iter().zip(decoded).enumerate() {
        if token != entry.token {
            return Err(LogprobHttpError::invalid_output(format!(
                "published token {token} at position {position} does not match decoded token {}",
                entry.token
            )));
        }
    }
    Ok(&decoded[..published.len()])
}

/// Build `choices[0].logprobs = {"content": [...]}`, using only the entries the
/// published token stream covers. The same object is attached to a non-streaming
/// chat reply and to each streaming choice frame; the concatenated `content`
/// arrays of a stream equal the non-streaming list in order and value
/// (`docs/56-logprobs-implementation.md` §4).
///
/// `bytes_of` is the package tokenizer's per-token byte lookup
/// (`Tokenizer::token_bytes`); `bytes` is authoritative because a byte-fallback
/// piece can be invalid UTF-8. The chosen token is a separate field and is not
/// forced into the natural top-K list; in selection mode `decode_frame` already
/// appends it to the stored alternatives.
pub fn chat_logprobs_value(
    decoded: &[TokenLogprob],
    published: &[u32],
    options: ResponseOptions,
    bytes_of: &dyn Fn(u32) -> Option<Vec<u8>>,
) -> Result<Value, LogprobHttpError> {
    let entries = published_entries(decoded, published)?;
    ensure_finite(entries)?;
    chat_content(entries, options, bytes_of)
        .map_err(|error| LogprobHttpError::invalid_output(error.to_string()))
}

/// Zero-allocation streaming variant of [`chat_logprobs_value`]: applies the
/// same published-entry and finiteness checks and builds a direct `Serialize`
/// wire view borrowing decoded token slices from `bytes_of` with zero
/// intermediate `serde_json::Map`, `Value`, `String`, or `Vec<u8>` allocations.
pub fn chat_logprobs_wire<'a, F>(
    decoded: &'a [TokenLogprob],
    published: &[u32],
    options: ResponseOptions,
    bytes_of: F,
) -> Result<ember_core::logprobs::ChatContentWire<'a, F>, LogprobHttpError>
where
    F: Fn(u32) -> Option<&'a [u8]>,
{
    let entries = published_entries(decoded, published)?;
    ensure_finite(entries)?;
    ember_core::logprobs::chat_content_wire(entries, options, bytes_of)
        .map_err(|error| LogprobHttpError::invalid_output(error.to_string()))
}

/// The legacy `/v1/completions` `choices[].logprobs` object.
///
/// `offset` is the absolute byte offset of the first entry in the generated
/// text (0 for a buffered reply; the running offset for an SSE chunk). Returns
/// the object and the number of raw token bytes it covers, so a stream can
/// advance `text_offset` without re-decoding the whole answer. Values are the
/// same decoded `TokenLogprob`s the chat surface uses; only the wire shape
/// differs (`tokens`/`token_logprobs`/`top_logprobs`/`text_offset`, with no
/// `bytes` member and a token→logprob object per position).
pub fn legacy_logprobs_value(
    entries: &[TokenLogprob],
    offset: usize,
    options: ResponseOptions,
    bytes_of: &dyn Fn(u32) -> Option<Vec<u8>>,
) -> Result<(Value, usize), LogprobHttpError> {
    ensure_finite(entries)?;
    let mut cache: std::collections::HashMap<u32, (String, usize)> =
        std::collections::HashMap::with_capacity(entries.len().min(256));
    let mut resolve_token = |id: u32| -> Result<(String, usize), LogprobHttpError> {
        if let Some((token, byte_len)) = cache.get(&id) {
            return Ok((token.clone(), *byte_len));
        }
        let bytes = bytes_of(id).ok_or_else(|| {
            LogprobHttpError::invalid_output(format!("logprob token {id} has no tokenizer bytes"))
        })?;
        let byte_len = bytes.len();
        let token = if options.token_ids {
            format!("token_id:{id}")
        } else {
            match std::str::from_utf8(&bytes) {
                Ok(s) => s.to_owned(),
                Err(_) => String::from_utf8_lossy(&bytes).into_owned(),
            }
        };
        cache.insert(id, (token.clone(), byte_len));
        Ok((token, byte_len))
    };
    let f32_value =
        |lp: f32| serde_json::Number::from_f64(f64::from(lp)).map_or(Value::Null, Value::Number);
    let mut tokens = Vec::with_capacity(entries.len());
    let mut token_logprobs = Vec::with_capacity(entries.len());
    let mut top_logprobs = Vec::with_capacity(entries.len());
    let mut text_offset = Vec::with_capacity(entries.len());
    let mut at = offset;
    for entry in entries {
        let (token, byte_len) = resolve_token(entry.token)?;
        tokens.push(Value::String(token));
        token_logprobs.push(f32_value(entry.logprob));
        text_offset.push(Value::Number(at.into()));
        at = at.checked_add(byte_len).ok_or_else(|| {
            LogprobHttpError::invalid_output("completions logprob text offset overflows")
        })?;
        let take = if options.selection {
            entry.top.len()
        } else {
            options.top.min(entry.top.len())
        };
        let mut alternatives = serde_json::Map::with_capacity(take);
        for &(id, logprob) in entry.top.iter().take(take) {
            let (token, _) = resolve_token(id)?;
            alternatives.insert(token, f32_value(logprob));
        }
        top_logprobs.push(Value::Object(alternatives));
    }
    let mut root = serde_json::Map::with_capacity(4);
    root.insert("tokens".into(), Value::Array(tokens));
    root.insert("token_logprobs".into(), Value::Array(token_logprobs));
    root.insert("top_logprobs".into(), Value::Array(top_logprobs));
    root.insert("text_offset".into(), Value::Array(text_offset));
    Ok((Value::Object(root), at - offset))
}

/// Zero-DOM wire form of [`legacy_logprobs_value`] for streaming `/v1/completions`
/// responses.
pub struct LegacyLogprobsWire<'a, F> {
    entries: &'a [TokenLogprob],
    offset: usize,
    options: ResponseOptions,
    bytes_of: F,
}

/// Validate every entry and referenced token upfront identically to
/// [`legacy_logprobs_value`], returning a direct JSON writer and the raw byte
/// count covered so callers can advance `text_offset` without building a
/// `serde_json::Value` DOM or per-chunk `HashMap`.
pub fn legacy_logprobs_wire<'a, F>(
    entries: &'a [TokenLogprob],
    offset: usize,
    options: ResponseOptions,
    bytes_of: F,
) -> Result<(LegacyLogprobsWire<'a, F>, usize), LogprobHttpError>
where
    F: Fn(u32) -> Option<&'a [u8]>,
{
    ensure_finite(entries)?;
    let mut at = offset;
    for entry in entries {
        let bytes = bytes_of(entry.token).ok_or_else(|| {
            LogprobHttpError::invalid_output(format!(
                "logprob token {} has no tokenizer bytes",
                entry.token
            ))
        })?;
        at = at.checked_add(bytes.len()).ok_or_else(|| {
            LogprobHttpError::invalid_output("completions logprob text offset overflows")
        })?;
        let take = if options.selection {
            entry.top.len()
        } else {
            options.top.min(entry.top.len())
        };
        for &(id, _) in entry.top.iter().take(take) {
            if bytes_of(id).is_none() {
                return Err(LogprobHttpError::invalid_output(format!(
                    "logprob token {id} has no tokenizer bytes"
                )));
            }
        }
    }
    Ok((
        LegacyLogprobsWire {
            entries,
            offset,
            options,
            bytes_of,
        },
        at - offset,
    ))
}

fn write_legacy_top_object<'a, F>(
    out: &mut Vec<u8>,
    top: &[(u32, f32)],
    token_ids: bool,
    bytes_of: &F,
) where
    F: Fn(u32) -> Option<&'a [u8]>,
{
    use ember_core::logprobs::{write_logprob_f32, write_logprob_token_text};

    out.push(b'{');
    if top.is_empty() {
        out.push(b'}');
        return;
    }
    if top.len() == 1 {
        let (id, lp) = top[0];
        let bytes = bytes_of(id).expect("legacy_logprobs_wire validated every token id upfront");
        write_logprob_token_text(out, id, bytes, token_ids);
        out.push(b':');
        write_logprob_f32(out, lp);
        out.push(b'}');
        return;
    }
    if token_ids {
        // `token_id:<id>` is injective in `id`; keep first position, last value.
        if top.len() <= 20 {
            let mut dedup = [(0u32, 0.0f32); 20];
            let mut len = 0usize;
            for &(id, lp) in top {
                if let Some(existing) = dedup[..len].iter_mut().find(|(k, _)| *k == id) {
                    existing.1 = lp;
                } else {
                    dedup[len] = (id, lp);
                    len += 1;
                }
            }
            for (idx, &(id, lp)) in dedup[..len].iter().enumerate() {
                if idx > 0 {
                    out.push(b',');
                }
                write_logprob_token_text(out, id, &[], true);
                out.push(b':');
                write_logprob_f32(out, lp);
            }
        } else {
            let mut dedup: Vec<(u32, f32)> = Vec::with_capacity(top.len());
            for &(id, lp) in top {
                if let Some(existing) = dedup.iter_mut().find(|(k, _)| *k == id) {
                    existing.1 = lp;
                } else {
                    dedup.push((id, lp));
                }
            }
            for (idx, &(id, lp)) in dedup.iter().enumerate() {
                if idx > 0 {
                    out.push(b',');
                }
                write_logprob_token_text(out, id, &[], true);
                out.push(b':');
                write_logprob_f32(out, lp);
            }
        }
        out.push(b'}');
        return;
    }

    // Natural top-K fast path: stack-only first-position / last-value dedup
    // whenever every slice is valid UTF-8 (equality on valid UTF-8 bytes is
    // identical to equality on lossy decoded strings).
    if top.len() <= 20 {
        let mut dedup: [(&[u8], f32); 20] = [(&[], 0.0); 20];
        let mut len = 0usize;
        let mut all_valid = true;
        for &(id, lp) in top {
            let bytes =
                bytes_of(id).expect("legacy_logprobs_wire validated every token id upfront");
            if std::str::from_utf8(bytes).is_err() {
                all_valid = false;
                break;
            }
            if let Some(existing) = dedup[..len].iter_mut().find(|(k, _)| *k == bytes) {
                existing.1 = lp;
            } else {
                dedup[len] = (bytes, lp);
                len += 1;
            }
        }
        if all_valid {
            for (idx, &(bytes, lp)) in dedup[..len].iter().enumerate() {
                if idx > 0 {
                    out.push(b',');
                }
                write_logprob_token_text(out, 0, bytes, false);
                out.push(b':');
                write_logprob_f32(out, lp);
            }
            out.push(b'}');
            return;
        }
    }

    // General path (invalid UTF-8 byte-fallback tokens that may collide on
    // `\u{FFFD}` or wide explicit selections > 20): preserve `serde_json::Map`
    // first-position / last-value semantics exactly.
    let mut dedup: Vec<(std::borrow::Cow<'a, str>, f32)> = Vec::with_capacity(top.len());
    for &(id, lp) in top {
        let bytes = bytes_of(id).expect("legacy_logprobs_wire validated every token id upfront");
        let text = String::from_utf8_lossy(bytes);
        if let Some(existing) = dedup.iter_mut().find(|(k, _)| k.as_ref() == text.as_ref()) {
            existing.1 = lp;
        } else {
            dedup.push((text, lp));
        }
    }
    for (idx, (key, lp)) in dedup.iter().enumerate() {
        if idx > 0 {
            out.push(b',');
        }
        write_logprob_token_text(out, 0, key.as_bytes(), false);
        out.push(b':');
        write_logprob_f32(out, *lp);
    }
    out.push(b'}');
}

impl<'a, F> LegacyLogprobsWire<'a, F>
where
    F: Fn(u32) -> Option<&'a [u8]>,
{
    /// Serialize `{"tokens":[...],"token_logprobs":[...],"top_logprobs":[...],"text_offset":[...]}`
    /// directly into `out`, byte-for-byte identical to `serde_json::to_writer`
    /// over [`legacy_logprobs_value`].
    pub fn write_json_into(&self, out: &mut Vec<u8>) {
        use ember_core::logprobs::{write_logprob_f32, write_logprob_token_text, write_u64_ascii};

        let est_top = if self.options.selection {
            self.entries.first().map_or(0, |e| e.top.len())
        } else {
            self.options.top
        };
        out.reserve(
            64 + self
                .entries
                .len()
                .saturating_mul(40 + est_top.saturating_mul(24)),
        );
        out.extend_from_slice(br#"{"tokens":["#);
        for (idx, entry) in self.entries.iter().enumerate() {
            if idx > 0 {
                out.push(b',');
            }
            let bytes = (self.bytes_of)(entry.token)
                .expect("legacy_logprobs_wire validated every token id upfront");
            write_logprob_token_text(out, entry.token, bytes, self.options.token_ids);
        }
        out.extend_from_slice(br#"],"token_logprobs":["#);
        for (idx, entry) in self.entries.iter().enumerate() {
            if idx > 0 {
                out.push(b',');
            }
            write_logprob_f32(out, entry.logprob);
        }
        out.extend_from_slice(br#"],"top_logprobs":["#);
        for (idx, entry) in self.entries.iter().enumerate() {
            if idx > 0 {
                out.push(b',');
            }
            let take = if self.options.selection {
                entry.top.len()
            } else {
                self.options.top.min(entry.top.len())
            };
            write_legacy_top_object(
                out,
                &entry.top[..take],
                self.options.token_ids,
                &self.bytes_of,
            );
        }
        out.extend_from_slice(br#"],"text_offset":["#);
        let mut at = self.offset;
        for (idx, entry) in self.entries.iter().enumerate() {
            if idx > 0 {
                out.push(b',');
            }
            write_u64_ascii(out, at as u64);
            let bytes = (self.bytes_of)(entry.token)
                .expect("legacy_logprobs_wire validated every token id upfront");
            at += bytes.len();
        }
        out.extend_from_slice(b"]}");
    }
}

/// Attach the non-streaming value to `choices[0].logprobs`.
pub fn attach_chat_logprobs(
    response: &mut Value,
    decoded: &[TokenLogprob],
    published: &[u32],
    options: ResponseOptions,
    bytes_of: &dyn Fn(u32) -> Option<Vec<u8>>,
) -> Result<(), LogprobHttpError> {
    let value = chat_logprobs_value(decoded, published, options, bytes_of)?;
    let choice = response
        .get_mut("choices")
        .and_then(Value::as_array_mut)
        .and_then(|choices| choices.first_mut())
        .and_then(Value::as_object_mut)
        .ok_or_else(|| LogprobHttpError::internal("chat response has no choices[0] object"))?;
    choice.insert("logprobs".to_string(), value);
    Ok(())
}

/// The acceptance dump's provenance: its path (for the receipt), the sha256 of
/// the bytes actually read, the byte size, and the launch index the dump came
/// from. The hash and size are computed from the bytes, never accepted as
/// caller-supplied numbers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogitsDumpProvenance {
    path: String,
    sha256: String,
    bytes: usize,
    launch_index: u64,
}

impl LogitsDumpProvenance {
    /// Hash a dump's bytes and pair them with the launch index that produced
    /// them. This is the only constructor: a receipt cannot claim a size or
    /// digest that was not measured from these bytes.
    pub fn from_bytes(
        path: impl Into<String>,
        bytes: &[u8],
        launch_index: u64,
    ) -> LogitsDumpProvenance {
        LogitsDumpProvenance {
            path: path.into(),
            sha256: hex::encode(Sha256::digest(bytes)),
            bytes: bytes.len(),
            launch_index,
        }
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn launch_index(&self) -> u64 {
        self.launch_index
    }

    /// The `logits_dump` receipt object.
    pub fn value(&self) -> Value {
        json!({
            "path": self.path,
            "sha256": self.sha256,
            "bytes": self.bytes,
            "launch_index": self.launch_index,
        })
    }

    /// Attach the provenance under the reply's `ember` object, where the
    /// acceptance harness reads it. The response shape is otherwise unchanged.
    pub fn attach(&self, response: &mut Value) {
        if !response.get("ember").is_some_and(Value::is_object) {
            response["ember"] = json!({});
        }
        if let Some(ember) = response.get_mut("ember").and_then(Value::as_object_mut) {
            ember.insert("logits_dump".to_string(), self.value());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ember_core::logprobs::MAX_LOGPROB_TOKEN_IDS;

    fn geometry(top_k: usize) -> LogprobGeometry {
        LogprobGeometry {
            frames: 2,
            lanes: 4,
            positions: 8,
            fields: 2 + 2 * top_k,
            top_k,
            selection_ids: false,
        }
    }

    fn selection_geometry() -> LogprobGeometry {
        LogprobGeometry {
            frames: 2,
            lanes: 4,
            positions: 8,
            fields: 258,
            top_k: 20,
            selection_ids: true,
        }
    }

    fn parse(
        req: Value,
        geometry: Option<&LogprobGeometry>,
    ) -> Result<Option<ChatLogprobRequest>, LogprobHttpError> {
        parse_chat_logprobs(&req, geometry)
    }

    fn bytes_of(id: u32) -> Option<Vec<u8>> {
        match id {
            10 => Some(b" red".to_vec()),
            11 => Some(b"Red".to_vec()),
            12 => Some(b"!".to_vec()),
            13 => Some(b"\xff".to_vec()),
            _ => None,
        }
    }

    fn entry(token: u32, logprob: f32, top: &[(u32, f32)]) -> TokenLogprob {
        TokenLogprob {
            token,
            logprob,
            top: top.to_vec(),
        }
    }

    fn two_entries() -> Vec<TokenLogprob> {
        vec![
            entry(10, -0.5, &[(11, -1.0), (12, -2.0)]),
            entry(11, -0.25, &[(10, -1.5)]),
        ]
    }

    // ---- request contract ------------------------------------------------

    #[test]
    fn absent_or_false_logprobs_are_no_logprobs() {
        assert_eq!(parse(json!({}), Some(&geometry(20))).unwrap(), None);
        assert_eq!(
            parse(json!({"logprobs": null}), Some(&geometry(20))).unwrap(),
            None
        );
        assert_eq!(
            parse(json!({"logprobs": false}), Some(&geometry(20))).unwrap(),
            None
        );
        // The reference accepts this neutral pair as "no logprobs".
        assert_eq!(
            parse(
                json!({"logprobs": false, "top_logprobs": 0}),
                Some(&geometry(20))
            )
            .unwrap(),
            None
        );
    }

    #[test]
    fn true_and_top_are_bounded_by_the_package() {
        let request = parse(json!({"logprobs": true}), Some(&geometry(20)))
            .unwrap()
            .unwrap();
        assert_eq!(
            request.plan,
            LogprobPlan {
                top: 0,
                selection: false
            }
        );

        let request = parse(
            json!({"logprobs": true, "top_logprobs": 20}),
            Some(&geometry(20)),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            request.plan,
            LogprobPlan {
                top: 20,
                selection: false
            }
        );

        let error = parse(
            json!({"logprobs": true, "top_logprobs": 21}),
            Some(&geometry(20)),
        )
        .unwrap_err();
        assert_eq!(error.status(), STATUS_BAD_REQUEST);
        assert_eq!(error.code(), "invalid_request");
        assert!(error.message().contains("0 through 20"), "{error}");

        let error = parse(
            json!({"logprobs": true, "top_logprobs": -1}),
            Some(&geometry(20)),
        )
        .unwrap_err();
        assert_eq!(error.code(), "invalid_request");

        let error = parse(
            json!({"logprobs": true, "top_logprobs": 5}),
            Some(&geometry(4)),
        )
        .unwrap_err();
        assert_eq!(error.code(), "top_logprobs_out_of_range");
        assert!(error.message().contains("maximum of 4"), "{error}");
    }

    #[test]
    fn top_without_logprobs_is_a_request_error() {
        let error = parse(json!({"top_logprobs": 5}), Some(&geometry(20))).unwrap_err();
        assert_eq!(error.code(), "invalid_request");
        assert!(error.message().contains("requires logprobs: true"));
    }

    #[test]
    fn a_package_without_the_buffers_refuses_logprobs() {
        let error = parse(json!({"logprobs": true}), None).unwrap_err();
        assert_eq!(error.code(), "logprobs_unavailable");
        assert!(error
            .message()
            .contains("not available in this model package"));
        assert_eq!(error.error_type(), "invalid_request_error");
        assert!(error.body().contains("\"code\":\"logprobs_unavailable\""));
    }

    #[test]
    fn bad_types_are_named_before_any_capability_check() {
        let cases = [
            (json!({"logprobs": "true"}), "logprobs must be a boolean"),
            (json!({"logprobs": 1}), "logprobs must be a boolean"),
            (
                json!({"logprobs": true, "top_logprobs": "5"}),
                "top_logprobs must be an integer",
            ),
            (
                json!({"logprobs": true, "top_logprobs": 5.5}),
                "top_logprobs must be an integer",
            ),
            (
                json!({"logprobs": true, "return_tokens_as_token_ids": "yes"}),
                "return_tokens_as_token_ids must be a boolean",
            ),
            (
                json!({"logprobs": true, "stream": "yes"}),
                "stream must be a boolean",
            ),
            (
                json!({"logprobs": true, "logprob_token_ids": "1,2"}),
                "logprob_token_ids must be an array",
            ),
            (
                json!({"logprobs": true, "logprob_token_ids": [1, -2]}),
                "logprob_token_ids must be an array",
            ),
        ];
        for (request, needle) in cases {
            let error = parse(request, Some(&geometry(20))).unwrap_err();
            assert_eq!(error.code(), "invalid_request");
            assert!(error.message().contains(needle), "{error}");
        }
    }

    #[test]
    fn prompt_and_selection_controls_use_their_named_codes() {
        let error = parse(
            json!({"logprobs": true, "prompt_logprobs": 5}),
            Some(&geometry(20)),
        )
        .unwrap_err();
        assert_eq!(error.code(), "prompt_logprobs_unavailable");

        let error = parse(json!({"prompt_logprobs": 21}), Some(&geometry(20))).unwrap_err();
        assert_eq!(error.code(), "invalid_request");

        let error = parse(
            json!({"logprobs": true, "logprob_token_ids": [1, 2]}),
            Some(&geometry(20)),
        )
        .unwrap_err();
        assert_eq!(error.code(), "logprob_token_ids_unavailable");

        let too_many = (0..=MAX_LOGPROB_TOKEN_IDS)
            .map(|id| json!(id))
            .collect::<Vec<_>>();
        let error = parse(
            json!({"logprobs": true, "logprob_token_ids": too_many}),
            Some(&selection_geometry()),
        )
        .unwrap_err();
        assert_eq!(error.code(), "invalid_request");
        assert!(error.message().contains("at most 128"), "{error}");

        let request = parse(
            json!({"logprobs": true, "logprob_token_ids": [11, 12]}),
            Some(&selection_geometry()),
        )
        .unwrap()
        .unwrap();
        assert!(request.plan.selection);
        assert_eq!(request.logprob_token_ids, vec![11, 12]);
    }

    #[test]
    fn token_ids_are_deduped_before_width_and_upload() {
        let request = parse(
            json!({"logprobs": true, "logprob_token_ids": [11, 11, 12, 11]}),
            Some(&selection_geometry()),
        )
        .unwrap()
        .unwrap();
        assert_eq!(request.logprob_token_ids, vec![11, 12]);

        // A duplicate at the width boundary does not consume a selection
        // slot: 128 distinct ids plus one duplicate is still 128.
        let mut ids = (0..MAX_LOGPROB_TOKEN_IDS as u32).collect::<Vec<_>>();
        ids.push(0);
        let request = parse(
            json!({"logprobs": true, "logprob_token_ids": ids}),
            Some(&selection_geometry()),
        )
        .unwrap()
        .unwrap();
        assert_eq!(request.logprob_token_ids.len(), MAX_LOGPROB_TOKEN_IDS);
    }

    #[test]
    fn token_ids_must_fit_a_nonnegative_int32() {
        for id in [i32::MAX as u64 + 1, u64::from(u32::MAX)] {
            let error = parse(
                json!({"logprobs": true, "logprob_token_ids": [id]}),
                Some(&selection_geometry()),
            )
            .unwrap_err();
            assert_eq!(error.code(), "invalid_request");
            assert!(error.message().contains("nonnegative int32"), "{error}");
        }

        let request = parse(
            json!({"logprobs": true, "logprob_token_ids": [i32::MAX]}),
            Some(&selection_geometry()),
        )
        .unwrap()
        .unwrap();
        assert_eq!(request.logprob_token_ids, vec![i32::MAX as u32]);
    }

    #[test]
    fn streaming_prompt_logprobs_use_the_stream_specific_message() {
        let error = parse(
            json!({"stream": true, "prompt_logprobs": 5}),
            Some(&geometry(20)),
        )
        .unwrap_err();
        assert_eq!(error.status(), STATUS_BAD_REQUEST);
        assert_eq!(error.code(), "invalid_request");
        assert_eq!(
            error.message(),
            "prompt_logprobs are not available when stream=true; use echo with logprobs"
        );

        // The stream check precedes the package-capability check.
        let error = parse(json!({"stream": true, "prompt_logprobs": 5}), None).unwrap_err();
        assert_eq!(error.code(), "invalid_request");
        assert_eq!(
            error.message(),
            "prompt_logprobs are not available when stream=true; use echo with logprobs"
        );

        let error = parse(
            json!({"stream": false, "prompt_logprobs": 5}),
            Some(&geometry(20)),
        )
        .unwrap_err();
        assert_eq!(error.code(), "prompt_logprobs_unavailable");
    }

    #[test]
    fn return_tokens_as_token_ids_is_carried_to_the_response_options() {
        let request = parse(
            json!({"logprobs": true, "return_tokens_as_token_ids": true}),
            Some(&geometry(20)),
        )
        .unwrap()
        .unwrap();
        assert!(request.tokens_as_token_ids);
        assert!(request.response_options().token_ids);
    }

    // ---- finite boundary -------------------------------------------------

    #[test]
    fn non_finite_values_are_rejected_at_the_boundary() {
        let mut entries = two_entries();
        entries[0].logprob = f32::NAN;
        let error = ensure_finite(&entries).unwrap_err();
        assert_eq!(error.status(), STATUS_INTERNAL_SERVER_ERROR);
        assert_eq!(error.code(), CODE_INVALID_LOGPROB_OUTPUT);

        let mut entries = two_entries();
        entries[0].top[0].1 = f32::INFINITY;
        assert_eq!(
            ensure_finite(&entries).unwrap_err().code(),
            CODE_INVALID_LOGPROB_OUTPUT
        );

        let mut entries = two_entries();
        entries[1].top[0].1 = f32::NEG_INFINITY;
        assert_eq!(
            ensure_finite(&entries).unwrap_err().code(),
            CODE_INVALID_LOGPROB_OUTPUT
        );

        assert!(ensure_finite(&two_entries()).is_ok());
    }

    // ---- non-stream response --------------------------------------------

    #[test]
    fn non_stream_chat_content_is_openai_shaped() {
        let value = chat_logprobs_value(
            &two_entries(),
            &[10, 11],
            ResponseOptions {
                top: 2,
                token_ids: false,
                selection: false,
            },
            &bytes_of,
        )
        .unwrap();
        let content = value["content"].as_array().unwrap();
        assert_eq!(content.len(), 2);
        assert_eq!(content[0]["token"], " red");
        assert_eq!(content[0]["logprob"], -0.5);
        assert_eq!(content[0]["bytes"], json!([32, 114, 101, 100]));
        let top = content[0]["top_logprobs"].as_array().unwrap();
        assert_eq!(top.len(), 2);
        assert_eq!(top[0]["token"], "Red");
        assert_eq!(top[0]["logprob"], -1.0);
        assert_eq!(top[1]["token"], "!");
        assert_eq!(top[1]["logprob"], -2.0);
        assert_eq!(content[1]["token"], "Red");
        assert_eq!(content[1]["top_logprobs"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn zero_top_returns_only_the_chosen_entry() {
        let value = chat_logprobs_value(
            &two_entries(),
            &[10, 11],
            ResponseOptions {
                top: 0,
                token_ids: false,
                selection: false,
            },
            &bytes_of,
        )
        .unwrap();
        assert_eq!(
            value["content"][0]["top_logprobs"],
            json!([]),
            "top=0 carries no alternatives"
        );
    }

    #[test]
    fn token_ids_mode_renders_the_separate_field_not_bytes() {
        let value = chat_logprobs_value(
            &two_entries(),
            &[10, 11],
            ResponseOptions {
                top: 1,
                token_ids: true,
                selection: false,
            },
            &bytes_of,
        )
        .unwrap();
        assert_eq!(value["content"][0]["token"], "token_id:10");
        assert_eq!(value["content"][0]["bytes"], json!([32, 114, 101, 100]));
        assert_eq!(
            value["content"][0]["top_logprobs"][0]["token"],
            "token_id:11"
        );
    }

    #[test]
    fn attach_replaces_the_null_logprobs_field() {
        let mut response = json!({
            "choices": [{"index": 0, "message": {"role": "assistant"}, "logprobs": null}],
        });
        attach_chat_logprobs(
            &mut response,
            &two_entries(),
            &[10, 11],
            ResponseOptions {
                top: 1,
                token_ids: false,
                selection: false,
            },
            &bytes_of,
        )
        .unwrap();
        assert_eq!(
            response["choices"][0]["logprobs"]["content"][0]["token"],
            " red"
        );
        assert_eq!(
            response["choices"][0]["logprobs"]["content"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
    }

    #[test]
    fn missing_token_bytes_is_an_output_error() {
        let error = chat_logprobs_value(
            &two_entries(),
            &[10],
            ResponseOptions {
                top: 0,
                token_ids: false,
                selection: false,
            },
            &|_| None,
        )
        .unwrap_err();
        assert_eq!(error.code(), CODE_INVALID_LOGPROB_OUTPUT);
    }

    // ---- alignment and max_tokens ---------------------------------------

    #[test]
    fn max_tokens_cuts_the_decoded_prefix_and_the_chunk_is_chat_shaped() {
        let decoded = vec![entry(10, -0.5, &[]), entry(11, -0.25, &[])];
        let published = [10u32];
        assert_eq!(published_entries(&decoded, &published).unwrap().len(), 1);

        let chunk = chat_logprobs_value(
            &decoded,
            &published,
            ResponseOptions {
                top: 0,
                token_ids: false,
                selection: false,
            },
            &bytes_of,
        )
        .unwrap();
        assert_eq!(chunk["content"].as_array().unwrap().len(), 1);
        assert_eq!(chunk["content"][0]["token"], " red");
        assert_eq!(chunk["content"][0]["top_logprobs"], json!([]));
        assert_eq!(
            chunk.as_object().unwrap().keys().collect::<Vec<_>>(),
            vec!["content"],
            "chat SSE carries only logprobs.content, not the legacy arrays"
        );
        assert!(chunk.get("tokens").is_none());
        assert!(chunk.get("text_offset").is_none());
    }

    #[test]
    fn a_published_token_must_match_the_decoded_row() {
        let decoded = two_entries();
        let error = published_entries(&decoded, &[11]).unwrap_err();
        assert_eq!(error.code(), CODE_INVALID_LOGPROB_OUTPUT);
        assert!(error.message().contains("does not match"));

        let error = published_entries(&decoded, &[10, 11, 12]).unwrap_err();
        assert_eq!(error.code(), CODE_INVALID_LOGPROB_OUTPUT);
        assert!(error.message().contains("only 2 logprob positions"));
    }

    #[test]
    fn an_empty_or_finished_stream_emits_an_empty_content_array() {
        let value = chat_logprobs_value(
            &[],
            &[],
            ResponseOptions {
                top: 20,
                token_ids: false,
                selection: false,
            },
            &bytes_of,
        )
        .unwrap();
        assert_eq!(value, json!({"content": []}));
    }

    // ---- stream / non-stream equivalence --------------------------------

    #[test]
    fn stream_chunks_concatenate_to_the_non_stream_entries() {
        let entries = two_entries();
        let published = [10u32, 11];
        let options = ResponseOptions {
            top: 2,
            token_ids: false,
            selection: false,
        };
        let non_stream = chat_logprobs_value(&entries, &published, options, &bytes_of).unwrap();
        let content = non_stream["content"].as_array().unwrap();

        let first =
            chat_logprobs_value(&entries[..1], &published[..1], options, &bytes_of).unwrap();
        let second =
            chat_logprobs_value(&entries[1..], &published[1..], options, &bytes_of).unwrap();
        assert_eq!(first["content"].as_array().unwrap().len(), 1);
        assert_eq!(second["content"].as_array().unwrap().len(), 1);

        let streamed = first["content"]
            .as_array()
            .unwrap()
            .iter()
            .chain(second["content"].as_array().unwrap())
            .cloned()
            .collect::<Vec<_>>();
        assert_eq!(streamed.as_slice(), content.as_slice());
    }

    #[test]
    fn natural_top_logprobs_do_not_gain_the_chosen_token() {
        let value = chat_logprobs_value(
            &two_entries()[..1],
            &[10],
            ResponseOptions {
                top: 2,
                token_ids: false,
                selection: false,
            },
            &bytes_of,
        )
        .unwrap();
        let top = value["content"][0]["top_logprobs"].as_array().unwrap();
        assert_eq!(top.len(), 2);
        assert_eq!(
            top[0],
            json!({"token": "Red", "logprob": -1.0, "bytes": [82, 101, 100]})
        );
        assert_eq!(
            top[1],
            json!({"token": "!", "logprob": -2.0, "bytes": [33]})
        );
        assert!(top.iter().all(|entry| entry["token"] != " red"));
    }

    #[test]
    fn selection_mode_returns_the_whole_stored_list() {
        // `decode_frame` appends the chosen token to the requested selection;
        // the response returns every stored pair and ignores `top`.
        let decoded = vec![entry(10, -0.5, &[(11, -1.0), (12, -2.0), (10, -0.5)])];
        let value = chat_logprobs_value(
            &decoded,
            &[10],
            ResponseOptions {
                top: 0,
                token_ids: false,
                selection: true,
            },
            &bytes_of,
        )
        .unwrap();
        let top = value["content"][0]["top_logprobs"].as_array().unwrap();
        assert_eq!(top.len(), 3);
        assert_eq!(
            top[2],
            json!({"token": " red", "logprob": -0.5, "bytes": [32, 114, 101, 100]})
        );
    }

    // ---- dump provenance ------------------------------------------------

    #[test]
    fn the_dump_receipt_pins_sha_size_and_launch() {
        let fixture = b"logits-dump-fixture\n";
        let provenance = LogitsDumpProvenance::from_bytes("decode1-logits.txt", fixture, 7);
        assert_eq!(
            provenance.sha256(),
            "c99f619d26ce76199db42e8a4ace8dc603b7310ff4891e7f94353f526e351c0a"
        );
        assert_eq!(provenance.bytes(), 20);
        assert_eq!(provenance.launch_index(), 7);
        assert_eq!(provenance.path(), "decode1-logits.txt");
        assert_eq!(
            provenance.value(),
            json!({
                "path": "decode1-logits.txt",
                "sha256": "c99f619d26ce76199db42e8a4ace8dc603b7310ff4891e7f94353f526e351c0a",
                "bytes": 20,
                "launch_index": 7,
            })
        );

        let mut response = json!({"ember": {}});
        provenance.attach(&mut response);
        assert_eq!(response["ember"]["logits_dump"], provenance.value());

        let mut empty = json!({});
        provenance.attach(&mut empty);
        assert_eq!(empty["ember"]["logits_dump"]["bytes"], 20);
    }
    #[test]
    fn legacy_logprobs_have_parallel_arrays_and_absolute_offsets() {
        let (value, used) = legacy_logprobs_value(
            &two_entries(),
            5,
            ResponseOptions {
                top: 2,
                token_ids: false,
                selection: false,
            },
            &bytes_of,
        )
        .unwrap();
        assert_eq!(used, 7, "all raw token bytes are counted");
        assert_eq!(value["tokens"], json!([" red", "Red"]));
        assert_eq!(value["token_logprobs"], json!([-0.5, -0.25]));
        assert_eq!(value["text_offset"], json!([5, 9]));
        assert_eq!(value["top_logprobs"][0], json!({"Red": -1.0, "!": -2.0}));
        assert_eq!(value["top_logprobs"][1], json!({" red": -1.5}));
    }

    #[test]
    fn legacy_top_zero_selection_and_token_ids_keep_their_contract() {
        let (value, _) = legacy_logprobs_value(
            &two_entries(),
            0,
            ResponseOptions {
                top: 0,
                token_ids: false,
                selection: false,
            },
            &bytes_of,
        )
        .unwrap();
        assert_eq!(value["top_logprobs"], json!([{}, {}]));

        let (value, _) = legacy_logprobs_value(
            &two_entries(),
            0,
            ResponseOptions {
                top: 0,
                token_ids: false,
                selection: true,
            },
            &bytes_of,
        )
        .unwrap();
        assert_eq!(value["top_logprobs"][0], json!({"Red": -1.0, "!": -2.0}));

        let (value, _) = legacy_logprobs_value(
            &two_entries(),
            0,
            ResponseOptions {
                top: 1,
                token_ids: true,
                selection: false,
            },
            &bytes_of,
        )
        .unwrap();
        assert_eq!(value["tokens"], json!(["token_id:10", "token_id:11"]));
        assert_eq!(value["top_logprobs"][0], json!({"token_id:11": -1.0}));
    }

    #[test]
    fn a_declared_but_unproven_surface_gets_its_named_code() {
        let surface = crate::logprobs_claim::SurfaceError {
            code: "logprobs_writer_unproven",
            detail: "writer missing".into(),
        };
        let error =
            parse_chat_logprobs_with_surface(&json!({"logprobs": true}), None, Some(&surface))
                .unwrap_err();
        assert_eq!(error.code(), "logprobs_writer_unproven");
        assert!(error.message().contains("writer missing"));
        // A prompt-only control still names the prompt surface, not the writer.
        let error =
            parse_chat_logprobs_with_surface(&json!({"prompt_logprobs": 2}), None, Some(&surface))
                .unwrap_err();
        assert_eq!(error.code(), "prompt_logprobs_unavailable");
    }

    #[test]
    fn protocol_ranges_keep_invalid_request_before_the_package_surface() {
        let surface = crate::logprobs_claim::SurfaceError {
            code: "logprobs_writer_unproven",
            detail: "writer missing".into(),
        };
        for body in [
            json!({"logprobs": true, "top_logprobs": 21}),
            json!({"logprobs": true, "top_logprobs": -1}),
            json!({"logprobs": true, "prompt_logprobs": 21}),
            json!({"logprobs": true, "prompt_logprobs": -1}),
            json!({"top_logprobs": 5}),
        ] {
            let error = parse_chat_logprobs_with_surface(&body, None, Some(&surface)).unwrap_err();
            assert_eq!(error.code(), "invalid_request", "{body}");
            assert_eq!(error.status(), STATUS_BAD_REQUEST, "{body}");
        }
        // A protocol-valid generation request still gets the named surface.
        let error = parse_chat_logprobs_with_surface(
            &json!({"logprobs": true, "top_logprobs": 5}),
            None,
            Some(&surface),
        )
        .unwrap_err();
        assert_eq!(error.code(), "logprobs_writer_unproven");
    }

    #[test]
    fn legacy_logprobs_memoized_preserves_offsets_repeats_and_invalid_utf8() {
        let bytes = |id: u32| match id {
            1 => Some(b"hi".to_vec()),
            2 => Some(vec![0xFF, b'a']),
            _ => None,
        };
        let entries = vec![
            TokenLogprob {
                token: 1,
                logprob: -0.25,
                top: vec![(1, -0.25), (2, -1.5)],
            },
            TokenLogprob {
                token: 2,
                logprob: -1.5,
                top: vec![(2, -1.5), (1, -0.25)],
            },
            TokenLogprob {
                token: 1,
                logprob: -0.5,
                top: vec![(1, -0.5)],
            },
        ];
        let (val, covered) = legacy_logprobs_value(
            &entries,
            10,
            ResponseOptions {
                top: 2,
                token_ids: false,
                selection: false,
            },
            &bytes,
        )
        .unwrap();
        assert_eq!(covered, 6);
        assert_eq!(val["tokens"], json!(["hi", "\u{FFFD}a", "hi"]));
        assert_eq!(val["text_offset"], json!([10, 12, 14]));
        assert_eq!(val["token_logprobs"], json!([-0.25, -1.5, -0.5]));
        assert_eq!(
            val["top_logprobs"][0],
            json!({"hi": -0.25, "\u{FFFD}a": -1.5})
        );
        assert_eq!(
            val["top_logprobs"][1],
            json!({"\u{FFFD}a": -1.5, "hi": -0.25})
        );
        assert_eq!(val["top_logprobs"][2], json!({"hi": -0.5}));
    }

    #[test]
    fn legacy_logprobs_wire_matches_dom_value_including_colliding_lossy_keys() {
        let vocab: std::collections::HashMap<u32, Vec<u8>> = [
            (1u32, b"hi".to_vec()),
            (2, b"\"quote\"\\n\x01".to_vec()),
            (3, vec![0xfe]),
            (4, vec![0xff]),
            (5, b"hi".to_vec()),
            (6, "αβγ".as_bytes().to_vec()),
        ]
        .into_iter()
        .collect();
        let entries = vec![
            TokenLogprob {
                token: 1,
                logprob: -0.25,
                // Colliding valid UTF-8 keys (1 and 5 both decode to "hi") and
                // colliding invalid UTF-8 keys (3 and 4 both decode to "\u{FFFD}").
                top: vec![
                    (1, -0.25),
                    (3, -1.0),
                    (2, -1.2),
                    (5, -2.0),
                    (4, -3.5),
                    (6, -4.0),
                ],
            },
            TokenLogprob {
                token: 3,
                logprob: -1.5,
                top: vec![(2, -0.5)],
            },
            TokenLogprob {
                token: 6,
                logprob: -0.0,
                top: vec![],
            },
        ];
        for token_ids in [false, true] {
            for selection in [false, true] {
                for top in [0usize, 1, 6] {
                    let opts = ResponseOptions {
                        top,
                        token_ids,
                        selection,
                    };
                    let (dom, dom_used) =
                        legacy_logprobs_value(&entries, 42, opts, &|id| vocab.get(&id).cloned())
                            .expect("dom");
                    let (wire, wire_used) = legacy_logprobs_wire(&entries, 42, opts, |id| {
                        vocab.get(&id).map(Vec::as_slice)
                    })
                    .expect("wire");
                    assert_eq!(wire_used, dom_used, "used bytes mismatch for {opts:?}");
                    let mut direct = Vec::new();
                    wire.write_json_into(&mut direct);
                    assert_eq!(
                        String::from_utf8(direct).unwrap(),
                        dom.to_string(),
                        "wire != dom for {opts:?}"
                    );
                }
            }
        }
    }
}
