//! HTTP reply/error envelopes, CORS, routes, health, discovery and retries; moved out of `serve.rs` unchanged (wave 0).
use super::*;

/// Count and write a public error response. If a response has already started
/// the count still happens, but no second status line is written.
pub(crate) fn reply_error(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    status: &str,
    message: &str,
    kind: &str,
    code: &str,
) {
    record_error(conn, metrics);
    conn.write_error(status, &openai_error(message, kind, code));
}

pub(crate) fn reject_request(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    status: &str,
    message: &str,
    code: &str,
) {
    reply_error(
        conn,
        metrics,
        status,
        message,
        "invalid_request_error",
        code,
    );
}

/// Find the audio front end's typed no-speech refusal anywhere in the error
/// chain. `request_audio_with_floor` returns the core error directly today,
/// but a later `context` wrapper must not turn this into a generic 400 or a
/// 500.
pub(crate) fn no_speech_error(err: &anyhow::Error) -> Option<&ember_core::audio::NoSpeech> {
    err.chain()
        .find_map(|cause| match cause.downcast_ref::<ember_core::Error>() {
            Some(ember_core::Error::NoSpeech(no_speech)) => Some(no_speech),
            _ => None,
        })
}

/// The sampling resolver's declared-window refusal. Kept distinct from the
/// grammar refusals so only the temperature contract keeps its own code on
/// every route.
#[derive(Debug)]
pub(crate) struct SamplingRefusal {
    message: String,
}

impl std::fmt::Display for SamplingRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for SamplingRefusal {}

impl SamplingRefusal {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    pub fn status(&self) -> &'static str {
        "400 Bad Request"
    }

    pub fn code(&self) -> &'static str {
        "invalid_request"
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

/// Typed pre-launch refusals (`SamplingRefusal`, `GrammarRefusal`) that carry
/// their own sanitized public message and code for routes whose envelope is not
/// the chat body. Preserves JSON-pointer schema paths (e.g. `#/properties/x`)
/// instead of letting `safe_request_message` scrub them to `"invalid request"`.
pub(crate) fn protocol_input_refusal(err: &anyhow::Error) -> Option<ProtocolError> {
    if let Some(sampling) = err.downcast_ref::<SamplingRefusal>() {
        return Some(ProtocolError {
            status: http_code(sampling.status()),
            message: sampling.message().to_string(),
            code: Some(sampling.code()),
        });
    }
    if let Some(grammar) = err.downcast_ref::<crate::grammar_serve::GrammarRefusal>() {
        return Some(ProtocolError {
            status: http_code(grammar.status()),
            message: grammar.message().to_string(),
            code: Some(grammar.code()),
        });
    }
    None
}

/// Preserve the typed logprob request refusal produced by `chat_input`; all
/// other request-parse failures keep the established generic 400 contract.
pub(crate) fn reject_chat_input(conn: &mut NetConn, metrics: &mut Metrics, err: &anyhow::Error) {
    if let Some(no_speech) = no_speech_error(err) {
        reply_error(
            conn,
            metrics,
            "400 Bad Request",
            &no_speech.to_string(),
            "invalid_request_error",
            "invalid_request",
        );
    } else if let Some(logprob) = err.downcast_ref::<LogprobHttpError>() {
        reply_error(
            conn,
            metrics,
            logprob.status(),
            logprob.message(),
            logprob.error_type(),
            logprob.code(),
        );
    } else if let Some(prompt) = err.downcast_ref::<PromptLogprobRefusal>() {
        reply_error(
            conn,
            metrics,
            prompt.status(),
            prompt.message(),
            prompt.error_type(),
            prompt.code(),
        );
    } else if let Some(sampling) = err.downcast_ref::<SamplingRefusal>() {
        reply_error(
            conn,
            metrics,
            sampling.status(),
            sampling.message(),
            "invalid_request_error",
            sampling.code(),
        );
    } else if let Some(grammar) = err.downcast_ref::<crate::grammar_serve::GrammarRefusal>() {
        reply_error(
            conn,
            metrics,
            grammar.status(),
            grammar.message(),
            grammar.error_type(),
            grammar.code(),
        );
    } else if let Some(modalities) = err.downcast_ref::<crate::modality::ModalityRefusal>() {
        reply_error(
            conn,
            metrics,
            status_line(modalities.status),
            &modalities.message,
            "invalid_request_error",
            modalities.code,
        );
    } else if let Some(layout) = err.downcast_ref::<crate::contract_stage::ImageLayoutRefusal>() {
        reply_error(
            conn,
            metrics,
            "400 Bad Request",
            &layout.to_string(),
            "invalid_request_error",
            "image_layout_unsupported",
        );
    } else if err.downcast_ref::<ImageRouteRefusal>().is_some() {
        reject_request(
            conn,
            metrics,
            "400 Bad Request",
            IMAGE_ROUTE_REQUIRED_MESSAGE,
            "invalid_request",
        );
    } else if let Some(images) = err.downcast_ref::<ImageCountRefusal>() {
        reply_error(
            conn,
            metrics,
            "422 Unprocessable Entity",
            &images.message(),
            "invalid_request_error",
            "unsupported_image",
        );
    } else if err.downcast_ref::<ContractRequiredRefusal>().is_some() {
        reply_error(
            conn,
            metrics,
            "422 Unprocessable Entity",
            IMAGE_CONTRACT_REQUIRED_MESSAGE,
            "invalid_request_error",
            "contract_required",
        );
    } else {
        reject_request(
            conn,
            metrics,
            "400 Bad Request",
            &safe_request_message(err),
            "invalid_request",
        );
    }
}

/// Answer with the envelope of the wire family, optionally with a typed code.
/// Used by the routes whose clients parse Flare's envelopes rather than ember's
/// docs/35 vocabulary; the existing OpenAI routes keep `reply_error`.
pub(crate) fn reply_protocol_error(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    protocol: WireProtocol,
    status: u16,
    status_line: &str,
    message: &str,
    code: Option<&str>,
) {
    record_error(conn, metrics);
    let body = match code {
        Some(code) => protocol.failure(status, code, message),
        None => protocol.error(status, message),
    };
    conn.write_error(status_line, &body.to_string());
}

/// The numeric half of a `"400 Bad Request"` status line.
pub(crate) fn http_code(status: &str) -> u16 {
    status
        .split_whitespace()
        .next()
        .and_then(|code| code.parse().ok())
        .unwrap_or(500)
}

/// Refuse a generation request in the envelope its route uses. Chat keeps the
/// docs/35 body; Completions uses the same OpenAI envelope with its typed code;
/// Messages uses the Anthropic `{"type":"error",...}` body (its `code` argument
/// is ignored by `reply_protocol_error`).
pub(crate) fn reply_capacity_error(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    protocol: WireProtocol,
    message: &str,
    code: &str,
) {
    if protocol == WireProtocol::Chat {
        reply_error(
            conn,
            metrics,
            "503 Service Unavailable",
            message,
            "server_error",
            code,
        );
    } else {
        reply_protocol_error(
            conn,
            metrics,
            protocol,
            503,
            "503 Service Unavailable",
            message,
            Some(code),
        );
    }
}

/// Refuse one generation request in the envelope its route uses: chat keeps the
/// docs/35 body and its typed code, and every protocol route gets the same
/// status, message and code through [`reply_protocol_error`].
///
/// The batch seams answer a row before it has a lane, so they cannot use the
/// lane sink; this is their one refusal writer for everything that is not a
/// route plan's own typed error.
pub(crate) fn reply_generation_error(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    protocol: WireProtocol,
    status: u16,
    message: &str,
    chat_error_type: &str,
    code: &str,
) {
    if protocol == WireProtocol::Chat {
        reply_error(
            conn,
            metrics,
            status_line(status),
            message,
            chat_error_type,
            code,
        );
    } else {
        reply_protocol_error(
            conn,
            metrics,
            protocol,
            status,
            status_line(status),
            message,
            Some(code),
        );
    }
}

pub(crate) fn status_line(status: u16) -> &'static str {
    match status {
        200 => "200 OK",
        201 => "201 Created",
        204 => "204 No Content",
        400 => "400 Bad Request",
        401 => "401 Unauthorized",
        403 => "403 Forbidden",
        404 => "404 Not Found",
        405 => "405 Method Not Allowed",
        409 => "409 Conflict",
        413 => "413 Payload Too Large",
        415 => "415 Unsupported Media Type",
        422 => "422 Unprocessable Entity",
        429 => "429 Too Many Requests",
        431 => "431 Request Header Fields Too Large",
        500 => "500 Internal Server Error",
        503 => "503 Service Unavailable",
        _ => "500 Internal Server Error",
    }
}

/// The `x-request-id` a generation response carries. The official runtime
/// always mints one (`helios/src/server/http.rs:39-43`); this server also
/// echoes a client-supplied visible-ASCII id so a caller that already tagged
/// the request keeps its correlation key. An absent or malformed header gets
/// the same `{prefix}-ember-{token}` identity the renderers use.
pub(crate) fn generation_request_id(headers: &str, path: &str) -> String {
    if let Some(id) = header_value(headers, "x-request-id") {
        if !id.is_empty()
            && id.len() <= 200
            && id
                .bytes()
                .all(|byte| byte == b' ' || (0x21..=0x7e).contains(&byte))
        {
            return id.to_string();
        }
    }
    let prefix = match path {
        "/v1/chat/completions" | "/api/chat" => "chatcmpl",
        "/v1/completions" | "/api/generate" => "cmpl",
        "/v1/messages" => "msg",
        "/v1/responses" => "resp",
        _ => "req",
    };
    RequestStamp::from_headers(headers).id(prefix)
}

/// The methods the official router defines for one path
/// (`helios/src/server.rs:417-425`, `server/models.rs:151-161`). `HEAD` is part
/// of a `get` route in axum. `None` means the path is not a route here, so a
/// request keeps its existing 404 rather than inventing a 405.
pub(crate) fn allowed_methods(path: &str) -> Option<&'static str> {
    match path {
        "/v1/chat/completions"
        | "/v1/completions"
        | "/v1/messages"
        | "/v1/messages/count_tokens"
        | "/tokenize"
        | "/detokenize"
        | "/api/chat"
        | "/api/generate" => Some("POST"),
        "/v1/responses" => Some("GET, HEAD, POST"),
        "/v1/models" | "/health" | "/metrics" | "/v1/ember/digest" => Some("GET, HEAD"),
        "/api/tags" => Some("GET, HEAD"),
        "/api/show" => Some("POST"),
        "/internal/record" | "/internal/lane" => Some("GET, HEAD"),
        "/v1/files" => Some("POST"),
        _ if path.starts_with("/v1/files/") => Some("DELETE"),
        _ if path.starts_with("/v1/sessions/") => Some("DELETE"),
        "/v1/continuations" => Some("GET, HEAD, POST"),
        _ if path.starts_with("/v1/continuations/")
            && (path.ends_with("/append") || path.ends_with("/fork")) =>
        {
            Some("POST")
        }
        _ if path.starts_with("/v1/continuations/") => Some("GET, HEAD, DELETE"),
        _ if path.starts_with("/v1/models/") => Some("GET, HEAD"),
        _ => None,
    }
}

pub(crate) fn method_allowed(allow: &str, method: &str) -> bool {
    allow.split(',').any(|allowed| allowed.trim() == method)
}

/// The response half of the browser grant: the one configured origin echoed
/// back (never `*`), and `Vary: Origin` so a shared cache cannot serve one
/// origin's grant to another. The caller passes only an origin that
/// [`cors_origin_for`] matched; no match appends nothing.
pub(crate) fn cors_headers(origin: &str) -> String {
    format!("Access-Control-Allow-Origin: {origin}\r\nVary: Origin\r\n")
}

/// The request's `Origin` when `--cors-origin` lists it verbatim. One matcher
/// serves dispatch and the accept front's own probe answers, so a browser
/// cannot get a grant on `/health` but silence on `/v1/models` from the same
/// list.
pub(crate) fn cors_origin_for<'a>(origins: &[String], headers: &'a str) -> Option<&'a str> {
    if origins.is_empty() {
        return None;
    }
    let origin = header_value(headers, "origin")?;
    origins
        .iter()
        .any(|allowed| allowed == origin)
        .then_some(origin)
}

/// Record the request's browser grant on a connection built from an
/// already-read row.
///
/// [`Serving::handle_request`] runs this for the single path. A batched wave,
/// a continuous join and a shutdown drain each build their own [`NetConn`] from
/// the row's stream, so they call this before their first write: the grant is
/// a property of the request, and the connection that answers it is not the one
/// dispatch created. Without it a listed origin got the grant on the single
/// path and silence on every lane of a two-lane wave.
pub(crate) fn grant_origin(conn: &mut NetConn, origins: &[String], headers: &str) {
    if let Some(origin) = cors_origin_for(origins, headers) {
        conn.cors_origin = Some(origin.to_string());
    }
}

/// Answer a CORS preflight (`OPTIONS` with an `Origin` the operator listed).
/// The allow-list covers the headers chat-demo sends: `x-api-key` and
/// `content-type` on every call, `anthropic-beta` with an attachment,
/// `authorization` for the key probe, and `anthropic-version` for clients that
/// follow Anthropic's own header contract. A preflight carries no credentials
/// and is answered before the bearer check.
pub(crate) fn write_cors_preflight(conn: &mut NetConn, origin: &str) {
    use std::io::Write;
    conn.mark_started();
    let response = format!(
        "HTTP/1.1 204 No Content\r\n{}Access-Control-Allow-Methods: GET, HEAD, POST, DELETE, OPTIONS\r\n\
         Access-Control-Allow-Headers: authorization, content-type, accept, x-api-key, \
         anthropic-version, anthropic-beta\r\nAccess-Control-Max-Age: 86400\r\n\
         Content-Length: 0\r\nConnection: close\r\n\r\n",
        cors_headers(origin)
    );
    if let Err(e) = conn.stream.write_all(response.as_bytes()) {
        serve_err!("[  warn  ] client left before the CORS preflight: {e}");
    }
}

/// DeepSeek's Anthropic-compatible surface serves the same handlers under an
/// extra `/anthropic` prefix, and its key probe is `GET /models` (not
/// `/v1/models`) — those are the paths chat-demo builds from `apiOrigin`. The
/// hosted API's own base URL carries no `/v1` (`base_url="https://api.deepseek.com"`
/// posts `/chat/completions`), so that spelling names the same handler too. Map
/// them onto the one implementation so the protocol, auth, admission and
/// response code cannot drift between two spellings.
pub(crate) fn canonical_route(path: &str) -> &str {
    match path {
        "/anthropic/v1/messages" => "/v1/messages",
        "/anthropic/v1/messages/count_tokens" => "/v1/messages/count_tokens",
        "/models" | "/anthropic/v1/models" => "/v1/models",
        "/chat/completions" => "/v1/chat/completions",
        "/v1/tokenize" => "/tokenize",
        "/v1/detokenize" => "/detokenize",
        _ => path,
    }
}

/// Canonicalise one request path (query already stripped), including the
/// `/anthropic/v1/files*` prefix alias used by the Anthropic Files API.
pub(crate) fn canonical_route_cow(path: &str) -> std::borrow::Cow<'_, str> {
    if let Some(rest) = path.strip_prefix("/anthropic/v1/files") {
        std::borrow::Cow::Owned(format!("/v1/files{rest}"))
    } else {
        std::borrow::Cow::Borrowed(canonical_route(path))
    }
}

/// Answer `405` with an empty body and the route's `Allow` header. Axum's
/// default method-not-allowed response has no body, so this deliberately does
/// not use the JSON error envelope.
pub(crate) fn write_method_not_allowed(conn: &mut NetConn, allow: &str) {
    use std::io::Write;
    conn.mark_started();
    let cors = conn.cors_block();
    let response = format!(
        "HTTP/1.1 405 Method Not Allowed\r\nAllow: {allow}\r\nContent-Length: 0\r\n\
         Connection: close\r\n{cors}\r\n"
    );
    if let Err(e) = conn.stream.write_all(response.as_bytes()) {
        serve_err!("[  warn  ] client left before the 405: {e}");
    }
}

/// Routes left outside the API-key layer: the health probe, the metrics
/// document and the two internal witness routes. Everything else is
/// authenticated when an operator configured a key.
pub(crate) fn open_route(path: &str) -> bool {
    matches!(
        path,
        "/health" | "/metrics" | "/internal/record" | "/internal/lane"
    )
}

/// Decode a path segment's `%XX` escapes. A model identifier may contain
/// slashes (they stay in the path, not the escape) and the clients that quote
/// it use standard percent encoding.
pub(crate) fn percent_decode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).ok();
            if let Some(byte) = hex.and_then(|hex| u8::from_str_radix(hex, 16).ok()) {
                out.push(byte);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Why the boot's catalogue pass left at least one graph lazy.
///
/// The reason is part of `/health`: a client that waits for `graphs_ready`
/// needs to know whether the boot is still seeding (`Deferred`), or whether a
/// graph will build on the request path (`Memory`, `Probe`, `Build`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SeedRefusal {
    /// The deferred tier has not run yet.
    Deferred = 0,
    /// The graph's estimated resident cost did not fit above the allocator
    /// margin.
    Memory = 1,
    /// The CUDA free-memory probe failed, so no further graph was risked.
    Probe = 2,
    /// The graph could not be instantiated.
    Build = 3,
}

impl SeedRefusal {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Deferred => "deferred",
            Self::Memory => "memory",
            Self::Probe => "probe",
            Self::Build => "build",
        }
    }

    fn from_u8(value: u8) -> Self {
        match value {
            1 => Self::Memory,
            2 => Self::Probe,
            3 => Self::Build,
            _ => Self::Deferred,
        }
    }

    /// The refusal a `/health` body names, for the world front's merge. An
    /// unknown label is the pre-tier default, never a real blocker.
    pub(crate) fn from_label(label: &str) -> Self {
        match label {
            "memory" => Self::Memory,
            "probe" => Self::Probe,
            "build" => Self::Build,
            _ => Self::Deferred,
        }
    }

    /// The reason a report should keep when two tiers refused different
    /// graphs: a real blocker outranks a graph still waiting for its tier.
    pub(crate) fn worse(self, other: Self) -> Self {
        fn rank(reason: SeedRefusal) -> u8 {
            match reason {
                SeedRefusal::Memory => 4,
                SeedRefusal::Probe => 3,
                SeedRefusal::Build => 2,
                SeedRefusal::Deferred => 0,
            }
        }
        if rank(other) > rank(self) {
            other
        } else {
            self
        }
    }
}

/// The boot's catalogue-seed counts as `/health` and the boot line report them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GraphsReady {
    pub(crate) ready: bool,
    pub(crate) seeded: u64,
    pub(crate) lazy: u64,
    pub(crate) reason: &'static str,
}

impl GraphsReady {
    /// A boot whose catalogue has nothing left to build, for the tests' front
    /// fixtures.
    #[cfg(test)]
    pub(crate) fn complete() -> Self {
        Self {
            ready: true,
            seeded: 0,
            lazy: 0,
            reason: "none",
        }
    }
}

/// The catalogue seed's shared status.
///
/// Both counts live in one `u64` — `seeded` in the high 32 bits, `lazy` in the
/// low 32 — so one `set` publishes one pair and one `report` reads one pair:
/// `seeded + lazy` is always the plan total the world front compares exactly
/// across ranks, never one pass's seeded count beside another pass's lazy
/// count. `ready` is derived from `lazy`, never stored: a report cannot say
/// ready while a catalogue graph is still lazy. The dispatch thread writes the
/// counts (`Serving::seed_catalogue`), the front and the dispatch handler read
/// them.
#[derive(Debug)]
pub(crate) struct GraphSeedStatus {
    counts: std::sync::atomic::AtomicU64,
    reason: std::sync::atomic::AtomicU8,
}

impl Default for GraphSeedStatus {
    /// Before the catalogue pass runs, one graph is assumed lazy so `/health`
    /// cannot report ready on an uninitialised status.
    fn default() -> Self {
        Self {
            counts: std::sync::atomic::AtomicU64::new(Self::pack(0, 1)),
            reason: std::sync::atomic::AtomicU8::new(SeedRefusal::Deferred as u8),
        }
    }
}

impl GraphSeedStatus {
    pub(crate) fn complete() -> Self {
        Self {
            counts: std::sync::atomic::AtomicU64::new(Self::pack(0, 0)),
            reason: std::sync::atomic::AtomicU8::new(SeedRefusal::Deferred as u8),
        }
    }

    /// A status that starts with `total` catalogue graphs lazy.
    #[cfg(test)]
    pub(crate) fn new(total: u64) -> Self {
        Self {
            counts: std::sync::atomic::AtomicU64::new(Self::pack(0, total)),
            reason: std::sync::atomic::AtomicU8::new(SeedRefusal::Deferred as u8),
        }
    }

    /// Pack a catalogue pair into the one word `set` publishes. A count that
    /// cannot fit its half is a plan bug, not a value to truncate: refuse the
    /// pair instead of silently wrapping it into the other count.
    fn pack(seeded: u64, lazy: u64) -> u64 {
        const HALF: u64 = u32::MAX as u64;
        assert!(
            seeded <= HALF && lazy <= HALF,
            "catalogue seed counts {seeded} seeded + {lazy} lazy do not fit two u32 halves"
        );
        (seeded << 32) | lazy
    }

    pub(crate) fn set(&self, seeded: u64, lazy: u64, reason: SeedRefusal) {
        use std::sync::atomic::Ordering;
        // One store publishes both counts. Two separate stores let a report
        // (the rank's `/health` probe, or a world front merging it) pair this
        // pass's seeded count with the previous pass's lazy count, changing
        // the sum the world front treats as the plan total and aborting the
        // whole world.
        self.counts
            .store(Self::pack(seeded, lazy), Ordering::Release);
        self.reason.store(reason as u8, Ordering::Release);
    }

    pub(crate) fn reason(&self) -> SeedRefusal {
        SeedRefusal::from_u8(self.reason.load(std::sync::atomic::Ordering::Acquire))
    }

    pub(crate) fn report(&self) -> GraphsReady {
        use std::sync::atomic::Ordering;
        // One load is one `set`'s pair; the reason stays a separate load
        // because readiness is derived from `lazy` alone and the reason only
        // annotates a still-lazy pass.
        let counts = self.counts.load(Ordering::Acquire);
        let seeded = counts >> 32;
        let lazy = counts & u64::from(u32::MAX);
        let reason = self.reason();
        GraphsReady {
            ready: lazy == 0,
            seeded,
            lazy,
            reason: if lazy == 0 { "none" } else { reason.as_str() },
        }
    }
}

/// Live shared handles for the area-02 health counters (#2656/#2657/#2658/#2662).
#[derive(Clone, Debug)]
pub(crate) struct HealthTelemetry {
    pub(crate) prefix_guard_rejects: std::sync::Arc<std::sync::atomic::AtomicU64>,
    pub(crate) quarantined_unmapped_graphs: std::sync::Arc<std::sync::atomic::AtomicU64>,
    pub(crate) continuations: std::sync::Arc<super::continuations::ContinuationStore>,
    pub(crate) cache_started: std::time::Instant,
}

/// Point-in-time values of the area-02 health counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct HealthTelemetrySnapshot {
    pub(crate) keep_alive_reused_total: u64,
    pub(crate) keep_alive_connections_closed_total: u64,
    pub(crate) prefix_guard_rejects_total: u64,
    pub(crate) anchors_active: u64,
    pub(crate) continuations_delta_tokens_saved_total: u64,
    pub(crate) quarantined_unmapped_graphs_total: u64,
}

impl HealthTelemetry {
    pub(crate) fn snapshot(&self) -> HealthTelemetrySnapshot {
        use std::sync::atomic::Ordering;
        let keep_alive = crate::world_proxy::keep_alive::keep_alive_metrics_snapshot();
        let now_ms = u64::try_from(self.cache_started.elapsed().as_millis()).unwrap_or(u64::MAX);
        let anchors_active = self.continuations.anchors_active_at(now_ms);
        HealthTelemetrySnapshot {
            keep_alive_reused_total: keep_alive.reused_total,
            keep_alive_connections_closed_total: keep_alive.connections_closed_total,
            prefix_guard_rejects_total: self.prefix_guard_rejects.load(Ordering::Relaxed),
            anchors_active,
            continuations_delta_tokens_saved_total: self.continuations.delta_tokens_saved(),
            quarantined_unmapped_graphs_total: self
                .quarantined_unmapped_graphs
                .load(Ordering::Relaxed),
        }
    }
}

impl Serving {
    /// Live area-02 health counters for the direct dispatch health route.
    pub(crate) fn health_telemetry(&self) -> HealthTelemetrySnapshot {
        HealthTelemetry {
            prefix_guard_rejects: std::sync::Arc::clone(&self.metrics.prefix_guard_rejects),
            quarantined_unmapped_graphs: std::sync::Arc::clone(
                &self.metrics.quarantined_unmapped_graphs,
            ),
            continuations: std::sync::Arc::clone(&self.continuations),
            cache_started: self.cache_epoch,
        }
        .snapshot()
    }
}

/// The reference's `/health` success body, plus this boot's Engram warm state
/// and graph readiness.
///
/// `status` and the 200 stay exactly as the reference had them: neither the
/// warm nor the graph seed gates the 200. Readiness is instead the conjunction
/// of `engram_warm.state` being terminal (`done`/`off`/`skipped`) and
/// `graphs_ready`; a client that needs a first token without a first-use graph
/// build waits for both in the 200 body instead of inferring readiness from
/// `status`. The `settle` step of `tools/engine-compare` is that client: it
/// requires every `/health` signal the body publishes, so `warm done` with
/// `graphs_ready:false` still holds the measured cells.
///
/// `graphs_ready` covers the catalogue seed plan only. The decode rungs are
/// built by the decode ladder on first use (or stay lazy under its own
/// switches), are not in that plan, and are deliberately not counted, so a
/// ready boot can still build a decode graph on its first wave.
///
/// The counts are present whether or not the catalogue is complete. A world
/// front merges the rank bodies (seeded = min, lazy = max, ready = all ready)
/// and cannot do that from a body that drops its counts when ready. The reason
/// is `none` on a complete pass and the worst local refusal otherwise.
#[cfg(test)]
pub(crate) fn health_ok_body_with_self_test(
    resident: crate::engram_resident::EngramResidentCounters,
    graphs: GraphsReady,
    self_test: Option<&crate::serve::self_test::SelfTest>,
) -> String {
    health_ok_body_with_self_test_and_telemetry(
        resident,
        graphs,
        self_test,
        HealthTelemetrySnapshot::default(),
    )
}

/// [`health_ok_body_with_self_test`] with the live area-02 counters attached.
pub(crate) fn health_ok_body_with_self_test_and_telemetry(
    resident: crate::engram_resident::EngramResidentCounters,
    graphs: GraphsReady,
    self_test: Option<&crate::serve::self_test::SelfTest>,
    telemetry: HealthTelemetrySnapshot,
) -> String {
    serde_json::json!({
        "status": "ok",
        "engram_warm": crate::engram_resident::health_object(resident),
        "graphs_ready": graphs.ready,
        "graphs_seeded": graphs.seeded,
        "graphs_lazy": graphs.lazy,
        "graphs_lazy_reason": graphs.reason,
        "ember_keep_alive_reused_total": telemetry.keep_alive_reused_total,
        "ember_keep_alive_connections_closed_total": telemetry.keep_alive_connections_closed_total,
        "ember_prefix_guard_rejects_total": telemetry.prefix_guard_rejects_total,
        "ember_anchors_active": telemetry.anchors_active,
        "ember_continuations_delta_tokens_saved_total": telemetry.continuations_delta_tokens_saved_total,
        "ember_quarantined_unmapped_graphs_total": telemetry.quarantined_unmapped_graphs_total,
        "self_test": crate::serve::self_test::health_object(self_test),
    })
    .to_string()
}

/// [`health_ok_body_with_self_test`] without a boot self-test state.
#[cfg(test)]
pub(crate) fn health_ok_body_with(
    resident: crate::engram_resident::EngramResidentCounters,
    graphs: GraphsReady,
) -> String {
    health_ok_body_with_self_test(resident, graphs, None)
}

/// [`health_ok_body_with`] over the process-wide warm view.
///
/// Called only after a route has selected the 200 branch, and only with
/// [`crate::engram_resident::published_counters`]: a probe is answered on the
/// poll front's own thread and must not walk a mapped plane's page tables.
/// `state` is live; `resident_bytes` is as of the pass's last published
/// sample.
/// [`health_ok_body`] with the boot's own self-test state and live area-02
/// counters attached.
pub(crate) fn health_ok_body_self_test_with_telemetry(
    graphs: GraphsReady,
    self_test: Option<&crate::serve::self_test::SelfTest>,
    telemetry: HealthTelemetrySnapshot,
) -> String {
    health_ok_body_with_self_test_and_telemetry(
        crate::engram_resident::published_counters(),
        graphs,
        self_test,
        telemetry,
    )
}

/// The one summary line a catalogue tier prints.
///
/// `graphs` is the same report `/health` serves, so the line repeats
/// `graphs_seeded`, `graphs_lazy` and `graphs_lazy_reason` exactly; `new` is
/// this tier's own pre-instantiation count, which is not the catalogue total.
/// A receipt can compare the line with the probe body without translating.
pub(crate) fn catalogue_seed_line(
    tier: &str,
    new: usize,
    graphs: GraphsReady,
    memory: &str,
    elapsed: f32,
) -> String {
    format!(
        "[    OK    ] Graph seed.  {tier}: {new} new graph(s) in {elapsed:.1}s{memory}; \
         graphs_seeded {}, graphs_lazy {}, graphs_lazy_reason {}",
        graphs.seeded, graphs.lazy, graphs.reason
    )
}

/// One boot-log line every this many world-wide admission downgrades. The
/// metric is the durable count; the line keeps a single-boot replay readable
/// without one line per request.
pub(crate) const SESSION_WORLD_MISS_LOG_EVERY: u64 = 64;

/// The reference's `/health` failure body: a 503 with an OpenAI-shaped
/// `error` object, not the chat route's `status` field.
pub(crate) fn health_unavailable_body() -> serde_json::Value {
    serde_json::json!({
        "error": {
            "message": "prepared model runtime is unavailable",
            "type": "invalid_request_error",
        }
    })
}

/// Whether discovery may advertise vision. This is the same condition the
/// request path uses to launch an image: contract serving plus a declared vision
/// bucket. It deliberately does not require a Gemma frontend, because the Qwen
/// processor is the served default for a package with no layout override.
pub(crate) fn advertises_vision(
    contract: bool,
    contracts: &crate::contract_stage::PackageContracts,
) -> bool {
    contract && crate::contract_stage::vision_graph(contracts, 1).is_some()
}

/// Whether discovery may advertise audio. The declaration is Ember's versioned
/// `AudioCapacity`; without it `request_audio` refuses every segment by name.
/// Contract serving is required for the same reason vision requires it: replay
/// has no capability path, and advertising audio there would invite a request
/// this boot must refuse. The declaration is reported even if its version or
/// geometry will later be refused at admission; discovery is not a substitute
/// for staging validation.
pub(crate) fn advertises_audio(
    contract: bool,
    contracts: &crate::contract_stage::PackageContracts,
) -> bool {
    contract && contracts.model.audio.is_some()
}

/// Whether this boot can serve a grammar request at all. A package claim is
/// necessary but not sufficient: template replay (`--contract` off) and `--mtp`
/// refuse every grammar request before admission (`grammar_request_refusal`), so
/// neither may be advertised. This matches `advertises_vision`'s contract gate.
#[cfg(test)]
pub(crate) fn advertises_structured_output(contract: bool, mtp: bool, grammar_boot: bool) -> bool {
    advertises_structured_output_with_packed(contract, mtp, grammar_boot, false)
}

/// Like [`advertises_structured_output`], also advertising structured outputs
/// when speculative packed grammar masks are active (`packed_grammar_boot`).
pub(crate) fn advertises_structured_output_with_packed(
    contract: bool,
    mtp: bool,
    grammar_boot: bool,
    packed_grammar_boot: bool,
) -> bool {
    contract && ((!mtp && grammar_boot) || (mtp && packed_grammar_boot))
}

/// Whether this boot can serve chat tool calls.
///
/// A native template owns the tool syntax and needs no JSON grammar, so it is
/// advertised under `--mtp` too: the speculative lane feeds the same host
/// parser, and an MTP round never stages a grammar mask. The legacy JSON-grammar
/// surface still needs the one template family with a tool block (`im_start`)
/// and still refuses `--mtp`.
pub(crate) fn advertises_tools(
    contract: bool,
    mtp: bool,
    grammar_boot: bool,
    format: ember_core::chat::ChatFormat,
    native: bool,
) -> bool {
    contract
        && (native || (!mtp && grammar_boot && format == ember_core::chat::ChatFormat::ImStart))
}

/// What `/api/tags` and `/api/show` may advertise. Capabilities are derived from
/// the loaded package, never from the route list: `thinking` stays absent until
/// the runtime can honor it.
pub(crate) fn ollama_discovery(serving: &Serving) -> OllamaDiscovery {
    let audio_towers = serving.contract && !serving.is_dp_ep_world();
    OllamaDiscovery {
        model_id: serving.model_id.clone(),
        // The addressable window, not the declared context alone: a package
        // whose page row is narrower would otherwise advertise a length it
        // refuses.
        context_length: serving.context_limit_tokens(),
        vocab_size: serving.contracts.model.vocabulary,
        vision: advertises_vision(serving.contract, &serving.contracts),
        audio: advertises_audio(audio_towers, &serving.contracts),
        tools: advertises_tools(
            serving.contract,
            serving.mtp,
            serving.grammar.is_some(),
            serving.render.style.format,
            serving.chat.native_format().is_some() && serving.chat.refusal().is_none(),
        ),
        thinking: false,
        identity: serving.model_id.as_bytes().to_vec(),
    }
}

/// The Ollama generation route a path names, or `None` for every other path.
pub(crate) fn ollama_generation_route(path: &str) -> Option<protocols::OllamaGenerationRoute> {
    match path {
        "/api/generate" => Some(protocols::OllamaGenerationRoute::Generate),
        "/api/chat" => Some(protocols::OllamaGenerationRoute::Chat),
        _ => None,
    }
}

/// Whether a requested Ollama model name resolves to this boot: exactly the
/// served checkpoint id. This runtime has no served alias configuration, so
/// `/api/generate`, `/api/chat` and `/api/show` all use this one rule.
pub(crate) fn ollama_model_served(discovery: &OllamaDiscovery, model: &str) -> bool {
    model == discovery.model_id
}

/// The model card's `created` field, minted once per process.
///
/// `--gpus` runs every rank in one process and the world front compares each
/// rank's `/v1/models` body before publishing it. Minting the timestamp in each
/// rank's `serve()` let two ranks land on different seconds, so the first
/// discovery request (the harness's startup probe) became a rank disagreement
/// and aborted the whole world. Discovery is process metadata, not per-rank
/// state; one process owns one world, so one timestamp.
pub(crate) static DISCOVERY_CREATED: std::sync::LazyLock<u64> = std::sync::LazyLock::new(|| {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
});

/// The served model card. Limits that the package does not declare are
/// advertised as zero instead of invented: a client should not plan an image
/// request from a number this runtime cannot honour.
pub(crate) fn model_card(serving: &Serving) -> serde_json::Value {
    // The official card advertises the window an omitted `max_tokens` may use:
    // the declared context lowered to the KV this boot mapped, so a clamped
    // boot does not over-advertise. `--max-new-tokens` lowers it further; a
    // boot with neither a declared window nor a mapped KV advertises the cap
    // alone (zero without one).
    // The public front compares discovery across ranks. Independent DP pools
    // need not match; advertise what every owner can serve, without clamping
    // the larger owners' actual request windows.
    let dp_world = serving
        .rank_world_ref()
        .filter(|world| world.parallelism().is_dp_ep());
    let window = dp_world.map_or_else(
        || serving.request_window_tokens(),
        |world| serving.request_window_for_pages(world.smallest_mapped_kv_pages()),
    );
    let default_max_tokens = serving.defaults.max_new_tokens.map_or(window, |cap| {
        let cap = cap.max(0) as u64;
        if window == 0 {
            cap
        } else {
            cap.min(window)
        }
    });
    let vision = &serving.contracts.model.vision;
    let audio_towers = serving.contract && dp_world.is_none();
    let vision_served = advertises_vision(serving.contract, &serving.contracts);
    // The card publishes what the package declares: its eight scalar defaults
    // and, exactly once, the inclusive ranges. An absent range is not invented
    // here; the official runtime pins that parameter at the default
    // (`request.rs:534`). A package with no declared record publishes Ember's
    // fallback values, `sampling_declared: false`, and no range block: the
    // fallback keeps client values instead of pinning them.
    let policy = serving.model_defaults.policy(&serving.defaults);
    let sampling = protocols::SamplingCard {
        defaults: serde_json::to_value(policy.defaults.scalars())
            .unwrap_or(serde_json::Value::Null),
        ranges: policy.pinned.then(|| {
            serde_json::to_value(policy.defaults.ranges).unwrap_or(serde_json::Value::Null)
        }),
        greedy: serving.greedy,
    };
    let image_limits = if vision_served {
        protocols::ImageLimits {
            max_images: vision.max_images,
            max_image_tokens: vision.features_per_request,
            feature_window: vision.features_per_request,
            max_tokens_per_image: vision.features_per_request,
            max_pixels: serving.image_bounds.1,
            max_bytes: MAX_DECODED_IMAGE_BYTES,
        }
    } else {
        protocols::ImageLimits::default()
    };
    let mut card = protocols::model_card(
        &serving.model_id,
        serving.discovery_created,
        // The same addressable window every admission seam enforces; the
        // declared context alone would over-advertise a narrow page row.
        serving.context_limit_tokens(),
        serving.contracts.model.vocabulary,
        serving
            .logprob_geometry
            .as_ref()
            .map_or(0, |geometry| geometry.top_k as u64),
        serving
            .max_batch
            .saturating_mul(dp_world.map_or(1, |world| world.degree())) as u64,
        serving.prefill_chunk,
        default_max_tokens,
        sampling,
        &image_limits,
        advertises_audio(audio_towers, &serving.contracts),
        vec!["text"],
        advertises_tools(
            serving.contract,
            serving.mtp,
            serving.grammar.is_some(),
            serving.render.style.format,
            serving.chat.native_format().is_some() && serving.chat.refusal().is_none(),
        ),
        advertises_structured_output_with_packed(
            serving.contract,
            serving.mtp,
            serving.grammar.is_some(),
            serving
                .packed_masks
                .as_ref()
                .is_some_and(|pm| pm.grammar_engine().is_some()),
        ),
        serving.engram_mode.as_str(),
        serving.engram_mode.conformant(),
    );
    // The request-level test switches are boot metadata, like the sampling
    // card's `greedy`: a tool that compares exact rows reads whether a request
    // may carry `ember_test` instead of inferring it from a 400.
    card["flare"]["test_requests"] = serde_json::json!(serving.allow_test_requests);
    card["flare"]["test_request_fields"] = serde_json::json!(TEST_REQUEST_FIELDS);
    // An experimental overlay is part of the served model's identity, not a
    // client control. The stock boot omits the block exactly as before; a
    // selected boot publishes the whole count its preflight proved applied.
    if let Some(overlay) = &serving.overlay {
        card["flare"]["overlay"] = serde_json::json!({
            "active": true,
            "experimental": true,
            "package": overlay.package,
            "deployment": overlay.deployment,
            "nodes_replaced": overlay.nodes_replaced,
        });
    }
    card
}

/// The reference route accepts a WebSocket upgrade attempt at `GET
/// /v1/responses` and answers with a plain OpenAI-shaped 400.
pub(crate) fn handle_responses_websocket(conn: &mut NetConn, metrics: &mut Metrics) {
    reply_protocol_error(
        conn,
        metrics,
        WireProtocol::Responses,
        400,
        "400 Bad Request",
        "WebSockets are not supported; use POST /v1/responses with HTTP/SSE",
        None,
    );
}

/// Answer one Ollama discovery route. This is a real HTTP write, split from the
/// router so a CPU test can drive both routes over loopback without a package.
pub(crate) fn handle_ollama_route(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    discovery: &OllamaDiscovery,
    path: &str,
    body: &[u8],
) {
    if path == "/api/tags" {
        conn.reply("200 OK", &discovery.tags().to_string());
        return;
    }
    let request: serde_json::Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(e) => {
            reply_protocol_error(
                conn,
                metrics,
                WireProtocol::Ollama,
                400,
                "400 Bad Request",
                &format!("invalid JSON request: {e}"),
                None,
            );
            return;
        }
    };
    let (status, body) = discovery.show(&request);
    if status != 200 {
        record_error(conn, metrics);
    }
    conn.reply(status_line(status), &body.to_string());
}

/// A request-side error message that is useful without naming host state.
/// Image errors often carry the path the client asked us to read; that path is
/// already in the log, and it is not part of the public error body.
pub(crate) fn safe_request_message(err: &anyhow::Error) -> String {
    let detail = format!("{err:#}");
    let first = detail.lines().next().unwrap_or("").trim();
    if first.is_empty() || first.contains('/') || first.contains('\\') || first.contains(" at 0x") {
        "invalid request".to_string()
    } else {
        format!(
            "invalid request: {}",
            first.chars().take(200).collect::<String>()
        )
    }
}

/// A native tool turn that must fail explicitly: a forced `tool_choice` the
/// output did not satisfy, or a malformed frame naming a declared tool. The
/// request was well formed and the model ran, so this is neither a client
/// syntax error nor a server fault:
///
/// - a forced-choice failure answers `422` with `tool_choice_unsatisfied` or
///   `invalid_tool_call`;
/// - a declared malformed frame answers `500`
///   `native_tool_frame_malformed`, the reference engine's status and the one
///   agents retry (`docs/1147-tool-frame-undeclared.md`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NativeToolRefusal {
    pub(crate) code: &'static str,
    /// The HTTP status the client sees. A forced choice is `422`; a malformed
    /// frame naming a declared tool is `500`, the status the reference engine
    /// uses and the one agent clients retry (`docs/1147`).
    pub(crate) status: u16,
    pub(crate) message: String,
    /// The visible completion at the seam that refused. The bundle records
    /// this even when the caller has no token vector (a feed refusal inside a
    /// streaming sink).
    pub(crate) raw_completion: Option<String>,
    /// Snapshot of the generated prefix for a streaming refusal. The outer
    /// run may have no output vector (direct) or a later one (deferred).
    pub(super) generated_token_ids: Option<Box<[u32]>>,
}

impl NativeToolRefusal {
    /// A required or named choice that ended without a completed call.
    pub(crate) fn unsatisfied() -> Self {
        Self {
            code: "tool_choice_unsatisfied",
            status: 422,
            message: "required tool choice was not satisfied: the model did not produce a \
                      completed tool call"
                .to_owned(),
            raw_completion: None,
            generated_token_ids: None,
        }
    }

    /// A forced-choice refusal, named by its phrase: a required or selected
    /// choice that was not satisfied is `tool_choice_unsatisfied`; a call to
    /// an undeclared name under a forced choice is `invalid_tool_call`.
    pub(crate) fn parse(message: &str) -> Self {
        if message.starts_with("required tool choice was not satisfied") {
            return Self::unsatisfied();
        }
        let code = if message.starts_with("tool_choice selects") {
            "tool_choice_unsatisfied"
        } else {
            "invalid_tool_call"
        };
        Self {
            code,
            status: 422,
            message: format!("native tool call parse failed: {message}"),
            raw_completion: None,
            generated_token_ids: None,
        }
    }

    /// A frame naming a declared tool that the grammar cannot follow. The turn
    /// is a failed tool call, not an answer: text plus `stop` is
    /// indistinguishable from a final answer and ends an agent loop. `500` is
    /// what the reference engine returns and what omp retries (`docs/1147`).
    pub(crate) fn frame(message: impl Into<String>) -> Self {
        Self {
            code: "native_tool_frame_malformed",
            status: 500,
            message: format!("native tool call frame is malformed: {}", message.into()),
            raw_completion: None,
            generated_token_ids: None,
        }
    }

    /// The request-log class for a terminal native tool error.
    pub(crate) fn error_class(&self) -> &'static str {
        "native_tool_parse"
    }
}

impl std::fmt::Display for NativeToolRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for NativeToolRefusal {}

/// A lane ended at the plan's boundary because at least one rank lost it while
/// another still held it healthy. It is not a generic internal error: the
/// client's stream is about to be closed by the world, and the terminal frame
/// must name the retirement so a truncated answer is never published as a
/// success. `#394` owns the terminal-frame shape; this is the typed cause it
/// carries. The display is deliberately rank-independent — it never names the
/// lost rank or its local cause — because the faulting rank writes the same
/// terminal as its peers and the world front compares those bytes.
#[derive(Debug)]
pub(crate) struct LaneRetired {
    pub(crate) slot: i64,
}

impl LaneRetired {
    pub(crate) fn new(slot: i64) -> Self {
        Self { slot }
    }
}

impl std::fmt::Display for LaneRetired {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the request was retired at step boundary: a rank lost lane {}",
            self.slot
        )
    }
}

impl std::error::Error for LaneRetired {}

/// Only these two speculative faults have a lane-level service response.
/// Keep a device rejection distinct from a suppressed row with no error code:
/// the former has terminal device state and must not take a width-one retry.
fn speculative_service_refusal(
    err: &anyhow::Error,
) -> Option<(&'static str, ember_core::mtp::RoundFault)> {
    use ember_core::mtp::RoundFault;
    let fault = err.downcast_ref::<RoundFault>().or_else(|| {
        err.downcast_ref::<crate::mtp_batch::WaveRefusal>()?
            .round_fault()
    })?;
    let code = match fault {
        RoundFault::Device { code: 6 } => "invalid_speculation",
        RoundFault::Suppressed { .. } => "speculative_round_suppressed",
        _ => return None,
    };
    Some((code, *fault))
}

/// Map a handler failure to the public status and body. A dead CUDA context is
/// a service failure; a package that cannot accept an image is a request the
/// client cannot fix by retrying; everything else is internal.
pub(crate) fn error_response(err: &anyhow::Error, context_dead: bool) -> (&'static str, String) {
    error_response_for(WireProtocol::Chat, err, context_dead)
}

/// The `Retry-After` a typed retryable refusal must carry.
///
/// A plan-boundary timeout, a gate timeout, a wave-scoped gate failure and a
/// wave-scoped plan refusal are retryable: the failed wave published no
/// partial success, and the next wave is a fresh round. One second is the
/// admission queue's own retry scale (the 429 path uses the same value).
pub(crate) fn retry_after_for(err: &anyhow::Error) -> Option<u64> {
    let gate = err.downcast_ref::<ember_cuda::LaunchGateError>();
    if err
        .downcast_ref::<crate::launch_plan::PlanTimeout>()
        .is_some()
        || matches!(gate, Some(ember_cuda::LaunchGateError::TimedOut { .. }))
        || gate.is_some_and(ember_cuda::LaunchGateError::wave_scoped)
        || err
            .downcast_ref::<crate::launch_plan::StepFailure>()
            .is_some_and(crate::launch_plan::StepFailure::wave_scoped)
    {
        Some(1)
    } else {
        None
    }
}

pub(crate) fn error_response_for(
    protocol: WireProtocol,
    err: &anyhow::Error,
    context_dead: bool,
) -> (&'static str, String) {
    let detail = format!("{err:#}");
    // Once SIGINT is received, every request still answerable is a shutdown
    // refusal, not a model, capacity or device error: the operator asked for
    // the stop, and a client must not retry a lane the drain ended for a
    // different reason. The typed error also carries this mapping for a queue
    // drained before the flag is observed (the unit path).
    if shutdown::requested() || err.downcast_ref::<shutdown::Shutdown>().is_some() {
        (
            "503 Service Unavailable",
            protocol
                .failure(503, shutdown::CODE, shutdown::MESSAGE)
                .to_string(),
        )
    } else if context_dead || cuda_context_is_dead(&detail) {
        (
            "503 Service Unavailable",
            protocol
                .failure(503, "context_dead", CONTEXT_DEAD)
                .to_string(),
        )
    } else if let Some(no_speech) = no_speech_error(err) {
        (
            "400 Bad Request",
            protocol
                .failure(400, "invalid_request", no_speech)
                .to_string(),
        )
    } else if matches!(
        err.downcast_ref::<ember_cuda::LaunchGateError>(),
        Some(ember_cuda::LaunchGateError::TimedOut { .. })
    ) {
        // The launch gate is a separate 30 s fail-safe (a desync or a dead
        // device aborts the world). A timed-out wave still must not answer the
        // generic internal error: the world is restarting and the request was
        // not published, so the retryable service-unavailable shape is right.
        (
            "503 Service Unavailable",
            protocol
                .failure(
                    503,
                    "launch_gate_timeout",
                    "the launch gate timed out; the world is restarting; retry the request",
                )
                .to_string(),
        )
    } else if err
        .downcast_ref::<ember_cuda::LaunchGateError>()
        .is_some_and(ember_cuda::LaunchGateError::wave_scoped)
    {
        // The ranks disagreed at one launch barrier before any of them
        // launched it. Every rank fails this same wave with this same error
        // (the body is byte-identical across ranks) and the next wave opens a
        // fresh barrier, so the world is alive and a retry is a new wave.
        (
            "503 Service Unavailable",
            protocol
                .failure(
                    503,
                    "launch_gate_wave_failed",
                    "the ranks disagreed at a launch barrier before launching it; this wave \
                     was failed and the server keeps serving; retry the request",
                )
                .to_string(),
        )
    } else if err
        .downcast_ref::<crate::launch_plan::PlanTimeout>()
        .is_some()
    {
        // A plan round that made no progress is not an internal fault: the
        // world is alive, the failed wave left no partial launch on the wire
        // (the group is decided before any decode launch), and the client can
        // retry. `Retry-After` is added by the writer from the same typed
        // cause. This is the typed alternative to the `internal_error` 500 the
        // acceptance replay counted 273 of.
        (
            "503 Service Unavailable",
            protocol
                .failure(
                    503,
                    "plan_boundary_timeout",
                    "the launch plan boundary made no progress; the wave was abandoned \
                     before it could complete; retry the request",
                )
                .to_string(),
        )
    } else if err
        .downcast_ref::<crate::launch_plan::StepFailure>()
        .is_some_and(crate::launch_plan::StepFailure::wave_scoped)
    {
        // The one shared plan refused this step on every rank before any of
        // them launched it (#998: a boundary whose wide partition no rank
        // could stage). The wave is failed typed, the world keeps serving,
        // and a retry is planned by a fresh board round in the next wave.
        (
            "503 Service Unavailable",
            protocol
                .failure(
                    503,
                    "plan_step_refused",
                    "the ranks could not agree this wave's launch plan; this wave was \
                     failed and the server keeps serving; retry the request",
                )
                .to_string(),
        )
    } else if let Some(window) = err.downcast_ref::<crate::contract_stage::ContextWindow>() {
        (
            "400 Bad Request",
            protocol.failure(400, "context_limit", window).to_string(),
        )
    } else if let Some(limit) = err.downcast_ref::<crate::contract_stage::ContextLimit>() {
        // A request the cache this boot mapped cannot hold: the client can make it
        // fit, so it is a request error and the body names the limit (docs/43).
        (
            "400 Bad Request",
            protocol.failure(400, "context_limit", limit).to_string(),
        )
    } else if let Some(staging) = err.downcast_ref::<crate::contract_stage::ContextStage>() {
        // The prompt fits the declared context but no declared prefill bucket
        // can stage one of its windows. The client can shorten it, so this is a
        // request error, never the generic 500 it used to be.
        (
            "400 Bad Request",
            protocol.failure(400, "context_limit", staging).to_string(),
        )
    } else if let Some(exhausted) = err.downcast_ref::<KvPoolExhausted>() {
        // The fixed pool has no free pages for this request. It is a service
        // capacity refusal (in-flight requests will return pages), and the body
        // names wanted/free/shortfall (docs/83).
        (
            "503 Service Unavailable",
            protocol
                .failure(503, "kv_pool_exhausted", exhausted)
                .to_string(),
        )
    } else if let Some(snapshot) = err.downcast_ref::<SnapshotCapacity>() {
        // A wave lane had no snapshot row. The whole cohort is refused with
        // this same body; no sibling launches without the lane.
        (
            "503 Service Unavailable",
            protocol
                .failure(503, "snapshot_capacity", snapshot)
                .to_string(),
        )
    } else if let Some(busy) = err.downcast_ref::<PageLeaseBusy>() {
        // A static page window had no room beside the cohort's planned lanes.
        // Parking one row would launch a partial batch, so the wave refuses.
        (
            "503 Service Unavailable",
            protocol.failure(503, "page_lease_busy", busy).to_string(),
        )
    } else if let Some(slots) = err.downcast_ref::<FeatureSlotCapacity>() {
        (
            "503 Service Unavailable",
            protocol
                .failure(503, "feature_slot_capacity", slots)
                .to_string(),
        )
    } else if let Some(mismatch) = err.downcast_ref::<PageTagMismatch>() {
        // The row's staged pages were re-leased after its launch. This is an
        // internal ownership fault, not a request error: answer that row with
        // the exact row/slot/page/tags and publish no token (docs/167).
        (
            "500 Internal Server Error",
            protocol
                .failure(500, "page_tag_mismatch", mismatch)
                .to_string(),
        )
    } else if let Some(refusal) = err.downcast_ref::<NativeToolRefusal>() {
        (
            status_line(refusal.status),
            protocol
                .failure(refusal.status, refusal.code, refusal.message.as_str())
                .to_string(),
        )
    } else if let Some(retired) = err.downcast_ref::<LaneRetired>() {
        // The plan ended this lane because a peer lost it. Every rank that
        // still held the lane answers with the same typed terminal — the rank
        // whose own failure caused the retirement included — so the world
        // front never sees one rank's error frame next to another rank's
        // truncated success or retirement.
        (
            "503 Service Unavailable",
            protocol
                .failure(503, "lane_retired", retired.to_string())
                .to_string(),
        )
    } else if let Some((code, fault)) = speculative_service_refusal(err) {
        (
            "503 Service Unavailable",
            protocol.failure(503, code, fault).to_string(),
        )
    } else if let Some(logprob) = err.downcast_ref::<LogprobHttpError>() {
        (
            logprob.status(),
            protocol
                .failure(
                    http_code(logprob.status()),
                    logprob.code(),
                    logprob.message(),
                )
                .to_string(),
        )
    } else if let Some(no_publication) = err.downcast_ref::<SamplingNoPublication>() {
        // The sampler's fail-closed return is request data, not a transport or
        // transport-level fault: name it so a client can distinguish an empty
        // sample from an internal error. The lane is failed; its siblings and
        // the world keep running.
        (
            "500 Internal Server Error",
            protocol
                .failure(500, "sampling_no_publication", no_publication)
                .to_string(),
        )
    } else if let Some(grammar) = err.downcast_ref::<crate::grammar_serve::GrammarRefusal>() {
        (
            grammar.status(),
            protocol
                .failure(
                    http_code(grammar.status()),
                    grammar.code(),
                    grammar.message(),
                )
                .to_string(),
        )
    } else if let Some(refusal) = err.downcast_ref::<SamplingRefusal>() {
        // A request refusal raised after admission (the one-request path's
        // `SINGLE_PATH_REFUSAL`) is still the client's request error, never
        // the generic 500 (#998 c51878 answered one `internal_error`).
        (
            refusal.status(),
            protocol
                .failure(
                    http_code(refusal.status()),
                    refusal.code(),
                    refusal.message(),
                )
                .to_string(),
        )
    } else {
        (
            "500 Internal Server Error",
            protocol
                .failure(500, "internal_error", "internal server error")
                .to_string(),
        )
    }
}

/// Whether this boot stages from the package's contracts.
///
/// `--contract` selects it explicitly. It is also selected when no protocol
/// template was supplied: a template-less boot has no writes to synthesize a
/// request frame from, so the raw signed export's declarations are the only
/// staging source. A package that carries no signed declarations still refuses
/// at [`crate::contract_stage::PackageContracts::load_signed`], so this
/// selection never turns "no template and no contracts" into a served boot.
#[cfg(test)]
#[must_use]
pub(crate) fn contract_staging_selected(explicit: bool, template: Option<&Path>) -> bool {
    explicit || template.is_none()
}

/// In contract mode the declared window is mandatory: a package that declares
/// none (or whose serving contract failed to parse) must not fall back to the
/// page bound, which is exactly the divergence the declared check closes. The
/// zero fallback remains only for template-replay servers.
pub(crate) fn require_declared_window(contract: bool, declared: u64) -> Result<()> {
    if contract && declared == 0 {
        anyhow::bail!(
            "--contract requires the package to declare a nonzero serving context \
             (max_sequence_tokens); this package declares none, so the declared-window \
             check would be skipped"
        );
    }
    Ok(())
}

/// Borrowed counterpart of [`decode_graph_for`] avoiding a `String` allocation
/// when the caller only inspects the graph name.
pub(crate) fn decode_graph_name_for(
    model: &ember_core::ModelContract,
    lanes: usize,
) -> Option<&str> {
    let mut best: Option<(usize, &str)> = None;
    let mut has_numeric = false;
    let mut first_decode: Option<&str> = None;
    for g in &model.graphs {
        let Some(rest) = g.name.strip_prefix("decode") else {
            continue;
        };
        if first_decode.is_none() {
            first_decode = Some(g.name.as_str());
        }
        if let Ok(n) = rest.parse::<usize>() {
            has_numeric = true;
            if n >= lanes
                && best.is_none_or(|(best_n, best_name)| (n, g.name.as_str()) < (best_n, best_name))
            {
                best = Some((n, g.name.as_str()));
            }
        }
    }
    if let Some((_, name)) = best {
        return Some(name);
    }
    // Numeric graphs exist but none covers this wave: refuse rather than stage
    // more rows into a narrower graph (the P0 uncomputed-lane corruption).
    if has_numeric {
        return None;
    }
    // A package may name its decode walk `decode`, `decode_step`, ...; the old
    // code took the first such name. Keep that fallback only when no numeric
    // `decodeN` exists, because its width is not knowable from the name.
    first_decode
}

/// The package's decode graph for a lane count: the smallest declared `decodeN`
/// with `N >= lanes`, else the largest. `decode1` bakes one lane, so a batch run
/// through it leaves every later lane uncomputed (a lane repeating its first
/// token, P0 batch corruption).
pub(crate) fn decode_graph_for(model: &ember_core::ModelContract, lanes: usize) -> Option<String> {
    decode_graph_name_for(model, lanes).map(str::to_owned)
}

/// The widest numeric decode graph the package declares, or None when its decode
/// graphs are not named `decodeN` (width unknown from the name).
/// Why a batch has no decode graph, distinguishing "none declared" from "wider
/// than the widest declared `decodeN`". Used by `decode_live` so the error names
/// the real cause.
pub(crate) fn decode_refusal(model: &ember_core::ModelContract, lanes: usize) -> String {
    match decode_width(model) {
        Some(width) if lanes > width => format!(
            "a batch of {lanes} lanes exceeds the widest declared decode graph \
             (decode{width}); lower --max-batch or the wave width"
        ),
        _ => "the package declares no decode graph for a batch".to_string(),
    }
}

#[cfg(test)]
mod area02_health_tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn health_body_reports_area02_telemetry_counters() {
        let continuations =
            std::sync::Arc::new(super::super::continuations::ContinuationStore::default());
        continuations
            .delta_tokens_saved_handle()
            .fetch_add(42, Ordering::Relaxed);
        let telemetry = HealthTelemetry {
            prefix_guard_rejects: std::sync::Arc::new(AtomicU64::new(7)),
            quarantined_unmapped_graphs: std::sync::Arc::new(AtomicU64::new(3)),
            continuations,
            cache_started: std::time::Instant::now(),
        };
        let snapshot = telemetry.snapshot();
        assert_eq!(snapshot.prefix_guard_rejects_total, 7);
        assert_eq!(snapshot.quarantined_unmapped_graphs_total, 3);
        assert_eq!(snapshot.anchors_active, 0);
        assert_eq!(snapshot.continuations_delta_tokens_saved_total, 42);
        let body: serde_json::Value =
            serde_json::from_str(&health_ok_body_with_self_test_and_telemetry(
                crate::engram_resident::EngramResidentCounters::default(),
                GraphsReady::complete(),
                None,
                snapshot,
            ))
            .expect("health JSON");
        assert_eq!(body["ember_prefix_guard_rejects_total"], 7);
        assert_eq!(body["ember_anchors_active"], 0);
        assert_eq!(body["ember_continuations_delta_tokens_saved_total"], 42);
        assert_eq!(body["ember_quarantined_unmapped_graphs_total"], 3);
        assert!(body["ember_keep_alive_reused_total"].as_u64().is_some());
        assert!(body["ember_keep_alive_connections_closed_total"]
            .as_u64()
            .is_some());
    }
}
