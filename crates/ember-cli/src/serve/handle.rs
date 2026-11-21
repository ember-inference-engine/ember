//! `Serving::handle`/`handle_request`: answer one already-read request; moved out of `serve.rs` unchanged (wave 2).
use super::*;
impl Serving {
    /// Answer one already-read request.
    ///
    /// The CUDA context belongs to the thread that created it, so this runs on the
    /// single owning thread while accept and read happen on their own threads: a
    /// client that is slow to send - or a request that takes ten seconds of GPU -
    /// no longer blocks the listener. Two requests still serialise on the device,
    /// which is honest: the staging ladder is single-lane.
    pub(crate) fn handle(
        &mut self,
        stream: std::net::TcpStream,
        method: String,
        path: String,
        body: Vec<u8>,
        headers: String,
        enqueued_at: Option<std::time::Instant>,
    ) -> Result<()> {
        // A single-path request is one lane on every rank; it carries no batch
        // fingerprint. Clearing here also covers towers and deferred rows run
        // from inside a wave.
        self.launch_fingerprint = None;
        let mut conn = NetConn::new(stream);
        let protocol = WireProtocol::from_path(path.split('?').next().unwrap_or(&path));
        let outcome = self.handle_request(&mut conn, method, path, body, headers, enqueued_at);
        dispatch_outcome_for(
            &mut conn,
            &mut self.metrics,
            protocol,
            self.context_dead,
            outcome,
        )
    }

    /// The request itself, with the connection still owned by the caller so a
    /// failure can be answered at this seam. An error before `reply`/`begin_sse`
    /// leaves `conn.started` false and gets a public JSON body; an error after a
    /// stream began only closes the socket (a second status line would corrupt
    /// the SSE response the client is already reading).
    ///
    /// `enqueued_at` is the front's arrival stamp for this row when it went
    /// through the admission queue; it is the same clock the batch finalizer
    /// reports as the queue wait.
    pub(crate) fn handle_request(
        &mut self,
        conn: &mut NetConn,
        method: String,
        path: String,
        mut body: Vec<u8>,
        headers: String,
        enqueued_at: Option<std::time::Instant>,
    ) -> Result<()> {
        let serving = self;
        // The query string is not part of the route: `/metrics?format=json` and
        // `/metrics` are one handler, and a client may append anything to a
        // cache-busting URL. Keep the query for the handlers that read it.
        let (path, query) = match path.split_once('?') {
            Some((path, query)) => (path.to_string(), query.to_string()),
            None => (path, String::new()),
        };
        // The DeepSeek-compatible surface is the same route under an extra
        // prefix. Its request rules differ (no required `max_tokens`, the
        // `latest_reminder` turn, server tool declarations), so the surface is
        // decided before the path is canonicalised for routing. The preflight
        // below therefore sees the canonical path too: an `OPTIONS` on
        // `/anthropic/v1/messages` is answered for `/v1/messages`.
        let deepseek_surface = path.starts_with("/anthropic/");
        // The Files API is the one prefix route that carries an id after the
        // mount point, so its alias is rewritten by prefix rather than by the
        // exact-path table below.
        let path = match path.strip_prefix("/anthropic/v1/files") {
            Some(rest) => format!("/v1/files{rest}"),
            None => canonical_route(&path).to_string(),
        };
        // Browser access is opt-in per origin (`--cors-origin`). Record the
        // grant on the connection so every writer (JSON, error, SSE, NDJSON)
        // carries it, and answer a preflight before auth and before the route's
        // own method check: a preflight never presents credentials.
        let origin = header_value(&headers, "origin").map(str::to_string);
        grant_origin(conn, &serving.cors_origins, &headers);
        if method == "OPTIONS" && !serving.cors_origins.is_empty() {
            if let Some(origin) = origin.as_deref() {
                if allowed_methods(&path).is_some() {
                    if conn.cors_origin.is_some() {
                        write_cors_preflight(conn, origin);
                    } else {
                        record_error(conn, &mut serving.metrics);
                        conn.reply(
                            "403 Forbidden",
                            "{\"error\":{\"message\":\"origin is not an allowed CORS origin\",\
                             \"type\":\"invalid_request_error\",\"param\":null,\
                             \"code\":\"cors_origin_refused\"}}",
                        );
                    }
                    return Ok(());
                }
            }
        }
        // A known path with a method it does not serve is `405 Method Not
        // Allowed`, as axum's router answers before auth and before a handler
        // (`helios/src/server.rs:417-423`). The body is empty and `Allow` names
        // the methods the route does define.
        if let Some(allow) = allowed_methods(&path) {
            if !method_allowed(allow, &method) {
                write_method_not_allowed(conn, allow);
                return Ok(());
            }
        }
        // `axum`'s `get` route also answers `HEAD`; borrow the GET handler and
        // suppress its body in `write_http_with_id`.
        let method = if method == "HEAD" {
            conn.head = true;
            "GET".to_string()
        } else {
            method
        };
        // A deferred byte-level verification can fail after the listener is
        // up. Once it does, the world is poisoned: no further generation,
        // model card or health check may present the package as usable. The
        // typed refusal names the verification failure, not a CUDA error.
        if let Some(session) = serving.s.session.as_ref() {
            if let Some(payload) = session.pkg.payload2_shared() {
                if let Some(reason) = payload.poison_error() {
                    let message = format!(
                        "payload-2 verification failed after admission; the world is \
                         poisoned: {reason}"
                    );
                    let protocol = WireProtocol::from_path(&path);
                    if protocol == WireProtocol::Chat {
                        reply_error(
                            conn,
                            &mut serving.metrics,
                            "503 Service Unavailable",
                            &message,
                            "server_error",
                            "payload_verification_failed",
                        );
                    } else {
                        reply_protocol_error(
                            conn,
                            &mut serving.metrics,
                            protocol,
                            503,
                            "503 Service Unavailable",
                            &message,
                            Some("payload_verification_failed"),
                        );
                    }
                    return Ok(());
                }
            }
        }
        // Only a generation route holds a request's device/cache work. The
        // guard lowers the gauge on every exit, including a mid-stream
        // disconnect; a server at rest must report zero.
        let generation = generation_route(&method, &path);
        let _active = generation.then(|| ActiveRequests::enter(&serving.metrics));
        // Opt-in request profile: inert unless the env
        // var is set; the contract path below records into it and emits one JSON
        // line per request on stderr.
        let mut prof = crate::profile::Profile::detect();
        let tokenizer = std::sync::Arc::clone(&serving.tokenizer);
        // One bearer token, if the operator asked for one. `open_route` names
        // the four answers that stay open (`/health`, `/metrics` and the two
        // witness routes), so a supervisor can probe without the secret.
        let open_page = open_route(&path);
        // The newly wired routes use Flare's auth envelope (`authentication_error`
        // for OpenAI/Responses/Messages, and OpenAI's shape even under `/api/*`);
        // the existing OpenAI routes keep their exact body.
        let protocol_route = matches!(
            path.as_str(),
            "/v1/responses"
                | "/v1/messages"
                | "/v1/messages/count_tokens"
                | "/api/tags"
                | "/api/show"
                | "/api/chat"
                | "/api/generate"
        ) || path == "/v1/files"
            || path.starts_with("/v1/files/");
        if let Some(key) = serving.api_key.as_deref() {
            if !open_page {
                let header = |name: &str| {
                    headers.lines().find_map(|line| {
                        let (field, value) = line.split_once(':')?;
                        field
                            .trim()
                            .eq_ignore_ascii_case(name)
                            .then(|| value.trim())
                    })
                };
                let authorization = header("authorization");
                if protocol_route {
                    let x_api_key = header("x-api-key");
                    if let Err(body) = protocols::authorize(
                        WireProtocol::from_path(&path),
                        Some(key),
                        authorization,
                        x_api_key,
                    ) {
                        record_error(conn, &mut serving.metrics);
                        conn.write_error("401 Unauthorized", &body.to_string());
                        return Ok(());
                    }
                } else {
                    let presented =
                        authorization.and_then(|v| v.strip_prefix("Bearer ").map(str::trim));
                    if presented != Some(key) {
                        reply_error(
                            conn,
                            &mut serving.metrics,
                            "401 Unauthorized",
                            "missing or wrong bearer token",
                            "invalid_request_error",
                            "unauthorized",
                        );
                        return Ok(());
                    }
                }
            }
        }
        // Anthropic's version gate: the route is only defined for
        // `2023-06-01`, and the reference answers 400 (not 404) for a missing or
        // unsupported value. Check it before any body work so a client gets the
        // real reason even when its body would also fail. DeepSeek's compatible
        // endpoint does not require the header (chat-demo sends none), so an
        // absent version is accepted there while a present wrong version is
        // still refused on both surfaces.
        if path == "/v1/messages" || path == "/v1/messages/count_tokens" {
            let version = headers.lines().find_map(|line| {
                let (field, value) = line.split_once(':')?;
                field
                    .trim()
                    .eq_ignore_ascii_case("anthropic-version")
                    .then(|| value.trim().to_string())
            });
            let version_ok =
                version.as_deref() == Some("2023-06-01") || (deepseek_surface && version.is_none());
            if !version_ok {
                reply_protocol_error(
                    conn,
                    &mut serving.metrics,
                    WireProtocol::Messages,
                    400,
                    "400 Bad Request",
                    "anthropic-version must be 2023-06-01",
                    None,
                );
                return Ok(());
            }
        }
        if serving.context_dead
            && method == "POST"
            && path != "/v1/messages/count_tokens"
            && path != "/v1/files"
        {
            let protocol = WireProtocol::from_path(&path);
            if protocol == WireProtocol::Chat {
                reply_error(
                    conn,
                    &mut serving.metrics,
                    "503 Service Unavailable",
                    CONTEXT_DEAD,
                    "server_error",
                    "context_dead",
                );
            } else {
                reply_protocol_error(
                    conn,
                    &mut serving.metrics,
                    protocol,
                    503,
                    "503 Service Unavailable",
                    CONTEXT_DEAD,
                    Some("context_dead"),
                );
            }
            return Ok(());
        }
        // `Content-Encoding` is decoded before the route sees the body. The
        // official table and its three refusals are in
        // `helios/src/server/http.rs:70-107`; the decoded bound is the same
        // 32 MiB encoded bound (`helios/src/server.rs:427`).
        let decodes_body = method == "POST"
            && matches!(
                path.as_str(),
                "/v1/chat/completions"
                    | "/v1/completions"
                    | "/v1/responses"
                    | "/v1/messages"
                    | "/v1/messages/count_tokens"
                    | "/api/chat"
                    | "/api/generate"
            );
        if decodes_body {
            match crate::http_body::decode(&body, &headers, MAX_REQUEST_BODY_BYTES) {
                Ok(decoded) => body = decoded,
                Err(error) => {
                    let protocol = WireProtocol::from_path(&path);
                    reply_protocol_error(
                        conn,
                        &mut serving.metrics,
                        protocol,
                        error.status(),
                        status_line(error.status()),
                        &error.message(),
                        None,
                    );
                    return Ok(());
                }
            }
        }
        if generation {
            conn.request_id = Some(generation_request_id(&headers, &path));
        }
        match (method.as_str(), path.as_str()) {
            ("GET", "/internal/record") => {
                // SIM4's wave-mode replay has no device completion table. The
                // world front still requires the witness, so a scripted CPU
                // rank answers one deterministic row: every rank has the same
                // row by construction, and the bodies (which are compared)
                // prove the token agreement this digest would otherwise add.
                #[cfg(test)]
                if serving.s.session.is_none() && serving.scripted.is_some() {
                    let digest = "0".repeat(64);
                    let body = serde_json::json!({
                        "rank": serving.rank,
                        "device": 0,
                        "frames": 1,
                        "lanes": 1,
                        "words": 0,
                        "frame": 0,
                        "bytes": 0,
                        "digest": digest,
                    })
                    .to_string();
                    conn.reply("200 OK", &body);
                    return Ok(());
                }
                // The world front reads this after a generation to prove the
                // ranks' completion tables agree. It is not a public surface:
                // it exposes no token or logit, only a digest of the table the
                // package already declares.
                match crate::session::read_completion_table(&serving.s) {
                    Ok((layout, frame, bytes)) => {
                        let digest = hex::encode(ember_core::crypto::sha256(&bytes));
                        let body = serde_json::json!({
                            "rank": serving.s.rank_ctx.as_ref().map(|ctx| ctx.rank),
                            "device": serving.s.cuda.device_index(),
                            "frames": layout.frames(),
                            "lanes": layout.lanes(),
                            "words": layout.words(),
                            "frame": frame,
                            "bytes": bytes.len(),
                            "digest": digest,
                        })
                        .to_string();
                        conn.reply("200 OK", &body);
                    }
                    Err(e) => {
                        conn.reply(
                            "503 Service Unavailable",
                            &serde_json::json!({ "error": e.to_string() }).to_string(),
                        );
                    }
                }
            }
            ("GET", "/internal/lane") => {
                // The world front reads a continuous lane's committed-token
                // witness here. A `Join` reads one lane's record when it
                // disagrees; the buffered `Initial` dispatcher reads the whole
                // cohort's records before it publishes, because the shared
                // completion table is not a point-in-time witness while a wave
                // runs. A streaming `Initial` lane's record is served by the
                // rank's front (`serve/front.rs`) while the wave still runs.
                // `?stamps=a,b,...` answers one digest over exactly those
                // records; `?stamp=a` keeps the per-lane answer. The replies
                // carry digests and counts, never the token ids, so this
                // internal surface exposes no model bytes.
                if let Some(stamps) = query_value(&query, "stamps") {
                    let stamps: Vec<&str> = if stamps.is_empty() {
                        Vec::new()
                    } else {
                        stamps.split(',').collect()
                    };
                    match cohort_witness_digest(&serving.lane_witness, &stamps) {
                        Some((digest, exact)) => {
                            let body = serde_json::json!({
                                "lanes": stamps.len(),
                                "exact": exact,
                                "digest": digest,
                            })
                            .to_string();
                            conn.reply("200 OK", &body);
                        }
                        None => {
                            conn.reply("404 Not Found", "{\"error\":\"no cohort record\"}");
                        }
                    }
                    return Ok(());
                }
                let record = query_value(&query, "stamp")
                    .and_then(|stamp| serving.lane_witness.lookup(stamp));
                match record {
                    Some(record) => {
                        let body = serde_json::json!({
                            "tokens": record.tokens,
                            "usage": record.usage,
                            "exact": record.exact,
                            "digest": record.digest,
                        })
                        .to_string();
                        conn.reply("200 OK", &body);
                    }
                    None => {
                        conn.reply("404 Not Found", "{\"error\":\"no lane record\"}");
                    }
                }
            }
            ("GET", "/health") => {
                if shutdown::requested() {
                    // Checked first, as the front's intercepted probe does: a
                    // probe during the drain is a stop, not an unhealthy model,
                    // even if the context died at the same moment. A fail-fast
                    // client must not mistake it for a capacity error.
                    conn.reply("503 Service Unavailable", &shutdown::health_body());
                } else if serving.context_dead {
                    record_error(conn, &mut serving.metrics);
                    conn.reply(
                        "503 Service Unavailable",
                        &health_unavailable_body().to_string(),
                    );
                } else {
                    conn.reply("200 OK", &health_ok_body(serving.graphs_ready.report()));
                }
            }
            ("GET", "/metrics") => {
                // `?format=json` and `Accept: application/json` select the
                // snapshot; anything else named explicitly is a 400, never a
                // silently different document.
                let json = match metrics_wants_json(&query, &headers) {
                    Ok(json) => json,
                    Err(message) => {
                        reply_protocol_error(
                            conn,
                            &mut serving.metrics,
                            WireProtocol::Chat,
                            400,
                            "400 Bad Request",
                            &message,
                            Some("invalid_request"),
                        );
                        return Ok(());
                    }
                };
                let prefix = serving.prefix_metrics_view();
                let hygiene = serving.hygiene_counters();
                if json {
                    let body = metrics_json_serving(
                        &serving.metrics,
                        serving.kv_pool.as_ref(),
                        prefix.as_ref(),
                        hygiene,
                        crate::engram_resident::counters(),
                    )
                    .to_string();
                    conn.reply("200 OK", &body);
                } else {
                    let body = metrics_body_serving(
                        &serving.metrics,
                        serving.kv_pool.as_ref(),
                        prefix.as_ref(),
                        hygiene,
                        crate::engram_resident::counters(),
                    );
                    // A `HEAD` request keeps this document's exact headers and
                    // writes no body.
                    let cors = conn.cors_block();
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\n\
                         Content-Length: {}\r\nConnection: close\r\n{cors}\r\n{}",
                        body.len(),
                        if conn.head { "" } else { body.as_str() }
                    );
                    conn.started = true;
                    if let Err(e) = std::io::Write::write_all(&mut conn.stream, response.as_bytes())
                    {
                        serve_err!("[  warn  ] metrics: {e}");
                    }
                }
            }
            ("GET", "/api/tags") | ("POST", "/api/show") => {
                let discovery = ollama_discovery(serving);
                handle_ollama_route(conn, &mut serving.metrics, &discovery, &path, &body);
            }
            ("GET", "/v1/responses") => {
                handle_responses_websocket(conn, &mut serving.metrics);
            }
            ("GET", "/v1/models") => {
                let body = serde_json::json!({
                    "object": "list",
                    "data": [model_card(serving)],
                });
                conn.reply("200 OK", &body.to_string());
            }
            ("GET", name) if name.starts_with("/v1/models/") => {
                let requested = percent_decode(&name["/v1/models/".len()..]);
                if requested == serving.model_id {
                    conn.reply("200 OK", &model_card(serving).to_string());
                } else {
                    let (status, body) = protocols::model_not_found(&requested);
                    record_error(conn, &mut serving.metrics);
                    conn.reply(status_line(status), &body.to_string());
                }
            }
            ("POST", "/v1/messages/count_tokens") => {
                // Token counting is a pure tokenizer operation: no staging, no
                // GPU, no output budget. It still renders the package's template
                // so the number matches what a generation request would prefill.
                let mut req: serde_json::Value = match serde_json::from_slice(&body) {
                    Ok(v) => v,
                    Err(e) => {
                        reply_protocol_error(
                            conn,
                            &mut serving.metrics,
                            WireProtocol::Messages,
                            400,
                            "400 Bad Request",
                            &format!("invalid JSON request: {e}"),
                            None,
                        );
                        return Ok(());
                    }
                };
                if let Err(error) =
                    files::resolve_message_blocks(&mut req, &serving.files, &files::scope(&headers))
                {
                    reply_protocol_error(
                        conn,
                        &mut serving.metrics,
                        WireProtocol::Messages,
                        error.status,
                        status_line(error.status),
                        &error.message,
                        None,
                    );
                    return Ok(());
                }
                let request =
                    match protocols::parse_messages_with_surface(&req, false, deepseek_surface) {
                        Ok(request) => request,
                        Err(error) => {
                            reply_protocol_error(
                                conn,
                                &mut serving.metrics,
                                WireProtocol::Messages,
                                error.status,
                                status_line(error.status),
                                &error.message,
                                None,
                            );
                            return Ok(());
                        }
                    };
                if protocols::messages_has_image(&request) {
                    reply_protocol_error(
                        conn,
                        &mut serving.metrics,
                        WireProtocol::Messages,
                        400,
                        "400 Bad Request",
                        "image content is not supported on /v1/messages/count_tokens",
                        None,
                    );
                    return Ok(());
                }
                let mut canonical = protocols::messages_chat_body(&request);
                // The count route answers through the same canonical body and
                // gate as generation: a dropped object would accept a control
                // this boot must refuse.
                TestControls::carry(&req, &mut canonical);
                match chat_input(serving, &tokenizer, &canonical, "/v1/messages") {
                    Ok(input) => {
                        let body = protocols::count_tokens_response(input.ids.len() as u64);
                        conn.reply("200 OK", &body.to_string());
                    }
                    Err(error) => reject_generation_input(
                        conn,
                        &mut serving.metrics,
                        WireProtocol::Messages,
                        &error,
                    ),
                }
            }
            ("POST", "/v1/files") => {
                // chat-demo uploads an attachment once and then references the
                // returned id from a document block. Nothing here touches the
                // device; a text document becomes a text block at the Messages
                // seam.
                let scope = files::scope(&headers);
                match files::upload(&serving.files, &body, &headers, &scope) {
                    Ok(file) => conn.reply("200 OK", &file.to_string()),
                    Err(error) => reply_protocol_error(
                        conn,
                        &mut serving.metrics,
                        WireProtocol::Messages,
                        error.status,
                        status_line(error.status),
                        &error.message,
                        error.code,
                    ),
                }
            }
            ("DELETE", name) if name.starts_with("/v1/files/") => {
                let id = percent_decode(&name["/v1/files/".len()..]);
                let scope = files::scope(&headers);
                match files::delete(&serving.files, &id, &scope) {
                    Ok(body) => conn.reply("200 OK", &body.to_string()),
                    Err(error) => reply_protocol_error(
                        conn,
                        &mut serving.metrics,
                        WireProtocol::Messages,
                        error.status,
                        status_line(error.status),
                        &error.message,
                        error.code,
                    ),
                }
            }
            ("POST", "/v1/chat/completions")
            | ("POST", "/v1/completions")
            | ("POST", "/v1/responses")
            | ("POST", "/v1/messages")
            | ("POST", "/api/chat")
            | ("POST", "/api/generate") => {
                let responses_route = path == "/v1/responses";
                let completions_route = path == "/v1/completions";
                let messages_route = path == "/v1/messages";
                let ollama_route = ollama_generation_route(&path).is_some();
                let protocol = WireProtocol::from_path(&path);
                // The world front's per-request identity. Every id and
                // wall-clock below is minted from it, so all ranks render the
                // same bytes; a direct client falls back to the arrival mint.
                let stamp = RequestStamp::from_headers(&headers);
                let mut req: serde_json::Value = match serde_json::from_slice(&body) {
                    Ok(v) => v,
                    Err(e) => {
                        if responses_route || completions_route || messages_route || ollama_route {
                            reply_protocol_error(
                                conn,
                                &mut serving.metrics,
                                protocol,
                                400,
                                "400 Bad Request",
                                &format!("invalid JSON request: {e}"),
                                None,
                            );
                        } else {
                            reject_request(
                                conn,
                                &mut serving.metrics,
                                "400 Bad Request",
                                &format!("invalid JSON request: {e}"),
                                "invalid_json",
                            );
                        }
                        return Ok(());
                    }
                };
                if messages_route {
                    // A `document` block that names a Files API upload becomes
                    // a text block before the Messages parser and tokenizer see
                    // it; a stale id or a PDF is the Anthropic-shaped 400.
                    if let Err(error) = files::resolve_message_blocks(
                        &mut req,
                        &serving.files,
                        &files::scope(&headers),
                    ) {
                        reply_protocol_error(
                            conn,
                            &mut serving.metrics,
                            WireProtocol::Messages,
                            error.status,
                            status_line(error.status),
                            &error.message,
                            None,
                        );
                        return Ok(());
                    }
                }
                let mut completion_plan = if completions_route {
                    match completion_plan_with_eos_gate_stamped(
                        &tokenizer,
                        &req,
                        true,
                        serving.contract,
                        serving.mtp,
                        serving.logprob_geometry.as_ref(),
                        serving.logprob_surface_error.as_ref(),
                        serving.allow_ignore_eos,
                        &stamp,
                    ) {
                        Ok(plan) => Some(plan),
                        Err(error) => {
                            reply_protocol_error(
                                conn,
                                &mut serving.metrics,
                                WireProtocol::Completions,
                                error.status,
                                status_line(error.status),
                                &error.message,
                                error.code,
                            );
                            return Ok(());
                        }
                    }
                } else {
                    None
                };
                if let Some(plan) = completion_plan.as_mut() {
                    // The vocabulary is needed only to bound forced token ids.
                    // A closure keeps an ordinary completions request off the
                    // signed-vocabulary check (and its 500 for a declaration
                    // above u32::MAX) when `forced_tokens` is absent or the
                    // diagnostic gate refuses first.
                    match forced_decode_plan(
                        plan,
                        serving.diagnostic_forced_decode,
                        serving.mtp,
                        serving.logprob_geometry.as_ref(),
                        serving.logprob_surface_error.as_ref(),
                        || signed_vocabulary(&serving.contracts),
                    ) {
                        Ok(forced) => plan.forced = forced,
                        Err(error) => {
                            reply_protocol_error(
                                conn,
                                &mut serving.metrics,
                                WireProtocol::Completions,
                                error.status,
                                status_line(error.status),
                                &error.message,
                                error.code,
                            );
                            return Ok(());
                        }
                    }
                }
                let messages_plan = if messages_route {
                    match messages_plan_stamped(&req, &stamp, deepseek_surface) {
                        Ok(plan) => Some(plan),
                        Err(error) => {
                            reply_protocol_error(
                                conn,
                                &mut serving.metrics,
                                WireProtocol::Messages,
                                error.status,
                                status_line(error.status),
                                &error.message,
                                None,
                            );
                            return Ok(());
                        }
                    }
                } else {
                    None
                };
                let ollama_plan = if ollama_route {
                    let route = ollama_generation_route(&path).expect("ollama_route names a route");
                    match protocols::OllamaGeneration::parse(&req, route, stamp.timestamp()) {
                        Ok(plan) => {
                            let discovery = ollama_discovery(serving);
                            if !ollama_model_served(&discovery, &plan.model) {
                                reply_protocol_error(
                                    conn,
                                    &mut serving.metrics,
                                    WireProtocol::Ollama,
                                    404,
                                    status_line(404),
                                    &format!("model '{}' not found", plan.model),
                                    None,
                                );
                                return Ok(());
                            }
                            Some(plan)
                        }
                        Err(error) => {
                            reply_protocol_error(
                                conn,
                                &mut serving.metrics,
                                WireProtocol::Ollama,
                                error.status,
                                status_line(error.status),
                                &error.message,
                                None,
                            );
                            return Ok(());
                        }
                    }
                } else {
                    None
                };
                // The request-level test switches travel with the canonical
                // body, not with any one protocol's control list: without the
                // carry `/v1/messages` would drop `ember_test` before the one
                // parser and boot gate (`chat_input`) saw it.
                let test_object = req.get(TEST_REQUEST_FIELD).cloned();
                let mut req = if let Some(plan) = ollama_plan.as_ref() {
                    plan.body.clone()
                } else if let Some(plan) = messages_plan.as_ref() {
                    protocols::messages_chat_body(&plan.request)
                } else if let Some(plan) = completion_plan.as_ref() {
                    plan.body.clone()
                } else {
                    req
                };
                if let Some(test) = test_object {
                    req[TEST_REQUEST_FIELD] = test;
                }
                // No SSE `id:` is emitted, so a `Last-Event-ID` cannot name
                // anything this server could replay. Refuse before any
                // tokenization, lease or SSE header: a 400 is the only honest
                // answer, and a client can retry the whole request.
                if requests_stream_resume(&headers, &req) {
                    if responses_route || completions_route || messages_route || ollama_route {
                        reply_protocol_error(
                            conn,
                            &mut serving.metrics,
                            protocol,
                            400,
                            "400 Bad Request",
                            STREAM_RESUME_UNSUPPORTED,
                            Some("stream_resume_unsupported"),
                        );
                    } else {
                        reject_request(
                            conn,
                            &mut serving.metrics,
                            "400 Bad Request",
                            STREAM_RESUME_UNSUPPORTED,
                            "stream_resume_unsupported",
                        );
                    }
                    return Ok(());
                }
                if let Some(plan) = completion_plan.as_ref() {
                    // A prompt array with `max_tokens: 0` is still a tokenize/
                    // echo request, but it has more than one prompt to count.
                    if plan.zero_budget() && plan.prompts.len() > 1 {
                        let plan = completion_plan.take().expect("checked above");
                        return serving.run_completion_zero_group(conn, plan, enqueued_at);
                    }
                    // Every other multi-choice request runs real lanes. A
                    // one-prompt, n == 1 request keeps the single staging path
                    // and its pre-existing response shape.
                    if plan.multi_choice_generation() {
                        let plan = completion_plan.take().expect("checked above");
                        return serving.run_completion_group(conn, plan);
                    }
                }
                let input_path = ollama_plan
                    .as_ref()
                    .map_or(path.as_str(), |plan| plan.chat_input_path());
                let t_input = std::time::Instant::now();
                let (input, responses_plan) = if responses_route {
                    match responses_input(serving, &tokenizer, &req, &stamp) {
                        Ok((_, input, plan)) => (input, Some(plan)),
                        Err(error) => {
                            prof.add("tokenize_template", t_input.elapsed().as_micros() as u64);
                            reply_protocol_error(
                                conn,
                                &mut serving.metrics,
                                WireProtocol::Responses,
                                error.status,
                                status_line(error.status),
                                &error.message,
                                error.code,
                            );
                            return Ok(());
                        }
                    }
                } else {
                    match chat_input(serving, &tokenizer, &req, input_path) {
                        Ok(input) => (input, None),
                        Err(error) => {
                            prof.add("tokenize_template", t_input.elapsed().as_micros() as u64);
                            crate::serve_log::log_request_rejected(format_args!("{error:#}"));
                            reject_generation_input(conn, &mut serving.metrics, protocol, &error);
                            return Ok(());
                        }
                    }
                };
                prof.add("tokenize_template", t_input.elapsed().as_micros() as u64);
                let ChatInput {
                    ids,
                    budget,
                    eos,
                    token_stops,
                    sampling,
                    logprobs: chat_logprobs,
                    mut grammar,
                    tool,
                    native,
                    reasoning_expected,
                    session_boundary,
                    images,
                    audio,
                    media,
                    streaming,
                    include_usage,
                    test,
                } = input;
                // `/v1/completions` validated its legacy integer control before
                // the canonical chat body was built; that body deliberately has
                // no logprob key, so the validated plan is injected here.
                let logprobs = completion_plan
                    .as_ref()
                    .and_then(|plan| plan.logprobs.clone())
                    .or(chat_logprobs);
                let ollama_mode = ollama_plan.is_some();
                let ollama_started = ollama_mode.then_some(t_input);
                // `max_tokens: 0` is tokenization plus echo, never a decode. It
                // still answers the completion shape, including `n` choices and a
                // stream ending in `[DONE]`, but no page or device work happens.
                if let Some(plan) = completion_plan.as_ref() {
                    if plan.zero_budget() {
                        if streaming {
                            if conn.begin_sse().is_err() {
                                note_offline_completion(&mut serving.metrics, &plan.id, 0);
                                return Ok(());
                            }
                            if write_zero_completion_stream(
                                &mut conn.stream,
                                plan,
                                &serving.model_id,
                                ids.len() as u64,
                            )
                            .is_err()
                            {
                                note_offline_completion(&mut serving.metrics, &plan.id, 0);
                                return Ok(());
                            }
                            record_answer(&mut serving.metrics, ids.len(), 0, 0, 0);
                        } else {
                            let body =
                                completion_zero_reply(plan, &serving.model_id, ids.len() as u64);
                            record_answer(&mut serving.metrics, ids.len(), 0, 0, 0);
                            conn.reply("200 OK", &body.to_string());
                        }
                        // A zero-budget answer is still an answered request:
                        // one line and one histogram set, with a zero prefill
                        // and decode span (no token was published).
                        let record = request_record(
                            serving.rank,
                            &plan.id,
                            ids.len(),
                            0,
                            0,
                            &LaneTiming::default(),
                            t_input,
                            &RequestTiming {
                                enqueued_at,
                                ..RequestTiming::default()
                            },
                            "length",
                        );
                        finish_request(&mut serving.metrics, &record);
                        return Ok(());
                    }
                }
                // Check before an SSE header goes out: once streaming starts there
                // is no status line left to replace with a useful refusal.
                if responses_plan.is_some() {
                    if let Some(message) = responses_image_error(serving, &images) {
                        crate::serve_log::log_request_rejected(message.as_str());
                        reply_protocol_error(
                            conn,
                            &mut serving.metrics,
                            WireProtocol::Responses,
                            400,
                            "400 Bad Request",
                            &message,
                            None,
                        );
                        return Ok(());
                    }
                } else {
                    if reject_images_without_contract(
                        conn,
                        &mut serving.metrics,
                        serving.contract,
                        &images,
                    ) {
                        return Ok(());
                    }
                    if reject_unservable_images(
                        conn,
                        &mut serving.metrics,
                        &images,
                        VisionLimits::of(&serving.contracts),
                        |patches| {
                            crate::contract_stage::vision_coverage(
                                &serving.contracts,
                                patches,
                                images.len() > 1,
                            )
                        },
                    ) {
                        return Ok(());
                    }
                }
                // A request that needs more cache pages than this boot mapped is
                // refused here, before an SSE header: after that there is no status
                // line left, and the wait would end in a close with no reason.
                if serving.contract {
                    // The declared window is the model contract; the page bound is
                    // this boot's cache. Both are request errors, checked before an
                    // SSE header so the client gets a status line. Template-replay
                    // servers (`--contract` off) keep their page-bound behaviour and
                    // are not claimed to enforce the declared window.
                    if let Some(e) = context_refusal(
                        ids.len(),
                        budget,
                        serving.context_limit_tokens(),
                        serving.page_tokens as u32,
                        serving.backed_pages(),
                        0,
                    ) {
                        if responses_plan.is_some() {
                            reply_protocol_error(
                                conn,
                                &mut serving.metrics,
                                WireProtocol::Responses,
                                400,
                                "400 Bad Request",
                                &e.to_string(),
                                Some("context_length_exceeded"),
                            );
                        } else if protocol != WireProtocol::Chat {
                            reply_protocol_error(
                                conn,
                                &mut serving.metrics,
                                protocol,
                                400,
                                "400 Bad Request",
                                &e.to_string(),
                                Some("context_length_exceeded"),
                            );
                        } else {
                            reject_request(
                                conn,
                                &mut serving.metrics,
                                "400 Bad Request",
                                &e.to_string(),
                                "context_limit",
                            );
                        }
                        return Ok(());
                    }
                }
                let cached = serving.cache.map(|(_, c, _, _)| c).unwrap_or(0);
                let t = std::time::Instant::now();
                if serving.contract {
                    // Lease the request's whole page window before an SSE header or
                    // any device work. A pool refusal is a pre-decode 503 naming the
                    // shortfall; the lease lives until this request's run returns
                    // (or is dropped on every early exit).
                    let ownership = cache_ownership(!images.is_empty(), audio.is_some());
                    // A legal media page window is the legacy page-0 prefill; a
                    // pooled media request writes its own lease, which is
                    // disjoint from every cached entry, so there is nothing to
                    // invalidate.
                    if ownership == CacheOwnership::MediaPages && serving.kv_pool.is_none() {
                        // The media prefill owns its own page window from base 0.
                        // Only entries whose stored bytes or state pages that
                        // window overwrites are invalidated; a live restore that
                        // conflicts is refused before an SSE header or device work.
                        let media_window =
                            page_count_for(serving.page_tokens, ids.len(), budget.max(1) as u32);
                        let mut released = Vec::new();
                        match invalidate_prefix_cache_for_media_releasing(
                            &mut serving.cached,
                            0,
                            media_window,
                            &mut released,
                        ) {
                            Ok(invalidated) => {
                                serving.clear_released_entries(released);
                                if invalidated > 0 {
                                    serving.prefix_hook.invalidated(invalidated as u64);
                                }
                            }
                            Err(_) => {
                                reply_capacity_error(
                                    conn,
                                    &mut serving.metrics,
                                    protocol,
                                    "the requested KV pages are still in use; retry after active requests finish",
                                    "page_lease_busy",
                                );
                                return Ok(());
                            }
                        }
                    }
                    // One real decision for this request: PX3 policy over the
                    // route/facts, then (only if eligible) the PX1 key lookup.
                    // A media row is `refused(image_identity)` by the policy and
                    // can never restore or store; it still gets a fresh ticket so
                    // its completed prefill is counted truthfully.
                    let admission = match serving.prefix_admit_single(
                        PrefixRoute::from_wire(path.split('?').next().unwrap_or(&path)),
                        &ids,
                        budget.max(1) as u32,
                        streaming,
                        reasoning_expected,
                        &images,
                        audio.is_some(),
                        PrefixOwnership::Single,
                        // A single request has no wave admission plan. Under a
                        // world every rank would otherwise restore whatever its
                        // own cache holds and start a different ladder. Force
                        // the miss path: a fresh page window and a full
                        // prefill, identical on every rank, until the request
                        // is planned.
                        !serving.world,
                        test,
                    ) {
                        Ok(admission) => admission,
                        Err(PrefixNoRow) => {
                            reply_capacity_error(
                                conn,
                                &mut serving.metrics,
                                protocol,
                                "no snapshot row is currently available; retry after active requests finish",
                                "snapshot_capacity",
                            );
                            return Ok(());
                        }
                    };
                    let mut resume = admission.resume;
                    let prefix_ticket = admission.ticket;
                    let prefix_view = admission.view;
                    let checkpoint_arm = admission.checkpoint_arm;
                    // Lease after the cache decision: a hit needs only its
                    // suffix (the entry owns the prefix ids), a miss its whole
                    // window. A refusal here releases the pin and row first.
                    // The single path's page table is written once before
                    // `run_contract`, and decode there does not restage it, so
                    // the whole window is reserved.
                    let restored = resume.prefix_len / serving.page_tokens.max(1);
                    // The single path reserves the whole window; a pool that
                    // cannot fund it reclaims idle stored prefixes first (LRU
                    // over unpinned entries) before refusing.
                    if serving.kv_pool.is_some() {
                        let full =
                            page_count_for(serving.page_tokens, ids.len(), budget.max(1) as u32)
                                .saturating_sub(restored);
                        if serving
                            .kv_pool
                            .as_ref()
                            .is_some_and(|pool| pool.free_pages() < full)
                        {
                            serving.evict_idle_prefixes_until(full);
                        }
                    }
                    let mut pool_admission = match serving.kv_pool.as_ref() {
                        Some(pool) => match kv_pool_lease_full_request_for(
                            pool,
                            serving.page_tokens,
                            ids.len(),
                            budget.max(1) as u32,
                            restored,
                        ) {
                            Ok(admission) => Some(admission),
                            Err(e) => {
                                serving.prefix_abandon(
                                    prefix_ticket,
                                    resume.prefix_slot,
                                    resume.snapshot_slot,
                                );
                                reject_kv_pool_exhausted(conn, &mut serving.metrics, protocol, &e);
                                return Ok(());
                            }
                        },
                        None => None,
                    };
                    if let Some(admission) = pool_admission.as_mut() {
                        serving.clear_lease_pages(&mut admission.lease);
                    }
                    // Compose a hit's page list before any staging: the entry's
                    // prefix ids followed by the leased suffix.
                    let (pooled_pages_vec, mut pool_lease) = match pool_admission {
                        Some(admission) => match serving.compose_pool_pages(&resume, admission) {
                            Ok((pages, lease)) => (pages, Some(lease)),
                            Err(e) => {
                                serving.prefix_abandon(
                                    prefix_ticket,
                                    resume.prefix_slot,
                                    resume.snapshot_slot,
                                );
                                serve_err!("[  warn  ] restore composition failed: {e:#}");
                                reply_error(
                                    conn,
                                    &mut serving.metrics,
                                    "500 Internal Server Error",
                                    &format!("{e:#}"),
                                    "server_error",
                                    "restore_compose",
                                );
                                return Ok(());
                            }
                        },
                        None => (Vec::new(), None),
                    };
                    let pooled_pages: &[i32] = &pooled_pages_vec;
                    // The single path sees no live lanes. That is the current
                    // ordering, not a lease it checked: during the initial wave
                    // an inline tower runs before `stage_batch`, a media row that
                    // cannot join the batch waits for the same drain
                    // (`non_batchable_inline`), and mid-wave towers are deferred
                    // until `lives` has drained, so no lane is staged beside this
                    // request. If the ordering changes, `lives` must be threaded
                    // into `handle_request`. A pooled request needs
                    // no range check: the allocator already proved the ids disjoint.
                    if serving.kv_pool.is_none() {
                        if let Err(e) = serving.lease_admission(
                            &mut [],
                            &ids,
                            budget.max(1) as u32,
                            &mut resume,
                            serving.backed_pages(),
                        ) {
                            serving.prefix_abandon(
                                prefix_ticket,
                                resume.prefix_slot,
                                resume.snapshot_slot,
                            );
                            crate::serve_log::log_request_rejected(format_args!("{e:#}"));
                            reply_capacity_error(
                                conn,
                                &mut serving.metrics,
                                protocol,
                                "the requested KV pages are still in use; retry after active requests finish",
                                "page_lease_busy",
                            );
                            return Ok(());
                        }
                    }
                    // Acquire the request's feature slot before an SSE header goes
                    // out: once streaming starts there is no status line left to
                    // report `feature_slot_capacity`. One request owns one slot for
                    // all of its images, and the lease spans the whole request -
                    // every vision launch plus prefill, decode and snapshot - and is
                    // released before the reply. The capacity refusal is
                    // defense-in-depth: this handler is the pool's only lease owner,
                    // and acquire/release bracket the same synchronous run.
                    let feature_slot = if images.is_empty() {
                        -1
                    } else {
                        match serving.feature_slots.acquire() {
                            Some(slot) => slot,
                            None => {
                                serving.prefix_abandon(
                                    prefix_ticket,
                                    resume.prefix_slot,
                                    resume.snapshot_slot,
                                );
                                reply_capacity_error(
                                    conn,
                                    &mut serving.metrics,
                                    protocol,
                                    "no vision feature slot is available; retry after active image requests finish",
                                    "feature_slot_capacity",
                                );
                                return Ok(());
                            }
                        }
                    };
                    // MTP selects the speculative runner below only when the
                    // measured one-lane policy says the speculative arm wins.
                    // The single path is one lane by definition; the first
                    // request is served dense and calibrates the dense sample,
                    // the next is served speculatively so its own rounds
                    // measure the speculative arm, and later requests take the
                    // measured decision (re-sampling the losing arm every
                    // `EMBER_MTP_PROBE_REQUESTS` requests by serving that
                    // whole request on it).
                    // `ember_test.mtp: false` removes the request from the arm
                    // decision entirely: it runs the dense ladder the boot
                    // already has, so it takes no probe and leaves no
                    // calibration sample (`run_contract`'s dense observation is
                    // suppressed for it).
                    let mtp_eligible = serving.mtp_request_eligible(images.len(), test);
                    let (mtp_arm, mtp_arm_reason) = if mtp_eligible {
                        serving.mtp_speculation_arm(1, 0)
                    } else {
                        (
                            crate::mtp_serve::SpecArm::Dense,
                            crate::mtp_serve::ArmReason::NotEligible,
                        )
                    };
                    let mtp_served =
                        mtp_eligible && mtp_arm == crate::mtp_serve::SpecArm::Speculative;
                    // The hit's destination row is settled here because the
                    // one-lane arm was chosen after its admission: a row staged
                    // by the other arm keeps its checkpoint and this request
                    // takes a fresh row (`settle_hit_destination_row`).
                    serving.settle_hit_destination_row(
                        &mut resume,
                        checkpoint_arm,
                        StateArm::staged(mtp_served),
                        &ids,
                        budget.max(1) as u32,
                    );
                    if serving.mtp_catalog.is_some() && crate::serve_log::trace_arms_enabled() {
                        serve_out!(
                            "[mtp] arm slot=0 cohort=1 arm={} reason={}",
                            if mtp_served { "speculative" } else { "dense" },
                            mtp_arm_reason.as_str()
                        );
                    }
                    // Stage the dense prefill ladder before committing the
                    // stream header: `ContextStage`, the page window and every
                    // graph-plan refusal are request errors, so a streaming
                    // client gets the typed status instead of a 200 and a
                    // terminal error frame. The frame is handed to
                    // `run_contract`, never staged twice.
                    let mut staged_contract = None;
                    #[cfg(test)]
                    let scripted = serving.scripted.is_some();
                    #[cfg(not(test))]
                    let scripted = false;
                    // A replay normally skips staging because its scripted
                    // ladder replaces the device launches. A test that checks
                    // the rung selection stages the real plan and still lets
                    // the scripted run stand in for the launches.
                    #[cfg(test)]
                    let stage_scripted = serving
                        .scripted
                        .as_ref()
                        .is_some_and(|script| script.stage_prefill);
                    #[cfg(not(test))]
                    let stage_scripted = false;
                    if (!scripted || stage_scripted)
                        && !mtp_served
                        && !grammar.as_ref().is_some_and(|lane| lane.complete)
                    {
                        match serving.stage_contract_prefill(
                            &ids,
                            budget,
                            &sampling,
                            &images,
                            audio.as_ref(),
                            feature_slot,
                            &resume,
                            pooled_pages,
                            &mut prof,
                            session_boundary,
                            test,
                        ) {
                            Ok(staged) => staged_contract = Some(staged),
                            Err(e) => {
                                if feature_slot >= 0 {
                                    let _ = serving.feature_slots.release(feature_slot);
                                }
                                serving.prefix_abandon(
                                    prefix_ticket,
                                    resume.prefix_slot,
                                    resume.snapshot_slot,
                                );
                                return Err(e);
                            }
                        }
                    }
                    // A client that hangs up must not take the server with it: a
                    // failed header or delta write stops the stream for this
                    // request and nothing more.
                    let mut gone = false;
                    if streaming && begin_stream(conn, ollama_mode).is_err() {
                        if feature_slot >= 0 {
                            let _ = serving.feature_slots.release(feature_slot);
                        }
                        serving.prefix_abandon(
                            prefix_ticket,
                            resume.prefix_slot,
                            resume.snapshot_slot,
                        );
                        note_offline_completion(&mut serving.metrics, "", 0);
                        return Ok(());
                    }
                    let mut responses_stream = responses_plan
                        .as_ref()
                        .map(|plan| plan.stream(&serving.model_id));
                    if let Some(state) = responses_stream.as_mut() {
                        if streaming && !gone {
                            for frame in state.start() {
                                if write_sse_frame(&mut conn.stream, &frame).is_err() {
                                    if feature_slot >= 0 {
                                        let _ = serving.feature_slots.release(feature_slot);
                                    }
                                    serving.prefix_abandon(
                                        prefix_ticket,
                                        resume.prefix_slot,
                                        resume.snapshot_slot,
                                    );
                                    note_offline_completion(&mut serving.metrics, "", 0);
                                    return Ok(());
                                }
                            }
                        }
                    }
                    let mut messages_stream = messages_plan.as_ref().map(|plan| {
                        protocols::MessagesStream::new(
                            plan.id.clone(),
                            serving.model_id.clone(),
                            ids.len() as u64,
                            resume.prefix_len as u64,
                        )
                    });
                    // A static-slice restore is the one admission that can be
                    // refused and re-planned as a full prefill (a pooled boot
                    // ends instead), and `message_start` cannot be retracted.
                    // Defer that start to the first delta/finish: the run writes
                    // the shared count to 0 if it refuses the hit. A miss cannot
                    // be refused, and a pooled restore's count is moot because a
                    // refusal ends the request, so both keep the early frame.
                    let defer_messages_start = serving.kv_pool.is_none() && resume.prefix_len > 0;
                    let messages_cached = messages_stream
                        .as_ref()
                        .map(protocols::MessagesStream::cached_tokens_handle);
                    if let Some(state) = messages_stream.as_mut() {
                        if streaming && !gone && !defer_messages_start {
                            for frame in state.start() {
                                if write_sse_frame(&mut conn.stream, &frame).is_err() {
                                    if feature_slot >= 0 {
                                        let _ = serving.feature_slots.release(feature_slot);
                                    }
                                    serving.prefix_abandon(
                                        prefix_ticket,
                                        resume.prefix_slot,
                                        resume.snapshot_slot,
                                    );
                                    note_offline_completion(&mut serving.metrics, "", 0);
                                    return Ok(());
                                }
                            }
                        }
                    }
                    let mut sent = 0usize;
                    let mut reasoning_sent = 0usize;
                    let mut timing = LaneTiming::default();
                    let chunk = if let Some(plan) = completion_plan.as_ref() {
                        ChunkMeta {
                            id: plan.id.clone(),
                            model: serving.model_id.clone(),
                            created: plan.created,
                        }
                    } else {
                        ChunkMeta::stamped(&serving.model_id, &stamp)
                    };
                    // The single-request path owns the same incremental native
                    // parser as a batch lane. Without this, `handle()` would
                    // publish the raw `<tool_call>` bytes as content and then
                    // repeat the call in one terminal blob.
                    let native_present = native.is_some();
                    let native_saw_tool = std::cell::Cell::new(false);
                    let mut single_native_saw_tool = false;
                    let mut native_stream =
                        native.map(|config| NativeStream::new(config, chunk.id.as_str()));
                    let mut role_sent = false;
                    let mut offline_tokens = 0usize;
                    let responses_streamed = responses_stream.is_some();
                    let messages_streamed = messages_stream.is_some();
                    let mut ollama_stream = ollama_plan.as_ref().map(|plan| OllamaStreamState {
                        plan,
                        sent: 0,
                        reasoning: plan.route == protocols::OllamaGenerationRoute::Chat
                            && reasoning_expected,
                    });
                    let ollama_streamed = ollama_stream.is_some();
                    let mut ollama_first_token: Option<std::time::Instant> = None;
                    let prompt_len = ids.len();
                    let stops = if ollama_plan.is_some() {
                        ollama_cut_stops(&req)
                    } else {
                        stop_strings(&req)
                    };
                    // A streamed echo is the prompt text before the generated
                    // suffix, exactly as the buffered reply concatenates them.
                    if streaming
                        && !gone
                        && completion_plan
                            .as_ref()
                            .is_some_and(|plan| plan.request.echo)
                    {
                        let plan = completion_plan.as_ref().expect("checked above");
                        if write_completions_delta(
                            &mut conn.stream,
                            &chunk,
                            0,
                            &plan.prompt_text,
                            plan.request.include_usage,
                            (plan.request.include_usage && plan.request.continuous_usage_stats)
                                .then(|| protocols::completions_usage(prompt_len as u64, 0, 0, 0))
                                .as_ref(),
                        )
                        .is_err()
                        {
                            if feature_slot >= 0 {
                                let _ = serving.feature_slots.release(feature_slot);
                            }
                            serving.prefix_abandon(
                                prefix_ticket,
                                resume.prefix_slot,
                                resume.snapshot_slot,
                            );
                            note_offline_completion(&mut serving.metrics, &plan.id, 0);
                            return Ok(());
                        }
                    }
                    // The committed 200 produces no bytes until the first
                    // token: a cold long-prompt prefill is tens of seconds, and
                    // an idle client, proxy or header timeout must not see
                    // silence. Keep the stream alive until the answer starts;
                    // `pause` runs before the first data frame, so the timer
                    // and the publisher never write at the same time.
                    let keepalive = if streaming && !gone {
                        match conn.stream.try_clone() {
                            Ok(socket) => StreamKeepAlive::spawn(
                                socket,
                                serving.sse_keepalive,
                                if ollama_mode {
                                    NDJSON_KEEPALIVE_FRAME
                                } else {
                                    SSE_KEEPALIVE_FRAME
                                },
                            ),
                            Err(_) => StreamKeepAlive::disabled(),
                        }
                    } else {
                        StreamKeepAlive::disabled()
                    };
                    // A stop may straddle publication boundaries: the sink holds
                    // a trailing suffix that could still become a host stop until
                    // the next publication completes it (cut) or the request
                    // finalises (flush). A complete stop, including `""`, cuts
                    // immediately.
                    let stop_final = std::cell::Cell::new(None);
                    let mut log_stream = StreamLogprobs::default();
                    let mut logprob_answer_started = !reasoning_expected;
                    let mut responses_sent = 0usize;
                    let mut messages_sent = 0usize;
                    let mut visible = IncrementalVisibleText::default();
                    // Byte offset of the next completions entry in the generated
                    // text. Chat uses the entry list directly; this running value
                    // is what makes legacy `text_offset` absolute across chunks.
                    let mut legacy_offset = 0usize;
                    let mut sink = |ids: &[u32], entries: &[TokenLogprob]| -> Result<()> {
                        // The first token ends the pre-token keep-alive window.
                        keepalive.pause();
                        if ollama_streamed && ollama_first_token.is_none() {
                            ollama_first_token = Some(std::time::Instant::now());
                        }
                        // The request's own clock runs whether or not a client
                        // is still reading: a buffered answer pays the same
                        // prefill and decode, and a lane whose client left
                        // completes offline. Only the wire writes below need a
                        // reading client.
                        timing.note(ids.len(), std::time::Instant::now());
                        if !streaming || gone {
                            return Ok(());
                        }
                        offline_tokens = ids.len();
                        if tool {
                            // A legacy JSON-grammar tool call is published once
                            // by the tail; its JSON must never appear as a
                            // content delta. The helper repeats this gate so a
                            // unit test can exercise it without a Serving.
                            return Ok(());
                        }
                        if stream_single_request_native(
                            &mut conn.stream,
                            &req,
                            ids,
                            tool,
                            &mut native_stream,
                            reasoning_expected,
                            &mut role_sent,
                            &chunk,
                            &tokenizer,
                            stop_final.get().is_some(),
                            &mut single_native_saw_tool,
                        )? {
                            // Native Qwen/GLM/DSML output is never content: the
                            // parser owns role/reasoning/tool frames and
                            // publish-as-decidable argument fragments, exactly
                            // as the batch lane does.
                            native_saw_tool.set(single_native_saw_tool);
                            return Ok(());
                        }
                        if let Some(state) = ollama_stream.as_mut() {
                            let delta = responses_stream_delta(
                                &tokenizer,
                                ids,
                                &stops,
                                state.reasoning,
                                stop_final.get().is_some(),
                                &mut state.sent,
                            )?;
                            if delta.is_empty() {
                                return Ok(());
                            }
                            stream_ollama_chunk(&mut conn.stream, state.plan, &delta)?;
                            return Ok(());
                        }
                        if logprobs.is_none() {
                            let mut publish = SingleRequestNonLogprobSink {
                                stream: &mut conn.stream,
                                tokenizer: &tokenizer,
                                chunk: &chunk,
                                stops: &stops,
                                stop_final: &stop_final,
                                visible: &mut visible,
                                sent: &mut sent,
                                role_sent: &mut role_sent,
                                reasoning_sent: &mut reasoning_sent,
                                reasoning_expected,
                                responses_stream: responses_stream.as_mut(),
                                messages_stream: messages_stream.as_mut(),
                                completion_plan: completion_plan.as_ref(),
                                responses_sent: &mut responses_sent,
                                messages_sent: &mut messages_sent,
                                prompt_len,
                            };
                            return publish.publish(ids);
                        }
                        let mut text = visible_stream_text(
                            &mut visible,
                            &tokenizer,
                            ids,
                            true,
                            responses_stream.is_some(),
                            stop_final.get().is_some(),
                        )?;
                        let (mut content_start, marker_seen) =
                            answer_content_state(&tokenizer, ids)?;
                        if logprobs.is_some() && reasoning_expected && !marker_seen {
                            // No reasoning close marker yet: accumulate entries and
                            // send no text. At finish without a marker all of it is
                            // answer content.
                            log_stream.offer(&tokenizer, ids, entries, 0, None)?;
                            return Ok(());
                        }
                        if logprobs.is_some() && reasoning_expected && !logprob_answer_started {
                            log_stream.discard_before_answer();
                            logprob_answer_started = true;
                            sent = content_start;
                        }
                        if !reasoning_expected && !marker_seen {
                            content_start = 0;
                        }
                        if logprobs.is_some() && marker_seen && content_start > sent {
                            sent = content_start;
                        }
                        let stop_char = if logprobs.is_some() {
                            let answer = text.get(content_start..).unwrap_or("");
                            cut_at_stop(&stops, answer).map(|cut| content_start + cut.len())
                        } else {
                            None
                        };
                        if logprobs.is_some() {
                            log_stream.offer(&tokenizer, ids, entries, content_start, stop_char)?;
                        }
                        // A logprob stream cuts in the answer only. The
                        // non-logprob branches project and publish through
                        // `SingleRequestNonLogprobSink` above, so a complete
                        // stop (including `""`) is cut before the holdback and
                        // an incomplete prefix waits for the final flush.
                        if let Some(cut) = stop_char {
                            text.to_mut().truncate(cut);
                        }
                        let delta = if responses_stream.is_some() {
                            responses_stream_delta(
                                &tokenizer,
                                ids,
                                &stops,
                                reasoning_expected,
                                stop_final.get().is_some(),
                                &mut responses_sent,
                            )?
                        } else if messages_stream.is_some() {
                            responses_stream_delta(
                                &tokenizer,
                                ids,
                                &stops,
                                reasoning_expected,
                                stop_final.get().is_some(),
                                &mut messages_sent,
                            )?
                        } else {
                            let delta = text.get(sent..).unwrap_or("").to_string();
                            sent = text.len();
                            delta
                        };
                        let entries_for_delta = if logprobs.is_some() && !delta.is_empty() {
                            log_stream.take_for_delta(true)
                        } else {
                            Vec::new()
                        };
                        let value = if let Some(plan) = completion_plan.as_ref() {
                            if entries_for_delta.is_empty() {
                                None
                            } else if let Some(request) = plan.logprobs.as_ref() {
                                let (value, used) = crate::logprobs_serve::legacy_logprobs_value(
                                    &entries_for_delta,
                                    legacy_offset,
                                    request.response_options(),
                                    &|id| tokenizer.token_bytes(id),
                                )?;
                                legacy_offset += used;
                                Some(value)
                            } else {
                                None
                            }
                        } else if !entries_for_delta.is_empty() {
                            match logprobs.as_ref() {
                                Some(request) => Some(projected_logprobs_value(
                                    &entries_for_delta,
                                    request,
                                    &tokenizer,
                                )?),
                                None => None,
                            }
                        } else {
                            None
                        };
                        if delta.is_empty() && value.is_none() {
                            return Ok(());
                        }
                        let value = match (logprobs.as_ref(), value) {
                            (Some(_), Some(value)) => Some(value),
                            (Some(_), None) if !delta.is_empty() && text.len() > content_start => {
                                return Err(LogprobHttpError::invalid_output(
                                    "an answer-content SSE delta has no matching published \
                                     logprob entry",
                                )
                                .into());
                            }
                            (Some(_), None) => {
                                if completion_plan.is_some() {
                                    None
                                } else {
                                    Some(serde_json::json!({"content": []}))
                                }
                            }
                            _ => None,
                        };
                        if let Some(state) = responses_stream.as_mut() {
                            for frame in state.delta(&delta) {
                                if write_sse_frame(&mut conn.stream, &frame).is_err() {
                                    return Err(client_gone());
                                }
                            }
                        } else if let Some(state) = messages_stream.as_mut() {
                            for frame in state.delta(&delta) {
                                if write_sse_frame(&mut conn.stream, &frame).is_err() {
                                    return Err(client_gone());
                                }
                            }
                        } else if let Some(plan) = completion_plan.as_ref() {
                            if write_completions_delta_with_logprobs(
                                &mut conn.stream,
                                &chunk,
                                0,
                                &delta,
                                value.as_ref(),
                                plan.request.include_usage,
                                (plan.request.include_usage && plan.request.continuous_usage_stats)
                                    .then(|| {
                                        protocols::completions_usage(
                                            prompt_len as u64,
                                            ids.len() as u64,
                                            0,
                                            0,
                                        )
                                    })
                                    .as_ref(),
                            )
                            .is_err()
                            {
                                return Err(client_gone());
                            }
                        } else if write_sse_delta(
                            &mut conn.stream,
                            &delta,
                            &chunk,
                            !role_sent,
                            value,
                        )
                        .is_err()
                        {
                            return Err(client_gone());
                        }
                        role_sent = true;
                        Ok(())
                    };
                    // The single path has no staged rung boundary to borrow a
                    // prefill clock from: its generation call runs the whole
                    // ladder. Time it from here to the first published token.
                    let generation_began = std::time::Instant::now();
                    let run = if mtp_served {
                        serving
                            .run_mtp(
                                &ids,
                                budget,
                                eos,
                                &sampling,
                                resume,
                                pooled_pages,
                                session_boundary,
                                !stops.is_empty(),
                                test,
                                |ids: &[u32]| sink(ids, &[]),
                                &mut prof,
                            )
                            .map(
                                |(out, stopped, generated, cache_boundary, effective, refused)| {
                                    ContractRun {
                                        out,
                                        stopped,
                                        logprob_entries: Vec::new(),
                                        generated,
                                        cache_boundary,
                                        forced_steps: Vec::new(),
                                        // A refused restore re-planned the MTP
                                        // ladder as a full prefill; every
                                        // consumer must report and finalize the
                                        // replacement, never the admitted hit.
                                        resume: effective,
                                        hit_refused: refused,
                                    }
                                },
                            )
                    } else {
                        serving.run_contract(
                            &ids,
                            budget,
                            eos,
                            &token_stops,
                            &sampling,
                            &images,
                            audio.as_ref(),
                            resume,
                            logprobs.as_ref(),
                            completion_plan
                                .as_ref()
                                .and_then(|plan| plan.forced.as_ref()),
                            grammar.as_mut(),
                            staged_contract,
                            &mut sink,
                            messages_cached.as_deref(),
                            session_boundary,
                            test,
                            &mut prof,
                        )
                    };
                    // The prefill is over (or failed): no keep-alive may follow
                    // the first data frame or a terminal error frame.
                    keepalive.pause();
                    if feature_slot >= 0 && !serving.feature_slots.release(feature_slot) {
                        serve_err!(
                            "[  warn  ] released an unowned vision feature slot {feature_slot}"
                        );
                    }
                    // Every exit below releases both leases: a pinned source
                    // entry and a reserved row outlive this request otherwise.
                    let ContractRun {
                        out,
                        stopped: stopped_by_id,
                        logprob_entries,
                        generated,
                        cache_boundary,
                        forced_steps,
                        resume: effective,
                        hit_refused,
                    } = match run {
                        Ok(done) => done,
                        Err(e) => {
                            serving.prefix_abandon(
                                prefix_ticket,
                                resume.prefix_slot,
                                resume.snapshot_slot,
                            );
                            if e.downcast_ref::<ClientGone>().is_some() {
                                note_offline_completion(
                                    &mut serving.metrics,
                                    &chunk.id,
                                    offline_tokens,
                                );
                                return Ok(());
                            }
                            if streaming && !gone {
                                if ollama_streamed {
                                    write_ollama_failure(conn, &e, serving.context_dead);
                                }
                                if let Some(state) = responses_stream.as_mut() {
                                    let _ = write_responses_failure(state, conn, &e);
                                }
                                if messages_stream.is_some() {
                                    let _ = write_messages_failure_after_start(
                                        conn,
                                        messages_stream.as_mut(),
                                        &e,
                                    );
                                }
                                if completion_plan.is_some() {
                                    let _ =
                                        write_completions_failure(conn, &e, serving.context_dead);
                                }
                                if native_stream.is_some() {
                                    let _ =
                                        write_chat_stream_failure(conn, &e, serving.context_dead);
                                }
                            }
                            return Err(e);
                        }
                    };
                    // A refused restore hit ran as a full prefill: every later
                    // use - usage (`cached`), the finalizer, the prefix counters -
                    // must see the resume the request actually executed, or a
                    // 120-token hit that re-prefilled its whole prompt reports
                    // 120 cached tokens.
                    resume = effective;
                    // The run completed this request's prefill, so publish its
                    // prompt-boundary checkpoint now, before any tail can end
                    // the request without one. Everything below (the final
                    // flush, the incomplete-native-call terminal, the logprob
                    // and reply builders) runs after the same prefill. A run
                    // that returns `Err` keeps its abandon arm: it carries no
                    // accepted boundary, whether it failed before or after the
                    // prefill.
                    let page_count =
                        page_count_for(serving.page_tokens, ids.len(), budget.max(1) as u32);
                    serving.publish_request_prefix(
                        prefix_ticket,
                        &resume,
                        &ids,
                        cache_boundary,
                        session_boundary,
                        &images,
                        audio.is_some(),
                        &pooled_pages_vec,
                        pool_lease.as_mut(),
                        page_count,
                        reasoning_expected,
                        StateArm::staged(mtp_served),
                        hit_refused,
                        test,
                    );
                    // The store took the prefix pages; the answer tail's pages
                    // are not read again, so return them before the tail.
                    if let Some(lease) = pool_lease.take() {
                        serving.release_leased_pages(lease);
                    }
                    // Finalise the transform: MTP flushes a held stop prefix and
                    // a Responses stream releases answer text the reasoning gate
                    // or a stop prefix withheld, so SSE ends where the buffered
                    // reply does. A plain chat/completions stream makes the same
                    // final call so an incomplete UTF-8 tail's replacement is
                    // released; with nothing held it sends no frame.
                    if let Some(flush) = final_flush(
                        streaming,
                        mtp_served,
                        responses_streamed,
                        messages_streamed,
                        ollama_streamed,
                        native_present,
                        logprobs.is_none(),
                        tool,
                    ) {
                        stop_final.set(Some(flush));
                        if let Err(e) = sink(&out, &[]) {
                            if e.downcast_ref::<ClientGone>().is_some() {
                                note_offline_completion(
                                    &mut serving.metrics,
                                    &chunk.id,
                                    offline_tokens,
                                );
                                return Ok(());
                            }
                            if !gone {
                                if ollama_streamed {
                                    write_ollama_failure(conn, &e, serving.context_dead);
                                }
                                if let Some(state) = responses_stream.as_mut() {
                                    let _ = write_responses_failure(state, conn, &e);
                                }
                                if messages_stream.is_some() {
                                    let _ = write_messages_failure_after_start(
                                        conn,
                                        messages_stream.as_mut(),
                                        &e,
                                    );
                                }
                                if completion_plan.is_some() {
                                    let _ =
                                        write_completions_failure(conn, &e, serving.context_dead);
                                }
                                if native_stream.is_some() {
                                    let _ =
                                        write_chat_stream_failure(conn, &e, serving.context_dead);
                                }
                            }
                            return Err(e);
                        }
                    }
                    // An emitted native call that a stop/EOS closed mid-frame
                    // must fail this request the same way a batch lane does,
                    // with the typed terminal error and no success finish. A
                    // token cap is not a failure: the body keeps the partial
                    // call the stream published and the tail reports `length`.
                    // Its checkpoint is already published above: the prefill
                    // completed, so the cut tail does not own it.
                    if streaming
                        && native_stop_inside_emitted_call(
                            native_stream.as_ref(),
                            stopped_by_id,
                            &tokenizer,
                            &out,
                            &req,
                        )
                    {
                        let e = anyhow::Error::new(NativeStreamFailure(
                            "incomplete emitted tool call".to_owned(),
                        ));
                        if streaming && !gone {
                            let _ = write_chat_stream_failure(conn, &e, serving.context_dead);
                        }
                        return Err(e);
                    }
                    if logprobs.is_some() && logprob_entries.len() != out.len() {
                        let e = anyhow::Error::from(LogprobHttpError::invalid_output(
                            "the published token stream and its logprob transcript differ",
                        ));
                        if streaming && !gone {
                            if let Some(state) = responses_stream.as_mut() {
                                let _ = write_responses_failure(state, conn, &e);
                            }
                            if messages_stream.is_some() {
                                let _ = write_messages_failure_after_start(
                                    conn,
                                    messages_stream.as_mut(),
                                    &e,
                                );
                            }
                        }
                        return Err(e);
                    }
                    if logprobs.is_some() && logprob_flush_enabled(streaming, gone) {
                        let flushed = if completion_plan.is_some() {
                            flush_completion_logprob_stream(
                                conn,
                                &tokenizer,
                                &out,
                                &logprob_entries,
                                &mut sent,
                                &mut gone,
                                &chunk,
                                logprobs.as_ref(),
                                &mut log_stream,
                                &stops,
                                &mut legacy_offset,
                            )
                        } else {
                            flush_logprob_stream(
                                &mut conn.stream,
                                &tokenizer,
                                &out,
                                &logprob_entries,
                                &mut sent,
                                &mut role_sent,
                                &mut gone,
                                &chunk,
                                logprobs.as_ref(),
                                &mut log_stream,
                                reasoning_expected,
                                &stops,
                            )
                        };
                        if let Err(e) = flushed {
                            if streaming && !gone {
                                if ollama_streamed {
                                    write_ollama_failure(conn, &e, serving.context_dead);
                                }
                                if let Some(state) = responses_stream.as_mut() {
                                    let _ = write_responses_failure(state, conn, &e);
                                }
                                if messages_stream.is_some() {
                                    let _ = write_messages_failure_after_start(
                                        conn,
                                        messages_stream.as_mut(),
                                        &e,
                                    );
                                }
                            }
                            return Err(e);
                        }
                    }
                    let elapsed = t.elapsed().as_secs_f64();
                    let t_reply = std::time::Instant::now();
                    let ollama_result = if let Some(plan) = ollama_plan.as_ref() {
                        let finished = std::time::Instant::now();
                        let timing = ollama_timing(
                            ollama_started.unwrap_or(finished),
                            ollama_first_token,
                            finished,
                            ids.len(),
                            generated,
                            resume.prefix_len,
                        );
                        let reasoning = plan.route == protocols::OllamaGenerationRoute::Chat
                            && reasoning_expected;
                        let answer = match responses_answer_text(&tokenizer, &out, reasoning) {
                            Ok(answer) => answer,
                            Err(e) => {
                                if streaming && !gone {
                                    write_ollama_failure(conn, &e, serving.context_dead);
                                }
                                return Err(e);
                            }
                        };
                        let (answer, stopped_by_string) = match cut_at_stop(&stops, &answer) {
                            Some(cut) => (cut.to_string(), true),
                            None => (answer, false),
                        };
                        Some(OllamaReply {
                            plan,
                            answer,
                            done_reason: if stopped_by_id || stopped_by_string {
                                "stop"
                            } else {
                                "length"
                            },
                            timing,
                        })
                    } else {
                        None
                    };
                    let responses_result = if let Some(plan) = responses_plan.as_ref() {
                        let usage = responses_usage_for(
                            &tokenizer,
                            &ids,
                            &out,
                            resume.prefix_len as u64,
                            reasoning_expected,
                        );
                        let (answer, incomplete) = match responses_answer(
                            &tokenizer,
                            &req,
                            &out,
                            stopped_by_id,
                            reasoning_expected,
                        ) {
                            Ok(done) => done,
                            Err(e) => {
                                if streaming && !gone {
                                    if let Some(state) = responses_stream.as_mut() {
                                        let _ = write_responses_failure(state, conn, &e);
                                    }
                                }
                                return Err(e);
                            }
                        };
                        let resp =
                            responses_reply(plan, &serving.model_id, &answer, incomplete, &usage);
                        Some((resp, answer, incomplete, usage))
                    } else {
                        None
                    };
                    let mut resp = match responses_result.as_ref() {
                        Some((resp, _, _, _)) => resp.clone(),
                        None => {
                            if let Some(reply) = ollama_result.as_ref() {
                                match reply.plan.route {
                                    protocols::OllamaGenerationRoute::Generate => {
                                        protocols::ollama_generate_response(
                                            &reply.plan.model,
                                            &reply.plan.created_at,
                                            &reply.answer,
                                            reply.done_reason,
                                            &reply.timing,
                                        )
                                    }
                                    protocols::OllamaGenerationRoute::Chat => {
                                        protocols::ollama_chat_response(
                                            &reply.plan.model,
                                            &reply.plan.created_at,
                                            &reply.answer,
                                            reply.done_reason,
                                            &reply.timing,
                                        )
                                    }
                                }
                            } else if let Some(plan) = messages_plan.as_ref() {
                                messages_reply(
                                    plan,
                                    &serving.model_id,
                                    &tokenizer,
                                    &ids,
                                    &out,
                                    resume.prefix_len,
                                    stopped_by_id,
                                )?
                            } else if let Some(plan) = completion_plan.as_ref() {
                                completion_reply_with_logprobs(
                                    plan,
                                    &serving.model_id,
                                    &tokenizer,
                                    &ids,
                                    &out,
                                    &resume,
                                    stopped_by_id,
                                    generated,
                                    &logprob_entries,
                                    &forced_steps,
                                )?
                            } else {
                                match chat_reply(
                                    serving,
                                    &tokenizer,
                                    &req,
                                    &chunk.id,
                                    &stamp,
                                    &ids,
                                    &out,
                                    &resume,
                                    stopped_by_id,
                                    eos,
                                    generated,
                                    logprobs.as_ref(),
                                    &logprob_entries,
                                    elapsed,
                                    &media,
                                ) {
                                    Ok(reply) => reply,
                                    Err(e) => {
                                        // The required/selected tool contract is
                                        // enforced by the reply builder at finish
                                        // time, after content deltas were already
                                        // published. Answer it on this socket with
                                        // the same one typed terminal frame a batch
                                        // lane uses, and never a success tail. The
                                        // checkpoint is already published.
                                        return finish_single_request_chat_stream(
                                            conn,
                                            &mut serving.metrics,
                                            &mut serving.context_dead,
                                            Err(e),
                                            streaming,
                                            gone,
                                            &chunk,
                                            role_sent,
                                            include_usage,
                                            native_saw_tool.get(),
                                        )
                                        .map(|_| ());
                                    }
                                }
                            }
                        }
                    };
                    // The lifecycle ticket was settled from the prefill above;
                    // the reply tail only reports it.
                    trace_completion(&chunk.id, &out);
                    // The acceptance client reads this typed decision from the
                    // chat reply (buffered body or the streaming usage chunk).
                    // Ollama bodies keep their documented field set, so the
                    // extension is not added to them.
                    if ollama_plan.is_none() {
                        if let Some(view) = prefix_view {
                            attach_prefix_decision(&mut resp, view);
                        }
                    }
                    record_answer(
                        &mut serving.metrics,
                        ids.len(),
                        out.len(),
                        resume.prefix_len,
                        usize::from(!images.is_empty()),
                    );
                    record_timing(&mut serving.metrics, &timing, t_input);
                    // The single path publishes the same record the batch
                    // finalizer does, so a one-row dispatch is not a hole in
                    // the log or in the per-request histograms. Its dense steps
                    // hold one lane, so a lane whose dense arm decoded reports
                    // width 1; a speculative (`--mtp`) lane runs no dense step
                    // and reports 0-0.
                    let mut per_request = RequestTiming {
                        enqueued_at,
                        ..RequestTiming::default()
                    };
                    per_request.prefill_us = timing.first.map_or(0, |first| {
                        u64::try_from(
                            first
                                .saturating_duration_since(generation_began)
                                .as_micros(),
                        )
                        .unwrap_or(u64::MAX)
                    });
                    if !mtp_served && out.len() > 1 {
                        per_request.note_width(1);
                    }
                    let record = request_record(
                        serving.rank,
                        &chunk.id,
                        ids.len(),
                        resume.prefix_len,
                        out.len(),
                        &timing,
                        t_input,
                        &per_request,
                        reply_finish(&resp),
                    );
                    finish_request(&mut serving.metrics, &record);
                    if !streaming {
                        conn.reply("200 OK", &resp.to_string());
                    } else if !gone {
                        if let (Some(state), Some((_, answer, incomplete, usage))) =
                            (responses_stream.as_mut(), responses_result.as_ref())
                        {
                            let status = if *incomplete {
                                ResponsesStatus::Incomplete
                            } else {
                                ResponsesStatus::Completed
                            };
                            // The terminal item is the buffered answer, not
                            // whatever the deltas happened to accumulate.
                            state.set_text(answer.clone());
                            for frame in state.finish(status, Some(usage), None) {
                                if write_sse_frame(&mut conn.stream, &frame).is_err() {
                                    break;
                                }
                            }
                        } else if let Some(state) = messages_stream.as_mut() {
                            let plan = messages_plan.as_ref().expect("stream implies plan");
                            let (_, stop_reason, stop_sequence) =
                                messages_answer(&tokenizer, &plan.request, &out, stopped_by_id)?;
                            let usage = protocols::messages_usage(
                                ids.len() as u64,
                                out.len() as u64,
                                resume.prefix_len as u64,
                            );
                            for frame in state.finish(stop_reason, stop_sequence.as_deref(), &usage)
                            {
                                if write_sse_frame(&mut conn.stream, &frame).is_err() {
                                    break;
                                }
                            }
                        } else if let Some(plan) = completion_plan.as_ref() {
                            let finish = resp["choices"][0]["finish_reason"]
                                .as_str()
                                .unwrap_or("length");
                            let usage = resp["usage"].clone();
                            write_completions_tail(
                                &mut conn.stream,
                                &chunk,
                                &[0],
                                finish,
                                &usage,
                                plan.request.include_usage,
                                plan.request.continuous_usage_stats,
                            );
                        } else if let Some(reply) = ollama_result.as_ref() {
                            write_ollama_done(&mut conn.stream, reply);
                        } else {
                            finish_single_request_chat_stream(
                                conn,
                                &mut serving.metrics,
                                &mut serving.context_dead,
                                Ok(resp),
                                streaming,
                                gone,
                                &chunk,
                                role_sent,
                                include_usage,
                                native_saw_tool.get(),
                            )?;
                        }
                    }
                    prof.add("reply_render", t_reply.elapsed().as_micros() as u64);
                    serving.profile_seq += 1;
                    prof.assign(serving.profile_seq);
                    prof.set_counts(ids.len(), out.len());
                    prof.emit();
                    return Ok(());
                }
                let (fr, names, resumed, generation) =
                    serving.frame_for(&ids, budget, &sampling)?;
                let streaming = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
                let mut gone = false;
                if streaming && begin_stream(conn, ollama_mode).is_err() {
                    note_offline_completion(&mut serving.metrics, "", 0);
                    return Ok(());
                }
                let mut responses_stream = responses_plan
                    .as_ref()
                    .map(|plan| plan.stream(&serving.model_id));
                if let Some(state) = responses_stream.as_mut() {
                    if streaming && !gone {
                        for frame in state.start() {
                            if write_sse_frame(&mut conn.stream, &frame).is_err() {
                                note_offline_completion(&mut serving.metrics, "", 0);
                                return Ok(());
                            }
                        }
                    }
                }
                let mut messages_stream = messages_plan.as_ref().map(|plan| {
                    protocols::MessagesStream::new(
                        plan.id.clone(),
                        serving.model_id.clone(),
                        ids.len() as u64,
                        if resumed { cached } else { 0 } as u64,
                    )
                });
                if let Some(state) = messages_stream.as_mut() {
                    if streaming && !gone {
                        for frame in state.start() {
                            if write_sse_frame(&mut conn.stream, &frame).is_err() {
                                note_offline_completion(&mut serving.metrics, "", 0);
                                return Ok(());
                            }
                        }
                    }
                }
                let out: Vec<u32>;
                let stopped_by_id: bool;
                let generated: usize;
                let template_logprobs: Vec<TokenLogprob>;
                let chunk = if let Some(plan) = completion_plan.as_ref() {
                    ChunkMeta {
                        id: plan.id.clone(),
                        model: serving.model_id.clone(),
                        created: plan.created,
                    }
                } else {
                    ChunkMeta::stamped(&serving.model_id, &stamp)
                };
                let mut role_sent = false;
                let mut offline_tokens = 0usize;
                let responses_streamed = responses_stream.is_some();
                let messages_streamed = messages_stream.is_some();
                let mut ollama_stream = ollama_plan.as_ref().map(|plan| OllamaStreamState {
                    plan,
                    sent: 0,
                    reasoning: plan.route == protocols::OllamaGenerationRoute::Chat
                        && reasoning_expected,
                });
                let ollama_streamed = ollama_stream.is_some();
                let mut ollama_first_token: Option<std::time::Instant> = None;
                let prompt_len = ids.len();
                if streaming
                    && !gone
                    && completion_plan
                        .as_ref()
                        .is_some_and(|plan| plan.request.echo)
                {
                    let plan = completion_plan.as_ref().expect("checked above");
                    if write_completions_delta(
                        &mut conn.stream,
                        &chunk,
                        0,
                        &plan.prompt_text,
                        plan.request.include_usage,
                        (plan.request.include_usage && plan.request.continuous_usage_stats)
                            .then(|| protocols::completions_usage(prompt_len as u64, 0, 0, 0))
                            .as_ref(),
                    )
                    .is_err()
                    {
                        note_offline_completion(&mut serving.metrics, &plan.id, 0);
                        return Ok(());
                    }
                }
                let keepalive = if streaming && !gone {
                    match conn.stream.try_clone() {
                        Ok(socket) => StreamKeepAlive::spawn(
                            socket,
                            serving.sse_keepalive,
                            if ollama_mode {
                                NDJSON_KEEPALIVE_FRAME
                            } else {
                                SSE_KEEPALIVE_FRAME
                            },
                        ),
                        Err(_) => StreamKeepAlive::disabled(),
                    }
                } else {
                    StreamKeepAlive::disabled()
                };
                let mut timing = LaneTiming::default();
                // The template ladder has no staged rung boundary: its prefill
                // is the frame run, so the span runs from that call to the
                // first published token.
                let generation_began: Option<std::time::Instant>;
                {
                    // Decode the running prefix and send only the new suffix, so a
                    // multi-byte character split across tokens is never emitted
                    // half-written.
                    let mut sent = 0usize;
                    let mut reasoning_sent = 0usize;
                    let stops = if ollama_plan.is_some() {
                        ollama_cut_stops(&req)
                    } else {
                        stop_strings(&req)
                    };
                    let mut log_stream = StreamLogprobs::default();
                    let mut logprob_answer_started = !reasoning_expected;
                    let mut responses_sent = 0usize;
                    let mut messages_sent = 0usize;
                    let mut visible = IncrementalVisibleText::default();
                    // The template ladder cuts at a complete stop only, so the
                    // finalising pass releases a suffix held as a possible stop
                    // prefix once the turn is over.
                    let stop_final = std::cell::Cell::new(None);
                    let mut sink = |ids: &[u32], entries: &[TokenLogprob]| -> Result<()> {
                        // The first token ends the pre-token keep-alive window.
                        keepalive.pause();
                        if ollama_streamed && ollama_first_token.is_none() {
                            ollama_first_token = Some(std::time::Instant::now());
                        }
                        // The request's own clock runs whether or not a client
                        // is still reading (see the contract sink).
                        timing.note(ids.len(), std::time::Instant::now());
                        if !streaming || gone {
                            return Ok(());
                        }
                        offline_tokens = ids.len();
                        if tool {
                            // A tool call is published once by the tail; its JSON
                            // must never appear as a content delta.
                            return Ok(());
                        }
                        if let Some(state) = ollama_stream.as_mut() {
                            let delta = responses_stream_delta(
                                &tokenizer,
                                ids,
                                &stops,
                                state.reasoning,
                                stop_final.get().is_some(),
                                &mut state.sent,
                            )?;
                            if delta.is_empty() {
                                return Ok(());
                            }
                            stream_ollama_chunk(&mut conn.stream, state.plan, &delta)?;
                            return Ok(());
                        }
                        let mut text = visible_stream_text(
                            &mut visible,
                            &tokenizer,
                            ids,
                            logprobs.is_some(),
                            responses_stream.is_some(),
                            stop_final.get().is_some(),
                        )?;
                        if reasoning_expected
                            && logprobs.is_none()
                            && responses_stream.is_none()
                            && messages_stream.is_none()
                            && completion_plan.is_none()
                        {
                            return publish_chat_reasoning_full(
                                &mut conn.stream,
                                &tokenizer,
                                ids,
                                &text,
                                &chunk,
                                &stops,
                                stop_final.get().is_some(),
                                &mut reasoning_sent,
                                &mut sent,
                                &mut role_sent,
                            );
                        }
                        let (mut content_start, marker_seen) = if logprobs.is_some() {
                            answer_content_state(&tokenizer, ids)?
                        } else {
                            (0, false)
                        };
                        if logprobs.is_some() && reasoning_expected && !marker_seen {
                            // No reasoning close marker yet: accumulate entries and
                            // send no text. At finish without a marker all of it is
                            // answer content.
                            log_stream.offer(&tokenizer, ids, entries, 0, None)?;
                            return Ok(());
                        }
                        if logprobs.is_some() && reasoning_expected && !logprob_answer_started {
                            log_stream.discard_before_answer();
                            logprob_answer_started = true;
                            sent = content_start;
                        }
                        if !reasoning_expected && !marker_seen {
                            content_start = 0;
                        }
                        if logprobs.is_some() && marker_seen && content_start > sent {
                            sent = content_start;
                        }
                        let stop_char = if logprobs.is_some() {
                            let answer = text.get(content_start..).unwrap_or("");
                            cut_at_stop(&stops, answer).map(|cut| content_start + cut.len())
                        } else {
                            None
                        };
                        if logprobs.is_some() {
                            log_stream.offer(&tokenizer, ids, entries, content_start, stop_char)?;
                        }
                        // Same cut as the JSON reply and the contract sink: the
                        // first stop string ends the visible stream. A logprob
                        // stream cuts in the answer only.
                        if logprobs.is_some() {
                            if let Some(cut) = stop_char {
                                text.to_mut().truncate(cut);
                            }
                        } else if let Some(cut) = cut_at_stop(&stops, &text) {
                            text = cut.to_string().into();
                        }
                        let delta = if responses_stream.is_some() {
                            responses_stream_delta(
                                &tokenizer,
                                ids,
                                &stops,
                                reasoning_expected,
                                stop_final.get().is_some(),
                                &mut responses_sent,
                            )?
                        } else if messages_stream.is_some() {
                            responses_stream_delta(
                                &tokenizer,
                                ids,
                                &stops,
                                reasoning_expected,
                                stop_final.get().is_some(),
                                &mut messages_sent,
                            )?
                        } else {
                            let delta = text.get(sent..).unwrap_or("").to_string();
                            sent = text.len();
                            delta
                        };
                        let value = drained_logprobs(
                            logprobs.as_ref(),
                            &mut log_stream,
                            &tokenizer,
                            !delta.is_empty(),
                        )?;
                        if delta.is_empty() && value.is_none() {
                            return Ok(());
                        }
                        let value = match (logprobs.as_ref(), value) {
                            (Some(_), Some(value)) => Some(value),
                            (Some(_), None) if !delta.is_empty() && text.len() > content_start => {
                                return Err(LogprobHttpError::invalid_output(
                                    "an answer-content SSE delta has no matching published \
                                     logprob entry",
                                )
                                .into());
                            }
                            (Some(_), None) => Some(serde_json::json!({"content": []})),
                            _ => None,
                        };
                        if let Some(state) = responses_stream.as_mut() {
                            for frame in state.delta(&delta) {
                                if write_sse_frame(&mut conn.stream, &frame).is_err() {
                                    return Err(client_gone());
                                }
                            }
                        } else if let Some(state) = messages_stream.as_mut() {
                            for frame in state.delta(&delta) {
                                if write_sse_frame(&mut conn.stream, &frame).is_err() {
                                    return Err(client_gone());
                                }
                            }
                        } else if let Some(plan) = completion_plan.as_ref() {
                            if write_completions_delta(
                                &mut conn.stream,
                                &chunk,
                                0,
                                &delta,
                                plan.request.include_usage,
                                (plan.request.include_usage && plan.request.continuous_usage_stats)
                                    .then(|| {
                                        protocols::completions_usage(
                                            prompt_len as u64,
                                            ids.len() as u64,
                                            0,
                                            0,
                                        )
                                    })
                                    .as_ref(),
                            )
                            .is_err()
                            {
                                return Err(client_gone());
                            }
                        } else if write_sse_delta(
                            &mut conn.stream,
                            &delta,
                            &chunk,
                            !role_sent,
                            value,
                        )
                        .is_err()
                        {
                            return Err(client_gone());
                        }
                        role_sent = true;
                        Ok(())
                    };
                    generation_began = Some(std::time::Instant::now());
                    let run = serving.run_frame(
                        &fr,
                        &names,
                        budget,
                        eos,
                        &token_stops,
                        generation,
                        logprobs.as_ref(),
                        &mut sink,
                    );
                    // The prefill is over (or failed): no keep-alive may follow
                    // the first data frame or a terminal error frame.
                    keepalive.pause();
                    let (o, stopped, entries, sampled) = match run {
                        Ok(done) => done,
                        Err(e) => {
                            if e.downcast_ref::<ClientGone>().is_some() {
                                note_offline_completion(
                                    &mut serving.metrics,
                                    &chunk.id,
                                    offline_tokens,
                                );
                                return Ok(());
                            }
                            if streaming && !gone {
                                if ollama_streamed {
                                    write_ollama_failure(conn, &e, serving.context_dead);
                                }
                                if let Some(state) = responses_stream.as_mut() {
                                    let _ = write_responses_failure(state, conn, &e);
                                }
                                if messages_stream.is_some() {
                                    let _ = write_messages_failure_after_start(
                                        conn,
                                        messages_stream.as_mut(),
                                        &e,
                                    );
                                }
                            }
                            return Err(e);
                        }
                    };
                    // Flush what the streaming transform withheld (a stop prefix,
                    // reasoning-gated answer, or held UTF-8 tail) before the
                    // terminal events. This is the last use of `sink`, so the
                    // logprob flush below may borrow the same counters again.
                    // This ladder never serves MTP; its original condition
                    // omitted it, so the witness is told `false` here.
                    if let Some(flush) = final_flush(
                        streaming,
                        false,
                        responses_streamed,
                        messages_streamed,
                        ollama_streamed,
                        false,
                        logprobs.is_none(),
                        tool,
                    ) {
                        stop_final.set(Some(flush));
                        if let Err(e) = sink(&o, &[]) {
                            if e.downcast_ref::<ClientGone>().is_some() {
                                note_offline_completion(
                                    &mut serving.metrics,
                                    &chunk.id,
                                    offline_tokens,
                                );
                                return Ok(());
                            }
                            if !gone {
                                if ollama_streamed {
                                    write_ollama_failure(conn, &e, serving.context_dead);
                                }
                                if let Some(state) = responses_stream.as_mut() {
                                    let _ = write_responses_failure(state, conn, &e);
                                }
                                if messages_stream.is_some() {
                                    let _ = write_messages_failure_after_start(
                                        conn,
                                        messages_stream.as_mut(),
                                        &e,
                                    );
                                }
                            }
                            return Err(e);
                        }
                    }
                    if logprobs.is_some() && logprob_flush_enabled(streaming, gone) {
                        if let Err(e) = flush_logprob_stream(
                            &mut conn.stream,
                            &tokenizer,
                            &o,
                            &entries,
                            &mut sent,
                            &mut role_sent,
                            &mut gone,
                            &chunk,
                            logprobs.as_ref(),
                            &mut log_stream,
                            reasoning_expected,
                            &stops,
                        ) {
                            if streaming && !gone {
                                if ollama_streamed {
                                    write_ollama_failure(conn, &e, serving.context_dead);
                                }
                                if let Some(state) = responses_stream.as_mut() {
                                    let _ = write_responses_failure(state, conn, &e);
                                }
                                if messages_stream.is_some() {
                                    let _ = write_messages_failure_after_start(
                                        conn,
                                        messages_stream.as_mut(),
                                        &e,
                                    );
                                }
                            }
                            return Err(e);
                        }
                    }
                    out = o;
                    stopped_by_id = stopped;
                    generated = sampled;
                    template_logprobs = entries;
                }
                // The next request resumes whatever this one cached. The
                // *destination* has to advance on every request, resumed or not:
                // a full prefill reuses a slot number the previous snapshot
                // already took, and the state transfer rejects two commands that
                // share a destination (error 4, merged to 8, published as 72) -
                // which is what made a refused hit answer nothing at all.
                let frame_dest = fr
                    .writes
                    .iter()
                    .filter(|w| w.buffer == "state_destination_slots")
                    .filter_map(|w| w.int64s())
                    .flatten()
                    .max()
                    .unwrap_or(3);
                let requested = serving.defaults.prefix_tokens.unwrap_or(44);
                let previous = serving.cache.map(|(slot, consumed, dest, generation)| {
                    ember_core::stage::CacheState {
                        slot,
                        consumed,
                        dest,
                        generation,
                    }
                });
                let frame_slot = cached_slot(&fr, requested).unwrap_or(1);
                let next = ember_core::stage::CacheState::after_request(
                    previous, resumed, frame_slot, frame_dest, requested,
                );
                serving.cache = Some((next.slot, next.consumed, next.dest, next.generation));
                if !resumed {
                    serving.prefix = ids[..requested.min(ids.len())].to_vec();
                }
                // The same reply builder as the contract path, so both serving
                // modes return one response and usage shape; the resume block
                // carries only the cached-token count the template path knows.
                let resume = crate::contract_stage::Resume {
                    prefix_len: if resumed { cached } else { 0 },
                    prefix_slot: 0,
                    snapshot_slot: next.slot,
                    generation: next.generation,
                    page_base: 0,
                };
                let ollama_result = if let Some(plan) = ollama_plan.as_ref() {
                    let finished = std::time::Instant::now();
                    let timing = ollama_timing(
                        ollama_started.unwrap_or(finished),
                        ollama_first_token,
                        finished,
                        ids.len(),
                        generated,
                        resume.prefix_len,
                    );
                    let reasoning =
                        plan.route == protocols::OllamaGenerationRoute::Chat && reasoning_expected;
                    let answer = match responses_answer_text(&tokenizer, &out, reasoning) {
                        Ok(answer) => answer,
                        Err(e) => {
                            if streaming && !gone {
                                write_ollama_failure(conn, &e, serving.context_dead);
                            }
                            return Err(e);
                        }
                    };
                    let ollama_stops = ollama_cut_stops(&req);
                    let (answer, stopped_by_string) = match cut_at_stop(&ollama_stops, &answer) {
                        Some(cut) => (cut.to_string(), true),
                        None => (answer, false),
                    };
                    Some(OllamaReply {
                        plan,
                        answer,
                        done_reason: if stopped_by_id || stopped_by_string {
                            "stop"
                        } else {
                            "length"
                        },
                        timing,
                    })
                } else {
                    None
                };
                let responses_result = if let Some(plan) = responses_plan.as_ref() {
                    let usage = responses_usage_for(
                        &tokenizer,
                        &ids,
                        &out,
                        if resumed { cached as u64 } else { 0 },
                        reasoning_expected,
                    );
                    let (answer, incomplete) = match responses_answer(
                        &tokenizer,
                        &req,
                        &out,
                        stopped_by_id,
                        reasoning_expected,
                    ) {
                        Ok(done) => done,
                        Err(e) => {
                            if streaming && !gone {
                                if ollama_streamed {
                                    write_ollama_failure(conn, &e, serving.context_dead);
                                }
                                if let Some(state) = responses_stream.as_mut() {
                                    let _ = write_responses_failure(state, conn, &e);
                                }
                                if messages_stream.is_some() {
                                    let _ = write_messages_failure_after_start(
                                        conn,
                                        messages_stream.as_mut(),
                                        &e,
                                    );
                                }
                            }
                            return Err(e);
                        }
                    };
                    let resp =
                        responses_reply(plan, &serving.model_id, &answer, incomplete, &usage);
                    Some((resp, answer, incomplete, usage))
                } else {
                    None
                };
                let resp = match responses_result.as_ref() {
                    Some((resp, _, _, _)) => resp.clone(),
                    None => {
                        if let Some(reply) = ollama_result.as_ref() {
                            match reply.plan.route {
                                protocols::OllamaGenerationRoute::Generate => {
                                    protocols::ollama_generate_response(
                                        &reply.plan.model,
                                        &reply.plan.created_at,
                                        &reply.answer,
                                        reply.done_reason,
                                        &reply.timing,
                                    )
                                }
                                protocols::OllamaGenerationRoute::Chat => {
                                    protocols::ollama_chat_response(
                                        &reply.plan.model,
                                        &reply.plan.created_at,
                                        &reply.answer,
                                        reply.done_reason,
                                        &reply.timing,
                                    )
                                }
                            }
                        } else if let Some(plan) = messages_plan.as_ref() {
                            messages_reply(
                                plan,
                                &serving.model_id,
                                &tokenizer,
                                &ids,
                                &out,
                                if resumed { cached } else { 0 },
                                stopped_by_id,
                            )?
                        } else if let Some(plan) = completion_plan.as_ref() {
                            completion_reply(
                                plan,
                                &serving.model_id,
                                &tokenizer,
                                &ids,
                                &out,
                                &resume,
                                stopped_by_id,
                                generated,
                            )?
                        } else {
                            match chat_reply(
                                serving,
                                &tokenizer,
                                &req,
                                &chunk.id,
                                &stamp,
                                &ids,
                                &out,
                                &resume,
                                stopped_by_id,
                                eos,
                                generated,
                                logprobs.as_ref(),
                                &template_logprobs,
                                t.elapsed().as_secs_f64(),
                                &media,
                            ) {
                                Ok(reply) => reply,
                                Err(e) => {
                                    return finish_single_request_chat_stream(
                                        conn,
                                        &mut serving.metrics,
                                        &mut serving.context_dead,
                                        Err(e),
                                        streaming,
                                        gone,
                                        &chunk,
                                        role_sent,
                                        include_usage,
                                        false,
                                    )
                                    .map(|_| ());
                                }
                            }
                        }
                    }
                };
                record_answer(
                    &mut serving.metrics,
                    ids.len(),
                    out.len(),
                    if resumed { cached } else { 0 },
                    usize::from(!images.is_empty()),
                );
                // The same record the contract path and the batch finalizer
                // publish, so a template boot is not a hole in the log.
                let prefill_us = generation_began.map_or(0, |began| {
                    timing.first.map_or(0, |first| {
                        u64::try_from(first.saturating_duration_since(began).as_micros())
                            .unwrap_or(u64::MAX)
                    })
                });
                let mut per_request = RequestTiming {
                    enqueued_at,
                    prefill_us,
                    ..RequestTiming::default()
                };
                if out.len() > 1 {
                    per_request.note_width(1);
                }
                let record = request_record(
                    serving.rank,
                    &chunk.id,
                    ids.len(),
                    if resumed { cached } else { 0 },
                    out.len(),
                    &timing,
                    t_input,
                    &per_request,
                    reply_finish(&resp),
                );
                // One observation for this request, buffered or streamed. The
                // template ladder fills the same `LaneTiming` the contract path
                // does, so the line and the histograms share one clock here too.
                record_timing(&mut serving.metrics, &timing, t_input);
                finish_request(&mut serving.metrics, &record);
                if streaming {
                    if !gone {
                        if let (Some(state), Some((_, answer, incomplete, usage))) =
                            (responses_stream.as_mut(), responses_result.as_ref())
                        {
                            let status = if *incomplete {
                                ResponsesStatus::Incomplete
                            } else {
                                ResponsesStatus::Completed
                            };
                            state.set_text(answer.clone());
                            for frame in state.finish(status, Some(usage), None) {
                                if write_sse_frame(&mut conn.stream, &frame).is_err() {
                                    break;
                                }
                            }
                        } else if let Some(state) = messages_stream.as_mut() {
                            let plan = messages_plan.as_ref().expect("stream implies plan");
                            let (_, stop_reason, stop_sequence) =
                                messages_answer(&tokenizer, &plan.request, &out, stopped_by_id)?;
                            let usage = protocols::messages_usage(
                                ids.len() as u64,
                                out.len() as u64,
                                if resumed { cached } else { 0 } as u64,
                            );
                            for frame in state.finish(stop_reason, stop_sequence.as_deref(), &usage)
                            {
                                if write_sse_frame(&mut conn.stream, &frame).is_err() {
                                    break;
                                }
                            }
                        } else if let Some(plan) = completion_plan.as_ref() {
                            let finish = resp["choices"][0]["finish_reason"]
                                .as_str()
                                .unwrap_or("length");
                            let usage = resp["usage"].clone();
                            write_completions_tail(
                                &mut conn.stream,
                                &chunk,
                                &[0],
                                finish,
                                &usage,
                                plan.request.include_usage,
                                plan.request.continuous_usage_stats,
                            );
                        } else if let Some(reply) = ollama_result.as_ref() {
                            write_ollama_done(&mut conn.stream, reply);
                        } else {
                            write_sse_tail(
                                &mut conn.stream,
                                &resp,
                                &chunk,
                                role_sent,
                                include_usage,
                                false,
                            );
                            // Every chat stream ends with the sentinel, in
                            // every mode: a client that reads only
                            // `[DONE]` as the success terminator must not see a
                            // template-replay boot truncate its turn.
                            reply_done(&mut conn.stream);
                        }
                    }
                    // The stream *is* the response; a JSON body after [DONE]
                    // would be read as another event by a strict client.
                    serve_out!(
                        "[    OK    ] Serve.  {} prompt tokens ({} cached), {} streamed, {:.2}s",
                        ids.len(),
                        if resumed { cached } else { 0 },
                        out.len(),
                        t.elapsed().as_secs_f32()
                    );
                    return Ok(());
                }
                serve_out!(
                    "[    OK    ] Serve.  {} prompt tokens ({} cached), {} out, {:.2}s",
                    ids.len(),
                    if resumed { cached } else { 0 },
                    out.len(),
                    t.elapsed().as_secs_f32()
                );
                conn.reply("200 OK", &resp.to_string());
            }
            _ => {
                reply_error(
                    conn,
                    &mut serving.metrics,
                    "404 Not Found",
                    "no such route",
                    "invalid_request_error",
                    "not_found",
                );
            }
        }
        Ok(())
    }
}
