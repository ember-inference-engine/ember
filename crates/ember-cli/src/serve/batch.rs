//! The batch prelude, stop controls, `handle_batch`/`stage_batch` and the fence helpers; moved out of `serve.rs` unchanged (wave 0).
use super::*;

/// One request header, case-insensitively, with its value trimmed.
pub(crate) fn header_value<'a>(headers: &'a str, name: &str) -> Option<&'a str> {
    headers.lines().find_map(|line| {
        let (field, value) = line.split_once(':')?;
        field
            .trim()
            .eq_ignore_ascii_case(name)
            .then(|| value.trim())
    })
}

/// A streaming request that carries `Last-Event-ID` is asking for SSE replay.
/// Ember emits no event ids and keeps no replay buffer, so it refuses the
/// request instead of silently replaying from zero (`docs/94`).
pub(crate) fn requests_stream_resume(headers: &str, req: &serde_json::Value) -> bool {
    req.get("stream")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
        && header_value(headers, "last-event-id").is_some()
}

/// The one refusal text for replay, shared by the single and batch paths.
pub(crate) const STREAM_RESUME_UNSUPPORTED: &str =
    "stream resume is not supported; retry the request without Last-Event-ID";

/// The batch admission prelude: auth, dead context, body decoding, JSON syntax
/// and the replay refusal, in that order and before `chat_input`. Both batch
/// seams (the first wave in `handle_batch` and `admit_one` for later arrivals)
/// call this, so neither can tokenize or lease a request the single path would
/// refuse. `None` means the request was answered and must not take a lane.
///
/// Every answer is written in `protocol`'s envelope: a chat row keeps the
/// docs/35 body it has always had here, and a Messages or Responses row gets the
/// envelope its single path uses (`protocols::authorize` for `x-api-key`, a
/// `reply_protocol_error` for the rest), so batching a row cannot change the
/// error a client sees. The body is decoded exactly as `handle` decodes it: a
/// gzip row now reaches `chat_input` instead of failing as invalid JSON.
#[allow(clippy::too_many_arguments)]
fn check_batch_access(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    path: &str,
    headers: &str,
    body: &[u8],
    api_keys: Option<&super::api_keys::ApiKeys>,
    context_dead: bool,
    protocol: WireProtocol,
) -> bool {
    if let Some(keys) = api_keys {
        if protocol == WireProtocol::Chat {
            let presented = header_value(headers, "authorization")
                .and_then(|v| v.strip_prefix("Bearer ").map(str::trim));
            match presented.and_then(|token| keys.check(token)) {
                // The matched name rides the connection into the lane's sink,
                // so the wave finalizer attributes this row's usage to it.
                Some(name) => conn.token = Some(name),
                None => {
                    record_unauthorized(metrics);
                    reply_error(
                        conn,
                        metrics,
                        "401 Unauthorized",
                        "missing or wrong bearer token",
                        "invalid_request_error",
                        "unauthorized",
                    );
                    return false;
                }
            }
        } else {
            match protocols::authorize(
                protocol,
                Some(keys),
                header_value(headers, "authorization"),
                header_value(headers, "x-api-key"),
            ) {
                Ok(name) => conn.token = name,
                Err(body) => {
                    record_error(conn, metrics);
                    record_unauthorized(metrics);
                    conn.write_error("401 Unauthorized", &body.to_string());
                    return false;
                }
            }
        }
    }
    if crate::rank_group::installed().is_none() {
        if let Some(journal) = &metrics.journal {
            conn.direct = Some(journal::direct::Direct::new(
                journal,
                path,
                headers,
                body.to_vec(),
            ));
        }
    }
    if context_dead {
        if protocol == WireProtocol::Chat {
            reply_error(
                conn,
                metrics,
                "503 Service Unavailable",
                CONTEXT_DEAD,
                "server_error",
                "context_dead",
            );
        } else {
            reply_protocol_error(
                conn,
                metrics,
                protocol,
                503,
                "503 Service Unavailable",
                CONTEXT_DEAD,
                Some("context_dead"),
            );
        }
        return false;
    }
    true
}

pub(super) fn parse_batch_json(body: &[u8]) -> serde_json::Result<serde_json::Value> {
    // Validate the decoded body once rather than each JSON string separately.
    // Keep serde_json's original error and byte position for malformed input.
    match std::str::from_utf8(body) {
        Ok(text) => serde_json::from_str(text),
        Err(_) => serde_json::from_slice(body),
    }
}

fn decode_batch_body<'a>(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    headers: &str,
    body: &'a [u8],
    protocol: WireProtocol,
) -> Option<std::borrow::Cow<'a, [u8]>> {
    match crate::http_body::decode_cow(body, headers, MAX_REQUEST_BODY_BYTES) {
        Ok(decoded) => Some(decoded),
        Err(error) => {
            reply_protocol_error(
                conn,
                metrics,
                protocol,
                error.status(),
                status_line(error.status()),
                &error.message(),
                None,
            );
            None
        }
    }
}

fn parse_decoded_batch_request(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    headers: &str,
    body: &[u8],
    protocol: WireProtocol,
) -> Option<serde_json::Value> {
    let req = match parse_batch_json(body) {
        Ok(v) => v,
        Err(e) => {
            if protocol == WireProtocol::Chat {
                reject_request(
                    conn,
                    metrics,
                    "400 Bad Request",
                    &format!("invalid JSON request: {e}"),
                    "invalid_json",
                );
            } else {
                reply_protocol_error(
                    conn,
                    metrics,
                    protocol,
                    400,
                    "400 Bad Request",
                    &format!("invalid JSON request: {e}"),
                    None,
                );
            }
            return None;
        }
    };
    if requests_stream_resume(headers, &req) {
        if protocol == WireProtocol::Chat {
            reject_request(
                conn,
                metrics,
                "400 Bad Request",
                STREAM_RESUME_UNSUPPORTED,
                "stream_resume_unsupported",
            );
        } else {
            reply_protocol_error(
                conn,
                metrics,
                protocol,
                400,
                "400 Bad Request",
                STREAM_RESUME_UNSUPPORTED,
                Some("stream_resume_unsupported"),
            );
        }
        return None;
    }
    Some(req)
}

#[cfg(test)]
fn decode_batch_request(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    headers: &str,
    body: &[u8],
    protocol: WireProtocol,
) -> Option<serde_json::Value> {
    let decoded = decode_batch_body(conn, metrics, headers, body, protocol)?;
    parse_decoded_batch_request(conn, metrics, headers, &decoded, protocol)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_batch_request(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    path: &str,
    headers: &str,
    body: &[u8],
    api_keys: Option<&super::api_keys::ApiKeys>,
    context_dead: bool,
    protocol: WireProtocol,
) -> Option<serde_json::Value> {
    if !check_batch_access(
        conn,
        metrics,
        path,
        headers,
        body,
        api_keys,
        context_dead,
        protocol,
    ) {
        return None;
    }
    decode_batch_request(conn, metrics, headers, body, protocol)
}

/// One admitted batch row: the internal chat request the wave runs and the
/// reply shape its socket answers with.
pub(crate) struct BatchLane {
    /// The internal chat request the wave admits.
    pub(crate) input: ChatInput,
    /// The client's agent-session header (`X-Agent-Replay-Session` or
    /// `X-Session-Id`), carried from the wave row so the finished lane's
    /// request-log record can group by it. The single path reads the same
    /// header at admission; before this the wave path dropped it and every
    /// packed request logged `session: null`.
    pub(crate) session: Option<String>,
    /// The body the lane's reply transforms read. A chat lane keeps the client's
    /// body; a Messages or Responses lane carries the canonical chat body its
    /// request was normalized into.
    pub(crate) req: std::sync::Arc<serde_json::Value>,
    pub(crate) reply: LaneReply,
    /// The front's identity for this row; the lane's ids and timestamps mint
    /// from it, so every rank renders the same bytes.
    pub(crate) stamp: RequestStamp,
    /// Optional resident session-cache `BlockChain` pre-computed off-rank by a
    /// DP-EP background prep worker so admission avoids long-context SHA-256
    /// hashing and `PromptTokenCache` mutex contention on the GPU rank thread.
    pub(crate) precomputed_local_chain: Option<std::sync::Arc<crate::session_cache::BlockChain>>,
    /// Optional dual-mode `BlockChain` pre-computed off-rank for Wide P2P
    /// hydration when sibling ranks hold parked snapshots.
    pub(crate) precomputed_dm_chain: Option<std::sync::Arc<crate::session_cache::BlockChain>>,
}

/// Whether the route's own handler must answer this row instead of the wave.
///
/// The Anthropic version gate belongs to the Messages handler, not to the batch:
/// a row whose header that handler would refuse is parked like any other
/// non-batchable POST, and `handle` answers the exact 400 it always has. One
/// implementation of the rule, and a wrong header never becomes a lane.
///
/// The gate's surface rule is the handler's too: `2023-06-01` is the only
/// accepted version, an absent header is refused on `/v1/messages` and accepted
/// on DeepSeek's `/anthropic/` alias. A row is parked exactly when the handler
/// would refuse it.
pub(crate) fn batch_lane_refusal(shape: BatchShape, path: &str, headers: &str) -> bool {
    match shape {
        BatchShape::Chat | BatchShape::Responses => false,
        BatchShape::Messages => match header_value(headers, "anthropic-version") {
            Some("2023-06-01") => false,
            // A wrong version is a 400 on both spellings.
            Some(_) => true,
            // `handle` reads the surface from the prefix, before canonicalising.
            None => !path.starts_with("/anthropic/"),
        },
    }
}

/// Refuse one batch row in the envelope its route uses: the chat body through
/// [`reject_chat_input`]'s typed mapping, everything else through the route's
/// protocol envelope.
pub(crate) fn reject_generation_input(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    protocol: WireProtocol,
    error: &anyhow::Error,
) {
    if protocol == WireProtocol::Chat {
        reject_chat_input(conn, metrics, error);
    } else if let Some(refusal) = protocol_input_refusal(error) {
        reply_protocol_error(
            conn,
            metrics,
            protocol,
            refusal.status,
            "400 Bad Request",
            &refusal.message,
            refusal.code,
        );
    } else {
        reply_protocol_error(
            conn,
            metrics,
            protocol,
            400,
            "400 Bad Request",
            &safe_request_message(error),
            None,
        );
    }
}

/// Answer one route plan's typed refusal (`parse_messages`, `parse_responses`,
/// their serving gates), before any admission or SSE header.
pub(crate) fn reject_lane_plan(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    protocol: WireProtocol,
    error: protocols::ProtocolError,
) {
    reply_protocol_error(
        conn,
        metrics,
        protocol,
        error.status,
        status_line(error.status),
        &error.message,
        error.code,
    );
}

/// Parse and tokenize one batchable row into the internal chat request the wave
/// admits, keeping the row's own reply shape.
///
/// This is the batch seam's copy of the pre-generation gates `handle` runs for
/// the same route: [`prepare_batch_request`] (auth, dead context, decoded body,
/// JSON, replay), the route's request plan, and `chat_input`. `messages_chat_body`
/// and `responses_chat_body` are the same normalizations the single path uses,
/// so a lane and a single request render the same prompt from the same body.
/// `None` means the row was answered and must not take a lane.
#[allow(clippy::too_many_arguments)]
fn prepare_batch_lane_local(
    serving: &mut Serving,
    conn: &mut NetConn,
    headers: &str,
    body: &[u8],
    path: &str,
    shape: BatchShape,
    protocol: WireProtocol,
    stamp: RequestStamp,
    session: Option<String>,
    keep_payload: bool,
) -> Option<(BatchLane, u64)> {
    let mut delta_tokens_saved = 0u64;
    let (input, req, reply): (ChatInput, std::sync::Arc<serde_json::Value>, LaneReply) = match shape
    {
        BatchShape::Chat => {
            let decoded = decode_batch_body(conn, &mut serving.metrics, headers, body, protocol)?;
            match super::raw_body_cache::admit_chat_raw_bytes_shared(
                serving,
                &serving.tokenizer,
                headers,
                &decoded,
                path,
                keep_payload,
            ) {
                super::raw_body_cache::RawAdmitShared::Admitted { req, input, elided } => {
                    debug_assert!(
                        elided.tools_declared.is_none(),
                        "batch path retains tools in shared lane.req"
                    );
                    (input, req, LaneReply::Chat)
                }
                super::raw_body_cache::RawAdmitShared::StreamResume => {
                    reject_request(
                        conn,
                        &mut serving.metrics,
                        "400 Bad Request",
                        STREAM_RESUME_UNSUPPORTED,
                        "stream_resume_unsupported",
                    );
                    return None;
                }
                super::raw_body_cache::RawAdmitShared::Rejected(error) => {
                    crate::serve_log::log_request_rejected(format_args!("{error:#}"));
                    reject_generation_input(conn, &mut serving.metrics, protocol, &error);
                    return None;
                }
                super::raw_body_cache::RawAdmitShared::Fallback => {
                    let mut req = parse_decoded_batch_request(
                        conn,
                        &mut serving.metrics,
                        headers,
                        &decoded,
                        protocol,
                    )?;
                    // Keep clock and scope resolution off ordinary chat requests.
                    let saved_cont = if req.get(continuations::CONTINUATION_ID_FIELD).is_some() {
                        match serving.continuations.expand_chat_request_measured(
                            &mut req,
                            &files::scope(headers),
                            headers,
                            serving.continuation_now_ms(headers),
                        ) {
                            Ok(saved) => saved,
                            Err(error) => {
                                reply_generation_error(
                                    conn,
                                    &mut serving.metrics,
                                    protocol,
                                    error.status,
                                    &error.message,
                                    "invalid_request_error",
                                    error.code.unwrap_or("invalid_request"),
                                );
                                return None;
                            }
                        }
                    } else {
                        None
                    };
                    let expanded_cont = saved_cont.is_some();
                    delta_tokens_saved = saved_cont.unwrap_or(0);
                    let (input, hint) = match chat_input_with_raw(
                        serving,
                        &serving.tokenizer,
                        &req,
                        path,
                        None,
                        !keep_payload && !expanded_cont,
                    ) {
                        Ok(super::raw_body_cache::ChatInputRawOutcome::Admitted(input, hint)) => {
                            (input, hint)
                        }
                        Ok(super::raw_body_cache::ChatInputRawOutcome::Fallback) => {
                            unreachable!("full path never returns Fallback")
                        }
                        Err(error) => {
                            crate::serve_log::log_request_rejected(format_args!("{error:#}"));
                            reject_generation_input(conn, &mut serving.metrics, protocol, &error);
                            return None;
                        }
                    };
                    if let Err(refusal) =
                        ember_core::grammar_schema::validate_raw_request_schema_bounds(
                            &req, &decoded,
                        )
                    {
                        let error = anyhow::Error::new(
                            crate::grammar_serve::GrammarRefusal::unsupported_schema(&refusal),
                        );
                        crate::serve_log::log_request_rejected(format_args!("{error:#}"));
                        reject_generation_input(conn, &mut serving.metrics, protocol, &error);
                        return None;
                    }
                    let shared_req = if expanded_cont {
                        compact_shared_req(req, keep_payload || input.has_grammar())
                    } else {
                        super::raw_body_cache::record_chat_raw_body_and_compact(
                            &serving.raw_body_cache,
                            &decoded,
                            req,
                            hint.as_ref(),
                            &input,
                            keep_payload,
                        )
                    };
                    (input, shared_req, LaneReply::Chat)
                }
            }
        }
        BatchShape::Messages => {
            let decoded = decode_batch_body(conn, &mut serving.metrics, headers, body, protocol)?;
            let deepseek_surface = path.starts_with("/anthropic/");
            let files_empty = serving.files.is_empty();
            match super::raw_body_cache::admit_messages_raw_bytes(
                serving,
                &serving.tokenizer,
                headers,
                &decoded,
                &stamp,
                deepseek_surface,
                files_empty,
                keep_payload,
            ) {
                super::raw_body_cache::RawMessagesAdmit::Admitted {
                    req, input, plan, ..
                } => {
                    let shared_req = compact_shared_req(req, keep_payload || input.has_grammar());
                    (
                        input,
                        shared_req,
                        LaneReply::Messages { plan, stream: None },
                    )
                }
                super::raw_body_cache::RawMessagesAdmit::Rejected(error) => {
                    crate::serve_log::log_request_rejected(format_args!("{error:#}"));
                    reject_generation_input(conn, &mut serving.metrics, protocol, &error);
                    return None;
                }
                super::raw_body_cache::RawMessagesAdmit::Fallback => {
                    let mut req = parse_decoded_batch_request(
                        conn,
                        &mut serving.metrics,
                        headers,
                        &decoded,
                        protocol,
                    )?;
                    // A `document` block that names a Files API upload becomes a
                    // text block before the Messages parser runs, exactly as the
                    // single path resolves it (docs/625). Without this the lane
                    // refused the block the upload was made for (`unsupported
                    // content block type document`), because only `handle` called
                    // the resolver.
                    if let Err(error) =
                        files::resolve_message_blocks_for_headers(&mut req, &serving.files, headers)
                    {
                        reject_lane_plan(conn, &mut serving.metrics, protocol, error);
                        return None;
                    }
                    // The DeepSeek surface accepts an absent `max_tokens`, a
                    // `latest_reminder` turn and the server tool declarations; the
                    // plan is parsed with the surface `handle` would parse it with.
                    let (canonical, plan) =
                        match messages_plan_stamped(&req, &stamp, deepseek_surface) {
                            Ok(parsed) => parsed,
                            Err(error) => {
                                reject_lane_plan(conn, &mut serving.metrics, protocol, error);
                                return None;
                            }
                        };
                    drop(req);
                    let (input, hint) = match chat_input_with_raw(
                        serving,
                        &serving.tokenizer,
                        &canonical,
                        "/v1/messages",
                        None,
                        !keep_payload && files_empty,
                    ) {
                        Ok(super::raw_body_cache::ChatInputRawOutcome::Admitted(input, hint)) => {
                            (input, hint)
                        }
                        Ok(super::raw_body_cache::ChatInputRawOutcome::Fallback) => {
                            unreachable!("full messages path never returns Fallback")
                        }
                        Err(error) => {
                            crate::serve_log::log_request_rejected(format_args!("{error:#}"));
                            reject_generation_input(conn, &mut serving.metrics, protocol, &error);
                            return None;
                        }
                    };
                    if let Err(refusal) =
                        ember_core::grammar_schema::validate_raw_request_schema_bounds(
                            &canonical, &decoded,
                        )
                    {
                        let error = anyhow::Error::new(
                            crate::grammar_serve::GrammarRefusal::unsupported_schema(&refusal),
                        );
                        crate::serve_log::log_request_rejected(format_args!("{error:#}"));
                        reject_generation_input(conn, &mut serving.metrics, protocol, &error);
                        return None;
                    }
                    if let Some(hint) = hint.as_ref() {
                        super::raw_body_cache::record_messages_raw_body_from_full(
                            &serving.raw_body_cache,
                            &decoded,
                            &canonical,
                            hint,
                            &input,
                            deepseek_surface,
                            files_empty,
                            keep_payload,
                        );
                    }
                    let shared_req =
                        compact_shared_req(canonical, keep_payload || input.has_grammar());
                    (
                        input,
                        shared_req,
                        LaneReply::Messages { plan, stream: None },
                    )
                }
            }
        }
        BatchShape::Responses => {
            let decoded = decode_batch_body(conn, &mut serving.metrics, headers, body, protocol)?;
            match super::raw_body_cache::admit_responses_raw_bytes(
                serving,
                &serving.tokenizer,
                headers,
                &decoded,
                &stamp,
                keep_payload,
                true,
            ) {
                super::raw_body_cache::RawResponsesAdmit::Admitted {
                    req, input, plan, ..
                } => {
                    let shared_req = compact_shared_req(req, keep_payload || input.has_grammar());
                    (
                        input,
                        shared_req,
                        LaneReply::Responses { plan, stream: None },
                    )
                }
                super::raw_body_cache::RawResponsesAdmit::Rejected(error) => {
                    reject_lane_plan(conn, &mut serving.metrics, protocol, error);
                    return None;
                }
                super::raw_body_cache::RawResponsesAdmit::Fallback => {
                    let req = parse_decoded_batch_request(
                        conn,
                        &mut serving.metrics,
                        headers,
                        &decoded,
                        protocol,
                    )?;
                    let parsed = match responses_input_with_raw(
                        serving,
                        &serving.tokenizer,
                        &req,
                        &stamp,
                        !keep_payload,
                    ) {
                        Ok(parsed) => parsed,
                        Err(error) => {
                            reject_lane_plan(conn, &mut serving.metrics, protocol, error);
                            return None;
                        }
                    };
                    if let Err(refusal) =
                        ember_core::grammar_schema::validate_raw_request_schema_bounds(
                            &parsed.chat,
                            &decoded,
                        )
                    {
                        let error = anyhow::Error::new(
                            crate::grammar_serve::GrammarRefusal::unsupported_schema(&refusal),
                        );
                        crate::serve_log::log_request_rejected(format_args!("{error:#}"));
                        reject_generation_input(conn, &mut serving.metrics, protocol, &error);
                        return None;
                    }
                    if let Some(hint) = parsed.hint.as_ref() {
                        super::raw_body_cache::record_responses_raw_body_from_full(
                            &serving.raw_body_cache,
                            &decoded,
                            &req,
                            &parsed.chat,
                            hint,
                            parsed.cached_tools,
                            &parsed.input,
                            parsed.fast_ok,
                            keep_payload,
                        );
                    }
                    let shared_req =
                        compact_shared_req(parsed.chat, keep_payload || parsed.input.has_grammar());
                    (
                        parsed.input,
                        shared_req,
                        LaneReply::Responses {
                            plan: parsed.plan,
                            stream: None,
                        },
                    )
                }
            }
        }
    };
    let mut input = input;
    let mut req = req;
    apply_header_cache_salt(&mut input, headers);
    apply_header_timings(&mut input, headers);
    apply_header_priority_to_shared_req(&mut req, headers);
    if let Err(msg) = apply_header_prefix_requirement(&mut input, headers) {
        reply_generation_error(
            conn,
            &mut serving.metrics,
            protocol,
            400,
            &msg,
            "invalid_request_error",
            "invalid_request",
        );
        return None;
    }
    Some((
        BatchLane {
            req,
            input,
            session,
            reply,
            stamp,
            precomputed_local_chain: None,
            precomputed_dm_chain: None,
        },
        delta_tokens_saved,
    ))
}

/// Project a prepared batch request body for multi-rank sharing after prompt
/// tokenization has finished.
///
/// Once tokenized, only capture and request logging need the prompt payload.
pub(crate) fn compact_shared_req(
    mut req: serde_json::Value,
    keep_payload: bool,
) -> std::sync::Arc<serde_json::Value> {
    if !keep_payload {
        if let Some(map) = req.as_object_mut() {
            map.retain(|key, _| {
                !matches!(
                    key.as_str(),
                    "messages" | "input" | "images" | "prompt" | "instructions" | "audio"
                )
            });
        }
    }
    req.into()
}

/// Pure, side-effect-free authorization check matching [`check_batch_access`]
/// so parallel cohort pre-preparation can run on `--api-keys` / `--token-hashes`
/// servers without decoding, parsing, or caching unauthorized requests.
pub(super) fn pre_prepare_authorized(
    api_keys: Option<&super::api_keys::ApiKeys>,
    protocol: WireProtocol,
    headers: &str,
) -> bool {
    let Some(keys) = api_keys else {
        return true;
    };
    if protocol == WireProtocol::Chat {
        header_value(headers, "authorization")
            .and_then(|v| v.strip_prefix("Bearer ").map(str::trim))
            .and_then(|token| keys.check(token))
            .is_some()
    } else {
        protocols::authorize(
            protocol,
            Some(keys),
            header_value(headers, "authorization"),
            header_value(headers, "x-api-key"),
        )
        .is_ok()
    }
}

/// Build the dynamic work-stealing probe order over `len` cohort lanes for
/// `rank` of `degree` TP peers, weighted by `body_len(idx)` descending (LPT
/// scheduling).
///
/// Sorts `0..len` by `body_len` descending (breaking ties by original index
/// ascending for determinism), then rotates the top `head = len.min(degree)`
/// heaviest indices left by `rank % head` so each rank starts on a distinct
/// heaviest lane with zero initial `try_claim_shard` contention and then steals
/// remaining unclaimed lanes down the tail as fast ranks finish early.
pub(crate) fn lpt_worksteal_order(
    len: usize,
    rank: usize,
    degree: usize,
    body_len: impl Fn(usize) -> usize,
) -> Vec<usize> {
    if len == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..len).collect();
    order.sort_by(|&a, &b| body_len(b).cmp(&body_len(a)).then_with(|| a.cmp(&b)));
    let head = len.min(degree.max(1));
    if head > 1 {
        order[..head].rotate_left(rank % head);
    }
    order
}

/// A raw-cache miss must render the same complete chat on a TP shard and
/// on a DP-EP worker. The wire bytes of a continuation delta never describe
/// the expanded messages, so they cannot seed the raw prefix cache, while any
/// delta-supplied `response_format` or `tools` still undergo exact numeric
/// schema-bound validation.
pub(super) fn pre_prepare_chat_fallback(
    context: &impl super::dp_ep_prep::ChatInputContext,
    tokenizer: &ember_core::Tokenizer,
    path: &str,
    headers: &str,
    decoded: &[u8],
    keep_payload: bool,
    delta_tokens_saved: &mut u64,
    expand: impl FnOnce(&mut serde_json::Value) -> Result<Option<u64>, crate::protocols::ProtocolError>,
) -> Option<(
    std::sync::Arc<serde_json::Value>,
    ChatInput,
    crate::rank_group::SharedLaneReply,
)> {
    let mut req = parse_batch_json(decoded).ok()?;
    if requests_stream_resume(headers, &req) {
        return None;
    }
    // Keep clock and scope resolution off ordinary chat requests.
    let saved_cont = if req.get(continuations::CONTINUATION_ID_FIELD).is_some() {
        expand(&mut req).ok()?
    } else {
        None
    };
    let expanded = saved_cont.is_some();
    *delta_tokens_saved = saved_cont.unwrap_or(0);
    let super::raw_body_cache::ChatInputRawOutcome::Admitted(input, hint) = chat_input_with_raw(
        context,
        tokenizer,
        &req,
        path,
        None,
        !keep_payload && !expanded,
    )
    .ok()?
    else {
        return None;
    };
    ember_core::grammar_schema::validate_raw_request_schema_bounds(&req, decoded).ok()?;
    let shared_req = if expanded {
        compact_shared_req(req, keep_payload || input.has_grammar())
    } else {
        super::raw_body_cache::record_chat_raw_body_and_compact(
            context.raw_body_cache(),
            decoded,
            req,
            hint.as_ref(),
            &input,
            keep_payload,
        )
    };
    Some((shared_req, input, crate::rank_group::SharedLaneReply::Chat))
}

/// Side-effect-free parallel shard pre-preparation for a multi-rank cohort.
///
/// Called by each TP rank in [`lpt_worksteal_order`] before the deterministic
/// `0..N` admission loop so all ranks decode JSON, normalize messages, render
/// templates, and BPE-encode concurrently with dynamic work-stealing over
/// `BatchPrepCache::try_claim_shard` instead of serializing on rank 0 or
/// stalling on skewed static `idx % degree` shards. Never writes to any socket
/// or mutates `metrics`: any auth failure, decode error, non-shareable grammar,
/// or missing stamp simply leaves the entry uncached so the normal `0..N` loop
/// handles it identically in exact original order.
pub(crate) fn pre_prepare_batch_lane_for_cache(
    serving: &Serving,
    method: &str,
    path: &str,
    body: &[u8],
    headers: &str,
) {
    if serving.context_dead {
        return;
    }
    let Some(world) = serving
        .rank_world()
        .filter(|w| w.degree() > 1 && !w.parallelism().is_dp_ep())
    else {
        return;
    };
    let Some(shape) = BatchShape::from_path(path) else {
        return;
    };
    if !batchable_chat_request(serving.contract, method, path)
        || batch_lane_refusal(shape, path, headers)
    {
        return;
    }
    if shape == BatchShape::Messages && !serving.files.is_empty() {
        return;
    }
    if !pre_prepare_authorized(serving.api_keys.as_deref(), shape.protocol(), headers) {
        return;
    }
    let stamp = RequestStamp::from_headers(headers);
    let Some(stamp_key) = stamp.witness_key() else {
        return;
    };
    let Some(guard) = world
        .batch_prep()
        .try_claim_shard((stamp_key, path.to_string()))
    else {
        return;
    };
    let Ok(decoded) = crate::http_body::decode_cow(body, headers, MAX_REQUEST_BODY_BYTES) else {
        return;
    };
    let keep_payload = serving.keep_batch_payload();
    let mut delta_tokens_saved = 0u64;
    let prepared: Option<(
        std::sync::Arc<serde_json::Value>,
        ChatInput,
        crate::rank_group::SharedLaneReply,
    )> = match shape {
        BatchShape::Chat => match super::raw_body_cache::admit_chat_raw_bytes_shared(
            serving,
            &serving.tokenizer,
            headers,
            &decoded,
            path,
            keep_payload,
        ) {
            super::raw_body_cache::RawAdmitShared::Admitted { req, input, elided } => {
                debug_assert!(
                    elided.tools_declared.is_none(),
                    "batch pre-prep retains tools in SharedBatchPrep.req"
                );
                Some((req, input, crate::rank_group::SharedLaneReply::Chat))
            }
            super::raw_body_cache::RawAdmitShared::StreamResume
            | super::raw_body_cache::RawAdmitShared::Rejected(_) => return,
            super::raw_body_cache::RawAdmitShared::Fallback => pre_prepare_chat_fallback(
                serving,
                &serving.tokenizer,
                path,
                headers,
                &decoded,
                keep_payload,
                &mut delta_tokens_saved,
                |req| {
                    serving.continuations.expand_chat_request_measured(
                        req,
                        &files::scope(headers),
                        headers,
                        serving.continuation_now_ms(headers),
                    )
                },
            ),
        },
        BatchShape::Messages => {
            let deepseek_surface = path.starts_with("/anthropic/");
            match super::raw_body_cache::admit_messages_raw_bytes(
                serving,
                &serving.tokenizer,
                headers,
                &decoded,
                &stamp,
                deepseek_surface,
                true,
                keep_payload,
            ) {
                super::raw_body_cache::RawMessagesAdmit::Admitted {
                    req, input, plan, ..
                } => {
                    let shared_req = compact_shared_req(req, keep_payload || input.has_grammar());
                    Some((
                        shared_req,
                        input,
                        crate::rank_group::SharedLaneReply::Messages(plan),
                    ))
                }
                super::raw_body_cache::RawMessagesAdmit::Rejected(_) => return,
                super::raw_body_cache::RawMessagesAdmit::Fallback => {
                    let Ok(req) = parse_batch_json(&decoded) else {
                        return;
                    };
                    if requests_stream_resume(headers, &req) {
                        return;
                    }
                    messages_plan_stamped(&req, &stamp, deepseek_surface)
                        .ok()
                        .and_then(|(canonical, plan)| {
                            drop(req);
                            match chat_input_with_raw(
                                serving,
                                &serving.tokenizer,
                                &canonical,
                                "/v1/messages",
                                None,
                                !keep_payload,
                            ) {
                                Ok(super::raw_body_cache::ChatInputRawOutcome::Admitted(
                                    input,
                                    hint,
                                )) => {
                                    if ember_core::grammar_schema::validate_raw_request_schema_bounds(
                                        &canonical, &decoded,
                                    )
                                    .is_err()
                                    {
                                        return None;
                                    }
                                    if let Some(hint) = hint.as_ref() {
                                        super::raw_body_cache::record_messages_raw_body_from_full(
                                            &serving.raw_body_cache,
                                            &decoded,
                                            &canonical,
                                            hint,
                                            &input,
                                            deepseek_surface,
                                            true,
                                            keep_payload,
                                        );
                                    }
                                    let shared_req = compact_shared_req(
                                        canonical,
                                        keep_payload || input.has_grammar(),
                                    );
                                    Some((
                                        shared_req,
                                        input,
                                        crate::rank_group::SharedLaneReply::Messages(plan),
                                    ))
                                }
                                _ => None,
                            }
                        })
                }
            }
        }
        BatchShape::Responses => match super::raw_body_cache::admit_responses_raw_bytes(
            serving,
            &serving.tokenizer,
            headers,
            &decoded,
            &stamp,
            keep_payload,
            true,
        ) {
            super::raw_body_cache::RawResponsesAdmit::Admitted {
                req, input, plan, ..
            } => {
                let shared_req = compact_shared_req(req, keep_payload || input.has_grammar());
                Some((
                    shared_req,
                    input,
                    crate::rank_group::SharedLaneReply::Responses(plan),
                ))
            }
            super::raw_body_cache::RawResponsesAdmit::Rejected(_) => return,
            super::raw_body_cache::RawResponsesAdmit::Fallback => {
                let Ok(req) = parse_batch_json(&decoded) else {
                    return;
                };
                if requests_stream_resume(headers, &req) {
                    return;
                }
                responses_input_with_raw(serving, &serving.tokenizer, &req, &stamp, !keep_payload)
                    .ok()
                    .and_then(|parsed| {
                        ember_core::grammar_schema::validate_raw_request_schema_bounds(
                            &parsed.chat,
                            &decoded,
                        )
                        .ok()?;
                        if let Some(hint) = parsed.hint.as_ref() {
                            super::raw_body_cache::record_responses_raw_body_from_full(
                                &serving.raw_body_cache,
                                &decoded,
                                &req,
                                &parsed.chat,
                                hint,
                                parsed.cached_tools,
                                &parsed.input,
                                parsed.fast_ok,
                                keep_payload,
                            );
                        }
                        let shared_req = compact_shared_req(
                            parsed.chat,
                            keep_payload || parsed.input.has_grammar(),
                        );
                        Some((
                            shared_req,
                            parsed.input,
                            crate::rank_group::SharedLaneReply::Responses(parsed.plan),
                        ))
                    })
            }
        },
    };
    let Some((mut shared_req, mut input, reply)) = prepared else {
        return;
    };
    apply_header_cache_salt(&mut input, headers);
    apply_header_timings(&mut input, headers);
    apply_header_priority_to_shared_req(&mut shared_req, headers);
    if apply_header_prefix_requirement(&mut input, headers).is_err() {
        return;
    }
    guard.publish(
        std::sync::Arc::new(crate::rank_group::SharedBatchPrep {
            req: shared_req,
            input,
            reply,
            local_chain: None,
            dm_chain: None,
            delta_tokens_saved,
        }),
        world.degree(),
    );
}

pub(in crate::serve) enum PrepareBatchLaneOutcome {
    Ready(BatchLane),
    /// A DP-EP background prep worker is still preparing this stamped request
    /// (`Entry::InFlight`); caller should defer admission to a later wave
    /// boundary rather than stalling the GPU rank thread.
    PrepInFlight,
    Refused,
}

fn batch_lane_from_shared(
    continuations: &super::continuations::ContinuationStore,
    shared: std::sync::Arc<crate::rank_group::SharedBatchPrep>,
    session: Option<String>,
    stamp: RequestStamp,
) -> BatchLane {
    let local = shared.into_local();
    continuations.record_delta_tokens_saved(local.delta_tokens_saved);
    let reply = match local.reply {
        crate::rank_group::SharedLaneReply::Chat => LaneReply::Chat,
        crate::rank_group::SharedLaneReply::Messages(plan) => {
            LaneReply::Messages { plan, stream: None }
        }
        crate::rank_group::SharedLaneReply::Responses(plan) => {
            LaneReply::Responses { plan, stream: None }
        }
    };
    BatchLane {
        input: local.input,
        session,
        req: local.req,
        reply,
        stamp,
        precomputed_local_chain: local.local_chain,
        precomputed_dm_chain: local.dm_chain,
    }
}

pub(crate) fn prepare_batch_lane(
    serving: &mut Serving,
    conn: &mut NetConn,
    headers: &str,
    body: &[u8],
    path: &str,
) -> Option<BatchLane> {
    match prepare_batch_lane_with_defer(serving, conn, headers, body, path, false) {
        PrepareBatchLaneOutcome::Ready(lane) => Some(lane),
        PrepareBatchLaneOutcome::PrepInFlight | PrepareBatchLaneOutcome::Refused => None,
    }
}

pub(in crate::serve) fn prepare_batch_lane_with_defer(
    serving: &mut Serving,
    conn: &mut NetConn,
    headers: &str,
    body: &[u8],
    path: &str,
    defer_inflight: bool,
) -> PrepareBatchLaneOutcome {
    let Some(shape) = BatchShape::from_path(path) else {
        return PrepareBatchLaneOutcome::Refused;
    };
    let protocol = shape.protocol();
    let stamp = RequestStamp::from_headers(headers);
    let session = crate::serve_log::session_header(headers).map(str::to_string);
    if !check_batch_access(
        conn,
        &mut serving.metrics,
        path,
        headers,
        body,
        serving.api_keys.as_deref(),
        serving.context_dead,
        protocol,
    ) {
        return PrepareBatchLaneOutcome::Refused;
    }

    let shareable = (shape != BatchShape::Messages || serving.files.is_empty())
        && !crate::serve::self_test::window_active(serving.self_test.as_deref());
    if shareable {
        if let (Some(world), Some(stamp_key)) = (
            serving.rank_world().filter(|w| w.degree() > 1),
            stamp.witness_key(),
        ) {
            if world.parallelism().is_dp_ep() {
                if defer_inflight {
                    match world.batch_prep().try_consume_prepared(
                        (stamp_key, path.to_string()),
                        serving.dp_ep_pre_prep_active,
                    ) {
                        crate::rank_group::TryConsumePrepared::Ready(shared) => {
                            return PrepareBatchLaneOutcome::Ready(batch_lane_from_shared(
                                &serving.continuations,
                                shared,
                                session,
                                stamp,
                            ));
                        }
                        crate::rank_group::TryConsumePrepared::InFlight => {
                            return PrepareBatchLaneOutcome::PrepInFlight;
                        }
                        crate::rank_group::TryConsumePrepared::Miss => {}
                    }
                } else if let Some(shared) = world
                    .batch_prep()
                    .consume_prepared((stamp_key, path.to_string()), serving.dp_ep_pre_prep_active)
                {
                    return PrepareBatchLaneOutcome::Ready(batch_lane_from_shared(
                        &serving.continuations,
                        shared,
                        session,
                        stamp,
                    ));
                }
                let keep_payload = serving.keep_batch_payload();
                return match prepare_batch_lane_local(
                    serving,
                    conn,
                    headers,
                    body,
                    path,
                    shape,
                    protocol,
                    stamp,
                    session,
                    keep_payload,
                ) {
                    Some((lane, saved)) => {
                        serving.continuations.record_delta_tokens_saved(saved);
                        PrepareBatchLaneOutcome::Ready(lane)
                    }
                    None => PrepareBatchLaneOutcome::Refused,
                };
            } else {
                match world.batch_prep().acquire((stamp_key, path.to_string())) {
                    crate::rank_group::BatchPrepTicket::Hit(shared) => {
                        return PrepareBatchLaneOutcome::Ready(batch_lane_from_shared(
                            &serving.continuations,
                            shared,
                            session,
                            stamp,
                        ));
                    }
                    crate::rank_group::BatchPrepTicket::Leader(guard) => {
                        let keep_payload = serving.keep_batch_payload();
                        let Some((lane, saved)) = prepare_batch_lane_local(
                            serving,
                            conn,
                            headers,
                            body,
                            path,
                            shape,
                            protocol,
                            stamp,
                            session,
                            keep_payload,
                        ) else {
                            return PrepareBatchLaneOutcome::Refused;
                        };
                        serving.continuations.record_delta_tokens_saved(saved);
                        let input = crate::rank_group::SharedBatchPrep::clone_input(&lane.input);
                        let reply = match &lane.reply {
                            LaneReply::Chat => crate::rank_group::SharedLaneReply::Chat,
                            LaneReply::Messages { plan, .. } => {
                                crate::rank_group::SharedLaneReply::Messages(plan.clone())
                            }
                            LaneReply::Responses { plan, .. } => {
                                crate::rank_group::SharedLaneReply::Responses(plan.clone())
                            }
                        };
                        guard.publish(
                            std::sync::Arc::new(crate::rank_group::SharedBatchPrep {
                                req: lane.req.clone(),
                                input,
                                reply,
                                local_chain: None,
                                dm_chain: None,
                                delta_tokens_saved: saved,
                            }),
                            world.degree().saturating_sub(1),
                        );
                        return PrepareBatchLaneOutcome::Ready(lane);
                    }
                    crate::rank_group::BatchPrepTicket::Bypass => {}
                }
            }
        }
    }

    match prepare_batch_lane_local(
        serving, conn, headers, body, path, shape, protocol, stamp, session, true,
    ) {
        Some((lane, saved)) => {
            serving.continuations.record_delta_tokens_saved(saved);
            PrepareBatchLaneOutcome::Ready(lane)
        }
        None => PrepareBatchLaneOutcome::Refused,
    }
}

/// The request's stop strings: `stop` accepts one string or an array of them.
/// Wrongly typed values never reach here; `type_errors` refuses them by name.
/// Whether a client stop must be refused because the answer is grammar-constrained.
///
/// A stop string cuts a JSON document wherever it matches, so a 200 under
/// `response_format`/`tools` could carry invalid JSON with `finish_reason:
/// "stop"` - indistinguishable from a grammar-completed, schema-valid answer.
/// The runtime does not advertise per-response schema validity, so the honest
/// contract is to refuse the combination: a constrained answer ends through the
/// grammar (or `max_tokens`), never through a client stop.
pub(crate) fn structured_stop_refusal(constrained: bool, stops: &[String]) -> Option<&'static str> {
    (constrained && !stops.is_empty()).then_some(
        "stop is not supported with structured output: a client stop can truncate a constrained \
         answer, so it cannot be returned as a schema-complete response; remove stop and let the \
         grammar finish (max_tokens still ends the answer with finish_reason length)",
    )
}

/// Parse `stop_token_ids` and `stop_token_sequences` into the official
/// `TokenStops` shape: `stop_token_ids` contributes one one-element sequence
/// each, and `stop_token_sequences` contributes its arrays
/// (`helios/src/server/protocol/decode.rs:434-443`). A wrong type is a 400, not
/// a silently dropped control.
pub(crate) fn request_token_stops(req: &serde_json::Value) -> Result<Vec<Vec<u32>>, String> {
    let mut sequences: Vec<Vec<u32>> = Vec::new();
    if let Some(value) = req.get("stop_token_sequences").filter(|v| !v.is_null()) {
        let parsed: Vec<Vec<u32>> = serde_json::from_value(value.clone())
            .map_err(|_| "invalid stop_token_sequences".to_string())?;
        sequences.extend(parsed);
    }
    if let Some(value) = req.get("stop_token_ids").filter(|v| !v.is_null()) {
        let ids: Vec<u32> = serde_json::from_value(value.clone())
            .map_err(|_| "invalid stop_token_ids".to_string())?;
        sequences.extend(ids.into_iter().map(|id| vec![id]));
    }
    Ok(sequences)
}

/// Count, empty-element flag, and total UTF-8 byte length of the valid string
/// stops in `req["stop"]` without allocating a `Vec<String>`.
#[inline]
fn borrowed_stop_stats(req: &serde_json::Value) -> (usize, bool, usize) {
    match req.get("stop") {
        Some(serde_json::Value::String(one)) => (1, one.is_empty(), one.len()),
        Some(serde_json::Value::Array(all)) => {
            let mut count = 0usize;
            let mut any_empty = false;
            let mut total_bytes = 0usize;
            for v in all {
                if let Some(s) = v.as_str() {
                    count += 1;
                    any_empty |= s.is_empty();
                    total_bytes = total_bytes.saturating_add(s.len());
                }
            }
            (count, any_empty, total_bytes)
        }
        _ => (0, false, 0),
    }
}

/// The official string/token stop contract (`helios/src/server/stops.rs:14-33,
/// 63-90`): at most four nonempty strings totaling 4096 UTF-8 bytes, at most
/// sixteen nonempty token sequences of at most 64 in-vocabulary ids, and the
/// two families cannot be combined. A grammar-constrained answer also cannot
/// carry either kind.
pub(crate) fn stop_control_errors(
    req: &serde_json::Value,
    token_stops: &[Vec<u32>],
    vocabulary: usize,
    constrained: bool,
) -> Vec<String> {
    let mut errors = Vec::new();
    let (str_count, any_empty, total_bytes) = borrowed_stop_stats(req);
    if str_count > 4 {
        errors.push(format!(
            "stop allows at most four nonempty strings totaling at most 4096 UTF-8 bytes; \
             got {str_count} strings"
        ));
    }
    if any_empty {
        errors.push(
            "stop allows at most four nonempty strings totaling at most 4096 UTF-8 bytes; \
             an empty string is not a stop"
                .to_string(),
        );
    }
    if total_bytes > 4096 {
        errors.push(
            "stop allows at most four nonempty strings totaling at most 4096 UTF-8 bytes"
                .to_string(),
        );
    }
    if str_count > 0 && !token_stops.is_empty() {
        errors.push(
            "stop cannot be combined with stop_token_ids or stop_token_sequences".to_string(),
        );
    }
    if token_stops.len() > 16 {
        errors.push(
            "token stops allow at most sixteen nonempty sequences of at most 64 vocabulary IDs"
                .to_string(),
        );
    }
    if token_stops
        .iter()
        .any(|sequence| sequence.is_empty() || sequence.len() > 64)
    {
        errors.push(
            "token stops allow at most sixteen nonempty sequences of at most 64 vocabulary IDs"
                .to_string(),
        );
    }
    if token_stops
        .iter()
        .flatten()
        .any(|token| *token as usize >= vocabulary)
    {
        errors.push(
            "token stops allow at most sixteen nonempty sequences of at most 64 vocabulary IDs"
                .to_string(),
        );
    }
    if constrained && (str_count > 0 || !token_stops.is_empty()) {
        errors.push("structured output cannot be combined with string or token stops".to_string());
    }
    errors
}

/// The official string-stop surface (`helios/src/server/stops.rs:63-90`,
/// `validate_strings`): at most four nonempty strings totaling at most 4096
/// UTF-8 bytes, and no client stop on a grammar-constrained answer.
///
/// The Chat and Completions routes read `stop` only. `stop_sequences` is the
/// Messages field: the official chat decoder picks `stop` for every other
/// protocol and never looks at the alias
/// (`helios/src/server/protocol/decode.rs:429-433`), so a chat body carrying
/// `stop_sequences` renders the same prompt and cuts nothing. Token stops are
/// #410's control and are refused by the routes' control lists, not validated
/// here.
pub(crate) fn validate_stop_surface(req: &serde_json::Value, grammar: bool) -> Result<()> {
    let (count, any_empty, total_bytes) = match req.get("stop") {
        None | Some(serde_json::Value::Null) => (0usize, false, 0usize),
        Some(serde_json::Value::String(one)) => (1, one.is_empty(), one.len()),
        Some(serde_json::Value::Array(all)) => {
            let mut any_empty = false;
            let mut total_bytes = 0usize;
            for v in all {
                let Some(s) = v.as_str() else {
                    anyhow::bail!("stop strings must be strings");
                };
                any_empty |= s.is_empty();
                total_bytes = total_bytes.saturating_add(s.len());
            }
            (all.len(), any_empty, total_bytes)
        }
        _ => anyhow::bail!("stops must be a string or an array of strings"),
    };
    if count > 4 || any_empty || total_bytes > 4096 {
        anyhow::bail!(
            "stop allows at most four nonempty strings totaling at most 4096 UTF-8 bytes"
        );
    }
    if count > 0 && grammar {
        anyhow::bail!("structured output cannot be combined with string stops");
    }
    Ok(())
}

pub(crate) fn stop_strings(req: &serde_json::Value) -> Vec<String> {
    match req.get("stop") {
        Some(serde_json::Value::String(one)) => vec![one.clone()],
        Some(serde_json::Value::Array(all)) => all
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect(),
        _ => Vec::new(),
    }
}

/// Responses keeps an empty stop string out of the cut: `str::find("")`
/// matches at byte 0 while the SSE hold ignores empty stops, so the buffered
/// answer and the stream would disagree. The filter lives here, not in
/// `stop_strings`, because `/v1/chat/completions` and `/v1/completions` keep
/// their base bytes for an accepted `stop: ""` (an immediate cut with
/// `finish_reason: "stop"`).
pub(crate) fn responses_stop_strings(req: &serde_json::Value) -> Vec<String> {
    without_empty_stops(stop_strings(req))
}

/// The Ollama routes reuse Responses' streaming transforms, which ignore empty
/// stop strings. Their buffered cut must use the same list or `stream: false`
/// and `stream: true` disagree: `str::find("")` matches at byte 0 and would
/// empty the buffered answer while the stream publishes all of it.
pub(crate) fn ollama_cut_stops(req: &serde_json::Value) -> Vec<String> {
    without_empty_stops(stop_strings(req))
}

pub(crate) fn without_empty_stops(stops: Vec<String>) -> Vec<String> {
    stops.into_iter().filter(|stop| !stop.is_empty()).collect()
}

/// The text up to the first stop string, or `None` when no stop matches. The
/// earliest match wins, wherever it came from in the list.
pub(crate) fn cut_at_stop<'a>(stops: &[String], text: &'a str) -> Option<&'a str> {
    stops
        .iter()
        .filter_map(|t| text.find(t))
        .min()
        .map(|at| &text[..at])
}
impl Serving {
    /// A mid-wave prefill that failed **after** the lane read a rank-local
    /// world fact is adopted, not answered.
    ///
    /// The failure is stored only as this lane's local status; the pending
    /// fact is the world's. The boundary plan reports the fact, retires the
    /// lane on every rank and installs the rank-independent
    /// [`WorldRestoreRefused`] (a restore/init fact) over any suffix-local
    /// error. Dropping the lane here — the pre-fix shape — took the fact with
    /// it, so the peers retired the slot as `Lost` while this rank closed its
    /// client with no terminal frame (review 3192).
    pub(crate) fn settle_mid_wave_failure(
        &mut self,
        mut lane: Live,
        error: anyhow::Error,
        lives: &mut Vec<Live>,
        first_error: &mut Option<anyhow::Error>,
    ) {
        debug_assert!(
            lane.holds_world_fact(),
            "only a lane holding a pending world fact is adopted on a mid-wave failure"
        );
        lane.failure = Some(error);
        self.settle_mid_wave_lane(lane, lives, first_error);
    }

    /// Answer a mid-wave `prepare_live` error.
    ///
    /// A lane that read a rank-local fact is adopted: the fact is the world's
    /// and the boundary plan is the only thing allowed to answer it. Any other
    /// failure is this rank's own: the lane is answered with its typed
    /// terminal and does not join the wave.
    pub(crate) fn settle_mid_wave_prepare_error(
        &mut self,
        mut lane: Live,
        error: anyhow::Error,
        lives: &mut Vec<Live>,
        first_error: &mut Option<anyhow::Error>,
    ) {
        if lane.holds_world_fact() {
            self.settle_mid_wave_failure(lane, error, lives, first_error);
            return;
        }
        self.prefix_abandon_lane(
            lane.slot,
            lane.prefix_ticket,
            lane.resume.prefix_slot,
            lane.resume.snapshot_slot,
        );
        // The joiner's header was committed above, so a post-header failure is
        // one typed terminal frame rather than a silent close.
        note_streaming_lane_failure_to(
            &mut lane,
            &mut self.metrics,
            &error,
            &mut self.context_dead,
        );
        if first_error.is_none() {
            *first_error = Some(error);
        }
    }

    /// Serve one wave, and leave it with no launch in flight.
    ///
    /// A plan may name one launch for the *next* step: the successor prefetch.
    /// When the plan that ends the wave names no launch at all (the replay-6
    /// `step 330` empty plan), the enqueued graph has no step of its own in this
    /// wave. It must still be consumed here, on the production drain path, with
    /// no live row: its completion event, Engram ticket and host staging frame
    /// belong to this wave. Carrying the record across the wave boundary made the
    /// rank's last gate entry that `decode1` while a peer had already entered the
    /// next cohort's entry, and the next wave's first boundary paid a wasted
    /// drain (no commit, no prefetch). Every rank must leave a wave with the same
    /// launch stream behind it: `docs/464-untagged-cohort-and-the-gate.md`.
    pub(crate) fn handle_batch(
        &mut self,
        jobs: Vec<BatchRow>,
        work: &std::sync::mpsc::Receiver<Job>,
        queue: &mut crate::admission::Queue<Job>,
        ctx: Option<&WaveAdmissionContext<'_>>,
    ) -> std::result::Result<(), BatchFailure> {
        let outcome = self.handle_batch_inner(jobs, work, queue, ctx);
        match &outcome {
            Ok(()) => self.fence_wave_end(),
            Err(_) => {
                // Every abort seam fences its own launch before it releases a
                // lane's pages; a record left here means one did not. Report it
                // instead of letting the next wave inherit an unowned graph.
                if self.step_prefetched() {
                    serve_err!(
                        "[  warn  ] Wave end.  a failed wave left a launched graph undrained; \
                         draining it after the abort"
                    );
                    self.fence_all_inflight();
                }
            }
        }
        outcome
    }

    /// The boundary's post-submit done sweep. A client-gone lane whose
    /// successor is already queued is held for the next plan: reaping it here
    /// would drop the queued-stage vote its peers still reach. Every other
    /// done lane keeps the old finalizer.
    pub(crate) fn sweep_done_lanes(
        &mut self,
        lives: &mut Vec<Live>,
        first_error: &mut Option<anyhow::Error>,
    ) {
        if !lives.iter().any(|lane| lane.done) {
            return;
        }
        let queued_slot = self
            .spec_queue
            .round
            .as_ref()
            .and_then(|round| round.slots.first().copied());
        let mut keep = Vec::with_capacity(lives.len());
        let mut done = Vec::new();
        for lane in std::mem::take(lives) {
            if !lane.done {
                keep.push(lane);
                continue;
            }
            let queued_here =
                queued_slot.is_some_and(|slot| usize::try_from(lane.slot).ok() == Some(slot));
            if lane.gone && queued_here {
                keep.push(lane);
            } else if lane.holds_world_fact() {
                // Keep held lanes in their original position in `lives`.
                self.fence_staged_successor(&lane);
                keep.push(lane);
            } else {
                done.push(lane);
            }
        }
        *lives = keep;
        self.settle_finished_lanes(done, lives, first_error);
    }

    /// Consume the successor launch a plan named for a step this wave never
    /// runs. There is no live row to read: the wait is the ownership boundary,
    /// and `finish_engram_after` consumes the launch's ticket so the next wave's
    /// first copy is not ordered behind this graph.
    pub(crate) fn fence_wave_end(&mut self) {
        let mut none: Vec<Live> = Vec::new();
        if self.dense_inflight.is_some() {
            if let Err(error) = self.drain_dense_inflight(&mut none, 0, true) {
                serve_err!(
                    "[  warn  ] Wave end.  could not drain the successor launch of the plan \
                     that ended the wave: {error:#}"
                );
                self.context_dead = true;
            }
        }
        // A queued speculative round has no lane left to commit into.
        self.discard_queued_round("wave_end");
        // A wave boundary is not a round interval: the next wave's first
        // round is cold, whatever ran before it.
        self.spec_ready_at = None;
    }
}
impl Serving {
    /// Run the non-batchable rows a wave deferred, once no lane holds a lease.
    /// One row's failure is reported without skipping the rows behind it; an
    /// error already recorded by a lane keeps priority over the row error.
    pub(crate) fn run_deferred(
        &mut self,
        deferred: &mut DeferredWave,
        first_error: &mut Option<anyhow::Error>,
    ) {
        if let Some(e) = deferred.drain(|(stream, method, path, body, headers)| {
            self.note_plan_progress();
            self.handle(stream, method, path, body, headers, None)
        }) {
            if first_error.is_none() {
                *first_error = Some(e);
            }
        }
    }

    /// Run the single-path rows a continuous wave parked, on a boundary whose
    /// plan reported the whole world drained. Every rank calls this from the
    /// same published idle plan, so the single-path launches behind it meet at
    /// the world launch gate in the same order.
    ///
    /// The fence releases a prefetched decode step before the single path
    /// stages its own launch over the same stream; with no live lane there is
    /// no reader of that step to preserve, which is the same rule the
    /// drained-wave successor prefetch already applies (`docs/481` §4).
    pub(crate) fn drain_deferred_at_boundary(
        &mut self,
        deferred: &mut DeferredWave,
        first_error: &mut Option<anyhow::Error>,
    ) {
        self.fence_all_inflight();
        if self.trace_batch {
            serve_out!("[ batch ] deferred drain rows {}", deferred.len());
        }
        self.run_deferred(deferred, first_error);
    }

    /// The physical state row a lane's compact slot addresses.
    ///
    /// The producer's state rows are one-based: `_save_hidden` selects
    /// `(slot > 0)` and writes `Destination + slot * DS`, so row 0 is never a
    /// request row (`ignition/components/state.py`), and the signed package's
    /// prefill stage does not accept row 0 (docs/174). A per-lane `decode1`
    /// launch stages the lane's own row at compact index 0
    /// (`request_state_rows[0][0] = slot + 1`).
    ///
    /// An ABI-6 boot is numbered as Flare numbers every request:
    /// `1 + slot * execution_rows` (`helios/src/scheduler.rs`, and the dense
    /// host staging in `ignition/direct/packing.py`). That is not only the
    /// speculative launch's block base: a dense joiner takes the same stride,
    /// so it cannot write inside a live speculative lane's block. On a block
    /// boot this function numbers every dense lane and is the same base row
    /// the speculative launch stages; a second `1 + slot` assignment for a
    /// dense lane is the review-373 state corruption.
    ///
    /// This column is the only boot-flag difference a multi-lane dense step's
    /// staged frame has from a default boot's: the graph, its build key and
    /// every other staged byte are the boot's, and the column adds no kernel,
    /// copy or launch (pinned by
    /// `the_abi6_block_numbering_is_the_only_staged_difference_of_a_dense_step`).
    pub(crate) fn live_state_slot(&self, slot: i64) -> i64 {
        if self.state_block_rows > 1 {
            // Saturating: a slot near `i64::MAX` must produce a row that the
            // staging checks can refuse, not wrap into a sibling's block.
            1i64.saturating_add(slot.saturating_mul(self.state_block_rows))
        } else {
            1 + slot
        }
    }

    /// Stage and run every admitted lane. Kept together so a failure can fail the
    /// whole batch at one seam instead of leaving some sockets with no reply.
    pub(crate) fn stage_batch(&mut self, lives: &mut [Live]) -> Result<()> {
        // Current KV windows by position, kept in step as each lane's final base
        // is chosen. Placement below runs after admission and after any inline
        // publication, so it must revalidate against the siblings as well as the
        // cache; otherwise it could move a fresh lane into a neighbour's suffix.
        let mut windows = if self.kv_pool.is_none() {
            self.live_windows(lives)
        } else {
            Vec::new()
        };
        for (position, l) in lives.iter_mut().enumerate() {
            // Staging a 164k-token lane is part of the pre-boundary work the
            // plan board is waiting for; publish it per lane.
            self.note_plan_progress();
            l.state_slot = self.live_state_slot(l.slot);
            if self.kv_pool.is_some() {
                // The lease was taken at admission; page ids are the lease's, not
                // a static slice, and the allocator already proved them disjoint.
                // Re-derive the expected list from the source entry and the lease
                // instead of trusting admission's composed list: a hit repaired
                // to a miss (or any other stale resume) must fail here rather
                // than stage pages the lane no longer owns.
                let Some(lease) = l.pool_lease.as_ref() else {
                    anyhow::bail!("a pooled lane was admitted without a page lease");
                };
                let source = if l.resume.prefix_len == 0 {
                    None
                } else {
                    Some(
                        self.cached
                            .iter()
                            .find(|entry| entry.slot == l.resume.prefix_slot)
                            .ok_or_else(|| {
                                anyhow::anyhow!("a pooled hit lost its source entry before staging")
                            })?,
                    )
                };
                let entry_pages: &[i32] = source.map_or(&[], |entry| entry.pages.as_slice());
                verify_pooled_stage(self.page_tokens, &l.resume, entry_pages, &l.pages, lease)?;
                // The launch reads this tag without the cache: `handle_batch`
                // moves `cached` out while `decode_step` runs, and the pinned
                // entry cannot move or be re-leased under an active reader.
                l.prefix_tag = source
                    .and_then(|entry| entry.lease.as_ref())
                    .map(PageLease::tag)
                    .unwrap_or(0);
                continue;
            }
            if l.resume.prefix_len == 0 {
                let pages = page_count_for(self.page_tokens, l.ids.len(), l.budget);
                // Admission chose and validated this base. Recompute against the
                // entries an inline publication may have added since and against
                // the other lanes' current windows; if none fits, keep the
                // admitted base rather than silently moving onto an alias, a
                // sibling's lease, or another entry's stored pages. The scan
                // starts at the admitted base, not a static slot stride: with
                // demand placement a lane may own a window anywhere in the pool.
                let active: Vec<(i64, usize)> = windows
                    .iter()
                    .enumerate()
                    .filter(|(other, _)| *other != position)
                    .map(|(_, (base, pages, _))| (*base, *pages))
                    .collect();
                if let Some(base) = free_page_base_avoiding(
                    &self.cached,
                    &active,
                    l.resume.page_base.max(0),
                    pages,
                    self.backed_pages(),
                ) {
                    l.resume.page_base = base;
                }
                windows[position].0 = l.resume.page_base;
            }
            l.pages = crate::contract_stage::page_window(
                self.page_tokens as u32,
                l.ids.len(),
                l.budget,
                l.resume.page_base,
                self.backed_pages(),
            )?;
            windows[position].1 = l.pages.len();
        }
        // This is after final page-window derivation and every tower resume
        // repair: no earlier admission-only check may be trusted here.
        let mut invalidated = 0u64;
        let mut released = Vec::new();
        if self.kv_pool.is_none() {
            for lane in lives.iter().filter(|lane| lane.resume.prefix_len > 0) {
                let restored = lane.resume.prefix_len / self.page_tokens.max(1);
                invalidated += evict_restore_suffix_releasing(
                    &mut self.cached,
                    lane.resume.page_base + restored as i64,
                    lane.pages.len().saturating_sub(restored),
                    lane.resume.prefix_slot,
                    &mut released,
                )? as u64;
            }
        }
        let mut live_spans: Option<Vec<(u64, u64)>> = None;
        let mut resident_pages: Option<ResidentPages> = None;
        let mut conflicts = Vec::new();
        for (index, lane) in lives.iter().enumerate() {
            let Some(alias) = self.snapshot_alias(lane.resume.snapshot_slot) else {
                continue;
            };
            let spans = live_spans.get_or_insert_with(|| {
                coalesce_page_windows(
                    lives
                        .iter()
                        .map(|other| (other.resume.page_base, other.pages.len())),
                )
            });
            if spans_overlap_alias(spans, &alias) {
                conflicts.push(index);
                continue;
            }
            let occupied = resident_pages.get_or_insert_with(|| ResidentPages::build(&self.cached));
            if occupied.overlaps_alias(&alias) {
                conflicts.push(index);
            }
        }
        // No submitted snapshot aliases KV: there is nothing to repair or
        // revalidate. If even one aliases, recheck the final rows after repair.
        if live_spans.is_some() {
            assign_replacement_scratch_rows(
                lives,
                conflicts,
                self.snapshot_scratch_width(),
                &mut self.reserved_snapshots,
            )?;
            let windows = self.live_windows(lives);
            validate_wave_aliases(&windows, self.snapshot_row_lo, &self.snapshot_pages)?;
        }
        // `strict` gives every lane its own first-use clear (including static
        // windows). `reuse-async` coalesces only still-dirty reused pool lease
        // ids into one zero-fence `cuMemsetD8Async` pass on `self.stream` (a
        // no-op when admission already cleared the lease).
        if self.hygiene == KvHygiene::Strict {
            let cleared = strict_clear_batch_lanes_with(
                &self.s.cuda,
                self.stream,
                &self.kv_planes,
                self.page_tokens,
                lives,
            )?;
            self.pages_cleared_on_reuse = self.pages_cleared_on_reuse.saturating_add(cleared);
        } else if self.hygiene.clears_on_reuse() {
            let cleared = reuse_async_clear_batch_lanes_with(
                &self.s.cuda,
                self.stream,
                &self.kv_planes,
                lives,
            )?;
            self.pages_cleared_on_reuse = self.pages_cleared_on_reuse.saturating_add(cleared);
        }
        if self.kv_pool.is_none() {
            invalidated +=
                evict_fresh_lane_pages_releasing(&mut self.cached, lives, &mut released)? as u64;
        }
        // An inline single-path request may publish after batch admission. Its
        // entry must not survive a snapshot alias this wave is about to write.
        for lane in lives.iter() {
            if let Some(alias) = self.snapshot_alias(lane.resume.snapshot_slot) {
                invalidated += evict_snapshot_write_releasing(
                    &mut self.cached,
                    alias.start as i64,
                    alias.end.saturating_sub(alias.start) as usize,
                    &mut released,
                )? as u64;
            }
        }
        self.clear_released_entries_caused(released, "batch_release");
        if invalidated > 0 {
            self.prefix_hook.invalidated(invalidated);
        }
        if self.trace_batch {
            for lane in lives.iter() {
                serve_out!(
                    "[ batch ] lease id={} slot={} prefix={} base={} pages={} state={} snapshot={}",
                    lane.public_id(),
                    lane.slot,
                    lane.resume.prefix_len,
                    lane.resume.page_base,
                    lane.pages.len(),
                    lane.state_slot,
                    lane.resume.snapshot_slot
                );
            }
        }
        Ok(())
    }
}

/// The device half of batch wave `--kv-hygiene reuse-async` clearing
/// (`stage_batch`): collects only still-dirty `PageLease::clear_list()` page
/// ids across `lives` into one coalesced stream-ordered `cuMemsetD8Async` pass
/// on `stream` with zero host `cuStreamSynchronize`, then marks every affected
/// lease cleared. Fresh first-use leases and leases already cleared at
/// admission produce zero device work.
pub(crate) fn reuse_async_clear_batch_lanes_with<D: crate::session::KvClearDevice + ?Sized>(
    device: &D,
    stream: u64,
    planes: &[crate::session::KvPlane],
    lives: &mut [Live],
) -> Result<u64> {
    if lives.is_empty() || planes.is_empty() {
        return Ok(0);
    }
    let mut dirty_ids: Vec<i32> = Vec::new();
    for lane in lives.iter() {
        if let Some(lease) = lane.pool_lease.as_ref() {
            for &id in lease.clear_list() {
                dirty_ids.push(
                    i32::try_from(id)
                        .map_err(|_| anyhow::anyhow!("dirty KV page id {id} overflows i32"))?,
                );
            }
        }
    }
    if dirty_ids.is_empty() {
        return Ok(0);
    }
    let cleared = async_clear_ids_with(device, stream, planes, &dirty_ids)?;
    for lane in lives.iter_mut() {
        if let Some(lease) = lane.pool_lease.as_mut() {
            lease.mark_cleared();
        }
    }
    Ok(cleared)
}

/// The device half of batch wave strict first-use KV clearing (`stage_batch`).
///
/// Every lane keeps its first `ceil(prefix_len / page_tokens)` restored pages;
/// every page after them is newly owned by this wave. On devices supporting
/// stream-ordered async clears (`cuMemsetD8Async`), all newly owned pages across
/// every live lane are coalesced into one sorted pass queued directly on
/// `stream` — eliminating the per-wave pre-clear drain and per-lane default
/// stream fences (`33–65 -> 0` host syncs per 32-lane wave) because CUDA FIFO
/// executes the memsets strictly after prior waves and before this wave's
/// launches on `stream`.
pub(crate) fn strict_clear_batch_lanes_with<D: crate::session::KvClearDevice + ?Sized>(
    device: &D,
    stream: u64,
    planes: &[crate::session::KvPlane],
    page_tokens: usize,
    lives: &mut [Live],
) -> Result<u64> {
    if lives.is_empty() {
        return Ok(0);
    }
    if planes.is_empty() {
        for lane in lives.iter_mut() {
            if let Some(lease) = lane.pool_lease.as_mut() {
                lease.mark_cleared();
            }
        }
        return Ok(0);
    }
    let page_tokens = page_tokens.max(1);
    if device.supports_async_clear() {
        let mut all_ids: Vec<i32> = Vec::new();
        let mut overflow_spans: Vec<(u64, u64)> = Vec::new();
        for lane in lives.iter() {
            let restored = lane
                .resume
                .prefix_len
                .div_ceil(page_tokens)
                .min(lane.pages.len());
            if lane.pool_lease.is_some() {
                all_ids.extend_from_slice(&lane.pages[restored..]);
            } else {
                let count = lane.pages.len().saturating_sub(restored);
                if count == 0 {
                    continue;
                }
                let first =
                    u64::try_from(lane.resume.page_base.saturating_add(restored as i64).max(0))
                        .map_err(|_| {
                            anyhow::anyhow!("a strict KV clear names a negative page base")
                        })?;
                let end = first
                    .checked_add(count as u64)
                    .ok_or_else(|| anyhow::anyhow!("strict KV clear span overflows"))?;
                if end <= (i32::MAX as u64) + 1 {
                    all_ids.reserve(count);
                    for page in first..end {
                        all_ids.push(page as i32);
                    }
                } else {
                    overflow_spans.push((first, count as u64));
                }
            }
        }
        let mut total_cleared = 0u64;
        if !all_ids.is_empty() {
            total_cleared = total_cleared.saturating_add(
                crate::session::clear_kv_page_ids_on_with(device, stream, planes, &all_ids)?,
            );
        }
        for &(first, count) in &overflow_spans {
            total_cleared = total_cleared.saturating_add(
                crate::session::clear_kv_page_span_on_with(device, stream, planes, first, count)?,
            );
        }
        for lane in lives.iter_mut() {
            if let Some(lease) = lane.pool_lease.as_mut() {
                lease.mark_cleared();
            }
        }
        return Ok(total_cleared);
    }
    device
        .fence_stream(stream)
        .context("fencing batch strict KV clears")?;
    let mut total_cleared = 0u64;
    for lane in lives.iter_mut() {
        let restored = lane
            .resume
            .prefix_len
            .div_ceil(page_tokens)
            .min(lane.pages.len());
        if let Some(lease) = lane.pool_lease.as_mut() {
            let ids = lane.pages[restored..].to_vec();
            let cleared = crate::session::clear_kv_page_ids_with(device, planes, &ids)?;
            device
                .fence_stream(0)
                .context("fencing batch strict KV clears")?;
            lease.mark_cleared();
            total_cleared = total_cleared.saturating_add(cleared);
        } else {
            let cleared = strict_clear_span_with(
                device,
                stream,
                planes,
                lane.resume.page_base.saturating_add(restored as i64),
                lane.pages.len().saturating_sub(restored),
            )?;
            total_cleared = total_cleared.saturating_add(cleared);
        }
    }
    Ok(total_cleared)
}

impl Serving {
    /// Stage and drain an initial wave's prefill ladders (`handle_batch_inner`).
    ///
    /// When `PrefillBatch` is active on a non-deterministic boot with `>= 2`
    /// packable lanes in the initial cohort, stages every lane up front (with
    /// `whole_ladder = false` so rung-0 Engram prefetches arm into the
    /// concurrent `PrearmedEngram::Gathered` pool) and drains all ladders
    /// through [`Self::run_initial_wave_prefill_cohorts`], collapsing `N`
    /// serial full-model MoE sweeps into packed cohorts. Single-lane waves,
    /// `--deterministic`, `PrefillBatch::Off`, packages without packed prefill
    /// graphs, and waves with `< 2` packable lanes keep the exact serial
    /// `prepare_live` path (preserving whole-ladder depth-2 pipelining).
    pub(super) fn prepare_initial_wave_lives(&mut self, lives: &mut [Live]) -> Result<()> {
        let cohort = lives.len().max(1);
        #[cfg(test)]
        let scripted_decode = self.scripted_decode;
        #[cfg(not(test))]
        let scripted_decode = false;
        let packable_candidates = lives
            .iter()
            .filter(|lane| lane.grammar.is_none() && lane.logprobs.is_none())
            .count();
        if !scripted_decode
            && !self.deterministic
            && self.prefill_batch != PrefillBatch::Off
            && !self.prefill_batches.is_empty()
            && packable_candidates >= 2
        {
            for lane in lives.iter_mut() {
                self.prefill_begin_for_packed_cohort(lane, cohort)?;
            }
            return self.run_initial_wave_prefill_cohorts(lives);
        }
        for lane in lives.iter_mut() {
            self.prepare_live(lane, cohort)?;
        }
        Ok(())
    }

    pub(crate) fn handle_batch_inner(
        &mut self,
        jobs: Vec<BatchRow>,
        work: &std::sync::mpsc::Receiver<Job>,
        queue: &mut crate::admission::Queue<Job>,
        ctx: Option<&WaveAdmissionContext<'_>>,
    ) -> std::result::Result<(), BatchFailure> {
        if self.is_dp_ep_world() {
            return self.handle_dp_ep_wave(jobs, work, queue);
        }
        let _host_pin_pause = self.enter_host_pin_serve_pause_if_pending();
        let batch_start = std::time::Instant::now();
        let prefill_before = self.prefill_launches;
        // Deterministic mode: a wave's slot assignment must not depend on which
        // socket the dispatcher pulled first. Sorting by request identity is a
        // stable function of the cohort, so two boots with the same requests
        // assign the same compact rows even when arrival interleaving differs.
        let mut jobs = jobs;
        if self.deterministic {
            deterministic_order(&mut jobs, |row| {
                deterministic_request_key(&row.path, &row.body)
            });
        }
        if jobs.len() > 1 {
            if let Some(degree) = self
                .rank_world()
                .filter(|w| !w.parallelism().is_dp_ep())
                .map(|w| w.degree())
                .filter(|&d| d > 1)
            {
                for idx in
                    lpt_worksteal_order(jobs.len(), self.rank, degree, |i| jobs[i].body.len())
                {
                    let row = &jobs[idx];
                    self.note_plan_progress();
                    pre_prepare_batch_lane_for_cache(
                        self,
                        &row.method,
                        &row.path,
                        &row.body,
                        &row.headers,
                    );
                }
            }
        }
        let mut lives: Vec<Live> = Vec::new();
        let mut remaining = jobs.into_iter();
        // Jobs that cannot share the batch. Reads run inline; a POST behind a
        // planned lane waits until the lanes drain and release their leases.
        // `admit_one` already applies this rule mid-wave, and the first wave
        // routes through `DeferredWave`, which carries the same predicate.
        let mut deferred = DeferredWave::default();
        // The wave's batchable rows. None owns a page lease, snapshot row or
        // prefix pin until `admit_wave` commits the whole cohort in one decision.
        let mut candidates: Vec<WaveCandidate> = Vec::new();
        self.launch_fingerprint = None;
        self.launch_gate_graph = None;
        while let Some(BatchRow {
            stream,
            method,
            path,
            body,
            headers,
            enqueued_at,
        }) = remaining.next()
        {
            // Candidate parse/tokenize is the first work after the previous
            // report; publish before it so the first lane of a cohort is not
            // invisible to a peer at the wave's step-0 plan.
            self.note_plan_progress();
            let mut conn = NetConn::new(stream);
            // The row's headers are the only carrier of the browser grant:
            // this connection never passes through `handle_request`, and
            // a `--world` boot sends every lane here.
            grant_origin(&mut conn, &self.cors_origins, &headers);
            // MTP requests join the concurrent batch: each lane owns its own
            // ABI-4 host state and the decode step runs one speculative launch
            // across the eligible lanes. A dense package keeps the same path.
            //
            // A row that cannot join, or whose route's own handler would refuse
            // it before generation (`batch_lane_refusal`, the Anthropic version
            // gate), takes the same deferred route as a non-batchable POST: it
            // is parked behind the admitted lanes and answered by `handle`,
            // which owns the surface's refusals.
            let shape = BatchShape::from_path(&path);
            let batchable = batchable_chat_request(self.contract, &method, &path)
                && shape.is_some_and(|shape| !batch_lane_refusal(shape, &path, &headers));
            if !batchable {
                conn.disown();
                let Some((stream, method, path, body, headers)) = deferred
                    .route_count(candidates.len(), (conn.stream, method, path, body, headers))
                else {
                    // A POST parked until every admitted lane releases its pin.
                    continue;
                };
                if let Err(e) = self.handle(stream, method, path, body, headers, Some(enqueued_at))
                {
                    // Abandon the wave: release the admissions taken for lanes
                    // that will never run, or their prefix entries stay pinned
                    // and their snapshot rows reserved after the abort.
                    let dead = self.context_dead;
                    self.abandon_wave_and_clear(
                        &mut lives,
                        deferred.take().chain(remaining.map(BatchRow::row)),
                        Vec::new(),
                        &e,
                        dead,
                        false,
                    );
                    return Err(self.fail_before_wave_admission(e));
                }
                continue;
            }
            let Some(lane) = prepare_batch_lane(self, &mut conn, &headers, &body, &path) else {
                continue;
            };
            let BatchLane {
                input,
                session,
                req,
                reply,
                stamp,
                ..
            } = lane;
            let protocol = reply.protocol();
            // Towers keep the single path so a batch never mixes an encoder
            // graph into a decode step.
            if batch_row_is_tower(&input) || input.n > 1 {
                // A tower owns an encoder graph and cannot join a decode step. It runs on
                // the single path before the text cohort is admitted, so it holds no wave
                // pin and cannot invalidate a sibling's restore. Every rank sees the same
                // tower and runs it in the same order.
                conn.disown();
                if let Err(e) =
                    self.handle(conn.stream, method, path, body, headers, Some(enqueued_at))
                {
                    let dead = self.context_dead;
                    self.abandon_wave_and_clear(
                        &mut lives,
                        deferred.take().chain(remaining.map(BatchRow::row)),
                        Vec::new(),
                        &e,
                        dead,
                        false,
                    );
                    return Err(self.fail_before_wave_admission(e));
                }
                continue;
            }
            // A cache bypass or a forced dense arm is a single-request switch
            // (see `admit_one_attempt`). Run it on the single path now, before
            // any candidate owns a page lease or a snapshot row, so no lane
            // silently outranks the control.
            if input.test.needs_single_path() {
                conn.disown();
                if let Err(e) =
                    self.handle(conn.stream, method, path, body, headers, Some(enqueued_at))
                {
                    let dead = self.context_dead;
                    self.abandon_wave_and_clear(
                        &mut lives,
                        deferred.take().chain(remaining.map(BatchRow::row)),
                        Vec::new(),
                        &e,
                        dead,
                        false,
                    );
                    return Err(self.fail_before_wave_admission(e));
                }
                continue;
            }
            // A row that reaches this point is admitted to the model on this
            // wave: offer the body to the capture collector before the sampling,
            // context and placement checks can refuse it. A row routed to
            // `handle` above (deferred, tower) is captured there instead.
            self.capture_request(&method, &path, &body, &headers);
            // A package whose decode graph stages one shared sampling block cannot
            // honor this request's settings next to the lanes already admitted:
            // refuse it here, while a status line is still answerable, instead of
            // decoding the whole batch with lane 0's values.
            let baseline = candidates
                .first()
                .map(|planned| (&planned.input.sampling, planned.input.budget.max(1) as u32));
            if reject_mixed_settings_against(
                &mut conn,
                &mut self.metrics,
                protocol,
                baseline,
                &input,
                self.decode_shared_sampling,
            ) {
                continue;
            }
            // A lane whose prompt + answer exceeds the declared context is that
            // lane's request error: answer it pre-SSE and keep its siblings.
            // Page placement is checked in `admit_wave`, where a window that
            // cannot fit beside the planned cohort refuses the whole wave
            // instead of launching a partial batch.
            if let Err(e) = crate::contract_stage::check_declared_context(
                input.ids.len(),
                input.budget,
                self.context_limit_tokens(),
            ) {
                reply_generation_error(
                    &mut conn,
                    &mut self.metrics,
                    protocol,
                    400,
                    &e.to_string(),
                    "invalid_request_error",
                    "context_limit",
                );
                continue;
            }
            let lane = candidates.len();
            candidates.push(WaveCandidate {
                stamp,
                session,
                conn,
                req,
                input,
                reply,
                ownership: PrefixOwnership::Batch {
                    lane,
                    max_batch: self.max_batch,
                    page_rebinding_measured: true,
                },
                page_base: lane as i64 * self.pages_per_request(),
                enqueued_at,
            });
            // A 164k-token lane costs real tokenizer and body work before its
            // peers can reach the wave's step-0 plan. Count it as
            // progress so the board waits for the work rather than a clock.
            self.note_plan_progress();
        }
        // The wave's one admission decision. Every candidate is admitted or the
        // whole cohort is refused; no lane launches on a partial set.
        if candidates.is_empty() {
            // A wave of only towers/deferred rows still meets its peers at the
            // gate, so a peer that admitted rows cannot launch alone. It takes
            // no step-0 plan round: every rank with no candidate skips it and
            // the gate's shape is the world decision. (If this rank filtered a
            // row a peer admitted, the gate refuses the mismatch before the
            // peer's step-0 round.)
            let fingerprint = match self.wave_fingerprint(&lives) {
                Ok(fingerprint) => fingerprint,
                Err(error) => {
                    let dead = self.context_dead;
                    self.abandon_wave_and_clear(
                        &mut lives,
                        deferred.take(),
                        Vec::new(),
                        &error,
                        dead,
                        false,
                    );
                    return Err(BatchFailure::Wave(error));
                }
            };
            if let Err(error) = self.vote_wave(fingerprint) {
                let dead = self.context_dead;
                self.abandon_wave_and_clear(
                    &mut lives,
                    deferred.take(),
                    Vec::new(),
                    &error,
                    dead,
                    false,
                );
                return Err(BatchFailure::Wave(error));
            }
            let mut first_error = None;
            self.run_deferred(&mut deferred, &mut first_error);
            return match first_error {
                Some(e) => Err(BatchFailure::Lane(e)),
                None => Ok(()),
            };
        }
        lives = match self.admit_wave(candidates) {
            Ok(lives) => {
                if let Some(ctx) = ctx {
                    ctx.admission.set_live(ctx.rank, lives.len());
                }
                lives
            }
            Err(failure) => {
                let WaveAdmissionFailure {
                    error,
                    unadmitted,
                    mut lives,
                } = failure;
                let cohort_lanes = unadmitted.len() + lives.len();
                // Vote the refusal. If every rank refused the same cohort the
                // vote releases and this stays a request-level typed refusal; if
                // a peer admitted, the gate returns a typed mismatch and the
                // world fails closed instead of launching a partial set. No
                // admission or step-0 plan round is taken here: a peer that
                // admitted fails at this same gate vote, before its step-0
                // round, so the two never wait on different plan keys.
                let vote = self.vote_wave(BatchFingerprint::refused(cohort_lanes));
                // A refusal every rank agreed to is a pre-launch decision: the
                // gates released, no lane launched, and the rank-local cause
                // (page window vs snapshot ring) can differ in its body across
                // ranks. Record the wave so the front answers that wave typed
                // instead of aborting on the difference. A refused-vs-admitted
                // vote is a real desync and goes to the abort branch below.
                if let (true, Some(world)) = (vote.is_ok(), self.rank_world()) {
                    world.fail_wave(
                        ctx.map_or(self.generation, |ctx| ctx.wave),
                        format!("{error:#}"),
                    );
                }
                for mut candidate in unadmitted {
                    note_failure(
                        &mut candidate.conn,
                        &mut self.metrics,
                        &error,
                        self.context_dead,
                    );
                }
                let dead = self.context_dead;
                self.abandon_wave_and_clear(
                    &mut lives,
                    deferred.take(),
                    Vec::new(),
                    &error,
                    dead,
                    false,
                );
                return match vote {
                    Ok(()) => Err(BatchFailure::Lane(error)),
                    Err(gate) => Err(BatchFailure::Wave(gate.context(format!(
                        "the wave was refused ({error:#}) but a peer did not refuse the same set"
                    )))),
                };
            }
        };
        // The admitted set is final. Vote it before the step-0 plan so a rank
        // that admitted a different set fails typed at the gate before it can
        // enter a plan round its peers never reach. The vote keeps the exact
        // pre-change input: the admitted lanes before any restore demotion.
        let fingerprint = match self.wave_fingerprint(&lives) {
            Ok(fingerprint) => fingerprint,
            Err(error) => {
                let dead = self.context_dead;
                self.abandon_wave_and_clear(
                    &mut lives,
                    deferred.take(),
                    Vec::new(),
                    &error,
                    dead,
                    false,
                );
                return Err(BatchFailure::Wave(error));
            }
        };
        if let Err(error) = self.vote_wave(fingerprint) {
            let dead = self.context_dead;
            self.abandon_wave_and_clear(
                &mut lives,
                deferred.take(),
                Vec::new(),
                &error,
                dead,
                false,
            );
            return Err(BatchFailure::Wave(error));
        }
        self.launch_fingerprint = Some(fingerprint);
        for (slot, lane) in lives.iter_mut().enumerate() {
            lane.slot = slot as i64;
            // The wave assigned the physical slot after the lane was staged;
            // name it in the fact-drop tripwire too.
            lane.sink.set_slot(slot as i64);
        }
        let mut first_error: Option<anyhow::Error> = None;
        // Everything the step-0 plan needs is gathered before it is submitted:
        // the SSE header is committed first, so a lane whose client already
        // hung up is `gone` in this rank's report and the plan retires it on
        // every rank before any rank stages its prefill. The wave's first plan
        // is the one ordered round before any prefill: it carries the restore
        // every rank reserved, so the wave admission decision needs no second
        // board, and its decision is applied before the cohort is staged.
        let step0 = match self.submit_wave_step_zero(&mut lives) {
            Ok(plan) => plan,
            Err(e) => {
                let dead = self.context_dead;
                self.abandon_wave_and_clear(
                    &mut lives,
                    deferred.take(),
                    Vec::new(),
                    &e,
                    dead,
                    false,
                );
                return Err(BatchFailure::Wave(e));
            }
        };
        // A lane whose client is already gone is retired here, before the
        // demotion and before any rank stages its prefill. The slot is the
        // admission key, so removing a lane does not shift another's decision.
        self.retire_planned_lanes(&mut lives, &mut first_error, &step0);
        // A request restores only when every rank's local checks left the same
        // non-zero prefix. A lane the world refuses is demoted here, before any
        // prefill launch.
        lives = match self.apply_wave_restore(lives, &step0.admission) {
            Ok(lives) => lives,
            Err((error, mut lives)) => {
                let dead = self.context_dead;
                self.abandon_wave_and_clear(
                    &mut lives,
                    deferred.take(),
                    Vec::new(),
                    &error,
                    dead,
                    false,
                );
                return Err(BatchFailure::Wave(error));
            }
        };
        self.apply_planned_refusals(&step0, &mut lives, &mut []);
        if self.kv_pool.is_some() {
            if let Err(error) = self.lease_pooled_wave(&mut lives) {
                let dead = self.context_dead;
                self.abandon_wave_and_clear(
                    &mut lives,
                    deferred.take(),
                    Vec::new(),
                    &error,
                    dead,
                    false,
                );
                // A pool refusal is the cohort's typed 503, answered above; it
                // is not a world desync. Every rank computes the same
                // world-minimum pool capacity and the same restore (the
                // admission plan), so they refuse together before the cohort
                // vote. Anything else is a staging fault and still fails the
                // world closed. Record the wave like the admission refusal so
                // a rank-local shortfall message cannot abort the front.
                let exhausted = error.downcast_ref::<KvPoolExhausted>().is_some();
                if let (true, Some(world)) = (exhausted, self.rank_world()) {
                    world.fail_wave(
                        ctx.map_or(self.generation, |ctx| ctx.wave),
                        format!("{error:#}"),
                    );
                }
                return Err(if exhausted {
                    BatchFailure::Lane(error)
                } else {
                    BatchFailure::Wave(error)
                });
            }
        }
        let admit_us = batch_start.elapsed().as_micros();
        if self.trace_batch {
            let reuse = self
                .prompt_tokens
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .stats();
            serve_out!(
                "[ admit ] token reuse hits={} misses={} reused_tokens={} encoded_tokens={} \
                 render_hits={} render_reused_bytes={} (cumulative)",
                reuse.hits,
                reuse.misses,
                reuse.reused_tokens,
                reuse.encoded_tokens,
                reuse.render_hits,
                reuse.render_reused_bytes
            );
        }
        let stage_start = std::time::Instant::now();
        if let Err(e) = self.stage_batch(&mut lives) {
            let dead = self.context_dead;
            self.abandon_wave_and_clear(&mut lives, deferred.take(), Vec::new(), &e, dead, true);
            return Err(BatchFailure::Wave(e));
        }
        let stage_us = stage_start.elapsed().as_micros();
        // One boot-time cohort decision. A `batch_capacity: 1` package logs
        // the refusal and the serial ladder below runs exactly as before.
        self.note_cohort(&lives);
        let prepare_start = std::time::Instant::now();
        let cohort = lives.len().max(1);
        if let Err(e) = self.prepare_initial_wave_lives(&mut lives) {
            // An error before this rung launched cannot be continued in
            // lockstep: the peers would park at the launch gate for a rung
            // this rank never makes. The abort is the authority; it spends
            // any pending fact and answers a restore-refused lane with the
            // rank-independent `WorldRestoreRefused` (`abandon_wave`). A
            // post-launch rung error on a refused lane never reaches here:
            // `prefill_step` records it and keeps the ladder running.
            let dead = self.context_dead;
            self.abandon_wave_and_clear(&mut lives, deferred.take(), Vec::new(), &e, dead, true);
            return Err(BatchFailure::Wave(e));
        }
        // The wave-start plan priced exactly these prefills; a later joiner
        // must derive its own arm, even when it reuses one of these slots.
        self.planned_prefill_slots.clear();
        let prepare_us = prepare_start.elapsed().as_micros();
        // Record the admission band before the first step. A client can
        // receive its last byte while this wave is still retiring lanes, and a
        // replay that stops the world at that instant would race a line
        // emitted at the function's end; the band is fully measured here.
        host_trace::record_turn(TurnSample {
            rank: self.rank,
            lanes: cohort,
            admit_us: admit_us as u64,
            stage_us: stage_us as u64,
            prepare_us: prepare_us as u64,
            decode_us: 0,
        });
        let decode_start = std::time::Instant::now();
        // G0: the wave's first step. `stall` is every host phase between the
        // wave's admission and its first decode launch (admission, plan,
        // staging, prepare); the prefill turns are the launches this wave's
        // ladders made. Both are one observation per wave.
        self.metrics.step_stall_us.observe(
            decode_start
                .saturating_duration_since(batch_start)
                .as_micros() as f64,
            &STEP_STALL_BUCKETS_US,
        );
        self.metrics.step_prefill_turns.observe(
            self.prefill_launches.saturating_sub(prefill_before) as f64,
            &STEP_PREFILL_TURN_BUCKETS,
        );
        // Jobs that arrived during this wave. They are admitted only at a decode
        // boundary, never mid-launch: one CUDA stream still owns the active step.
        let mut held: std::collections::VecDeque<Job> = std::collections::VecDeque::new();
        // Rows continuous admission parked for want of a page window, retried at
        // each decode boundary after a lane releases pages.
        let mut page_wait: std::collections::VecDeque<WaveRow> = std::collections::VecDeque::new();
        // Only the head can wait: the first Wait always breaks admission.
        let mut waiting_read = None;
        // Continuous admission: lanes whose prefill ladder has not finished.
        // While a lane decodes, the boundary prefills every joining lane in
        // sequence up to the measured stall budget; once no lane decodes the
        // whole waiting set is prefilled like a wave.
        let mut joining: Vec<Live> = Vec::new();
        let mut boundary_step = 0u64;
        let mut trace_step = 0i64;
        // The previous boundary's world-wide idle bit. A continuous wave can
        // outlive its whole lane set: the next join keeps it running, so the
        // end-of-wave `run_deferred` may never be reached. The parked
        // single-path rows run at the first boundary the world reported empty,
        // before this boundary admits the next cohort (docs/481 §4).
        let mut world_idle_before = false;
        loop {
            // A stop abandons the wave as a unit, before the next launch
            // (#563, review 3465). The flag used to be checked only at the four
            // dispatch seams and the boundary renders, so a wave that was
            // already decoding kept launching: on the world-less
            // `--admission wave` path nothing fails the next step (no plan
            // board, no world abort), and a rank-local prefetch that the H1
            // fence gave up would then have advanced the device state behind
            // the host — the hazard that makes a published token wrong. The
            // lanes are answered with the typed `503 server_shutdown` by the
            // same abort the world path uses, so no page they own is returned
            // while a graph can still write it.
            if shutdown::requested() {
                // Fence the armed successor *first*: this is the same ordering
                // every other abort seam uses, and it is what makes the abort's
                // lease release safe. A prefetch the stop cannot prove complete
                // is abandoned (retained, pool frozen), so the lanes' pages are
                // never returned while its graph can still write them; a
                // completed one is consumed here.
                self.fence_all_inflight();
                let error = shutdown::error();
                lives.append(&mut joining);
                let dead = self.context_dead;
                self.abandon_wave_and_clear(
                    &mut lives,
                    deferred.take().chain(page_wait.drain(..)),
                    std::mem::take(&mut held).into_iter().collect(),
                    &error,
                    dead,
                    true,
                );
                return Err(BatchFailure::Wave(error));
            }
            // A continuous wave can run for hours without returning to the
            // dispatch loop; take the deferred overflow host rows here too.
            // No host row exists before they land, so no copy in flight can
            // name one.
            self.adopt_deferred_host_rows();
            // G0: one observation per continuous boundary, from its first host
            // work (admission, plan, staging) to its decode launch. The wave's
            // own first step was observed before this loop; every later
            // boundary starts here.
            self.acct(RoundSpan::Admission);
            let boundary_started = std::time::Instant::now();
            let boundary_prefill_before = self.prefill_launches;
            // A drained world is the one boundary on which a parked media or
            // non-chat row can run: it allocates its own state row, page
            // window and feature slot, so it needs the lanes' leases released.
            // Every rank reaches this from the same published plan and parked
            // the same rows in the same order, so the single-path launches
            // stay in lockstep.
            if ctx.is_some() && deferred_drain_due(world_idle_before, &lives, &joining, &deferred) {
                #[cfg(test)]
                {
                    self.deferred_drain_at = Some(boundary_step);
                }
                self.drain_deferred_at_boundary(&mut deferred, &mut first_error);
            }
            // A prefill may have produced its last budgeted token before the
            // first decode (budget 1, or a stop id). It is **not** answered
            // here: a lane one rank read a refused state-transfer row on must
            // reach this boundary's plan as live, so the plan can retire it on
            // every rank before any rank publishes a success. Finishing it
            // before the plan would answer this rank's socket while the peers
            // answer `WorldRestoreRefused`. The block after `retire_planned_
            // lanes` releases the lanes the plan kept.
            if let Some(ctx) = ctx {
                // A join needs a live lane on every rank; publish the count
                // before the boundary that could adopt one.
                ctx.admission
                    .set_live(ctx.rank, lives.len() + joining.len());
                // A parked media/non-chat row is a world fact: publish it
                // before the boundary so every rank withholds the next join
                // cohort and the running set can drain. This is the bound that
                // does not need the arrival stream to go quiet (FLIPCHECK
                // risk 5): the cohort present when the row parked is finite,
                // and it is the only set the single path waits on.
                ctx.admission.set_deferred(ctx.rank, !deferred.is_empty());
            }

            // Pull everything already waiting. The queue is FIFO across both
            // sources: jobs admitted before this wave came from the admission
            // queue, later arrivals from the reader channel; the helper tags
            // both, so a mid-wave arrival is not left without its wave slot.
            // Every announced initial wave stays queued, not just the front: a
            // failed wave may have promoted join cohorts behind an explicit
            // next initial, and the failing wave's abort must not own any of
            // them.
            let initial_waves = ctx
                .map(|ctx| ctx.admission.initial_waves())
                .unwrap_or_default();
            let mut controls = Vec::new();
            pull_held_jobs(
                &mut held,
                queue,
                work,
                &initial_waves,
                ctx.map(|_| &mut controls),
            );
            // Dispatch only after the nonblocking channel drain. Replying inside
            // the pull loop could let serial CRUD arrivals extend it indefinitely.
            for job in controls {
                self.dispatch_control_job(job);
            }
            // A proposal the world never names is returned to the held queue
            // after a bounded age; its slot/page lease must not pin a lane the
            // board keeps refusing.
            self.expire_prepared_joins(&mut held, boundary_step);

            // Lanes admitted together at this boundary. The outer dispatch loop
            // records its own launch; a cohort that fills slots freed by
            // finishing lanes is the wave this decode step runs, and the gate's
            // R2.3/R2.4 ledger must see it.
            let mut admitted_here = 0usize;
            let mut oldest_admitted: Option<std::time::Instant> = None;
            // A prepared proposal is a queued request the board has not named
            // yet; the cohort trace must count it (the memory guards read this
            // line).
            let queued_before = held.len() + page_wait.len() + self.prepared_joins.len();
            // The boundary refused a stale generation and moved this rank to
            // the step the world can still accept; the next loop must call that
            // step, not increment past it.
            let mut stale_resync = false;

            // A prefetched dense step stages the same row and state inputs a
            // joining lane's prefill stages. While a join is pending or
            // prefilling, no new prefetch may start, and a step launched before
            // the front announced the cohort must be drained before the
            // boundary's prefill can stage over it.
            //
            // The boundary is a world rendezvous: every rank calls it exactly
            // once per decode boundary. Gating the rendezvous on this rank's
            // `dense_inflight` (the pre-fix shape) let one rank take the plan
            // board for wave N+1 while its peers were still inside the boundary
            // for wave N: the peer group waited out the 30 s plan timeout and
            // the continuous front stopped.
            //
            // `admission_join_active` is a rank-local sample (this rank's
            // `joining` plus the front's live counter, taken before the
            // blocking call), so it may gate only a fence that is safe without
            // agreement. `boundary_fences_join` is that fence: it drops the
            // armed successor only when no live lane reads it. Otherwise the
            // rank that sampled the announcement would drop the launch and
            // take a synchronous 'vote'/'Launch' its peers do not (the #508
            // vote-barrier abort); the sibling `prefill_joiner_turns` keeps the
            // launch for a live lane and defers the join one step.
            self.admission_join_active = ctx
                .is_some_and(|ctx| !joining.is_empty() || sampled_pending_joins(ctx.admission) > 0);
            // A continuous boundary replaces this with the admission decision's
            // world fact (`continuous_boundary`); wave mode keeps the local
            // flag, which on one rank is the only view.
            self.world_join_pending = self.admission_join_active;

            if let Some(ctx) = ctx {
                if boundary_fences_join(
                    self.admission_join_active,
                    self.step_prefetched(),
                    lives.len(),
                ) {
                    self.fence_all_inflight();
                }
                match self.continuous_boundary(
                    &mut held,
                    &mut lives,
                    &mut joining,
                    &mut deferred,
                    ctx,
                    &mut boundary_step,
                    &mut admitted_here,
                    &mut oldest_admitted,
                    &mut first_error,
                ) {
                    Ok(resynced) => stale_resync = resynced,
                    Err(e) => {
                        self.fence_all_inflight();
                        // A stream sync cannot be woken by the stop. On the
                        // SIGINT path the rank goes straight to its drain.
                        if !shutdown::requested() {
                            if let Err(sync) = self.sync_serving_stream_at(
                                "batch boundary abort drain",
                                super::stall::RoundShape::default(),
                            ) {
                                serve_err!(
                                    "[  warn  ] admission abort could not drain the serving \
                                     stream: {sync:#}"
                                );
                                self.context_dead = true;
                            }
                        }
                        // A wave-scoped failure rehomes every announced join
                        // cohort no rank adopted before this abort answers its
                        // held rows.
                        self.promote_failed_wave(&mut held, Some(ctx), queue, &e);
                        lives.append(&mut joining);
                        let dead = self.context_dead;
                        self.abandon_wave_and_clear(
                            &mut lives,
                            deferred.take().chain(page_wait.drain(..)),
                            std::mem::take(&mut held).into_iter().collect(),
                            &e,
                            dead,
                            true,
                        );
                        return Err(BatchFailure::Wave(e));
                    }
                }
                // The boundary's decision is spent. Prepare the next pending
                // join while this step runs; the next boundary's board still
                // decides whether the proposal is admitted.
                self.pre_admit_next_join(
                    &mut held,
                    &mut lives,
                    &mut joining,
                    boundary_step,
                    ctx.admission,
                );
            } else if !self.deterministic {
                // A round queued behind the running one admits nothing at this
                // boundary ([`Self::queued_round_holds_joins`]): the waiting
                // request closes the queue for this step and is admitted at
                // the next boundary, with nothing on the stream.
                let behind_queue = self.queued_round_holds_joins(lives.len())
                    && free_slot_for_lanes(&lives, self.max_batch).is_some();
                self.admission_join_active =
                    behind_queue && !(held.is_empty() && page_wait.is_empty());
                self.world_join_pending = self.admission_join_active;
                loop {
                    if behind_queue {
                        break;
                    }
                    let Some(slot) = free_slot_for_lanes(&lives, self.max_batch) else {
                        break;
                    };
                    // A parked row is retried before a newer queue job: it has been
                    // waiting for pages longer and its arrival order precedes them.
                    let mut queued_at: Option<std::time::Instant> = None;
                    let continuation;
                    let row = if let Some(row) = page_wait.pop_front() {
                        continuation = waiting_read.take();
                        row
                    } else if let Some(job) = held.pop_front() {
                        // Consuming the job hands its pending slot back now.
                        // `admit_one` and the malformed path can both return, and
                        // neither may leak the slot (BLOCKER-A1).
                        let Job {
                            stream,
                            request,
                            enqueued_at,
                            wave: _,
                            wave_checked: _,
                            permit,
                        } = job;
                        continuation = permit.and_then(PendingPermit::into_read);
                        let Some((method, path, body, headers)) = request else {
                            // The reader already answered the malformed request;
                            // this dispatch slot only accounts for it once.
                            self.metrics.errors += 1;
                            continue;
                        };
                        queued_at = Some(enqueued_at);
                        (stream, method, path, body, headers)
                    } else {
                        break;
                    };
                    let (stream, method, path, body, headers) = row;
                    // Admission work runs at the boundary, between two world
                    // rounds; the round trace charges it to the gap it opens.
                    let admit_began = std::time::Instant::now();
                    match self.admit_one(
                        stream,
                        &method,
                        &path,
                        &body,
                        &headers,
                        slot,
                        &mut lives,
                        // A mid-wave row was not in the wave's admission plan;
                        // a world takes the miss path so no rank restores a
                        // prefix another does not have.
                        crate::rank_group::installed().is_none(),
                        queued_at,
                    ) {
                        Err(e) => {
                            // No admission today returns `Err`, but an abandoned
                            // wave must still give its leases back and answer every
                            // row behind the failed one if one does. A prefetch from
                            // the previous decode step may still own these pages,
                            // so drain it and the stream before the release.
                            self.fence_all_inflight();
                            if !shutdown::requested() {
                                if let Err(sync) = self.sync_serving_stream_at(
                                    "batch admission abort drain",
                                    super::stall::RoundShape::default(),
                                ) {
                                    serve_err!(
                                        "[  warn  ] admission abort could not drain the serving \
                                         stream: {sync:#}"
                                    );
                                    self.context_dead = true;
                                }
                            }
                            self.promote_failed_wave(&mut held, ctx, queue, &e);
                            let dead = self.context_dead;
                            self.abandon_wave_and_clear(
                                &mut lives,
                                deferred.take().chain(page_wait.drain(..)),
                                std::mem::take(&mut held).into_iter().collect(),
                                &e,
                                dead,
                                true,
                            );
                            return Err(BatchFailure::Wave(e));
                        }
                        Ok(Some(BatchAdmission::Lane(mut lane))) => {
                            // This row joined the running wave after its cohort
                            // was admitted, so the cohort loop's call above
                            // never saw it. A lane is the one admission result
                            // that is served here: `Wait` may still be
                            // admitted later (and captured then), `Deferred`
                            // reaches `handle`, `Refused` is answered by
                            // admission.
                            self.capture_request(&method, &path, &body, &headers);
                            if let Err(e) = self.stage_batch(std::slice::from_mut(&mut lane)) {
                                self.prefix_abandon_lane(
                                    lane.slot,
                                    lane.prefix_ticket,
                                    lane.resume.prefix_slot,
                                    lane.resume.snapshot_slot,
                                );
                                note_streaming_lane_failure_to(
                                    &mut lane,
                                    &mut self.metrics,
                                    &e,
                                    &mut self.context_dead,
                                );
                                if first_error.is_none() {
                                    first_error = Some(e);
                                }
                                continue;
                            }
                            start_batch_streams(
                                std::slice::from_mut(&mut lane),
                                self.sse_keepalive,
                            );
                            // The joiner shares the running wave; price its
                            // admission against that cohort, not against one.
                            // The joiner's own prefill is one lane wide; the
                            // old `.max(1) + 1` counted an empty world as two
                            // lanes and forced every lone admission dense
                            // (`docs/440`).
                            let cohort = lives.len() + 1;
                            if let Err(e) = self.prepare_live(&mut lane, cohort) {
                                // A failure on the refused state's suffix is
                                // not this rank's answer: a fact-holding lane
                                // is adopted and the boundary plan applies
                                // it. Dropping it here would take the fact
                                // with it (review 3192).
                                self.settle_mid_wave_prepare_error(
                                    lane,
                                    e,
                                    &mut lives,
                                    &mut first_error,
                                );
                                continue;
                            }
                            admitted_here += 1;
                            self.note_gap_admit(
                                lane.slot,
                                crate::serve::round_trace::micros(
                                    admit_began,
                                    std::time::Instant::now(),
                                ),
                            );
                            let at = queued_at.unwrap_or_else(std::time::Instant::now);
                            oldest_admitted = Some(oldest_admitted.map_or(at, |old| old.min(at)));
                            if self.trace_batch {
                                serve_out!(
                                    "[ batch ] continuous admit slot {slot} prompt {} budget {} \
                                 state={} snapshot={}",
                                    lane.ids.len(),
                                    lane.budget,
                                    lane.state_slot,
                                    lane.resume.snapshot_slot
                                );
                            }
                            self.settle_mid_wave_lane(lane, &mut lives, &mut first_error);
                        }
                        Ok(Some(BatchAdmission::Deferred(job))) => {
                            deferred.reads.extend(continuation);
                            deferred.push(job);
                        }
                        Ok(Some(BatchAdmission::Wait(row))) => {
                            waiting_read = continuation;
                            // No contiguous window beside the live lanes. Keep it at
                            // the front of the retry queue and let the current wave
                            // decode; a finishing lane returns its pages.
                            page_wait.push_front(row);
                            break;
                        }
                        Ok(None) => {}
                    }
                }
            }
            self.acct(RoundSpan::Pages);
            // Lease the next page of every live pooled lane before the plan
            // decides the step. A rank that cannot fund a lane reports it; the
            // plan ends that lane on every rank at this boundary, so no rank
            // removes a lane its peers still launch (`docs/414` §5.3).
            let pool_exhausted = self.grow_planned_decode_pages(&mut lives);
            // The plan retires lanes one rank no longer holds and installs the
            // leader's timing table. Retirement runs every boundary, prefetch
            // in flight or not: this step's launches already exclude the lane,
            // and `finish_lane` fences the previous plan's successor before the
            // lane's pages are returned.
            self.acct(RoundSpan::Plan);
            let plan_clock = self.c1_trace_clock(lives.len());
            let boundary_clock = self.step_log.is_some().then(std::time::Instant::now);
            let step_plan = match self.submit_step_plan(
                &lives,
                &joining,
                boundary_step,
                !joining.is_empty(),
                &pool_exhausted,
            ) {
                Ok(plan) => plan,
                Err(e) => {
                    self.fence_all_inflight();
                    if !shutdown::requested() {
                        if let Err(sync) = self.sync_serving_stream_at(
                            "batch plan abort drain",
                            super::stall::RoundShape::default(),
                        ) {
                            serve_err!(
                                "[  warn  ] plan abort could not drain the serving stream: \
                                 {sync:#}"
                            );
                            self.context_dead = true;
                        }
                    }
                    self.promote_failed_wave(&mut held, ctx, queue, &e);
                    lives.append(&mut joining);
                    let dead = self.context_dead;
                    self.abandon_wave_and_clear(
                        &mut lives,
                        deferred.take().chain(page_wait.drain(..)),
                        std::mem::take(&mut held).into_iter().collect(),
                        &e,
                        dead,
                        true,
                    );
                    return Err(BatchFailure::Wave(e));
                }
            };
            self.note_boundary_plan(plan_clock);
            self.acct(RoundSpan::Retire);
            self.boundary_plan_us = boundary_clock.map_or(0, |start| {
                crate::serve::round_trace::micros(start, std::time::Instant::now())
            });
            // The next iteration's deferred drain is gated on *this* plan's
            // world-wide idle bit: every rank reported no live lane, so a
            // parked single-path row can own the device at the next boundary
            // without racing a live lease. Set it before any retirement or
            // `continue`, so every exit path carries the published decision.
            world_idle_before = step_plan.world_idle;
            // The step plan's checkpoint decision applies to every lane this
            // rank holds before any lane is retired or finalized, and the
            // refusals it carries are consumed here.
            self.apply_planned_refusals(&step_plan, &mut lives, &mut joining);
            self.retire_planned_lanes(&mut lives, &mut first_error, &step_plan);
            let mut planned_joining = std::mem::take(&mut joining);
            self.retire_planned_lanes(&mut planned_joining, &mut first_error, &step_plan);
            joining = planned_joining;
            // The plan has had its chance to retire a lane one rank read a
            // refused state-transfer row on. A lane whose prefill already
            // produced its last token is answered now: every rank either kept
            // it (the same success) or retired it (the same typed world
            // refusal). Finishing it before the plan answered this socket
            // while the peers answered the retirement.
            self.sweep_done_lanes(&mut lives, &mut first_error);
            // Publish verified, world-agreed prompt prefixes right after prefill
            // on pooled boots so concurrent waves share the immutable head pages
            // immediately while the publishing lane keeps decoding.
            self.publish_early_prefill_prefixes(&mut lives);
            // A lone speculative lane's successor page, funded from the
            // plan's world-minimum free count so every rank grows the same
            // page row or none (#998). Retirements above only return pages.
            self.prefund_planned_c1_successor(
                &mut lives,
                joining.len(),
                &step_plan,
                &pool_exhausted,
            );
            if !stale_resync {
                boundary_step = boundary_step.saturating_add(1);
            }
            // Every admitted joiner advances within one modeled stall
            // budget. If no lane is decoding, the drained fast path runs
            // every stored ladder whole, exactly as a wave would.
            self.acct(RoundSpan::Prefill);
            if ctx.is_some() {
                if let Err(e) = self.prefill_joiner_turns(
                    &mut joining,
                    &mut lives,
                    &step_plan,
                    &mut first_error,
                ) {
                    self.fence_all_inflight();
                    if !shutdown::requested() {
                        if let Err(sync) = self.sync_serving_stream_at(
                            "batch prefill abort drain",
                            super::stall::RoundShape::default(),
                        ) {
                            serve_err!(
                                "[  warn  ] prefill abort could not drain the serving stream: \
                                 {sync:#}"
                            );
                            self.context_dead = true;
                        }
                    }
                    self.promote_failed_wave(&mut held, ctx, queue, &e);
                    lives.append(&mut joining);
                    let dead = self.context_dead;
                    self.abandon_wave_and_clear(
                        &mut lives,
                        deferred.take().chain(page_wait.drain(..)),
                        std::mem::take(&mut held).into_iter().collect(),
                        &e,
                        dead,
                        true,
                    );
                    return Err(BatchFailure::Wave(e));
                }
            }
            self.acct(RoundSpan::Loop);
            trace_continuous_cohort(
                self.self_test.as_ref().is_some_and(|state| state.armed()),
                lives.len(),
                admitted_here,
                queued_before,
                oldest_admitted,
                std::time::Instant::now(),
            );

            // A world's wave ends only when every rank reports no lane. A rank
            // that already drained (or lost its only lane) keeps posting empty
            // reports until this boundary, so its peers never wait out the
            // board timeout for a rank that silently left the wave. The reports
            // still matter while it waits: a peer's lane missing from this
            // rank's set is the retirement the plan applies there.
            //
            // The promised join is tested by `finish_wave`, not by a separate
            // read: the withdrawal of this rank's live count and the join list
            // are one critical section. A join the front classified before
            // this point keeps this rank in the loop for the next boundary
            // (only a boundary can adopt it); one classified after it sees
            // zero live lanes and is the next initial wave. A stale `set_live`
            // from the top of this iteration therefore cannot strand
            // `leave_wave`.
            self.acct(RoundSpan::FinishWave);
            if wave_is_idle(
                self.world,
                lives.is_empty()
                    && joining.is_empty()
                    && held.is_empty()
                    && page_wait.is_empty()
                    && self.prepared_joins.is_empty(),
                step_plan.world_idle,
            ) {
                if ctx.is_none_or(|ctx| ctx.admission.finish_wave(ctx.rank)) {
                    break;
                }
                continue;
            }

            if lives.is_empty() {
                // No local launch ran, so this iteration is not a peer decode
                // round whatever the other ranks did. Move one bounded slice
                // as uncredited drain progress: the ticket advances, but an
                // empty local loop can never inflate `slices`/`peer_rounds`.
                self.advance_host_return_uncredited(&lives);
                // No active work and no queued job this boundary: return to the
                // outer admission loop. Deferred non-batch work is handled below.
                // A parked row is not "no work": with no live lane its window
                // fits at page 0, so the loop above admits it before this check.
                if let Some(ctx) = ctx {
                    if !joining.is_empty() {
                        // A joining lane is still prefilling. Its next chunk is
                        // the work of the next boundary; there is no decode set
                        // to launch yet.
                        continue;
                    }
                    if !self.prepared_joins.is_empty() {
                        // A proposal is still waiting for the board to name it.
                        // The next boundary is where that decision is made.
                        continue;
                    }
                    // The wave ends on **one** decision: the step plan's
                    // `world_idle` (every rank reported no lane). This rank's
                    // empty `lives` is only its own view. Leaving here while a
                    // peer still holds a lane started wave N+1 on one rank and
                    // consumed the plan key the peers still needed: the peer
                    // group waited out the 30 s plan timeout and the continuous
                    // front stopped (acceptance replay, wave 32).
                    //
                    // A promised join is the other reason to stay: the
                    // withdrawal and the join test are atomic in
                    // `finish_wave`, so a join the front classifies afterwards
                    // is the next initial wave, not a cohort this rank can no
                    // longer adopt.
                    let may_leave = ctx.admission.finish_wave(ctx.rank);
                    if !may_leave || !step_plan.world_idle {
                        continue;
                    }
                    // Every rank is empty and no join is promised: hand queued
                    // tagged jobs back so every rank leaves together and the
                    // outer loop can form the next initial wave. A canceled
                    // lane is never admitted and its client is gone.
                    while let Some(job) = held.pop_front() {
                        let canceled = job.wave.is_some_and(|tag| {
                            ctx.admission
                                .is_canceled(crate::continuous::LaneKey::new(tag.id, tag.lane))
                        });
                        if canceled {
                            drop(job.stream);
                        } else {
                            queue.push(job.enqueued_at, job);
                        }
                    }
                    break;
                }
                if self.world {
                    // A peer still holds a lane: keep the plan cadence.
                    continue;
                }
                if drain_empty_wave(self.deterministic, &mut held, page_wait.is_empty(), queue) {
                    break;
                }
                continue;
            }
            self.acct(RoundSpan::Loop);
            // Growth is planned at the boundary: `grow_planned_decode_pages`
            // (below, before `submit_step_plan`) leases the pages the step needs
            // while `self.cached` is still live, so its idle-prefix eviction is
            // real and the set of lanes to end is a world decision. The decode
            // hook after the take remains for the single-request paths, which
            // have no step plan, and is a no-op for planned lanes.
            // A decode-step failure abandons the wave. `decode_or_abandon`
            // owns that seam: release every lane still live, answer its client
            // and every row still waiting, or the pinned prefix and reserved
            // snapshot row outlive the failure and the next request answers
            // `page_lease_busy` or `snapshot_capacity` until restart. The
            // cleanup fields are moved out and restored so the decode closure
            // can borrow `self` without aliasing them.
            if ctx.is_some() {
                self.metrics.step_stall_us.observe(
                    boundary_started.elapsed().as_micros() as f64,
                    &STEP_STALL_BUCKETS_US,
                );
                self.metrics.step_prefill_turns.observe(
                    self.prefill_launches
                        .saturating_sub(boundary_prefill_before) as f64,
                    &STEP_PREFILL_TURN_BUCKETS,
                );
            }
            // The single-lane speculative round prepares the *next* boundary
            // while this one runs. That is only the next boundary when no
            // joiner is being adopted and the step counter actually advanced;
            // otherwise the round keeps today's post-sync board order.
            self.spec_next_step = None;
            self.spec_next_pool.clear();
            // `world_join_pending`, not the pre-boundary sample: the step is
            // an input of the lone lane's pipelining vote (#998).
            if !stale_resync && joining.is_empty() && !self.world_join_pending {
                self.spec_next_step = Some(boundary_step);
                self.spec_next_pool = pool_exhausted.clone();
            }
            let context_dead = self.context_dead;
            // Reset the one gauge that the former temporary `Metrics`
            // overwrote unconditionally, then run the decode step directly
            // on `self` without constructing, moving, merging, and dropping
            // a ~34 KiB `Metrics::default()` on every decode step.
            self.metrics.decode_step_lanes = 0;
            let step_result = self.decode_step_and_fence(&mut lives, trace_step);
            let done = match step_result {
                Ok(done) => done,
                Err(error) => {
                    // The abort answers every lane; a round a lane still
                    // owes its client goes out first, as it does when
                    // publication is inline.
                    if let Err(e) = self.settle_owed_publications(&mut lives) {
                        serve_err!(
                            "[  warn  ] a deferred publication failed before the \
                             wave abort: {e:#}"
                        );
                    }
                    let mut released = Vec::new();
                    let Err(error) = decode_or_abandon_releasing(
                        |_| Err(error),
                        &mut lives,
                        &mut joining,
                        &mut deferred,
                        &mut held,
                        ctx.map(|ctx| ctx.admission),
                        queue,
                        &mut self.cached,
                        &mut self.reserved_snapshots,
                        &mut self.prefix_hook,
                        &mut self.metrics,
                        context_dead,
                        &self.cors_origins,
                        &mut released,
                    ) else {
                        unreachable!("decode_or_abandon called with Err always returns Err");
                    };
                    self.retire_p2p_pinned_entries(&released);
                    drop(released);
                    // `abandon_wave` already requeued the promoted held
                    // rows and returned every other lane's pin and
                    // reservation. The prepared proposals are still here:
                    // requeue the promoted cohort's, retire the rest.
                    self.promote_failed_wave(&mut held, ctx, queue, &error);
                    for prepared in std::mem::take(&mut self.prepared_joins) {
                        self.retire_prepared_join(prepared, &format!("{error:#}"));
                    }
                    self.host_restore_abort_all();
                    self.clear_abandoned_lanes(&mut lives);
                    return Err(BatchFailure::Wave(error));
                }
            };
            trace_step += 1;
            // A lane-local failure waits for the next boundary plan on a
            // multi-rank world (`settle_decoded_lanes` parks it in
            // `joining`); answering it here would write this rank's cause
            // while its peers write the plan's terminal.
            self.settle_decoded_lanes(done, &mut lives, &mut joining, &mut first_error);
            // One bounded host-return slice at most, on a real local round
            // that just launched and finished. `trace_step` is the existing
            // monotonic launch counter; the tier credits a peer round only
            // on a distinct token, so the receipt cannot count scheduler
            // iterations twice. The slice is fenced before this returns.
            self.advance_host_return(trace_step as u64, &lives);
        }
        // A prepared join the wave never named cannot outlive it: its client
        // is answered with the wave's typed end rather than left connected.
        for prepared in std::mem::take(&mut self.prepared_joins) {
            self.retire_prepared_join(prepared, "the continuous wave ended");
        }
        // Non-completions and image requests cannot share a batched decode. They
        // run on the single path once the active lanes have drained.
        self.run_deferred(&mut deferred, &mut first_error);
        // Deterministic mode never admits into a running wave: the no-live-lane
        // branch above requeues held jobs (with their original arrival stamp)
        // before breaking, and the outer dispatch forms the next wave. This
        // assertion pins that no page-parked row can exist on that path.
        if self.deterministic {
            debug_assert!(
                page_wait.is_empty(),
                "deterministic mode forces --admission wave, so nothing can be page-waiting"
            );
        }
        let decode_us = decode_start.elapsed().as_micros() as u64;
        if super::profile_prefill_enabled() {
            serve_out!(
                "[ batchprof ] admit_us={admit_us} stage_us={stage_us} prepare_us={prepare_us} \
                 decode_us={decode_us} total_us={}",
                batch_start.elapsed().as_micros()
            );
        }
        match first_error {
            Some(e) => Err(BatchFailure::Lane(e)),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_json_preserves_unicode_and_parser_diagnostics() {
        let body = r#"{"content":"é\uD834\uDD1E","tool":"read"}"#;
        let req = parse_batch_json(body.as_bytes()).unwrap();
        assert_eq!(req["content"], "é\u{1D11E}");
        for bytes in [
            &b"{\n\"content\":\"\xff\"}"[..],
            br#"{"content":"\uD800"}"#,
            br#"{"content":"ok"} garbage"#,
        ] {
            let original = serde_json::from_slice::<serde_json::Value>(bytes).unwrap_err();
            assert_eq!(
                parse_batch_json(bytes).unwrap_err().to_string(),
                original.to_string()
            );
        }
    }

    #[test]
    fn compact_shared_req_preserves_control_fields_and_respects_capture() {
        let req = serde_json::json!({
            "model": "dsv41",
            "messages": [{"role": "user", "content": "very long prompt"}],
            "input": [{"role": "user", "content": "responses input"}],
            "images": ["data:image/png;base64,AAAA"],
            "prompt": "raw prompt",
            "instructions": "system instructions",
            "audio": "base64audio",
            "stream": true,
            "max_tokens": 512,
            "temperature": 0.6,
            "top_p": 0.95,
            "stop": ["END", "HALT"],
            "ignore_eos": false,
            "thinking": true,
            "tool_choice": "auto",
            "tools": [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}]
        });

        let compact = compact_shared_req(req.clone(), false);
        let keys: Vec<_> = compact
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys,
            [
                "model",
                "stream",
                "max_tokens",
                "temperature",
                "top_p",
                "stop",
                "ignore_eos",
                "thinking",
                "tool_choice",
                "tools"
            ]
        );
        for dropped in [
            "messages",
            "input",
            "images",
            "prompt",
            "instructions",
            "audio",
        ] {
            assert!(
                compact.get(dropped).is_none(),
                "{dropped} should be dropped when capture is off"
            );
        }
        assert_eq!(stop_strings(&compact), stop_strings(&req));
        assert_eq!(
            format!(
                "{:?}",
                crate::serve_log::RequestShape::from_body("chat-completions", &compact, None)
            ),
            format!(
                "{:?}",
                crate::serve_log::RequestShape::from_body("chat-completions", &req, None)
            )
        );
        assert_eq!(compact.get("tools"), req.get("tools"));
        assert_eq!(compact.get("thinking"), req.get("thinking"));

        // Capture-enabled boots keep the full payload intact for replay bundles.
        let full = compact_shared_req(req.clone(), true);
        assert_eq!(full.as_ref(), &req);
        assert_eq!(full.to_string(), req.to_string());
        for value in [serde_json::Value::Null, serde_json::json!(["messages"])] {
            assert_eq!(compact_shared_req(value.clone(), false).as_ref(), &value);
        }
    }

    #[test]
    fn lpt_worksteal_order_balances_skewed_heads_across_ranks_and_visits_all_lanes() {
        // 4 heavy requests sitting at congruent indices [0, 4, 8, 12] (worst
        // case for static `idx % 4 == rank`) plus 12 short requests.
        let mut sizes = [128usize; 16];
        for (k, &idx) in [0usize, 4, 8, 12].iter().enumerate() {
            sizes[idx] = 400_000 - k * 10_000;
        }
        let mut first_picks = Vec::new();
        for rank in 0..4 {
            let order = lpt_worksteal_order(sizes.len(), rank, 4, |i| sizes[i]);
            assert_eq!(order.len(), sizes.len());
            first_picks.push(order[0]);
            // Every rank probes all 4 heavy lanes first (rotated by rank), then
            // steals all remaining lanes in descending-size, ascending-index order.
            let mut heavy = order[..4].to_vec();
            heavy.sort_unstable();
            assert_eq!(heavy, vec![0, 4, 8, 12]);
            let mut all = order.clone();
            all.sort_unstable();
            assert_eq!(all, (0..16).collect::<Vec<_>>());
        }
        // Each rank starts on a distinct heaviest lane -> zero initial contention.
        assert_eq!(first_picks, vec![0, 4, 8, 12]);

        // Edge cases: empty, single lane, fewer lanes than degree.
        assert!(lpt_worksteal_order(0, 0, 4, |_| 0).is_empty());
        assert_eq!(lpt_worksteal_order(1, 2, 4, |_| 10), vec![0]);
        let two = [10usize, 500];
        assert_eq!(lpt_worksteal_order(2, 0, 4, |i| two[i]), vec![1, 0]);
        assert_eq!(lpt_worksteal_order(2, 1, 4, |i| two[i]), vec![0, 1]);
        assert_eq!(lpt_worksteal_order(2, 2, 4, |i| two[i]), vec![1, 0]);
    }

    #[test]
    fn pre_prepare_authorized_matches_check_batch_access_across_protocols() {
        let keys = super::super::api_keys::ApiKeys::from_plain("alpha");
        assert!(pre_prepare_authorized(None, WireProtocol::Chat, ""));
        assert!(pre_prepare_authorized(
            Some(&keys),
            WireProtocol::Chat,
            "Authorization: Bearer alpha\r\n"
        ));
        assert!(!pre_prepare_authorized(
            Some(&keys),
            WireProtocol::Chat,
            "Authorization: Bearer beta\r\n"
        ));
        assert!(!pre_prepare_authorized(
            Some(&keys),
            WireProtocol::Chat,
            "X-Api-Key: alpha\r\n"
        ));
        assert!(pre_prepare_authorized(
            Some(&keys),
            WireProtocol::Messages,
            "x-api-key: alpha\r\n"
        ));
        assert!(pre_prepare_authorized(
            Some(&keys),
            WireProtocol::Messages,
            "authorization: Bearer alpha\r\n"
        ));
        assert!(!pre_prepare_authorized(
            Some(&keys),
            WireProtocol::Messages,
            "x-api-key: beta\r\n"
        ));
        assert!(pre_prepare_authorized(
            Some(&keys),
            WireProtocol::Responses,
            "Authorization: Bearer alpha\r\n"
        ));
        assert!(!pre_prepare_authorized(
            Some(&keys),
            WireProtocol::Responses,
            ""
        ));
    }

    #[test]
    fn pre_prepare_with_api_keys_caches_authorized_and_skips_unauthorized() {
        let keys = std::sync::Arc::new(super::super::api_keys::ApiKeys::from_plain("alpha"));
        let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        let path = "/v1/chat/completions";
        let body = br#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#;

        let mut follower = crate::serve::tests::replay_serving(false, &[], false);
        follower.world = true;
        follower.rank = 1;
        follower.test_world = Some(std::sync::Arc::clone(&world));
        follower.api_keys = Some(std::sync::Arc::clone(&keys));

        // 1. Authorized request pre-prepares into BatchPrepCache and rank 0 consumes Hit + sets conn.token.
        let ok_headers = "X-Ember-Request-Stamp: 1.a07001\r\nAuthorization: Bearer alpha\r\n";
        pre_prepare_batch_lane_for_cache(&follower, "POST", path, body, ok_headers);
        let crate::rank_group::BatchPrepTicket::Hit(shared) =
            world.batch_prep().acquire(("1.a07001".into(), path.into()))
        else {
            panic!("authorized request must publish to BatchPrepCache");
        };

        let mut leader = crate::serve::tests::replay_serving(false, &[], false);
        leader.world = true;
        leader.rank = 0;
        leader.test_world = Some(std::sync::Arc::clone(&world));
        leader.api_keys = Some(std::sync::Arc::clone(&keys));
        let (mut conn_ok, _client_ok) = crate::serve::tests::pair();
        let lane = prepare_batch_lane(&mut leader, &mut conn_ok, ok_headers, body, path)
            .expect("authorized request admits cleanly");
        assert!(std::sync::Arc::ptr_eq(&lane.req, &shared.req));
        assert!(
            conn_ok.token.is_some(),
            "check_batch_access still binds token"
        );

        // 2. Unauthorized request must NOT enter BatchPrepCache and must fail with 401 on admission.
        let bad_headers = "X-Ember-Request-Stamp: 1.a07002\r\nAuthorization: Bearer beta\r\n";
        pre_prepare_batch_lane_for_cache(&follower, "POST", path, body, bad_headers);
        // If `pre_prepare_batch_lane_for_cache` bypassed auth and inserted an entry,
        // `try_claim_shard` would return `None` here.
        assert!(
            world
                .batch_prep()
                .try_claim_shard(("1.a07002".into(), path.into()))
                .is_some(),
            "unauthorized request must not pollute BatchPrepCache"
        );
        let (mut conn_bad, _client_bad) = crate::serve::tests::pair();
        assert!(
            prepare_batch_lane(&mut leader, &mut conn_bad, bad_headers, body, path).is_none(),
            "unauthorized request must still be rejected by check_batch_access"
        );
    }

    #[test]
    fn tp_shard_expands_continuation_before_publishing_to_all_ranks() {
        use crate::serve::tests::{pair, replay_serving, run_handle_request_raw};
        use serde_json::json;
        let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        let path = "/v1/chat/completions";
        let mut shard = replay_serving(false, &[1], true);
        shard.cache_now_override = Some(100);
        let system = json!({"role":"system","content":"shared institutional repo map"});
        let user = json!({"role":"user","content":"inspect cache eviction"});
        let created = run_handle_request_raw(
            &mut shard,
            "POST",
            "/v1/continuations",
            serde_json::to_vec(&json!({
                "name":"repo", "messages":[system], "cache_salt":"team-a", "ttl_secs":1
            }))
            .unwrap(),
            "",
        );
        assert!(created.starts_with("HTTP/1.1 201 Created"), "{created}");
        let full = json!({"messages":[system,user], "cache_salt":"team-a", "max_tokens":1});
        let expected = chat_input(&shard, &shard.tokenizer, &full, path).unwrap();
        shard.world = true;
        shard.rank = 1;
        shard.test_world = Some(std::sync::Arc::clone(&world));
        let delta = serde_json::to_vec(&json!({
            "continuation_id":"repo", "messages":[user], "max_tokens":1
        }))
        .unwrap();
        // The preparing rank is already past expiry, but the request was
        // stamped on the last live millisecond by the world front.
        shard.cache_now_override = Some(1200);
        let headers = "X-Ember-Request-Stamp: 1.c001\r\nX-Ember-Continuation-Clock-Ms: 1099\r\n";
        pre_prepare_batch_lane_for_cache(&shard, "POST", path, &delta, headers);
        for rank in 0..4 {
            let mut s = replay_serving(false, &[1], true);
            s.world = true;
            s.rank = rank;
            s.test_world = Some(std::sync::Arc::clone(&world));
            let (mut conn, _client) = pair();
            let lane = prepare_batch_lane(&mut s, &mut conn, headers, &delta, path).unwrap();
            assert_eq!(lane.input.ids, expected.ids);
            assert_eq!(lane.input.cache_salt, expected.cache_salt);
            assert!(lane.req.get("continuation_id").is_none());
        }

        // An expired anchor must leave admission to the normal typed refusal,
        // even when the user delta is independently renderable.
        shard.cache_now_override = Some(100);
        let expired = "X-Ember-Request-Stamp: 1.c002\r\nX-Ember-Continuation-Clock-Ms: 1100\r\n";
        pre_prepare_batch_lane_for_cache(&shard, "POST", path, &delta, expired);
        let (mut conn, _client) = pair();
        assert!(prepare_batch_lane(&mut shard, &mut conn, expired, &delta, path).is_none());
    }

    #[test]
    fn pre_prepare_and_leader_share_grammar_lanes_across_four_tp_ranks() {
        const TOK_JSON: &str = r#"{
            "version": "1.0",
            "decoder": {"type": "ByteLevel"},
            "model": {
                "type": "BPE",
                "vocab": {
                    "{": 0, "}": 1, "\"": 2, ":": 3, "a": 4, "1": 5, "2": 6, "<eos>": 7
                },
                "merges": []
            },
            "added_tokens": [{"id": 7, "content": "<eos>", "special": true}]
        }"#;
        let engine =
            ember_core::grammar::GrammarEngine::from_tokenizer_json(TOK_JSON.as_bytes(), 7, 1)
                .expect("grammar engine");
        let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        let path = "/v1/chat/completions";
        let body = serde_json::to_vec(&serde_json::json!({
            "messages": [{"role": "user", "content": "emit json"}],
            "max_tokens": 8,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "pick",
                    "schema": {
                        "type": "object",
                        "properties": {"a": {"enum": [1, 2]}},
                        "required": ["a"],
                        "additionalProperties": false
                    }
                }
            }
        }))
        .unwrap();

        let make_rank = |rank: usize| {
            let mut s = crate::serve::tests::replay_serving(false, &[], false);
            s.world = true;
            s.rank = rank;
            s.test_world = Some(std::sync::Arc::clone(&world));
            s.grammar = Some(crate::grammar_serve::GrammarBoot {
                engine: engine.clone(),
                mask_words: 1,
            });
            s
        };

        // 1. Sharded `pre_prepare_batch_lane_for_cache` publishes grammar lanes
        //    so all 4 ranks consume Hits sharing `req` and `ids`.
        let pre_headers = "X-Ember-Request-Stamp: 1.f001\r\n";
        assert!(RequestStamp::from_headers(pre_headers)
            .witness_key()
            .is_some());
        let pre_rank = make_rank(1);
        pre_prepare_batch_lane_for_cache(&pre_rank, "POST", path, &body, pre_headers);
        let mut pre_lanes = Vec::with_capacity(4);
        for rank in 0..4 {
            let mut s = make_rank(rank);
            let (mut conn, _client) = crate::serve::tests::pair();
            pre_lanes.push(
                prepare_batch_lane(&mut s, &mut conn, pre_headers, &body, path)
                    .expect("pre-prepared grammar lane admits"),
            );
        }
        let first_mask = pre_lanes[0]
            .input
            .grammar
            .as_ref()
            .expect("grammar lane")
            .launch_mask()
            .to_vec();
        assert!(
            pre_lanes[0].req.get("messages").is_some(),
            "grammar lane retains request payload identically to prepare_batch_lane_local"
        );
        for lane in &pre_lanes[1..] {
            assert!(std::sync::Arc::ptr_eq(&lane.req, &pre_lanes[0].req));
            assert!(std::sync::Arc::ptr_eq(
                &lane.input.ids,
                &pre_lanes[0].input.ids
            ));
            assert_eq!(
                lane.input
                    .grammar
                    .as_ref()
                    .expect("grammar lane")
                    .launch_mask(),
                first_mask.as_slice()
            );
        }

        // 2. Single-lane Leader (`prepare_batch_lane` without pre-prepare)
        //    publishes grammar lanes for the 3 followers instead of `Uncached`.
        let lead_headers = "X-Ember-Request-Stamp: 1.f002\r\n";
        assert!(RequestStamp::from_headers(lead_headers)
            .witness_key()
            .is_some());
        let mut leader_lanes = Vec::with_capacity(4);
        for rank in 0..4 {
            let mut s = make_rank(rank);
            let (mut conn, _client) = crate::serve::tests::pair();
            leader_lanes.push(
                prepare_batch_lane(&mut s, &mut conn, lead_headers, &body, path)
                    .expect("leader/follower grammar lane admits"),
            );
        }
        for lane in &leader_lanes[1..] {
            assert!(std::sync::Arc::ptr_eq(&lane.req, &leader_lanes[0].req));
            assert!(std::sync::Arc::ptr_eq(
                &lane.input.ids,
                &leader_lanes[0].input.ids
            ));
            assert_eq!(
                lane.input
                    .grammar
                    .as_ref()
                    .expect("grammar lane")
                    .launch_mask(),
                first_mask.as_slice()
            );
        }

        // 3. Advancing two ranks' grammar lanes independently produces zero cross-talk.
        let mut g0 = leader_lanes[0].input.grammar.take().unwrap();
        let mut g1 = leader_lanes[1].input.grammar.take().unwrap();
        g0.advance(&[0, 2, 4, 2, 3, 5, 1]).unwrap();
        assert!(g0.complete);
        assert!(!g1.complete);
        g1.advance(&[0, 2, 4, 2, 3, 6, 1]).unwrap();
        assert!(g1.complete);
    }
}
