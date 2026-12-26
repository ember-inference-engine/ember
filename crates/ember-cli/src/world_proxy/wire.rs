//! Client wire handling: request and response types, the head and body
//! readers, response parsing, and the JSON error writers.

use super::*;
#[cfg(test)]
pub(super) fn handle(
    mut client: TcpStream,
    ports: &[u16],
    world: &RankWorld,
) -> anyhow::Result<()> {
    let _ = client.set_read_timeout(Some(Duration::from_secs(60)));
    let request = match read_request(&mut client) {
        Ok(request) => request,
        Err(e) => {
            write_json_error(&mut client, 400, "bad_request", &e.to_string());
            return Ok(());
        }
    };
    handle_parsed(&mut client, request, ports, world)
}

/// Answer one already-parsed request. Non-generation routes and a direct
/// client keep the original one-request path; a world-front wave is dispatched
/// by [`dispatch_wave`] instead.
#[cfg_attr(target_os = "linux", allow(dead_code))]
pub(super) fn handle_parsed(
    client: &mut TcpStream,
    request: Request,
    ports: &[u16],
    world: &RankWorld,
) -> anyhow::Result<()> {
    let _ = handle_parsed_with_keep_alive(client, request, ports, world, false)?;
    Ok(())
}

fn write_client_reply(
    client: &mut TcpStream,
    raw: &[u8],
    is_head: bool,
    keep_alive: bool,
) -> anyhow::Result<bool> {
    if keep_alive {
        if let Some(rewritten) = super::keep_alive::rewrite_buffered_response(raw, is_head) {
            client.write_all(&rewritten)?;
            client.flush()?;
            return Ok(true);
        }
    }
    client.write_all(raw)?;
    client.flush()?;
    Ok(false)
}

/// Answer one already-parsed request, optionally preserving an HTTP/1.1
/// persistent connection when `keep_alive` is true and a clean, exact-length
/// reply was written. Returns `Ok(true)` iff the socket may be recycled.
pub(super) fn handle_parsed_with_keep_alive(
    client: &mut TcpStream,
    request: Request,
    ports: &[u16],
    world: &RankWorld,
    keep_alive: bool,
) -> anyhow::Result<bool> {
    handle_parsed_with_control_timeout(
        client,
        request,
        ports,
        world,
        keep_alive,
        CONTROL_REQUEST_TIMEOUT,
    )
}

/// Whether an unknown public route must answer `401 Unauthorized` before `404`
/// so unauthenticated probes cannot enumerate routes when `--api-key` is set
/// (matching `serve/handle.rs`).
fn front_auth_required_and_missing(world: &RankWorld, request: &Request) -> bool {
    let Some(Some(keys)) = world.request_auth() else {
        return false;
    };
    if crate::serve::self_test::internal_request_pairs(
        world.self_test().map(AsRef::as_ref),
        &request.headers,
    ) {
        return false;
    }
    let presented = request
        .headers
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case("authorization"))
        .and_then(|(_, v)| v.strip_prefix("Bearer ").map(str::trim));
    presented.and_then(|token| keys.check(token)).is_none()
}

fn write_control_forward_error(
    client: &mut TcpStream,
    is_head: bool,
    failed_code: &str,
    context: &str,
    err: ControlForwardError,
) {
    match err {
        ControlForwardError::ClientDisconnected => {}
        ControlForwardError::Timeout { rank, detail } => {
            serve_err!(
                "[  warn  ] Non-generation control request {context} timed out on rank {rank}: \
                 {detail}; failing only this request (world stays up)"
            );
            let msg = format!("rank {rank} timed out answering {context}: {detail}");
            let body = rank_world_error_body("control_request_timeout", &msg);
            if is_head {
                write_json_head(client, 504, &body);
            } else {
                write_json_body(client, 504, &body);
            }
        }
        ControlForwardError::Failed { rank, detail } => {
            serve_err!(
                "[  warn  ] Non-generation control request {context} failed on rank {rank}: \
                 {detail}; failing only this request (world stays up)"
            );
            let body = rank_world_error_body(failed_code, &detail);
            if is_head {
                write_json_head(client, 502, &body);
            } else {
                write_json_body(client, 502, &body);
            }
        }
    }
}

pub(super) fn handle_parsed_with_control_timeout(
    client: &mut TcpStream,
    request: Request,
    ports: &[u16],
    world: &RankWorld,
    keep_alive: bool,
    control_timeout: Duration,
) -> anyhow::Result<bool> {
    if crate::serve::shutdown::requested() {
        write_json_error(
            client,
            503,
            crate::serve::shutdown::CODE,
            crate::serve::shutdown::MESSAGE,
        );
        return Ok(false);
    }
    if let Some(reason) = world.abort_reason() {
        // The world is gone. A probe gets the failed-health document for the
        // whole window, and every other route (including `/metrics`, which has
        // no rank left to answer it) the retryable abort answer.
        let route = request.path.split('?').next().unwrap_or(&request.path);
        if let Some(raw) = (route == "/health")
            .then(|| {
                health::failed_reply(
                    &request.method,
                    &reason,
                    world.abort_wave(),
                    world.drain().active_requests(),
                    world.drain().oldest_request_age_ms(),
                    world.self_test().map(|state| state.as_ref()),
                )
            })
            .flatten()
        {
            client.write_all(&raw)?;
            client.flush()?;
            return Ok(false);
        }
        write_abort_json_error(client, "rank_world_aborted", &reason);
        return Ok(false);
    }
    let route_base = request.path.split('?').next().unwrap_or(&request.path);
    let is_head = request.method == "HEAD";
    if route_base == crate::serve::drain::ADMIN_PATH {
        // Normally intercepted in `finish_accepted_request`; keep the exact
        // same front-door answer if `handle_parsed` is called directly.
        let authorization = request
            .headers
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case("authorization"))
            .map(|(_, value)| value.as_str());
        let answer = world.drain().admin(&request.method, authorization);
        let mut raw = crate::serve::drain::http_response(&answer, "").into_bytes();
        if is_head {
            raw.truncate(super::find_header_end(&raw).map_or(raw.len(), |end| end + 4));
        }
        return write_client_reply(client, &raw, is_head, keep_alive);
    }
    if route_base.starts_with("/internal/") {
        // Rank diagnostics are not a public surface: they differ by rank by
        // construction, and a client must not be able to make the world abort by
        // requesting one.
        let body =
            crate::serve::openai_error("no such route", "invalid_request_error", "not_found");
        let raw = format_json_response(404, &body, None, is_head);
        return write_client_reply(client, raw.as_bytes(), is_head, keep_alive);
    }
    // Validate the canonical public route and HTTP method at the world front
    // before touching any rank. Unknown routes answer 404 (or 401 when API keys
    // are configured and missing) and disallowed methods answer 405 + `Allow`
    // immediately with zero rank traffic.
    let canonical = crate::serve::canonical_route_cow(route_base);
    let Some(allow) = crate::serve::allowed_methods(canonical.as_ref()) else {
        if front_auth_required_and_missing(world, &request) {
            let body = crate::serve::openai_error(
                "missing or wrong bearer token",
                "invalid_request_error",
                "unauthorized",
            );
            let raw = format_json_response(401, &body, None, is_head);
            return write_client_reply(client, raw.as_bytes(), is_head, keep_alive);
        }
        let body =
            crate::serve::openai_error("no such route", "invalid_request_error", "not_found");
        let raw = format_json_response(404, &body, None, is_head);
        return write_client_reply(client, raw.as_bytes(), is_head, keep_alive);
    };
    let has_origin = request
        .headers
        .iter()
        .any(|(name, _)| name.eq_ignore_ascii_case("origin"));
    let cors_preflight = request.method == "OPTIONS" && has_origin;
    if !cors_preflight && !crate::serve::method_allowed(allow, &request.method) {
        let raw = format!(
            "HTTP/1.1 405 Method Not Allowed\r\nAllow: {allow}\r\nContent-Length: 0\r\n\
             Connection: close\r\n\r\n"
        );
        return write_client_reply(client, raw.as_bytes(), false, keep_alive);
    }
    // During the boot self-test the four rank fronts can straddle the
    // Running/Ok transition at one poll (one answers `200`, another the
    // starting `503`). A forwarded health poll would make that a status
    // disagreement and abort the world, so the world front answers its own
    // process state until the test is ok. After `Ok`, every rank front reads
    // the same shared phase before answering, and the merged body is
    // forwarded as usual.
    if matches!(request.method.as_str(), "GET" | "HEAD") && canonical == "/health" {
        if let Some(answer) =
            crate::serve::self_test::health_answer(world.self_test().map(AsRef::as_ref))
        {
            let mut raw = crate::serve::drain::http_response(&answer, "").into_bytes();
            if is_head {
                raw.truncate(super::find_header_end(&raw).map_or(raw.len(), |end| end + 4));
            }
            return write_client_reply(client, &raw, is_head, keep_alive);
        }
    }
    // CORS preflight (`OPTIONS` + `Origin` on a known public route) is pure
    // read-only metadata governed by `--cors-origin` on rank 0; forward only to
    // rank 0 with bounded timeout and never abort the world on failure.
    if cors_preflight {
        let Some(&port0) = ports.first() else {
            let raw = format!(
                "HTTP/1.1 405 Method Not Allowed\r\nAllow: {allow}\r\nContent-Length: 0\r\n\
                 Connection: close\r\n\r\n"
            );
            return write_client_reply(client, raw.as_bytes(), false, keep_alive);
        };
        match inner_request_control(port0, &request, control_timeout, Some(client)) {
            Ok(response) => return write_client_reply(client, &response.raw, false, keep_alive),
            Err(err) => {
                write_control_forward_error(
                    client,
                    false,
                    "rank_request_failed",
                    &format!("OPTIONS {route_base}"),
                    err,
                );
                return Ok(false);
            }
        }
    }
    let metrics = canonical == "/metrics";
    let session_delete_route = route_base.starts_with("/v1/sessions/");
    if session_delete_route {
        // Explicit dead-session KV reclamation (`DELETE /v1/sessions/{id}`) fans
        // out to every rank: under DP-EP only the owning rank returns 204 while
        // peers return 404 (and under TP every rank frees it and returns 204).
        // Aggregate cleanly without treating 204 vs 404 as rank divergence.
        let mut request = request;
        if let Err(e) = prepare_rank_request(&mut request, world, None) {
            write_json_error(client, 400, "bad_request", &e);
            return Ok(false);
        }
        match forward_all_control(ports, &request, control_timeout, Some(client)) {
            Ok(responses) => {
                let chosen = aggregate_session_delete_responses(&responses);
                return write_client_reply(client, &chosen.raw, is_head, keep_alive);
            }
            Err(err) => {
                write_control_forward_error(
                    client,
                    is_head,
                    "rank_request_failed",
                    "session delete",
                    err,
                );
                return Ok(false);
            }
        }
    }
    let tokenize_route = matches!(canonical.as_ref(), "/tokenize" | "/detokenize");
    if metrics || tokenize_route || canonical == "/v1/ember/digest" {
        // TP ranks see every lane, so their existing rank-0 document is the
        // world document. DP-EP ranks own disjoint conversations: their
        // cached snapshots must be merged, while the digest and pure-CPU
        // `/tokenize` + `/detokenize` routes forward directly to rank 0 so 4
        // ranks never duplicate CPU tokenization or block behind waves.
        let response = if metrics
            && ports.len() > 1
            && world.parallelism().is_dp_ep()
            && matches!(request.method.as_str(), "GET" | "HEAD")
            && !super::metrics::has_unsupported_explicit_format(&request)
        {
            super::metrics::forward(&request, ports, control_timeout, Some(client))
        } else if let Some(&port0) = ports.first() {
            inner_request_control(port0, &request, control_timeout, Some(client))
                .map(|response| response.raw)
        } else {
            Err(ControlForwardError::Failed {
                rank: 0,
                detail: "no rank ports configured".to_string(),
            })
        };
        match response {
            Ok(raw) => return write_client_reply(client, &raw, is_head, keep_alive),
            Err(err) => {
                let failed_code = if metrics {
                    "rank_world_aborted"
                } else {
                    "rank_request_failed"
                };
                write_control_forward_error(
                    client,
                    is_head,
                    failed_code,
                    &format!("{} {route_base}", request.method),
                    err,
                );
                return Ok(false);
            }
        }
    }
    let continuation_crud = crate::serve::continuations::is_continuation_crud_route(route_base);
    let mutating_continuation_crud =
        continuation_crud && matches!(request.method.as_str(), "POST" | "DELETE");
    if mutating_continuation_crud && super::wave::peer_closed(client) {
        return Ok(false);
    }
    // Serialize `/v1/continuations*` fan-out across all ranks and stamp one
    // authoritative monotonic clock reading so concurrent alias updates,
    // deletes, and TTL boundaries commit in identical order on every rank.
    let _continuation_guard = continuation_crud.then(|| world.continuation_clock.lock_crud());
    let mut request = request;
    if let Err(e) = prepare_rank_request(&mut request, world, None) {
        write_json_error(client, 400, "bad_request", &e);
        return Ok(false);
    }
    if continuation_crud {
        stamp_continuation_clock(&mut request, world);
    }
    // A direct generation still reaches every rank, so its single lane gets
    // the same front identity a wave lane does; otherwise rank-local ids would
    // make identical answers disagree. The minted id is also the key a rank's
    // wave-failure record is read under.
    let wave = request
        .is_generation()
        .then(|| NEXT_WAVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    if let Some(wave_id) = wave {
        stamp_single_request(&mut request, wave_id, 0);
    }
    let _forget = wave.map(|wave_id| ForgetWaveOnDrop(world, wave_id));
    if request.relays_stream() {
        // A relayed generation keeps the one-lane path of a direct client
        // (no wave headers) but relays its SSE frames through the same lane
        // verification a wave uses, and publishes its commit block only on
        // agreement.
        let mut lanes = [StreamLane {
            client,
            request: &request,
            capture: None,
        }];
        stream_wave(&mut lanes, ports, world)?;
        return Ok(false);
    }
    // A direct buffered generation is its own one-lane wave. Tagging it is
    // what lets a rank treat it as an admitted cohort (`handle_batch`) instead
    // of an untagged request the world refuses, and it is the key under which
    // a rank records a pre-launch wave failure.
    let request = match wave {
        Some(wave_id) => {
            let mut tagged = request;
            tagged
                .headers
                .push((WAVE_ID_HEADER.into(), wave_id.to_string()));
            tagged
                .headers
                .push((WAVE_LANE_HEADER.into(), "0".to_string()));
            tagged
                .headers
                .push((WAVE_LANES_HEADER.into(), "1".to_string()));
            tagged
        }
        None => request,
    };
    let route_base = request.path.split('?').next().unwrap_or(&request.path);
    let responses = if wave.is_some() {
        match forward_all(ports, &request) {
            Ok(responses) => responses,
            Err((rank, e)) => {
                world.abort(rank, format!("rank request failed: {e}"));
                answer_abort(
                    client,
                    &request,
                    world,
                    "rank_world_aborted",
                    &format!("rank {rank} did not answer: {e}; no text was published"),
                );
                return Ok(false);
            }
        }
    } else {
        // Non-generation control/metadata fan-out: bound wait to
        // `control_timeout`, cancel immediately on client disconnect (except
        // after writing a serialized mutating continuation CRUD, where keeping
        // `_continuation_guard` until ranks settle preserves cross-rank order),
        // and NEVER abort the world on failure or timeout.
        let watch = (!mutating_continuation_crud).then_some(&*client);
        match forward_all_control(ports, &request, control_timeout, watch) {
            Ok(responses) => responses,
            Err(err) => {
                let context = format!("{} {route_base}", request.method);
                write_control_forward_error(client, is_head, "rank_request_failed", &context, err);
                return Ok(false);
            }
        }
    };
    drop(_continuation_guard);
    let first = &responses[0];
    let all_ok = request.is_generation() && responses.iter().all(|response| response.status == 200);
    let mut unverified: Option<(usize, String)> = None;
    match compare_lane(first, responses.iter().enumerate().skip(1), false) {
        LaneComparison::Agree => {}
        LaneComparison::Differs { ranks } => {
            let (rank, path) = ranks.first().expect("a differing request has a rank");
            let rank = *rank;
            let path = path.clone();
            let response = &responses[rank];
            let message = format!("rank {rank} disagreed with rank 0; no text was published");
            if wave.is_none() {
                serve_err!(
                    "[  warn  ] Non-generation control request {} {route_base} disagreed on rank \
                     {rank} at {path} (status {} vs {}); failing only this request (world stays up)",
                    request.method,
                    response.status,
                    first.status
                );
                let body = rank_world_error_body("rank_world_disagrees", &message);
                if is_head {
                    write_json_head(client, 502, &body);
                } else {
                    write_json_body(client, 502, &body);
                }
                return Ok(false);
            }
            if let Some(wave_id) = wave {
                let any_200 = responses.iter().any(|response| response.status == 200);
                if let Some(reason) = recorded_wave_failure(world, wave_id, any_200) {
                    serve_err!(
                        "[  warn  ] Rank wave failed.  rank {rank} differs at {path} (status {} \
                         vs {}); the ranks recorded a pre-launch failure for wave {wave_id}, so \
                         only that wave fails: {reason}",
                        response.status,
                        first.status
                    );
                    write_wave_failed_error(client, &reason);
                    return Ok(false);
                }
            }
            match classify_disagreement(ports, world, all_ok, false) {
                Disagreement::MetadataOnly(witness) => {
                    serve_err!(
                        "[  warn  ] Rank diverge.  rank {rank} differs at {path}; every rank \
                         agrees on record digest {} (frame {}), so the device state is \
                         consistent; the world stays up and the request gets its typed 502",
                        &witness.digest[..witness.digest.len().min(16)],
                        witness.frame
                    );
                    write_json_error(client, 502, "rank_world_disagrees", &message);
                }
                Disagreement::WitnessFailure(failure) => {
                    serve_err!(
                        "[  FAIL  ] Rank abort.  rank {rank} differs at {path}; no consistent \
                         completion record: {}; the world is aborted",
                        failure.message()
                    );
                    write_abort_json_error(client, failure.kind(), failure.message());
                }
                Disagreement::Abort => {
                    serve_err!(
                        "[  FAIL  ] Rank abort.  rank {rank} differs at {path} (status {} vs \
                         {}); the world is aborted",
                        response.status,
                        first.status
                    );
                    world.abort(
                        rank,
                        format!(
                            "rank {rank} response disagrees with rank 0 at {path} (status {} vs \
                             {}, {} vs {} bytes)",
                            response.status,
                            first.status,
                            response.body().len(),
                            first.body().len()
                        ),
                    );
                    answer_abort(client, &request, world, "rank_world_disagrees", &message);
                }
            }
            return Ok(false);
        }
        LaneComparison::Undecodable { rank, site } => {
            serve_err!(
                "[  warn  ] Rank unverified.  rank {rank} wave lane 0 at {site}; the body has \
                 no decoded form, so the comparison proves no content difference; the world \
                 stays up (unverified={})",
                note_unverified_body()
            );
            unverified = Some((rank, site));
        }
    }
    // A generation's claim is its completion record, not only its JSON. Read
    // every rank's live table after the launch and refuse a mixed world. A
    // record difference is a real difference and aborts here, so an
    // unverifiable body's 502 waits until this witness has had its say.
    //
    // A record *read* failure may answer only this request when the bodies
    // agreed and every rank answered 200: no lane ran work its peers did not
    // run, so the failure is the read's. An undecodable body keeps the abort.
    if request.is_generation() && first.status == 200 {
        match record_witness(ports, world, all_ok && unverified.is_none()) {
            Ok(witness) => serve_out!(
                "[    OK    ] Rank records.  {} ranks agree on digest {} (frame {}, {} bytes of JSON)",
                witness.ranks,
                &witness.digest[..witness.digest.len().min(16)],
                witness.frame,
                first.body().len()
            ),
            Err(failure) if failure.is_wave_failed() => {
                serve_err!(
                    "[  warn  ] Rank wave failed.  the request's body agreed but the \
                     completion-record read failed: {}; only this wave fails and the world \
                     stays up",
                    failure.message()
                );
                write_wave_failed_error(client, failure.message());
                return Ok(false);
            }
            Err(failure) => {
                write_abort_json_error(client, failure.kind(), failure.message());
                return Ok(false);
            }
        }
    }
    if let Some((rank, _)) = &unverified {
        write_json_error(
            client,
            502,
            "rank_world_unverified",
            &format!("rank {rank} body could not be compared with rank 0; no text was published"),
        );
        return Ok(false);
    }
    // A `GET /health` publishes one world-agreed seed answer, not rank 0's
    // local race ([`health::world_reply`]), and a draining world answers its
    // `503` around that merged body; every other route, method or status
    // publishes rank 0's raw bytes verbatim. A body that cannot be merged falls
    // back to rank 0's. The public contract's state fields (`serve/drain.rs`)
    // are the world front's own: the ranks never publish them, so their bodies
    // stay comparable.
    let health = (request.path.split('?').next() == Some("/health"))
        .then(|| {
            let bodies: Vec<&[u8]> = responses.iter().map(Response::body).collect();
            let is_dp_ep = world.parallelism().is_dp_ep();
            let raw = health::world_reply(
                &request.method,
                first,
                &bodies,
                world.drain(),
                world.self_test().map(|state| state.as_ref()),
                is_dp_ep,
            )?;
            if request.method == "GET" && is_dp_ep {
                if let Some(enriched) = super::dp_ep::enrich_health_reply(&raw, world) {
                    return Some(enriched);
                }
            }
            Some(raw)
        })
        .flatten();
    let is_head = request.method == "HEAD";
    write_client_reply(
        client,
        health.as_deref().unwrap_or(&first.raw),
        is_head,
        keep_alive,
    )
}

/// Answer a request whose world just aborted.
///
/// A `/health` probe keeps the failed-health document for the whole failed
/// window even when it lost the race with the abort inside a forward: the
/// probe must read `"state":"failed"` rather than the generic abort body.
/// Every other route gets the retryable front envelope.
fn answer_abort(
    client: &mut TcpStream,
    request: &Request,
    world: &RankWorld,
    kind: &str,
    message: &str,
) {
    if request.path.split('?').next() == Some("/health") {
        if let Some(reason) = world.abort_reason() {
            if let Some(raw) = health::failed_reply(
                &request.method,
                &reason,
                world.abort_wave(),
                world.drain().active_requests(),
                world.drain().oldest_request_age_ms(),
                world.self_test().map(|state| state.as_ref()),
            ) {
                let _ = client.write_all(&raw);
                let _ = client.flush();
                return;
            }
        }
    }
    write_abort_json_error(client, kind, message);
}

/// Cached body-level routing metadata extracted during the single-pass accept
/// JSON scan (`content_prefixes` plus raw JSON `"cache_salt"`).
///
/// Carrying `body_cache_salt` alongside `content_prefixes` eliminates repeated
/// full-body JSON scans in `explicit_session_header_hash` while staying exact
/// if `X-Ember-Cache-Salt` or `X-Session-Id` headers are added/inspected later.
#[derive(Clone)]
pub(super) struct CachedBodyPrefixes {
    pub(super) continuation: Option<crate::serve::continuations::dispatch::Dispatch>,
    pub(super) content_prefixes: crate::dp_ep_router::ContentPrefixes,
    pub(super) has_prompt_cache_key: bool,
    pub(super) has_explicit_prompt_cache_key: bool,
    pub(super) body_cache_salt: Option<crate::prefix_cache::CacheSalt>,
    pub(super) body_priority_tier: Option<u8>,
    pub(super) continuation_prefix_tokens: usize,
    pub(super) continuation_routing_id: u64,
}

pub(super) fn apply_request_json_scan(
    request: &mut Request,
    summary: super::json_scan::RequestJsonSummary,
    body_cache_salt: Option<crate::prefix_cache::CacheSalt>,
) {
    request.stream = summary.stream;
    request.body_affinity_hash = Some(summary.affinity_hash);
    request.body_content_prefixes = Some(CachedBodyPrefixes {
        content_prefixes: summary.content_prefixes,
        has_prompt_cache_key: summary.has_prompt_cache_key,
        has_explicit_prompt_cache_key: summary.has_explicit_prompt_cache_key,
        continuation: summary
            .continuation_id
            .map(crate::serve::continuations::dispatch::Dispatch::Pending),
        body_cache_salt,
        body_priority_tier: summary.priority_tier,
        continuation_prefix_tokens: 0,
        continuation_routing_id: 0,
    });
}

/// Resolve a delta `/v1/chat/completions` request's `continuation_id` against
/// rank 0's read-only continuation store (or its frozen [`Dispatch::Held`]
/// snapshot) and re-scan the small delta body seeded with the continuation's
/// incremental [`MessagePrefixCursor`] and inherited body `cache_salt`.
///
/// Ensures DP-EP admission queues (`WarmSessionTracker`) and `DpRankAssigner`
/// route on the full expanded conversation's progressive `ContentPrefixes`,
/// inherited `body_cache_salt`, and `continuation_prefix_tokens` instead of
/// only the sliced delta message or rotating child `continuation_id`.
pub(super) fn enrich_continuation_routing(request: &mut Request, world: &RankWorld) {
    let route_base = request.path.split('?').next().unwrap_or(&request.path);
    if !request.is_generation()
        || crate::serve::canonical_route(route_base) != "/v1/chat/completions"
    {
        return;
    }
    let Some(meta) = request.body_content_prefixes.as_ref() else {
        return;
    };
    let Some(dispatch) = meta.continuation.as_ref() else {
        return;
    };
    if !super::client_capture::authenticated(world, request) {
        return;
    }
    let now_ms = world.continuation_clock.now_ms();
    let (_, routing) =
        dispatch.routing_or_lookup(&world.continuation_clock, &request.headers, now_ms);
    let Some(routing) = routing else {
        return;
    };
    if meta.continuation_routing_id == routing.routing_id {
        return;
    }
    let header_salt = super::dp_ep::request_header_cache_salt(request);
    let (summary, body_cache_salt) = super::json_scan::scan_request_json_with_continuation_base(
        &request.body,
        header_salt,
        &routing.cursor,
        routing.body_salt,
    );
    request.body_affinity_hash = Some(summary.affinity_hash);
    if let Some(meta) = request.body_content_prefixes.as_mut() {
        meta.content_prefixes = summary.content_prefixes;
        meta.has_prompt_cache_key = summary.has_prompt_cache_key;
        meta.has_explicit_prompt_cache_key = summary.has_explicit_prompt_cache_key;
        meta.body_cache_salt = body_cache_salt;
        meta.continuation_prefix_tokens = routing.token_count;
        meta.continuation_routing_id = routing.routing_id;
    }
}

pub(super) struct Request {
    pub(super) method: String,
    pub(super) path: String,
    pub(super) headers: Vec<(String, String)>,
    pub(super) body: Vec<u8>,
    /// The body asked for a streamed answer (`"stream": true`). Parsed once so
    /// the dispatcher can relay SSE frames instead of waiting for a whole body.
    pub(super) stream: bool,
    /// Cached DP-EP prefix-affinity hash computed during the single-pass accept
    /// JSON scan (`Some(hash)`), or `None` for synthetically constructed
    /// requests that have not been scanned yet.
    pub(super) body_affinity_hash: Option<Option<u64>>,
    /// Cached progressive message-prefix fingerprints and body-level
    /// `"cache_salt"` extracted during the same single-pass accept JSON scan
    /// (`None` for unscanned synthetic requests).
    pub(super) body_content_prefixes: Option<CachedBodyPrefixes>,
}

impl Request {
    pub(super) fn is_generation(&self) -> bool {
        // One predicate with the rank dispatch's untagged-cohort refusal and the
        // request path's active gauge (`docs/464`).
        crate::serve::generation_route(&self.method, &self.path)
    }

    /// Which streamed shapes the front relays as SSE.
    ///
    /// OpenAI and Anthropic SSE streams have ordered blocks and an explicit
    /// commit. Ollama uses NDJSON and keeps the whole-body compare.
    pub(super) fn relays_stream(&self) -> bool {
        self.stream
            && self.is_generation()
            && matches!(
                crate::protocols::WireProtocol::from_path(&self.path),
                crate::protocols::WireProtocol::Chat
                    | crate::protocols::WireProtocol::Completions
                    | crate::protocols::WireProtocol::Messages
                    | crate::protocols::WireProtocol::Responses
            )
    }
}

/// The block that commits a relayed SSE stream.
///
/// A relayed lane's frames reach the client as they arrive; its commit block
/// does not, because that block is the client's success signal and the world
/// must have agreed on the whole stream first. Responses clients can also
/// dispatch a call on its arguments/item done event, before the lifecycle's
/// terminal event; the whole suffix from that point waits for the verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StreamCommit {
    /// `data: [DONE]`.
    Done,
    /// `event: message_stop`.
    MessageStop,
    /// A Responses terminal lifecycle event, never `[DONE]`.
    Responses,
}

const RESPONSES_TERMINALS: [&[u8]; 3] = [
    b"event: response.completed",
    b"event: response.incomplete",
    b"event: response.failed",
];
const RESPONSES_ITEM_ENDS: [&[u8]; 2] = [
    b"event: response.function_call_arguments.done",
    b"event: response.output_item.done",
];

impl StreamCommit {
    /// The commit shape of a relayed route. Only a route
    /// [`Request::relays_stream`] accepts is relayed, so the chat sentinel is
    /// the fallback and never a route that emits no `[DONE]`.
    pub(super) fn of(path: &str) -> Self {
        match crate::protocols::WireProtocol::from_path(path) {
            crate::protocols::WireProtocol::Messages => Self::MessageStop,
            crate::protocols::WireProtocol::Responses => Self::Responses,
            _ => Self::Done,
        }
    }

    /// Whether this complete SSE block is the stream's commit frame.
    pub(super) fn closes(self, block: &[u8]) -> bool {
        match self {
            Self::Done => block == SSE_DONE,
            Self::MessageStop => block_event(block) == Some("message_stop"),
            Self::Responses => RESPONSES_TERMINALS.contains(&event_line(block)),
        }
    }

    /// Once an item could be dispatched, every subsequent frame must be
    /// retained in order until a complete terminal frame and world agreement.
    pub(super) fn begins_hold(self, block: &[u8]) -> bool {
        self.closes(block)
            || (self == Self::Responses && RESPONSES_ITEM_ENDS.contains(&event_line(block)))
    }

    /// Whether `pending` could still become the commit frame. A prefix of the
    /// commit must never reach the client before the world agrees, and a tail
    /// truncated before its frame ended is withheld rather than published as
    /// success.
    pub(super) fn could_close(self, pending: &[u8]) -> bool {
        match self {
            Self::Done => SSE_DONE.starts_with(pending),
            Self::MessageStop => match memchr::memchr(b'\n', pending) {
                // The event line is complete: only `message_stop` is held, and
                // a complete block without its blank line is still held.
                Some(end) => &pending[..end] == b"event: message_stop",
                None => b"event: message_stop".starts_with(pending),
            },
            Self::Responses => {
                let line = event_line(pending);
                if memchr::memchr(b'\n', pending).is_some() {
                    self.begins_hold(line)
                } else {
                    RESPONSES_TERMINALS
                        .iter()
                        .chain(&RESPONSES_ITEM_ENDS)
                        .any(|event| event.starts_with(line))
                }
            }
        }
    }
}

fn event_line(block: &[u8]) -> &[u8] {
    let line = match memchr::memchr(b'\n', block) {
        Some(end) => &block[..end],
        None => block,
    };
    line.strip_suffix(b"\r").unwrap_or(line)
}

/// The `event:` name of one SSE block, when it has one.
pub(super) fn block_event(block: &[u8]) -> Option<&str> {
    std::str::from_utf8(block)
        .ok()?
        .lines()
        .next()?
        .strip_prefix("event: ")
}

/// One request whose header block has been parsed and whose body may still be
/// on the wire. `head_at` is when the front saw the head: the adaptive gather
/// measures its quiet gap on this instant, so a large body does not spread the
/// cohort it belongs to.
pub(super) struct ClientHead {
    pub(super) request: Request,
    /// Body bytes that arrived in the same read as the header block.
    pub(super) body: Vec<u8>,
    /// The declared `content-length`.
    pub(super) length: usize,
    pub(super) head_at: Instant,
    /// True when the request negotiated HTTP/1.1 or HTTP/1.0 keep-alive.
    pub(super) keep_alive: bool,
    /// Any pipelined bytes already read past this request's body.
    pub(super) extra: Vec<u8>,
}

/// Parse the request line and headers of one client request.
///
/// The request's `body` and `stream` are not populated yet: the caller
/// announces the head to the gather here, then reads the body with
/// [`read_client_body`]. A body that never completes never joins a wave.
pub(super) fn read_client_head(stream: &mut impl Read) -> anyhow::Result<ClientHead> {
    let mut fragmented = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            anyhow::bail!("connection closed before the header block ended");
        }
        let first = fragmented.is_empty();
        let scan_from = fragmented.len().saturating_sub(3);
        // Most heads fit in the first read. Parse that stack slice directly,
        // including any body prefix, rather than first copying it to the heap.
        let bytes = if first {
            &chunk[..n]
        } else {
            fragmented.extend_from_slice(&chunk[..n]);
            fragmented.as_slice()
        };
        if let Some(rel) = find_header_end(&bytes[scan_from..]) {
            return parse_client_head(bytes, scan_from + rel);
        }
        if bytes.len() >= MAX_HEADER {
            anyhow::bail!("header block exceeds {MAX_HEADER} B");
        }
        if first {
            fragmented.extend_from_slice(&chunk[..n]);
        }
    }
}

// Limit both the head reader's first reservation and the body reader's
// lookahead when a peer promises more bytes than it has sent.
pub(super) const BODY_READ_STEP: usize = 1 << 20;

pub(super) fn parse_client_head(buf: &[u8], header_end: usize) -> anyhow::Result<ClientHead> {
    // The head is complete: this is the arrival instant the gather uses.
    let head_at = Instant::now();
    let head = String::from_utf8_lossy(&buf[..header_end]);
    let mut lines = head.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| anyhow::anyhow!("no request line"))?;
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| anyhow::anyhow!("no method"))?
        .to_string();
    let path = parts
        .next()
        .ok_or_else(|| anyhow::anyhow!("no path"))?
        .to_string();
    let http_version = parts.next().unwrap_or("").to_string();
    let mut headers = Vec::with_capacity(16);
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let Some((name, value)) = line.split_once(':') else {
            anyhow::bail!("malformed header line");
        };
        headers.push((name.trim().to_string(), value.trim().to_string()));
    }
    let keep_alive = super::keep_alive::request_wants_keep_alive(&http_version, &headers);
    let header = |name: &str| {
        headers
            .iter()
            .find(|(field, _)| field.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    };
    if matches!(
        header("transfer-encoding"),
        Some(v) if contains_ascii_ignore_case(v.as_bytes(), b"chunked")
    ) {
        anyhow::bail!("chunked request bodies are not supported by the world front");
    }
    let length: usize = match header("content-length") {
        Some(value) => value
            .parse()
            .map_err(|_| anyhow::anyhow!("bad content-length"))?,
        None => 0,
    };
    drop(head);
    let prefix = &buf[header_end + 4..];
    let received = prefix.len().min(length);
    let mut body = Vec::new();
    if received != 0 && length <= MAX_BODY {
        // Read directly into the same allocation on the next body read. A
        // header alone reserves nothing, even for a large declared length.
        body.reserve_exact(length.min(received + BODY_READ_STEP));
        body.extend_from_slice(&prefix[..received]);
    }
    let extra = if prefix.len() > length && length <= MAX_BODY {
        prefix[length..].to_vec()
    } else {
        Vec::new()
    };
    Ok(ClientHead {
        request: Request {
            method,
            path,
            headers,
            body: Vec::new(),
            stream: false,
            body_affinity_hash: None,
            body_content_prefixes: None,
        },
        body,
        length,
        head_at,
        keep_alive,
        extra,
    })
}

/// A client body past [`MAX_BODY`]. Typed so the accept loop can answer the
/// committed `413 request_too_large` instead of the generic malformed-request
/// `400 bad_request`: the contract distinguishes "this front will not buffer
/// this body" from "this head or body is unreadable".
#[derive(Debug)]
pub(super) struct RequestTooLarge {
    pub(super) length: usize,
}

impl std::fmt::Display for RequestTooLarge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "request body of {} bytes exceeds the front's {MAX_BODY}-byte limit",
            self.length
        )
    }
}

impl std::error::Error for RequestTooLarge {}

/// The status and wire code an accept-loop read failure is answered with.
/// A body past MAX_BODY is a typed 413; every other malformed read is 400.
pub(super) fn read_failure_status(error: &anyhow::Error) -> (u16, &'static str) {
    match error.downcast_ref::<RequestTooLarge>() {
        Some(_) => (413, "request_too_large"),
        None => (400, "bad_request"),
    }
}

/// Read the declared body and finish the request, returning it with its head
/// arrival instant.
#[cfg(any(test, not(target_os = "linux")))]
pub(super) fn read_client_body(
    stream: &mut TcpStream,
    head: ClientHead,
) -> anyhow::Result<(Request, Instant)> {
    let ClientHead {
        mut request,
        mut body,
        length,
        head_at,
        ..
    } = head;
    if length > MAX_BODY {
        return Err(anyhow::Error::new(RequestTooLarge { length }));
    }
    // Read directly into `body` in bounded steps (up to 1 MiB ahead of bytes
    // already received) to avoid a 16 KiB intermediate copy while keeping
    // memory bounded if a peer declares a large `Content-Length` and closes.
    let mut have = body.len();
    while have < length {
        let target = length.min(have.saturating_add(BODY_READ_STEP));
        if body.len() < target {
            body.resize(target, 0);
        }
        let n = stream.read(&mut body[have..target])?;
        if n == 0 {
            anyhow::bail!("connection closed with {have} of {length} body bytes");
        }
        have += n;
    }
    body.truncate(length);
    let header_salt = super::dp_ep::request_header_cache_salt(&request);
    let (summary, body_cache_salt) =
        super::json_scan::scan_request_json_with_header_and_body_salt(&body, header_salt);
    apply_request_json_scan(&mut request, summary, body_cache_salt);
    request.body = body;
    Ok((request, head_at))
}

/// Checks whether `body` is syntactically valid JSON whose top-level `"stream"`
/// field is `true`, without allocating a DOM for `"messages"` or other fields.
#[cfg(test)]
fn json_body_requests_stream(body: &[u8]) -> bool {
    super::json_scan::scan_request_json(body).stream
}

/// Read one whole request. The world front's accept loop uses the split
/// [`read_client_head`]/[`read_client_body`] pair so it can announce the head;
/// the one-request test helper and the parse tests need only the request.
#[cfg(test)]
pub(super) fn read_request(stream: &mut TcpStream) -> anyhow::Result<Request> {
    let head = read_client_head(stream)?;
    read_client_body(stream, head).map(|(request, _)| request)
}

fn contains_ascii_ignore_case(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack
        .windows(needle.len())
        .any(|window| window.eq_ignore_ascii_case(needle))
}

pub(super) fn find_header_end(buf: &[u8]) -> Option<usize> {
    if buf.len() < 4 {
        return None;
    }
    let limit = buf.len() - 3;
    let mut i = 0;
    while i < limit {
        let rel = memchr::memchr(b'\r', &buf[i..limit])?;
        let pos = i + rel;
        if &buf[pos..pos + 4] == b"\r\n\r\n" {
            return Some(pos);
        }
        i = pos + 1;
    }
    None
}

pub(super) fn clone_request(request: &Request) -> Request {
    Request {
        method: request.method.clone(),
        path: request.path.clone(),
        headers: request.headers.clone(),
        body: request.body.clone(),
        stream: request.stream,
        body_affinity_hash: request.body_affinity_hash,
        body_content_prefixes: request.body_content_prefixes.clone(),
    }
}

/// Rewrite a streaming generation onto the buffered path: the ranks answer one
/// whole body, which the front compares and publishes exactly as it does for a
/// request that never asked to stream.
pub(super) fn force_buffered(request: &Request) -> Result<Request, String> {
    if !request.is_generation() || request.body.is_empty() {
        return Ok(clone_request(request));
    }
    if request.body_affinity_hash.is_some() && !request.stream {
        return Ok(clone_request(request));
    }
    let body = match super::json_scan::rewrite_force_buffered(&request.body) {
        super::json_scan::ForceBufferedScan::NotStreaming => return Ok(clone_request(request)),
        super::json_scan::ForceBufferedScan::Rewritten(rewritten) => rewritten,
        super::json_scan::ForceBufferedScan::Fallback => {
            let mut value: serde_json::Value = match serde_json::from_slice(&request.body) {
                Ok(value) => value,
                Err(_) => return Ok(clone_request(request)),
            };
            let Some(object) = value.as_object_mut() else {
                return Ok(clone_request(request));
            };
            let stream = object
                .get("stream")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if !stream {
                return Ok(clone_request(request));
            }
            object.insert("stream".into(), serde_json::Value::Bool(false));
            object.remove("stream_options");
            serde_json::to_vec(&*object).map_err(|e| e.to_string())?
        }
    };
    serve_err!("[  NOTE  ] World.  streaming request buffered until every rank commits");
    Ok(Request {
        method: request.method.clone(),
        path: request.path.clone(),
        headers: request.headers.clone(),
        body,
        stream: false,
        body_affinity_hash: request.body_affinity_hash,
        body_content_prefixes: request.body_content_prefixes.clone(),
    })
}

impl Request {
    /// The rank decoder uses the first Content-Encoding field (RFC 9110 §8.4).
    pub(super) fn content_coding(&self) -> Option<&str> {
        self.headers
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case("content-encoding"))
            .map(|(_, value)| value.trim())
            .filter(|c| !c.is_empty() && !c.eq_ignore_ascii_case("identity"))
    }
}

/// Decide whether to relay from decoded JSON, not from gzip/zstd bytes.
/// Decode at dispatch: queued requests stay compact and ranks need not
/// independently inflate the same body.
pub(super) fn prepare_rank_request(
    request: &mut Request,
    world: &RankWorld,
    mut capture: Option<&mut super::client_capture::IncomingCapture>,
) -> Result<(), String> {
    if let Some(coding) = request.content_coding() {
        // Auth, route-specific error precedence and typed decode refusals
        // still belong to the rank. Forward refused bytes unmodified.
        if !request.is_generation() || !super::client_capture::authenticated(world, request) {
            return Ok(());
        }
        let Ok(body) = crate::http_body::decode_compressed(&request.body, coding, MAX_BODY) else {
            return Ok(());
        };
        let header_salt = super::dp_ep::request_header_cache_salt(request);
        let (summary, body_cache_salt) =
            super::json_scan::scan_request_json_with_header_and_body_salt(&body, header_salt);
        apply_request_json_scan(request, summary, body_cache_salt);
        let wire = std::mem::replace(&mut request.body, body);
        if let Some(capture) = &mut capture {
            capture.rewritten = Some(super::client_capture::PublicBody {
                headers: request.headers.clone(),
                bytes: wire,
                stream: request.stream,
            });
        }
        // The rank writer always supplies the effective Content-Length.
        request.headers.retain(|(name, _)| {
            !name.eq_ignore_ascii_case("content-encoding")
                && !name.eq_ignore_ascii_case("content-length")
        });
    }
    if let Some(replacement) = buffer_unrelayed_stream(request)? {
        if let Some(capture) = capture {
            capture.note_rewrite(request, replacement);
        } else {
            *request = replacement;
        }
    }
    let route_base = request.path.split('?').next().unwrap_or(&request.path);
    if request.is_generation()
        && crate::serve::canonical_route(route_base) == "/v1/chat/completions"
    {
        let needs_read = request
            .body_content_prefixes
            .as_ref()
            .is_some_and(|meta| meta.continuation.is_some())
            && super::client_capture::authenticated(world, request);
        // Serialize only the stamp and snapshot with CRUD. Drop the guard
        // before sending anything to a rank, never after generation.
        let _guard = needs_read.then(|| world.continuation_clock.lock_crud());
        let now_ms = stamp_continuation_clock(request, world);
        if needs_read {
            let read = request
                .body_content_prefixes
                .as_mut()
                .and_then(|meta| meta.continuation.as_mut())
                .expect("scanned continuation");
            let ticket = read.freeze(&world.continuation_clock, &request.headers, now_ms);
            request.headers.push((
                crate::serve::continuations::dispatch::READ_HEADER.into(),
                ticket.to_string(),
            ));
        }
        drop(_guard);
        if needs_read {
            enrich_continuation_routing(request, world);
        }
    }
    Ok(())
}

/// Replace any prior internal continuation clock header with one authoritative
/// world reading so every rank evaluates TTL boundaries identically.
fn stamp_continuation_clock(request: &mut Request, world: &RankWorld) -> u64 {
    let now_ms = world.continuation_clock.now_ms();
    let header = crate::rank_group::continuation_clock::CONTINUATION_CLOCK_HEADER;
    request.headers.retain(|(name, _)| {
        !name.eq_ignore_ascii_case(header)
            && !name.eq_ignore_ascii_case(crate::serve::continuations::dispatch::READ_HEADER)
    });
    request.headers.push((header.into(), now_ms.to_string()));
    now_ms
}

/// Buffer a `stream: true` generation the front does not relay as SSE (the
/// NDJSON Ollama routes). A Responses function-argument stream is relayed;
/// rewriting it to buffered JSON would deprive the client of its live deltas.
///
/// `None` is the ordinary request: the caller keeps its own body and copies
/// nothing. `Some` is the replacement only for a real buffering rewrite.
pub(super) fn buffer_unrelayed_stream(request: &Request) -> Result<Option<Request>, String> {
    if request.stream && request.is_generation() && !request.relays_stream() {
        return force_buffered(request).map(Some);
    }
    Ok(None)
}

pub(super) struct Response {
    pub(super) status: u16,
    body_range: std::ops::Range<usize>,
    pub(super) raw: Vec<u8>,
}

impl Response {
    /// The complete response head, including the separator consumed by `parse_response`.
    pub(super) fn head(&self) -> &[u8] {
        &self.raw[..self.body_range.start]
    }

    /// Zero-copy slice of the response body within `raw` (already bounded by
    /// `Content-Length` when present).
    #[inline]
    pub(super) fn body(&self) -> &[u8] {
        &self.raw[self.body_range.clone()]
    }
}

pub(super) fn forward_all(
    ports: &[u16],
    request: &Request,
) -> Result<Vec<Response>, (usize, String)> {
    // All ranks must receive the request before any of them launches: the
    // first rank's `graph_launch` waits at the world gate for its peers, so a
    // sequential forward deadlocks until the 600 s gate timeout. Send every
    // request first, then collect in rank order.
    let results = fanout_requests(ports, request);
    let mut responses = Vec::with_capacity(results.len());
    for (rank, result) in results.into_iter().enumerate() {
        match result {
            Ok(response) => responses.push(response),
            Err(e) => return Err((rank, e)),
        }
    }
    Ok(responses)
}

/// Select the client-visible response for a multi-rank `/v1/sessions/{id}`
/// fan-out:
/// - Auth/CORS/method/poison refusals (`400`, `401`, `403`, `405`, `503`) take
///   precedence over `204`/`404` so a refused call never appears as a 404.
/// - Any `204 No Content` wins over peer `404 Not Found` (DP-EP single-rank
///   ownership, or TP all-204).
/// - Otherwise returns rank 0's `404 Not Found`.
pub(super) fn aggregate_session_delete_responses(responses: &[Response]) -> &Response {
    if let Some(err) = responses
        .iter()
        .find(|r| r.status != 204 && r.status != 404)
    {
        return err;
    }
    responses
        .iter()
        .find(|r| r.status == 204)
        .unwrap_or(&responses[0])
}

/// Outcome of forwarding a non-generation control/metadata request to ranks.
pub(super) enum ControlForwardError {
    /// Client disconnected while waiting for ranks to respond.
    ClientDisconnected,
    /// Rank `rank` exceeded the control request timeout.
    Timeout { rank: usize, detail: String },
    /// Rank `rank` failed to connect, write, or return a valid HTTP response.
    Failed { rank: usize, detail: String },
}

enum SlotError {
    Timeout(String),
    Failed(String),
}

impl SlotError {
    fn into_string(self) -> String {
        match self {
            Self::Timeout(msg) | Self::Failed(msg) => msg,
        }
    }
}

/// Forward one non-generation control request to every rank concurrently with
/// a bounded response timeout and optional client-disconnect cancellation.
pub(super) fn forward_all_control(
    ports: &[u16],
    request: &Request,
    read_timeout: Duration,
    client_watch: Option<&TcpStream>,
) -> Result<Vec<Response>, ControlForwardError> {
    if ports.is_empty() {
        return Err(ControlForwardError::Failed {
            rank: 0,
            detail: "no rank ports configured".to_string(),
        });
    }
    let results = fanout_requests_inner(ports, request, read_timeout, client_watch)?;
    let mut responses = Vec::with_capacity(results.len());
    for (rank, result) in results.into_iter().enumerate() {
        match result {
            Ok(response) => responses.push(response),
            Err(SlotError::Timeout(detail)) => {
                return Err(ControlForwardError::Timeout { rank, detail });
            }
            Err(SlotError::Failed(detail)) => {
                return Err(ControlForwardError::Failed { rank, detail });
            }
        }
    }
    Ok(responses)
}

/// Forward one read-only control request to a single rank port with bounded
/// timeout and optional client-disconnect cancellation.
pub(super) fn inner_request_control(
    port: u16,
    request: &Request,
    read_timeout: Duration,
    client_watch: Option<&TcpStream>,
) -> Result<Response, ControlForwardError> {
    let mut responses = forward_all_control(&[port], request, read_timeout, client_watch)?;
    Ok(responses.pop().expect("single-port control response"))
}

/// Issue one HTTP request to every rank concurrently and return the per-rank
/// responses in strict `0..ports.len()` order.
///
/// On Unix, drives all loopback rank sockets on the calling thread via
/// non-blocking I/O and a single `libc::poll(2)` loop instead of spawning one
/// OS thread per rank (`clone` + stack allocation + futex join on every
/// `/internal/lane`, `/internal/record`, and buffered fanout).
pub(super) fn fanout_requests(ports: &[u16], request: &Request) -> Vec<Result<Response, String>> {
    match fanout_requests_inner(ports, request, REQUEST_TIMEOUT, None) {
        Ok(results) => results
            .into_iter()
            .map(|res| res.map_err(SlotError::into_string))
            .collect(),
        Err(ControlForwardError::ClientDisconnected) => {
            unreachable!("fanout_requests does not pass a client_watch socket")
        }
        Err(ControlForwardError::Timeout { detail, .. } | ControlForwardError::Failed { detail, .. }) => {
            (0..ports.len()).map(|_| Err(detail.clone())).collect()
        }
    }
}

#[cfg(unix)]
fn fanout_requests_inner(
    ports: &[u16],
    request: &Request,
    read_timeout: Duration,
    client_watch: Option<&TcpStream>,
) -> Result<Vec<Result<Response, SlotError>>, ControlForwardError> {
    use std::io::IoSlice;
    use std::os::fd::AsRawFd;

    if client_watch.is_some_and(super::wave::peer_closed) {
        return Err(ControlForwardError::ClientDisconnected);
    }

    if ports.len() <= 1 && client_watch.is_none() && read_timeout == REQUEST_TIMEOUT {
        return Ok(ports
            .iter()
            .map(|&port| inner_request(port, request).map_err(SlotError::Failed))
            .collect());
    }

    enum Phase {
        Writing { deadline: Instant },
        Reading { deadline: Instant },
    }

    struct Slot {
        rank: usize,
        port: u16,
        stream: TcpStream,
        head: Vec<u8>,
        sent: usize,
        raw: Vec<u8>,
        phase: Phase,
    }

    fn drive_write(slot: &mut Slot, body: &[u8]) -> Result<bool, String> {
        let total = slot.head.len() + body.len();
        while slot.sent < total {
            let (a, b): (&[u8], &[u8]) = if slot.sent < slot.head.len() {
                (&slot.head[slot.sent..], body)
            } else {
                (&[], &body[slot.sent - slot.head.len()..])
            };
            let res = if a.is_empty() {
                slot.stream.write(b)
            } else if b.is_empty() {
                slot.stream.write(a)
            } else {
                slot.stream
                    .write_vectored(&[IoSlice::new(a), IoSlice::new(b)])
            };
            match res {
                Ok(0) => {
                    return Err(format!(
                        "write to rank port {}: failed to write request bytes to rank",
                        slot.port
                    ));
                }
                Ok(n) => slot.sent += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => return Ok(false),
                Err(e) => return Err(format!("write to rank port {}: {e}", slot.port)),
            }
        }
        Ok(true)
    }

    fn drive_read(slot: &mut Slot) -> Result<bool, String> {
        let mut buf = [0u8; 4096];
        loop {
            match slot.stream.read(&mut buf) {
                Ok(0) => return Ok(true),
                Ok(n) => slot.raw.extend_from_slice(&buf[..n]),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => return Ok(false),
                Err(e) => return Err(format!("read from rank port {}: {e}", slot.port)),
            }
        }
    }

    #[cfg(target_os = "linux")]
    const CLIENT_EVENTS: libc::c_short = libc::POLLRDHUP;
    #[cfg(not(target_os = "linux"))]
    const CLIENT_EVENTS: libc::c_short = libc::POLLIN;
    #[cfg(target_os = "linux")]
    const CLIENT_GONE_REVENTS: libc::c_short =
        libc::POLLRDHUP | libc::POLLHUP | libc::POLLERR | libc::POLLNVAL;
    #[cfg(not(target_os = "linux"))]
    const CLIENT_GONE_REVENTS: libc::c_short = libc::POLLHUP | libc::POLLERR | libc::POLLNVAL;

    let write_timeout = LANE_WRITE_TIMEOUT.min(read_timeout);
    let mut out: Vec<Option<Result<Response, SlotError>>> = (0..ports.len()).map(|_| None).collect();
    let mut active: Vec<Slot> = Vec::with_capacity(ports.len());
    for (rank, &port) in ports.iter().enumerate() {
        let stream = match connect_rank_lane(port) {
            Ok(stream) => stream,
            Err(e) => {
                out[rank] = Some(Err(SlotError::Failed(e)));
                continue;
            }
        };
        if let Err(e) = stream.set_nonblocking(true) {
            out[rank] = Some(Err(SlotError::Failed(e.to_string())));
            continue;
        }
        let mut head = Vec::new();
        build_request_head_into(&mut head, port, request, None);
        let mut slot = Slot {
            rank,
            port,
            stream,
            head,
            sent: 0,
            raw: Vec::with_capacity(4096),
            phase: Phase::Writing {
                deadline: Instant::now() + write_timeout,
            },
        };
        // Attempt the initial non-blocking write right away so every rank
        // receives small internal GETs in the very first pass before poll().
        match drive_write(&mut slot, &request.body) {
            Ok(true) => {
                slot.phase = Phase::Reading {
                    deadline: Instant::now() + read_timeout,
                };
                active.push(slot);
            }
            Ok(false) => active.push(slot),
            Err(e) => out[rank] = Some(Err(SlotError::Failed(e))),
        }
    }

    let mut watch_client_poll = client_watch.is_some();
    let mut pollfds: Vec<libc::pollfd> = Vec::with_capacity(active.len() + 1);
    while !active.is_empty() {
        let now = Instant::now();
        let mut min_remaining: Option<Duration> = None;
        let mut idx = 0;
        while idx < active.len() {
            let (expired_msg, deadline) = match active[idx].phase {
                Phase::Writing { deadline } => ("write", deadline),
                Phase::Reading { deadline } => ("read", deadline),
            };
            if now >= deadline {
                let slot = active.swap_remove(idx);
                out[slot.rank] = Some(Err(SlotError::Timeout(format!(
                    "{expired_msg} {} rank port {}: timed out",
                    if expired_msg == "write" { "to" } else { "from" },
                    slot.port
                ))));
                continue;
            }
            let rem = deadline.saturating_duration_since(now);
            min_remaining = Some(min_remaining.map_or(rem, |best| best.min(rem)));
            idx += 1;
        }
        if active.is_empty() {
            break;
        }
        pollfds.clear();
        for slot in &active {
            let events = match slot.phase {
                Phase::Writing { .. } => libc::POLLOUT,
                Phase::Reading { .. } => libc::POLLIN,
            };
            pollfds.push(libc::pollfd {
                fd: slot.stream.as_raw_fd(),
                events,
                revents: 0,
            });
        }
        let client_poll_idx = if watch_client_poll {
            if let Some(client) = client_watch {
                let pos = pollfds.len();
                pollfds.push(libc::pollfd {
                    fd: client.as_raw_fd(),
                    events: CLIENT_EVENTS,
                    revents: 0,
                });
                Some(pos)
            } else {
                None
            }
        } else {
            None
        };
        let timeout_ms: libc::c_int = match min_remaining {
            None => 0,
            Some(rem) => rem.as_millis().clamp(1, i32::MAX as u128) as libc::c_int,
        };
        // SAFETY: `pollfds` is a live contiguous `Vec<libc::pollfd>` of length
        // `pollfds.len()`; `libc::poll` reads and writes only those entries for
        // the duration of this call, and both rank streams and `client_watch`
        // remain open throughout.
        let ready = unsafe {
            libc::poll(
                pollfds.as_mut_ptr(),
                pollfds.len() as libc::nfds_t,
                timeout_ms,
            )
        };
        if ready < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            for slot in active.drain(..) {
                let msg = match slot.phase {
                    Phase::Writing { .. } => format!("write to rank port {}: {err}", slot.port),
                    Phase::Reading { .. } => format!("read from rank port {}: {err}", slot.port),
                };
                out[slot.rank] = Some(Err(SlotError::Failed(msg)));
            }
            break;
        }
        if ready == 0 {
            continue;
        }
        if let Some(cidx) = client_poll_idx {
            let revents = pollfds[cidx].revents;
            if revents != 0 {
                let client = client_watch.expect("client_watch present when polled");
                if (revents & CLIENT_GONE_REVENTS) != 0 || super::wave::peer_closed(client) {
                    return Err(ControlForwardError::ClientDisconnected);
                }
                // Pipelined bytes on non-Linux POLLIN: stop polling client fd
                // to avoid busy spinning on unread bytes.
                watch_client_poll = false;
            }
        }
        // Walk from back to front so `swap_remove` never invalidates earlier
        // `pollfds` indices.
        for idx in (0..active.len()).rev() {
            let revents = pollfds[idx].revents;
            if revents == 0 {
                continue;
            }
            if (revents & libc::POLLNVAL) != 0 {
                let slot = active.swap_remove(idx);
                out[slot.rank] = Some(Err(SlotError::Failed(format!(
                    "read from rank port {}: invalid socket descriptor",
                    slot.port
                ))));
                continue;
            }
            match active[idx].phase {
                Phase::Writing { .. } => {
                    if (revents & (libc::POLLOUT | libc::POLLHUP | libc::POLLERR)) != 0 {
                        match drive_write(&mut active[idx], &request.body) {
                            Ok(true) => {
                                active[idx].phase = Phase::Reading {
                                    deadline: Instant::now() + read_timeout,
                                };
                            }
                            Ok(false) => {}
                            Err(e) => {
                                let slot = active.swap_remove(idx);
                                out[slot.rank] = Some(Err(SlotError::Failed(e)));
                            }
                        }
                    }
                }
                Phase::Reading { .. } => {
                    if (revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR)) != 0 {
                        match drive_read(&mut active[idx]) {
                            Ok(true) => {
                                let slot = active.swap_remove(idx);
                                let parsed = parse_response(slot.raw)
                                    .map_err(|e| SlotError::Failed(format!("rank port {}: {e}", slot.port)));
                                out[slot.rank] = Some(parsed);
                            }
                            Ok(false) => {}
                            Err(e) => {
                                let slot = active.swap_remove(idx);
                                out[slot.rank] = Some(Err(SlotError::Failed(e)));
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(out
        .into_iter()
        .map(|slot| {
            slot.unwrap_or_else(|| Err(SlotError::Failed("rank fanout produced no response".to_string())))
        })
        .collect())
}

#[cfg(not(unix))]
fn fanout_requests_inner(
    ports: &[u16],
    request: &Request,
    read_timeout: Duration,
    _client_watch: Option<&TcpStream>,
) -> Result<Vec<Result<Response, SlotError>>, ControlForwardError> {
    if ports.len() <= 1 {
        return Ok(ports
            .iter()
            .map(|&port| inner_request_with_timeout(port, request, read_timeout))
            .collect());
    }
    Ok(std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(ports.len());
        for &port in ports {
            handles.push(scope.spawn(move || inner_request_with_timeout(port, request, read_timeout)));
        }
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|_| Err(SlotError::Failed("rank witness thread panicked".to_string())))
            })
            .collect()
    }))
}

#[cfg(not(unix))]
fn inner_request_with_timeout(
    port: u16,
    request: &Request,
    read_timeout: Duration,
) -> Result<Response, SlotError> {
    let mut stream = connect_rank_lane(port).map_err(SlotError::Failed)?;
    stream
        .set_read_timeout(Some(read_timeout))
        .map_err(|e| SlotError::Failed(e.to_string()))?;
    stream
        .set_write_timeout(Some(LANE_WRITE_TIMEOUT.min(read_timeout)))
        .map_err(|e| SlotError::Failed(e.to_string()))?;
    write_rank_request(&mut stream, port, request, None, &mut Vec::new()).map_err(|e| {
        let msg = format!("write to rank port {port}: {e}");
        if matches!(
            e.kind(),
            std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
        ) {
            SlotError::Timeout(msg)
        } else {
            SlotError::Failed(msg)
        }
    })?;
    let mut raw = Vec::with_capacity(4096);
    stream.read_to_end(&mut raw).map_err(|e| {
        let msg = format!("read from rank port {port}: {e}");
        if matches!(
            e.kind(),
            std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
        ) {
            SlotError::Timeout(msg)
        } else {
            SlotError::Failed(msg)
        }
    })?;
    parse_response(raw).map_err(|e| SlotError::Failed(format!("rank port {port}: {e}")))
}

pub(super) fn inner_request(port: u16, request: &Request) -> Result<Response, String> {
    let mut stream = connect_rank_lane(port)?;
    stream
        .set_read_timeout(Some(REQUEST_TIMEOUT))
        .map_err(|e| e.to_string())?;
    stream
        .set_write_timeout(Some(LANE_WRITE_TIMEOUT))
        .map_err(|e| e.to_string())?;
    write_rank_request(&mut stream, port, request, None, &mut Vec::new())
        .map_err(|e| format!("write to rank port {port}: {e}"))?;
    let mut raw = Vec::with_capacity(4096);
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("read from rank port {port}: {e}"))?;
    parse_response(raw).map_err(|e| format!("rank port {port}: {e}"))
}

fn write_all_vectored(stream: &mut TcpStream, mut a: &[u8], mut b: &[u8]) -> std::io::Result<()> {
    use std::io::IoSlice;
    while !a.is_empty() || !b.is_empty() {
        let res = if a.is_empty() {
            stream.write(b)
        } else if b.is_empty() {
            stream.write(a)
        } else {
            stream.write_vectored(&[IoSlice::new(a), IoSlice::new(b)])
        };
        let n = match res {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "failed to write request bytes to rank",
                ));
            }
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if n >= a.len() {
            let rest = n - a.len();
            a = &[];
            b = &b[rest..];
        } else {
            a = &a[n..];
        }
    }
    Ok(())
}

/// Rank-side wave tag plus the optional continuous-join and stamp headers.
pub(super) struct WaveHeaders<'a> {
    pub(super) tag: crate::serve::WaveTag,
    pub(super) join_epoch: Option<u64>,
    pub(super) stamp_override: Option<&'a str>,
}

fn append_number_header(head: &mut Vec<u8>, name: &str, value: u64) {
    head.extend_from_slice(name.as_bytes());
    head.extend_from_slice(b": ");
    crate::serve::write_u64_ascii(head, value);
    head.extend_from_slice(b"\r\n");
}

pub(super) fn build_request_head_into(
    head: &mut Vec<u8>,
    port: u16,
    request: &Request,
    wave: Option<WaveHeaders<'_>>,
) {
    head.clear();
    head.reserve(256 + request.headers.len().saturating_mul(48));
    head.extend_from_slice(request.method.as_bytes());
    head.push(b' ');
    head.extend_from_slice(request.path.as_bytes());
    head.extend_from_slice(b" HTTP/1.1\r\nHost: 127.0.0.1:");
    crate::serve::write_u64_ascii(head, u64::from(port));
    head.extend_from_slice(b"\r\nConnection: close\r\n");
    let stamp_override = wave.as_ref().and_then(|w| w.stamp_override);
    for (name, value) in &request.headers {
        if name.eq_ignore_ascii_case("host")
            || name.eq_ignore_ascii_case("connection")
            || name.eq_ignore_ascii_case("content-length")
            || name.eq_ignore_ascii_case("transfer-encoding")
            || (stamp_override.is_some() && name.eq_ignore_ascii_case(STAMP_HEADER))
        {
            continue;
        }
        head.extend_from_slice(name.as_bytes());
        head.extend_from_slice(b": ");
        head.extend_from_slice(value.as_bytes());
        head.extend_from_slice(b"\r\n");
    }
    if let Some(stamp) = stamp_override {
        head.extend_from_slice(STAMP_HEADER.as_bytes());
        head.extend_from_slice(b": ");
        head.extend_from_slice(stamp.as_bytes());
        head.extend_from_slice(b"\r\n");
    }
    if let Some(wave) = wave {
        append_number_header(head, WAVE_ID_HEADER, wave.tag.id);
        append_number_header(head, WAVE_LANE_HEADER, wave.tag.lane as u64);
        append_number_header(head, WAVE_LANES_HEADER, wave.tag.lanes as u64);
        if let Some(epoch) = wave.join_epoch {
            append_number_header(head, crate::serve::dp_ep_wave::DP_EP_JOIN_HEADER, epoch);
        }
    }
    append_number_header(head, "Content-Length", request.body.len() as u64);
    head.extend_from_slice(b"\r\n");
}

/// Write one request's head and body to a rank reusing a caller-owned header
/// scratch buffer so multi-lane wave writes avoid per-lane header allocations.
pub(super) fn write_rank_request(
    stream: &mut TcpStream,
    port: u16,
    request: &Request,
    wave: Option<WaveHeaders<'_>>,
    head_buf: &mut Vec<u8>,
) -> std::io::Result<()> {
    build_request_head_into(head_buf, port, request, wave);
    write_all_vectored(stream, head_buf, &request.body)
}

/// Issue one read-only internal GET to every rank concurrently in rank order.
pub(super) fn fanout_get(ports: &[u16], path: &str) -> Vec<Result<Response, String>> {
    let request = Request {
        method: "GET".into(),
        path: path.into(),
        headers: Vec::new(),
        body: Vec::new(),
        stream: false,
        body_affinity_hash: None,
        body_content_prefixes: None,
    };
    fanout_requests(ports, &request)
}

pub(super) fn parse_response(raw: Vec<u8>) -> Result<Response, String> {
    let Some(header_end) = find_header_end(&raw) else {
        return Err("response has no header terminator".into());
    };
    let head = match std::str::from_utf8(&raw[..header_end]) {
        Ok(s) => std::borrow::Cow::Borrowed(s),
        Err(_) => String::from_utf8_lossy(&raw[..header_end]),
    };
    let mut lines = head.split("\r\n");
    let status_line = lines.next().ok_or_else(|| "no status line".to_string())?;
    let mut parts = status_line.split_whitespace();
    let _version = parts.next();
    let status: u16 = parts
        .next()
        .and_then(|value| value.parse().ok())
        .ok_or_else(|| format!("bad status line {status_line:?}"))?;
    let body_start = header_end + 4;
    let mut body_end = raw.len();
    // The rank server answers with Content-Length and Connection: close. If a
    // length is present, trust it and drop any trailing bytes.
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if name.trim().eq_ignore_ascii_case("content-length") {
            if let Ok(length) = value.trim().parse::<usize>() {
                if body_end - body_start >= length {
                    body_end = body_start + length;
                }
            }
        }
    }
    Ok(Response {
        status,
        body_range: body_start..body_end,
        raw,
    })
}

/// The front's one error body for a world failure.
fn rank_world_error_body(kind: &str, message: &str) -> String {
    serde_json::json!({
        "error": {
            "message": message,
            "type": "rank_world_error",
            "code": kind,
        }
    })
    .to_string()
}

pub(super) fn write_json_error<W: Write + ?Sized>(
    stream: &mut W,
    code: u16,
    kind: &str,
    message: &str,
) {
    let body = rank_world_error_body(kind, message);
    write_json_body(stream, code, &body);
}

/// Answer a world-aborting failure on a request that has produced no response
/// bytes: `503` + `Retry-After: 1`, so the client retries against the restarted
/// world instead of treating the failure as permanent.
///
/// The `code` and `type` are unchanged from the old `502`: only the status and
/// that header say "this world is gone; try again", which is exactly what a
/// world abort means. A metadata-only disagreement with the world still up
/// keeps its `502`; a SIGINT shutdown keeps `503 server_shutdown` and
/// deliberately carries no `Retry-After`.
pub(super) fn write_abort_json_error<W: Write + ?Sized>(stream: &mut W, kind: &str, message: &str) {
    let body = rank_world_error_body(kind, message);
    write_json_body_retry(stream, 503, &body, Some(1));
}

/// One `503 rank_world_wave_failed` answer.
///
/// A wave whose ranks recorded a pre-launch failure is retryable: the failed
/// wave published nothing, the world is not aborted, and the next wave is a
/// fresh round. The answer therefore carries `Retry-After: 1`, like the
/// rank-side `503 launch_gate_wave_failed` / `503 plan_boundary_timeout` it
/// replaces on the world front (docs/35).
pub(super) fn write_wave_failed_error<W: Write + ?Sized>(stream: &mut W, message: &str) {
    // SIGINT wins over a retryable wave failure: the server is stopping, and
    // the existing drain contract answers `503 server_shutdown` with no
    // `Retry-After` (docs/35, docs/94).
    if crate::serve::shutdown::requested() {
        write_json_error(
            stream,
            503,
            crate::serve::shutdown::CODE,
            crate::serve::shutdown::MESSAGE,
        );
        return;
    }
    let body = rank_world_error_body("rank_world_wave_failed", message);
    write_json_body_retry(stream, 503, &body, Some(1));
}

/// [`write_json_error`] in the lane route's envelope: an Anthropic Messages
/// lane takes the `{"type":"error"}` body its client parses (the front's own
/// `rank_world_error` has no place on that surface), every other route keeps
/// the front's envelope.
pub(super) fn write_lane_json_error<W: Write + ?Sized>(
    stream: &mut W,
    protocol: crate::protocols::WireProtocol,
    code: u16,
    kind: &str,
    message: &str,
) {
    if protocol == crate::protocols::WireProtocol::Messages {
        let body = crate::protocols::anthropic_error(code, message).to_string();
        write_json_body(stream, code, &body);
    } else {
        write_json_error(stream, code, kind, message);
    }
}

/// [`write_abort_json_error`] in the lane route's envelope.
///
/// An unstarted Anthropic Messages lane gets its `{"type":"error"}` body with
/// the same `503` + `Retry-After: 1`; every other route keeps the front's
/// body. The lane's `code` has no field in the Anthropic envelope, exactly as
/// on every other Messages refusal.
pub(super) fn write_lane_abort_error<W: Write + ?Sized>(
    stream: &mut W,
    protocol: crate::protocols::WireProtocol,
    kind: &str,
    message: &str,
) {
    if protocol == crate::protocols::WireProtocol::Messages {
        let body = crate::protocols::anthropic_error(503, message).to_string();
        write_json_body_retry(stream, 503, &body, Some(1));
    } else {
        write_abort_json_error(stream, kind, message);
    }
}

/// One JSON error answer with the front's status line and keep-alive policy.
pub(super) fn write_json_body<W: Write + ?Sized>(stream: &mut W, code: u16, body: &str) {
    write_json_body_retry(stream, code, body, None);
}

/// [`write_json_body`] with an explicit `Retry-After`, if any.
fn write_json_body_retry<W: Write + ?Sized>(
    stream: &mut W,
    code: u16,
    body: &str,
    retry_after: Option<u64>,
) {
    write_json_response(stream, code, body, retry_after, false);
}

/// The HEAD form of a JSON error: the content length describes the error body
/// a GET would return, but no body bytes are written.
fn write_json_head<W: Write + ?Sized>(stream: &mut W, code: u16, body: &str) {
    write_json_response(stream, code, body, None, true);
}

fn format_json_response(
    code: u16,
    body: &str,
    retry_after: Option<u64>,
    head_only: bool,
) -> String {
    let status = match code {
        400 => "400 Bad Request",
        401 => "401 Unauthorized",
        404 => "404 Not Found",
        413 => "413 Payload Too Large",
        429 => "429 Too Many Requests",
        502 => "502 Bad Gateway",
        503 => "503 Service Unavailable",
        504 => "504 Gateway Timeout",
        _ => "500 Internal Server Error",
    };
    // The rank front's `429` carries `Retry-After: 1`; the world front's
    // queue-full answer is the same contract (docs/35). A world abort's 503
    // passes its own `1`; a shutdown 503 passes none.
    let retry_after = retry_after
        .map(|secs| format!("Retry-After: {secs}\r\n"))
        .or_else(|| (code == 429).then(|| "Retry-After: 1\r\n".to_string()))
        .unwrap_or_default();
    format!(
        "HTTP/1.1 {status}\r\n{retry_after}Content-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        if head_only { "" } else { body }
    )
}

fn write_json_response<W: Write + ?Sized>(
    stream: &mut W,
    code: u16,
    body: &str,
    retry_after: Option<u64>,
    head_only: bool,
) {
    let response = format_json_response(code, body, retry_after, head_only);
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
}

#[cfg(test)]
/// Reserves an ephemeral loopback TCP port (`127.0.0.1:0`) via `bind(2)`
/// without calling `listen(2)`. While this guard stays alive, Linux blocks any
/// concurrent test from binding the same port (`EADDRINUSE`) and immediately
/// refuses incoming connections (`ECONNREFUSED`), eliminating ephemeral-port
/// theft flakes under parallel `cargo test`.
pub(super) struct ClosedPortGuard {
    _fd: std::os::fd::OwnedFd,
    port: u16,
}

#[cfg(test)]
impl ClosedPortGuard {
    pub(super) fn bind() -> Self {
        use std::os::fd::{FromRawFd, OwnedFd};

        // SAFETY: creating an IPv4 TCP socket with `SOCK_CLOEXEC` has no
        // preconditions and returns either a valid owned fd or `-1`.
        let raw_fd =
            unsafe { libc::socket(libc::AF_INET, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0) };
        assert!(
            raw_fd >= 0,
            "ClosedPortGuard socket failed: {}",
            std::io::Error::last_os_error()
        );
        // SAFETY: `raw_fd` was just returned by `socket(2)` and is owned here.
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };

        let addr = libc::sockaddr_in {
            sin_family: libc::AF_INET as libc::sa_family_t,
            sin_port: 0,
            sin_addr: libc::in_addr {
                s_addr: u32::from_be_bytes([127, 0, 0, 1]).to_be(),
            },
            sin_zero: [0; 8],
        };
        // SAFETY: `raw_fd` is a valid open socket and `addr` is an initialized
        // `sockaddr_in` of size `size_of::<libc::sockaddr_in>()`.
        let rc = unsafe {
            libc::bind(
                raw_fd,
                (&addr as *const libc::sockaddr_in).cast::<libc::sockaddr>(),
                std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t,
            )
        };
        assert_eq!(
            rc,
            0,
            "ClosedPortGuard bind failed: {}",
            std::io::Error::last_os_error()
        );

        let mut bound = addr;
        let mut bound_len = std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t;
        // SAFETY: `bound` is writable for `bound_len` bytes and `raw_fd` is bound.
        let rc = unsafe {
            libc::getsockname(
                raw_fd,
                (&mut bound as *mut libc::sockaddr_in).cast::<libc::sockaddr>(),
                &mut bound_len,
            )
        };
        assert_eq!(
            rc,
            0,
            "ClosedPortGuard getsockname failed: {}",
            std::io::Error::last_os_error()
        );
        let port = u16::from_be(bound.sin_port);
        assert_ne!(
            port, 0,
            "ClosedPortGuard must receive a non-zero ephemeral port"
        );
        Self { _fd: fd, port }
    }

    pub(super) fn port(&self) -> u16 {
        self.port
    }
}

#[cfg(test)]
mod tests {
    use super::{build_request_head_into, json_body_requests_stream, Request, WaveHeaders};

    #[test]
    fn continuation_dispatch_uses_decoded_last_key_and_keeps_affinity() {
        use crate::serve::continuations::dispatch::READ_HEADER;
        use flate2::{write::GzEncoder, Compression};
        use std::io::Write;
        use std::time::Duration;
        let world =
            super::RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5)).unwrap();
        world.install_request_auth(None);
        for (id, present) in [("\"root\"", true), ("null", false)] {
            let plain = format!(
                r#"{{"continuation_id":"ignored","prompt_cache_key":"aff","continuation_\u0069d":{id}}}"#
            );
            let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
            gz.write_all(plain.as_bytes()).unwrap();
            let mut request = Request {
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                headers: vec![
                    ("Content-Encoding".into(), "gzip".into()),
                    (READ_HEADER.into(), "forged".into()),
                ],
                body: gz.finish().unwrap(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            };
            super::prepare_rank_request(&mut request, &world, None).unwrap();
            assert_eq!(request.body, plain.as_bytes());
            let expected =
                super::super::json_scan::scan_request_json(br#"{"prompt_cache_key":"aff"}"#);
            assert_eq!(request.body_affinity_hash, Some(expected.affinity_hash));
            let tickets: Vec<_> = request
                .headers
                .iter()
                .filter(|(k, _)| k.eq_ignore_ascii_case(READ_HEADER))
                .collect();
            assert_eq!(tickets.len(), usize::from(present));
            assert!(tickets.iter().all(|(_, v)| v.parse::<u64>().is_ok()));
        }
    }

    fn value_requests_stream(body: &[u8]) -> bool {
        serde_json::from_slice::<serde_json::Value>(body)
            .ok()
            .is_some_and(|value| {
                value.get("stream").and_then(|stream| stream.as_bool()) == Some(true)
            })
    }

    #[test]
    fn json_body_requests_stream_matches_dom_semantics() {
        let cases: &[(&[u8], bool)] = &[
            (br#"{"stream":true}"#, true),
            (
                br#"{"model":"deepseek","messages":[{"role":"user","content":"hi"}],"stream":true,"max_tokens":16}"#,
                true,
            ),
            (br#"{"str\u0065am":true,"other":"escaped\"quote"}"#, true),
            (br#"{"stream":false,"stream":true}"#, true),
            (br#"{"stream":true,"stream":false}"#, false),
            (br#"{"stream":true,"stream":"true"}"#, false),
            (br#"{"stream":false}"#, false),
            (br#"{"model":"deepseek","messages":[]}"#, false),
            (br#"{"stream":"true"}"#, false),
            (br#"{"stream":1}"#, false),
            (br#"{"stream":null}"#, false),
            (br#"{"stream":[true]}"#, false),
            (br#"{"stream":{"stream":true}}"#, false),
            (br#"{"nested":{"stream":true}}"#, false),
            (br#"[]"#, false),
            (br#"[true]"#, false),
            (br#"true"#, false),
            (br#"null"#, false),
            (br#"123"#, false),
            (br#""stream""#, false),
            (br#""#, false),
            (br#"not json"#, false),
            (br#"{"stream":true,"messages":[invalid]}"#, false),
            (br#"{"stream":true,"trailing":1"#, false),
            (br#"{"stream":true} trailing"#, false),
            (b"{\"stream\":true,\"bad\":\"\xff\"}", false),
            (b"{\"messages\":[{\"content\":\"bad\xff\"}],\"stream\":true}", false),
            (b"{\"stream\":true,\"messages\":[{\"bad\xff\":\"ok\"}]}", false),
            (br#"{"messages":[{"content":"\uD83D\uDE00"}],"\u0073tream":true}"#, true),
            (br#"{"stream":true,"str\u0065am":null}"#, false),
            (br#"{"stream_options":{"include_usage":true},"content":"upstream"}"#, false),
            (b"{\"messages\":[{\"role\":\"user\",\"content\":\"plain ascii\"}]}", false),
            (b"{\"\\u0073tream\":true}", true),
        ];

        for (body, expected) in cases {
            let actual = json_body_requests_stream(body);
            let dom = value_requests_stream(body);
            assert_eq!(
                actual,
                *expected,
                "json_body_requests_stream mismatch for {:?}",
                String::from_utf8_lossy(body)
            );
            assert_eq!(
                actual,
                dom,
                "json_body_requests_stream diverged from Value for {:?}",
                String::from_utf8_lossy(body)
            );
        }
    }

    #[test]
    fn rank_request_head_preserves_wave_wire_order_and_stamp() {
        let request = Request {
            method: "POST".into(),
            path: "/gen".into(),
            headers: [
                ("hOST", "client"),
                ("Connection", "keep-alive"),
                ("Content-Length", "0"),
                ("TRANSFER-ENCODING", "chunked"),
                ("x-client", "one"),
                ("x-ember-request-stamp", "old"),
                ("x-client", "two"),
            ]
            .map(|(k, v)| (k.into(), v.into()))
            .into(),
            body: vec![0; 12],
            stream: true,
            body_affinity_hash: None,
            body_content_prefixes: None,
        };
        let mut head = Vec::new();
        let prefix = "POST /gen HTTP/1.1\r\nHost: 127.0.0.1:65535\r\nConnection: close\r\n";
        let length = "Content-Length: 12\r\n\r\n";
        let tag = crate::serve::WaveTag {
            id: u64::MAX,
            lane: 0,
            lanes: 128,
        };
        let tags = "X-Ember-Wave-Id: 18446744073709551615\r\nX-Ember-Wave-Lane: 0\r\nX-Ember-Wave-Lanes: 128\r\n";
        let kept = "x-client: one\r\nx-ember-request-stamp: old\r\nx-client: two\r\n";
        for (wave, expected) in [
            (None, format!("{prefix}{kept}{length}")),
            (
                Some(WaveHeaders {
                    tag,
                    join_epoch: None,
                    stamp_override: None,
                }),
                format!("{prefix}{kept}{tags}{length}"),
            ),
            (
                Some(WaveHeaders {
                    tag,
                    join_epoch: Some(0),
                    stamp_override: Some("new"),
                }),
                format!("{prefix}x-client: one\r\nx-client: two\r\nX-Ember-Request-Stamp: new\r\n{tags}X-Ember-Dp-Ep-Join: 0\r\n{length}"),
            ),
        ] {
            build_request_head_into(&mut head, u16::MAX, &request, wave);
            assert_eq!(head, expected.as_bytes());
        }
    }

    #[test]
    fn client_head_keeps_exact_body_prefix_across_split_terminators() {
        use std::io::Read as _;

        let head = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 5\r\n\r\n";
        let wire = [head.as_slice(), b"abc"].concat();
        // A single read, then each possible split within the delimiter.
        for split in [wire.len(), head.len() - 1, head.len() - 2, head.len() - 3] {
            let (first, second) = wire.split_at(split);
            let parsed = super::read_client_head(&mut first.chain(second)).unwrap();
            assert_eq!(parsed.request.path, "/v1/chat/completions");
            assert_eq!(parsed.length, 5);
            assert_eq!(parsed.body, b"abc");
            assert!(parsed.body.capacity() >= parsed.length);
        }

        // Do not read or reserve a missing body at the head-announcement seam.
        let mut head_only = head.as_slice().chain(b"later".as_slice());
        let parsed = super::read_client_head(&mut head_only).unwrap();
        assert_eq!(parsed.body.capacity(), 0);
        let mut later = Vec::new();
        head_only.read_to_end(&mut later).unwrap();
        assert_eq!(later, b"later");
    }

    #[test]
    fn find_header_end_and_direct_body_read_handle_edge_cases() {
        use std::io::Write as _;
        assert_eq!(super::find_header_end(b""), None);
        assert_eq!(super::find_header_end(b"\r\n\r"), None);
        assert_eq!(super::find_header_end(b"\r\n\r\n"), Some(0));
        assert_eq!(super::find_header_end(b"a\r\rb\r\n\r\nc"), Some(4));
        assert_eq!(super::find_header_end(b"a\r\r\n\r\n"), Some(2));
        assert!(super::contains_ascii_ignore_case(
            b"gzip, ChUnKeD",
            b"chunked"
        ));
        assert!(!super::contains_ascii_ignore_case(b"identity", b"chunked"));

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        // Case-insensitive chunked transfer-encoding is still refused.
        let writer = std::thread::spawn(move || {
            let mut client = std::net::TcpStream::connect(addr).unwrap();
            client
                .write_all(b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: GZIP, ChUnKeD\r\n\r\n")
                .unwrap();
        });
        let (mut server, _) = listener.accept().unwrap();
        let err = super::read_client_head(&mut server).err().unwrap();
        writer.join().unwrap();
        assert!(err.to_string().contains("chunked"), "{err}");

        // Direct-into-body read handles >1 MiB bodies and truncated-EOF errors.
        let body_len = (1 << 20) + 12345;
        let expected: Vec<u8> = (0..body_len).map(|i| b'a' + (i % 26) as u8).collect();
        let expected_send = expected.clone();
        let writer = std::thread::spawn(move || {
            let mut client = std::net::TcpStream::connect(addr).unwrap();
            let head =
                format!("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {body_len}\r\n\r\n");
            client.write_all(head.as_bytes()).unwrap();
            client.write_all(&expected_send[..4096]).unwrap();
            client.write_all(&expected_send[4096..]).unwrap();
        });
        let (mut server, _) = listener.accept().unwrap();
        let head = super::read_client_head(&mut server).unwrap();
        let (req, _) = super::read_client_body(&mut server, head).unwrap();
        writer.join().unwrap();
        assert_eq!(req.body, expected);

        let writer = std::thread::spawn(move || {
            let mut client = std::net::TcpStream::connect(addr).unwrap();
            client
                .write_all(
                    b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 100\r\n\r\nshort",
                )
                .unwrap();
        });
        let (mut server, _) = listener.accept().unwrap();
        let head = super::read_client_head(&mut server).unwrap();
        let err = super::read_client_body(&mut server, head).err().unwrap();
        writer.join().unwrap();
        assert!(
            err.to_string().contains("5 of 100 body bytes"),
            "unexpected truncation error: {err}"
        );
    }

    #[test]
    fn zero_copy_parse_response_and_parallel_witness_preserve_order_and_lenient_json() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        // 1. parse_response slices raw without copying and honours Content-Length.
        let r = super::parse_response(
            b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhelloEXTRA".to_vec(),
        )
        .unwrap();
        assert_eq!(r.status, 200);
        assert_eq!(r.body(), b"hello");
        assert!(r.raw.ends_with(b"helloEXTRA"));

        let r2 = super::parse_response(b"HTTP/1.1 204 No Content\r\n\r\n".to_vec()).unwrap();
        assert_eq!(r2.status, 204);
        assert!(r2.body().is_empty());

        // 2. Parallel witness preserves rank-0-first deterministic error order
        //    and lenient JSON field fallbacks identically to Value::get.
        let make_http = |status: &str, body: &[u8]| -> Vec<u8> {
            let mut out = format!(
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )
            .into_bytes();
            out.extend_from_slice(body);
            out
        };
        let server_replies = vec![
            make_http(
                "200 OK",
                br#"{"digest":"old","digest":"aa","frame":7,"extra":[1,{"k":"v"}]}"#,
            ),
            make_http("500 Internal Server Error", b"{}"),
            make_http("200 OK", br#"{"digest":"aa","frame":7}"#),
            make_http("503 Service Unavailable", b"{}"),
        ];
        let mut ports = Vec::new();
        let mut handles = Vec::new();
        for reply in server_replies {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            ports.push(listener.local_addr().unwrap().port());
            handles.push(std::thread::spawn(move || {
                if let Ok((mut s, _)) = listener.accept() {
                    let mut buf = [0u8; 512];
                    let _ = s.read(&mut buf);
                    let _ = s.write_all(&reply);
                }
            }));
        }
        let world = crate::world_proxy::RankWorld::new((0..4i32).collect()).unwrap();
        let err = super::super::verdict::record_witness(&ports, &world, true)
            .err()
            .expect("rank 1 500 must fail");
        for h in handles {
            let _ = h.join();
        }
        assert!(
            err.message().contains("rank 1") && err.message().contains("500"),
            "expected lowest failing rank 1 error, got: {}",
            err.message()
        );

        // 3. Non-object and wrong-typed JSON payloads fall back cleanly (never
        //    misclassified as "not JSON") while malformed JSON still fails.
        for bad_typed in [b"[]".as_slice(), b"null", br#"{"digest":123,"frame":"x"}"#] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let body = make_http("200 OK", bad_typed);
            let h = std::thread::spawn(move || {
                if let Ok((mut s, _)) = listener.accept() {
                    let mut buf = [0u8; 512];
                    let _ = s.read(&mut buf);
                    let _ = s.write_all(&body);
                }
            });
            let w = crate::world_proxy::RankWorld::new(vec![0]).unwrap();
            let err = super::super::verdict::record_witness(&[port], &w, true)
                .err()
                .expect("empty digest must fail");
            let _ = h.join();
            assert!(
                err.message().contains("no completion record digest"),
                "expected empty-digest fallback, got: {}",
                err.message()
            );
        }
    }

    #[test]
    fn poll_fanout_handles_barrier_out_of_order_large_body_and_partial_error() {
        use super::{fanout_get, find_header_end, forward_all, Request};
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::{Arc, Barrier};
        use std::time::Duration;

        // 1. Four-rank lockstep barrier + large 256 KiB POST body + reversed
        //    reply order proves non-blocking poll fanout delivers every rank
        //    concurrently without deadlock and preserves strict 0..4 order.
        let barrier = Arc::new(Barrier::new(4));
        let payload = vec![b'x'; 256 * 1024];
        let mut ports = Vec::new();
        let mut handles = Vec::new();
        for rank in 0..4usize {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            ports.push(listener.local_addr().unwrap().port());
            let b = Arc::clone(&barrier);
            let want_len = payload.len();
            handles.push(std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                // Drain full HTTP headers + 256 KiB body before hitting barrier.
                let mut req_buf = Vec::new();
                let mut tmp = [0u8; 8192];
                loop {
                    let n = stream.read(&mut tmp).unwrap();
                    req_buf.extend_from_slice(&tmp[..n]);
                    if let Some(end) = find_header_end(&req_buf) {
                        if req_buf.len() >= end + 4 + want_len {
                            break;
                        }
                    }
                }
                b.wait();
                // Reply in reverse order (rank 3 fastest, rank 0 slowest).
                std::thread::sleep(Duration::from_millis((3 - rank) as u64 * 2));
                let body = format!("{{\"rank\":{rank}}}");
                let reply = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                stream.write_all(reply.as_bytes()).unwrap();
            }));
        }
        let req = Request {
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            headers: vec![("Content-Type".into(), "application/json".into())],
            body: payload,
            stream: false,
            body_affinity_hash: None,
            body_content_prefixes: None,
        };
        let responses = forward_all(&ports, &req).expect("four-rank fanout succeeds");
        for h in handles {
            h.join().unwrap();
        }
        for (rank, resp) in responses.iter().enumerate() {
            assert_eq!(resp.status, 200);
            assert_eq!(resp.body(), format!("{{\"rank\":{rank}}}").as_bytes());
        }

        // 2. One closed port among four fails only its own slot while its three
        //    healthy siblings still complete and return Ok in rank order.
        let closed = super::ClosedPortGuard::bind();
        let closed_port = closed.port();
        let mut mixed_ports = Vec::new();
        let mut mixed_handles = Vec::new();
        for rank in 0..4usize {
            if rank == 2 {
                mixed_ports.push(closed_port);
                continue;
            }
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            mixed_ports.push(listener.local_addr().unwrap().port());
            mixed_handles.push(std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let mut tmp = [0u8; 512];
                let _ = stream.read(&mut tmp);
                let body = format!("{{\"ok\":{rank}}}");
                let reply = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(reply.as_bytes());
            }));
        }
        let results = fanout_get(&mixed_ports, "/internal/lane?stamp=abc");
        for h in mixed_handles {
            h.join().unwrap();
        }
        assert_eq!(results.len(), 4);
        assert_eq!(results[0].as_ref().unwrap().body(), br#"{"ok":0}"#);
        assert_eq!(results[1].as_ref().unwrap().body(), br#"{"ok":1}"#);
        assert!(results[2].is_err(), "closed rank 2 port must report Err");
        assert_eq!(results[3].as_ref().unwrap().body(), br#"{"ok":3}"#);
        drop(closed);
    }

    #[test]
    fn closed_port_guard_reserves_port_and_refuses_connections() {
        use std::io::ErrorKind;
        use std::net::{TcpListener, TcpStream};

        let guard = super::ClosedPortGuard::bind();
        let port = guard.port();
        assert_eq!(
            TcpListener::bind(("127.0.0.1", port))
                .expect_err("bound-unlistening guard must prevent ephemeral port reuse")
                .kind(),
            ErrorKind::AddrInUse
        );
        assert_eq!(
            TcpStream::connect(("127.0.0.1", port))
                .expect_err("bound-unlistening guard must refuse incoming TCP connects")
                .kind(),
            ErrorKind::ConnectionRefused
        );
    }

    #[test]
    fn tokenize_routes_forward_only_to_rank0() {
        use super::{handle_parsed, RankWorld};
        use std::io::{Read as _, Write as _};
        use std::net::{TcpListener, TcpStream};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use std::time::Duration;

        let rank0_hits = Arc::new(AtomicUsize::new(0));
        let rank1_hits = Arc::new(AtomicUsize::new(0));
        let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
        let p0 = l0.local_addr().unwrap().port();
        let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
        let p1 = l1.local_addr().unwrap().port();
        l1.set_nonblocking(true).unwrap();

        let h0_hits = Arc::clone(&rank0_hits);
        let h0 = std::thread::spawn(move || {
            for _ in 0..4 {
                let (mut s, _) = l0.accept().unwrap();
                let mut buf = [0u8; 1024];
                let _ = s.read(&mut buf);
                h0_hits.fetch_add(1, Ordering::SeqCst);
                let body = r#"{"count":1,"tokens":[42],"max_model_len":4096}"#;
                let reply = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n{body}",
                    body.len()
                );
                s.write_all(reply.as_bytes()).unwrap();
            }
        });

        let world = RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5)).unwrap();
        for path in ["/tokenize", "/v1/tokenize", "/detokenize", "/v1/detokenize"] {
            let pair_l = TcpListener::bind("127.0.0.1:0").unwrap();
            let pair_addr = pair_l.local_addr().unwrap();
            let mut client_end = TcpStream::connect(pair_addr).unwrap();
            let (mut server_end, _) = pair_l.accept().unwrap();
            let req = Request {
                method: "POST".into(),
                path: path.into(),
                headers: vec![("Content-Type".into(), "application/json".into())],
                body: br#"{"prompt":"hi"}"#.to_vec(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            };
            handle_parsed(&mut server_end, req, &[p0, p1], &world).unwrap();
            drop(server_end);
            let mut out = String::new();
            client_end.read_to_string(&mut out).unwrap();
            assert!(out.starts_with("HTTP/1.1 200 OK"), "{path}: {out}");
        }
        h0.join().unwrap();
        if l1.accept().is_ok() {
            rank1_hits.fetch_add(1, Ordering::SeqCst);
        }
        assert_eq!(rank0_hits.load(Ordering::SeqCst), 4);
        assert_eq!(
            rank1_hits.load(Ordering::SeqCst),
            0,
            "peer ranks must never be contacted for /tokenize or /detokenize"
        );
    }

    #[test]
    fn session_delete_fans_out_and_aggregates_204_over_peer_404_without_aborting_world() {
        use super::{handle_parsed, RankWorld};
        use std::io::{Read as _, Write as _};
        use std::net::{TcpListener, TcpStream};
        use std::time::Duration;

        let spawn_mock_rank = |statuses: Vec<&'static str>| {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let handle = std::thread::spawn(move || {
                for status in statuses {
                    let (mut s, _) = listener.accept().unwrap();
                    let mut buf = [0u8; 1024];
                    let _ = s.read(&mut buf);
                    let reply = format!(
                        "HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    s.write_all(reply.as_bytes()).unwrap();
                }
            });
            (port, handle)
        };

        // Case 1 (DP-EP): rank 0 returns 404, rank 1 returns 204 -> proxy returns 204, world stays healthy.
        // Case 2 (unknown): both return 404 -> proxy returns 404.
        // Case 3 (auth error): rank 0 returns 401, rank 1 returns 401 -> proxy returns 401.
        let (p0, h0) = spawn_mock_rank(vec!["404 Not Found", "404 Not Found", "401 Unauthorized"]);
        let (p1, h1) = spawn_mock_rank(vec!["204 No Content", "404 Not Found", "401 Unauthorized"]);
        let world = RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5)).unwrap();

        let expected = [
            "HTTP/1.1 204 No Content",
            "HTTP/1.1 404 Not Found",
            "HTTP/1.1 401 Unauthorized",
        ];
        for expect in expected {
            let pair_l = TcpListener::bind("127.0.0.1:0").unwrap();
            let pair_addr = pair_l.local_addr().unwrap();
            let mut client_end = TcpStream::connect(pair_addr).unwrap();
            let (mut server_end, _) = pair_l.accept().unwrap();
            let req = Request {
                method: "DELETE".into(),
                path: "/v1/sessions/cell%2Fworker-105%2Frun-0".into(),
                headers: Vec::new(),
                body: Vec::new(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            };
            handle_parsed(&mut server_end, req, &[p0, p1], &world).unwrap();
            drop(server_end);
            let mut out = String::new();
            client_end.read_to_string(&mut out).unwrap();
            assert!(out.starts_with(expect), "expected {expect}, got: {out}");
            assert!(
                world.abort_reason().is_none(),
                "204/404 across DP-EP ranks must never abort the world"
            );
        }
        h0.join().unwrap();
        h1.join().unwrap();
    }

    #[test]
    fn continuation_crud_stamps_world_clock_replaces_forged_header_and_agrees_across_expiry() {
        use super::{find_header_end, handle_parsed, prepare_rank_request, RankWorld};
        use crate::rank_group::continuation_clock::{
            effective_continuation_now_ms, parse_continuation_clock_header,
            CONTINUATION_CLOCK_HEADER,
        };
        use crate::serve::continuations::{ContinuationStore, PinBasis};
        use std::io::{Read as _, Write as _};
        use std::net::{TcpListener, TcpStream};
        use std::sync::{Arc, Mutex};
        use std::time::Duration;

        let spawn_store_rank = |local_now_ms: u64, count: usize| {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let seen_clocks = Arc::new(Mutex::new(Vec::<Option<u64>>::new()));
            let seen_clocks_bg = Arc::clone(&seen_clocks);
            let handle = std::thread::spawn(move || {
                let store = ContinuationStore::default();
                for _ in 0..count {
                    let (mut s, _) = listener.accept().unwrap();
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 4096];
                    let header_end = loop {
                        let n = s.read(&mut tmp).unwrap();
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(end) = find_header_end(&buf) {
                            break end;
                        }
                    };
                    let head_str = String::from_utf8_lossy(&buf[..header_end]).into_owned();
                    let content_len: usize = head_str
                        .lines()
                        .find_map(|line| {
                            let (k, v) = line.trim_end_matches('\r').split_once(':')?;
                            k.trim()
                                .eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse::<usize>().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    while buf.len() < header_end + 4 + content_len {
                        let n = s.read(&mut tmp).unwrap();
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                    }
                    let req_line = head_str.lines().next().unwrap_or("");
                    let mut parts = req_line.split_whitespace();
                    let method = parts.next().unwrap_or("");
                    let path = parts.next().unwrap_or("");
                    let body_slice = &buf[header_end + 4..header_end + 4 + content_len];
                    seen_clocks_bg
                        .lock()
                        .unwrap()
                        .push(parse_continuation_clock_header(&head_str));
                    let now_ms = effective_continuation_now_ms(true, &head_str, local_now_ms);
                    let basis = |_: &[serde_json::Value],
                                 _: Option<&[serde_json::Value]>,
                                 _: Option<crate::prefix_cache::CacheSalt>,
                                 _: bool,
                                 _: Option<&[u32]>| PinBasis {
                        token_count: 64,
                        pin_keys: Vec::new(),
                    };
                    let err_status = |code: u16| match code {
                        404 => "404 Not Found",
                        400 => "400 Bad Request",
                        _ => "500 Internal Server Error",
                    };
                    let (status, resp_body) = match (method, path) {
                        ("POST", "/v1/continuations") => {
                            let val: serde_json::Value =
                                serde_json::from_slice(body_slice).unwrap();
                            match store.create_or_append(&val, None, "s", &head_str, now_ms, basis)
                            {
                                Ok(meta) => ("201 Created", meta.to_string()),
                                Err(e) => (
                                    err_status(e.status),
                                    format!("{{\"error\":\"{}\"}}", e.message),
                                ),
                            }
                        }
                        ("GET", "/v1/continuations") => {
                            ("200 OK", store.list("s", now_ms).to_string())
                        }
                        ("GET", p) if p.starts_with("/v1/continuations/") => {
                            let id = &p["/v1/continuations/".len()..];
                            match store.get(id, "s", now_ms) {
                                Ok(meta) => ("200 OK", meta.to_string()),
                                Err(e) => (
                                    err_status(e.status),
                                    format!("{{\"error\":\"{}\"}}", e.message),
                                ),
                            }
                        }
                        _ => ("404 Not Found", "{}".to_string()),
                    };
                    let reply = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                        resp_body.len()
                    );
                    s.write_all(reply.as_bytes()).unwrap();
                }
            });
            (port, seen_clocks, handle)
        };

        let (p0, c0, h0) = spawn_store_rank(1_000, 4);
        let (p1, c1, h1) = spawn_store_rank(50_000, 4);
        let world = RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5)).unwrap();

        let send = |req: Request| -> String {
            let pair_l = TcpListener::bind("127.0.0.1:0").unwrap();
            let pair_addr = pair_l.local_addr().unwrap();
            let mut client_end = TcpStream::connect(pair_addr).unwrap();
            let (mut server_end, _) = pair_l.accept().unwrap();
            handle_parsed(&mut server_end, req, &[p0, p1], &world).unwrap();
            drop(server_end);
            let mut out = String::new();
            client_end.read_to_string(&mut out).unwrap();
            out
        };

        // 1. Create at controlled world clock t = 1_000 with forged client clock 99_999_999.
        world.continuation_clock.set_clock_ms(1_000);
        let create_body =
            br#"{"name":"repo-root","ttl_secs":5,"messages":[{"role":"system","content":"sys"}]}"#
                .to_vec();
        let create_resp = send(Request {
            method: "POST".into(),
            path: "/v1/continuations".into(),
            headers: vec![
                ("Content-Type".into(), "application/json".into()),
                (CONTINUATION_CLOCK_HEADER.into(), "99999999".into()),
            ],
            body: create_body,
            stream: false,
            body_affinity_hash: None,
            body_content_prefixes: None,
        });
        assert!(
            create_resp.starts_with("HTTP/1.1 201 Created"),
            "{create_resp}"
        );

        // 2. Just before expiry (t = 5_999): both skewed ranks return 200 OK.
        world.continuation_clock.set_clock_ms(5_999);
        let get_live = send(Request {
            method: "GET".into(),
            path: "/v1/continuations/repo-root".into(),
            headers: Vec::new(),
            body: Vec::new(),
            stream: false,
            body_affinity_hash: None,
            body_content_prefixes: None,
        });
        assert!(get_live.starts_with("HTTP/1.1 200 OK"), "{get_live}");

        // 3. At exact expiry (t = 6_000): both skewed ranks unanimously return 404 & empty list.
        world.continuation_clock.set_clock_ms(6_000);
        let get_exp = send(Request {
            method: "GET".into(),
            path: "/v1/continuations/repo-root".into(),
            headers: Vec::new(),
            body: Vec::new(),
            stream: false,
            body_affinity_hash: None,
            body_content_prefixes: None,
        });
        assert!(get_exp.starts_with("HTTP/1.1 404 Not Found"), "{get_exp}");

        let list_exp = send(Request {
            method: "GET".into(),
            path: "/v1/continuations".into(),
            headers: Vec::new(),
            body: Vec::new(),
            stream: false,
            body_affinity_hash: None,
            body_content_prefixes: None,
        });
        assert!(list_exp.starts_with("HTTP/1.1 200 OK"), "{list_exp}");
        let list_json: serde_json::Value =
            serde_json::from_str(list_exp.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        assert_eq!(list_json["data"].as_array().unwrap().len(), 0);
        assert!(
            world.abort_reason().is_none(),
            "synchronized world clock must prevent expiry abort: {:?}",
            world.abort_reason()
        );

        h0.join().unwrap();
        h1.join().unwrap();
        assert_eq!(
            *c0.lock().unwrap(),
            vec![Some(1_000), Some(5_999), Some(6_000), Some(6_000)]
        );
        assert_eq!(*c0.lock().unwrap(), *c1.lock().unwrap());

        // 4. Chat generation requests also receive the world clock (replacing forged copies),
        //    while non-chat /v1/models does not.
        let mut chat_req = Request {
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            headers: vec![(CONTINUATION_CLOCK_HEADER.into(), "1".into())],
            body: br#"{"continuation_id":"repo-root","messages":[]}"#.to_vec(),
            stream: false,
            body_affinity_hash: None,
            body_content_prefixes: None,
        };
        prepare_rank_request(&mut chat_req, &world, None).unwrap();
        let stamped: Vec<&str> = chat_req
            .headers
            .iter()
            .filter(|(k, _)| k.eq_ignore_ascii_case(CONTINUATION_CLOCK_HEADER))
            .map(|(_, v)| v.as_str())
            .collect();
        assert_eq!(stamped, vec!["6000"]);

        let mut models_req = Request {
            method: "GET".into(),
            path: "/v1/models".into(),
            headers: Vec::new(),
            body: Vec::new(),
            stream: false,
            body_affinity_hash: None,
            body_content_prefixes: None,
        };
        prepare_rank_request(&mut models_req, &world, None).unwrap();
        assert!(!models_req
            .headers
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case(CONTINUATION_CLOCK_HEADER)));
    }

    #[test]
    fn concurrent_continuation_crud_serializes_fanout_in_identical_order_on_all_ranks() {
        use super::{find_header_end, handle_parsed, RankWorld};
        use crate::rank_group::continuation_clock::parse_continuation_clock_header;
        use std::io::{Read as _, Write as _};
        use std::net::{TcpListener, TcpStream};
        use std::sync::{Arc, Barrier, Mutex};
        use std::time::Duration;

        let spawn_log_rank = || {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let log = Arc::new(Mutex::new(Vec::<(String, u64)>::new()));
            let log_bg = Arc::clone(&log);
            let handle = std::thread::spawn(move || {
                for _ in 0..2 {
                    let (mut s, _) = listener.accept().unwrap();
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 2048];
                    let end = loop {
                        let n = s.read(&mut tmp).unwrap();
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(end) = find_header_end(&buf) {
                            break end;
                        }
                    };
                    let head = String::from_utf8_lossy(&buf[..end]).into_owned();
                    let first_line = head.lines().next().unwrap_or("").to_string();
                    let clk = parse_continuation_clock_header(&head).expect("world clock stamped");
                    log_bg.lock().unwrap().push((first_line, clk));
                    let reply = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
                    s.write_all(reply.as_bytes()).unwrap();
                }
            });
            (port, log, handle)
        };

        let (p0, log0, h0) = spawn_log_rank();
        let (p1, log1, h1) = spawn_log_rank();
        let world = RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5)).unwrap();
        let start = Arc::new(Barrier::new(2));

        let run_one = |method: &'static str, path: &'static str| {
            let w = Arc::clone(&world);
            let b = Arc::clone(&start);
            std::thread::spawn(move || {
                let pair_l = TcpListener::bind("127.0.0.1:0").unwrap();
                let pair_addr = pair_l.local_addr().unwrap();
                let mut client_end = TcpStream::connect(pair_addr).unwrap();
                let (mut server_end, _) = pair_l.accept().unwrap();
                let req = Request {
                    method: method.into(),
                    path: path.into(),
                    headers: Vec::new(),
                    body: Vec::new(),
                    stream: false,
                    body_affinity_hash: None,
                    body_content_prefixes: None,
                };
                b.wait();
                handle_parsed(&mut server_end, req, &[p0, p1], &w).unwrap();
                drop(server_end);
                let mut out = String::new();
                client_end.read_to_string(&mut out).unwrap();
                assert!(out.starts_with("HTTP/1.1 200 OK"), "{out}");
            })
        };

        let t_post = run_one("POST", "/v1/continuations");
        let t_del = run_one("DELETE", "/v1/continuations/alias-x");
        t_post.join().unwrap();
        t_del.join().unwrap();
        h0.join().unwrap();
        h1.join().unwrap();

        let entries0 = log0.lock().unwrap().clone();
        let entries1 = log1.lock().unwrap().clone();
        assert_eq!(entries0.len(), 2);
        assert_eq!(
            entries0, entries1,
            "every rank must observe identical continuation CRUD order and world timestamps"
        );
        assert!(
            entries0[0].1 <= entries0[1].1,
            "serialized CRUD timestamps must be non-decreasing: {entries0:?}"
        );
        assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
    }

    #[test]
    fn front_door_route_table_accepts_every_known_route_and_rejects_unknown_or_wrong_method_without_touching_ranks(
    ) {
        use super::{handle_parsed, RankWorld};
        use crate::serve::api_keys::ApiKeys;
        use std::io::{Read as _, Write as _};
        use std::net::{TcpListener, TcpStream};
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::Arc;
        use std::time::Duration;

        // 1. Verify every generation route is accepted by canonical_route_cow +
        //    allowed_methods + generation_route.
        for path in [
            "/v1/chat/completions",
            "/chat/completions",
            "/v1/completions",
            "/v1/messages",
            "/anthropic/v1/messages",
            "/v1/responses",
            "/api/chat",
            "/api/generate",
        ] {
            let canon = crate::serve::canonical_route_cow(path);
            let allow = crate::serve::allowed_methods(canon.as_ref())
                .unwrap_or_else(|| panic!("generation route {path} missing from allowed_methods"));
            assert!(
                crate::serve::method_allowed(allow, "POST"),
                "POST must be allowed on {path} (Allow: {allow})"
            );
            assert!(
                crate::serve::generation_route("POST", path),
                "POST {path} must be classified as generation"
            );
        }

        // 2. Unknown routes and wrong methods must NEVER connect to any rank.
        let r0 = TcpListener::bind("127.0.0.1:0").unwrap();
        let p0 = r0.local_addr().unwrap().port();
        r0.set_nonblocking(true).unwrap();
        let r1 = TcpListener::bind("127.0.0.1:0").unwrap();
        let p1 = r1.local_addr().unwrap().port();
        r1.set_nonblocking(true).unwrap();
        let world = RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5)).unwrap();

        let send = |w: &RankWorld,
                    ports: &[u16],
                    method: &str,
                    path: &str,
                    headers: Vec<(String, String)>|
         -> String {
            let pair_l = TcpListener::bind("127.0.0.1:0").unwrap();
            let pair_addr = pair_l.local_addr().unwrap();
            let mut client_end = TcpStream::connect(pair_addr).unwrap();
            let (mut server_end, _) = pair_l.accept().unwrap();
            let req = Request {
                method: method.into(),
                path: path.into(),
                headers,
                body: Vec::new(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            };
            handle_parsed(&mut server_end, req, ports, w).unwrap();
            drop(server_end);
            let mut out = String::new();
            client_end.read_to_string(&mut out).unwrap();
            out
        };

        for (method, path, headers) in [
            ("GET", "/v1/sessions", vec![]),
            ("HEAD", "/v1/sessions", vec![]),
            ("POST", "/v1/sessions", vec![]),
            ("DELETE", "/v1/sessions", vec![]),
            (
                "OPTIONS",
                "/v1/sessions",
                vec![("Origin".into(), "http://ui.example".into())],
            ),
            ("GET", "/", vec![]),
            ("GET", "/index.html", vec![]),
            ("GET", "/no-such-route", vec![]),
            ("GET", "/internal/record", vec![]),
            ("GET", "/internal/lane?stamp=abc", vec![]),
            ("POST", "/internal/dp-ep-barrier", vec![]),
            ("POST", "/anthropic/v1/filesxyz", vec![]),
        ] {
            let resp = send(&world, &[p0, p1], method, path, headers);
            assert!(
                resp.starts_with("HTTP/1.1 404 Not Found\r\n"),
                "{method} {path}: expected 404, got {resp}"
            );
            let (_, body) = resp.split_once("\r\n\r\n").expect("HTTP framing");
            if method == "HEAD" {
                assert!(body.is_empty(), "HEAD {path} must have empty body: {resp}");
            } else {
                assert!(
                    body.contains("\"code\":\"not_found\""),
                    "{method} {path}: {resp}"
                );
            }
            assert!(world.abort_reason().is_none(), "{method} {path}");
        }

        // Wrong methods on every known public route -> 405 + exact Allow header, 0 rank traffic.
        for (method, path, expected_allow) in [
            ("GET", "/v1/sessions/cell-1", "DELETE"),
            ("POST", "/v1/sessions/cell-1", "DELETE"),
            ("GET", "/v1/chat/completions", "POST"),
            ("GET", "/chat/completions", "POST"),
            ("GET", "/v1/completions", "POST"),
            ("GET", "/v1/messages", "POST"),
            ("GET", "/anthropic/v1/messages", "POST"),
            ("GET", "/v1/messages/count_tokens", "POST"),
            ("GET", "/anthropic/v1/messages/count_tokens", "POST"),
            ("GET", "/tokenize", "POST"),
            ("GET", "/v1/tokenize", "POST"),
            ("GET", "/detokenize", "POST"),
            ("GET", "/v1/detokenize", "POST"),
            ("POST", "/health", "GET, HEAD"),
            ("POST", "/metrics", "GET, HEAD"),
            ("POST", "/v1/models", "GET, HEAD"),
            ("POST", "/models", "GET, HEAD"),
            ("DELETE", "/v1/models/deepseek-v4", "GET, HEAD"),
            ("POST", "/v1/ember/digest", "GET, HEAD"),
            ("POST", "/api/tags", "GET, HEAD"),
            ("GET", "/api/show", "POST"),
            ("GET", "/v1/files", "POST"),
            ("GET", "/anthropic/v1/files", "POST"),
            ("GET", "/v1/files/f-1", "DELETE"),
            ("POST", "/anthropic/v1/files/f-1", "DELETE"),
            ("PUT", "/v1/continuations", "GET, HEAD, POST"),
            ("POST", "/v1/continuations/root", "GET, HEAD, DELETE"),
            ("GET", "/v1/continuations/root/append", "POST"),
            ("GET", "/v1/continuations/root/fork", "POST"),
            ("DELETE", "/v1/responses", "GET, HEAD, POST"),
            ("OPTIONS", "/v1/chat/completions", "POST"),
        ] {
            let resp = send(&world, &[p0, p1], method, path, vec![]);
            assert!(
                resp.starts_with("HTTP/1.1 405 Method Not Allowed\r\n"),
                "{method} {path}: expected 405, got {resp}"
            );
            assert!(
                resp.contains(&format!("Allow: {expected_allow}\r\n")),
                "{method} {path}: missing Allow: {expected_allow}: {resp}"
            );
            assert!(
                resp.ends_with("\r\n\r\n"),
                "{method} {path}: 405 must carry empty body: {resp}"
            );
            assert!(world.abort_reason().is_none(), "{method} {path}");
        }

        // Auth-before-404 parity on unknown routes when --api-key is configured.
        let authed_world = RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5)).unwrap();
        authed_world.install_request_auth(Some(Arc::new(ApiKeys::from_plain("soak-secret"))));
        let unauth_401 = send(&authed_world, &[p0, p1], "GET", "/v1/sessions", vec![]);
        assert!(
            unauth_401.starts_with("HTTP/1.1 401 Unauthorized\r\n"),
            "{unauth_401}"
        );
        let authed_404 = send(
            &authed_world,
            &[p0, p1],
            "GET",
            "/v1/sessions",
            vec![("Authorization".into(), "Bearer soak-secret".into())],
        );
        assert!(
            authed_404.starts_with("HTTP/1.1 404 Not Found\r\n"),
            "{authed_404}"
        );
        let internal_404 = send(&authed_world, &[p0, p1], "GET", "/internal/record", vec![]);
        assert!(
            internal_404.starts_with("HTTP/1.1 404 Not Found\r\n"),
            "{internal_404}"
        );

        assert!(
            r0.accept().is_err() && r1.accept().is_err(),
            "no unknown route or wrong method may ever open a rank connection"
        );

        // 3. Verify every known non-generation public route with a valid method
        //    reaches the mock ranks and succeeds (never falsely 404/405).
        let stop = Arc::new(AtomicBool::new(false));
        let spawn_echo_rank = |stop_flag: Arc<AtomicBool>| {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            listener.set_nonblocking(true).unwrap();
            let hits = Arc::new(AtomicUsize::new(0));
            let hits_bg = Arc::clone(&hits);
            let handle = std::thread::spawn(move || {
                while !stop_flag.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((mut s, _)) => {
                            let _ = s.set_nonblocking(false);
                            let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
                            let mut buf = [0u8; 2048];
                            let n = s.read(&mut buf).unwrap_or(0);
                            let head = String::from_utf8_lossy(&buf[..n]);
                            let first = head.lines().next().unwrap_or("");
                            let method = first.split_whitespace().next().unwrap_or("");
                            hits_bg.fetch_add(1, Ordering::SeqCst);
                            let reply = if method == "OPTIONS" {
                                "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: http://ui.example\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string()
                            } else if method == "HEAD" {
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\nConnection: close\r\n\r\n".to_string()
                            } else if first.starts_with("DELETE /v1/sessions/") {
                                "HTTP/1.1 204 No Content\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string()
                            } else {
                                let body = r#"{"ok":true}"#;
                                format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                    body.len()
                                )
                            };
                            let _ = s.write_all(reply.as_bytes());
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(2));
                        }
                        Err(_) => break,
                    }
                }
            });
            (port, hits, handle)
        };

        let (ep0, hits0, eh0) = spawn_echo_rank(Arc::clone(&stop));
        let (ep1, hits1, eh1) = spawn_echo_rank(Arc::clone(&stop));
        let known_non_gen = [
            ("GET", "/health", vec![]),
            ("HEAD", "/health", vec![]),
            ("GET", "/metrics", vec![]),
            ("HEAD", "/metrics", vec![]),
            ("GET", "/v1/ember/digest", vec![]),
            ("HEAD", "/v1/ember/digest", vec![]),
            ("GET", "/v1/models", vec![]),
            ("HEAD", "/v1/models", vec![]),
            ("GET", "/models", vec![]),
            ("GET", "/anthropic/v1/models", vec![]),
            ("GET", "/v1/models/deepseek-v4", vec![]),
            ("HEAD", "/v1/models/deepseek-v4", vec![]),
            ("GET", "/api/tags", vec![]),
            ("HEAD", "/api/tags", vec![]),
            ("POST", "/api/show", vec![]),
            ("POST", "/tokenize", vec![]),
            ("POST", "/v1/tokenize", vec![]),
            ("POST", "/detokenize", vec![]),
            ("POST", "/v1/detokenize", vec![]),
            ("DELETE", "/v1/sessions/cell-1", vec![]),
            ("POST", "/v1/continuations", vec![]),
            ("GET", "/v1/continuations", vec![]),
            ("HEAD", "/v1/continuations", vec![]),
            ("GET", "/v1/continuations/root", vec![]),
            ("HEAD", "/v1/continuations/root", vec![]),
            ("DELETE", "/v1/continuations/root", vec![]),
            ("POST", "/v1/continuations/root/append", vec![]),
            ("POST", "/v1/continuations/root/fork", vec![]),
            ("POST", "/v1/messages/count_tokens", vec![]),
            ("POST", "/anthropic/v1/messages/count_tokens", vec![]),
            ("POST", "/v1/files", vec![]),
            ("POST", "/anthropic/v1/files", vec![]),
            ("DELETE", "/v1/files/f-1", vec![]),
            ("DELETE", "/anthropic/v1/files/f-1", vec![]),
            ("GET", "/v1/responses", vec![]),
            ("HEAD", "/v1/responses", vec![]),
        ];
        for (method, path, headers) in known_non_gen {
            let resp = send(&world, &[ep0, ep1], method, path, headers);
            assert!(
                resp.starts_with("HTTP/1.1 200 OK\r\n")
                    || resp.starts_with("HTTP/1.1 204 No Content\r\n"),
                "valid known route {method} {path} must be forwarded, got: {resp}"
            );
            assert!(world.abort_reason().is_none(), "{method} {path}");
        }

        // CORS preflight (`OPTIONS` + `Origin`) forwards ONLY to rank 0.
        let r0_before = hits0.load(Ordering::SeqCst);
        let r1_before = hits1.load(Ordering::SeqCst);
        let preflight = send(
            &world,
            &[ep0, ep1],
            "OPTIONS",
            "/v1/messages",
            vec![("Origin".into(), "http://ui.example".into())],
        );
        assert!(
            preflight.starts_with("HTTP/1.1 204 No Content\r\n"),
            "{preflight}"
        );
        assert_eq!(hits0.load(Ordering::SeqCst), r0_before + 1);
        assert_eq!(
            hits1.load(Ordering::SeqCst),
            r1_before,
            "OPTIONS CORS preflight must forward only to rank 0"
        );

        // `/admin/drain` via direct `handle_parsed` returns drain answer without rank traffic.
        let admin_resp = send(&world, &[p0, p1], "GET", "/admin/drain", vec![]);
        assert!(
            admin_resp.starts_with("HTTP/1.1 405 "),
            "GET /admin/drain: {admin_resp}"
        );

        stop.store(true, Ordering::Relaxed);
        eh0.join().unwrap();
        eh1.join().unwrap();
    }

    #[test]
    fn non_generation_control_timeout_failure_and_disagreement_never_abort_the_world() {
        use super::{handle_parsed_with_control_timeout, RankWorld};
        use std::io::{Read as _, Write as _};
        use std::net::{TcpListener, TcpStream};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};
        use std::time::{Duration, Instant};

        let stop = Arc::new(AtomicBool::new(false));
        let held_sockets: Arc<Mutex<Vec<TcpStream>>> = Arc::new(Mutex::new(Vec::new()));
        let spawn_silent_rank = |stop_flag: Arc<AtomicBool>, hold: Arc<Mutex<Vec<TcpStream>>>| {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            listener.set_nonblocking(true).unwrap();
            let handle = std::thread::spawn(move || {
                while !stop_flag.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((s, _)) => {
                            hold.lock().unwrap().push(s);
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(2));
                        }
                        Err(_) => break,
                    }
                }
            });
            (port, handle)
        };

        let (sp0, sh0) = spawn_silent_rank(Arc::clone(&stop), Arc::clone(&held_sockets));
        let (sp1, sh1) = spawn_silent_rank(Arc::clone(&stop), Arc::clone(&held_sockets));
        let world = RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5)).unwrap();

        // 1. Timeout on every non-generation control path returns 504 and never aborts the world.
        let short_timeout = Duration::from_millis(100);
        for (method, path) in [
            ("GET", "/v1/models"),
            ("POST", "/v1/files"),
            ("DELETE", "/v1/sessions/cell-hung"),
            ("POST", "/v1/continuations"),
            ("GET", "/v1/ember/digest"),
            ("GET", "/metrics"),
            ("HEAD", "/metrics"),
        ] {
            let pair_l = TcpListener::bind("127.0.0.1:0").unwrap();
            let pair_addr = pair_l.local_addr().unwrap();
            let mut client_end = TcpStream::connect(pair_addr).unwrap();
            let (mut server_end, _) = pair_l.accept().unwrap();
            let req = Request {
                method: method.into(),
                path: path.into(),
                headers: Vec::new(),
                body: Vec::new(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            };
            let started = Instant::now();
            handle_parsed_with_control_timeout(
                &mut server_end,
                req,
                &[sp0, sp1],
                &world,
                false,
                short_timeout,
            )
            .unwrap();
            drop(server_end);
            assert!(
                started.elapsed() < Duration::from_secs(2),
                "{method} {path} must fail within bounded control timeout"
            );
            let mut out = String::new();
            client_end.read_to_string(&mut out).unwrap();
            assert!(
                out.starts_with("HTTP/1.1 504 Gateway Timeout\r\n"),
                "{method} {path}: expected 504, got {out}"
            );
            if method == "HEAD" {
                assert!(out.ends_with("\r\n\r\n"), "HEAD must keep empty body: {out}");
            } else {
                assert!(
                    out.contains("\"code\":\"control_request_timeout\""),
                    "{method} {path}: {out}"
                );
            }
            assert!(
                world.abort_reason().is_none(),
                "{method} {path} timeout must never abort the world: {:?}",
                world.abort_reason()
            );
        }

        // 2. Connection refusal on a non-generation route returns 502 and leaves the world healthy.
        let closed = super::ClosedPortGuard::bind();
        for (method, path) in [("GET", "/v1/models"), ("DELETE", "/v1/sessions/cell-dead")] {
            let pair_l = TcpListener::bind("127.0.0.1:0").unwrap();
            let pair_addr = pair_l.local_addr().unwrap();
            let mut client_end = TcpStream::connect(pair_addr).unwrap();
            let (mut server_end, _) = pair_l.accept().unwrap();
            let req = Request {
                method: method.into(),
                path: path.into(),
                headers: Vec::new(),
                body: Vec::new(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            };
            handle_parsed_with_control_timeout(
                &mut server_end,
                req,
                &[closed.port(), closed.port()],
                &world,
                false,
                short_timeout,
            )
            .unwrap();
            drop(server_end);
            let mut out = String::new();
            client_end.read_to_string(&mut out).unwrap();
            assert!(
                out.starts_with("HTTP/1.1 502 Bad Gateway\r\n"),
                "{method} {path}: {out}"
            );
            assert!(
                world.abort_reason().is_none(),
                "{method} {path} connect failure must never abort the world"
            );
        }

        // 3. Disagreement on a non-generation route returns 502 and leaves the world healthy.
        let spawn_once = |status: &'static str, body: &'static str| {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let h = std::thread::spawn(move || {
                let (mut s, _) = listener.accept().unwrap();
                let mut buf = [0u8; 1024];
                let _ = s.read(&mut buf);
                let reply = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = s.write_all(reply.as_bytes());
            });
            (port, h)
        };
        let (dp0, dh0) = spawn_once("200 OK", r#"{"object":"list","data":[]}"#);
        let (dp1, dh1) = spawn_once("500 Internal Server Error", r#"{"error":"transient"}"#);
        {
            let pair_l = TcpListener::bind("127.0.0.1:0").unwrap();
            let pair_addr = pair_l.local_addr().unwrap();
            let mut client_end = TcpStream::connect(pair_addr).unwrap();
            let (mut server_end, _) = pair_l.accept().unwrap();
            let req = Request {
                method: "GET".into(),
                path: "/v1/models".into(),
                headers: Vec::new(),
                body: Vec::new(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            };
            handle_parsed_with_control_timeout(
                &mut server_end,
                req,
                &[dp0, dp1],
                &world,
                false,
                Duration::from_secs(5),
            )
            .unwrap();
            drop(server_end);
            let mut out = String::new();
            client_end.read_to_string(&mut out).unwrap();
            assert!(out.starts_with("HTTP/1.1 502 Bad Gateway\r\n"), "{out}");
            assert!(out.contains("\"code\":\"rank_world_disagrees\""), "{out}");
            assert!(
                world.abort_reason().is_none(),
                "non-generation disagreement must never abort the world"
            );
        }
        dh0.join().unwrap();
        dh1.join().unwrap();

        // 4. Subsequent healthy request on the exact same world succeeds cleanly.
        let (hp0, hh0) = spawn_once("200 OK", r#"{"object":"list","data":[]}"#);
        let (hp1, hh1) = spawn_once("200 OK", r#"{"object":"list","data":[]}"#);
        {
            let pair_l = TcpListener::bind("127.0.0.1:0").unwrap();
            let pair_addr = pair_l.local_addr().unwrap();
            let mut client_end = TcpStream::connect(pair_addr).unwrap();
            let (mut server_end, _) = pair_l.accept().unwrap();
            let req = Request {
                method: "GET".into(),
                path: "/v1/models".into(),
                headers: Vec::new(),
                body: Vec::new(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            };
            handle_parsed_with_control_timeout(
                &mut server_end,
                req,
                &[hp0, hp1],
                &world,
                false,
                Duration::from_secs(5),
            )
            .unwrap();
            drop(server_end);
            let mut out = String::new();
            client_end.read_to_string(&mut out).unwrap();
            assert!(out.starts_with("HTTP/1.1 200 OK\r\n"), "{out}");
            assert!(world.abort_reason().is_none());
        }
        hh0.join().unwrap();
        hh1.join().unwrap();

        stop.store(true, Ordering::Relaxed);
        held_sockets.lock().unwrap().clear();
        sh0.join().unwrap();
        sh1.join().unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn non_generation_client_disconnect_cancels_wait_immediately_without_aborting_world() {
        use super::{handle_parsed_with_control_timeout, RankWorld};
        use std::net::{TcpListener, TcpStream};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};
        use std::time::{Duration, Instant};

        let stop = Arc::new(AtomicBool::new(false));
        let held_sockets: Arc<Mutex<Vec<TcpStream>>> = Arc::new(Mutex::new(Vec::new()));
        let spawn_silent_rank = |stop_flag: Arc<AtomicBool>, hold: Arc<Mutex<Vec<TcpStream>>>| {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            listener.set_nonblocking(true).unwrap();
            let handle = std::thread::spawn(move || {
                while !stop_flag.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((s, _)) => {
                            hold.lock().unwrap().push(s);
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(2));
                        }
                        Err(_) => break,
                    }
                }
            });
            (port, handle)
        };

        let (sp0, sh0) = spawn_silent_rank(Arc::clone(&stop), Arc::clone(&held_sockets));
        let (sp1, sh1) = spawn_silent_rank(Arc::clone(&stop), Arc::clone(&held_sockets));
        let world = RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5)).unwrap();

        // Use a 60 s control timeout so ONLY client-disconnect detection can
        // finish the call quickly.
        let long_timeout = Duration::from_secs(60);
        for (method, path) in [
            ("GET", "/v1/models"),
            ("DELETE", "/v1/sessions/cell-disconnect"),
            ("GET", "/v1/ember/digest"),
        ] {
            let pair_l = TcpListener::bind("127.0.0.1:0").unwrap();
            let pair_addr = pair_l.local_addr().unwrap();
            let client_end = TcpStream::connect(pair_addr).unwrap();
            let (mut server_end, _) = pair_l.accept().unwrap();
            let req = Request {
                method: method.into(),
                path: path.into(),
                headers: Vec::new(),
                body: Vec::new(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            };
            let w = Arc::clone(&world);
            let started = Instant::now();
            let worker = std::thread::spawn(move || {
                handle_parsed_with_control_timeout(
                    &mut server_end,
                    req,
                    &[sp0, sp1],
                    &w,
                    false,
                    long_timeout,
                )
            });
            std::thread::sleep(Duration::from_millis(40));
            drop(client_end);
            let reuse = worker.join().unwrap().unwrap();
            assert!(!reuse, "disconnected client must not recycle keep-alive");
            assert!(
                started.elapsed() < Duration::from_secs(2),
                "{method} {path} must cancel promptly on client disconnect, took {:?}",
                started.elapsed()
            );
            assert!(
                world.abort_reason().is_none(),
                "{method} {path} disconnect must never abort the world: {:?}",
                world.abort_reason()
            );
        }

        stop.store(true, Ordering::Relaxed);
        held_sockets.lock().unwrap().clear();
        sh0.join().unwrap();
        sh1.join().unwrap();
    }
}
