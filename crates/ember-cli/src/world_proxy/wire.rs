//! Client wire handling: request and response types, the head and body
//! readers, response parsing, and the JSON error writers.

use super::*;
#[cfg(test)]
pub(super) fn handle(mut client: TcpStream, ports: &[u16], world: &RankWorld) -> anyhow::Result<()> {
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
pub(super) fn handle_parsed(
    client: &mut TcpStream,
    request: Request,
    ports: &[u16],
    world: &RankWorld,
) -> anyhow::Result<()> {
    if crate::serve::shutdown::requested() {
        write_json_error(
            client,
            503,
            crate::serve::shutdown::CODE,
            crate::serve::shutdown::MESSAGE,
        );
        return Ok(());
    }
    if request.path.starts_with("/internal/") {
        // Rank diagnostics are not a public surface: they differ by rank by
        // construction, and a client must not be able to make the world abort by
        // requesting one.
        write_json_error(client, 404, "not_found", "no such route");
        return Ok(());
    }
    if request.path == "/metrics" || request.path.starts_with("/metrics?") {
        // Per-rank counters are not comparable; the world's metrics are served
        // from rank 0. (A later aggregate would name all ranks.) Rank 0's poll
        // front answers from its last published snapshot, so this forward does
        // not wait for the rank's dispatch loop even mid-wave.
        match inner_request(ports[0], &request) {
            Ok(response) => {
                client.write_all(&response.raw)?;
                client.flush()?;
            }
            Err(e) => write_json_error(client, 502, "rank_world_aborted", &e),
        }
        return Ok(());
    }
    if let Some(reason) = world.abort_reason() {
        write_json_error(client, 502, "rank_world_aborted", &reason);
        return Ok(());
    }
    let request = match buffer_unrelayed_stream(&request) {
        Ok(request) => request,
        Err(e) => {
            write_json_error(client, 400, "bad_request", &e);
            return Ok(());
        }
    };
    // A direct generation still reaches every rank, so its single lane gets
    // the same front identity a wave lane does; otherwise rank-local ids would
    // make identical answers disagree.
    let request = if request.is_generation() {
        let wave_id = NEXT_WAVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        stamped_requests(std::iter::once(&request), wave_id)
            .pop()
            .expect("one request")
    } else {
        request
    };
    if request.relays_stream() {
        // A relayed generation keeps the one-lane path of a direct client
        // (no wave headers) but relays its SSE frames through the same lane
        // verification a wave uses, and publishes its commit block only on
        // agreement.
        let mut lanes = [StreamLane {
            client,
            request: &request,
        }];
        return stream_wave(&mut lanes, ports, world);
    }
    let responses = match forward_all(ports, &request) {
        Ok(responses) => responses,
        Err((rank, e)) => {
            world.abort(rank, format!("rank request failed: {e}"));
            write_json_error(
                client,
                502,
                "rank_world_aborted",
                &format!("rank {rank} did not answer: {e}; no text was published"),
            );
            return Ok(());
        }
    };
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
                    write_json_error(client, 502, failure.kind(), failure.message());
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
                            response.body.len(),
                            first.body.len()
                        ),
                    );
                    write_json_error(client, 502, "rank_world_disagrees", &message);
                }
            }
            return Ok(());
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
    if request.is_generation() && first.status == 200 {
        let mut digests = Vec::with_capacity(ports.len());
        for (rank, port) in ports.iter().enumerate() {
            match inner_get(*port, "/internal/record") {
                Ok(body) => {
                    let value: serde_json::Value = serde_json::from_slice(&body)
                        .map_err(|e| anyhow::anyhow!("rank {rank} record is not JSON: {e}"))?;
                    let digest = value
                        .get("digest")
                        .and_then(|d| d.as_str())
                        .unwrap_or("")
                        .to_string();
                    let frame = value.get("frame").and_then(|f| f.as_i64()).unwrap_or(-1);
                    digests.push((digest, frame));
                }
                Err(e) => {
                    world.abort(rank, format!("rank {rank} record read failed: {e}"));
                    write_json_error(
                        client,
                        502,
                        "rank_world_aborted",
                        &format!("rank {rank} record read failed: {e}"),
                    );
                    return Ok(());
                }
            }
        }
        let (first_digest, first_frame) = &digests[0];
        if first_digest.is_empty() {
            world.abort(0, "rank 0 published no completion record digest");
            write_json_error(
                client,
                502,
                "rank_world_aborted",
                "rank 0 published no completion record digest",
            );
            return Ok(());
        }
        for (rank, (digest, frame)) in digests.iter().enumerate().skip(1) {
            if digest != first_digest || frame != first_frame {
                world.abort(
                    rank,
                    format!("rank {rank} completion record disagrees with rank 0"),
                );
                write_json_error(
                    client,
                    502,
                    "rank_world_disagrees",
                    &format!(
                        "rank {rank} completion record {digest} (frame {frame}) disagrees with \
                         rank 0 {first_digest} (frame {first_frame}); no text was published"
                    ),
                );
                return Ok(());
            }
        }
        serve_out!(
            "[    OK    ] Rank records.  {} ranks agree on digest {} (frame {}, {} bytes of JSON)",
            digests.len(),
            &first_digest[..first_digest.len().min(16)],
            first_frame,
            first.body.len()
        );
    }
    if let Some((rank, _)) = &unverified {
        write_json_error(
            client,
            502,
            "rank_world_unverified",
            &format!("rank {rank} body could not be compared with rank 0; no text was published"),
        );
        return Ok(());
    }
    // `/health` publishes one world-agreed seed answer, not rank 0's local
    // race ([`health::merge_body`]); every other route publishes rank 0's raw
    // bytes verbatim. A body that cannot be merged falls back to rank 0.
    let merged = if request.path.split('?').next() == Some("/health") {
        let bodies: Vec<&[u8]> = responses.iter().map(|r| r.body.as_slice()).collect();
        health::merge_body(&first.body, &bodies)
            .and_then(|body| health::rewrite_body(&first.raw, &body))
    } else {
        None
    };
    match merged {
        Some(raw) => client.write_all(&raw)?,
        None => client.write_all(&first.raw)?,
    }
    client.flush()?;
    Ok(())
}

pub(super) struct Request {
    pub(super) method: String,
    pub(super) path: String,
    pub(super) headers: Vec<(String, String)>,
    pub(super) body: Vec<u8>,
    /// The body asked for a streamed answer (`"stream": true`). Parsed once so
    /// the dispatcher can relay SSE frames instead of waiting for a whole body.
    pub(super) stream: bool,
}

impl Request {
    pub(super) fn is_generation(&self) -> bool {
        // One predicate with the rank dispatch's untagged-cohort refusal and the
        // request path's active gauge.
        crate::serve::generation_route(&self.method, &self.path)
    }

    /// Which streamed shapes the front relays as SSE.
    ///
    /// A relayed lane's frames are forwarded from rank 0 and only its commit
    /// block waits for the world. The comparator decodes an SSE body as ordered
    /// blocks, `event:` name included, so a named Anthropic lifecycle verifies
    /// exactly like a chat `data:` chunk: `/v1/messages` (and DeepSeek's
    /// `/anthropic/` spelling of it) relays with `event: message_stop` as its
    /// commit ([`StreamCommit`]). The Responses stream and the NDJSON Ollama
    /// routes keep the whole-body compare.
    pub(super) fn relays_stream(&self) -> bool {
        self.stream
            && self.is_generation()
            && matches!(
                crate::protocols::WireProtocol::from_path(&self.path),
                crate::protocols::WireProtocol::Chat
                    | crate::protocols::WireProtocol::Completions
                    | crate::protocols::WireProtocol::Messages
            )
    }
}

/// The block that commits a relayed SSE stream.
///
/// A relayed lane's frames reach the client as they arrive; its commit block
/// does not, because that block is the client's success signal and the world
/// must have agreed on the whole stream first. The shape is the route's: chat
/// completions and completions end with the `data: [DONE]` sentinel, and an
/// Anthropic stream ends with its named `message_stop` event - that surface has
/// no `[DONE]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StreamCommit {
    /// `data: [DONE]`.
    Done,
    /// `event: message_stop`.
    MessageStop,
}

impl StreamCommit {
    /// The commit shape of a relayed route. Only a route
    /// [`Request::relays_stream`] accepts is relayed, so the chat sentinel is
    /// the fallback and never a route that emits no `[DONE]`.
    pub(super) fn of(path: &str) -> Self {
        match crate::protocols::WireProtocol::from_path(path) {
            crate::protocols::WireProtocol::Messages => Self::MessageStop,
            _ => Self::Done,
        }
    }

    /// Whether this complete SSE block is the stream's commit frame.
    pub(super) fn closes(self, block: &[u8]) -> bool {
        match self {
            Self::Done => block == SSE_DONE,
            Self::MessageStop => block_event(block) == Some("message_stop"),
        }
    }

    /// Whether `pending` could still become the commit frame. A prefix of the
    /// commit must never reach the client before the world agrees, and a tail
    /// truncated before its frame ended is withheld rather than published as
    /// success.
    pub(super) fn could_close(self, pending: &[u8]) -> bool {
        match self {
            Self::Done => SSE_DONE.starts_with(pending),
            Self::MessageStop => match pending.iter().position(|byte| *byte == b'\n') {
                // The event line is complete: only `message_stop` is held, and
                // a complete block without its blank line is still held.
                Some(end) => &pending[..end] == b"event: message_stop",
                None => b"event: message_stop".starts_with(pending),
            },
        }
    }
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
}

/// Parse the request line and headers of one client request.
///
/// The request's `body` and `stream` are not populated yet: the caller
/// announces the head to the gather here, then reads the body with
/// [`read_client_body`]. A body that never completes never joins a wave.
pub(super) fn read_client_head(stream: &mut TcpStream) -> anyhow::Result<ClientHead> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    let header_end = loop {
        if let Some(pos) = find_header_end(&buf) {
            break pos;
        }
        if buf.len() >= MAX_HEADER {
            anyhow::bail!("header block exceeds {MAX_HEADER} B");
        }
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            anyhow::bail!("connection closed before the header block ended");
        }
        buf.extend_from_slice(&chunk[..n]);
    };
    // The head is complete: this is the arrival instant the gather uses.
    let head_at = Instant::now();
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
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
    let mut headers = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let Some((name, value)) = line.split_once(':') else {
            anyhow::bail!("malformed header line");
        };
        headers.push((name.trim().to_string(), value.trim().to_string()));
    }
    let header = |name: &str| {
        headers
            .iter()
            .find(|(field, _)| field.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    };
    if matches!(header("transfer-encoding"), Some(v) if v.to_ascii_lowercase().contains("chunked"))
    {
        anyhow::bail!("chunked request bodies are not supported by the world front");
    }
    let length: usize = match header("content-length") {
        Some(value) => value
            .parse()
            .map_err(|_| anyhow::anyhow!("bad content-length"))?,
        None => 0,
    };
    Ok(ClientHead {
        request: Request {
            method,
            path,
            headers,
            body: Vec::new(),
            stream: false,
        },
        body: buf[header_end + 4..].to_vec(),
        length,
        head_at,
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
pub(super) fn read_client_body(
    stream: &mut TcpStream,
    head: ClientHead,
) -> anyhow::Result<(Request, Instant)> {
    let ClientHead {
        mut request,
        mut body,
        length,
        head_at,
    } = head;
    if length > MAX_BODY {
        return Err(anyhow::Error::new(RequestTooLarge { length }));
    }
    let mut chunk = [0u8; 8192];
    while body.len() < length {
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            anyhow::bail!(
                "connection closed with {} of {length} body bytes",
                body.len()
            );
        }
        body.extend_from_slice(&chunk[..n]);
    }
    body.truncate(length);
    request.stream = serde_json::from_slice::<serde_json::Value>(&body)
        .ok()
        .is_some_and(|value| value.get("stream").and_then(|stream| stream.as_bool()) == Some(true));
    request.body = body;
    Ok((request, head_at))
}

/// Read one whole request. The world front's accept loop uses the split
/// [`read_client_head`]/[`read_client_body`] pair so it can announce the head;
/// the one-request test helper and the parse tests need only the request.
#[cfg(test)]
pub(super) fn read_request(stream: &mut TcpStream) -> anyhow::Result<Request> {
    let head = read_client_head(stream)?;
    read_client_body(stream, head).map(|(request, _)| request)
}

pub(super) fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|window| window == b"\r\n\r\n")
}

pub(super) fn clone_request(request: &Request) -> Request {
    Request {
        method: request.method.clone(),
        path: request.path.clone(),
        headers: request.headers.clone(),
        body: request.body.clone(),
        stream: request.stream,
    }
}

/// Rewrite a streaming generation onto the buffered path: the ranks answer one
/// whole body, which the front compares and publishes exactly as it does for a
/// request that never asked to stream.
pub(super) fn force_buffered(request: &Request) -> Result<Request, String> {
    if !request.is_generation() || request.body.is_empty() {
        return Ok(clone_request(request));
    }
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
    let body = serde_json::to_vec(&*object).map_err(|e| e.to_string())?;
    serve_err!("[  NOTE  ] World.  streaming request buffered until every rank commits");
    Ok(Request {
        method: request.method.clone(),
        path: request.path.clone(),
        headers: request.headers.clone(),
        body,
        stream: false,
    })
}

/// Buffer a `stream: true` request the front does not relay as SSE. A relayed
/// lane is one [`Request::relays_stream`] names: the chat sentinel shapes and
/// the named Anthropic Messages lifecycle. The Responses stream and the NDJSON
/// Ollama routes must never reach the relay, and neither may a lane that asked
/// to stream on a route with no SSE answer at all.
pub(super) fn buffer_unrelayed_stream(request: &Request) -> Result<Request, String> {
    if request.stream && request.is_generation() && !request.relays_stream() {
        return force_buffered(request);
    }
    Ok(clone_request(request))
}

pub(super) struct Response {
    pub(super) status: u16,
    pub(super) body: Vec<u8>,
    pub(super) raw: Vec<u8>,
}

pub(super) fn forward_all(ports: &[u16], request: &Request) -> Result<Vec<Response>, (usize, String)> {
    // All ranks must receive the request before any of them launches: the
    // first rank's `graph_launch` waits at the world gate for its peers, so a
    // sequential forward deadlocks until the 600 s gate timeout. Send every
    // request first, then collect in rank order.
    let mut responses = Vec::with_capacity(ports.len());
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(ports.len());
        for port in ports {
            handles.push(scope.spawn(move || inner_request(*port, request)));
        }
        for (rank, handle) in handles.into_iter().enumerate() {
            match handle.join() {
                Ok(Ok(response)) => responses.push(response),
                Ok(Err(e)) => return Err((rank, e)),
                Err(_) => return Err((rank, "rank forward thread panicked".to_string())),
            }
        }
        Ok(responses)
    })
}

pub(super) fn inner_request(port: u16, request: &Request) -> Result<Response, String> {
    let mut stream = connect_rank_lane(port)?;
    stream
        .set_read_timeout(Some(REQUEST_TIMEOUT))
        .map_err(|e| e.to_string())?;
    stream
        .set_write_timeout(Some(LANE_WRITE_TIMEOUT))
        .map_err(|e| e.to_string())?;
    write_request(&mut stream, port, request)
        .map_err(|e| format!("write to rank port {port}: {e}"))?;
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("read from rank port {port}: {e}"))?;
    parse_response(raw).map_err(|e| format!("rank port {port}: {e}"))
}

/// Write one request's head and body to a rank. The client's own `Host`,
/// connection and length headers are replaced; everything else (including a
/// wave tag) is forwarded verbatim.
pub(super) fn write_request(stream: &mut TcpStream, port: u16, request: &Request) -> std::io::Result<()> {
    let mut head = format!(
        "{} {} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n",
        request.method, request.path
    );
    for (name, value) in &request.headers {
        if name.eq_ignore_ascii_case("host")
            || name.eq_ignore_ascii_case("connection")
            || name.eq_ignore_ascii_case("content-length")
            || name.eq_ignore_ascii_case("transfer-encoding")
        {
            continue;
        }
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    head.push_str(&format!("Content-Length: {}\r\n\r\n", request.body.len()));
    stream.write_all(head.as_bytes())?;
    stream.write_all(&request.body)
}

pub(super) fn inner_get(port: u16, path: &str) -> Result<Vec<u8>, String> {
    let (status, body) = inner_get_status(port, path)?;
    if status != 200 {
        return Err(format!("{path} answered {status}"));
    }
    Ok(body)
}

/// One internal read with its status, for a caller that must tell "this rank
/// has no record" (404, a fallback) from "this rank is broken" (abort).
pub(super) fn inner_get_status(port: u16, path: &str) -> Result<(u16, Vec<u8>), String> {
    let request = Request {
        method: "GET".into(),
        path: path.into(),
        headers: Vec::new(),
        body: Vec::new(),
        stream: false,
    };
    let response = inner_request(port, &request)?;
    Ok((response.status, response.body))
}

pub(super) fn parse_response(raw: Vec<u8>) -> Result<Response, String> {
    let Some(header_end) = find_header_end(&raw) else {
        return Err("response has no header terminator".into());
    };
    let head = String::from_utf8_lossy(&raw[..header_end]).to_string();
    let mut lines = head.split("\r\n");
    let status_line = lines.next().ok_or_else(|| "no status line".to_string())?;
    let mut parts = status_line.split_whitespace();
    let _version = parts.next();
    let status: u16 = parts
        .next()
        .and_then(|value| value.parse().ok())
        .ok_or_else(|| format!("bad status line {status_line:?}"))?;
    let mut body = raw[header_end + 4..].to_vec();
    // The rank server answers with Content-Length and Connection: close. If a
    // length is present, trust it and drop any trailing bytes.
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if name.trim().eq_ignore_ascii_case("content-length") {
            if let Ok(length) = value.trim().parse::<usize>() {
                if body.len() >= length {
                    body.truncate(length);
                }
            }
        }
    }
    Ok(Response { status, body, raw })
}

pub(super) fn write_json_error<W: Write + ?Sized>(stream: &mut W, code: u16, kind: &str, message: &str) {
    let body = serde_json::json!({
        "error": {
            "message": message,
            "type": "rank_world_error",
            "code": kind,
        }
    })
    .to_string();
    write_json_body(stream, code, &body);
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

/// One JSON error answer with the front's status line and keep-alive policy.
pub(super) fn write_json_body<W: Write + ?Sized>(stream: &mut W, code: u16, body: &str) {
    let status = match code {
        400 => "400 Bad Request",
        413 => "413 Payload Too Large",
        429 => "429 Too Many Requests",
        502 => "502 Bad Gateway",
        503 => "503 Service Unavailable",
        _ => "500 Internal Server Error",
    };
    // The rank front's `429` carries `Retry-After: 1`; the world front's
    // queue-full answer is the same contract.
    let retry_after = if code == 429 {
        "Retry-After: 1\r\n"
    } else {
        ""
    };
    let response = format!(
        "HTTP/1.1 {status}\r\n{retry_after}Content-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
}
