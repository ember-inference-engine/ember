//! `NetConn`, its connection guard, `write_http` and the MTP preflight; moved out of `serve.rs` unchanged (wave 0).
use super::*;

/// Signals the pipelined reader when the owning `NetConn` goes away.
///
/// This is a field, not a `Drop` on `NetConn` itself: routing paths must be
/// able to move the stream out of a temporary `NetConn`, and a type implementing
/// `Drop` cannot lose a field. Declared before `stream` so the signal runs
/// before the socket closes (and its fd can be reused by another thread).
pub(crate) struct ConnectionGuard {
    pub(crate) fd: std::os::fd::RawFd,
    pub(crate) watched: bool,
    pub(crate) started: bool,
    pub(crate) keep_alive: bool,
}

impl ConnectionGuard {
    pub(crate) fn none() -> Self {
        Self {
            fd: -1,
            watched: false,
            started: false,
            keep_alive: false,
        }
    }

    pub(crate) fn watched(fd: std::os::fd::RawFd) -> Self {
        Self {
            fd,
            watched: true,
            started: false,
            keep_alive: true,
        }
    }

    pub(crate) fn disown(&mut self) {
        self.watched = false;
    }

    pub(crate) fn mark_started(&mut self) {
        self.started = true;
    }

    pub(crate) fn set_keep_alive(&mut self, keep_alive: bool) {
        self.keep_alive = keep_alive;
    }
}

impl Drop for ConnectionGuard {
    fn drop(&mut self) {
        if !self.watched {
            return;
        }
        crate::serve::front::finish_connection(self.fd, self.keep_alive && self.started);
    }
}

/// One client connection, and what dispatch has already done with it.
///
/// The listener hands the socket here; from then on the only code allowed to
/// write an error is the dispatch layer, and only while `started` is false. A
/// response that has begun (a JSON reply or an SSE header) is never replaced by
/// a second HTTP response: the status line is already on the wire, and a strict
/// SSE client would read the error body as another event.
///
/// `counted` is the exactly-once guard for `ember_errors_total`. It is set by
/// `record_error`, whichever seam rejects or fails this request first.
pub(crate) struct NetConn {
    /// Runs before `stream` is closed; see [`ConnectionGuard`].
    pub(crate) guard: ConnectionGuard,
    pub(crate) stream: std::net::TcpStream,
    pub(crate) started: bool,
    /// The response framing is SSE, so a post-header failure may append a
    /// typed terminal frame (`data: {error}` or a protocol-named event). False
    /// for JSON and the plain non-streaming chat reply.
    pub(crate) sse: bool,
    /// The response framing is Ollama NDJSON, whose terminal failure is one
    /// `{"error":...}` line rather than an SSE frame.
    pub(crate) ndjson: bool,
    pub(crate) counted: bool,
    /// Whether this connection already received the protocol's typed terminal
    /// error frame. A later failure on the same request must not append a second
    /// error after an incomplete-call terminal, and the generic dispatch seam
    /// must not duplicate a frame a shape-specific seam already wrote.
    pub(crate) stream_failure_sent: bool,
    /// True when the request arrived on a pipelined connection (more requests
    /// were already buffered). A length-delimited JSON reply keeps it open;
    /// SSE and NDJSON are delimited by close, so they clear this.
    pub(crate) keep_alive: bool,
    /// When set, response bytes are collected here instead of written. A
    /// continuous admission uses this to hold the rank-local refusal until the
    /// world's confirmation decides whether every rank refused the lane; a
    /// retry discards the buffer, a refusal sends it. `None` (every
    /// non-continuous path) writes straight to the socket.
    pub(crate) deferred: Option<Vec<u8>>,
    /// The pre-token keep-alive interval for a multi-choice completion group,
    /// set by the serving layer (`--sse-keepalive`). The single-request and
    /// batch paths pass the interval to their own guards; this field lets the
    /// group driver stay independent of `Serving` for the CPU host.
    pub(crate) keepalive_interval: std::time::Duration,
    /// A `HEAD` request borrows the matching `GET` handler; the headers are
    /// identical and the body is suppressed (`write_http_with_id`).
    pub(crate) head: bool,
    /// The generated or echoed `x-request-id` for a generation response
    /// (`helios/src/server/http.rs:39-43`). `None` on non-generation routes,
    /// exactly where the official router has no such handler.
    pub(crate) request_id: Option<String>,
    /// The request's `Origin` when `--cors-origin` lists it. Every response
    /// writer then adds the CORS grant; `None` writes no CORS header at all,
    /// which is the default for an agent client and for an unlisted origin.
    pub(crate) cors_origin: Option<String>,
}

impl std::io::Write for NetConn {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if let Some(buffer) = self.deferred.as_mut() {
            buffer.extend_from_slice(buf);
            return Ok(buf.len());
        }
        self.stream.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if self.deferred.is_some() {
            return Ok(());
        }
        self.stream.flush()
    }
}

impl NetConn {
    pub(crate) fn new(stream: std::net::TcpStream) -> Self {
        let fd = std::os::fd::AsRawFd::as_raw_fd(&stream);
        let watched = crate::serve::front::is_watched(fd);
        Self {
            guard: if watched {
                ConnectionGuard::watched(fd)
            } else {
                ConnectionGuard::none()
            },
            stream,
            started: false,
            sse: false,
            ndjson: false,
            counted: false,
            stream_failure_sent: false,
            keep_alive: watched,
            deferred: None,
            keepalive_interval: std::time::Duration::ZERO,
            head: false,
            request_id: None,
            cors_origin: None,
        }
    }

    /// A connection whose response bytes are buffered until
    /// [`Self::release_deferred`] or discarded by [`Self::into_stream`]. Used
    /// only while a continuous admission waits for the world's decision.
    pub(crate) fn new_deferred(stream: std::net::TcpStream) -> Self {
        let mut conn = Self::new(stream);
        conn.deferred = Some(Vec::new());
        conn
    }

    /// Send everything buffered and return to writing straight to the socket.
    /// A client that left is a warning, not an exit.
    pub(crate) fn release_deferred(&mut self) {
        let Some(bytes) = self.deferred.take() else {
            return;
        };
        if bytes.is_empty() {
            return;
        }
        use std::io::Write;
        if let Err(e) = self
            .stream
            .write_all(&bytes)
            .and_then(|()| self.stream.flush())
        {
            serve_err!("[  warn  ] client left before the deferred response: {e}");
        }
    }

    /// Drop buffered bytes without sending them. The connection is re-queued.
    pub(crate) fn discard_deferred(&mut self) {
        self.deferred = None;
    }

    /// Drop buffered bytes and give the stream back. The connection never
    /// started (its admission was retried), so the caller can re-queue it.
    pub(crate) fn into_stream(mut self) -> std::net::TcpStream {
        self.deferred = None;
        self.guard.disown();
        self.keep_alive = false;
        self.stream
    }

    /// Stop owning the pipelined connection's completion signal. Called before
    /// a routing-only `NetConn` gives its stream to a later handler.
    pub(crate) fn disown(&mut self) {
        self.guard.disown();
        self.keep_alive = false;
    }

    /// Mark that a status line has been written.
    pub(crate) fn mark_started(&mut self) {
        self.started = true;
        self.guard.mark_started();
    }

    /// The CORS grant this response carries, or `""`. Echoing one configured
    /// origin (never `*`) keeps a response cacheable per origin through
    /// `Vary: Origin`.
    pub(crate) fn cors_block(&self) -> String {
        match self.cors_origin.as_deref() {
            Some(origin) => cors_headers(origin),
            None => String::new(),
        }
    }

    /// Write a complete response; a client that has already gone is a warning,
    /// not an exit. A server that dies because one shopper closed the tab is
    /// not a server.
    pub(crate) fn reply(&mut self, status: &str, body: &str) {
        self.mark_started();
        let keep_alive = self.keep_alive;
        let request_id = self.request_id.clone();
        let cors = self.cors_block();
        if let Err(e) = write_http_with_id(
            self,
            status,
            body,
            keep_alive,
            self.head,
            request_id.as_deref(),
            &cors,
        ) {
            serve_err!("[  warn  ] client left before the response: {e}");
        }
    }

    /// Commit an SSE response. From this point the handler may only write
    /// events, never a different status line. A client that already sent FIN
    /// is detected here (one non-blocking `peek`), so a batch lane that left
    /// before its first token is skipped instead of prefetched.
    pub(crate) fn begin_sse(&mut self) -> Result<()> {
        self.mark_started();
        self.sse = true;
        // An SSE body has no length; close is what ends it for an HTTP/1.1
        // client. A pipelined connection stops after this response.
        self.keep_alive = false;
        self.guard.set_keep_alive(false);
        if peer_closed(&self.stream) {
            anyhow::bail!("client closed before the stream started");
        }
        let mut headers = Vec::new();
        let cors = self.cors_block();
        write_sse_headers(&mut headers, self.request_id.as_deref(), &cors)?;
        match self.deferred.as_mut() {
            // A deferred admission can already hold body bytes: an MTP lane
            // publishes its admission token while its prefill stages, before
            // this header exists. The header still has to be the first bytes on
            // the wire, so it goes to the front of the buffer, never after the
            // buffered token.
            Some(buffer) => {
                let mut bytes = headers;
                bytes.append(buffer);
                *buffer = bytes;
            }
            None => {
                use std::io::Write;
                self.write_all(&headers)?;
                self.flush()?;
            }
        }
        Ok(())
    }

    /// Commit an Ollama NDJSON response. A streamed Ollama reply is one JSON
    /// object per line, so it needs its own content type and no SSE framing.
    pub(crate) fn begin_ndjson(&mut self) -> Result<()> {
        self.mark_started();
        self.ndjson = true;
        self.keep_alive = false;
        self.guard.set_keep_alive(false);
        if peer_closed(&self.stream) {
            anyhow::bail!("client closed before the stream started");
        }
        let request_id = self.request_id.clone();
        let cors = self.cors_block();
        write_ndjson_headers(self, request_id.as_deref(), &cors)
    }

    /// Write an error body if the response has not started. A committed
    /// response is left alone, never followed by a second status line.
    pub(crate) fn write_error(&mut self, status: &str, body: &str) -> bool {
        self.write_error_retry(status, body, None)
    }

    /// [`NetConn::write_error`] with an optional `Retry-After` header.
    pub(crate) fn write_error_retry(
        &mut self,
        status: &str,
        body: &str,
        retry_after: Option<u64>,
    ) -> bool {
        if self.started {
            serve_err!(
                "[  warn  ] response already started; not replacing it with an error status"
            );
            return false;
        }
        self.mark_started();
        let keep_alive = self.keep_alive;
        let request_id = self.request_id.clone();
        let cors = self.cors_block();
        if let Err(e) = write_http_with_retry(
            self,
            status,
            body,
            keep_alive,
            self.head,
            request_id.as_deref(),
            retry_after,
            &cors,
        ) {
            serve_err!("[  warn  ] client left before the error response: {e}");
        }
        true
    }

    /// Answer a failed request if no response has started. Returns whether a
    /// body was written; a stream that already began is closed, not re-answered.
    pub(crate) fn fail_for(
        &mut self,
        protocol: WireProtocol,
        err: &anyhow::Error,
        context_dead: bool,
    ) -> bool {
        if self.started {
            serve_err!("[  warn  ] response already started; closing instead of a second reply");
            return false;
        }
        let (status, body) = error_response_for(protocol, err, context_dead);
        let retry_after = if context_dead {
            None
        } else {
            retry_after_for(err)
        };
        self.write_error_retry(status, &body, retry_after)
    }
}

pub(crate) fn reply_done(stream: &mut dyn std::io::Write) {
    if let Err(e) = write_sse_done(stream) {
        serve_err!("[  warn  ] client left before the stream ended: {e}");
    }
}

pub(crate) fn write_http<W: std::io::Write + ?Sized>(
    stream: &mut W,
    status: &str,
    body: &str,
    keep_alive: bool,
) -> Result<()> {
    write_http_with_id(stream, status, body, keep_alive, false, None, "")
}

/// [`write_http`] plus the transport extensions a generation response owns: a
/// `HEAD` request sends the same headers without the body, the official
/// `x-request-id` header (`helios/src/server/http.rs:39-43`) is added when the
/// route minted or echoed one, and `cors` is the already-rendered CORS grant
/// (empty unless `--cors-origin` matched this request's `Origin`).
pub(crate) fn write_http_with_id<W: std::io::Write + ?Sized>(
    stream: &mut W,
    status: &str,
    body: &str,
    keep_alive: bool,
    head: bool,
    request_id: Option<&str>,
    cors: &str,
) -> Result<()> {
    write_http_with_retry(
        stream, status, body, keep_alive, head, request_id, None, cors,
    )
}

/// [`write_http_with_id`] plus an optional `Retry-After` header. Only a typed
/// retryable refusal (a plan boundary that made no progress) sets it; every
/// other status keeps the exact byte shape it had.
pub(crate) fn write_http_with_retry<W: std::io::Write + ?Sized>(
    stream: &mut W,
    status: &str,
    body: &str,
    keep_alive: bool,
    head: bool,
    request_id: Option<&str>,
    retry_after: Option<u64>,
    cors: &str,
) -> Result<()> {
    let response = http_response_bytes(
        status,
        body,
        keep_alive,
        head,
        request_id,
        retry_after,
        cors,
    );
    stream.write_all(&response)?;
    stream.flush()?;
    Ok(())
}

/// The exact bytes of one JSON response. The transport writer and the lane
/// publication choke point share this function, so the gated final reply cannot
/// drift from the bytes every other responder writes.
pub(crate) fn http_response_bytes(
    status: &str,
    body: &str,
    keep_alive: bool,
    head: bool,
    request_id: Option<&str>,
    retry_after: Option<u64>,
    cors: &str,
) -> Vec<u8> {
    let connection = if keep_alive { "keep-alive" } else { "close" };
    let request_id = request_id
        .map(|id| format!("x-request-id: {id}\r\n"))
        .unwrap_or_default();
    let retry_after = retry_after
        .map(|seconds| format!("Retry-After: {seconds}\r\n"))
        .unwrap_or_default();
    format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
         Connection: {connection}\r\n{request_id}{retry_after}{cors}\r\n{}",
        body.len(),
        if head { "" } else { body }
    )
    .into_bytes()
}

/// Validate the speculative package surface before any device work.
///
/// `prepare_session_with_required` opens, verifies and plans the package, then
/// creates the CUDA context and maps cache pages. A `--mtp` request on an
/// incompatible package must be refused before that point, so this
/// function performs the same package-only reads first: manifest, signed model
/// and serving contracts, load plan, tokenizer id space and the ABI-4 tables.
/// Signature verification still happens in `prepare_session`; a refusal here is
/// based on signed *declarations* and can only be more restrictive, never a
/// way to serve an unverified package.
pub(crate) fn preflight_mtp(
    package: &Path,
    publisher: &Path,
    admission: &ember_core::payload2::AdmissionOptions,
) -> Result<crate::mtp_serve::PackageEligibility> {
    use crate::mtp_serve::{PackageEligibility, SpecPackageFacts, SpeculativeCatalog};
    // Open-or-reuse under the same lock as `prepare_session_admitted`: a
    // `--gpus --mtp` world must have one Payload2 (and one deferred pass), not
    // one per rank thread.
    let auth = crate::session::auth_lock();
    let mut pkg = match crate::contract_stage::cached_payload2(package) {
        Some(p2) => ember_core::Package::from_payload2(package, p2)?,
        None => ember_core::Package::open(package)?,
    };
    if let Some(p2) = pkg.payload2_shared() {
        crate::contract_stage::remember_payload2(package, p2);
    }
    drop(auth);
    // The metadata borrows the manifest bytes; clone them so the package file
    // can still be read for the tokenizer blob below.
    let manifest = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&manifest)?;
    // The MTP preflight runs before the session verifier. Admit a payload-2
    // package here under the boot's policy so its contract, page geometry and
    // tokenizer are not read from an unadmitted envelope. A fast admission
    // starts (or reuses) the one background pass; it does not hash weights.
    if meta.as_payload2().is_some() {
        let key = crate::publisher_key(publisher)?;
        pkg.admit_payload2(&key, admission.clone())?;
    }
    let contracts = crate::contract_stage::PackageContracts::load_signed(package, &meta)?;
    match SpeculativeCatalog::classify(&contracts.model) {
        PackageEligibility::Eligible(_) => {}
        PackageEligibility::NoSpeculativeGraphs => {
            let facts = SpecPackageFacts::from_metadata(&meta, 0);
            if let Some(declared) = facts.declared_speculation(&contracts.model) {
                return Err(anyhow::anyhow!(
                    "refusing the speculative boot: the package declares {declared} but captures \
                     no complete SPECULATIVE (8) operation; a declared speculative surface \
                     must never run dense (--no-mtp serves the dense ladder)",
                ));
            }
            return Ok(PackageEligibility::NoSpeculativeGraphs);
        }
        PackageEligibility::Unusable(refusal) => {
            // A graph-level refusal must stop here, not after the session has
            // created a CUDA context and mapped cache pages.
            return Err(anyhow::anyhow!(refusal));
        }
    }
    let dir = meta.directory()?;
    let plan = ember_core::LoadPlan::build(&dir)?;
    let tokenizer = ember_core::Tokenizer::from_json(&pkg.read_blob("tokenizer")?)?;
    let facts = SpecPackageFacts::from_metadata(&meta, tokenizer.id_space());
    Ok(SpeculativeCatalog::validate_package(
        &contracts.model,
        &plan,
        &facts,
    )?)
}
