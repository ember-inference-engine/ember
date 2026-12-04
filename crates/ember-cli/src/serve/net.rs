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
    pub(super) direct: Option<std::sync::Arc<journal::direct::Direct>>,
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
    ///. `None` on non-generation routes,
    /// exactly where the official router has no such handler.
    pub(crate) request_id: Option<String>,
    /// The request's `Origin` when `--cors-origin` lists it. Every response
    /// writer then adds the CORS grant; `None` writes no CORS header at all,
    /// which is the default for an agent client and for an unlisted origin.
    pub(crate) cors_origin: Option<String>,
    /// The name of the token that authenticated this request, set by the auth
    /// seam before any handler runs and read by every `record_answer` site so
    /// `/metrics` attributes the request's usage to it. `None` on an open
    /// boot, an open route, or before the check. The connection is the
    /// carrier because the batch lane's sink owns it, so the single path and
    /// the wave finalizer see one copy without a second field on every lane.
    pub(crate) token: Option<std::sync::Arc<str>>,
}

impl std::io::Write for NetConn {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if let Some(buffer) = self.deferred.as_mut() {
            buffer.extend_from_slice(buf);
            return Ok(buf.len());
        }
        let result = self.stream.write(buf);
        if let Some(trace) = &self.direct {
            trace.observe(&result, buf);
        }
        result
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
            direct: None,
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
            token: None,
        }
    }

    pub(super) fn bind_direct(&self, id: &str) {
        if let Some(trace) = &self.direct {
            trace.bind(id);
        }
    }

    pub(super) fn clone_writer(
        &self,
    ) -> std::io::Result<journal::direct::Writer<std::net::TcpStream>> {
        Ok(journal::direct::Writer {
            socket: self.stream.try_clone()?,
            capture: self.direct.clone(),
        })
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
        if let Err(e) = self.write_all(&bytes).and_then(|()| self.flush()) {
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
            if let Some(trace) = &self.direct {
                trace.cut();
            }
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
            if let Some(trace) = &self.direct {
                trace.cut();
            }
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
/// `x-request-id` header is added when the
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

/// Format an unsigned integer into `buf` as decimal ASCII without heap
/// allocation or `fmt::Write` dispatch.
#[inline]
fn push_u64_ascii(out: &mut Vec<u8>, mut value: u64) {
    let mut digits = [0u8; 20];
    let mut pos = digits.len();
    loop {
        pos -= 1;
        digits[pos] = b'0' + (value % 10) as u8;
        value /= 10;
        if value == 0 {
            break;
        }
    }
    out.extend_from_slice(&digits[pos..]);
}

/// Append the exact HTTP/1.1 JSON response header block into `out`.
fn write_http_headers(
    out: &mut Vec<u8>,
    status: &str,
    body_len: usize,
    keep_alive: bool,
    request_id: Option<&str>,
    retry_after: Option<u64>,
    cors: &str,
) {
    out.extend_from_slice(b"HTTP/1.1 ");
    out.extend_from_slice(status.as_bytes());
    out.extend_from_slice(b"\r\nContent-Type: application/json\r\nContent-Length: ");
    push_u64_ascii(out, body_len as u64);
    out.extend_from_slice(if keep_alive {
        b"\r\nConnection: keep-alive\r\n"
    } else {
        b"\r\nConnection: close\r\n"
    });
    if let Some(id) = request_id {
        out.extend_from_slice(b"x-request-id: ");
        out.extend_from_slice(id.as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    if let Some(seconds) = retry_after {
        out.extend_from_slice(b"Retry-After: ");
        push_u64_ascii(out, seconds);
        out.extend_from_slice(b"\r\n");
    }
    if !cors.is_empty() {
        out.extend_from_slice(cors.as_bytes());
    }
    out.extend_from_slice(b"\r\n");
}

#[inline]
fn http_header_cap(
    status: &str,
    request_id: Option<&str>,
    retry_after: Option<u64>,
    cors: &str,
) -> usize {
    96 + status.len()
        + request_id.map_or(0, |id| 16 + id.len())
        + if retry_after.is_some() { 36 } else { 0 }
        + cors.len()
}

/// Write `head` followed by `tail` using `write_vectored` (a single `writev(2)`
/// on sockets with zero body copy), handling partial writes and `EINTR`.
fn write_all_pair<W: std::io::Write + ?Sized>(
    stream: &mut W,
    mut head: &[u8],
    mut tail: &[u8],
) -> std::io::Result<()> {
    while !head.is_empty() && !tail.is_empty() {
        let bufs = [std::io::IoSlice::new(head), std::io::IoSlice::new(tail)];
        match stream.write_vectored(&bufs) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "failed to write whole buffer",
                ));
            }
            Ok(n) => {
                if n >= head.len() {
                    let rem = n - head.len();
                    head = &[];
                    tail = &tail[rem..];
                } else {
                    head = &head[n..];
                }
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    if !head.is_empty() {
        stream.write_all(head)?;
    }
    if !tail.is_empty() {
        stream.write_all(tail)?;
    }
    Ok(())
}

/// [`write_http_with_id`] plus an optional `Retry-After` header. Only a typed
/// retryable refusal (a plan boundary that made no progress) sets it; every
/// other status keeps the exact byte shape it had.
#[allow(clippy::too_many_arguments)]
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
    let mut header = Vec::with_capacity(http_header_cap(status, request_id, retry_after, cors));
    write_http_headers(
        &mut header,
        status,
        body.len(),
        keep_alive,
        request_id,
        retry_after,
        cors,
    );
    if head || body.is_empty() {
        stream.write_all(&header)?;
    } else {
        write_all_pair(stream, &header, body.as_bytes())?;
    }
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
    let body_bytes = if head { &[][..] } else { body.as_bytes() };
    let mut out = Vec::with_capacity(
        http_header_cap(status, request_id, retry_after, cors) + body_bytes.len(),
    );
    write_http_headers(
        &mut out,
        status,
        body.len(),
        keep_alive,
        request_id,
        retry_after,
        cors,
    );
    out.extend_from_slice(body_bytes);
    out
}

/// Compute `Tokenizer::id_space()` directly from raw `tokenizer.json` bytes
/// without building the vocabulary `HashMap`, BPE merge tables, `DirectVocab`,
/// or regexes. Falls back to [`ember_core::Tokenizer::from_json`] on any
/// unexpected schema/parse failure so error messages on malformed files match.
pub(crate) fn tokenizer_id_space(bytes: &[u8]) -> Result<u32> {
    use serde::de::{Deserialize, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};

    struct MaxVocabId(Option<u32>);

    impl<'de> Deserialize<'de> for MaxVocabId {
        fn deserialize<D: Deserializer<'de>>(
            deserializer: D,
        ) -> std::result::Result<Self, D::Error> {
            struct VocabVisitor;
            impl<'de> Visitor<'de> for VocabVisitor {
                type Value = MaxVocabId;

                fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    f.write_str("a tokenizer vocab map")
                }

                fn visit_map<M: MapAccess<'de>>(
                    self,
                    mut map: M,
                ) -> std::result::Result<Self::Value, M::Error> {
                    let mut max: Option<u32> = None;
                    while let Some((_, id)) = map.next_entry::<IgnoredAny, u32>()? {
                        max = Some(max.map_or(id, |cur| cur.max(id)));
                    }
                    Ok(MaxVocabId(max))
                }
            }
            deserializer.deserialize_map(VocabVisitor)
        }
    }

    #[derive(serde::Deserialize)]
    struct AddedIdOnly {
        id: u32,
        #[serde(rename = "content")]
        _content: IgnoredAny,
    }

    #[derive(Default)]
    struct MaxAddedId(Option<u32>);

    impl<'de> Deserialize<'de> for MaxAddedId {
        fn deserialize<D: Deserializer<'de>>(
            deserializer: D,
        ) -> std::result::Result<Self, D::Error> {
            struct AddedVisitor;
            impl<'de> Visitor<'de> for AddedVisitor {
                type Value = MaxAddedId;

                fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    f.write_str("a tokenizer added_tokens array")
                }

                fn visit_seq<S: SeqAccess<'de>>(
                    self,
                    mut seq: S,
                ) -> std::result::Result<Self::Value, S::Error> {
                    let mut max: Option<u32> = None;
                    while let Some(entry) = seq.next_element::<AddedIdOnly>()? {
                        max = Some(max.map_or(entry.id, |cur| cur.max(entry.id)));
                    }
                    Ok(MaxAddedId(max))
                }
            }
            deserializer.deserialize_seq(AddedVisitor)
        }
    }

    #[derive(serde::Deserialize)]
    struct ModelIdOnly {
        vocab: MaxVocabId,
    }

    #[derive(serde::Deserialize)]
    struct TokenizerIdOnly {
        #[serde(default)]
        added_tokens: MaxAddedId,
        model: ModelIdOnly,
    }

    match serde_json::from_slice::<TokenizerIdOnly>(bytes) {
        Ok(parsed) => {
            let max_id = match (parsed.model.vocab.0, parsed.added_tokens.0) {
                (Some(a), Some(b)) => a.max(b),
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (None, None) => 0,
            };
            Ok(max_id.saturating_add(1))
        }
        Err(_) => Ok(ember_core::Tokenizer::from_json(bytes)?.id_space()),
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct PreflightFileStamp {
    path: std::path::PathBuf,
    dev: u64,
    ino: u64,
    len: u64,
    mtime_s: i64,
    mtime_ns: i64,
    ctime_s: i64,
    ctime_ns: i64,
}

impl PreflightFileStamp {
    fn of(path: &Path) -> Option<Self> {
        let canonical = std::fs::canonicalize(path).ok()?;
        let meta = std::fs::metadata(&canonical).ok()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Some(Self {
                path: canonical,
                dev: meta.dev(),
                ino: meta.ino(),
                len: meta.len(),
                mtime_s: meta.mtime(),
                mtime_ns: meta.mtime_nsec(),
                ctime_s: meta.ctime(),
                ctime_ns: meta.ctime_nsec(),
            })
        }
        #[cfg(not(unix))]
        {
            let since = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .unwrap_or_default();
            Some(Self {
                path: canonical,
                dev: 0,
                ino: 0,
                len: meta.len(),
                mtime_s: since.as_secs() as i64,
                mtime_ns: since.subsec_nanos() as i64,
                ctime_s: 0,
                ctime_ns: 0,
            })
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct PreflightCacheKey {
    package: PreflightFileStamp,
    publisher: PreflightFileStamp,
    mode: u8,
    defer: bool,
    receipts: Option<std::path::PathBuf>,
}

#[derive(Clone)]
struct CachedPreflight {
    eligibility: crate::mtp_serve::PackageEligibility,
    is_payload2: bool,
}

enum PreflightEntry {
    InFlight(u64),
    Ready(CachedPreflight),
}

#[derive(Default)]
struct PreflightCacheState {
    entries: std::collections::HashMap<PreflightCacheKey, PreflightEntry>,
    order: std::collections::VecDeque<PreflightCacheKey>,
    next_epoch: u64,
}

struct PreflightCache {
    state: std::sync::Mutex<PreflightCacheState>,
    cv: std::sync::Condvar,
}

impl PreflightCache {
    const MAX_ENTRIES: usize = 16;

    fn global() -> &'static Self {
        static CACHE: std::sync::OnceLock<PreflightCache> = std::sync::OnceLock::new();
        CACHE.get_or_init(|| Self {
            state: std::sync::Mutex::new(PreflightCacheState::default()),
            cv: std::sync::Condvar::new(),
        })
    }

    fn acquire(&self, key: PreflightCacheKey) -> PreflightTicket<'_> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut waited = false;
        loop {
            match state.entries.get(&key) {
                None => {
                    if waited {
                        return PreflightTicket::Bypass;
                    }
                    let mut evicted_inflight = false;
                    while state.entries.len() >= Self::MAX_ENTRIES {
                        let Some(oldest) = state.order.pop_front() else {
                            break;
                        };
                        if matches!(
                            state.entries.remove(&oldest),
                            Some(PreflightEntry::InFlight(_))
                        ) {
                            evicted_inflight = true;
                        }
                    }
                    state.next_epoch = state.next_epoch.wrapping_add(1);
                    let epoch = state.next_epoch;
                    state
                        .entries
                        .insert(key.clone(), PreflightEntry::InFlight(epoch));
                    state.order.push_back(key.clone());
                    if evicted_inflight {
                        self.cv.notify_all();
                    }
                    return PreflightTicket::Leader(PreflightGuard {
                        cache: self,
                        key,
                        epoch,
                        armed: true,
                    });
                }
                Some(PreflightEntry::InFlight(_)) => {
                    waited = true;
                    state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
                }
                Some(PreflightEntry::Ready(cached)) => {
                    return PreflightTicket::Hit(cached.clone());
                }
            }
        }
    }
}

enum PreflightTicket<'a> {
    Leader(PreflightGuard<'a>),
    Hit(CachedPreflight),
    Bypass,
}

struct PreflightGuard<'a> {
    cache: &'a PreflightCache,
    key: PreflightCacheKey,
    epoch: u64,
    armed: bool,
}

impl PreflightGuard<'_> {
    fn publish(mut self, value: CachedPreflight) {
        self.armed = false;
        let mut state = self.cache.state.lock().unwrap_or_else(|e| e.into_inner());
        let matches = matches!(
            state.entries.get(&self.key),
            Some(PreflightEntry::InFlight(epoch)) if *epoch == self.epoch
        );
        if matches {
            state
                .entries
                .insert(self.key.clone(), PreflightEntry::Ready(value));
            self.cache.cv.notify_all();
        }
    }
}

impl Drop for PreflightGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut state = self.cache.state.lock().unwrap_or_else(|e| e.into_inner());
        let matches = matches!(
            state.entries.get(&self.key),
            Some(PreflightEntry::InFlight(epoch)) if *epoch == self.epoch
        );
        if matches {
            state.entries.remove(&self.key);
            state.order.retain(|k| k != &self.key);
            self.cache.cv.notify_all();
        }
    }
}

fn preflight_cache_key(
    package: &Path,
    publisher: &Path,
    admission: &ember_core::payload2::AdmissionOptions,
) -> Option<PreflightCacheKey> {
    let mode = match admission.mode {
        ember_core::payload2::AdmissionMode::Fast => 0,
        ember_core::payload2::AdmissionMode::Paranoid => 1,
    };
    Some(PreflightCacheKey {
        package: PreflightFileStamp::of(package)?,
        publisher: PreflightFileStamp::of(publisher)?,
        mode,
        defer: admission.defer,
        receipts: admission.receipts.clone(),
    })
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
    if let Some(key) = preflight_cache_key(package, publisher, admission) {
        match PreflightCache::global().acquire(key) {
            PreflightTicket::Hit(cached) => {
                let healthy = !cached.is_payload2
                    || crate::contract_stage::cached_payload2(package)
                        .is_some_and(|p2| !p2.verification_status().is_poisoned());
                if healthy {
                    return Ok(cached.eligibility);
                }
            }
            PreflightTicket::Leader(guard) => {
                let (eligibility, is_payload2) =
                    preflight_mtp_uncached(package, publisher, admission)?;
                guard.publish(CachedPreflight {
                    eligibility: eligibility.clone(),
                    is_payload2,
                });
                return Ok(eligibility);
            }
            PreflightTicket::Bypass => {}
        }
    }
    let (eligibility, _) = preflight_mtp_uncached(package, publisher, admission)?;
    Ok(eligibility)
}

fn preflight_mtp_uncached(
    package: &Path,
    publisher: &Path,
    admission: &ember_core::payload2::AdmissionOptions,
) -> Result<(crate::mtp_serve::PackageEligibility, bool)> {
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
    let is_payload2 = meta.as_payload2().is_some();
    // The MTP preflight runs before the session verifier. Admit a payload-2
    // package here under the boot's policy so its contract, page geometry and
    // tokenizer are not read from an unadmitted envelope. A fast admission
    // starts (or reuses) the one background pass; it does not hash weights.
    if is_payload2 {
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
                     must never run dense",
                ));
            }
            return Ok((PackageEligibility::NoSpeculativeGraphs, is_payload2));
        }
        PackageEligibility::Unusable(refusal) => {
            // A graph-level refusal must stop here, not after the session has
            // created a CUDA context and mapped cache pages.
            return Err(anyhow::anyhow!(refusal));
        }
    }
    let dir = meta.directory()?;
    let plan = ember_core::LoadPlan::build(&dir)?;
    let id_space = tokenizer_id_space(&pkg.read_blob("tokenizer")?)?;
    let facts = SpecPackageFacts::from_metadata(&meta, id_space);
    Ok((
        SpeculativeCatalog::validate_package(&contracts.model, &plan, &facts)?,
        is_payload2,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizer_id_space_matches_full_tokenizer_across_fixtures_and_edge_cases() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dsv_zst =
            std::fs::read(root.join("fixtures/deepseek/recipe/tokenizer.json.zst")).unwrap();
        let dsv_bytes = zstd::stream::decode_all(dsv_zst.as_slice()).unwrap();
        let dsv_full = ember_core::Tokenizer::from_json(&dsv_bytes)
            .unwrap()
            .id_space();
        assert_eq!(tokenizer_id_space(&dsv_bytes).unwrap(), dsv_full);

        // Empty vocab & no added tokens -> id_space == 1 (matches Tokenizer::from_json).
        let empty_json = br#"{"model":{"vocab":{},"merges":[]},"added_tokens":[]}"#;
        assert_eq!(
            tokenizer_id_space(empty_json).unwrap(),
            ember_core::Tokenizer::from_json(empty_json)
                .unwrap()
                .id_space()
        );

        // Added token id higher than any base vocab entry.
        let added_high = br#"{
            "model":{"vocab":{"a":0,"b":5},"merges":[]},
            "added_tokens":[{"id":42,"content":"<end>","special":true}]
        }"#;
        assert_eq!(
            tokenizer_id_space(added_high).unwrap(),
            ember_core::Tokenizer::from_json(added_high)
                .unwrap()
                .id_space()
        );
        assert_eq!(tokenizer_id_space(added_high).unwrap(), 43);

        // Corrupt JSON falls back and produces the exact Tokenizer::from_json error.
        let bad = b"{not valid json";
        assert_eq!(
            tokenizer_id_space(bad).unwrap_err().to_string(),
            ember_core::Tokenizer::from_json(bad)
                .err()
                .unwrap()
                .to_string()
        );
    }

    #[test]
    fn preflight_cache_deduplicates_concurrent_ranks_and_recovers_on_drop() {
        let cache = std::sync::Arc::new(PreflightCache {
            state: std::sync::Mutex::new(PreflightCacheState::default()),
            cv: std::sync::Condvar::new(),
        });
        let key = PreflightCacheKey {
            package: PreflightFileStamp {
                path: std::path::PathBuf::from("/virtual/pkg.safetensors"),
                dev: 1,
                ino: 2,
                len: 100,
                mtime_s: 10,
                mtime_ns: 0,
                ctime_s: 10,
                ctime_ns: 0,
            },
            publisher: PreflightFileStamp {
                path: std::path::PathBuf::from("/virtual/pub.json"),
                dev: 1,
                ino: 3,
                len: 50,
                mtime_s: 10,
                mtime_ns: 0,
                ctime_s: 10,
                ctime_ns: 0,
            },
            mode: 0,
            defer: true,
            receipts: None,
        };
        let leaders = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(4));

        std::thread::scope(|scope| {
            for _ in 0..4 {
                let cache = std::sync::Arc::clone(&cache);
                let key = key.clone();
                let leaders = std::sync::Arc::clone(&leaders);
                let hits = std::sync::Arc::clone(&hits);
                let barrier = std::sync::Arc::clone(&barrier);
                scope.spawn(move || {
                    barrier.wait();
                    match cache.acquire(key) {
                        PreflightTicket::Leader(guard) => {
                            leaders.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                            guard.publish(CachedPreflight {
                                eligibility:
                                    crate::mtp_serve::PackageEligibility::NoSpeculativeGraphs,
                                is_payload2: false,
                            });
                        }
                        PreflightTicket::Hit(cached) => {
                            assert_eq!(
                                cached.eligibility,
                                crate::mtp_serve::PackageEligibility::NoSpeculativeGraphs
                            );
                            hits.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        }
                        PreflightTicket::Bypass => panic!("unexpected bypass"),
                    }
                });
            }
        });
        assert_eq!(leaders.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 3);

        // An abandoned leader guard wakes waiters to bypass rather than deadlock.
        let mut key2 = key;
        key2.package.ino = 99;
        let PreflightTicket::Leader(guard) = cache.acquire(key2.clone()) else {
            panic!("expected leader for fresh key");
        };
        drop(guard);
        assert!(matches!(cache.acquire(key2), PreflightTicket::Leader(_)));
    }
}
