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
    /// (`helios/src/server/http.rs:39-43`). `None` on non-generation routes,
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

#[inline(always)]
fn idspace_is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

#[inline(always)]
fn idspace_skip_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && idspace_is_ws(bytes[*pos]) {
        *pos += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn idspace_has_avx2() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let yes = std::arch::is_x86_feature_detected!("avx2");
            STATE.store(if yes { 1 } else { 2 }, Ordering::Relaxed);
            yes
        }
    }
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn idspace_ascii_prefix_avx2(bytes: &[u8]) -> usize {
    use std::arch::x86_64::*;
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0usize;
    while i + 64 <= len {
        // SAFETY: `i + 64 <= len` guarantees 64 readable bytes at `ptr.add(i)`.
        let v0 = unsafe { _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()) };
        // SAFETY: `i + 64 <= len` guarantees 32 readable bytes at `ptr.add(i + 32)`.
        let v1 = unsafe { _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>()) };
        if _mm256_movemask_epi8(_mm256_or_si256(v0, v1)) != 0 {
            break;
        }
        i += 64;
    }
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len` guarantees 32 readable bytes at `ptr.add(i)`.
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()) };
        if _mm256_movemask_epi8(v) != 0 {
            break;
        }
        i += 32;
    }
    i
}

#[inline]
fn idspace_is_valid_utf8_fast(bytes: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if bytes.len() >= 32 && idspace_has_avx2() {
        let mut pos = 0usize;
        while pos < bytes.len() {
            // SAFETY: `idspace_has_avx2()` confirmed AVX2 support.
            pos += unsafe { idspace_ascii_prefix_avx2(&bytes[pos..]) };
            while pos < bytes.len() && bytes[pos] < 0x80 {
                pos += 1;
            }
            if pos == bytes.len() {
                return true;
            }
            let start = pos;
            while pos < bytes.len() && bytes[pos] >= 0x80 {
                pos += 1;
            }
            if std::str::from_utf8(&bytes[start..pos]).is_err() {
                return false;
            }
        }
        return true;
    }
    std::str::from_utf8(bytes).is_ok()
}

#[inline(always)]
fn idspace_find_string_special_swar(bytes: &[u8], mut pos: usize) -> (usize, bool) {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const CTRL: u64 = u64::from_ne_bytes([0x20; 8]);
    const QUOTES: u64 = u64::from_ne_bytes([b'"'; 8]);
    const SLASHES: u64 = u64::from_ne_bytes([b'\\'; 8]);
    let mut hi_or = 0u64;
    while pos + 8 <= bytes.len() {
        let word = u64::from_ne_bytes(bytes[pos..pos + 8].try_into().expect("8 bytes"));
        let q = word ^ QUOTES;
        let s = word ^ SLASHES;
        let hits = (q.wrapping_sub(LO) & !q & HI)
            | (s.wrapping_sub(LO) & !s & HI)
            | (word.wrapping_sub(CTRL) & !word & HI);
        if hits != 0 {
            #[cfg(target_endian = "little")]
            {
                let lane = (hits.trailing_zeros() as usize) >> 3;
                let prefix_mask = if lane == 0 {
                    0
                } else {
                    u64::MAX >> (64 - lane * 8)
                };
                hi_or |= (word & prefix_mask) & HI;
                return (pos + lane, hi_or != 0);
            }
            #[cfg(not(target_endian = "little"))]
            {
                break;
            }
        }
        hi_or |= word & HI;
        pos += 8;
    }
    let mut non_ascii = hi_or != 0;
    while pos < bytes.len() {
        let b = bytes[pos];
        if b == b'"' || b == b'\\' || b < 0x20 {
            return (pos, non_ascii);
        }
        if b >= 0x80 {
            non_ascii = true;
        }
        pos += 1;
    }
    (pos, non_ascii)
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn idspace_find_string_special_avx2(bytes: &[u8], mut pos: usize) -> (usize, bool) {
    use std::arch::x86_64::*;
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let v_ctrl_hi = _mm256_set1_epi8(0x1f);
    let v_quot = _mm256_set1_epi8(b'"' as i8);
    let v_bslash = _mm256_set1_epi8(b'\\' as i8);
    let mut hi_or = _mm256_setzero_si256();
    while pos + 32 <= len {
        // SAFETY: `pos + 32 <= len` guarantees 32 readable bytes at `ptr.add(pos)`.
        let v = unsafe { _mm256_loadu_si256(ptr.add(pos).cast::<__m256i>()) };
        let is_ctrl = _mm256_cmpeq_epi8(_mm256_max_epu8(v, v_ctrl_hi), v_ctrl_hi);
        let is_quot = _mm256_cmpeq_epi8(v, v_quot);
        let is_bslash = _mm256_cmpeq_epi8(v, v_bslash);
        let any = _mm256_or_si256(is_ctrl, _mm256_or_si256(is_quot, is_bslash));
        let mask = _mm256_movemask_epi8(any) as u32;
        if mask != 0 {
            let lane = mask.trailing_zeros();
            let prefix_hi = if lane == 0 {
                0
            } else {
                (_mm256_movemask_epi8(v) as u32) & ((1u32 << lane) - 1)
            };
            let non_ascii = _mm256_movemask_epi8(hi_or) != 0 || prefix_hi != 0;
            return (pos + lane as usize, non_ascii);
        }
        hi_or = _mm256_or_si256(hi_or, v);
        pos += 32;
    }
    let prev_na = _mm256_movemask_epi8(hi_or) != 0;
    let (hit, tail_na) = idspace_find_string_special_swar(bytes, pos);
    (hit, prev_na || tail_na)
}

#[inline(always)]
fn idspace_find_string_special(bytes: &[u8], pos: usize) -> (usize, bool) {
    #[cfg(target_arch = "x86_64")]
    if bytes.len().saturating_sub(pos) >= 32 && idspace_has_avx2() {
        // SAFETY: `idspace_has_avx2()` confirmed AVX2 support.
        return unsafe { idspace_find_string_special_avx2(bytes, pos) };
    }
    idspace_find_string_special_swar(bytes, pos)
}

#[inline(always)]
fn idspace_hex4(bytes: &[u8], pos: usize) -> Option<u16> {
    if pos + 4 > bytes.len() {
        return None;
    }
    let mut val = 0u16;
    for &b in &bytes[pos..pos + 4] {
        let nib = match b {
            b'0'..=b'9' => u16::from(b - b'0'),
            b'a'..=b'f' => u16::from(b - b'a' + 10),
            b'A'..=b'F' => u16::from(b - b'A' + 10),
            _ => return None,
        };
        val = (val << 4) | nib;
    }
    Some(val)
}

fn idspace_skip_string(bytes: &[u8], pos: &mut usize) -> Option<(std::ops::Range<usize>, bool)> {
    if bytes.get(*pos) != Some(&b'"') {
        return None;
    }
    *pos += 1;
    let start = *pos;
    let mut escaped = false;
    let mut saw_non_ascii = false;
    loop {
        let (hit, non_ascii) = idspace_find_string_special(bytes, *pos);
        saw_non_ascii |= non_ascii;
        if hit >= bytes.len() {
            return None;
        }
        match bytes[hit] {
            b'"' => {
                if saw_non_ascii && !idspace_is_valid_utf8_fast(&bytes[start..hit]) {
                    return None;
                }
                *pos = hit + 1;
                return Some((start..hit, escaped));
            }
            b'\\' => {
                escaped = true;
                let esc = *bytes.get(hit + 1)?;
                match esc {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                        *pos = hit + 2;
                    }
                    b'u' => {
                        let code = idspace_hex4(bytes, hit + 2)?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if bytes.get(hit + 6) != Some(&b'\\')
                                || bytes.get(hit + 7) != Some(&b'u')
                            {
                                return None;
                            }
                            let low = idspace_hex4(bytes, hit + 8)?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return None;
                            }
                            *pos = hit + 12;
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return None;
                        } else {
                            *pos = hit + 6;
                        }
                    }
                    _ => return None,
                }
            }
            _ => return None,
        }
    }
}

fn idspace_skip_number(bytes: &[u8], pos: &mut usize) -> Option<()> {
    let start = *pos;
    if bytes.get(*pos) == Some(&b'-') {
        *pos += 1;
    }
    let int_start = *pos;
    match *bytes.get(*pos)? {
        b'0' => *pos += 1,
        b'1'..=b'9' => {
            *pos += 1;
            while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
                *pos += 1;
            }
        }
        _ => return None,
    }
    let int_digits = *pos - int_start;
    let mut is_float = false;
    if bytes.get(*pos) == Some(&b'.') {
        is_float = true;
        *pos += 1;
        let frac_start = *pos;
        while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
            *pos += 1;
        }
        if *pos == frac_start {
            return None;
        }
    }
    let has_exp = matches!(bytes.get(*pos), Some(b'e' | b'E'));
    if has_exp {
        is_float = true;
        *pos += 1;
        if matches!(bytes.get(*pos), Some(b'+' | b'-')) {
            *pos += 1;
        }
        let exp_start = *pos;
        while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
            *pos += 1;
        }
        if *pos == exp_start {
            return None;
        }
    }
    if *pos - start > 64 {
        return None;
    }
    if has_exp {
        serde_json::from_slice::<serde_json::Number>(&bytes[start..*pos]).ok()?;
    } else if !is_float && int_digits > 18 {
        return None;
    }
    Some(())
}

fn idspace_skip_value(bytes: &[u8], pos: &mut usize) -> Option<()> {
    idspace_skip_value_depth(bytes, pos, 0)
}

fn idspace_skip_value_depth(bytes: &[u8], pos: &mut usize, depth: usize) -> Option<()> {
    const MAX_DEPTH: usize = 64;
    if depth >= MAX_DEPTH {
        return None;
    }
    idspace_skip_ws(bytes, pos);
    match *bytes.get(*pos)? {
        b'"' => {
            idspace_skip_string(bytes, pos)?;
            Some(())
        }
        b'-' | b'0'..=b'9' => idspace_skip_number(bytes, pos),
        b't' => {
            if bytes.get(*pos..*pos + 4) == Some(b"true") {
                *pos += 4;
                Some(())
            } else {
                None
            }
        }
        b'f' => {
            if bytes.get(*pos..*pos + 5) == Some(b"false") {
                *pos += 5;
                Some(())
            } else {
                None
            }
        }
        b'n' => {
            if bytes.get(*pos..*pos + 4) == Some(b"null") {
                *pos += 4;
                Some(())
            } else {
                None
            }
        }
        b'{' => {
            *pos += 1;
            idspace_skip_ws(bytes, pos);
            if bytes.get(*pos) == Some(&b'}') {
                *pos += 1;
                return Some(());
            }
            loop {
                idspace_skip_string(bytes, pos)?;
                idspace_skip_ws(bytes, pos);
                if bytes.get(*pos) != Some(&b':') {
                    return None;
                }
                *pos += 1;
                idspace_skip_value_depth(bytes, pos, depth + 1)?;
                idspace_skip_ws(bytes, pos);
                match *bytes.get(*pos)? {
                    b',' => {
                        *pos += 1;
                        idspace_skip_ws(bytes, pos);
                    }
                    b'}' => {
                        *pos += 1;
                        return Some(());
                    }
                    _ => return None,
                }
            }
        }
        b'[' => {
            *pos += 1;
            idspace_skip_ws(bytes, pos);
            if bytes.get(*pos) == Some(&b']') {
                *pos += 1;
                return Some(());
            }
            loop {
                idspace_skip_value_depth(bytes, pos, depth + 1)?;
                idspace_skip_ws(bytes, pos);
                match *bytes.get(*pos)? {
                    b',' => {
                        *pos += 1;
                        idspace_skip_ws(bytes, pos);
                    }
                    b']' => {
                        *pos += 1;
                        return Some(());
                    }
                    _ => return None,
                }
            }
        }
        _ => None,
    }
}

#[inline]
fn idspace_parse_u32(bytes: &[u8], pos: &mut usize) -> Option<u32> {
    let first = *bytes.get(*pos)?;
    let d0 = first.wrapping_sub(b'0');
    if d0 > 9 {
        return None;
    }
    *pos += 1;
    let mut val = u32::from(d0);
    if first == b'0' {
        if let Some(&next) = bytes.get(*pos) {
            if next.is_ascii_digit() || matches!(next, b'.' | b'e' | b'E') {
                return None;
            }
        }
        return Some(0);
    }
    let mut digits = 1usize;
    while let Some(&b) = bytes.get(*pos) {
        let d = b.wrapping_sub(b'0');
        if d <= 9 {
            if digits < 9 {
                val = val * 10 + u32::from(d);
            } else {
                val = val.checked_mul(10)?.checked_add(u32::from(d))?;
            }
            digits += 1;
            *pos += 1;
        } else if matches!(b, b'.' | b'e' | b'E') {
            return None;
        } else {
            break;
        }
    }
    Some(val)
}

/// Strictly validate and skip `model.merges` (`["a b", ...]` or
/// `[["a","b"], ...]`) with full RFC 8259 and UTF-8 checks on every entry.
fn idspace_skip_merges_array(bytes: &[u8], pos: &mut usize) -> Option<()> {
    if bytes.get(*pos) != Some(&b'[') {
        return idspace_skip_value(bytes, pos);
    }
    let arr_start = *pos;
    *pos += 1;
    idspace_skip_ws(bytes, pos);
    match *bytes.get(*pos)? {
        b']' => {
            *pos += 1;
            Some(())
        }
        b'"' => loop {
            idspace_skip_string(bytes, pos)?;
            idspace_skip_ws(bytes, pos);
            match *bytes.get(*pos)? {
                b',' => {
                    *pos += 1;
                    idspace_skip_ws(bytes, pos);
                    if bytes.get(*pos) != Some(&b'"') {
                        return None;
                    }
                }
                b']' => {
                    *pos += 1;
                    return Some(());
                }
                _ => return None,
            }
        },
        b'[' => loop {
            if bytes.get(*pos) != Some(&b'[') {
                return None;
            }
            *pos += 1;
            idspace_skip_ws(bytes, pos);
            idspace_skip_string(bytes, pos)?;
            idspace_skip_ws(bytes, pos);
            if bytes.get(*pos) != Some(&b',') {
                return None;
            }
            *pos += 1;
            idspace_skip_ws(bytes, pos);
            idspace_skip_string(bytes, pos)?;
            idspace_skip_ws(bytes, pos);
            if bytes.get(*pos) != Some(&b']') {
                return None;
            }
            *pos += 1;
            idspace_skip_ws(bytes, pos);
            match *bytes.get(*pos)? {
                b',' => {
                    *pos += 1;
                    idspace_skip_ws(bytes, pos);
                }
                b']' => {
                    *pos += 1;
                    return Some(());
                }
                _ => return None,
            }
        },
        _ => {
            *pos = arr_start;
            idspace_skip_value(bytes, pos)
        }
    }
}

/// Zero-allocation strict RFC 8259 + UTF-8 scanner for `tokenizer_id_space`:
/// scans `added_tokens[].id` and `model.vocab` directly while strictly
/// validating all skipped fields and `model.merges` via AVX2 string/UTF-8
/// helpers. Returns `None` on any unusual or invalid input so the caller falls
/// back to `serde_json` / `Tokenizer::from_json` with exact diagnostics.
fn tokenizer_id_space_fast(bytes: &[u8]) -> Option<u32> {
    let mut pos = 0usize;
    idspace_skip_ws(bytes, &mut pos);
    if bytes.get(pos) != Some(&b'{') {
        return None;
    }
    pos += 1;

    let mut max_id: Option<u32> = None;
    let mut seen_added = false;
    let mut seen_model = false;
    let mut seen_vocab = false;

    loop {
        idspace_skip_ws(bytes, &mut pos);
        match *bytes.get(pos)? {
            b'}' => {
                pos += 1;
                break;
            }
            b'"' => {}
            _ => return None,
        }
        let (key_range, key_esc) = idspace_skip_string(bytes, &mut pos)?;
        idspace_skip_ws(bytes, &mut pos);
        if bytes.get(pos) != Some(&b':') {
            return None;
        }
        pos += 1;
        idspace_skip_ws(bytes, &mut pos);
        let key = &bytes[key_range];

        if !key_esc && key == b"added_tokens" {
            if seen_added || bytes.get(pos) != Some(&b'[') {
                return None;
            }
            seen_added = true;
            pos += 1;
            idspace_skip_ws(bytes, &mut pos);
            if bytes.get(pos) == Some(&b']') {
                pos += 1;
            } else {
                loop {
                    idspace_skip_ws(bytes, &mut pos);
                    if bytes.get(pos) != Some(&b'{') {
                        return None;
                    }
                    pos += 1;
                    let mut entry_id: Option<u32> = None;
                    let mut has_content = false;
                    loop {
                        idspace_skip_ws(bytes, &mut pos);
                        match *bytes.get(pos)? {
                            b'}' => {
                                pos += 1;
                                break;
                            }
                            b'"' => {}
                            _ => return None,
                        }
                        let (ak_range, ak_esc) = idspace_skip_string(bytes, &mut pos)?;
                        idspace_skip_ws(bytes, &mut pos);
                        if bytes.get(pos) != Some(&b':') {
                            return None;
                        }
                        pos += 1;
                        idspace_skip_ws(bytes, &mut pos);
                        let ak = &bytes[ak_range];
                        if !ak_esc && ak == b"id" {
                            if entry_id.is_some() {
                                return None;
                            }
                            entry_id = Some(idspace_parse_u32(bytes, &mut pos)?);
                        } else if !ak_esc && ak == b"content" {
                            if has_content {
                                return None;
                            }
                            has_content = true;
                            idspace_skip_value(bytes, &mut pos)?;
                        } else {
                            idspace_skip_value(bytes, &mut pos)?;
                        }
                        idspace_skip_ws(bytes, &mut pos);
                        match *bytes.get(pos)? {
                            b',' => {
                                pos += 1;
                                idspace_skip_ws(bytes, &mut pos);
                                if bytes.get(pos) == Some(&b'}') {
                                    return None;
                                }
                            }
                            b'}' => {
                                pos += 1;
                                break;
                            }
                            _ => return None,
                        }
                    }
                    let id = entry_id?;
                    if !has_content {
                        return None;
                    }
                    max_id = Some(max_id.map_or(id, |cur| cur.max(id)));
                    idspace_skip_ws(bytes, &mut pos);
                    match *bytes.get(pos)? {
                        b',' => {
                            pos += 1;
                            idspace_skip_ws(bytes, &mut pos);
                            if bytes.get(pos) == Some(&b']') {
                                return None;
                            }
                        }
                        b']' => {
                            pos += 1;
                            break;
                        }
                        _ => return None,
                    }
                }
            }
        } else if !key_esc && key == b"model" {
            if seen_model || bytes.get(pos) != Some(&b'{') {
                return None;
            }
            seen_model = true;
            pos += 1;
            loop {
                idspace_skip_ws(bytes, &mut pos);
                match *bytes.get(pos)? {
                    b'}' => {
                        pos += 1;
                        break;
                    }
                    b'"' => {}
                    _ => return None,
                }
                let (mk_range, mk_esc) = idspace_skip_string(bytes, &mut pos)?;
                idspace_skip_ws(bytes, &mut pos);
                if bytes.get(pos) != Some(&b':') {
                    return None;
                }
                pos += 1;
                idspace_skip_ws(bytes, &mut pos);
                let mk = &bytes[mk_range];
                if !mk_esc && mk == b"vocab" {
                    if seen_vocab || bytes.get(pos) != Some(&b'{') {
                        return None;
                    }
                    seen_vocab = true;
                    pos += 1;
                    idspace_skip_ws(bytes, &mut pos);
                    if bytes.get(pos) == Some(&b'}') {
                        pos += 1;
                    } else {
                        loop {
                            idspace_skip_string(bytes, &mut pos)?;
                            idspace_skip_ws(bytes, &mut pos);
                            if bytes.get(pos) != Some(&b':') {
                                return None;
                            }
                            pos += 1;
                            idspace_skip_ws(bytes, &mut pos);
                            let id = idspace_parse_u32(bytes, &mut pos)?;
                            max_id = Some(max_id.map_or(id, |cur| cur.max(id)));
                            idspace_skip_ws(bytes, &mut pos);
                            match *bytes.get(pos)? {
                                b',' => {
                                    pos += 1;
                                    idspace_skip_ws(bytes, &mut pos);
                                    if bytes.get(pos) == Some(&b'}') {
                                        return None;
                                    }
                                }
                                b'}' => {
                                    pos += 1;
                                    break;
                                }
                                _ => return None,
                            }
                        }
                    }
                } else if !mk_esc && mk == b"merges" {
                    idspace_skip_merges_array(bytes, &mut pos)?;
                } else {
                    idspace_skip_value(bytes, &mut pos)?;
                }
                idspace_skip_ws(bytes, &mut pos);
                match *bytes.get(pos)? {
                    b',' => {
                        pos += 1;
                        idspace_skip_ws(bytes, &mut pos);
                        if bytes.get(pos) == Some(&b'}') {
                            return None;
                        }
                    }
                    b'}' => {
                        pos += 1;
                        break;
                    }
                    _ => return None,
                }
            }
        } else {
            idspace_skip_value(bytes, &mut pos)?;
        }

        idspace_skip_ws(bytes, &mut pos);
        match *bytes.get(pos)? {
            b',' => {
                pos += 1;
                idspace_skip_ws(bytes, &mut pos);
                if bytes.get(pos) == Some(&b'}') {
                    return None;
                }
            }
            b'}' => {
                pos += 1;
                break;
            }
            _ => return None,
        }
    }

    if !seen_vocab {
        return None;
    }
    idspace_skip_ws(bytes, &mut pos);
    if pos != bytes.len() {
        return None;
    }
    Some(max_id.unwrap_or(0).saturating_add(1))
}

/// Compute `Tokenizer::id_space()` directly from raw `tokenizer.json` bytes
/// without building the vocabulary `HashMap`, BPE merge tables, `DirectVocab`,
/// or regexes. Uses a zero-allocation strict RFC 8259 + UTF-8 byte scanner
/// (AVX2 / SWAR string scanning) and falls back to `serde_json` /
/// [`ember_core::Tokenizer::from_json`] on any unexpected schema/parse failure
/// so error messages on malformed files match.
pub(crate) fn tokenizer_id_space(bytes: &[u8]) -> Result<u32> {
    if let Some(id_space) = tokenizer_id_space_fast(bytes) {
        return Ok(id_space);
    }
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

    let text = std::str::from_utf8(bytes)
        .map_err(|e| anyhow::anyhow!("tokenizer.json is not valid UTF-8: {e}"))?;
    match serde_json::from_str::<TokenizerIdOnly>(text) {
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
/// incompatible package must be refused before that point (`docs/92`), so this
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
    let mut stashed_key: Option<([u8; 32], [u8; 32])> = None;
    let id_space = if let Some(p2) = meta.as_payload2() {
        // Read & verify the Payload-2 tokenizer once and hand the manifest-bound
        // verified `(Arc<[u8]>, sha256)` straight to `BootOverlap::spawn`
        // (cleared immediately if `validate_package` refuses below) so cold
        // `--mtp` boots never read or hash `tokenizer.json` twice.
        let (blob, digest) = p2.read_asset_verified_with_digest("tokenizer")?;
        let id_space = tokenizer_id_space(&blob)?;
        crate::serve::boot_overlap::stash_verified_tokenizer(
            p2.package_id,
            std::sync::Arc::from(blob),
            digest,
        );
        stashed_key = Some((p2.package_id, digest));
        id_space
    } else {
        tokenizer_id_space(&pkg.read_blob("tokenizer")?)?
    };
    let facts = SpecPackageFacts::from_metadata(&meta, id_space);
    match SpeculativeCatalog::validate_package(&contracts.model, &plan, &facts) {
        Ok(eligibility) => Ok((eligibility, is_payload2)),
        Err(err) => {
            if let Some((pkg_id, digest)) = stashed_key {
                crate::serve::boot_overlap::clear_stashed_verified_tokenizer(pkg_id, digest);
            }
            Err(err.into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizer_id_space_matches_full_tokenizer_across_fixtures_and_edge_cases() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let repro_bytes = std::fs::read(root.join("fixtures/repro/tokenizer.json")).unwrap();
        let repro_full = ember_core::Tokenizer::from_json(&repro_bytes)
            .unwrap()
            .id_space();
        assert_eq!(tokenizer_id_space(&repro_bytes).unwrap(), repro_full);

        let dsv_zst =
            std::fs::read(root.join("fixtures/deepseek-recipe/tokenizer.json.zst")).unwrap();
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

    #[test]
    #[ignore = "CPU release A/B benchmark for tokenizer_id_space on 128k DSV41 & 248k synthetic"]
    fn bench_tokenizer_id_space_cold_boot() {
        use std::hint::black_box;
        use std::time::Instant;

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let zst = std::fs::read(root.join("fixtures/deepseek-recipe/tokenizer.json.zst"))
            .expect("dsv41 fixture");
        let dsv128 = zstd::stream::decode_all(zst.as_slice()).expect("zstd");

        let mut synth248 = Vec::with_capacity(9 * 1024 * 1024);
        synth248.extend_from_slice(
            br#"{"version":"1.0","added_tokens":[{"id":248068,"content":"<|im_start|>","special":true},{"id":248069,"content":"<|im_end|>","special":true}],"model":{"type":"BPE","vocab":{"#,
        );
        for id in 0..248_068u32 {
            if id > 0 {
                synth248.push(b',');
            }
            synth248.extend_from_slice(format!("\"\u{0120}tok{id}\":{id}").as_bytes());
        }
        synth248.extend_from_slice(br#"},"merges":["#);
        for r in 0..248_000u32 {
            if r > 0 {
                synth248.push(b',');
            }
            synth248
                .extend_from_slice(format!("\"\u{0120}a{} b{}\"", r & 1023, r >> 10).as_bytes());
        }
        synth248.extend_from_slice(br#"]}}"#);

        for (label, bytes) in [
            ("dsv128k", dsv128.as_slice()),
            ("synth248k", synth248.as_slice()),
        ] {
            let expected = tokenizer_id_space(black_box(bytes)).expect("id_space");
            let iters = 15usize;
            let mut times = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                let got = tokenizer_id_space(black_box(bytes)).expect("id_space");
                times.push(t0.elapsed().as_secs_f64() * 1e3);
                assert_eq!(got, expected);
            }
            times.sort_by(f64::total_cmp);
            eprintln!(
                "IDSPACE_BENCH {label} ({} B): median={:.2} ms | min={:.2} ms | id_space={expected}",
                bytes.len(),
                times[iters / 2],
                times[0],
            );
        }
    }

    #[test]
    fn tokenizer_id_space_fast_matches_oracle_across_layouts_and_anomalies() {
        // Valid cases that MUST hit the fast zero-alloc scanner.
        let valid_cases: &[(&[u8], u32)] = &[
            (
                br#"{"version":"1.0","added_tokens":[{"id":9,"content":"<eos>","special":true}],"model":{"type":"BPE","vocab":{"a":0,"0},":4,"\uD83D\uDE00":7},"merges":["a b"]}}"#,
                10,
            ),
            // Model BEFORE added_tokens, with a trailing object ending in `] } }` —
            // must NOT shortcut over `added_tokens`!
            (
                br#"{"model":{"vocab":{"a":0,"b":2},"merges":["a b"]},"added_tokens":[{"id":99,"content":"<hi>"}],"tail":{"arr":[1]}}"#,
                100,
            ),
            // Empty vocab + empty added_tokens -> id_space == 1.
            (br#"{"added_tokens":[],"model":{"vocab":{},"merges":[]}}"#, 1),
            // Missing added_tokens -> vocab max + 1.
            (br#"{"model":{"vocab":{"x":5,"y":12},"merges":[]}}"#, 13),
        ];
        for (idx, (raw, expected)) in valid_cases.iter().enumerate() {
            assert_eq!(
                tokenizer_id_space_fast(raw),
                Some(*expected),
                "case {idx} must hit fast path with exact id_space"
            );
            assert_eq!(tokenizer_id_space(raw).unwrap(), *expected);
        }

        // Real 128k DSV41 fixture must hit fast path and match Tokenizer::from_json().id_space().
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let zst = std::fs::read(root.join("fixtures/deepseek-recipe/tokenizer.json.zst"))
            .expect("dsv41 fixture");
        let dsv128 = zstd::stream::decode_all(zst.as_slice()).expect("zstd");
        let tok_oracle = ember_core::Tokenizer::from_json(&dsv128)
            .unwrap()
            .id_space();
        assert_eq!(tokenizer_id_space_fast(&dsv128), Some(tok_oracle));
        assert_eq!(tokenizer_id_space(&dsv128).unwrap(), tok_oracle);

        // Anomalies (including malformed skipped fields, invalid UTF-8 outside
        // `added_tokens`/`model.vocab`, malformed `model.merges`, and >4 KiB
        // corrupt merges ending with `] } }`) must return None from fast path
        // so fallback reports exact errors.
        let mut big_bad_merges =
            br#"{"added_tokens":[],"model":{"vocab":{"a":0},"merges":["a b","#.to_vec();
        for _ in 0..600 {
            big_bad_merges.extend_from_slice(br#""c d","#);
        }
        big_bad_merges.extend_from_slice(br#"truX,"e f"]}}"#);
        let mut big_bad_utf8_merges =
            br#"{"added_tokens":[],"model":{"vocab":{"a":0},"merges":["a b","#.to_vec();
        for _ in 0..600 {
            big_bad_utf8_merges.extend_from_slice(br#""c d","#);
        }
        big_bad_utf8_merges.push(b'"');
        big_bad_utf8_merges.push(0xFF);
        big_bad_utf8_merges.extend_from_slice(br#""]}}"#);
        for (idx, bad) in [
            br#"{"added_tokens":[{"id":1,"id":2,"content":"x"}],"model":{"vocab":{"a":0}}}"#
                .as_slice(),
            br#"{"added_tokens":[],"model":{"vocab":{"a":0,}}}"#.as_slice(),
            br#"{"added_tokens":[],"model":{"vocab":{"a":0},}}"#.as_slice(),
            br#"{"added_tokens":[],"model":{"vocab":{"a":0}},}"#.as_slice(),
            br#"{"added_tokens":[],"model":{"vocab":{"\uD800":0}}}"#.as_slice(),
            br#"{"added_tokens":[],"model":{"vocab":{"a":01}}}"#.as_slice(),
            b"{\"added_tokens\":[],\"model\":{\"vocab\":{\"a\xFF\":0}}}",
            b"{\"extra\":\"bad\xFFutf8\",\"added_tokens\":[],\"model\":{\"vocab\":{\"a\":0}}}",
            br#"{"pre_tokenizer":{],"added_tokens":[],"model":{"vocab":{"a":0}}}"#.as_slice(),
            br#"{"normalizer":{"bad":truX},"added_tokens":[],"model":{"vocab":{"a":0}}}"#
                .as_slice(),
            br#"{"added_tokens":[],"model":{"vocab":{"a":0},"merges":["a",]}}"#.as_slice(),
            big_bad_merges.as_slice(),
            big_bad_utf8_merges.as_slice(),
        ]
        .iter()
        .enumerate()
        {
            assert!(
                tokenizer_id_space_fast(bad).is_none(),
                "malformed input {idx} must fall back"
            );
            assert!(
                tokenizer_id_space(bad).is_err(),
                "malformed input {idx} must error via oracle"
            );
        }
    }
}
