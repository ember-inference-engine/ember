//! The bounded HTTP front: one dedicated `poll(2)` thread owns the listener and
//! every socket that is still being read, parses requests incrementally, and
//! hands a completed request to the admission channel at the exact instant the
//! last body byte is parsed.
//!
//! Why this exists: the server used to spawn one
//! reader thread per connection. Eight barrier-released clients produced eight
//! independent socket wakeups and eight CFS runqueue waits between "final byte
//! readable" and `enqueued_at`, and the M3R server arm measured that schedule,
//! not the request. A single poll thread that is already running turns the
//! eight wakeups into one `poll` return and eight short reads; the enqueue
//! timestamp remains at the same semantic point (after the permit is reserved,
//! immediately before `try_send`) and the trace text is unchanged.
//!
//! The front is a transport bound, not an admission decision: `admission::Queue`
//! and its settle/hold policy are untouched. A completed request still reserves
//! the same total-pending permit, a full queue still answers the same 429, and
//! the dispatch thread still owns every socket after handoff.
//!
//! A connection that already carries another request (HTTP/1.1 pipelining, or
//! a request that arrived before the response) hands its first request to
//! dispatch and keeps reading the rest from a private `dup` in a small
//! continuation thread. That thread waits for the response before handing off
//! the next request, so replies stay in request order; the common one-request
//! connection still costs no thread. Before this, `complete_request` truncated
//! the buffer to the declared body and every byte after the first request on a
//! shared connection was dropped.

use super::{
    reject_malformed, reject_queue_full, Job, MalformedRead, PendingPermit, MAX_REQUEST_BODY_BYTES,
    STREAM_WRITE_TIMEOUT,
};
use crate::accept::Limit;
use crate::protocols::WireProtocol;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::fd::{AsRawFd, RawFd};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

/// Largest header block the old `read_http` accepted before it failed. The
/// incremental scanner keeps that exact rule: a terminator found in the current
/// buffer wins, otherwise a buffer already over the limit is refused.
const HEADER_LIMIT: usize = 1 << 20;

/// Bounds on the chunk framing itself. A size line is a hex count and optional
/// extension; a trailer field is a header line. The official router's header
/// bounds are the model: an overlong line is refused before the poll front
/// rescans it, and the trailer block as a whole gets its own cap.
const MAX_CHUNK_SIZE_LINE: usize = 128;
const MAX_TRAILER_LINE: usize = 8 * 1024;
const MAX_TRAILER_BYTES: usize = 64 * 1024;

/// Bytes one socket may deliver per poll turn. A 32 MiB body is deliberately
/// read in bounded slices so it cannot delay the seven other sockets that
/// completed in the same wakeup. This is a fairness budget, not a body bound.
const READ_CHUNK: usize = 16 * 1024;

/// Accept at most this many sockets per poll turn; a SYN burst must not starve
/// readers that are already in the set.
const ACCEPT_BATCH: usize = 8;

/// A rejected connection's error frame is written by a small fixed pool, never
/// on the poll front. The pool is bounded; a double saturation drops the frame
/// rather than parking every reader behind a client that does not read.
const REJECT_WRITE_TIMEOUT: Duration = Duration::from_millis(200);
/// A refused connection still has to be attributed to its wave so a lane
/// dropped before handoff wakes the rank's delivery wait. The request header
/// block is inspected; the body is not parsed and the connection closes after
/// the 429. The bound keeps a client that sends nothing from parking a reject
/// worker.
const REJECT_TAG_TIMEOUT: Duration = Duration::from_millis(200);
/// Enough for the world front's small header block; a larger block is not a
/// wave lane the rank can attribute from the bytes it has.
const REJECT_TAG_LIMIT: usize = 16 * 1024;
const REJECT_WORKERS: usize = 2;
const REJECT_QUEUE: usize = 64;

/// Sockets currently holding an accept permit.
static CONNECTIONS_ACTIVE: AtomicUsize = AtomicUsize::new(0);
/// Connections refused at accept with a 429 (`connection_rejections_total`).
static CONNECTION_REJECTIONS: AtomicU64 = AtomicU64::new(0);
/// Refused connections whose 429 frame could not be queued (double saturation).
static CONNECTION_REJECTIONS_DROPPED: AtomicU64 = AtomicU64::new(0);
/// Incomplete requests closed at the read deadline (`http_timeouts_total`).
static HTTP_TIMEOUTS: AtomicU64 = AtomicU64::new(0);
/// True for the `--max-connections 0` diagnostics escape.
static FRONT_UNBOUNDED: AtomicBool = AtomicBool::new(false);

/// The `/metrics` view of the front's additive A0 counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FrontMetrics {
    pub connections_active: usize,
    pub connection_rejections: u64,
    pub connection_rejections_dropped: u64,
    pub http_timeouts: u64,
    pub unbounded: bool,
}

pub(super) fn metrics() -> FrontMetrics {
    FrontMetrics {
        connections_active: CONNECTIONS_ACTIVE.load(Ordering::Acquire),
        connection_rejections: CONNECTION_REJECTIONS.load(Ordering::Relaxed),
        connection_rejections_dropped: CONNECTION_REJECTIONS_DROPPED.load(Ordering::Relaxed),
        http_timeouts: HTTP_TIMEOUTS.load(Ordering::Relaxed),
        unbounded: FRONT_UNBOUNDED.load(Ordering::Relaxed),
    }
}

/// One rendered `/metrics` document, as the dispatch thread last published it.
#[derive(Debug, Clone)]
pub(super) struct RenderedMetrics {
    /// Prometheus text, byte-for-byte what the rank's route would write.
    pub(super) text: String,
    /// The JSON snapshot (`/metrics?format=json`, or `Accept: application/json`).
    pub(super) json: String,
    /// When the dispatch thread rendered it. The front never renders: a scrape
    /// is answered from this snapshot, so this is the newest counter state a
    /// scrape can name. Kept for the staleness bound a test asserts; the
    /// response carries no timestamp.
    #[allow(dead_code)]
    pub(super) rendered_at: std::time::Instant,
}

/// The last rank-0 `/metrics` documents, shared between the dispatch thread and
/// the poll front.
///
/// `/metrics` used to be handed to the dispatch loop like a lane, so a scrape
/// queued behind the wave: under a steady join stream a normal 10 s scrape
/// timed out. The front answers it on its own thread from this snapshot
/// instead, exactly as it already answers `/health`. The dispatch thread
/// publishes a fresh pair before the front starts and after every wave, so a
/// scrape costs no admission slot and never waits for a cohort; the cost is
/// staleness bounded by one wave, which states.
#[derive(Debug, Default)]
pub(super) struct MetricsSnapshot {
    rendered: std::sync::RwLock<Option<RenderedMetrics>>,
}

impl MetricsSnapshot {
    /// Replace the snapshot. A reader that wins the race keeps the older pair,
    /// so a scrape is always a complete document, never a torn counter state.
    pub(super) fn publish(&self, text: String, json: String) {
        let rendered = RenderedMetrics {
            text,
            json,
            rendered_at: std::time::Instant::now(),
        };
        match self.rendered.write() {
            Ok(mut slot) => *slot = Some(rendered),
            Err(poisoned) => *poisoned.into_inner() = Some(rendered),
        }
    }

    /// The newest snapshot, or `None` before the first publication.
    pub(super) fn load(&self) -> Option<RenderedMetrics> {
        match self.rendered.read() {
            Ok(slot) => slot.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }
}

/// The metric name for `ember_connections_active`. The diagnostics-only
/// `--max-connections 0` mode is labelled `unbounded` as
/// requires; the default bounded mode keeps the unlabelled series.
pub(super) fn connections_active_metric(front: FrontMetrics) -> String {
    if front.unbounded {
        "ember_connections_active{limit=\"unbounded\"}".into()
    } else {
        "ember_connections_active".into()
    }
}

/// One parsed request, exactly the tuple `read_http` returned.
pub(super) type HttpRequest = (String, String, Vec<u8>, String);

/// How the body after the header block is delimited.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BodyFraming {
    /// A `Content-Length` body. The length is the last declared one, as the
    /// frozen reader's rule.
    Length(usize),
    /// `Transfer-Encoding: chunked`. Hyper and the official axum router decode
    /// this transparently (`helios/src/server/http.rs:155-163`); the front must
    /// hand dispatch the decoded bytes and keep the next pipelined request.
    Chunked,
}

/// Incremental chunked-body decoder. `pos` is an absolute offset into
/// [`RequestReader::buf`], so a chunk boundary and a socket read boundary are
/// independent.
#[derive(Debug)]
struct ChunkedBody {
    pos: usize,
    /// Absolute offset through which the current size or trailer line has
    /// already been searched for `\r\n`. A miss remembers the last byte so a
    /// split `\r`/`\n` is retried without rescanning the whole line.
    line_scanned: usize,
    /// Trailer bytes consumed so far, so a client cannot drip trailers forever.
    trailer_bytes: usize,
    /// Bytes still owed by the current data chunk, or `None` while a size line
    /// is being parsed.
    remaining: Option<usize>,
    /// The zero-size chunk was read; only trailer fields remain.
    trailer: bool,
    decoded: Vec<u8>,
    done: bool,
    /// Number of bytes examined by the size/trailer line scans, so a test can
    /// pin linearity without depending on wall time.
    #[cfg(test)]
    scanned_bytes: usize,
}

/// Incremental HTTP/1.1 request reader with the old blocking reader's exact
/// wire rules: last `Content-Length` wins, a non-numeric value means zero, an
/// oversized declared body is a typed 413, and EOF before `want` bytes keeps the
/// short body (the pre-existing behaviour, pinned by tests). `Transfer-Encoding:
/// chunked` is decoded incrementally, with the same 32 MiB raw-body bound the
/// official `DefaultBodyLimit` applies (`helios/src/server.rs:427`).
#[derive(Debug)]
pub(super) struct RequestReader {
    buf: Vec<u8>,
    /// Offset just past the `\r\n\r\n` terminator, once found.
    header_end: Option<usize>,
    /// Bytes already searched for the terminator, so a one-byte dribble is
    /// linear rather than quadratic.
    scanned: usize,
    /// How the body is delimited once the header has been parsed.
    framing: Option<BodyFraming>,
    /// Chunked decode state, present only for a chunked request.
    chunked: Option<ChunkedBody>,
    /// The parsed method/path/headers, retained until the body completes.
    request: Option<HttpRequest>,
}

/// What one `feed`/`finish` call learned.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Progress {
    /// The request is not complete yet; wait for another readiness event.
    NeedMore,
    /// A complete request, or `None` for a clean close before any HTTP bytes.
    Complete(Option<HttpRequest>),
}

impl RequestReader {
    pub(super) fn new() -> Self {
        Self {
            buf: Vec::new(),
            header_end: None,
            scanned: 0,
            framing: None,
            chunked: None,
            request: None,
        }
    }

    /// Feed bytes that arrived from the socket.
    pub(super) fn feed(&mut self, bytes: &[u8]) -> anyhow::Result<Progress> {
        if !bytes.is_empty() {
            self.buf.extend_from_slice(bytes);
        }
        self.advance(false)
    }

    /// The peer closed. A clean close before any bytes is not a request; a close
    /// mid-header is malformed; a close mid-body keeps the short body, matching
    /// the old blocking reader exactly.
    pub(super) fn finish(&mut self) -> anyhow::Result<Progress> {
        self.advance(true)
    }

    fn advance(&mut self, eof: bool) -> anyhow::Result<Progress> {
        if self.request.is_some() && self.body_complete() {
            return Ok(Progress::Complete(self.complete_request()));
        }

        if self.header_end.is_none() {
            let start = self.scanned.saturating_sub(3);
            if let Some(offset) = self.buf[start..]
                .windows(4)
                .position(|window| window == b"\r\n\r\n")
            {
                let header_end = start + offset;
                self.header_end = Some(header_end);
                self.parse_header(header_end)?;
            } else {
                self.scanned = self.buf.len();
                if eof {
                    if self.buf.is_empty() {
                        return Ok(Progress::Complete(None));
                    }
                    anyhow::bail!("connection closed before headers");
                }
                if self.buf.len() > HEADER_LIMIT {
                    anyhow::bail!("headers too large");
                }
                return Ok(Progress::NeedMore);
            }
        }

        if matches!(self.framing, Some(BodyFraming::Chunked)) {
            self.advance_chunked(eof)?;
        }
        if self.body_complete() {
            return Ok(Progress::Complete(self.complete_request()));
        }
        if eof {
            if matches!(self.framing, Some(BodyFraming::Chunked)) {
                anyhow::bail!("connection closed inside a chunked body");
            }
            // `want` stays as declared and the short body is what dispatch sees,
            // exactly as the old loop's `body.truncate(want)` no-op did.
            return Ok(Progress::Complete(self.complete_request()));
        }
        Ok(Progress::NeedMore)
    }

    /// Decode every whole chunk currently buffered. A partial size line, data
    /// chunk or trailer waits for the next readiness event; the decoder keeps
    /// its offset so an arbitrarily split socket deliverable is linear.
    fn advance_chunked(&mut self, eof: bool) -> anyhow::Result<()> {
        let body_start = self.header_end.map_or(0, |end| end.saturating_add(4));
        let buf = &self.buf;
        let state = self.chunked.as_mut().expect("chunked framing state");
        if state.done {
            return Ok(());
        }
        // The encoded body shares the official 32 MiB `DefaultBodyLimit`.
        if buf.len().saturating_sub(body_start) > MAX_REQUEST_BODY_BYTES {
            return Err(anyhow::Error::new(MalformedRead {
                path: self
                    .request
                    .as_ref()
                    .map(|(_, path, _, _)| path.split('?').next().unwrap_or(path).to_string())
                    .unwrap_or_else(|| "/".to_string()),
                detail: format!(
                    "chunked request body of more than {MAX_REQUEST_BODY_BYTES} bytes is too large"
                ),
                too_large: true,
                too_many_headers: false,
            }));
        }
        loop {
            if state.trailer {
                let rest = &buf[state.pos..];
                if rest.len() < 2 {
                    if eof {
                        anyhow::bail!("connection closed inside a chunked trailer");
                    }
                    return Ok(());
                }
                if rest.starts_with(b"\r\n") {
                    state.pos += 2;
                    state.done = true;
                    return Ok(());
                }
                let start = state.pos.max(state.line_scanned);
                let slice = &buf[start..];
                #[cfg(test)]
                {
                    state.scanned_bytes += slice.len().saturating_sub(1);
                }
                let Some(offset) = find_crlf(slice) else {
                    // A trailing `\r` may be the first half of a CRLF split
                    // across two reads; it does not belong to the line itself.
                    let pending = buf.len().saturating_sub(state.pos);
                    let pending_line =
                        pending.saturating_sub(usize::from(buf.last() == Some(&b'\r')));
                    if pending_line > MAX_TRAILER_LINE {
                        return Err(anyhow::Error::new(MalformedRead {
                            path: self
                                .request
                                .as_ref()
                                .map(|(_, path, _, _)| {
                                    path.split('?').next().unwrap_or(path).to_string()
                                })
                                .unwrap_or_else(|| "/".to_string()),
                            detail: format!(
                                "chunked trailer line of more than {MAX_TRAILER_LINE} bytes is too large"
                            ),
                            too_large: false,
                            too_many_headers: true,
                        }));
                    }
                    if eof {
                        anyhow::bail!("connection closed inside a chunked trailer");
                    }
                    state.line_scanned = buf.len().saturating_sub(1);
                    return Ok(());
                };
                let end = start.saturating_add(offset);
                let line_len = end.saturating_sub(state.pos);
                if line_len > MAX_TRAILER_LINE {
                    return Err(anyhow::Error::new(MalformedRead {
                        path: self
                            .request
                            .as_ref()
                            .map(|(_, path, _, _)| {
                                path.split('?').next().unwrap_or(path).to_string()
                            })
                            .unwrap_or_else(|| "/".to_string()),
                        detail: format!(
                            "chunked trailer line of more than {MAX_TRAILER_LINE} bytes is too large"
                        ),
                        too_large: false,
                        too_many_headers: true,
                    }));
                }
                state.trailer_bytes = state
                    .trailer_bytes
                    .saturating_add(line_len.saturating_add(2));
                if state.trailer_bytes > MAX_TRAILER_BYTES {
                    return Err(anyhow::Error::new(MalformedRead {
                        path: self
                            .request
                            .as_ref()
                            .map(|(_, path, _, _)| {
                                path.split('?').next().unwrap_or(path).to_string()
                            })
                            .unwrap_or_else(|| "/".to_string()),
                        detail: format!(
                            "chunked trailer block of more than {MAX_TRAILER_BYTES} bytes is too large"
                        ),
                        too_large: false,
                        too_many_headers: true,
                    }));
                }
                state.pos = end.saturating_add(2);
                state.line_scanned = state.pos;
                continue;
            }
            let Some(remaining) = state.remaining else {
                let start = state.pos.max(state.line_scanned);
                let slice = &buf[start..];
                #[cfg(test)]
                {
                    state.scanned_bytes += slice.len().saturating_sub(1);
                }
                let Some(offset) = find_crlf(slice) else {
                    // A trailing `\r` may be the first half of a CRLF split
                    // across two reads; it does not belong to the line itself.
                    let pending = buf.len().saturating_sub(state.pos);
                    let pending_line =
                        pending.saturating_sub(usize::from(buf.last() == Some(&b'\r')));
                    if pending_line > MAX_CHUNK_SIZE_LINE {
                        return Err(anyhow::Error::new(MalformedRead {
                            path: self
                                .request
                                .as_ref()
                                .map(|(_, path, _, _)| {
                                    path.split('?').next().unwrap_or(path).to_string()
                                })
                                .unwrap_or_else(|| "/".to_string()),
                            detail: format!(
                                "chunk size line of more than {MAX_CHUNK_SIZE_LINE} bytes is too long"
                            ),
                            too_large: false,
                            too_many_headers: false,
                        }));
                    }
                    if eof {
                        anyhow::bail!("connection closed inside a chunk size line");
                    }
                    state.line_scanned = buf.len().saturating_sub(1);
                    return Ok(());
                };
                let end = start.saturating_add(offset);
                let line_len = end.saturating_sub(state.pos);
                if line_len > MAX_CHUNK_SIZE_LINE {
                    return Err(anyhow::Error::new(MalformedRead {
                        path: self
                            .request
                            .as_ref()
                            .map(|(_, path, _, _)| {
                                path.split('?').next().unwrap_or(path).to_string()
                            })
                            .unwrap_or_else(|| "/".to_string()),
                        detail: format!(
                            "chunk size line of more than {MAX_CHUNK_SIZE_LINE} bytes is too long"
                        ),
                        too_large: false,
                        too_many_headers: false,
                    }));
                }
                let line = std::str::from_utf8(&buf[state.pos..end])
                    .map_err(|_| anyhow::anyhow!("chunk size is not ASCII"))?;
                let size = line.split(';').next().unwrap_or_default().trim();
                // `from_str_radix` accepts a leading `+`; RFC 9112 allows
                // only HEXDIG, and hyper refuses the sign.
                if size.is_empty() || !size.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                    anyhow::bail!("invalid chunk size: {line:?}");
                }
                let size = usize::from_str_radix(size, 16)
                    .map_err(|_| anyhow::anyhow!("invalid chunk size: {line:?}"))?;
                if size > MAX_REQUEST_BODY_BYTES {
                    return Err(anyhow::Error::new(MalformedRead {
                        path: self
                            .request
                            .as_ref()
                            .map(|(_, path, _, _)| {
                                path.split('?').next().unwrap_or(path).to_string()
                            })
                            .unwrap_or_else(|| "/".to_string()),
                        detail: format!(
                            "decoded request body of more than {MAX_REQUEST_BODY_BYTES} bytes is too large"
                        ),
                        too_large: true,
                        too_many_headers: false,
                    }));
                }
                state.pos = end.saturating_add(2);
                state.line_scanned = state.pos;
                if size == 0 {
                    state.trailer = true;
                    state.trailer_bytes = 0;
                    state.line_scanned = state.pos;
                } else {
                    state.remaining = Some(size);
                }
                continue;
            };
            let end = state.pos.saturating_add(remaining);
            if buf.len() < end.saturating_add(2) {
                if eof {
                    anyhow::bail!("connection closed inside a chunk");
                }
                return Ok(());
            }
            if &buf[end..end + 2] != b"\r\n" {
                anyhow::bail!("chunk data is not followed by CRLF");
            }
            if state.decoded.len().saturating_add(remaining) > MAX_REQUEST_BODY_BYTES {
                return Err(anyhow::Error::new(MalformedRead {
                    path: self
                        .request
                        .as_ref()
                        .map(|(_, path, _, _)| {
                            path.split('?').next().unwrap_or(path).to_string()
                        })
                        .unwrap_or_else(|| "/".to_string()),
                    detail: format!(
                        "decoded request body of more than {MAX_REQUEST_BODY_BYTES} bytes is too large"
                    ),
                    too_large: true,
                    too_many_headers: false,
                }));
            }
            state.decoded.extend_from_slice(&buf[state.pos..end]);
            state.pos = end + 2;
            state.line_scanned = state.pos;
            state.remaining = None;
        }
    }

    fn parse_header(&mut self, header_end: usize) -> anyhow::Result<()> {
        let head = String::from_utf8_lossy(&self.buf[..header_end]).to_string();
        let mut lines = head.lines();
        let request_line = lines.next().unwrap_or_default().to_string();
        let mut parts = request_line.split_whitespace();
        let method = parts.next().unwrap_or("GET").to_string();
        let path = parts.next().unwrap_or("/").to_string();
        let version = parts.next().unwrap_or_default();
        let mut want = 0usize;
        let mut transfer_encoding = None;
        for line in lines {
            if let Some((key, value)) = line.split_once(':') {
                if key.trim().eq_ignore_ascii_case("content-length") {
                    want = value.trim().parse().unwrap_or(0);
                } else if key.trim().eq_ignore_ascii_case("transfer-encoding") {
                    transfer_encoding = Some(value.trim());
                }
            }
        }
        // Hyper decodes chunked request bodies for the official router; the
        // only transfer coding this front can hand dispatch is the same one.
        let chunked = match transfer_encoding {
            None => false,
            Some(value) => {
                let last = value.rsplit(',').next().unwrap_or_default().trim();
                if !last.eq_ignore_ascii_case("chunked") {
                    anyhow::bail!("unsupported transfer coding: {value}");
                }
                // The decoder keeps the same raw-body cap; chunk framing itself
                // must not grow the buffer past the official 32 MiB limit.
                if value.split(',').any(|coding| {
                    let coding = coding.trim();
                    !coding.eq_ignore_ascii_case("chunked")
                        && !coding.eq_ignore_ascii_case("identity")
                }) {
                    anyhow::bail!("unsupported transfer coding: {value}");
                }
                // HTTP/1.0 has no chunked framing. Hyper rejects the
                // combination at the parser (role.rs:271-274); do the same
                // instead of accepting a body no HTTP/1.0 client can delimit.
                if version.eq_ignore_ascii_case("HTTP/1.0") {
                    anyhow::bail!("chunked transfer coding requires HTTP/1.1");
                }
                true
            }
        };
        if !chunked && want > MAX_REQUEST_BODY_BYTES {
            return Err(anyhow::Error::new(MalformedRead {
                path: path.split('?').next().unwrap_or(&path).to_string(),
                detail: format!("request body of {want} bytes is too large"),
                too_large: true,
                too_many_headers: false,
            }));
        }
        self.framing = Some(if chunked {
            BodyFraming::Chunked
        } else {
            BodyFraming::Length(want)
        });
        if chunked {
            self.chunked = Some(ChunkedBody {
                pos: header_end.saturating_add(4),
                line_scanned: header_end.saturating_add(4),
                trailer_bytes: 0,
                remaining: None,
                trailer: false,
                decoded: Vec::new(),
                done: false,
                #[cfg(test)]
                scanned_bytes: 0,
            });
        }
        self.request = Some((method, path, Vec::new(), head));
        Ok(())
    }

    fn body_complete(&self) -> bool {
        let Some(header_end) = self.header_end else {
            return false;
        };
        match self.framing {
            Some(BodyFraming::Length(want)) => {
                self.buf.len() >= header_end.saturating_add(4).saturating_add(want)
            }
            Some(BodyFraming::Chunked) => self.chunked.as_ref().is_some_and(|state| state.done),
            None => false,
        }
    }

    /// Build the request from the parsed header and the bytes already received.
    /// The returned body is truncated to the declared `Content-Length` (or the
    /// short body on EOF). Bytes past this request stay in `buf`: they are the
    /// next request of a pipelined connection, and dropping them lost every
    /// request after the first on a shared connection.
    fn complete_request(&mut self) -> Option<HttpRequest> {
        let header_end = self.header_end?;
        let (method, path, _, head) = self.request.take()?;
        let (body, consumed) = match self.framing? {
            BodyFraming::Length(want) => {
                let body_start = header_end.saturating_add(4);
                let body_end = body_start.saturating_add(want).min(self.buf.len());
                (self.buf.get(body_start..body_end)?.to_vec(), body_end)
            }
            BodyFraming::Chunked => {
                let state = self.chunked.take()?;
                (state.decoded, state.pos)
            }
        };
        self.buf.drain(..consumed);
        self.header_end = None;
        self.scanned = 0;
        self.framing = None;
        self.chunked = None;
        Some((method, path, body, head))
    }

    /// Bytes already received but not consumed by a completed request.
    pub(super) fn buffered_len(&self) -> usize {
        self.buf.len()
    }

    /// Parse the next complete request already buffered, without touching the
    /// socket. `None` means more bytes are needed.
    pub(super) fn next_buffered(&mut self) -> anyhow::Result<Option<HttpRequest>> {
        match self.advance(false)? {
            Progress::Complete(request) => Ok(request),
            Progress::NeedMore => Ok(None),
        }
    }

    /// The wave tag visible in the bytes received so far. A dropped request
    /// never reaches the normal handoff parse, so its partial header block is
    /// the only attribution the front still has.
    pub(super) fn wave_tag(&self) -> Option<super::WaveTag> {
        super::WaveTag::parse_bytes(&self.buf)
    }
}

/// Offset of the next `\r\n` in `bytes`, or `None` when only a partial
/// terminator is buffered.
fn find_crlf(bytes: &[u8]) -> Option<usize> {
    bytes.windows(2).position(|window| window == b"\r\n")
}

/// A frame that must be written off the poll front. A malformed read, a full
/// admission queue and an accept refusal all leave the front's ownership here.
enum Reject {
    Connection(TcpStream),
    Malformed {
        stream: TcpStream,
        error: anyhow::Error,
        counter: Arc<AtomicU64>,
    },
    QueueFull {
        stream: TcpStream,
        protocol: WireProtocol,
    },
    /// An already-framed response (the front's own `/health`). The front must
    /// not write it: a probe that does not read would park every lane reader
    /// for the socket write timeout.
    Direct {
        stream: TcpStream,
        response: String,
    },
}

/// Fixed rejection writers. The queue is bounded; a full/dropped frame never
/// blocks the front and never closes a reader's path.
struct RejectPool {
    workers: Vec<std::sync::mpsc::SyncSender<Reject>>,
    next: std::cell::Cell<usize>,
    delivery: Arc<super::WaveDelivery>,
}

impl RejectPool {
    fn start(delivery: Arc<super::WaveDelivery>) -> Self {
        let per_worker = (REJECT_QUEUE / REJECT_WORKERS).max(1);
        let mut workers = Vec::with_capacity(REJECT_WORKERS);
        for _ in 0..REJECT_WORKERS {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Reject>(per_worker);
            let delivery = Arc::clone(&delivery);
            std::thread::spawn(move || reject_worker(rx, delivery));
            workers.push(tx);
        }
        Self {
            workers,
            next: std::cell::Cell::new(0),
            delivery,
        }
    }

    /// Try every worker once, rotating the start so one busy worker does not
    /// absorb every frame. A double saturation returns the frame to the caller
    /// for a counted drop; it never blocks the front.
    fn send(&self, reject: Reject) -> Result<(), Reject> {
        let start = self.next.get();
        self.next.set((start + 1) % self.workers.len());
        let mut pending = reject;
        for offset in 0..self.workers.len() {
            let index = (start + offset) % self.workers.len();
            match self.workers[index].try_send(pending) {
                Ok(()) => return Ok(()),
                Err(std::sync::mpsc::TrySendError::Full(reject))
                | Err(std::sync::mpsc::TrySendError::Disconnected(reject)) => pending = reject,
            }
        }
        Err(pending)
    }

    fn connection(&self, stream: TcpStream) {
        CONNECTION_REJECTIONS.fetch_add(1, Ordering::Relaxed);
        if let Err(Reject::Connection(mut stream)) = self.send(Reject::Connection(stream)) {
            CONNECTION_REJECTIONS_DROPPED.fetch_add(1, Ordering::Relaxed);
            // The frame cannot be queued, but the wave must still learn that
            // its lane was dropped. The socket is still nonblocking here: take
            // only the bytes that already arrived, never wait on the front.
            observe_refused_now(&mut stream, &self.delivery);
            let _ = stream.shutdown(std::net::Shutdown::Both);
        }
    }

    fn malformed(&self, stream: TcpStream, error: anyhow::Error, counter: Arc<AtomicU64>) {
        if let Err(Reject::Malformed {
            stream, counter, ..
        }) = self.send(Reject::Malformed {
            stream,
            error,
            counter,
        }) {
            counter.fetch_add(1, Ordering::Relaxed);
            let _ = stream.shutdown(std::net::Shutdown::Both);
        }
    }

    fn queue_full(&self, stream: TcpStream, protocol: WireProtocol) {
        if let Err(Reject::QueueFull { stream, .. }) =
            self.send(Reject::QueueFull { stream, protocol })
        {
            super::QUEUE_REJECTIONS.fetch_add(1, Ordering::Relaxed);
            let _ = stream.shutdown(std::net::Shutdown::Both);
        }
    }

    /// Queue an already-framed response off the poll front. A saturated pool
    /// closes the connection instead of parking a lane reader.
    fn direct(&self, stream: TcpStream, response: String) {
        if let Err(Reject::Direct { stream, .. }) = self.send(Reject::Direct { stream, response }) {
            let _ = stream.shutdown(std::net::Shutdown::Both);
        }
    }
}

fn reject_worker(rx: std::sync::mpsc::Receiver<Reject>, delivery: Arc<super::WaveDelivery>) {
    for reject in rx {
        match reject {
            Reject::Connection(mut stream) => {
                let _ = stream.set_blocking_ready();
                if let Some(tag) = read_refused_wave_tag(&mut stream) {
                    delivery.lost(tag);
                }
                write_connection_429(&mut stream);
            }
            Reject::Malformed {
                mut stream,
                error,
                counter,
            } => {
                let _ = stream.set_blocking_ready();
                reject_malformed(&mut stream, &error, counter.as_ref());
            }
            Reject::QueueFull {
                mut stream,
                protocol,
            } => {
                let _ = stream.set_blocking_ready();
                reject_queue_full(&mut stream, protocol);
            }
            Reject::Direct {
                mut stream,
                response,
            } => {
                let _ = stream.set_blocking_ready();
                write_direct_response(&mut stream, &response);
            }
        }
    }
}

trait BlockingReady {
    fn set_blocking_ready(&mut self) -> std::io::Result<()>;
}

impl BlockingReady for TcpStream {
    fn set_blocking_ready(&mut self) -> std::io::Result<()> {
        self.set_nonblocking(false)?;
        self.set_write_timeout(Some(REJECT_WRITE_TIMEOUT))
    }
}

/// The front's per-connection state. The accept permit is dropped when the
/// request is handed to the admission channel or the socket closes.
struct FrontSlot {
    stream: Option<TcpStream>,
    reader: RequestReader,
    deadline: Instant,
    malformed: Arc<AtomicU64>,
    /// The wave tag parsed from the bytes received so far. A tagged lane is
    /// announced to [`super::WaveDelivery`] as soon as its header names its
    /// wave, before the body arrives; this is what gives the dispatch loop a
    /// bound even when no lane ever completes.
    wave: Option<super::WaveTag>,
    /// Whether the tag has been decided. A complete header with no tag cannot
    /// gain one later, so the header block is scanned at most once.
    wave_checked: bool,
    _permit: crate::accept::Permit,
}

impl Drop for FrontSlot {
    fn drop(&mut self) {
        CONNECTIONS_ACTIVE.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Everything the front needs from the booted server. The pending counter and
/// malformed counter are injected so tests never touch the process-wide ones.
#[derive(Clone)]
pub(crate) struct FrontConfig {
    pub(super) limit: Arc<Limit>,
    pub(super) read_timeout: Duration,
    /// Total pending-job bound for the shared counter. One process can host a
    /// whole rank world, so this is `--max-queue` times the rank count; passing
    /// the per-rank value would let four ranks fill one rank's budget.
    pub(super) pending_limit: usize,
    pub(super) pending: &'static AtomicUsize,
    pub(super) malformed_reads: Arc<AtomicU64>,
    /// Per-rank count of the lane requests this front has handled for each
    /// world wave. The dispatch loop uses it to tell a lane that is still
    /// being written from one the front already refused or dropped.
    pub(super) wave_delivery: Arc<super::WaveDelivery>,
    /// This rank's `context_dead`, mirrored from the dispatch thread. The
    /// front answers `GET /health` itself so a probe does not wait behind a
    /// wave the dispatch loop is holding.
    pub(super) context_dead: Arc<AtomicBool>,
    /// `/health`'s catalogue-seed status: the counts and the reason as well as
    /// the ready bit. Shared rather than copied: the front answers the probe,
    /// the dispatch thread seeds the catalogue and records the outcome.
    pub(super) graphs_ready: Arc<super::GraphSeedStatus>,
    /// The last `/metrics` document the dispatch thread rendered. The front
    /// answers a scrape from it so the scrape takes no lease and does not
    /// queue behind a cohort.
    pub(super) metrics_snapshot: Arc<MetricsSnapshot>,
    /// The boot's `--cors-origin` list. The front writes `/health` and
    /// `/metrics` itself, before dispatch, so it needs the same allow-list to
    /// attach the browser grant those answers would otherwise lose.
    pub(super) cors_origins: Vec<String>,
    /// The rank's finished-lane token witnesses, shared with the dispatch
    /// thread. The front serves `/internal/lane` from it so a lane's own
    /// completion record can be read while the wave still runs; the dispatch
    /// route waits for a wave-idle boundary and would gate every lane on the
    /// cohort.
    pub(super) lane_witness: super::LaneWitnessTable,
}

impl FrontConfig {
    /// The grant a front-written response carries when its request's `Origin`
    /// is listed. Dispatch's matcher and headers are reused so a browser gets
    /// one policy whether the answer came from the front or from a route.
    fn cors_block(&self, headers: &str) -> String {
        match super::cors_origin_for(&self.cors_origins, headers) {
            Some(origin) => super::cors_headers(origin),
            None => String::new(),
        }
    }
}

/// Connections that arrived with more than one request already buffered.
///
/// A pipelined connection has one reader thread that waits for each response
/// before handing off the next request. The dispatch side signals completion by
/// the fd it wrote to; routing every request through a side channel for the
/// common one-shot case would cost a channel per request. Only pipelined
/// connections are registered, so the map is empty for ordinary traffic.
static WATCHED_COUNT: AtomicUsize = AtomicUsize::new(0);
static WATCHED: LazyLock<Mutex<HashMap<RawFd, std::sync::mpsc::SyncSender<bool>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Register `fd` so the dispatch side can wake the connection's reader after
/// the response is written. `done` carries whether the connection can continue.
pub(super) fn watch_connection(fd: RawFd, done: std::sync::mpsc::SyncSender<bool>) {
    let Ok(mut watched) = WATCHED.lock() else {
        return;
    };
    if watched.insert(fd, done).is_none() {
        WATCHED_COUNT.fetch_add(1, Ordering::AcqRel);
    }
}

fn unwatch_connection(fd: RawFd) -> Option<std::sync::mpsc::SyncSender<bool>> {
    let mut watched = WATCHED.lock().ok()?;
    let done = watched.remove(&fd)?;
    WATCHED_COUNT.fetch_sub(1, Ordering::AcqRel);
    Some(done)
}

/// Whether this socket is a pipelined connection whose next request is waiting.
/// A JSON response on one of these writes `Connection: keep-alive` instead of
/// closing after the first reply.
pub(super) fn is_watched(fd: RawFd) -> bool {
    if WATCHED_COUNT.load(Ordering::Acquire) == 0 {
        return false;
    }
    WATCHED
        .lock()
        .is_ok_and(|watched| watched.contains_key(&fd))
}

/// The response has been written. Wake the reader with whether the connection
/// may carry another request.
pub(super) fn finish_connection(fd: RawFd, keep_alive: bool) {
    if let Some(done) = unwatch_connection(fd) {
        let _ = done.send(keep_alive);
    }
}

/// Keeps `ember_connections_active` truthful for a pipelined connection whose
/// original accept slot has already been handed to dispatch. The slot released
/// its count when it stopped reading; this connection is still open.
struct PipelinedConnection;

impl PipelinedConnection {
    fn new() -> Self {
        CONNECTIONS_ACTIVE.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Drop for PipelinedConnection {
    fn drop(&mut self) {
        CONNECTIONS_ACTIVE.fetch_sub(1, Ordering::AcqRel);
    }
}

/// The handler chose to close (a streamed body, a failed client, or a reply
/// that is not length-delimited). Drop the watch without waking a reader that
/// would only find a closed connection.
pub(super) fn abandon_connection(fd: RawFd) {
    let _ = unwatch_connection(fd);
}

/// Run the front forever. `listener` is already bound and `jobs` is the same
/// bounded channel the old per-connection readers used.
pub(super) fn run_front(
    listener: TcpListener,
    jobs: std::sync::mpsc::SyncSender<Job>,
    config: FrontConfig,
    epoch: Instant,
) -> std::io::Result<()> {
    listener.set_nonblocking(true)?;
    FRONT_UNBOUNDED.store(config.limit.is_unbounded(), Ordering::Relaxed);
    let rejects = RejectPool::start(Arc::clone(&config.wave_delivery));
    let mut slots: Vec<Option<FrontSlot>> = Vec::new();
    let mut rotation = 0usize;
    let mut chunk = [0u8; READ_CHUNK];

    loop {
        // SIGINT stops the front: no new connection is parsed or handed off.
        // `serve`'s dispatch loop answers every lane already handed to it.
        if crate::serve::shutdown::requested() {
            return Ok(());
        }
        // A same-process world aborts every rank together. Without this the
        // rank's blocking poll never learns, and the supervisor's scope join
        // waits forever after the world front has already failed.
        let world = crate::rank_group::installed();
        if let Some(world) = &world {
            if world.abort_reason().is_some() {
                return Ok(());
            }
        }
        // The listener stays in the poll set even when the accept bound is full:
        //  A0 defines that case as one 429 at accept, and the bounded
        // per-turn accept batch keeps a SYN flood from starving the readers.
        let mut fds: Vec<libc::pollfd> = Vec::with_capacity(slots.len() + 1);
        let mut slot_at: Vec<usize> = Vec::with_capacity(slots.len());
        fds.push(libc::pollfd {
            fd: listener.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        });
        for (index, slot) in slots.iter().enumerate() {
            if let Some(slot) = slot {
                fds.push(libc::pollfd {
                    // A `Slot` is constructed only at `front.rs:1369` with
                    // `stream: Some(..)`; `read_once` borrows it and never takes
                    // the stream, and every arm that does take it drops the slot
                    // instead of putting it back in `slots`. So `Some(slot)` in
                    // this Vec always carries its stream.
                    fd: slot
                        .stream
                        .as_ref()
                        .expect("a live slot owns its stream")
                        .as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                });
                slot_at.push(index);
            }
        }
        let timeout = poll_timeout(&slots, Instant::now());
        // An idle slot list polls forever (`poll_timeout` returns -1); under a
        // world, or once the SIGINT handler is installed, wake often enough to
        // observe the stop. `-1.min(200)` is still -1, so the idle case must
        // take the 200 ms wake explicitly: without it a rank with no live
        // connection never returns from `run_front` and its supervisor's
        // `thread::scope` join waits forever.
        let timeout = if world.is_some() || crate::serve::shutdown::installed() {
            if timeout < 0 {
                200
            } else {
                timeout.min(200)
            }
        } else {
            timeout
        };
        // SAFETY: `fds` is a live `Vec<libc::pollfd>` whose length is passed
        // with its pointer, so `poll` reads and writes at most those
        // initialized entries; it retains neither the pointer nor the entries
        // after returning. `timeout` is a plain `c_int` and `fds.len()` fits
        // `nfds_t` (it is bounded by the connection table).
        let ready = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, timeout) };
        if ready < 0 {
            let error = std::io::Error::last_os_error();
            if error.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(error);
        }

        if fds[0].revents != 0 {
            accept_batch(&listener, &config, &mut slots, &rejects);
        }

        // Drain every socket that reported readiness before the next `poll`.
        // This is the wakeup-to-handoff ordering the M3R ticket asks for: one
        // wake covers the whole released cohort, and no completion waits for a
        // second scheduler event.
        let mut ready_slots: Vec<usize> = Vec::new();
        for (position, index) in slot_at.iter().enumerate() {
            if fds[position + 1].revents != 0 {
                ready_slots.push(*index);
            }
        }
        if !ready_slots.is_empty() {
            let order: Vec<usize> = rotated_order(ready_slots.len(), rotation).collect();
            rotation = rotation.wrapping_add(1);
            for position in order {
                let index = ready_slots[position];
                let Some(mut slot) = slots[index].take() else {
                    continue;
                };
                match read_once(&mut slot, &mut chunk, &config.wave_delivery) {
                    SlotRead::NeedMore => slots[index] = Some(slot),
                    SlotRead::Complete(request) => {
                        // The slot was taken out of `slots` above; it came from
                        // the constructor at `front.rs:1369` with `stream:
                        // Some(..)`, and this is the first take, so it cannot
                        // be `None`.
                        let stream = slot.stream.take().expect("live slot owns a stream");
                        let reader = std::mem::replace(&mut slot.reader, RequestReader::new());
                        drop(slot);
                        if let Some(request) = request {
                            // Bytes past this request mean the client pipelined
                            // another one on the same connection. A one-shot
                            // probe is answered here; a pipelined one keeps
                            // the existing continuation path.
                            let one_shot =
                                reader.buffered_len() == 0 && !stream_has_pending(&stream);
                            // A health or metrics probe is answered by the
                            // front itself. The dispatch thread may be inside
                            // a long wave (or waiting for one); a liveness or
                            // scrape probe must not queue behind it. The body
                            // is the same one the rank's route writes.
                            if let Some(response) =
                                probe_response(&request.0, &request.1, &request.3, &config)
                                    .filter(|_| one_shot)
                            {
                                if let Some(tag) = super::WaveTag::parse(&request.3) {
                                    // The front disposed of this lane itself;
                                    // count it so a tagged probe cannot keep a
                                    // wave short forever.
                                    config.wave_delivery.lost(tag);
                                }
                                // The reject pool owns the write; the front
                                // must not block on a probe that does not read.
                                rejects.direct(stream, response);
                                continue;
                            }
                            // Bytes past this request mean the client pipelined
                            // another one on the same connection. Hand the
                            // first request to dispatch and keep a private
                            // reader thread for the rest; without this the
                            // surplus bytes were discarded and every request
                            // after the first on a shared connection was lost.
                            if one_shot {
                                hand_off(stream, request, &config, &jobs, epoch, &rejects, None);
                                continue;
                            }
                            let Ok(read_side) = stream.try_clone() else {
                                hand_off(stream, request, &config, &jobs, epoch, &rejects, None);
                                continue;
                            };
                            let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
                            let watched = hand_off(
                                stream,
                                request,
                                &config,
                                &jobs,
                                epoch,
                                &rejects,
                                Some(done_tx),
                            );
                            if watched {
                                let jobs = jobs.clone();
                                let config = config.clone();
                                std::thread::spawn(move || {
                                    let _active = PipelinedConnection::new();
                                    continue_pipelined(
                                        read_side, reader, jobs, config, epoch, done_rx,
                                    );
                                });
                            }
                        }
                    }
                    SlotRead::Malformed(error) => {
                        let tag = slot.reader.wave_tag();
                        // Same constructor invariant as the Complete arm: this
                        // slot came from `slots` this iteration and its stream
                        // has not been taken.
                        let stream = slot.stream.take().expect("live slot owns a stream");
                        let counter = Arc::clone(&slot.malformed);
                        drop(slot);
                        if let Some(tag) = tag {
                            config.wave_delivery.lost(tag);
                        }
                        rejects.malformed(stream, error, counter);
                    }
                    SlotRead::Gone => {
                        if let Some(tag) = slot.reader.wave_tag() {
                            config.wave_delivery.lost(tag);
                        }
                    }
                }
            }
        }

        let now = Instant::now();
        for slot in &mut slots {
            let expired = slot
                .as_ref()
                .is_some_and(|slot| now.saturating_duration_since(slot.deadline) > Duration::ZERO);
            if expired {
                // `is_some_and` returned true on this same `Option`, and the
                // loop holds `&mut slots`, so the take cannot be `None`.
                let mut slot = slot.take().expect("expired slot is present");
                HTTP_TIMEOUTS.fetch_add(1, Ordering::Relaxed);
                if let Some(tag) = slot.reader.wave_tag() {
                    config.wave_delivery.lost(tag);
                }
                // A slowloris gets no application reply: the transport closed
                // before the request existed.
                if let Some(stream) = slot.stream.as_mut() {
                    let _ = stream.shutdown(std::net::Shutdown::Both);
                }
                drop(slot);
            }
        }
        slots.retain(Option::is_some);
    }
}

/// Frozen copy of the legacy blocking `read_http` body from base commit
/// `a34bd8a3aee107ba0706456d8a90651aff078a3f` (the real pre-PR oracle).
///
/// This is deliberately *not* a wrapper around [`RequestReader`]: the
/// differential tests must compare the new incremental parser with the exact
/// old algorithm, so that a regression on either side is observable. It is
/// generic over `Read` only so the test harness can feed exact byte splits;
/// the algorithm, limits and error text are byte-for-byte the old code.
#[cfg(test)]
pub(super) fn old_read_http<R: Read>(stream: &mut R) -> anyhow::Result<Option<HttpRequest>> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            if buf.is_empty() {
                return Ok(None);
            }
            anyhow::bail!("connection closed before headers");
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break p;
        }
        if buf.len() > 1 << 20 {
            anyhow::bail!("headers too large");
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = head.lines();
    let request = lines.next().unwrap_or_default().to_string();
    let mut parts = request.split_whitespace();
    let method = parts.next().unwrap_or("GET").to_string();
    let path = parts.next().unwrap_or("/").to_string();
    let mut want = 0usize;
    let header_block = head.clone();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                want = v.trim().parse().unwrap_or(0);
            }
        }
    }
    // A body larger than any prompt this server can hold is refused rather than
    // allocated: the request is JSON text, and 32 MiB is far past every page.
    if want > MAX_REQUEST_BODY_BYTES {
        return Err(anyhow::Error::new(MalformedRead {
            path: path.split('?').next().unwrap_or(&path).to_string(),
            detail: format!("request body of {want} bytes is too large"),
            too_large: true,
            too_many_headers: false,
        }));
    }
    let mut body = buf[header_end + 4..].to_vec();
    while body.len() < want {
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
    }
    body.truncate(want);
    Ok(Some((method, path, body, header_block)))
}

enum SlotRead {
    NeedMore,
    Complete(Option<HttpRequest>),
    Malformed(anyhow::Error),
    Gone,
}

/// One bounded read from a nonblocking socket, then parse what arrived. Errors
/// leave the socket in the slot; the caller moves it to the reject pool.
///
/// Every byte read is also recorded against the connection's wave, and a
/// tagged header is announced before its body completes. A wave whose first
/// body never finishes is therefore still visible to the dispatch loop's
/// no-byte bound.
fn read_once(slot: &mut FrontSlot, chunk: &mut [u8], delivery: &super::WaveDelivery) -> SlotRead {
    note_wave_bytes(slot, delivery, 0);
    let Some(stream) = slot.stream.as_mut() else {
        return SlotRead::Gone;
    };
    match stream.read(chunk) {
        Ok(0) => {
            let progress = slot.reader.finish();
            note_wave_bytes(slot, delivery, 0);
            match progress {
                Ok(Progress::Complete(request)) => SlotRead::Complete(request),
                Ok(Progress::NeedMore) => SlotRead::Gone,
                Err(error) => SlotRead::Malformed(error),
            }
        }
        Ok(n) => {
            let progress = slot.reader.feed(&chunk[..n]);
            note_wave_bytes(slot, delivery, n);
            match progress {
                Ok(Progress::Complete(request)) => SlotRead::Complete(request),
                Ok(Progress::NeedMore) => SlotRead::NeedMore,
                Err(error) => SlotRead::Malformed(error),
            }
        }
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
            ) =>
        {
            SlotRead::NeedMore
        }
        Err(error) => SlotRead::Malformed(error.into()),
    }
}

/// Decide the slot's wave tag from the bytes received so far and count `bytes`
/// toward that wave's progress.
fn note_wave_bytes(slot: &mut FrontSlot, delivery: &super::WaveDelivery, bytes: usize) {
    if !slot.wave_checked {
        match slot.reader.wave_tag() {
            Some(tag) => {
                slot.wave = Some(tag);
                slot.wave_checked = true;
                delivery.announce(tag);
            }
            // A complete header with no tag cannot gain one later; stop
            // rescanning the body.
            None if slot.reader.header_end.is_some() => slot.wave_checked = true,
            None => {}
        }
    }
    if let Some(tag) = slot.wave {
        delivery.progress(tag, bytes);
    }
}

/// Whether the socket already holds bytes that belong to another request.
/// Called while the socket is still nonblocking; `WouldBlock` means the client
/// has not sent the next request yet, which is the one-shot case.
fn stream_has_pending(stream: &TcpStream) -> bool {
    let mut probe = [0u8; 1];
    matches!(stream.peek(&mut probe), Ok(n) if n > 0)
}

/// The front's own answer to a read-only probe: `GET /health` or `/metrics`.
///
/// Only a read-only probe is intercepted. The 200 body comes from the same
/// builder the rank's route calls (`health_ok_body`), and both read the warm's
/// last published sample, so the front thread never walks a mapped plane's
/// page tables to answer. The 503 objects and the metrics snapshot are exact.
/// Keeping this on the front means a probe is answered even while the rank is
/// inside a wave or waiting for one, which is exactly when an operator needs
/// the signal.
fn probe_response(method: &str, path: &str, headers: &str, config: &FrontConfig) -> Option<String> {
    health_response(method, path, headers, config)
        .or_else(|| metrics_response(method, path, headers, config))
        .or_else(|| lane_witness_response(method, path, headers, config))
}

/// The front's own answer to `GET /internal/lane`.
///
/// The world front reads a finished lane's completion record as soon as that
/// lane's relay returns, so the record must be readable while the dispatch
/// loop is still inside the wave. The route is the same shape `/internal/lane`
/// serves from dispatch (`serve/handle.rs`): `?stamps=a,b` answers one digest
/// over exactly those records, `?stamp=a` one lane's record. Only digests and
/// counts cross this surface, never token ids.
fn lane_witness_response(
    method: &str,
    path: &str,
    headers: &str,
    config: &FrontConfig,
) -> Option<String> {
    let head = match method {
        "GET" => false,
        "HEAD" => true,
        _ => return None,
    };
    let (route, query) = match path.split_once('?') {
        Some((route, query)) => (route, query),
        None => (path, ""),
    };
    if route != "/internal/lane" {
        return None;
    }
    let (status, body) = if let Some(stamps) = super::query_value(query, "stamps") {
        let stamps: Vec<&str> = if stamps.is_empty() {
            Vec::new()
        } else {
            stamps.split(',').collect()
        };
        match super::cohort_witness_digest(&config.lane_witness, &stamps) {
            Some((digest, exact)) => (
                "200 OK",
                serde_json::json!({
                    "lanes": stamps.len(),
                    "exact": exact,
                    "digest": digest,
                })
                .to_string(),
            ),
            None => (
                "404 Not Found",
                "{\"error\":\"no cohort record\"}".to_string(),
            ),
        }
    } else {
        match super::query_value(query, "stamp").and_then(|stamp| config.lane_witness.lookup(stamp))
        {
            Some(record) => (
                "200 OK",
                serde_json::json!({
                    "tokens": record.tokens,
                    "usage": record.usage,
                    "exact": record.exact,
                    "digest": record.digest,
                })
                .to_string(),
            ),
            None => (
                "404 Not Found",
                "{\"error\":\"no lane record\"}".to_string(),
            ),
        }
    };
    let cors = config.cors_block(headers);
    Some(format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n{cors}\r\n{}",
        body.len(),
        if head { "" } else { body.as_str() }
    ))
}

/// The front's own answer to `GET`/`HEAD /metrics`.
///
/// A scrape takes no admission slot: it is answered from the document the
/// dispatch thread last published, so a running wave cannot queue it. The
/// selection of Prometheus text versus JSON is the rank route's own
/// `metrics_wants_json`; a format the route would refuse (`?format=xml`) is
/// left to dispatch so the client gets the route's typed 400 instead of a
/// silently different document. A method the route does not serve (POST) is
/// likewise left to the dispatch loop's 405.
fn metrics_response(
    method: &str,
    path: &str,
    headers: &str,
    config: &FrontConfig,
) -> Option<String> {
    // The residency sample walks page tables, so do not take it for a
    // non-metrics request: the front calls this for every completed request
    // that is not `/health`, and the route check belongs before `counters()`.
    if !matches!(method, "GET" | "HEAD") {
        return None;
    }
    if path.split('?').next().unwrap_or(path) != "/metrics" {
        return None;
    }
    metrics_response_with(
        method,
        path,
        headers,
        config,
        crate::engram_resident::counters(),
    )
}

/// [`metrics_response`] with the Engram residency view injected, so a test can
/// drive the live-append path without installing a process-wide pass.
fn metrics_response_with(
    method: &str,
    path: &str,
    headers: &str,
    config: &FrontConfig,
    resident: crate::engram_resident::EngramResidentCounters,
) -> Option<String> {
    let head = match method {
        "GET" => false,
        "HEAD" => true,
        _ => return None,
    };
    let (route, query) = match path.split_once('?') {
        Some((route, query)) => (route, query),
        None => (path, ""),
    };
    if route != "/metrics" {
        return None;
    }
    // `Err` is the route's typed 400; only the two documents this cache holds
    // are answered here, and the dispatch loop keeps the refusal.
    let json = super::metrics_wants_json(query, headers).ok()?;
    let rendered = config.metrics_snapshot.load()?;
    // The Engram residency series is the one counter that moves without a
    // wave: the boot's page-cache pass runs on its own thread between
    // requests. It is therefore not part of the published snapshot and is
    // filled in here, from the live pass, so a scrape during a warm sees the
    // progress. Every other series stays byte-for-byte the dispatch thread's,
    // and a boot without a warm appends nothing.
    let body = if !resident.active {
        if json {
            rendered.json.clone()
        } else {
            rendered.text.clone()
        }
    } else if json {
        let mut value: serde_json::Value = match serde_json::from_str(&rendered.json) {
            Ok(value) => value,
            Err(error) => {
                // A queued scrape would be a silent fallback; say the snapshot
                // is unusable instead of turning the scrape into a request.
                serve_err!(
                    "[  warn  ] metrics: the published JSON snapshot does not parse: {error}"
                );
                let body = "metrics snapshot unavailable\n";
                return Some(format!(
                    "HTTP/1.1 500 Internal Server Error\r\nContent-Type: text/plain\r\n\
                     Content-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    if head { "" } else { body }
                ));
            }
        };
        crate::engram_resident::insert_json(&mut value, resident);
        value.to_string()
    } else {
        let mut text = rendered.text.clone();
        crate::engram_resident::append_text(&mut text, resident);
        text
    };
    let content_type = if json {
        "application/json"
    } else {
        "text/plain; version=0.0.4"
    };
    let cors = config.cors_block(headers);
    Some(format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n\
         Connection: close\r\n{cors}\r\n{}",
        body.len(),
        if head { "" } else { body.as_str() }
    ))
}

/// The front's own answer to `GET /health`.
fn health_response(
    method: &str,
    path: &str,
    headers: &str,
    config: &FrontConfig,
) -> Option<String> {
    health_response_with(method, path, headers, config, None)
}

/// [`health_response`] with the Engram warm view injected, so a test can drive
/// warming→done without installing a process-wide pass.
///
/// `None` reads the live view only on the 200 branch: a probe that is about to
/// answer 503 must not pay for `counters()`' residency sample.
fn health_response_with(
    method: &str,
    path: &str,
    headers: &str,
    config: &FrontConfig,
    resident: Option<crate::engram_resident::EngramResidentCounters>,
) -> Option<String> {
    if method != "GET" {
        return None;
    }
    if path.split('?').next().unwrap_or(path) != "/health" {
        return None;
    }
    let (status, body) = if crate::serve::shutdown::requested() {
        (
            "503 Service Unavailable",
            crate::serve::shutdown::health_body(),
        )
    } else if config.context_dead.load(Ordering::Acquire) {
        (
            "503 Service Unavailable",
            super::health_unavailable_body().to_string(),
        )
    } else {
        let graphs = config.graphs_ready.report();
        let body = match resident {
            Some(resident) => super::health_ok_body_with(resident, graphs),
            None => super::health_ok_body(graphs),
        };
        ("200 OK", body)
    };
    let cors = config.cors_block(headers);
    Some(format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n{cors}\r\n{body}",
        body.len()
    ))
}

/// Write one already-framed response on a reject worker and close. The worker
/// sets blocking plus the 200 ms write bound before calling this.
fn write_direct_response(stream: &mut TcpStream, response: &str) {
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
    let _ = stream.shutdown(std::net::Shutdown::Both);
}

fn accept_batch(
    listener: &TcpListener,
    config: &FrontConfig,
    slots: &mut Vec<Option<FrontSlot>>,
    rejects: &RejectPool,
) {
    for _ in 0..ACCEPT_BATCH {
        let (stream, _) = match listener.accept() {
            Ok(accepted) => accepted,
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => return,
            Err(error) => {
                // EMFILE/ENFILE leaves the listener readable. This deliberate
                // 10 ms backoff also delays every live reader (this is the one
                // front thread), so it must stay short; the warn shares the
                // process-wide line lock with the handoff trace.
                serve_err!("[  warn  ] accept: {error}");
                std::thread::sleep(Duration::from_millis(10));
                return;
            }
        };
        if stream.set_nonblocking(true).is_err() {
            continue;
        }
        let Some(permit) = config.limit.try_acquire() else {
            rejects.connection(stream);
            continue;
        };
        let _ = stream.set_write_timeout(Some(STREAM_WRITE_TIMEOUT));
        CONNECTIONS_ACTIVE.fetch_add(1, Ordering::AcqRel);
        slots.push(Some(FrontSlot {
            stream: Some(stream),
            reader: RequestReader::new(),
            deadline: Instant::now() + config.read_timeout,
            malformed: Arc::clone(&config.malformed_reads),
            wave: None,
            wave_checked: false,
            _permit: permit,
        }));
    }
}

/// The worker-side write for an accept refusal: exactly one structured 429 and
/// no read of the body.
fn write_connection_429(stream: &mut TcpStream) {
    let body = WireProtocol::Chat
        .failure(
            429,
            "connection_limit",
            "the HTTP front is full; retry after the in-flight requests finish",
        )
        .to_string();
    let response = format!(
        "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 1\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
    let _ = stream.shutdown(std::net::Shutdown::Both);
}

/// Attribute an accept refusal to its wave before the socket is closed. Only
/// the request header block is inspected; the body is not parsed and the
/// connection closes after the 429. A connection that sends no
/// header bytes within the bound is simply refused without a wave observation.
fn read_refused_wave_tag(stream: &mut TcpStream) -> Option<super::WaveTag> {
    let _ = stream.set_read_timeout(Some(REJECT_TAG_TIMEOUT));
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let deadline = Instant::now() + REJECT_TAG_TIMEOUT;
    while buf.len() < REJECT_TAG_LIMIT {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if buf.windows(4).any(|window| window == b"\r\n\r\n") {
                    break;
                }
            }
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::WouldBlock
                        | std::io::ErrorKind::TimedOut
                        | std::io::ErrorKind::Interrupted
                ) =>
            {
                break;
            }
            Err(_) => break,
        }
        if Instant::now() >= deadline {
            break;
        }
    }
    super::WaveTag::parse_bytes(&buf)
}

/// Best-effort attribution on a socket the reject pool could not queue. The
/// socket is normally nonblocking from acceptance; set it again so a caller
/// that built the pool outside the accept loop cannot park the poll front on
/// a read. Only bytes already available are taken.
fn observe_refused_now(stream: &mut TcpStream, delivery: &super::WaveDelivery) {
    if stream.set_nonblocking(true).is_err() {
        return;
    }
    let mut buf = [0u8; 4096];
    if let Ok(n) = stream.read(&mut buf) {
        if n > 0 {
            if let Some(tag) = super::WaveTag::parse_bytes(&buf[..n]) {
                delivery.lost(tag);
            }
        }
    }
}

/// A completed request is handed off at the same point the old reader used:
/// restore blocking writes, reserve the total-pending permit, stamp
/// `enqueued_at`, trace, `try_send`. Returns whether dispatch accepted the job.
/// A watched connection is registered before the send so the dispatch side can
/// recognise the fd; a rejected job unwatches it again.
fn hand_off(
    stream: TcpStream,
    request: HttpRequest,
    config: &FrontConfig,
    jobs: &std::sync::mpsc::SyncSender<Job>,
    epoch: Instant,
    rejects: &RejectPool,
    watched: Option<std::sync::mpsc::SyncSender<bool>>,
) -> bool {
    // Count the lane in the same critical section as the handoff: when the
    // count reaches the announced lane set, an accepted lane is already in
    // the reader channel, and a dispatch loop that takes the completed wave
    // cannot forget it between the send and the observation.
    let tag = super::WaveTag::parse(&request.3);
    match tag {
        Some(tag) => config.wave_delivery.handoff(tag, || {
            hand_off_inner(
                stream,
                request,
                Some(tag),
                config,
                jobs,
                epoch,
                rejects,
                watched,
            )
        }),
        None => hand_off_inner(stream, request, None, config, jobs, epoch, rejects, watched),
    }
}

fn hand_off_inner(
    mut stream: TcpStream,
    request: HttpRequest,
    tag: Option<super::WaveTag>,
    config: &FrontConfig,
    jobs: &std::sync::mpsc::SyncSender<Job>,
    epoch: Instant,
    rejects: &RejectPool,
    watched: Option<std::sync::mpsc::SyncSender<bool>>,
) -> bool {
    if stream.set_nonblocking(false).is_err() {
        // The socket can no longer be written; dropping it is the only safe
        // action. No dispatch path has seen this fd.
        return false;
    }
    let _ = stream.set_write_timeout(Some(STREAM_WRITE_TIMEOUT));
    let fd = stream.as_raw_fd();
    let protocol = WireProtocol::from_path(request.1.split('?').next().unwrap_or(&request.1));
    let Some(permit) = PendingPermit::acquire(config.pending, config.pending_limit) else {
        rejects.queue_full(stream, protocol);
        return false;
    };
    if let Some(done) = watched {
        watch_connection(fd, done);
    }
    let enqueued_at = Instant::now();
    crate::serve_log::trace_batch_enqueue(enqueued_at.duration_since(epoch).as_micros());
    // The gate orders this send against the dispatch loop's drain: `request`
    // sets the flag under the same mutex, so the job is either queued before
    // `drain_shutdown` takes its snapshot or refused here with the typed 503.
    // Never write to the socket while holding the gate.
    let gate = crate::serve::shutdown::handoff_gate();
    if crate::serve::shutdown::requested() {
        drop(gate);
        abandon_connection(fd);
        drop(permit);
        // Write on this socket before returning, not through the reject pool:
        // the dispatch loop is exiting, and a queued rejection could lose the
        // race with process exit. The write bound is already set above. The
        // request's header block is already read, so the refusal carries the
        // same browser grant dispatch would have written.
        refuse_stopped_handoff(&mut stream, &request, config);
        return false;
    }
    let sent = jobs.try_send(Job {
        stream,
        request: Some(request),
        enqueued_at,
        wave: tag,
        wave_checked: true,
        permit: Some(permit),
    });
    drop(gate);
    match sent {
        Ok(()) => true,
        Err(std::sync::mpsc::TrySendError::Full(mut job)) => {
            abandon_connection(fd);
            drop(job.permit.take());
            rejects.queue_full(job.stream, protocol);
            false
        }
        Err(std::sync::mpsc::TrySendError::Disconnected(_job)) => {
            // The dispatch loop is gone; the job and its permit drop here and
            // the shutdown returns every slot. A stopped server cannot answer
            // this lane: `request` set the flag before the receiver could drop.
            abandon_connection(fd);
            false
        }
    }
}

/// Write the one framed `503 server_shutdown` on a completed request that
/// cannot be handed to a stopping dispatch loop.
///
/// This is synchronous, unlike the reject pool: the dispatch loop is leaving,
/// so the write must be on the socket before the front returns. The caller has
/// already set the socket's write timeout.
///
/// `cors` is the grant matched from the request's own `Origin` (empty when no
/// origin matched). The request's header block is already read at this point,
/// so the refusal carries the same grant dispatch would have written.
fn write_shutdown(stream: &mut TcpStream, protocol: WireProtocol, cors: &str) {
    let response = shutdown_response(protocol, cors);
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
}

/// The one framed `503 server_shutdown` a front writes when it can no longer
/// hand a completed request to dispatch. The body follows the request's own
/// protocol envelope, exactly like the dispatch path's typed refusal.
fn shutdown_response(protocol: WireProtocol, cors: &str) -> String {
    let body = protocol
        .failure(
            503,
            crate::serve::shutdown::CODE,
            crate::serve::shutdown::MESSAGE,
        )
        .to_string();
    format!(
        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n{cors}\r\n{body}",
        body.len()
    )
}

/// Answer a completed request whose handoff met a stop, on its own socket.
///
/// Both handoff seams call this, and it derives everything from the request:
/// the protocol envelope from the path and the grant from the header block the
/// front already read. A seam therefore cannot pass a different origin than the
/// one the client sent, which is what a test of `write_shutdown` alone would
/// not pin.
fn refuse_stopped_handoff(stream: &mut TcpStream, request: &HttpRequest, config: &FrontConfig) {
    let protocol = WireProtocol::from_path(request.1.split('?').next().unwrap_or(&request.1));
    let cors = config.cors_block(&request.3);
    write_shutdown(stream, protocol, &cors);
}

/// Read the rest of a pipelined connection, one request at a time.
///
/// The first request was already handed to dispatch. This thread owns the
/// reading half (a `dup` of the same socket) and waits for each response before
/// handing off the next request, so replies stay in request order. Bytes that
/// arrived with the first request are parsed first; only then does the thread
/// touch the socket, with the front's read deadline as the idle bound.
fn continue_pipelined(
    mut read_side: TcpStream,
    mut reader: RequestReader,
    jobs: std::sync::mpsc::SyncSender<Job>,
    config: FrontConfig,
    epoch: Instant,
    mut done: std::sync::mpsc::Receiver<bool>,
) {
    let _ = read_side.set_nonblocking(false);
    let _ = read_side.set_read_timeout(Some(config.read_timeout));
    let mut chunk = [0u8; READ_CHUNK];
    loop {
        match done.recv() {
            Ok(true) => {}
            // The handler closed the response (a stream, a client that left, or
            // an error that cannot share a connection). Any request already
            // buffered here is dropped before handoff.
            _ => {
                if let Some(tag) = reader.wave_tag() {
                    config.wave_delivery.lost(tag);
                }
                return;
            }
        }
        let request = loop {
            match reader.next_buffered() {
                Ok(Some(request)) => break Some(request),
                Ok(None) => {}
                Err(error) => {
                    if let Some(tag) = reader.wave_tag() {
                        config.wave_delivery.lost(tag);
                    }
                    super::reject_malformed(&mut read_side, &error, &config.malformed_reads);
                    return;
                }
            }
            match read_side.read(&mut chunk) {
                Ok(0) => {
                    if let Some(tag) = reader.wave_tag() {
                        config.wave_delivery.lost(tag);
                    }
                    return;
                }
                Ok(n) => match reader.feed(&chunk[..n]) {
                    Ok(Progress::Complete(request)) => break request,
                    Ok(Progress::NeedMore) => {}
                    Err(error) => {
                        if let Some(tag) = reader.wave_tag() {
                            config.wave_delivery.lost(tag);
                        }
                        super::reject_malformed(&mut read_side, &error, &config.malformed_reads);
                        return;
                    }
                },
                Err(error)
                    if matches!(
                        error.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    if let Some(tag) = reader.wave_tag() {
                        config.wave_delivery.lost(tag);
                    }
                    return;
                }
                Err(_) => {
                    if let Some(tag) = reader.wave_tag() {
                        config.wave_delivery.lost(tag);
                    }
                    return;
                }
            }
        };
        let Some(request) = request else {
            return;
        };
        let Ok(stream) = read_side.try_clone() else {
            if let Some(tag) = super::WaveTag::parse(&request.3) {
                config.wave_delivery.lost(tag);
            }
            return;
        };
        let (next_tx, next_rx) = std::sync::mpsc::sync_channel(1);
        if !hand_off_pipelined(stream, request, &config, &jobs, epoch, next_tx) {
            return;
        }
        done = next_rx;
    }
}

/// Hand off one request from a pipelined connection. There is no reject pool
/// here: when the queue is full the connection closes after the responses
/// already written, which is a compliant end for a keep-alive connection.
fn hand_off_pipelined(
    stream: TcpStream,
    request: HttpRequest,
    config: &FrontConfig,
    jobs: &std::sync::mpsc::SyncSender<Job>,
    epoch: Instant,
    done: std::sync::mpsc::SyncSender<bool>,
) -> bool {
    let tag = super::WaveTag::parse(&request.3);
    match tag {
        Some(tag) => config.wave_delivery.handoff(tag, || {
            hand_off_pipelined_inner(stream, request, Some(tag), config, jobs, epoch, done)
        }),
        None => hand_off_pipelined_inner(stream, request, None, config, jobs, epoch, done),
    }
}

fn hand_off_pipelined_inner(
    mut stream: TcpStream,
    request: HttpRequest,
    tag: Option<super::WaveTag>,
    config: &FrontConfig,
    jobs: &std::sync::mpsc::SyncSender<Job>,
    epoch: Instant,
    done: std::sync::mpsc::SyncSender<bool>,
) -> bool {
    if stream.set_nonblocking(false).is_err() {
        return false;
    }
    let _ = stream.set_write_timeout(Some(STREAM_WRITE_TIMEOUT));
    let fd = stream.as_raw_fd();
    let Some(permit) = PendingPermit::acquire(config.pending, config.pending_limit) else {
        return false;
    };
    watch_connection(fd, done);
    let enqueued_at = Instant::now();
    crate::serve_log::trace_batch_enqueue(enqueued_at.duration_since(epoch).as_micros());
    let gate = crate::serve::shutdown::handoff_gate();
    if crate::serve::shutdown::requested() {
        drop(gate);
        abandon_connection(fd);
        drop(permit);
        // A pipelined connection has no reject pool: write the one typed
        // refusal here, after releasing the gate. The request's headers are
        // already read, so the refusal also carries its browser grant.
        refuse_stopped_handoff(&mut stream, &request, config);
        return false;
    }
    let sent = jobs.try_send(Job {
        stream,
        request: Some(request),
        enqueued_at,
        wave: tag,
        wave_checked: true,
        permit: Some(permit),
    });
    drop(gate);
    match sent {
        Ok(()) => true,
        Err(std::sync::mpsc::TrySendError::Full(mut job)) => {
            abandon_connection(fd);
            drop(job.permit.take());
            false
        }
        Err(std::sync::mpsc::TrySendError::Disconnected(_job)) => {
            abandon_connection(fd);
            false
        }
    }
}

fn poll_timeout(slots: &[Option<FrontSlot>], now: Instant) -> libc::c_int {
    let Some(deadline) = slots.iter().flatten().map(|slot| slot.deadline).min() else {
        return -1;
    };
    let remaining = deadline.saturating_duration_since(now);
    let millis = remaining.as_micros().div_ceil(1000);
    millis.min(i32::MAX as u128) as libc::c_int
}

/// Rotate the processing start so slot 0 cannot win every poll turn.
fn rotated_order(len: usize, rotation: usize) -> impl Iterator<Item = usize> {
    let start = rotation % len.max(1);
    (0..len).map(move |offset| (start + offset) % len.max(1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::Receiver;

    fn spawn_front(
        limit: Arc<Limit>,
        timeout: Duration,
        max_queue: usize,
        capacity: usize,
    ) -> (
        std::net::SocketAddr,
        Receiver<Job>,
        &'static AtomicUsize,
        Arc<AtomicU64>,
    ) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let addr = listener.local_addr().expect("addr");
        let (tx, rx) = std::sync::mpsc::sync_channel(capacity);
        let pending: &'static AtomicUsize = Box::leak(Box::new(AtomicUsize::new(0)));
        let malformed = Arc::new(AtomicU64::new(0));
        let config = FrontConfig {
            lane_witness: Default::default(),
            limit,
            read_timeout: timeout,
            pending_limit: max_queue,
            pending,
            malformed_reads: Arc::clone(&malformed),
            wave_delivery: Arc::new(super::super::WaveDelivery::default()),
            context_dead: Arc::new(AtomicBool::new(false)),
            graphs_ready: Arc::new(crate::serve::GraphSeedStatus::complete()),
            metrics_snapshot: Arc::new(MetricsSnapshot::default()),
            cors_origins: Vec::new(),
        };
        std::thread::spawn(move || {
            run_front(listener, tx, config, Instant::now()).expect("front runs");
        });
        (addr, rx, pending, malformed)
    }

    fn connect(addr: std::net::SocketAddr) -> TcpStream {
        let stream = TcpStream::connect(addr).expect("connect");
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("read timeout");
        stream
    }

    fn socket_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let addr = listener.local_addr().expect("addr");
        let client = TcpStream::connect(addr).expect("connect");
        let (server, _) = listener.accept().expect("accept");
        (server, client)
    }

    fn request(body: &str) -> String {
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
    }

    fn recv_job(rx: &Receiver<Job>) -> Job {
        rx.recv_timeout(Duration::from_secs(3)).expect("job")
    }

    fn body_of(job: &Job) -> String {
        String::from_utf8_lossy(&job.request.as_ref().expect("request").2).into_owned()
    }

    fn wait_until(mut condition: impl FnMut() -> bool) {
        for _ in 0..200 {
            if condition() {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("condition did not become true");
    }

    /// The poll front is the rank's only witness that a wave lane was handled:
    /// it sets the job's tag and bumps the per-wave delivery count after the
    /// handoff attempt. A wave is complete at the announced lane count, so the
    /// dispatch loop can tell a lane still being written from one refused at
    /// the front.
    #[test]
    fn a_wave_lane_is_counted_after_its_handoff_and_keeps_its_tag() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let addr = listener.local_addr().expect("addr");
        let (tx, rx) = std::sync::mpsc::sync_channel(2);
        // A function-local static keeps the `&'static` contract of
        // `FrontConfig::pending` without leaking an allocation per test.
        static WAVE_FRONT_PENDING: AtomicUsize = AtomicUsize::new(0);
        let delivery = Arc::new(super::super::WaveDelivery::default());
        let config = FrontConfig {
            lane_witness: Default::default(),
            limit: Arc::new(Limit::bounded(8).expect("limit")),
            read_timeout: Duration::from_secs(5),
            pending_limit: 8,
            pending: &WAVE_FRONT_PENDING,
            malformed_reads: Arc::new(AtomicU64::new(0)),
            wave_delivery: Arc::clone(&delivery),
            context_dead: Arc::new(AtomicBool::new(false)),
            graphs_ready: Arc::new(crate::serve::GraphSeedStatus::complete()),
            metrics_snapshot: Arc::new(MetricsSnapshot::default()),
            cors_origins: Vec::new(),
        };
        std::thread::spawn(move || {
            run_front(listener, tx, config, Instant::now()).expect("front runs");
        });
        let wave_lane = |lane: usize| {
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
                 Content-Type: application/json\r\n\
                 X-Ember-Wave-Id: 11\r\nX-Ember-Wave-Lane: {lane}\r\n\
                 X-Ember-Wave-Lanes: 2\r\nContent-Length: 2\r\n\r\n{{}}"
            )
        };
        let mut lane_one = connect(addr);
        lane_one.write_all(wave_lane(1).as_bytes()).expect("lane 1");
        let one = recv_job(&rx);
        assert_eq!(
            one.wave,
            Some(super::super::WaveTag {
                id: 11,
                lane: 1,
                lanes: 2
            }),
            "the front parses the wave tag once at handoff"
        );
        assert!(
            !delivery.is_complete(11),
            "one of two lanes is not a complete wave"
        );
        let mut lane_zero = connect(addr);
        lane_zero
            .write_all(wave_lane(0).as_bytes())
            .expect("lane 0");
        let zero = recv_job(&rx);
        assert_eq!(zero.wave.expect("tagged").lane, 0);
        // The front counts a lane after the job is in the reader channel by
        // design (a completed wave must never precede its job), so the count
        // can trail `recv_job` by a scheduling step under parallel test load.
        let deadline = Instant::now() + Duration::from_secs(5);
        while !delivery.is_complete(11) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            delivery.is_complete(11),
            "the second handled lane completes the announced set"
        );
        drop(lane_one);
        drop(lane_zero);
    }

    /// A lane whose body is still arriving is announced from its header block,
    /// and every byte read counts as progress. This is what lets the dispatch
    /// loop bound a wave whose first body never completes; waiting for the
    /// handoff (which needs the whole body) would leave it with no witness.
    #[test]
    fn a_partial_tagged_body_announces_its_wave_before_the_handoff() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let addr = listener.local_addr().expect("addr");
        let (tx, rx) = std::sync::mpsc::sync_channel(4);
        static PARTIAL_FRONT_PENDING: AtomicUsize = AtomicUsize::new(0);
        let delivery = Arc::new(super::super::WaveDelivery::default());
        let config = FrontConfig {
            lane_witness: Default::default(),
            limit: Arc::new(Limit::bounded(8).expect("limit")),
            read_timeout: Duration::from_secs(5),
            pending_limit: 4,
            pending: &PARTIAL_FRONT_PENDING,
            malformed_reads: Arc::new(AtomicU64::new(0)),
            wave_delivery: Arc::clone(&delivery),
            context_dead: Arc::new(AtomicBool::new(false)),
            graphs_ready: Arc::new(crate::serve::GraphSeedStatus::complete()),
            metrics_snapshot: Arc::new(MetricsSnapshot::default()),
            cors_origins: Vec::new(),
        };
        std::thread::spawn(move || {
            run_front(listener, tx, config, Instant::now()).expect("front runs");
        });
        let tag = super::super::WaveTag {
            id: 21,
            lane: 0,
            lanes: 2,
        };
        let mut lane = connect(addr);
        lane.write_all(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
              X-Ember-Wave-Id: 21\r\nX-Ember-Wave-Lane: 0\r\n\
              X-Ember-Wave-Lanes: 2\r\nContent-Length: 4096\r\n\r\n",
        )
        .expect("header block");
        lane.write_all(&[b'x'; 1024]).expect("partial body");
        wait_until(|| delivery.announced(21) == Some((2, 0)));
        wait_until(|| delivery.activity(21).is_some_and(|bytes| bytes >= 1024));
        assert!(
            rx.try_recv().is_err(),
            "the body is incomplete, so no job may be handed off yet"
        );
        assert!(!delivery.is_complete(21));
        // Finishing the body hands the lane off and completes the announced
        // set (the second lane is counted by the test, as the front would).
        lane.write_all(&[b'x'; 4096 - 1024]).expect("rest of body");
        let job = recv_job(&rx);
        assert_eq!(job.wave, Some(tag));
        delivery.lost(super::super::WaveTag { lane: 1, ..tag });
        wait_until(|| delivery.is_complete(21));
    }

    /// A comparable old/new parse result. Errors keep the message and the typed
    /// malformed fields, so a changed refusal is a differential mismatch too.
    #[derive(Debug, PartialEq, Eq)]
    enum DiffOutcome {
        Request(Option<HttpRequest>),
        Error {
            message: String,
            malformed: Option<(String, bool)>,
        },
    }

    fn progress_outcome(result: anyhow::Result<Progress>) -> DiffOutcome {
        match result {
            Ok(Progress::Complete(request)) => DiffOutcome::Request(request),
            Ok(Progress::NeedMore) => DiffOutcome::Error {
                message: "reader made no progress at EOF".into(),
                malformed: None,
            },
            Err(error) => classify(Err(error)),
        }
    }

    fn classify(result: anyhow::Result<Option<HttpRequest>>) -> DiffOutcome {
        match result {
            Ok(request) => DiffOutcome::Request(request),
            Err(error) => DiffOutcome::Error {
                message: error.to_string(),
                malformed: error
                    .downcast_ref::<MalformedRead>()
                    .map(|malformed| (malformed.path.clone(), malformed.too_large)),
            },
        }
    }

    /// Chunk boundaries for one differential run: every 4096 bytes (the old
    /// reader's buffer size) plus the requested split. Both sides therefore see
    /// the same byte stream, and the old header-limit check is exercised with the
    /// same chunking it had in production.
    fn chunk_sizes(len: usize, split: usize) -> Vec<usize> {
        let mut bounds = vec![0usize, len.min(split), len];
        let mut at = 4096;
        while at < len {
            bounds.push(at);
            at += 4096;
        }
        bounds.sort_unstable();
        bounds.dedup();
        bounds
            .windows(2)
            .map(|window| window[1] - window[0])
            .filter(|size| *size > 0)
            .collect()
    }

    /// A `Read` that returns exactly the chunk sizes the differential asked for.
    struct SplitReader<'a> {
        data: &'a [u8],
        chunks: Vec<usize>,
        chunk: usize,
        pos: usize,
    }

    impl Read for SplitReader<'_> {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            while self.chunk < self.chunks.len() && self.chunks[self.chunk] == 0 {
                self.chunk += 1;
            }
            if self.chunk >= self.chunks.len() || self.pos >= self.data.len() {
                return Ok(0);
            }
            let n = self.chunks[self.chunk]
                .min(self.data.len() - self.pos)
                .min(out.len());
            out[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            self.chunks[self.chunk] -= n;
            Ok(n)
        }
    }

    /// The new parser fed exactly the old reader's chunk sequence, then EOF.
    fn incremental_outcome(data: &[u8], split: usize) -> DiffOutcome {
        let mut reader = RequestReader::new();
        let mut pos = 0usize;
        for size in chunk_sizes(data.len(), split) {
            let end = pos + size;
            match reader.feed(&data[pos..end]) {
                Ok(Progress::Complete(request)) => return DiffOutcome::Request(request),
                Ok(Progress::NeedMore) => {}
                Err(error) => return classify(Err(error)),
            }
            pos = end;
        }
        progress_outcome(reader.finish())
    }

    type Oracle = fn(&mut dyn Read) -> anyhow::Result<Option<HttpRequest>>;

    fn legacy_oracle(reader: &mut dyn Read) -> anyhow::Result<Option<HttpRequest>> {
        let mut reader = reader;
        old_read_http(&mut reader)
    }

    /// The old algorithm with a deliberately injected one-byte-short body
    /// truncation. Used only to prove the differential reports mismatches; it is
    /// never a production path or the oracle for the passing test.
    fn mutant_legacy_oracle(reader: &mut dyn Read) -> anyhow::Result<Option<HttpRequest>> {
        let mut result = legacy_oracle(reader)?;
        if let Some(request) = result.as_mut() {
            request.2.pop();
        }
        Ok(result)
    }

    fn legacy_outcome(data: &[u8], split: usize, oracle: Oracle) -> DiffOutcome {
        let mut reader = SplitReader {
            data,
            chunks: chunk_sizes(data.len(), split),
            chunk: 0,
            pos: 0,
        };
        classify(oracle(&mut reader))
    }

    fn compare_outcomes(
        case: &str,
        split: usize,
        legacy: DiffOutcome,
        incremental: DiffOutcome,
    ) -> Option<String> {
        (legacy != incremental).then(|| {
            format!("{case} at split {split}: legacy {legacy:?} != incremental {incremental:?}")
        })
    }

    fn compare_case(case: &str, data: &[u8], split: usize, oracle: Oracle) -> Option<String> {
        compare_outcomes(
            case,
            split,
            legacy_outcome(data, split, oracle),
            incremental_outcome(data, split),
        )
    }

    fn all_splits(case: &str, data: &[u8], oracle: Oracle) -> Vec<String> {
        (0..=data.len())
            .filter_map(|split| compare_case(case, data, split, oracle))
            .collect()
    }

    fn selected_splits(case: &str, data: &[u8], splits: &[usize], oracle: Oracle) -> Vec<String> {
        splits
            .iter()
            .filter_map(|split| compare_case(case, data, *split, oracle))
            .collect()
    }

    fn differential_cases() -> Vec<(&'static str, Vec<u8>)> {
        let body = r#"{"messages":[{"role":"user","content":"hello"}]}"#;
        let mut cases: Vec<(&'static str, Vec<u8>)> = vec![
            ("simple_get", b"GET / HTTP/1.1\r\nHost: x\r\n\r\n".to_vec()),
            ("simple_post", request(body).into_bytes()),
            (
                "content_length_zero",
                b"POST /x HTTP/1.1\r\nContent-Length: 0\r\n\r\n".to_vec(),
            ),
            (
                "last_content_length_wins",
                b"POST /x HTTP/1.1\r\nContent-Length: 3\r\ncontent-length: 2\r\n\r\nabc".to_vec(),
            ),
            (
                "garbage_content_length_zero",
                b"POST /x HTTP/1.1\r\nContent-Length: 3\r\ncontent-length: nope\r\n\r\nabc"
                    .to_vec(),
            ),
            (
                "negative_content_length_zero",
                b"POST /x HTTP/1.1\r\nContent-Length: -1\r\n\r\nabc".to_vec(),
            ),
            (
                "overflow_content_length_zero",
                b"POST /x HTTP/1.1\r\nContent-Length: 999999999999999999999999999999\r\n\r\nabc"
                    .to_vec(),
            ),
            (
                "lowercase_header",
                b"POST /x HTTP/1.1\r\ncontent-length: 3\r\n\r\nabc".to_vec(),
            ),
            (
                "header_without_colon",
                b"POST /x HTTP/1.1\r\nNonsense\r\nContent-Length: 1\r\n\r\nabc".to_vec(),
            ),
            (
                "extra_request_line_spaces",
                b"POST   /x   HTTP/1.1\r\nContent-Length: 1\r\n\r\nabc".to_vec(),
            ),
            ("missing_path", b"GET\r\n\r\n".to_vec()),
            (
                "query_path",
                b"GET /v1/models?x=1 HTTP/1.1\r\n\r\n".to_vec(),
            ),
            (
                "eof_mid_body",
                b"POST /x HTTP/1.1\r\nContent-Length: 10\r\n\r\nabc".to_vec(),
            ),
            (
                "exact_body",
                b"POST /x HTTP/1.1\r\nContent-Length: 3\r\n\r\nabc".to_vec(),
            ),
            (
                "pipelined_surplus",
                b"POST /x HTTP/1.1\r\nContent-Length: 3\r\n\r\nabcEXTRA".to_vec(),
            ),
            (
                "body_with_crlf",
                b"POST /x HTTP/1.1\r\nContent-Length: 4\r\n\r\na\r\nb".to_vec(),
            ),
            ("clean_close", Vec::new()),
            ("partial_headers", b"PARTIAL".to_vec()),
            (
                "bare_lf_headers",
                b"POST /x HTTP/1.1\nContent-Length: 1\n\nabc".to_vec(),
            ),
            (
                "lossy_non_utf8_header",
                b"POST /x HTTP/1.1\r\nX: \xff\xfe\r\nContent-Length: 1\r\n\r\na".to_vec(),
            ),
            (
                "content_length_spaces",
                b"POST /x HTTP/1.1\r\nContent-Length:    1   \r\n\r\na".to_vec(),
            ),
            (
                "oversize_declared_body",
                format!(
                    "POST /x HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
                    MAX_REQUEST_BODY_BYTES + 1
                )
                .into_bytes(),
            ),
            (
                "exactly_max_declared_body_eof",
                format!(
                    "POST /x HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
                    MAX_REQUEST_BODY_BYTES
                )
                .into_bytes(),
            ),
        ];
        // 1 MiB header-limit boundaries. These are run at selected splits rather
        // than every byte because each run copies the whole buffer.
        let mut ends_at = b"GET / HTTP/1.1\r\nX: ".to_vec();
        ends_at.extend(std::iter::repeat_n(b'a', (1 << 20) - ends_at.len() - 4));
        ends_at.extend_from_slice(b"\r\n\r\n");
        debug_assert_eq!(ends_at.len(), 1 << 20);
        cases.push(("header_terminator_ends_at_limit", ends_at));
        let mut starts_at = b"GET / HTTP/1.1\r\nX: ".to_vec();
        starts_at.extend(std::iter::repeat_n(b'a', (1 << 20) - starts_at.len()));
        starts_at.extend_from_slice(b"\r\n\r\n");
        debug_assert_eq!(starts_at.len(), (1 << 20) + 4);
        cases.push(("header_terminator_starts_at_limit", starts_at));
        let mut past = b"GET / HTTP/1.1\r\nX: ".to_vec();
        past.extend(std::iter::repeat_n(b'a', (1 << 20) + 64));
        past.extend_from_slice(b"\r\n\r\n");
        cases.push(("header_terminator_past_limit", past));
        cases.push(("header_over_limit_no_terminator", vec![b'a'; (1 << 20) + 1]));
        cases.push(("header_exactly_limit_no_terminator", vec![b'a'; 1 << 20]));
        cases
    }

    /// Compare one case against the frozen oracle at every split (small cases)
    /// or at the listed boundary splits (the 1 MiB header cases).
    fn case_mismatches(case: &str, data: &[u8]) -> Vec<String> {
        if data.len() <= 512 {
            return all_splits(case, data, legacy_oracle);
        }
        // The frozen old reader rescans its whole buffer for the header
        // terminator after every 4096-byte read, so a 1 MiB case is
        // quadratic on the oracle side. Small cases cover every split;
        // the header-limit cases use only the boundary splits that can
        // change a decision. One past-limit case exercises a split inside
        // and after the terminator; the others need only a full read.
        let len = data.len();
        let splits: Vec<usize> = if case == "header_terminator_past_limit" {
            vec![
                1,
                HEADER_LIMIT.saturating_sub(1),
                HEADER_LIMIT,
                HEADER_LIMIT.saturating_add(1),
                len.saturating_sub(4),
                len.saturating_sub(1),
                len,
            ]
        } else {
            vec![len]
        };
        let mut splits = splits;
        splits.sort_unstable();
        splits.dedup();
        selected_splits(case, data, &splits, legacy_oracle)
    }

    #[test]
    fn parser_matches_frozen_legacy_oracle_for_every_split() {
        // The cases are independent and both oracle sides are pure functions
        // over the moved `Vec<u8>`; spread them over the available cores so the
        // gate's wall time is the slowest bucket, not the sum of every split.
        let cases = differential_cases();
        let workers = std::thread::available_parallelism()
            .map_or(4, std::num::NonZeroUsize::get)
            .min(cases.len())
            .max(1);
        let mut buckets: Vec<Vec<(&'static str, Vec<u8>)>> =
            (0..workers).map(|_| Vec::new()).collect();
        for (index, case) in cases.into_iter().enumerate() {
            buckets[index % workers].push(case);
        }
        let mismatches: Vec<String> = std::thread::scope(|scope| {
            let handles: Vec<_> = buckets
                .into_iter()
                .map(|bucket| {
                    scope.spawn(move || {
                        let mut found = Vec::new();
                        for (case, data) in bucket {
                            found.extend(case_mismatches(case, &data));
                        }
                        found
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|handle| handle.join().expect("differential worker"))
                .collect()
        });
        assert!(
            mismatches.is_empty(),
            "the incremental parser and the frozen legacy oracle disagree:\n{}",
            mismatches.join("\n")
        );
    }

    #[test]
    fn the_legacy_differential_reports_a_real_mismatch() {
        // The pre-fix test passed under a parser mutation because its
        // "legacy" side was the new parser. This mutant oracle is independent:
        // if the harness were still comparing the new parser with itself, this
        // assertion could not fail.
        let raw = request(r#"{"messages":[]}"#).into_bytes();
        let mismatch = compare_case("mutant", &raw, raw.len(), mutant_legacy_oracle)
            .expect("the mutant oracle must be detected as a mismatch");
        assert!(mismatch.contains("mutant"), "{mismatch}");
        assert!(mismatch.contains("legacy"), "{mismatch}");
    }

    #[test]
    fn the_differential_reports_a_mutated_new_parser() {
        // The earlier test injected exactly this one-byte-short body defect into the
        // new parser. With a genuine oracle the differential must flag it even
        // though the production `RequestReader` is not modified in this test.
        let raw = request(r#"{"messages":[]}"#).into_bytes();
        let legacy = legacy_outcome(&raw, raw.len(), legacy_oracle);
        let mut incremental = incremental_outcome(&raw, raw.len());
        let DiffOutcome::Request(Some(request)) = &mut incremental else {
            panic!("the reference request must parse: {incremental:?}");
        };
        request.2.pop();
        let mismatch = compare_outcomes("mutated_new", raw.len(), legacy, incremental)
            .expect("the mutated new parser must be detected as a mismatch");
        assert!(mismatch.contains("mutated_new"), "{mismatch}");
        assert!(mismatch.contains("incremental"), "{mismatch}");
    }

    fn chunked_request(chunks: &[&str]) -> Vec<u8> {
        let mut raw = b"POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
                      Transfer-Encoding: chunked\r\n\r\n"
            .to_vec();
        for chunk in chunks {
            raw.extend_from_slice(format!("{:x}\r\n", chunk.len()).as_bytes());
            raw.extend_from_slice(chunk.as_bytes());
            raw.extend_from_slice(b"\r\n");
        }
        raw.extend_from_slice(b"0\r\n\r\n");
        raw
    }

    /// Feed `raw` in `splits` byte pieces; return the completed request body.
    fn chunked_body_at_splits(raw: &[u8], splits: &[usize]) -> Option<(Vec<u8>, Vec<u8>)> {
        let mut reader = RequestReader::new();
        let mut pos = 0usize;
        for size in splits {
            let end = pos + size;
            match reader.feed(&raw[pos..end]).expect("chunked parse") {
                Progress::Complete(Some((_, _, body, _))) => {
                    let leftover = raw[end..].to_vec();
                    return Some((body, leftover));
                }
                Progress::Complete(None) => panic!("no request"),
                Progress::NeedMore => {}
            }
            pos = end;
        }
        match reader.finish().expect("finish") {
            Progress::Complete(Some((_, _, body, _))) => Some((body, Vec::new())),
            other => panic!("request did not complete: {other:?}"),
        }
    }

    #[test]
    fn chunked_body_decodes_in_one_read_and_at_every_byte_split() {
        let body = r#"{"messages":[{"role":"user","content":"hello"}]}"#;
        let raw = chunked_request(&[&body[..8], &body[8..24], &body[24..]]);
        assert_eq!(
            chunked_body_at_splits(&raw, &[raw.len()]),
            Some((body.as_bytes().to_vec(), Vec::new()))
        );
        for split in 0..=raw.len() {
            assert_eq!(
                chunked_body_at_splits(&raw, &[split, raw.len() - split]),
                Some((body.as_bytes().to_vec(), Vec::new())),
                "split at {split}"
            );
        }
    }

    #[test]
    fn chunked_extension_and_trailer_fields_are_skipped() {
        let raw = b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n\
                    4;name=value\r\nbody\r\n0\r\nX-Trace: 1\r\nX-More: two\r\n\r\n";
        assert_eq!(
            chunked_body_at_splits(raw, &[raw.len()]),
            Some((b"body".to_vec(), Vec::new()))
        );
        for split in 0..=raw.len() {
            assert_eq!(
                chunked_body_at_splits(raw, &[split, raw.len() - split]),
                Some((b"body".to_vec(), Vec::new())),
                "split at {split}"
            );
        }
    }

    #[test]
    fn chunked_pipelined_request_survives_the_framing() {
        let mut raw = chunked_request(&["one"]);
        let second = b"GET /v1/models HTTP/1.1\r\nHost: test\r\n\r\n";
        raw.extend_from_slice(second);
        let mut reader = RequestReader::new();
        // One byte short of the chunked terminator: the first request is not
        // complete yet, and the same buffer must yield it once the rest lands.
        let split = raw.len() - second.len() - 1;
        assert_eq!(
            reader.feed(&raw[..split]).expect("partial"),
            Progress::NeedMore
        );
        assert!(matches!(
            reader.feed(&raw[split..]).expect("complete"),
            Progress::Complete(Some(_))
        ));
        assert_eq!(
            reader.next_buffered().expect("next").expect("second").1,
            "/v1/models"
        );
    }

    #[test]
    fn invalid_chunked_framing_is_a_malformed_read() {
        for (name, raw) in [
            (
                "bad_size",
                b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n".to_vec(),
            ),
            (
                "missing_data_crlf",
                b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n1\r\naX".to_vec(),
            ),
            (
                "truncated",
                b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n1\r\na\r\n".to_vec(),
            ),
            (
                "unsupported_coding",
                b"POST /x HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n".to_vec(),
            ),
            (
                // `from_str_radix` would accept the sign; RFC 9112 and
                // hyper accept HEXDIG only.
                "signed_size",
                b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n+4\r\nbody\r\n0\r\n\r\n"
                    .to_vec(),
            ),
            (
                // Hyper rejects chunked framing on HTTP/1.0 (role.rs:271-274).
                "http_1_0_chunked",
                b"POST /x HTTP/1.0\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n".to_vec(),
            ),
        ] {
            let mut reader = RequestReader::new();
            let result = reader.feed(&raw).and_then(|progress| {
                if matches!(progress, Progress::NeedMore) {
                    reader.finish()
                } else {
                    Ok(progress)
                }
            });
            assert!(result.is_err(), "{name} must be malformed: {result:?}");
        }
    }

    #[test]
    fn an_oversized_chunked_body_is_refused_before_it_is_decoded() {
        let raw = format!(
            "POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n",
            MAX_REQUEST_BODY_BYTES + 1
        )
        .into_bytes();
        let mut reader = RequestReader::new();
        let error = reader.feed(&raw).expect_err("oversized chunk");
        let malformed = error
            .downcast_ref::<MalformedRead>()
            .expect("a typed malformed read");
        assert!(malformed.too_large, "{error:#}");
    }

    #[test]
    fn chunked_size_line_dribble_is_linear() {
        let header = b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n";
        let mut reader = RequestReader::new();
        assert_eq!(reader.feed(header).expect("header"), Progress::NeedMore);
        let line = [b'a'; 120];
        for (index, byte) in line.iter().enumerate() {
            assert_eq!(
                reader.feed(&[*byte]).expect("dribble"),
                Progress::NeedMore,
                "byte {index} must not complete the size line"
            );
        }
        let scanned = reader.chunked.as_ref().expect("chunked").scanned_bytes;
        assert!(
            scanned <= line.len() + 4,
            "the size-line scan must not rescan the line: {scanned} bytes for {}",
            line.len()
        );
    }

    #[test]
    fn chunked_size_line_over_the_bound_is_a_typed_400() {
        let header = b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n";
        for (name, terminated) in [("unterminated", false), ("terminated", true)] {
            let mut raw = header.to_vec();
            raw.extend(std::iter::repeat_n(b'a', MAX_CHUNK_SIZE_LINE + 1));
            if terminated {
                raw.extend_from_slice(b"\r\n");
            }
            let mut reader = RequestReader::new();
            let error = reader.feed(&raw).expect_err(name);
            let malformed = error.downcast_ref::<MalformedRead>().expect("typed");
            assert!(!malformed.too_large, "{name}: {error:#}");
            assert!(!malformed.too_many_headers, "{name}: {error:#}");
            assert!(
                malformed.detail.contains("chunk size line"),
                "{name}: {}",
                malformed.detail
            );
        }
    }

    #[test]
    fn chunked_trailer_line_over_the_bound_is_a_typed_431() {
        let mut raw = b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n".to_vec();
        raw.extend_from_slice(b"X-Long: ");
        raw.extend(std::iter::repeat_n(b'a', MAX_TRAILER_LINE));
        raw.extend_from_slice(b"\r\n\r\n");
        let mut reader = RequestReader::new();
        let error = reader.feed(&raw).expect_err("overlong trailer line");
        let malformed = error.downcast_ref::<MalformedRead>().expect("typed");
        assert!(malformed.too_many_headers, "{error:#}");
        assert!(!malformed.too_large, "{error:#}");
        assert!(
            malformed.detail.contains("trailer line"),
            "{}",
            malformed.detail
        );
    }

    #[test]
    fn chunked_trailer_total_over_the_bound_is_a_typed_431() {
        let mut raw = b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n".to_vec();
        for index in 0..9 {
            let prefix = format!("X-{index}: ");
            let mut line = prefix.into_bytes();
            line.resize(8 * 1000, b'a');
            raw.extend_from_slice(&line);
            raw.extend_from_slice(b"\r\n");
        }
        raw.extend_from_slice(b"\r\n");
        let mut reader = RequestReader::new();
        let error = reader.feed(&raw).expect_err("oversized trailer block");
        let malformed = error.downcast_ref::<MalformedRead>().expect("typed");
        assert!(malformed.too_many_headers, "{error:#}");
        assert!(!malformed.too_large, "{error:#}");
        assert!(
            malformed.detail.contains("trailer block"),
            "{}",
            malformed.detail
        );

        // A trailer under both bounds still completes.
        let legal = b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n\
                      4\r\nbody\r\n0\r\nX-Trace: 1\r\n\r\n";
        assert_eq!(
            chunked_body_at_splits(legal, &[legal.len()]),
            Some((b"body".to_vec(), Vec::new()))
        );
    }

    /// A CRLF split across two reads must not count the trailing `\r` against
    /// the line bounds: a line of exactly the maximum stays legal however the
    /// socket happens to deliver it.
    #[test]
    fn chunked_max_size_line_split_at_cr_is_accepted() {
        // `1;` + a 126-byte extension is exactly `MAX_CHUNK_SIZE_LINE` bytes and
        // declares a one-byte chunk.
        let mut size_line = b"1;".to_vec();
        size_line.extend(std::iter::repeat_n(b'a', MAX_CHUNK_SIZE_LINE - 2));
        assert_eq!(size_line.len(), MAX_CHUNK_SIZE_LINE);
        let header = b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n";
        let mut whole = header.to_vec();
        whole.extend_from_slice(&size_line);
        whole.extend_from_slice(b"\r\na\r\n0\r\n\r\n");
        assert_eq!(
            chunked_body_at_splits(&whole, &[whole.len()]),
            Some((b"a".to_vec(), Vec::new()))
        );

        // Same bytes, but the size line's CR and LF arrive in two reads.
        let line_end = header.len() + size_line.len();
        let mut reader = RequestReader::new();
        assert_eq!(
            reader
                .feed(&whole[..line_end + 1])
                .expect("header and line"),
            Progress::NeedMore,
            "the trailing `\\r` of a legal size line must not trip the bound"
        );
        let Progress::Complete(Some((_, _, body, _))) =
            reader.feed(&whole[line_end + 1..]).expect("rest")
        else {
            panic!("the split-at-CR feed must complete the request");
        };
        assert_eq!(body, b"a");
    }

    #[test]
    fn chunked_max_trailer_line_split_at_cr_is_accepted() {
        let mut trailer_line = b"X-".to_vec();
        trailer_line.extend(std::iter::repeat_n(b'a', MAX_TRAILER_LINE - 2));
        assert_eq!(trailer_line.len(), MAX_TRAILER_LINE);
        let header = b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n";
        let mut whole = header.to_vec();
        whole.extend_from_slice(&trailer_line);
        whole.extend_from_slice(b"\r\n\r\n");
        assert_eq!(
            chunked_body_at_splits(&whole, &[whole.len()]),
            Some((Vec::new(), Vec::new()))
        );

        // Same bytes, but the trailer line's CR and LF arrive in two reads.
        let line_end = header.len() + trailer_line.len();
        let mut reader = RequestReader::new();
        assert_eq!(
            reader
                .feed(&whole[..line_end + 1])
                .expect("header and line"),
            Progress::NeedMore,
            "the trailing `\\r` of a legal trailer line must not trip the bound"
        );
        let Progress::Complete(Some((_, _, body, _))) =
            reader.feed(&whole[line_end + 1..]).expect("rest")
        else {
            panic!("the split-at-CR feed must complete the request");
        };
        assert!(body.is_empty());
    }

    #[test]
    fn chunked_over_bound_lines_split_at_cr_stay_typed_errors() {
        let header = b"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n";

        // One byte over the size-line bound, with the CR already in the buffer.
        let mut raw = header.to_vec();
        raw.extend(std::iter::repeat_n(b'a', MAX_CHUNK_SIZE_LINE + 1));
        raw.push(b'\r');
        let mut reader = RequestReader::new();
        let error = reader.feed(&raw).expect_err("overlong split size line");
        let malformed = error.downcast_ref::<MalformedRead>().expect("typed");
        assert!(!malformed.too_large, "{error:#}");
        assert!(!malformed.too_many_headers, "{error:#}");
        assert!(
            malformed.detail.contains("chunk size line"),
            "{}",
            malformed.detail
        );

        // One byte over the trailer-line bound, with the CR already in the buffer.
        let mut raw = header.to_vec();
        raw.extend_from_slice(b"0\r\n");
        raw.extend_from_slice(b"X-");
        raw.extend(std::iter::repeat_n(b'a', MAX_TRAILER_LINE - 1));
        raw.push(b'\r');
        let mut reader = RequestReader::new();
        let error = reader.feed(&raw).expect_err("overlong split trailer line");
        let malformed = error.downcast_ref::<MalformedRead>().expect("typed");
        assert!(!malformed.too_large, "{error:#}");
        assert!(malformed.too_many_headers, "{error:#}");
        assert!(
            malformed.detail.contains("trailer line"),
            "{}",
            malformed.detail
        );
    }

    #[test]
    fn malformed_status_prefers_431_then_413_then_400() {
        use super::super::malformed_status;
        let header = MalformedRead {
            path: "/x".to_string(),
            detail: "chunked trailer line too large".to_string(),
            too_large: false,
            too_many_headers: true,
        };
        assert_eq!(
            malformed_status(Some(&header), &header.detail),
            (
                "431 Request Header Fields Too Large",
                431,
                "request_headers_too_large"
            )
        );
        let body = MalformedRead {
            path: "/x".to_string(),
            detail: "request body of 33554433 bytes is too large".to_string(),
            too_large: true,
            too_many_headers: false,
        };
        assert_eq!(
            malformed_status(Some(&body), &body.detail),
            ("413 Payload Too Large", 413, "request_too_large")
        );
        assert_eq!(
            malformed_status(None, "request body too large"),
            ("413 Payload Too Large", 413, "request_too_large")
        );
        assert_eq!(
            malformed_status(None, "bad chunk size"),
            ("400 Bad Request", 400, "invalid_http")
        );
    }

    #[test]
    fn last_content_length_wins_and_garbage_reads_as_zero() {
        // The old parser's rule: every matching header overwrites `want`, and a
        // value it cannot parse becomes zero. The last header here is garbage,
        // so the body is empty even though `abc` follows the header block.
        let raw = b"POST /x HTTP/1.1\r\nContent-Length: 3\r\ncontent-length: nope\r\n\r\nabc";
        let mut reader = RequestReader::new();
        assert_eq!(
            reader.feed(raw).expect("parse"),
            Progress::Complete(Some((
                "POST".into(),
                "/x".into(),
                Vec::new(),
                "POST /x HTTP/1.1\r\nContent-Length: 3\r\ncontent-length: nope".into(),
            )))
        );
    }

    #[test]
    fn a_zero_byte_close_is_not_a_request_and_a_partial_header_is_an_error() {
        let mut empty = RequestReader::new();
        assert_eq!(empty.finish().expect("empty"), Progress::Complete(None));
        let mut partial = RequestReader::new();
        partial.feed(b"PARTIAL").expect("feed");
        assert!(partial.finish().is_err());
    }

    #[test]
    fn eof_mid_body_keeps_the_short_body() {
        let mut reader = RequestReader::new();
        reader
            .feed(b"POST /x HTTP/1.1\r\nContent-Length: 10\r\n\r\nabc")
            .expect("feed");
        assert_eq!(
            reader.finish().expect("finish"),
            Progress::Complete(Some((
                "POST".into(),
                "/x".into(),
                b"abc".to_vec(),
                "POST /x HTTP/1.1\r\nContent-Length: 10".into(),
            )))
        );
    }

    #[test]
    fn an_oversized_body_is_refused_from_the_header() {
        let mut reader = RequestReader::new();
        let raw = format!(
            "POST /x HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
            MAX_REQUEST_BODY_BYTES + 1
        );
        let error = reader.feed(raw.as_bytes()).expect_err("refused");
        let malformed = error.downcast_ref::<MalformedRead>().expect("typed");
        assert!(malformed.too_large);
        assert_eq!(malformed.path, "/x");
    }

    #[test]
    fn eight_last_byte_releases_enqueue_once_each() {
        let limit = Arc::new(Limit::bounded(16).expect("limit"));
        let (addr, rx, _, _) = spawn_front(Arc::clone(&limit), Duration::from_secs(2), 16, 16);
        let bodies: Vec<String> = (0..8)
            .map(|lane| format!(r#"{{"lane":{lane},"text":"payload-{lane}"}}"#))
            .collect();
        let mut clients: Vec<TcpStream> = (0..8).map(|_| connect(addr)).collect();
        for (client, body) in clients.iter_mut().zip(&bodies) {
            let raw = request(body);
            let (head, last) = raw.as_bytes().split_at(raw.len() - 1);
            client.write_all(head).expect("prefix");
            let _ = last;
        }
        // One releaser writes all eight last bytes, the same mechanism the R9
        // gate driver uses. The test asserts the handoff multiset, not a wall
        // clock: the front must produce exactly one job per lane.
        for (client, body) in clients.iter_mut().zip(&bodies) {
            let raw = request(body);
            client
                .write_all(&raw.as_bytes()[raw.len() - 1..])
                .expect("last byte");
        }
        let mut got = Vec::new();
        let mut stamps = Vec::new();
        for _ in 0..8 {
            let job = recv_job(&rx);
            stamps.push(job.enqueued_at);
            got.push(body_of(&job));
        }
        assert!(
            stamps.windows(2).all(|pair| pair[0] <= pair[1]),
            "one front thread stamps in handoff order: {stamps:?}"
        );
        got.sort();
        let mut want = bodies.clone();
        want.sort();
        assert_eq!(got, want, "each lane reached the queue exactly once");
    }

    #[test]
    fn a_slow_client_does_not_stop_complete_requests() {
        let limit = Arc::new(Limit::bounded(16).expect("limit"));
        let (addr, rx, _, _) = spawn_front(Arc::clone(&limit), Duration::from_secs(2), 16, 16);
        let mut slow = connect(addr);
        slow.write_all(b"POST /slow HTTP/1.1\r\nContent-Length: 20\r\n\r\nabc")
            .expect("slow prefix");
        let mut fast = Vec::new();
        for lane in 0..4 {
            let mut client = connect(addr);
            let body = format!(r#"{{"lane":{lane}}}"#);
            client.write_all(request(&body).as_bytes()).expect("fast");
            fast.push((client, body));
        }
        let mut got = Vec::new();
        for _ in 0..4 {
            got.push(body_of(&recv_job(&rx)));
        }
        got.sort();
        let mut want: Vec<String> = fast.iter().map(|(_, body)| body.clone()).collect();
        want.sort();
        assert_eq!(got, want, "the slow socket did not starve the cohort");
        // The slow client is still live and can finish after the others.
        slow.write_all(b"defghijklmnopqrst")
            .expect("slow completion");
        assert_eq!(body_of(&recv_job(&rx)), "abcdefghijklmnopqrst");
    }

    #[test]
    fn disconnects_do_not_enqueue_and_partial_headers_get_one_400() {
        let limit = Arc::new(Limit::bounded(16).expect("limit"));
        let (addr, rx, _, malformed) =
            spawn_front(Arc::clone(&limit), Duration::from_secs(2), 16, 16);
        // A preconnect that never writes is a clean close.
        let pre = connect(addr);
        pre.shutdown(std::net::Shutdown::Both).expect("shutdown");
        let mut partial = connect(addr);
        partial.write_all(b"PARTIAL").expect("partial");
        partial.shutdown(std::net::Shutdown::Write).expect("eof");
        let mut reply = String::new();
        partial.read_to_string(&mut reply).expect("reply");
        assert_eq!(reply.matches("HTTP/1.1").count(), 1, "{reply}");
        assert!(reply.starts_with("HTTP/1.1 400"), "{reply}");
        assert!(
            rx.recv_timeout(Duration::from_millis(150)).is_err(),
            "neither close nor malformed read enqueues a job"
        );
        assert_eq!(malformed.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn a_saturated_queue_answers_429_without_enqueuing() {
        let limit = Arc::new(Limit::bounded(16).expect("limit"));
        let (addr, rx, pending, _) = spawn_front(Arc::clone(&limit), Duration::from_secs(2), 1, 1);
        let mut first = connect(addr);
        first
            .write_all(request(r#"{"first":true}"#).as_bytes())
            .expect("first");
        let first_job = recv_job(&rx);
        let mut second = connect(addr);
        second
            .write_all(request(r#"{"second":true}"#).as_bytes())
            .expect("second");
        let mut reply = String::new();
        second.read_to_string(&mut reply).expect("reply");
        assert!(reply.starts_with("HTTP/1.1 429"), "{reply}");
        assert!(reply.contains("\"code\":\"queue_full\""), "{reply}");
        assert!(rx.recv_timeout(Duration::from_millis(100)).is_err());
        assert_eq!(
            pending.load(Ordering::SeqCst),
            1,
            "only the first job holds a slot"
        );
        drop(first_job);
        assert_eq!(pending.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn reject_queue_full_closes_without_blocking() {
        // Build a pool whose two worker queues are already full and whose
        // receivers are alive but not draining. This is the deterministic
        // double-saturation path: the front must return immediately, count the
        // dropped frame, and shut the socket down rather than block.
        let (tx0, rx0) = std::sync::mpsc::sync_channel::<Reject>(1);
        let (tx1, rx1) = std::sync::mpsc::sync_channel::<Reject>(1);
        let pool = RejectPool {
            workers: vec![tx0, tx1],
            next: std::cell::Cell::new(0),
            delivery: Arc::new(super::super::WaveDelivery::default()),
        };
        let (first, _first_client) = socket_pair();
        let (second, _second_client) = socket_pair();
        assert!(pool.workers[0].try_send(Reject::Connection(first)).is_ok());
        assert!(pool.workers[1].try_send(Reject::Connection(second)).is_ok());

        let dropped_before = metrics().connection_rejections_dropped;
        let rejections_before = metrics().connection_rejections;
        let (refused, mut refused_client) = socket_pair();
        refused_client
            .set_read_timeout(Some(Duration::from_secs(1)))
            .expect("timeout");
        let started = Instant::now();
        pool.connection(refused);
        assert!(
            started.elapsed() < Duration::from_millis(100),
            "a double-saturated reject path must not block the front"
        );
        assert!(
            metrics().connection_rejections > rejections_before,
            "the refused connection is still counted"
        );
        assert_eq!(
            metrics().connection_rejections_dropped,
            dropped_before + 1,
            "exactly one frame is counted as dropped"
        );
        let mut byte = [0u8; 1];
        assert_eq!(
            refused_client.read(&mut byte).expect("client sees close"),
            0,
            "a dropped frame is closed without a partial write"
        );
        drop((rx0, rx1));
    }

    #[test]
    fn the_unbounded_diagnostics_mode_labels_connections_active() {
        let bounded = FrontMetrics {
            connections_active: 3,
            connection_rejections: 0,
            connection_rejections_dropped: 0,
            http_timeouts: 0,
            unbounded: false,
        };
        assert_eq!(
            connections_active_metric(bounded),
            "ember_connections_active"
        );
        let unbounded = FrontMetrics {
            unbounded: true,
            ..bounded
        };
        assert_eq!(
            connections_active_metric(unbounded),
            "ember_connections_active{limit=\"unbounded\"}"
        );
    }

    #[test]
    fn the_accept_bound_refuses_before_reading_the_body() {
        let limit = Arc::new(Limit::bounded(1).expect("limit"));
        let (addr, rx, _, _) = spawn_front(Arc::clone(&limit), Duration::from_secs(2), 16, 16);
        let mut held = connect(addr);
        wait_until(|| limit.active() == 1);
        let mut refused = connect(addr);
        refused
            .write_all(request(r#"{"refused":true}"#).as_bytes())
            .expect("write");
        let mut reply = String::new();
        refused.read_to_string(&mut reply).expect("reply");
        assert!(reply.starts_with("HTTP/1.1 429"), "{reply}");
        assert!(reply.contains("\"code\":\"connection_limit\""), "{reply}");
        // The held connection still completes and enqueues.
        held.write_all(request(r#"{"held":true}"#).as_bytes())
            .expect("held");
        assert_eq!(body_of(&recv_job(&rx)), r#"{"held":true}"#);
        wait_until(|| limit.active() == 0);
    }

    #[test]
    fn the_read_deadline_closes_a_slowloris_and_releases_its_permit() {
        let limit = Arc::new(Limit::bounded(1).expect("limit"));
        let (addr, _, _, _) = spawn_front(Arc::clone(&limit), Duration::from_millis(100), 16, 16);
        let mut idle = connect(addr);
        let _ = idle.write_all(b"GET / HTTP/1.1\r\n");
        wait_until(|| limit.active() == 1);
        wait_until(|| limit.active() == 0);
        assert!(
            metrics().http_timeouts >= 1,
            "the incomplete request was counted"
        );
    }

    #[test]
    fn a_pipelined_surplus_is_not_part_of_the_body() {
        let mut reader = RequestReader::new();
        let raw = b"POST /x HTTP/1.1\r\nContent-Length: 3\r\n\r\nabcEXTRA";
        let Progress::Complete(Some(request)) = reader.feed(raw).expect("parse") else {
            panic!("complete");
        };
        assert_eq!(request.2, b"abc");
    }

    /// The bytes after one request are the next request, not padding to drop.
    /// Dropping them was the shared-connection defect: only the first request
    /// on a pooled connection received a response.
    #[test]
    fn a_pipelined_request_stays_buffered_for_the_next_read() {
        let mut reader = RequestReader::new();
        let raw = format!("{}{}", request(r#"{"lane":0}"#), request(r#"{"lane":1}"#));
        let Progress::Complete(Some(first)) = reader.feed(raw.as_bytes()).expect("parse") else {
            panic!("first request");
        };
        assert_eq!(first.2, br#"{"lane":0}"#);
        let second = reader
            .next_buffered()
            .expect("parse buffered")
            .expect("a second request");
        assert_eq!(second.2, br#"{"lane":1}"#);
    }

    #[test]
    fn rotation_covers_every_ready_slot_once() {
        for len in 1..8 {
            for start in 0..len {
                let order: Vec<usize> = rotated_order(len, start).collect();
                let mut sorted = order.clone();
                sorted.sort_unstable();
                assert_eq!(sorted, (0..len).collect::<Vec<_>>());
                assert_eq!(order[0], start);
            }
        }
    }

    /// Local mechanism diagnostic, not a gate: 15 trials of the eight-connection
    /// one-releaser release through the production front. The enqueue spread is
    /// printed for every trial; no outlier is discarded and no timing assertion
    /// is made here (the M3R gate owns the microsecond bound).
    #[test]
    #[ignore = "local CPU diagnostic; prints the enqueue spread"]
    fn probe_eight_last_byte_release_spread() {
        let mut spreads = Vec::new();
        for trial in 0..15 {
            let limit = Arc::new(Limit::bounded(16).expect("limit"));
            let (addr, rx, _, _) = spawn_front(Arc::clone(&limit), Duration::from_secs(2), 16, 16);
            let bodies: Vec<String> = (0..8).map(|lane| format!(r#"{{"lane":{lane}}}"#)).collect();
            let mut clients: Vec<TcpStream> = (0..8).map(|_| connect(addr)).collect();
            for (client, body) in clients.iter_mut().zip(&bodies) {
                let raw = request(body);
                let (head, _) = raw.as_bytes().split_at(raw.len() - 1);
                client.write_all(head).expect("prefix");
            }
            let releaser = std::thread::spawn({
                let mut clients: Vec<TcpStream> = clients
                    .iter()
                    .map(|client| client.try_clone().expect("clone"))
                    .collect();
                let bodies = bodies.clone();
                move || {
                    for (client, body) in clients.iter_mut().zip(&bodies) {
                        let raw = request(body);
                        client
                            .write_all(&raw.as_bytes()[raw.len() - 1..])
                            .expect("last byte");
                    }
                }
            });
            releaser.join().expect("releaser");
            let mut stamps = Vec::new();
            for _ in 0..8 {
                stamps.push(recv_job(&rx).enqueued_at);
            }
            let min = *stamps.iter().min().expect("stamps");
            let max = *stamps.iter().max().expect("stamps");
            let spread = max.saturating_duration_since(min).as_micros();
            println!("front trial {trial}: spread_us {spread}");
            spreads.push(spread);
        }
        spreads.sort_unstable();
        println!(
            "front summary: min_us {} median_us {} max_us {} trials {}",
            spreads.first().copied().unwrap_or(0),
            spreads.get(spreads.len() / 2).copied().unwrap_or(0),
            spreads.last().copied().unwrap_or(0),
            spreads.len()
        );
    }

    /// Local fail-before comparator: the removed design (one blocking reader
    /// thread per connection) measured with the same release script. This test
    /// is evidence that the mechanism, not the timestamp or predicate, changed.
    /// It is ignored by default and never used by the gate.
    #[test]
    #[ignore = "local CPU diagnostic; models the removed thread-per-connection reader"]
    fn probe_legacy_thread_per_connection_spread() {
        let mut spreads = Vec::new();
        for trial in 0..15 {
            let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
            let addr = listener.local_addr().expect("addr");
            let (tx, rx) = std::sync::mpsc::channel();
            let accept = std::thread::spawn(move || {
                let mut streams = Vec::new();
                for _ in 0..8 {
                    let (stream, _) = listener.accept().expect("accept");
                    streams.push(stream);
                }
                for mut stream in streams {
                    let tx = tx.clone();
                    std::thread::spawn(move || {
                        stream
                            .set_read_timeout(Some(Duration::from_secs(2)))
                            .expect("timeout");
                        let request = old_read_http(&mut stream).expect("read").expect("request");
                        let _ = request;
                        let _ = tx.send(Instant::now());
                    });
                }
            });
            let bodies: Vec<String> = (0..8).map(|lane| format!(r#"{{"lane":{lane}}}"#)).collect();
            let mut clients: Vec<TcpStream> = (0..8).map(|_| connect(addr)).collect();
            for (client, body) in clients.iter_mut().zip(&bodies) {
                let raw = request(body);
                let (head, _) = raw.as_bytes().split_at(raw.len() - 1);
                client.write_all(head).expect("prefix");
            }
            for (client, body) in clients.iter_mut().zip(&bodies) {
                let raw = request(body);
                client
                    .write_all(&raw.as_bytes()[raw.len() - 1..])
                    .expect("last byte");
            }
            let mut stamps = Vec::new();
            for _ in 0..8 {
                stamps.push(rx.recv_timeout(Duration::from_secs(3)).expect("stamp"));
            }
            accept.join().expect("accept");
            let min = *stamps.iter().min().expect("stamps");
            let max = *stamps.iter().max().expect("stamps");
            let spread = max.saturating_duration_since(min).as_micros();
            println!("legacy trial {trial}: spread_us {spread}");
            spreads.push(spread);
        }
        spreads.sort_unstable();
        println!(
            "legacy summary: min_us {} median_us {} max_us {} trials {}",
            spreads.first().copied().unwrap_or(0),
            spreads.get(spreads.len() / 2).copied().unwrap_or(0),
            spreads.last().copied().unwrap_or(0),
            spreads.len()
        );
    }

    /// Read one length-delimited JSON response: its head text and body bytes.
    fn read_full_response(stream: &mut TcpStream) -> (String, Vec<u8>) {
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            stream.read_exact(&mut byte).expect("response head");
            head.push(byte[0]);
        }
        let head = String::from_utf8_lossy(&head).into_owned();
        assert!(head.starts_with("HTTP/1.1 200"), "{head}");
        let length: usize = head
            .lines()
            .find_map(|line| line.strip_prefix("Content-Length: "))
            .expect("content length")
            .parse()
            .expect("content length value");
        let mut body = vec![0u8; length];
        stream.read_exact(&mut body).expect("response body");
        (head, body)
    }

    fn read_json_response(stream: &mut TcpStream) -> Vec<u8> {
        read_full_response(stream).1
    }

    /// A single-request reply and a pipelined reply differ only in the
    /// `Connection` value (close vs keep-alive); every other byte must match.
    fn normalized_response(stream: &mut TcpStream) -> Vec<u8> {
        let (head, body) = read_full_response(stream);
        let mut response = head
            .replace("Connection: keep-alive", "Connection: close")
            .into_bytes();
        response.extend_from_slice(&body);
        response
    }

    /// A dispatcher that echoes each request body as its JSON response, through
    /// the same `NetConn` the production handler uses. It is deterministic, so
    /// a baseline and a pipelined run can be compared byte for byte.
    fn spawn_echo_dispatch(work: Receiver<Job>) {
        std::thread::spawn(move || {
            for job in work {
                let body = body_of(&job);
                let mut conn = super::super::NetConn::new(job.stream);
                conn.reply("200 OK", &body);
            }
        });
    }

    /// N requests written back-to-back on one connection must each receive the
    /// same body as a single request for that prompt, and a further request on
    /// the same connection must still be answered. Before this, the reader
    /// dropped every byte past the first request, so a pooled/pipelined client
    /// got one reply and then EOF.
    #[test]
    fn pipelined_requests_keep_each_response_byte_exact() {
        for lanes in [2usize, 8, 32] {
            let (addr, work, _, _) = spawn_front(
                Arc::new(Limit::bounded(lanes + 8).expect("limit")),
                Duration::from_secs(2),
                64,
                128,
            );
            spawn_echo_dispatch(work);
            let bodies: Vec<String> = (0..lanes)
                .map(|lane| format!(r#"{{"prompt":"lane-{lane}"}}"#))
                .collect();

            let mut baseline = Vec::with_capacity(lanes);
            for body in &bodies {
                let mut client = connect(addr);
                client
                    .write_all(request(body).as_bytes())
                    .expect("single request");
                baseline.push(normalized_response(&mut client));
            }

            let mut client = connect(addr);
            let pipelined: String = bodies.iter().map(|body| request(body)).collect();
            client
                .write_all(pipelined.as_bytes())
                .expect("pipelined requests");
            for (lane, expected) in baseline.iter().enumerate() {
                let got = normalized_response(&mut client);
                assert_eq!(
                    &got, expected,
                    "lanes={lanes} lane={lane}: pipelined response differs from the single-request response"
                );
            }

            // The connection is still usable for the next request, not closed
            // after the buffered pipeline.
            let extra = r#"{"prompt":"after-pipeline"}"#;
            client
                .write_all(request(extra).as_bytes())
                .expect("next request");
            assert_eq!(read_json_response(&mut client), extra.as_bytes());
        }
    }

    /// A rank front with a metrics snapshot and a dispatch channel the test
    /// never drains. A tagged lane in the returned receiver has left the front
    /// and is exactly what a dispatch thread inside a running wave holds.
    fn spawn_probe_front(
        snapshot: Arc<MetricsSnapshot>,
        cors_origins: Vec<String>,
    ) -> (std::net::SocketAddr, Receiver<Job>) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let addr = listener.local_addr().expect("addr");
        let (tx, rx) = std::sync::mpsc::sync_channel(8);
        let config = probe_config(snapshot, cors_origins);
        std::thread::spawn(move || {
            run_front(listener, tx, config, Instant::now()).expect("front runs");
        });
        (addr, rx)
    }

    /// A front config over `snapshot`, for tests that answer without a socket.
    fn probe_config(snapshot: Arc<MetricsSnapshot>, cors_origins: Vec<String>) -> FrontConfig {
        let pending: &'static AtomicUsize = Box::leak(Box::new(AtomicUsize::new(0)));
        FrontConfig {
            lane_witness: Default::default(),
            limit: Arc::new(Limit::bounded(16).expect("limit")),
            read_timeout: Duration::from_secs(5),
            pending_limit: 8,
            pending,
            malformed_reads: Arc::new(AtomicU64::new(0)),
            wave_delivery: Arc::new(super::super::WaveDelivery::default()),
            context_dead: Arc::new(AtomicBool::new(false)),
            graphs_ready: Arc::new(crate::serve::GraphSeedStatus::complete()),
            metrics_snapshot: snapshot,
            cors_origins,
        }
    }

    /// The front answers `/metrics` from the dispatch thread's snapshot, but
    /// the Engram residency series moves without a wave (the boot's pass runs
    /// on its own thread), so it is filled in live. A boot without a warm
    /// keeps the snapshot's bytes exactly.
    #[test]
    fn the_resident_fragment_is_appended_live_to_both_metrics_documents() {
        let snapshot = Arc::new(MetricsSnapshot::default());
        snapshot.publish("a_series 1\n".to_string(), "{\"a_series\":1}".to_string());
        let config = probe_config(Arc::clone(&snapshot), Vec::new());

        let none = metrics_response_with(
            "GET",
            "/metrics",
            "",
            &config,
            crate::engram_resident::EngramResidentCounters::default(),
        )
        .expect("the snapshot answers");
        assert!(none.ends_with("a_series 1\n"), "{none}");
        assert!(!none.contains("ember_engram_resident_"), "{none}");

        let running = crate::engram_resident::EngramResidentCounters {
            active: true,
            state: "running",
            total_bytes: 2048,
            warmed_bytes: 1024,
            resident_bytes: 512,
            locked_bytes: 0,
        };
        let text = metrics_response_with("GET", "/metrics", "", &config, running).expect("text");
        assert!(
            text.ends_with("ember_engram_warm{state=\"warming\"} 1\n"),
            "the /health token is a gauge:\n{text}"
        );
        assert!(
            text.contains("\nember_engram_resident_state{state=\"running\"} 1\n"),
            "{text}"
        );
        assert!(
            text.contains("\nember_engram_resident_fraction 0.250000\n"),
            "{text}"
        );
        for (name, value) in [
            ("ember_engram_resident_bytes", 512),
            ("ember_engram_resident_total_bytes", 2048),
            ("ember_engram_resident_warmed_bytes_total", 1024),
            ("ember_engram_resident_locked_bytes", 0),
            ("ember_engram_resident_done", 0),
        ] {
            assert!(
                text.contains(&format!("\n{name} {value}\n")),
                "{name}:\n{text}"
            );
        }
        let json = metrics_response_with("GET", "/metrics?format=json", "", &config, running)
            .expect("json");
        let body = json.split("\r\n\r\n").nth(1).expect("json body");
        let value: serde_json::Value = serde_json::from_str(body).expect("the JSON body parses");
        assert_eq!(value["a_series"], 1);
        assert_eq!(value["ember_engram_resident_bytes"], 512);
        assert_eq!(value["ember_engram_resident_fraction"], 0.25);
        assert_eq!(value["ember_engram_resident_state{state=\"running\"}"], 1);
        assert_eq!(value["ember_engram_warm{state=\"warming\"}"], 1);
    }

    /// The single-rank `/health` body keeps `status` and carries the warm
    /// view, which moves from `warming` to `done` without a status change.
    #[test]
    fn health_reports_the_engram_warm_state() {
        use crate::engram_resident::EngramResidentCounters;
        let config = probe_config(Arc::new(MetricsSnapshot::default()), Vec::new());
        let warming = EngramResidentCounters {
            active: true,
            state: "running",
            total_bytes: 2048,
            warmed_bytes: 1024,
            resident_bytes: 512,
            locked_bytes: 0,
        };
        let response =
            health_response_with("GET", "/health", "", &config, Some(warming)).expect("health");
        assert!(response.starts_with("HTTP/1.1 200 OK\r\n"), "{response}");
        let body = response.split_once("\r\n\r\n").expect("body").1;
        let value: serde_json::Value = serde_json::from_str(body).expect("health JSON");
        assert_eq!(
            value,
            serde_json::json!({
                "status": "ok",
                "engram_warm": {
                    "state": "warming",
                    "resident_bytes": 512,
                    "total_bytes": 2048,
                },
                "graphs_ready": true,
                "graphs_seeded": 0,
                "graphs_lazy": 0,
                "graphs_lazy_reason": "none",
            })
        );

        let done = EngramResidentCounters {
            state: "done",
            ..warming
        };
        let response =
            health_response_with("GET", "/health", "", &config, Some(done)).expect("health");
        assert!(response.starts_with("HTTP/1.1 200 OK\r\n"), "{response}");
        let body = response.split_once("\r\n\r\n").expect("body").1;
        let value: serde_json::Value = serde_json::from_str(body).expect("health JSON");
        assert_eq!(value["status"], "ok");
        assert_eq!(value["engram_warm"]["state"], "done");
        assert_eq!(value["engram_warm"]["resident_bytes"], 512);
    }

    /// In a four-rank world every front answers `/health` itself, so the four
    /// polls sample the shared warm at different instants. The bodies differ
    /// in bytes and can straddle the finish; the world comparator must agree,
    /// and rank 0's answer is the one the world publishes.
    #[test]
    fn four_rank_health_warm_views_agree_through_the_world_compare() {
        use crate::engram_resident::EngramResidentCounters;
        let config = probe_config(Arc::new(MetricsSnapshot::default()), Vec::new());
        for (state, token) in [("running", "warming"), ("done", "done")] {
            let mut bodies = Vec::new();
            for rank in 0..4u64 {
                let counters = EngramResidentCounters {
                    active: true,
                    state,
                    total_bytes: 183 << 30,
                    warmed_bytes: rank << 30,
                    resident_bytes: rank << 28,
                    locked_bytes: 0,
                };
                let response = health_response_with("GET", "/health", "", &config, Some(counters))
                    .expect("health");
                assert!(response.starts_with("HTTP/1.1 200 OK\r\n"), "{response}");
                let body = response.split_once("\r\n\r\n").expect("body").1;
                let value: serde_json::Value = serde_json::from_str(body).expect("health JSON");
                assert_eq!(value["status"], "ok");
                assert_eq!(value["engram_warm"]["state"], token, "rank {rank}");
                assert_eq!(
                    value["engram_warm"]["resident_bytes"],
                    rank << 28,
                    "rank {rank} reports its own sample"
                );
                bodies.push(body.to_string());
            }
            for rank in 1..bodies.len() {
                assert!(
                    crate::world_proxy::bodies_agree(bodies[0].as_bytes(), bodies[rank].as_bytes()),
                    "{state}: rank {rank} would abort the world"
                );
            }
        }
    }

    /// A snapshot that stops parsing is a 500 on the front, not a scrape that
    /// falls through to the dispatch queue: the live residency append needs a
    /// JSON document to edit, and a queued scrape would hide the breakage.
    #[test]
    fn a_broken_metrics_snapshot_answers_500() {
        let snapshot = Arc::new(MetricsSnapshot::default());
        snapshot.publish("a_series 1\n".to_string(), "{not json".to_string());
        let config = probe_config(snapshot, Vec::new());
        let running = crate::engram_resident::EngramResidentCounters {
            active: true,
            state: "running",
            total_bytes: 2048,
            warmed_bytes: 1024,
            resident_bytes: 512,
            locked_bytes: 0,
        };
        let response = metrics_response_with("GET", "/metrics?format=json", "", &config, running)
            .expect("the front answers the broken document");
        assert!(
            response.starts_with("HTTP/1.1 500 Internal Server Error\r\n"),
            "{response}"
        );
        assert!(
            response.ends_with("metrics snapshot unavailable\n"),
            "{response}"
        );
    }

    fn wave_lane_request(lane: usize, lanes: usize) -> String {
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
             Content-Type: application/json\r\n\
             X-Ember-Wave-Id: 41\r\nX-Ember-Wave-Lane: {lane}\r\n\
             X-Ember-Wave-Lanes: {lanes}\r\nContent-Length: 2\r\n\r\n{{}}"
        )
    }

    fn probe(addr: std::net::SocketAddr, request: &str) -> (String, Vec<u8>) {
        let mut client = connect(addr);
        client.write_all(request.as_bytes()).expect("probe request");
        read_full_response(&mut client)
    }

    /// A `HEAD` reply: the head and any bytes after it. The front closes the
    /// connection after the response, so reading to EOF is bounded.
    fn probe_head(addr: std::net::SocketAddr, request: &str) -> (String, Vec<u8>) {
        let mut client = connect(addr);
        client.write_all(request.as_bytes()).expect("probe request");
        let mut raw = Vec::new();
        client.read_to_end(&mut raw).expect("head response");
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .map(|at| at + 4)
            .expect("head block");
        (
            String::from_utf8_lossy(&raw[..split]).into_owned(),
            raw[split..].to_vec(),
        )
    }

    /// Four rank fronts, each holding one live 32-lane wave's lane in its
    /// dispatch channel, answer `/metrics` and `/health` on their own threads.
    ///
    /// The dispatch consumer is never driven, which is the front's view of a
    /// rank inside a wave: the lane has left the front and no response exists
    /// yet. A scrape that still went through dispatch would park here for the
    /// test's read timeout. The front must answer from the snapshot the
    /// dispatch thread published, take no queue slot, and expose the same
    /// Prometheus text, JSON and HEAD shapes the rank route does. This is the
    /// four-rank CPU check known risk 12 asks for.
    #[test]
    fn four_rank_fronts_answer_metrics_while_a_wave_lane_holds_dispatch() {
        const RANKS: usize = 4;
        const SCRAPE_BOUND: Duration = Duration::from_secs(2);
        let mut fronts = Vec::with_capacity(RANKS);
        let mut live_lanes = Vec::with_capacity(RANKS);
        for rank in 0..RANKS {
            let snapshot = Arc::new(MetricsSnapshot::default());
            let text =
                format!("# TYPE ember_requests_total counter\nember_requests_total {rank}\n");
            let json = format!("{{\"ember_requests_total\":{rank}}}");
            snapshot.publish(text, json);
            let (addr, rx) = spawn_probe_front(Arc::clone(&snapshot), Vec::new());
            // The wave's lane is complete and handed off; the channel is never
            // read until the assertions below inspect it.
            let mut lane = connect(addr);
            lane.write_all(wave_lane_request(rank, 32).as_bytes())
                .expect("wave lane");
            let job = recv_job(&rx);
            assert_eq!(
                job.wave,
                Some(super::super::WaveTag {
                    id: 41,
                    lane: rank,
                    lanes: 32,
                }),
                "rank {rank}: the held lane is the wave's"
            );
            live_lanes.push(lane);
            fronts.push((addr, rx, snapshot));
        }

        for (rank, (addr, rx, snapshot)) in fronts.iter().enumerate() {
            let started = Instant::now();
            let (head, body) = probe(*addr, "GET /metrics HTTP/1.1\r\nHost: test\r\n\r\n");
            assert!(
                head.starts_with("HTTP/1.1 200 OK"),
                "rank {rank}: the scrape is refused: {head}"
            );
            assert!(
                head.contains("Content-Type: text/plain; version=0.0.4"),
                "rank {rank}: wrong metrics content type: {head}"
            );
            assert_eq!(
                body,
                format!("# TYPE ember_requests_total counter\nember_requests_total {rank}\n")
                    .as_bytes(),
                "rank {rank}: the scrape names the published snapshot"
            );
            assert!(
                started.elapsed() < SCRAPE_BOUND,
                "rank {rank}: the scrape queued behind the wave for {:?}",
                started.elapsed()
            );
            assert!(
                rx.try_recv().is_err(),
                "rank {rank}: the scrape took a dispatch slot"
            );
            assert!(
                snapshot
                    .load()
                    .expect("the published snapshot")
                    .rendered_at
                    .elapsed()
                    < SCRAPE_BOUND,
                "rank {rank}: the snapshot is the one published above"
            );

            let (head, body) = probe(
                *addr,
                "GET /metrics?format=json HTTP/1.1\r\nHost: test\r\n\
                 Accept: application/json\r\n\r\n",
            );
            assert!(head.starts_with("HTTP/1.1 200 OK"), "rank {rank}: {head}");
            assert!(
                head.contains("Content-Type: application/json"),
                "rank {rank}: {head}"
            );
            assert_eq!(
                body,
                format!("{{\"ember_requests_total\":{rank}}}").as_bytes(),
                "rank {rank}: the JSON document"
            );

            let text_len =
                format!("# TYPE ember_requests_total counter\nember_requests_total {rank}\n").len();
            let (head, body) = probe_head(*addr, "HEAD /metrics HTTP/1.1\r\nHost: test\r\n\r\n");
            assert!(
                head.starts_with("HTTP/1.1 200 OK")
                    && head.contains(&format!("Content-Length: {text_len}")),
                "rank {rank}: HEAD keeps the document's headers: {head}"
            );
            assert!(body.is_empty(), "rank {rank}: HEAD wrote a body");

            let (head, _) = probe(*addr, "GET /health HTTP/1.1\r\nHost: test\r\n\r\n");
            assert!(
                head.starts_with("HTTP/1.1 200 OK"),
                "rank {rank}: health was queued behind the wave: {head}"
            );

            // A republish is visible at once; the front renders nothing.
            snapshot.publish(
                "ember_requests_total 99\n".into(),
                "{\"ember_requests_total\":99}".into(),
            );
            let (_, body) = probe(*addr, "GET /metrics HTTP/1.1\r\nHost: test\r\n\r\n");
            assert_eq!(body, b"ember_requests_total 99\n");
            assert!(
                rx.try_recv().is_err(),
                "rank {rank}: a republished scrape took a dispatch slot"
            );
        }

        // An explicit format the rank route refuses is not silently answered
        // from the cache: it keeps the dispatch path, so the client receives
        // the route's typed 400 rather than a different document.
        let (addr, rx, _) = &fronts[0];
        let mut client = connect(*addr);
        client
            .write_all(b"GET /metrics?format=xml HTTP/1.1\r\nHost: test\r\n\r\n")
            .expect("refused-format request");
        let job = recv_job(rx);
        assert_eq!(
            job.request.as_ref().expect("parsed request").1,
            "/metrics?format=xml",
            "an unknown format keeps the rank route's refusal"
        );
        drop(client);
        drop(live_lanes);
    }

    /// A lane's completion record is readable while the dispatch loop holds a
    /// wave: the front answers `/internal/lane` from the shared table, the same
    /// shape the dispatch route serves. Without this route the world front's
    /// per-lane witness read would queue behind the wave and every lane would
    /// still wait for the cohort.
    #[test]
    fn the_front_serves_a_lane_record_while_a_wave_holds_dispatch() {
        let table = super::super::LaneWitnessTable::default();
        let digest = super::super::lane_witness_digest(&[11, 22], 33, 3);
        table.record(
            "1.abcdef".to_string(),
            super::super::LaneWitnessRecord {
                digest: digest.clone(),
                tokens: 2,
                usage: 3,
                exact: true,
                ambiguous: false,
            },
        );
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let addr = listener.local_addr().expect("addr");
        let (tx, _work) = std::sync::mpsc::sync_channel::<Job>(8);
        let mut config = probe_config(Arc::new(MetricsSnapshot::default()), Vec::new());
        config.lane_witness = table;
        std::thread::spawn(move || {
            run_front(listener, tx, config, Instant::now()).expect("front runs");
        });
        let (head, body) = probe(
            addr,
            "GET /internal/lane?stamp=1.abcdef HTTP/1.1\r\nHost: test\r\n\r\n",
        );
        assert!(head.starts_with("HTTP/1.1 200 OK"), "{head}");
        let record: serde_json::Value = serde_json::from_slice(&body).expect("record JSON");
        assert_eq!(record["tokens"], 2);
        assert_eq!(record["usage"], 3);
        assert_eq!(record["digest"], digest);
        let (head, body) = probe(
            addr,
            "GET /internal/lane?stamps=1.abcdef HTTP/1.1\r\nHost: test\r\n\r\n",
        );
        assert!(head.starts_with("HTTP/1.1 200 OK"), "{head}");
        let cohort: serde_json::Value = serde_json::from_slice(&body).expect("cohort JSON");
        assert_eq!(cohort["lanes"], 1);
        assert_eq!(cohort["exact"], true);
    }

    /// The front writes `/health` and `/metrics` itself, before dispatch, so
    /// their browser grant cannot come from the route writers. The front must
    /// read the same `--cors-origin` list: chat-demo's page can poll health
    /// and scrape metrics from its own origin, and a missing grant turns a
    /// `200` into a network error there. An unlisted or absent `Origin` must
    /// leave the bytes unchanged, and a probe must still take no dispatch
    /// slot.
    #[test]
    fn front_probe_answers_carry_the_configured_cors_grant() {
        let snapshot = Arc::new(MetricsSnapshot::default());
        snapshot.publish(
            "ember_requests_total 7\n".into(),
            "{\"ember_requests_total\":7}".into(),
        );
        let (addr, rx) =
            spawn_probe_front(Arc::clone(&snapshot), vec!["http://ui.example".to_string()]);
        for (request, granted) in [
            (
                "GET /health HTTP/1.1\r\nHost: test\r\nOrigin: http://ui.example\r\n\r\n",
                true,
            ),
            (
                "GET /health HTTP/1.1\r\nHost: test\r\nOrigin: http://other.example\r\n\r\n",
                false,
            ),
            ("GET /health HTTP/1.1\r\nHost: test\r\n\r\n", false),
            (
                "GET /metrics HTTP/1.1\r\nHost: test\r\nOrigin: http://ui.example\r\n\r\n",
                true,
            ),
            (
                "GET /metrics HTTP/1.1\r\nHost: test\r\nOrigin: http://other.example\r\n\r\n",
                false,
            ),
        ] {
            let (head, _) = probe(addr, request);
            let echoed = head.lines().any(|line| {
                line.eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")
            });
            let vary = head
                .lines()
                .any(|line| line.eq_ignore_ascii_case("Vary: Origin"));
            assert_eq!(echoed, granted, "{request}: {head}");
            assert_eq!(vary, granted, "{request}: {head}");
            assert!(
                rx.try_recv().is_err(),
                "{request}: a front probe took a dispatch slot"
            );
        }

        // `HEAD /metrics` keeps the borrowed document's headers, grant included,
        // and writes no body.
        let (head, body) = probe_head(
            addr,
            "HEAD /metrics HTTP/1.1\r\nHost: test\r\nOrigin: http://ui.example\r\n\r\n",
        );
        assert!(head.starts_with("HTTP/1.1 200"), "{head}");
        assert!(
            head.lines().any(|line| {
                line.eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")
            }),
            "{head}"
        );
        assert!(
            head.lines()
                .any(|line| line.eq_ignore_ascii_case("Vary: Origin")),
            "{head}"
        );
        assert!(body.is_empty(), "HEAD wrote a body");

        // Off remains the default: with no origin configured the probe writes
        // no CORS header and no `Vary`, whatever `Origin` the client sends.
        let (addr, _rx) = spawn_probe_front(snapshot, Vec::new());
        let (head, _) = probe(
            addr,
            "GET /health HTTP/1.1\r\nHost: test\r\nOrigin: http://ui.example\r\n\r\n",
        );
        assert!(
            !head.to_ascii_lowercase().contains("access-control-"),
            "{head}"
        );
        assert!(
            !head.to_ascii_lowercase().contains("vary: origin"),
            "{head}"
        );
    }

    /// A request that completed at the front after a stop was requested is
    /// answered by the front's own typed `503 server_shutdown`, not by
    /// dispatch. Its header block is already read, so the front must thread
    /// the matched grant into that writer: otherwise a browser sees a network
    /// failure instead of the contract's `503`. An unlisted or absent `Origin`
    /// keeps the refusal ungranted.
    ///
    /// Drives `refuse_stopped_handoff`, the function both handoff seams call
    /// when [`crate::serve::shutdown::requested`] is set: the header block is
    /// the test's, and the writer derives the grant from it, so a seam that
    /// stopped passing the request cannot stay green here.
    #[test]
    fn front_shutdown_refusal_carries_the_configured_cors_grant() {
        let config = probe_config(
            Arc::new(MetricsSnapshot::default()),
            vec!["http://ui.example".to_string()],
        );
        for (headers, granted) in [
            ("Origin: http://ui.example\r\n", true),
            ("Origin: http://other.example\r\n", false),
            ("", false),
        ] {
            let (mut front, mut client) = socket_pair();
            let request: super::HttpRequest = (
                "POST".to_string(),
                "/v1/chat/completions".to_string(),
                Vec::new(),
                headers.to_string(),
            );
            refuse_stopped_handoff(&mut front, &request, &config);
            drop(front);
            let mut raw = Vec::new();
            client.read_to_end(&mut raw).expect("shutdown response");
            let response = String::from_utf8_lossy(&raw);
            assert!(
                response.starts_with("HTTP/1.1 503 Service Unavailable\r\n"),
                "{headers}: {response}"
            );
            assert!(
                response.contains("\"code\":\"server_shutdown\""),
                "{headers}: {response}"
            );
            let echoed = response.lines().any(|line| {
                line.eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")
            });
            let vary = response
                .lines()
                .any(|line| line.eq_ignore_ascii_case("Vary: Origin"));
            assert_eq!(echoed, granted, "{headers}: {response}");
            assert_eq!(vary, granted, "{headers}: {response}");
        }
    }
}
