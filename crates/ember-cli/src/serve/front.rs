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
/// completed in the same wakeup. 64 KiB keeps stack usage small while cutting
/// `poll(2)`/`read(2)` syscalls 4x on 128k–340k prompts.
const READ_CHUNK: usize = 64 * 1024;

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
#[derive(Debug)]
enum SnapshotEntry {
    #[allow(dead_code)]
    PreRendered(RenderedMetrics),
    Deferred {
        generation: u64,
        input: Arc<super::MetricsSnapshotInput>,
        #[allow(dead_code)]
        rendered_at: std::time::Instant,
        text: Option<String>,
        json: Option<String>,
    },
}

#[derive(Debug, Default)]
pub(super) struct MetricsSnapshot {
    rendered: std::sync::RwLock<Option<SnapshotEntry>>,
    next_generation: AtomicU64,
}

impl MetricsSnapshot {
    /// Replace the snapshot with pre-rendered documents (used by tests and
    /// fault-injection probes).
    #[allow(dead_code)]
    pub(super) fn publish(&self, text: String, json: String) {
        let entry = SnapshotEntry::PreRendered(RenderedMetrics {
            text,
            json,
            rendered_at: std::time::Instant::now(),
        });
        match self.rendered.write() {
            Ok(mut slot) => *slot = Some(entry),
            Err(poisoned) => *poisoned.into_inner() = Some(entry),
        }
    }

    /// Replace the snapshot with a pure-value capture so the dispatch thread
    /// pays no Prometheus or JSON formatting work on waves that are never
    /// scraped. The front lazily renders and caches only the requested format.
    pub(super) fn publish_deferred(&self, input: super::MetricsSnapshotInput) {
        let generation = self.next_generation.fetch_add(1, Ordering::Relaxed) + 1;
        let entry = SnapshotEntry::Deferred {
            generation,
            input: Arc::new(input),
            rendered_at: std::time::Instant::now(),
            text: None,
            json: None,
        };
        match self.rendered.write() {
            Ok(mut slot) => *slot = Some(entry),
            Err(poisoned) => *poisoned.into_inner() = Some(entry),
        }
    }

    /// The newest snapshot, materializing any unrendered deferred formats on
    /// demand, or `None` before the first publication.
    #[allow(dead_code)]
    pub(super) fn load(&self) -> Option<RenderedMetrics> {
        let missing = {
            let guard = match self.rendered.read() {
                Ok(slot) => slot,
                Err(poisoned) => poisoned.into_inner(),
            };
            match guard.as_ref()? {
                SnapshotEntry::PreRendered(rendered) => return Some(rendered.clone()),
                SnapshotEntry::Deferred {
                    generation,
                    input,
                    rendered_at,
                    text,
                    json,
                } => {
                    if let (Some(text), Some(json)) = (text.as_ref(), json.as_ref()) {
                        return Some(RenderedMetrics {
                            text: text.clone(),
                            json: json.clone(),
                            rendered_at: *rendered_at,
                        });
                    }
                    (
                        *generation,
                        Arc::clone(input),
                        *rendered_at,
                        text.clone(),
                        json.clone(),
                    )
                }
            }
        };
        let (generation, input, rendered_at, cached_text, cached_json) = missing;
        let text = cached_text.unwrap_or_else(|| input.render_prometheus());
        let json = cached_json.unwrap_or_else(|| input.render_json_string());
        let mut guard = match self.rendered.write() {
            Ok(slot) => slot,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(SnapshotEntry::Deferred {
            generation: current,
            text: slot_text,
            json: slot_json,
            ..
        }) = guard.as_mut()
        {
            if *current == generation {
                if slot_text.is_none() {
                    *slot_text = Some(text.clone());
                }
                if slot_json.is_none() {
                    *slot_json = Some(json.clone());
                }
            }
        }
        Some(RenderedMetrics {
            text,
            json,
            rendered_at,
        })
    }

    /// Render the single format a `/metrics` scrape asked for, splicing active
    /// Engram residency counters onto cached deferred JSON without DOM
    /// re-parsing while preserving pre-rendered JSON validation for fault tests.
    fn render_for_scrape(
        &self,
        json: bool,
        resident: crate::engram_resident::EngramResidentCounters,
    ) -> Option<std::result::Result<String, String>> {
        let miss = {
            let guard = match self.rendered.read() {
                Ok(slot) => slot,
                Err(poisoned) => poisoned.into_inner(),
            };
            match guard.as_ref()? {
                SnapshotEntry::PreRendered(rendered) => {
                    return Some(render_prerendered_scrape(rendered, json, resident));
                }
                SnapshotEntry::Deferred {
                    generation,
                    input,
                    text,
                    json: cached_json,
                    ..
                } => {
                    if json {
                        if let Some(base) = cached_json.as_ref() {
                            return Some(Ok(append_resident_json_str(base, resident)));
                        }
                    } else if let Some(base) = text.as_ref() {
                        return Some(Ok(append_resident_text_str(base, resident)));
                    }
                    (*generation, Arc::clone(input))
                }
            }
        };
        let (generation, input) = miss;
        let base = if json {
            input.render_json_string()
        } else {
            input.render_prometheus()
        };
        {
            let mut guard = match self.rendered.write() {
                Ok(slot) => slot,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some(SnapshotEntry::Deferred {
                generation: current,
                text,
                json: cached_json,
                ..
            }) = guard.as_mut()
            {
                if *current == generation {
                    if json {
                        if cached_json.is_none() {
                            *cached_json = Some(base.clone());
                        }
                    } else if text.is_none() {
                        *text = Some(base.clone());
                    }
                }
            }
        }
        if json {
            Some(Ok(append_resident_json_owned(base, resident)))
        } else {
            Some(Ok(append_resident_text_owned(base, resident)))
        }
    }
}

fn render_prerendered_scrape(
    rendered: &RenderedMetrics,
    json: bool,
    resident: crate::engram_resident::EngramResidentCounters,
) -> std::result::Result<String, String> {
    if !resident.active {
        Ok(if json {
            rendered.json.clone()
        } else {
            rendered.text.clone()
        })
    } else if json {
        let mut value: serde_json::Value =
            serde_json::from_str(&rendered.json).map_err(|error| error.to_string())?;
        crate::engram_resident::insert_json(&mut value, resident);
        Ok(value.to_string())
    } else {
        Ok(append_resident_text_str(&rendered.text, resident))
    }
}

fn append_resident_text_str(
    base: &str,
    resident: crate::engram_resident::EngramResidentCounters,
) -> String {
    if !resident.active {
        return base.to_owned();
    }
    let mut text = String::with_capacity(base.len() + 1024);
    text.push_str(base);
    crate::engram_resident::append_text(&mut text, resident);
    text
}

fn append_resident_text_owned(
    mut base: String,
    resident: crate::engram_resident::EngramResidentCounters,
) -> String {
    if resident.active {
        crate::engram_resident::append_text(&mut base, resident);
    }
    base
}

fn append_resident_json_str(
    base: &str,
    resident: crate::engram_resident::EngramResidentCounters,
) -> String {
    if !resident.active {
        return base.to_owned();
    }
    if let Some(prefix) = base.strip_suffix('}') {
        let mut out = String::with_capacity(base.len() + 512);
        out.push_str(prefix);
        crate::engram_resident::append_json_fields(&mut out, prefix.len() > 1, resident);
        out.push('}');
        return out;
    }
    base.to_owned()
}

fn append_resident_json_owned(
    mut base: String,
    resident: crate::engram_resident::EngramResidentCounters,
) -> String {
    if !resident.active {
        return base;
    }
    if base.ends_with('}') {
        base.pop();
        let has_existing = base.len() > 1;
        crate::engram_resident::append_json_fields(&mut base, has_existing, resident);
        base.push('}');
    }
    base
}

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
    /// this transparently; the front must
    /// hand dispatch the decoded bytes and keep the next pipelined request.
    Chunked,
}

/// Incremental chunked-body decoder. `pos` is an absolute offset into
/// [`RequestReader::buf`], so a chunk boundary and a socket read boundary are
/// independent. Consumed chunks are periodically compacted out of `buf` while
/// `raw_consumed` preserves the exact raw-encoded byte count against
/// `MAX_REQUEST_BODY_BYTES`.
#[derive(Debug)]
struct ChunkedBody {
    pos: usize,
    /// Offset in `buf` where the encoded body starts (0 once compacted).
    body_start: usize,
    /// Raw encoded body bytes already compacted out of `buf`.
    raw_consumed: usize,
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
/// official `DefaultBodyLimit` applies.
#[derive(Debug)]
pub(super) struct RequestReader {
    buf: Vec<u8>,
    /// Dedicated body buffer for `Content-Length` framing once headers are
    /// parsed, avoiding multi-MiB `copy_within` memmoves and pipelined drains.
    body: Vec<u8>,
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
            body: Vec::new(),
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
            if let Some(BodyFraming::Length(want)) = self.framing {
                let need = want.saturating_sub(self.body.len());
                let take = need.min(bytes.len());
                if take > 0 {
                    self.body.extend_from_slice(&bytes[..take]);
                }
                if take < bytes.len() {
                    self.buf.extend_from_slice(&bytes[take..]);
                }
            } else {
                self.buf.extend_from_slice(bytes);
            }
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
            if let Some(offset) = find_header_end(&self.buf[start..]) {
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
        let Self {
            buf,
            chunked,
            request,
            ..
        } = self;
        let state = chunked.as_mut().expect("chunked framing state");
        if state.done {
            return Ok(());
        }
        // The encoded body shares the official 32 MiB `DefaultBodyLimit`.
        if state
            .raw_consumed
            .saturating_add(buf.len().saturating_sub(state.body_start))
            > MAX_REQUEST_BODY_BYTES
        {
            return Err(anyhow::Error::new(MalformedRead {
                path: request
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
                            path: request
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
                        path: request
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
                        path: request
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
                            path: request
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
                        path: request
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
                // `from_str_radix` accepts a leading `+`; RFC 9112 §7.1 allows
                // only HEXDIG, and hyper refuses the sign.
                if size.is_empty() || !size.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                    anyhow::bail!("invalid chunk size: {line:?}");
                }
                let size = usize::from_str_radix(size, 16)
                    .map_err(|_| anyhow::anyhow!("invalid chunk size: {line:?}"))?;
                if size > MAX_REQUEST_BODY_BYTES {
                    return Err(anyhow::Error::new(MalformedRead {
                        path: request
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
                    path: request
                        .as_ref()
                        .map(|(_, path, _, _)| path.split('?').next().unwrap_or(path).to_string())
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
            // Periodically compact already-decoded raw bytes so a multi-MiB
            // chunked body never holds both 32 MiB raw + 32 MiB decoded or
            // drains 32 MiB at request completion.
            if state.pos >= 64 * 1024 {
                let drop_len = state.pos;
                let body_dropped = drop_len.saturating_sub(state.body_start);
                state.raw_consumed = state.raw_consumed.saturating_add(body_dropped);
                state.body_start = state.body_start.saturating_sub(drop_len);
                buf.drain(..drop_len);
                state.pos = 0;
                state.line_scanned = 0;
            }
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
        let body_start = header_end.saturating_add(4);
        self.framing = Some(if chunked {
            BodyFraming::Chunked
        } else {
            let avail = self.buf.len().saturating_sub(body_start);
            let take = avail.min(want);
            if avail == want {
                // Single-read complete request with no pipelined bytes: reuse
                // `self.buf` directly without an extra body allocation.
                if want > 0 {
                    self.buf.copy_within(body_start..body_start + want, 0);
                    self.buf.truncate(want);
                    self.body = std::mem::take(&mut self.buf);
                } else {
                    self.buf.clear();
                    self.body.clear();
                }
            } else {
                // Multi-read body or pipelined bytes present: stream subsequent
                // body reads directly into `self.body` so completion is O(1)
                // with zero multi-MiB memmove or pipelined body clone.
                let mut body = Vec::with_capacity(want.min(1 << 20));
                if take > 0 {
                    body.extend_from_slice(&self.buf[body_start..body_start + take]);
                }
                self.body = body;
                if avail <= want {
                    self.buf.clear();
                } else {
                    self.buf.drain(..body_start + take);
                }
            }
            BodyFraming::Length(want)
        });
        if chunked {
            self.chunked = Some(ChunkedBody {
                pos: body_start,
                body_start,
                raw_consumed: 0,
                line_scanned: body_start,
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
        if self.header_end.is_none() {
            return false;
        }
        match self.framing {
            Some(BodyFraming::Length(want)) => self.body.len() >= want,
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
        let _header_end = self.header_end?;
        let (method, path, _, head) = self.request.take()?;
        let (body, consumed) = match self.framing? {
            BodyFraming::Length(_) => (std::mem::take(&mut self.body), 0),
            BodyFraming::Chunked => {
                let state = self.chunked.take()?;
                (state.decoded, state.pos)
            }
        };
        if consumed > 0 {
            self.buf.drain(..consumed);
        }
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
        if let Some((_, _, _, head)) = &self.request {
            super::WaveTag::parse(head)
        } else {
            super::WaveTag::parse_bytes(&self.buf)
        }
    }
}

/// Offset of the next `\r\n\r\n` header terminator in `bytes`.
fn find_header_end(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 4 {
        return None;
    }
    let mut i = 0;
    while i + 4 <= bytes.len() {
        let rel = bytes[i..bytes.len() - 3].iter().position(|&b| b == b'\r')?;
        let pos = i + rel;
        if &bytes[pos..pos + 4] == b"\r\n\r\n" {
            return Some(pos);
        }
        i = pos + 1;
    }
    None
}

/// Offset of the next `\r\n` in `bytes`, or `None` when only a partial
/// terminator is buffered.
fn find_crlf(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 2 {
        return None;
    }
    let mut i = 0;
    while i + 2 <= bytes.len() {
        let rel = bytes[i..bytes.len() - 1].iter().position(|&b| b == b'\r')?;
        let pos = i + rel;
        if bytes[pos + 1] == b'\n' {
            return Some(pos);
        }
        i = pos + 1;
    }
    None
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
    #[cfg(test)]
    accepted_at: Instant,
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
    /// The drain this front publishes on `/health` and refuses new requests
    /// for (`serve/drain.rs`). Injected so a front test drains its own state.
    pub(super) drain: &'static super::drain::Drain,
    /// This boot's self-test state. `None` on every fixture and on a
    /// `--self-test off` boot; a public front closes its generation gate while
    /// the state is armed.
    pub(super) self_test: Option<std::sync::Arc<super::self_test::SelfTest>>,
}

/// Whether this front is a public one. A rank front of a same-process world
/// sits behind the world front, which owns the drain gate, the admin route and
/// the health state fields; the rank bodies stay comparable without them.
fn public_front() -> bool {
    crate::rank_group::installed().is_none()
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

#[cfg(test)]
std::thread_local! {
    /// Supply the age at a deadline check, after the front has processed this turn's bytes.
    pub(super) static TEST_READ_AGE: std::cell::Cell<Option<fn(&RequestReader) -> Duration>> =
        const { std::cell::Cell::new(None) };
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

    let mut fds: Vec<libc::pollfd> = Vec::new();
    let mut slot_at: Vec<usize> = Vec::new();
    let mut ready_slots: Vec<usize> = Vec::new();

    loop {
        // SIGINT stops the front: no new connection is parsed or handed off.
        // `serve`'s dispatch loop answers every lane already handed to it.
        if crate::serve::shutdown::requested() {
            refuse_unfinished_reads(&mut slots);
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
        fds.clear();
        slot_at.clear();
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
        // A scripted read age only changes when the socket makes progress.
        #[cfg(test)]
        let timeout = if TEST_READ_AGE.get().is_some() {
            -1
        } else {
            timeout
        };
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
        ready_slots.clear();
        for (position, index) in slot_at.iter().enumerate() {
            if fds[position + 1].revents != 0 {
                ready_slots.push(*index);
            }
        }
        if !ready_slots.is_empty() {
            let turn_rotation = rotation;
            rotation = rotation.wrapping_add(1);
            for position in rotated_order(ready_slots.len(), turn_rotation) {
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
            #[cfg(test)]
            let now = TEST_READ_AGE.with(|age| match (age.get(), slot.as_ref()) {
                (Some(age), Some(slot)) => slot.accepted_at + age(&slot.reader),
                _ => now,
            });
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
        .or_else(|| admin_response(method, path, headers, config))
}

/// The front's own answer to `POST /admin/drain` (`serve/drain.rs`). Answered
/// here, like `/health`, so it never queues behind the wave it is draining.
fn admin_response(method: &str, path: &str, headers: &str, config: &FrontConfig) -> Option<String> {
    if path.split('?').next().unwrap_or(path) != super::drain::ADMIN_PATH || !public_front() {
        return None;
    }
    let answer = config
        .drain
        .admin(method, super::header_value(headers, "authorization"));
    Some(super::drain::http_response(
        &answer,
        &config.cors_block(headers),
    ))
}

/// The front's own answer to `GET /internal/lane`.
///
/// The world front reads a finished lane's completion record as soon as that
/// lane's relay returns, so the record must be readable while the dispatch
/// loop is still inside the wave. The route is the same shape `/internal/lane`
/// serves from dispatch (`serve/handle.rs`): `?stamps=a,b` answers one digest
/// over exactly those records, `?stamp=a` one lane's record. Only digests and
/// counts cross this surface, never token ids.
fn push_json_str(out: &mut String, s: &str) {
    if s.as_bytes()
        .iter()
        .all(|&b| b >= 0x20 && b != b'"' && b != b'\\')
    {
        out.push('"');
        out.push_str(s);
        out.push('"');
    } else if let Ok(escaped) = serde_json::to_string(s) {
        out.push_str(&escaped);
    }
}

fn lane_witness_response(
    method: &str,
    path: &str,
    headers: &str,
    config: &FrontConfig,
) -> Option<String> {
    use std::fmt::Write as _;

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
    let mut body_buf = String::new();
    let (status, body): (&str, &str) = if let Some(stamps) = super::query_value(query, "stamps") {
        let stamps: Vec<&str> = if stamps.is_empty() {
            Vec::new()
        } else {
            stamps.split(',').collect()
        };
        match super::cohort_witness_digest(&config.lane_witness, &stamps) {
            Some((digest, exact)) => {
                body_buf.reserve(48 + digest.len());
                let _ = write!(
                    body_buf,
                    "{{\"lanes\":{},\"exact\":{exact},\"digest\":",
                    stamps.len()
                );
                push_json_str(&mut body_buf, &digest);
                body_buf.push('}');
                ("200 OK", body_buf.as_str())
            }
            None => ("404 Not Found", "{\"error\":\"no cohort record\"}"),
        }
    } else {
        match super::query_value(query, "stamp").and_then(|stamp| config.lane_witness.lookup(stamp))
        {
            Some(record) => {
                body_buf.reserve(64 + record.digest.len());
                let _ = write!(
                    body_buf,
                    "{{\"tokens\":{},\"usage\":{},\"exact\":{},\"digest\":",
                    record.tokens, record.usage, record.exact
                );
                push_json_str(&mut body_buf, &record.digest);
                body_buf.push('}');
                ("200 OK", body_buf.as_str())
            }
            None => ("404 Not Found", "{\"error\":\"no lane record\"}"),
        }
    };
    let cors = config.cors_block(headers);
    let mut response = String::with_capacity(128 + cors.len() + if head { 0 } else { body.len() });
    let _ = write!(
        response,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n{cors}\r\n{}",
        body.len(),
        if head { "" } else { body }
    );
    Some(response)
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
    // The Engram residency series is the one counter that moves without a
    // wave: the boot's page-cache pass runs on its own thread between
    // requests. It is therefore not part of the published snapshot and is
    // filled in here, from the live pass, so a scrape during a warm sees the
    // progress. Every other series stays byte-for-byte the dispatch thread's,
    // and a boot without a warm appends nothing.
    let body = match config.metrics_snapshot.render_for_scrape(json, resident)? {
        Ok(body) => body,
        Err(error) => {
            // A queued scrape would be a silent fallback; say the snapshot
            // is unusable instead of turning the scrape into a request.
            serve_err!("[  warn  ] metrics: the published JSON snapshot does not parse: {error}");
            let body = "metrics snapshot unavailable\n";
            return Some(format!(
                "HTTP/1.1 500 Internal Server Error\r\nContent-Type: text/plain\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                if head { "" } else { body }
            ));
        }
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
    let cors = config.cors_block(headers);
    let context_dead = config.context_dead.load(Ordering::Acquire);
    let ok_body = || {
        let graphs = config.graphs_ready.report();
        match resident {
            Some(resident) => {
                super::health_ok_body_with_self_test(resident, graphs, config.self_test.as_deref())
            }
            None => super::health_ok_body_self_test(graphs, config.self_test.as_deref()),
        }
    };
    // Readiness stays false while the self-test gate refuses generation.
    // Shutdown and a dead context take precedence; a drain keeps its own 503.
    let starting = super::self_test::health_answer(config.self_test.as_deref());
    if public_front() {
        if let Some(answer) = starting.as_ref() {
            if !crate::serve::shutdown::requested() && !context_dead && !config.drain.draining() {
                return Some(super::drain::http_response(answer, &cors));
            }
        }
        let answer = config.drain.health(context_dead, ok_body);
        return Some(super::drain::http_response(&answer, &cors));
    }
    let (status, body) = if crate::serve::shutdown::requested() {
        (
            "503 Service Unavailable",
            crate::serve::shutdown::health_body(),
        )
    } else if context_dead {
        (
            "503 Service Unavailable",
            super::health_unavailable_body().to_string(),
        )
    } else if let Some(answer) = starting {
        ("503 Service Unavailable", answer.body)
    } else {
        ("200 OK", ok_body())
    };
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
        let _ = stream.set_nodelay(true);
        let Some(permit) = config.limit.try_acquire() else {
            rejects.connection(stream);
            continue;
        };
        let _ = stream.set_write_timeout(Some(STREAM_WRITE_TIMEOUT));
        CONNECTIONS_ACTIVE.fetch_add(1, Ordering::AcqRel);
        let accepted_at = Instant::now();
        slots.push(Some(FrontSlot {
            stream: Some(stream),
            reader: RequestReader::new(),
            deadline: accepted_at + config.read_timeout,
            #[cfg(test)]
            accepted_at,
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
    if refuse_draining(&mut stream, &request, config) {
        return false;
    }
    // A direct boot's public front is the gate the self-test driver talks
    // through. A rank front of a same-process world sits behind the world
    // front, whose accept loop owns the same gate, so it does not refuse.
    if public_front() {
        if let Some(response) = crate::serve::self_test::refusal(
            config.self_test.as_deref(),
            &request.0,
            &request.1,
            &request.3,
        ) {
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
            let _ = stream.shutdown(std::net::Shutdown::Both);
            return false;
        }
    }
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

/// Answer every connection whose request was still being read when the stop
/// began with the typed `503 server_shutdown`, never a bare close: a client
/// that connected and has not finished sending (a silent connect, a stalled
/// body) was never admitted, so the stop is its whole answer. The request's
/// route may not be known yet, so the body is the OpenAI envelope the world
/// front writes for the same case. Only a public front answers: a rank
/// front's peer is the world front, which answers its own client. Each write
/// is bounded by the reject pool's 200 ms.
fn refuse_unfinished_reads(slots: &mut Vec<Option<FrontSlot>>) {
    if !public_front() {
        return;
    }
    for mut slot in slots.drain(..).flatten() {
        let Some(mut stream) = slot.stream.take() else {
            continue;
        };
        if stream.set_nonblocking(false).is_err() {
            continue;
        }
        let _ = stream.set_write_timeout(Some(REJECT_WRITE_TIMEOUT));
        write_shutdown(&mut stream, WireProtocol::Chat, "");
        let _ = stream.shutdown(std::net::Shutdown::Both);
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

/// Answer a new request on a draining public front with `503 server_draining`
/// and `Retry-After`, synchronously, before it takes a pending slot. Returns
/// whether the request was refused.
///
/// The request has been read whole, so this is the only answer it gets; the
/// caller already set the socket's write bound. A rank front of a world never
/// refuses (see [`public_front`]): the world front already admitted the lane.
fn refuse_draining(stream: &mut TcpStream, request: &HttpRequest, config: &FrontConfig) -> bool {
    if !config.drain.refuses(&request.1) || !public_front() {
        return false;
    }
    let protocol = WireProtocol::from_path(request.1.split('?').next().unwrap_or(&request.1));
    let cors = config.cors_block(&request.3);
    let response = super::drain::refusal_response(config.drain, protocol, &cors);
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
    let _ = stream.shutdown(std::net::Shutdown::Both);
    true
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
    if refuse_draining(&mut stream, &request, config) {
        return false;
    }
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
#[rustfmt::skip]
mod tests;
