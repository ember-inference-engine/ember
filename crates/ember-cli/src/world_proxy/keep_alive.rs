//! RFC 9112 HTTP/1.1 persistent connection (`Keep-Alive`) framing and socket
//! recycling at the client-facing `world_proxy` edge.
//!
//! Loopback traffic between `world_proxy` and the local rank fronts stays
//! `Connection: close` so rank-side framing, witness comparisons, and capture
//! records remain unchanged. At the public client edge (serving HTTP proxies
//! such as Squid and pooled HTTP/1.1 clients such as Node `undici`, `curl`,
//! `httpx`, and `reqwest`):
//!
//! - Clients negotiating HTTP/1.1 without `Connection: close` (or HTTP/1.0
//!   with `Connection: keep-alive`) receive `Connection: keep-alive` +
//!   `Keep-Alive: timeout=60` on clean length-delimited replies and
//!   `Transfer-Encoding: chunked` + `Connection: keep-alive` on streamed DP-EP
//!   SSE / NDJSON replies.
//! - Once a reply completes cleanly (and, for DP-EP lanes, strictly after
//!   `DpLaneLease` and `WarmSessionMark` have settled), the live client
//!   `TcpStream` returns to `world-accept-io` (`AcceptReader`) with zero extra
//!   threads.
//! - Clean idle EOF, idle timeout, or server shutdown on a recycled socket
//!   closes silently without emitting an unsolicited `400` or `503` (RFC 9112
//!   §9.8).
//! - Any upstream truncation, mid-stream error, or `Connection: close` client
//!   falls back to closing the socket without a terminating `0\r\n\r\n` chunk.

#[cfg(target_os = "linux")]
use std::net::TcpStream;
#[cfg(target_os = "linux")]
use std::sync::Arc;

#[cfg(target_os = "linux")]
use crate::rank_group::RankWorld;

#[cfg(target_os = "linux")]
use super::accept_mux::AcceptHttpJob;
#[cfg(target_os = "linux")]
use super::admission::{AcceptedConnections, HeadArrivals, IncomingSink};
use super::wire::find_header_end;
#[cfg(target_os = "linux")]
use super::MAX_HEADER;

use std::sync::atomic::{AtomicU64, Ordering};

/// Client connections returned to the poll front for another request after a
/// clean keep-alive reply (#2656).
static KEEP_ALIVE_REUSED_TOTAL: AtomicU64 = AtomicU64::new(0);
/// Keep-alive connections closed at the world front edge instead of being
/// reused: idle EOF/timeout, shutdown/abort, or a failed recycle (#2656).
static KEEP_ALIVE_CONNECTIONS_CLOSED_TOTAL: AtomicU64 = AtomicU64::new(0);

/// Point-in-time world-proxy keep-alive counters for `/metrics` and `/health`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct KeepAliveMetricsSnapshot {
    pub(crate) reused_total: u64,
    pub(crate) connections_closed_total: u64,
}

/// Snapshot the process-wide keep-alive reuse/close counters.
pub(crate) fn keep_alive_metrics_snapshot() -> KeepAliveMetricsSnapshot {
    KeepAliveMetricsSnapshot {
        reused_total: KEEP_ALIVE_REUSED_TOTAL.load(Ordering::Relaxed),
        connections_closed_total: KEEP_ALIVE_CONNECTIONS_CLOSED_TOTAL.load(Ordering::Relaxed),
    }
}

/// Count one clean keep-alive socket requeued for a follow-up request.
pub(crate) fn note_keep_alive_reused() {
    KEEP_ALIVE_REUSED_TOTAL.fetch_add(1, Ordering::Relaxed);
}

/// Count one keep-alive connection closed at the public edge.
pub(crate) fn note_keep_alive_connection_closed() {
    KEEP_ALIVE_CONNECTIONS_CLOSED_TOTAL.fetch_add(1, Ordering::Relaxed);
}

/// Advertised `Keep-Alive: timeout=<secs>` value; matches `CLIENT_READ_TIMEOUT`.
pub(super) const KEEP_ALIVE_TIMEOUT_SECS: u64 = 60;

/// Decide whether the client negotiated a persistent HTTP connection per
/// RFC 9112 §9.3:
/// - Any `Connection` header token matching `close` (ASCII case-insensitive)
///   disables persistence.
/// - `HTTP/1.1` persists by default unless `close` was sent.
/// - `HTTP/1.0` persists only when an explicit `keep-alive` token was sent.
pub(super) fn request_wants_keep_alive(http_version: &str, headers: &[(String, String)]) -> bool {
    let mut saw_close = false;
    let mut saw_keep_alive = false;
    for (name, value) in headers {
        if !name.eq_ignore_ascii_case("connection") {
            continue;
        }
        for token in value.split(',') {
            let token = token.trim();
            if token.eq_ignore_ascii_case("close") {
                saw_close = true;
            } else if token.eq_ignore_ascii_case("keep-alive") {
                saw_keep_alive = true;
            }
        }
    }
    if saw_close {
        return false;
    }
    if http_version.eq_ignore_ascii_case("HTTP/1.1") {
        true
    } else if http_version.eq_ignore_ascii_case("HTTP/1.0") {
        saw_keep_alive
    } else {
        false
    }
}

/// Whether `status` may safely keep a persistent HTTP/1.1 connection open
/// once its message framing is exact. Connection-level framing errors (`400`,
/// `413`) and upstream/world failures (`502`, `503`, `504`) always close cleanly.
#[inline]
fn status_allows_keep_alive(status: u16) -> bool {
    !matches!(status, 400 | 413 | 502 | 503 | 504) && (100..600).contains(&status)
}

#[inline]
fn status_has_no_body(status: u16) -> bool {
    (100..200).contains(&status) || status == 204 || status == 304
}

struct ParsedHeadMeta {
    status: u16,
    content_length: Option<usize>,
    has_transfer_encoding: bool,
}

fn parse_response_head_meta(head: &str) -> Option<ParsedHeadMeta> {
    let mut lines = head.split("\r\n");
    let status_line = lines.next()?;
    let mut parts = status_line.split_ascii_whitespace();
    let version = parts.next()?;
    if !matches!(version, "HTTP/1.1" | "HTTP/1.0") {
        return None;
    }
    let status: u16 = parts.next()?.parse().ok()?;
    let mut content_length: Option<usize> = None;
    let mut has_transfer_encoding = false;
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let (name, value) = line.split_once(':')?;
        let name = name.trim();
        let value = value.trim();
        if name.eq_ignore_ascii_case("transfer-encoding") {
            has_transfer_encoding = true;
        } else if name.eq_ignore_ascii_case("content-length") {
            let parsed: usize = value.parse().ok()?;
            if let Some(prev) = content_length {
                if prev != parsed {
                    return None;
                }
            } else {
                content_length = Some(parsed);
            }
        }
    }
    Some(ParsedHeadMeta {
        status,
        content_length,
        has_transfer_encoding,
    })
}

fn write_rewritten_head(head: &str, chunked: bool, out: &mut Vec<u8>) {
    let mut lines = head.split("\r\n");
    if let Some(status_line) = lines.next() {
        out.extend_from_slice(status_line.as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    for line in lines {
        if line.is_empty() {
            continue;
        }
        if let Some((name, _)) = line.split_once(':') {
            let name = name.trim();
            if name.eq_ignore_ascii_case("connection") || name.eq_ignore_ascii_case("keep-alive") {
                continue;
            }
        }
        out.extend_from_slice(line.as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    if chunked {
        out.extend_from_slice(b"Transfer-Encoding: chunked\r\n");
    }
    out.extend_from_slice(b"Connection: keep-alive\r\nKeep-Alive: timeout=");
    crate::serve::write_u64_ascii(out, KEEP_ALIVE_TIMEOUT_SECS);
    out.extend_from_slice(b"\r\n\r\n");
}

/// Rewrite a complete buffered HTTP response (`raw`) to advertise
/// `Connection: keep-alive` + `Keep-Alive: timeout=60` when its framing is
/// exact and its status permits socket reuse.
///
/// Returns `None` (fail closed → caller writes `raw` verbatim with
/// `Connection: close` and drops the socket) for malformed heads, `400`/`413`/
/// `502`/`503`, chunked/unframed bodies, or any `Content-Length` mismatch.
pub(super) fn rewrite_buffered_response(raw: &[u8], is_head: bool) -> Option<Vec<u8>> {
    let header_end = find_header_end(raw)?;
    let head = std::str::from_utf8(&raw[..header_end]).ok()?;
    let meta = parse_response_head_meta(head)?;
    if !status_allows_keep_alive(meta.status) || meta.has_transfer_encoding {
        return None;
    }
    let body = &raw[header_end + 4..];
    if is_head || status_has_no_body(meta.status) {
        if !body.is_empty() {
            return None;
        }
    } else if meta.content_length != Some(body.len()) {
        return None;
    }
    let mut out = Vec::with_capacity(raw.len() + 48);
    write_rewritten_head(head, false, &mut out);
    out.extend_from_slice(body);
    Some(out)
}

/// Handle held by a live keep-alive request so its socket can return to
/// `world-accept-io` (`AcceptReader`) once the reply completes cleanly.
#[cfg(target_os = "linux")]
#[derive(Clone)]
pub(super) struct KeepAliveRecycler {
    pub(super) ports: Vec<u16>,
    pub(super) world: Arc<RankWorld>,
    pub(super) sink: IncomingSink,
    pub(super) heads: Option<Arc<HeadArrivals>>,
    pub(super) connections: Arc<AcceptedConnections>,
    pub(super) initial_bytes: Vec<u8>,
    #[cfg(test)]
    pub(super) initial_cohort: Option<Arc<super::cohort_gate::CohortGate>>,
}

#[cfg(target_os = "linux")]
impl KeepAliveRecycler {
    /// Return a clean client `TcpStream` to `AcceptReader` for the next
    /// HTTP/1.1 request. Returns `true` if re-queued; silently closes the
    /// socket and returns `false` if shutting down, aborted, or stopping.
    pub(super) fn recycle(self, stream: TcpStream) -> bool {
        if crate::serve::shutdown::requested() || self.world.abort_reason().is_some() {
            note_keep_alive_connection_closed();
            return false;
        }
        let guard = self.connections.track(&stream);
        let job = AcceptHttpJob {
            stream,
            ports: self.ports,
            world: self.world,
            sink: self.sink,
            heads: self.heads,
            guard,
            connections: Arc::clone(&self.connections),
            reused: true,
            initial_bytes: self.initial_bytes,
            #[cfg(test)]
            initial_cohort: self.initial_cohort,
        };
        if self.connections.reader.submit(job).is_ok() {
            note_keep_alive_reused();
            true
        } else {
            note_keep_alive_connection_closed();
            false
        }
    }
}

/// Output of one [`KeepAliveRelayEncoder::encode`] step.
#[cfg(target_os = "linux")]
pub(super) enum EncodedWire<'a> {
    /// Need more header bytes before any client bytes can be written.
    NeedMore,
    /// Zero-copy pass-through of the caller's upstream slice (`FixedBody` or
    /// `PassthroughClose`).
    Direct(&'a [u8]),
    /// Encoded bytes written into the caller's scratch `out` buffer (rewritten
    /// header block or chunked SSE frame).
    Buffered,
}

#[cfg(target_os = "linux")]
enum RelayEncodeState {
    ReadingHead { head_buf: Vec<u8> },
    FixedBody { expected: usize, received: usize },
    ChunkedBody,
    PassthroughClose,
}

/// Incremental HTTP/1.1 keep-alive response framer for relayed DP-EP lanes.
///
/// - Fixed-length responses (`Content-Length: N` or `204`/`304`): rewrites
///   `Connection: close` → `Connection: keep-alive` + `Keep-Alive: timeout=60`
///   and passes all body slices through zero-copy while verifying exact byte
///   count before allowing socket reuse.
/// - Unframed `200 OK` streaming responses (`text/event-stream`, NDJSON):
///   rewrites `Connection: close` → `Transfer-Encoding: chunked` +
///   `Connection: keep-alive` + `Keep-Alive: timeout=60`, wraps each read
///   slice in `<hex>\r\n<bytes>\r\n`, and emits the terminating `0\r\n\r\n`
///   only on clean upstream completion.
/// - Any unexpected/error header falls back to `PassthroughClose` (raw bytes
///   verbatim, close socket at EOF).
#[cfg(target_os = "linux")]
pub(super) struct KeepAliveRelayEncoder {
    state: RelayEncodeState,
    is_head_request: bool,
}

#[cfg(target_os = "linux")]
impl KeepAliveRelayEncoder {
    pub(super) fn new(is_head_request: bool) -> Self {
        Self {
            state: RelayEncodeState::ReadingHead {
                head_buf: Vec::with_capacity(512),
            },
            is_head_request,
        }
    }

    /// Encode one slice of raw upstream rank bytes for the client socket.
    /// When [`EncodedWire::Buffered`] is returned, the encoded wire bytes sit
    /// in `out` (which is cleared and filled by this call).
    pub(super) fn encode<'a>(&mut self, input: &'a [u8], out: &mut Vec<u8>) -> EncodedWire<'a> {
        if input.is_empty() {
            return EncodedWire::NeedMore;
        }
        match &mut self.state {
            RelayEncodeState::PassthroughClose => EncodedWire::Direct(input),
            RelayEncodeState::FixedBody { received, .. } => {
                *received = received.saturating_add(input.len());
                EncodedWire::Direct(input)
            }
            RelayEncodeState::ChunkedBody => {
                out.clear();
                append_chunk_frame(input, out);
                EncodedWire::Buffered
            }
            RelayEncodeState::ReadingHead { head_buf } => {
                let scan_from = head_buf.len().saturating_sub(3);
                head_buf.extend_from_slice(input);
                let Some(rel) = find_header_end(&head_buf[scan_from..]) else {
                    if head_buf.len() > MAX_HEADER {
                        out.clear();
                        out.extend_from_slice(head_buf);
                        self.state = RelayEncodeState::PassthroughClose;
                        return EncodedWire::Buffered;
                    }
                    return EncodedWire::NeedMore;
                };
                let header_end = scan_from + rel;
                let head_owned = std::mem::take(head_buf);
                let prefix = &head_owned[header_end + 4..];
                let Some(head_str) = std::str::from_utf8(&head_owned[..header_end]).ok() else {
                    out.clear();
                    out.extend_from_slice(&head_owned);
                    self.state = RelayEncodeState::PassthroughClose;
                    return EncodedWire::Buffered;
                };
                let Some(meta) = parse_response_head_meta(head_str) else {
                    out.clear();
                    out.extend_from_slice(&head_owned);
                    self.state = RelayEncodeState::PassthroughClose;
                    return EncodedWire::Buffered;
                };
                if !status_allows_keep_alive(meta.status) || meta.has_transfer_encoding {
                    out.clear();
                    out.extend_from_slice(&head_owned);
                    self.state = RelayEncodeState::PassthroughClose;
                    return EncodedWire::Buffered;
                }
                if self.is_head_request || status_has_no_body(meta.status) {
                    if !prefix.is_empty() {
                        out.clear();
                        out.extend_from_slice(&head_owned);
                        self.state = RelayEncodeState::PassthroughClose;
                        return EncodedWire::Buffered;
                    }
                    out.clear();
                    write_rewritten_head(head_str, false, out);
                    self.state = RelayEncodeState::FixedBody {
                        expected: 0,
                        received: 0,
                    };
                    return EncodedWire::Buffered;
                }
                if let Some(expected) = meta.content_length {
                    out.clear();
                    write_rewritten_head(head_str, false, out);
                    out.extend_from_slice(prefix);
                    self.state = RelayEncodeState::FixedBody {
                        expected,
                        received: prefix.len(),
                    };
                    return EncodedWire::Buffered;
                }
                if meta.status == 200 {
                    out.clear();
                    write_rewritten_head(head_str, true, out);
                    if !prefix.is_empty() {
                        append_chunk_frame(prefix, out);
                    }
                    self.state = RelayEncodeState::ChunkedBody;
                    return EncodedWire::Buffered;
                }
                out.clear();
                out.extend_from_slice(&head_owned);
                self.state = RelayEncodeState::PassthroughClose;
                EncodedWire::Buffered
            }
        }
    }

    /// True if the framed response reached a clean, keep-alive-safe boundary
    /// at upstream EOF (exact `Content-Length` match, or active `ChunkedBody`
    /// awaiting the terminal `0\r\n\r\n`).
    pub(super) fn can_finish_cleanly(&self) -> bool {
        match self.state {
            RelayEncodeState::FixedBody { expected, received } => received == expected,
            RelayEncodeState::ChunkedBody => true,
            RelayEncodeState::ReadingHead { .. } | RelayEncodeState::PassthroughClose => false,
        }
    }

    /// True when the response is chunk-encoded and needs the final
    /// `0\r\n\r\n` terminator written before recycling the socket.
    pub(super) fn needs_chunk_terminator(&self) -> bool {
        matches!(self.state, RelayEncodeState::ChunkedBody)
    }
}

#[cfg(target_os = "linux")]
fn append_chunk_frame(data: &[u8], out: &mut Vec<u8>) {
    use std::io::Write as _;
    out.reserve(data.len() + 24);
    let _ = write!(out, "{:x}\r\n", data.len());
    out.extend_from_slice(data);
    out.extend_from_slice(b"\r\n");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_wants_keep_alive_matches_rfc9112_negotiation() {
        let h = |pairs: &[(&str, &str)]| -> Vec<(String, String)> {
            pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect()
        };

        // HTTP/1.1 persists by default, unless `close` token is present.
        assert!(request_wants_keep_alive("HTTP/1.1", &h(&[])));
        assert!(request_wants_keep_alive(
            "HTTP/1.1",
            &h(&[("Connection", "keep-alive")])
        ));
        assert!(request_wants_keep_alive(
            "HTTP/1.1",
            &h(&[("connection", "upgrade, keep-alive")])
        ));
        assert!(!request_wants_keep_alive(
            "HTTP/1.1",
            &h(&[("Connection", "close")])
        ));
        assert!(!request_wants_keep_alive(
            "HTTP/1.1",
            &h(&[("Connection", "keep-alive, CLOSE")])
        ));
        assert!(!request_wants_keep_alive(
            "HTTP/1.1",
            &h(&[("Connection", "keep-alive"), ("Connection", "close")])
        ));

        // HTTP/1.0 closes by default unless explicit `keep-alive` without `close`.
        assert!(!request_wants_keep_alive("HTTP/1.0", &h(&[])));
        assert!(request_wants_keep_alive(
            "HTTP/1.0",
            &h(&[("Connection", "Keep-Alive")])
        ));
        assert!(!request_wants_keep_alive(
            "HTTP/1.0",
            &h(&[("Connection", "keep-alive, close")])
        ));
        assert!(!request_wants_keep_alive("HTTP/0.9", &h(&[])));
    }

    #[test]
    fn rewrite_buffered_response_keeps_exact_framing_and_fails_closed_on_errors() {
        let ok = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\nConnection: close\r\n\r\n{\"ok\":true}";
        let rewritten = rewrite_buffered_response(ok, false).expect("200 buffered rewrites");
        let text = String::from_utf8(rewritten).unwrap();
        assert!(text.contains("Connection: keep-alive\r\n"), "{text}");
        assert!(text.contains("Keep-Alive: timeout=60\r\n"), "{text}");
        assert!(!text.contains("Connection: close"), "{text}");
        assert!(text.ends_with("\r\n\r\n{\"ok\":true}"), "{text}");

        // 204 No Content with Content-Length: 0.
        let no_content =
            b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        let rewritten = rewrite_buffered_response(no_content, false).expect("204 rewrites");
        let text = String::from_utf8(rewritten).unwrap();
        assert!(text.contains("Connection: keep-alive\r\n"), "{text}");
        assert!(text.ends_with("\r\n\r\n"), "{text}");

        // HEAD /health has Content-Length > 0 with empty body.
        let head = b"HTTP/1.1 200 OK\r\nContent-Length: 42\r\nConnection: close\r\n\r\n";
        assert!(rewrite_buffered_response(head, true).is_some());
        assert!(rewrite_buffered_response(head, false).is_none());

        // Truncated body or connection-fatal statuses must fail closed.
        let truncated = b"HTTP/1.1 200 OK\r\nContent-Length: 20\r\nConnection: close\r\n\r\nshort";
        assert!(rewrite_buffered_response(truncated, false).is_none());

        for fatal in [
            "400 Bad Request",
            "413 Payload Too Large",
            "502 Bad Gateway",
            "503 Service Unavailable",
        ] {
            let raw =
                format!("HTTP/1.1 {fatal}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}");
            assert!(
                rewrite_buffered_response(raw.as_bytes(), false).is_none(),
                "{fatal} must stay Connection: close"
            );
        }

        // Pre-chunked upstream fails closed so we never double-frame.
        let pre_chunked =
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n0\r\n\r\n";
        assert!(rewrite_buffered_response(pre_chunked, false).is_none());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn relay_encoder_frames_split_head_sse_chunks_and_fixed_bodies_cleanly() {
        // 1. Streaming SSE response split mid-header and across multiple body slices.
        let mut enc = KeepAliveRelayEncoder::new(false);
        let mut out = Vec::new();
        assert!(matches!(
            enc.encode(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-", &mut out),
            EncodedWire::NeedMore
        ));
        assert!(!enc.can_finish_cleanly());

        let mut wire = Vec::new();
        assert!(matches!(
            enc.encode(
                b"stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\ndata: {\"a\":1}\n\n",
                &mut out
            ),
            EncodedWire::Buffered
        ));
        wire.extend_from_slice(&out);

        assert!(matches!(
            enc.encode(b"data: [DONE]\n\n", &mut out),
            EncodedWire::Buffered
        ));
        wire.extend_from_slice(&out);
        assert!(enc.can_finish_cleanly());
        assert!(enc.needs_chunk_terminator());
        wire.extend_from_slice(b"0\r\n\r\n");

        let text = String::from_utf8(wire).unwrap();
        assert!(text.contains("Transfer-Encoding: chunked\r\n"), "{text}");
        assert!(text.contains("Connection: keep-alive\r\n"), "{text}");
        assert!(text.contains("Keep-Alive: timeout=60\r\n"), "{text}");
        assert!(!text.contains("Connection: close"), "{text}");
        let (_, chunked_body) = text.split_once("\r\n\r\n").unwrap();
        assert_eq!(
            chunked_body,
            "f\r\ndata: {\"a\":1}\n\n\r\ne\r\ndata: [DONE]\n\n\r\n0\r\n\r\n"
        );

        // 2. Fixed-length JSON response passes body zero-copy and verifies exact byte count.
        let mut enc = KeepAliveRelayEncoder::new(false);
        assert!(matches!(
            enc.encode(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 10\r\nConnection: close\r\n\r\n1234",
                &mut out
            ),
            EncodedWire::Buffered
        ));
        assert!(!enc.can_finish_cleanly(), "only 4 of 10 bytes arrived");
        assert!(!enc.needs_chunk_terminator());
        match enc.encode(b"567890", &mut out) {
            EncodedWire::Direct(slice) => assert_eq!(slice, b"567890"),
            _ => panic!("expected zero-copy Direct pass-through for FixedBody"),
        }
        assert!(enc.can_finish_cleanly(), "exact 10 of 10 bytes arrived");
        assert!(!enc.needs_chunk_terminator());
    }

    #[cfg(target_os = "linux")]
    fn read_one_http_response(reader: &mut std::io::BufReader<TcpStream>) -> (String, Vec<u8>) {
        use std::io::{BufRead as _, Read as _};

        let mut head = String::new();
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line).expect("read header line");
            assert!(
                n > 0,
                "unexpected EOF while reading response headers: {head:?}"
            );
            head.push_str(&line);
            if line == "\r\n" {
                break;
            }
        }
        let is_chunked = head.lines().any(|line| {
            line.split_once(':').is_some_and(|(k, v)| {
                k.trim().eq_ignore_ascii_case("transfer-encoding")
                    && v.to_ascii_lowercase().contains("chunked")
            })
        });
        if is_chunked {
            let mut body = Vec::new();
            loop {
                let mut size_line = String::new();
                let n = reader.read_line(&mut size_line).expect("read chunk size");
                assert!(n > 0, "unexpected EOF mid-chunked body");
                let hex = size_line.trim().split(';').next().unwrap_or("").trim();
                let size = usize::from_str_radix(hex, 16)
                    .unwrap_or_else(|e| panic!("bad chunk size {size_line:?}: {e}"));
                if size == 0 {
                    let mut end = String::new();
                    reader.read_line(&mut end).expect("read chunk trailer end");
                    assert_eq!(end, "\r\n");
                    break;
                }
                let start = body.len();
                body.resize(start + size, 0);
                reader
                    .read_exact(&mut body[start..])
                    .expect("read chunk payload");
                let mut crlf = [0u8; 2];
                reader.read_exact(&mut crlf).expect("read chunk crlf");
                assert_eq!(&crlf, b"\r\n");
            }
            return (head, body);
        }
        let content_length = head.lines().find_map(|line| {
            let (k, v) = line.split_once(':')?;
            k.trim()
                .eq_ignore_ascii_case("content-length")
                .then(|| v.trim().parse::<usize>().expect("content-length"))
        });
        if let Some(len) = content_length {
            let mut body = vec![0u8; len];
            reader.read_exact(&mut body).expect("read fixed body");
            return (head, body);
        }
        let mut body = Vec::new();
        reader
            .read_to_end(&mut body)
            .expect("read close-delimited body");
        (head, body)
    }

    #[cfg(target_os = "linux")]
    fn spawn_keep_alive_mock_rank(
        stop: Arc<std::sync::atomic::AtomicBool>,
        truncate_sse: Arc<std::sync::atomic::AtomicBool>,
    ) -> (u16, std::thread::JoinHandle<()>) {
        use std::io::{Read as _, Write as _};
        use std::net::TcpListener;
        use std::sync::atomic::Ordering;
        use std::time::Duration;

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock rank");
        listener.set_nonblocking(true).expect("nonblocking");
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            while !stop.load(Ordering::Acquire) {
                let (mut stream, _) = match listener.accept() {
                    Ok(pair) => pair,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                        continue;
                    }
                    Err(_) => break,
                };
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let mut req_buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                loop {
                    match stream.read(&mut tmp) {
                        Ok(0) => break,
                        Ok(n) => {
                            req_buf.extend_from_slice(&tmp[..n]);
                            if header_end.is_none() {
                                if let Some(pos) = find_header_end(&req_buf) {
                                    header_end = Some(pos);
                                    let head = String::from_utf8_lossy(&req_buf[..pos]);
                                    for line in head.split("\r\n").skip(1) {
                                        if let Some((k, v)) = line.split_once(':') {
                                            if k.trim().eq_ignore_ascii_case("content-length") {
                                                content_len = v.trim().parse().unwrap_or(0);
                                            }
                                        }
                                    }
                                }
                            }
                            if let Some(pos) = header_end {
                                if req_buf.len() >= pos + 4 + content_len {
                                    break;
                                }
                            }
                        }
                        Err(_) => break,
                    }
                }
                let Some(pos) = header_end else { continue };
                let head = String::from_utf8_lossy(&req_buf[..pos]);
                let first_line = head.split("\r\n").next().unwrap_or("");
                let path = first_line.split_whitespace().nth(1).unwrap_or("");
                let body = &req_buf[pos + 4..pos + 4 + content_len];
                if path == "/health" {
                    let payload = r#"{"status":"ok","ready":true}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                        payload.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else if path == crate::serve::dp_ep_wave::DP_EP_BARRIER_PATH {
                    let _ = stream.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
                    );
                } else if body.windows(13).any(|w| w == b"\"stream\":true") {
                    let _ = stream.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
                    );
                    let _ = stream
                        .write_all(b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n");
                    let _ = stream.flush();
                    if !truncate_sse.load(Ordering::Acquire) {
                        std::thread::sleep(Duration::from_millis(5));
                        let _ = stream.write_all(b"data: [DONE]\n\n");
                        let _ = stream.flush();
                    }
                } else {
                    let payload = r#"{"id":"cmpl-1","choices":[{"message":{"content":"ok"}}]}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                        payload.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                }
            }
        });
        (port, handle)
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn dp_ep_proxy_reuses_single_tcp_connection_across_health_buffered_sse_pipelined_and_truncation(
    ) {
        use std::io::{BufReader, Read as _, Write as _};
        use std::net::{Shutdown, TcpListener};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Duration;

        let stop = Arc::new(AtomicBool::new(false));
        let truncate_sse = Arc::new(AtomicBool::new(false));
        let (p0, h0) = spawn_keep_alive_mock_rank(Arc::clone(&stop), Arc::clone(&truncate_sse));
        let (p1, h1) = spawn_keep_alive_mock_rank(Arc::clone(&stop), Arc::clone(&truncate_sse));

        let contract = ember_core::ParallelismContract::dp_ep(
            2,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .unwrap();
        static PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        static DRAIN: crate::serve::drain::Drain = crate::serve::drain::Drain::new(&PENDING);
        let world = RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5)).unwrap();
        world.use_drain(&DRAIN);
        world.install_parallelism(contract).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind public proxy");
        let addr = listener.local_addr().unwrap();
        let proxy_world = Arc::clone(&world);
        let proxy_thread = std::thread::spawn(move || {
            let gather = super::super::GatherPolicy {
                settle: Duration::ZERO,
                mode: crate::admission::SettleMode::Adaptive,
                quiet_gap: Duration::ZERO,
                cap: Duration::ZERO,
            };
            let _ = super::super::run_listener(
                listener,
                &[p0, p1],
                proxy_world,
                4,
                4,
                gather,
                crate::continuous::AdmissionMode::Continuous,
                16,
            );
        });

        // 1. Reuse ONE single TCP connection across 4 consecutive requests:
        //    GET /health -> POST buffered -> POST chunked SSE -> POST Connection: close SSE.
        let mut client = TcpStream::connect(addr).expect("connect public proxy");
        client.set_nodelay(true).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let local_port = client.local_addr().unwrap().port();
        let mut reader = BufReader::new(client.try_clone().unwrap());

        // Turn 1: GET /health (HTTP/1.1 default keep-alive)
        client
            .write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .unwrap();
        let (head, body) = read_one_http_response(&mut reader);
        assert!(head.starts_with("HTTP/1.1 200 OK\r\n"), "{head}");
        assert!(head.contains("Connection: keep-alive\r\n"), "{head}");
        assert!(head.contains("Keep-Alive: timeout=60\r\n"), "{head}");
        assert!(
            String::from_utf8_lossy(&body).contains("\"status\":\"ok\""),
            "{}",
            String::from_utf8_lossy(&body)
        );

        // Turn 2: Buffered POST /v1/chat/completions over the SAME TCP socket
        let req2_body = r#"{"model":"dsv41","messages":[{"role":"user","content":"hi"}]}"#;
        let req2 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Session-Id: ka-1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{req2_body}",
            req2_body.len()
        );
        client.write_all(req2.as_bytes()).unwrap();
        let (head, body) = read_one_http_response(&mut reader);
        assert!(head.starts_with("HTTP/1.1 200 OK\r\n"), "{head}");
        assert!(head.contains("Connection: keep-alive\r\n"), "{head}");
        assert_eq!(
            String::from_utf8(body).unwrap(),
            r#"{"id":"cmpl-1","choices":[{"message":{"content":"ok"}}]}"#
        );

        // Turn 3: Streamed SSE POST over the SAME TCP socket -> Transfer-Encoding: chunked + keep-alive
        let req3_body =
            r#"{"model":"dsv41","stream":true,"messages":[{"role":"user","content":"stream"}]}"#;
        let req3 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Session-Id: ka-1\r\nConnection: keep-alive\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{req3_body}",
            req3_body.len()
        );
        client.write_all(req3.as_bytes()).unwrap();
        let (head, body) = read_one_http_response(&mut reader);
        assert!(head.starts_with("HTTP/1.1 200 OK\r\n"), "{head}");
        assert!(head.contains("Transfer-Encoding: chunked\r\n"), "{head}");
        assert!(head.contains("Connection: keep-alive\r\n"), "{head}");
        assert!(head.contains("Keep-Alive: timeout=60\r\n"), "{head}");
        assert_eq!(
            String::from_utf8(body).unwrap(),
            "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n"
        );

        // Turn 4: Explicit Connection: close on the SAME TCP socket -> unchunked legacy EOF
        let req4 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Session-Id: ka-1\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{req3_body}",
            req3_body.len()
        );
        client.write_all(req4.as_bytes()).unwrap();
        let (head, body) = read_one_http_response(&mut reader);
        assert!(head.starts_with("HTTP/1.1 200 OK\r\n"), "{head}");
        assert!(head.contains("Connection: close\r\n"), "{head}");
        assert!(!head.contains("Transfer-Encoding: chunked"), "{head}");
        assert_eq!(
            String::from_utf8(body).unwrap(),
            "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n"
        );
        assert_eq!(client.local_addr().unwrap().port(), local_port);
        drop(reader);
        drop(client);

        // 2. Clean idle EOF on a reused keep-alive socket must NOT emit 400 Bad Request.
        let mut idle_client = TcpStream::connect(addr).expect("connect idle test");
        idle_client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut idle_reader = BufReader::new(idle_client.try_clone().unwrap());
        idle_client
            .write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .unwrap();
        let (head, _) = read_one_http_response(&mut idle_reader);
        assert!(head.contains("Connection: keep-alive\r\n"), "{head}");
        idle_client.shutdown(Shutdown::Write).unwrap();
        let mut trailing = Vec::new();
        idle_reader.read_to_end(&mut trailing).unwrap();
        assert!(
            trailing.is_empty(),
            "idle keep-alive close must be silent, got: {:?}",
            String::from_utf8_lossy(&trailing)
        );

        // 3. Pipelined requests in one write complete in order over one socket.
        let mut pipe_client = TcpStream::connect(addr).expect("connect pipelined test");
        pipe_client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut pipe_reader = BufReader::new(pipe_client.try_clone().unwrap());
        pipe_client
            .write_all(
                b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n\
                  GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
        let (h_first, _) = read_one_http_response(&mut pipe_reader);
        let (h_second, _) = read_one_http_response(&mut pipe_reader);
        assert!(h_first.contains("Connection: keep-alive\r\n"), "{h_first}");
        assert!(h_second.contains("Connection: close\r\n"), "{h_second}");

        // 4. Truncated SSE stream (rank dies before `data: [DONE]`) must NOT emit `0\r\n\r\n`.
        truncate_sse.store(true, Ordering::Release);
        let mut trunc_client = TcpStream::connect(addr).expect("connect truncation test");
        trunc_client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        trunc_client.write_all(req3.as_bytes()).unwrap();
        let mut raw_trunc = Vec::new();
        trunc_client.read_to_end(&mut raw_trunc).unwrap();
        let trunc_text = String::from_utf8_lossy(&raw_trunc);
        assert!(
            trunc_text.contains("Transfer-Encoding: chunked\r\n"),
            "{trunc_text}"
        );
        assert!(
            !trunc_text.ends_with("0\r\n\r\n"),
            "truncated SSE stream must omit terminating zero chunk: {trunc_text:?}"
        );

        assert!(world.abort_reason().is_none());
        world.abort(0, "test shutdown");
        let _ = proxy_thread.join();
        stop.store(true, Ordering::Release);
        let _ = h0.join();
        let _ = h1.join();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn dp_ep_proxy_front_door_404_and_405_preserve_keep_alive_and_survive_client_disconnect() {
        use std::io::{BufReader, Write as _};
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Duration;

        let stop = Arc::new(AtomicBool::new(false));
        let truncate_sse = Arc::new(AtomicBool::new(false));
        let (p0, h0) = spawn_keep_alive_mock_rank(Arc::clone(&stop), Arc::clone(&truncate_sse));
        let (p1, h1) = spawn_keep_alive_mock_rank(Arc::clone(&stop), Arc::clone(&truncate_sse));

        let contract = ember_core::ParallelismContract::dp_ep(
            2,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .unwrap();
        static PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        static DRAIN: crate::serve::drain::Drain = crate::serve::drain::Drain::new(&PENDING);
        let world = RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(5)).unwrap();
        world.use_drain(&DRAIN);
        world.install_parallelism(contract).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind public proxy");
        let addr = listener.local_addr().unwrap();
        let proxy_world = Arc::clone(&world);
        let proxy_thread = std::thread::spawn(move || {
            let gather = super::super::GatherPolicy {
                settle: Duration::ZERO,
                mode: crate::admission::SettleMode::Adaptive,
                quiet_gap: Duration::ZERO,
                cap: Duration::ZERO,
            };
            let _ = super::super::run_listener(
                listener,
                &[p0, p1],
                proxy_world,
                4,
                4,
                gather,
                crate::continuous::AdmissionMode::Continuous,
                16,
            );
        });

        let mut client = TcpStream::connect(addr).expect("connect public proxy");
        client.set_nodelay(true).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut reader = BufReader::new(client.try_clone().unwrap());

        // 1. Unknown route (`GET /v1/sessions`) answers 404 at the front door
        //    and keeps the HTTP/1.1 Keep-Alive connection reusable.
        client
            .write_all(b"GET /v1/sessions HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .unwrap();
        let (head, body) = read_one_http_response(&mut reader);
        assert!(head.starts_with("HTTP/1.1 404 Not Found\r\n"), "{head}");
        assert!(head.contains("Connection: keep-alive\r\n"), "{head}");
        assert!(
            String::from_utf8_lossy(&body).contains("\"code\":\"not_found\""),
            "{}",
            String::from_utf8_lossy(&body)
        );

        // 2. Wrong method (`GET /v1/sessions/dead`) answers 405 + Allow: DELETE
        //    on the exact same TCP socket.
        client
            .write_all(b"GET /v1/sessions/dead HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .unwrap();
        let (head, body) = read_one_http_response(&mut reader);
        assert!(
            head.starts_with("HTTP/1.1 405 Method Not Allowed\r\n"),
            "{head}"
        );
        assert!(head.contains("Allow: DELETE\r\n"), "{head}");
        assert!(head.contains("Connection: keep-alive\r\n"), "{head}");
        assert!(body.is_empty(), "{body:?}");

        // 3. Fire-and-disconnect `GET /v1/sessions` (like `curl -m 5`) must not
        //    disturb the world or subsequent requests.
        {
            let mut drop_client = TcpStream::connect(addr).expect("connect drop client");
            let _ = drop_client.write_all(b"GET /v1/sessions HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        }

        // 4. Healthy `GET /health` continues succeeding on the live connection.
        client
            .write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
            .unwrap();
        let (head, body) = read_one_http_response(&mut reader);
        assert!(head.starts_with("HTTP/1.1 200 OK\r\n"), "{head}");
        assert!(
            String::from_utf8_lossy(&body).contains("\"status\":\"ok\""),
            "{}",
            String::from_utf8_lossy(&body)
        );

        assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
        world.abort(0, "test shutdown");
        let _ = proxy_thread.join();
        stop.store(true, Ordering::Release);
        let _ = h0.join();
        let _ = h1.join();
    }
}
