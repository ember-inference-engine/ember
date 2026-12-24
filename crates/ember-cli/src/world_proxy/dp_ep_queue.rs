//! Contested DP-EP continuous admission queue with bounded warm-continuation
//! prioritization and dead-client (`peer_closed`) pruning (`#2008`).
//!
//! Under DP-EP continuous admission, the public proxy buffers requests that
//! arrive while all `fleet_capacity` rank lanes are busy (`inflight >=
//! fleet_capacity`) up to `--max-queue`. A plain FIFO channel has two
//! pathologies under high-concurrency saturation and continuous 10–20%
//! cold-arrival churn:
//!
//! 1. **Warm continuation head-of-line blocking:** Returning multi-turn
//!    sessions whose KV prefix and host-overflow snapshots are already hot on
//!    their home DP rank sit behind brand-new cold Turn-0 arrivals; newly
//!    admitted cold arrivals then consume KV pages and evict the waiting warm
//!    sessions' cached prefixes before they can be admitted.
//! 2. **Dead-client queue exhaustion:** Clients that time out or disconnect
//!    while queued keep occupying `--max-queue` slots (and holding `Drain`
//!    lanes and prompt buffers), causing healthy arrivals to receive spurious
//!    `429 queue_full` rejections.
//!
//! [`DpEpAdmissionQueue`] fixes both while preserving exact `--max-queue`
//! admission bounds, `O(1)` uncontested and cold-ramp FIFO fast paths,
//! same-route cohort grouping, and clean shutdown/abort draining.

use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::admission::{GatherPolicy, HeadArrivals, Incoming};
#[cfg(test)]
use super::dp_ep::request_affinity_hash;
use super::dp_ep::request_matches_warm_set;
use super::wire::StreamCommit;
use super::{BUSY_POLL, SHUTDOWN_POLL};

/// Maximum number of consecutive warm-continuation admissions allowed to bypass
/// an older waiting cold arrival before the oldest waiting cold arrival is
/// unconditionally admitted next.
pub(super) const WARM_ADMISSION_BURST_CAP: usize = 4;

/// Maximum queued entries probed with `peer_closed()` per mutex hold in
/// `try_push`, `prune_closed`, and `pop_prioritized_batch`.
///
/// A rotating `prune_cursor` sweeps across deeper queues (e.g.
/// `--max-queue 1024`) in O(1) bounded windows so a single saturated push or
/// pop never serializes on `O(max_queue)` syscalls under the global queue lock.
/// When `--max-queue` exceeds `PRUNE_SCAN_BUDGET`, a dead socket outside the
/// current window is reaped once the rotating cursor reaches it (best-effort
/// bounded latency rather than unbounded full-queue scans).
const PRUNE_SCAN_BUDGET: usize = 64;

/// Minimum interval between speculative `peer_closed()` sweeps inside
/// `pop_prioritized_batch`. Every popped candidate is still checked for
/// `peer_closed()` before admission, and `prune_closed()` / saturated
/// `try_push()` sweep immediately without waiting for this interval.
const SPECULATIVE_PRUNE_INTERVAL: Duration = Duration::from_millis(25);

/// Returns `true` when the initial upstream HTTP response bytes start with a
/// `2xx` status line (`HTTP/1.0 2xx` or `HTTP/1.1 2xx`), ensuring relayed
/// `4xx`/`5xx` rank error responses never mark a session as warm.
pub(super) fn is_http_2xx_response_head(head: &[u8]) -> bool {
    (head.starts_with(b"HTTP/1.1 ") || head.starts_with(b"HTTP/1.0 "))
        && head.len() >= 12
        && head[9] == b'2'
        && head[10].is_ascii_digit()
        && head[11].is_ascii_digit()
        && (head.len() == 12 || matches!(head[12], b' ' | b'\r' | b'\n'))
}

const HEADER_LINE_MAX_BYTES: usize = 256;
const SSE_BLOCK_HEAD_BYTES: usize = 64;

/// Zero-allocation streaming HTTP reply completeness tracker for relayed DP-EP
/// lanes.
///
/// Clean upstream TCP EOF alone does not prove a rank finished generating and
/// publishing a turn's KV prefix: a rank crash or abort mid-stream after
/// writing `HTTP/1.1 200 OK` headers closes the socket with `Ok(0)`. This
/// tracker inspects response framing incrementally (with zero heap allocations
/// on every path, even when `--capture-dir` is disabled) and returns `true`
/// from [`Self::is_complete`] only when a `2xx` reply completed:
/// - its declared non-empty `Content-Length` (`expected > 0 && received == expected`;
///   `Content-Length: 0` and unframed `Connection: close` replies stay fail-closed
///   because an empty body or unframed EOF cannot distinguish a completed turn from
///   a mid-response abort),
/// - its route's terminal SSE commit frame (`StreamCommit::of(path)` terminated
///   by `\n\n` or `\r\n\r\n`),
/// - an NDJSON top-level JSON object line with `"done": true`, or
/// - a protocol-valid HTTP/1.1 `Transfer-Encoding: chunked` stream (parsed by
///   chunk hex size, optional chunk extensions, exact body skip, and optional
///   trailing headers through the final empty line).
pub(super) struct ReplyCompletenessTracker {
    state: ReplyTrackState,
}

enum ReplyTrackState {
    ReadingHeader {
        line: [u8; HEADER_LINE_MAX_BYTES],
        line_len: usize,
        status_seen: bool,
        commit: StreamCommit,
        content_length: Option<usize>,
        sse: bool,
        ndjson: bool,
        chunked: bool,
    },
    ContentLength {
        expected: usize,
        received: usize,
    },
    EventStream {
        commit: StreamCommit,
        block_head: [u8; SSE_BLOCK_HEAD_BYTES],
        block_len: usize,
        pending_cr: bool,
        pending_nl: bool,
        last_block_closed: bool,
    },
    Ndjson {
        scanner: NdjsonLineScanner,
        last_line_done: bool,
    },
    Chunked(ChunkedState),
    Failed,
}

#[derive(Clone, Copy)]
enum ChunkedState {
    SizeLine {
        size: usize,
        saw_digit: bool,
        in_ext: bool,
        pending_cr: bool,
    },
    Data {
        remaining: usize,
    },
    DataCrLf {
        expect_lf: bool,
    },
    Trailers {
        line_empty: bool,
        pending_cr: bool,
    },
    Done,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NdjsonPhase {
    BeforeRoot,
    ExpectKeyOrEnd,
    ExpectKey,
    ReadingKey {
        len: u8,
        matches_done: bool,
        escaped: bool,
    },
    ExpectColon {
        key_is_done: bool,
    },
    ReadingDoneValue {
        true_idx: u8,
    },
    SkippingValue {
        value_started: bool,
    },
    AfterValue,
    AfterRoot,
    Invalid,
}

struct NdjsonLineScanner {
    phase: NdjsonPhase,
    depth: u32,
    in_string: bool,
    escaped: bool,
    found_done_true: bool,
    has_bytes: bool,
}

impl NdjsonLineScanner {
    fn new() -> Self {
        Self {
            phase: NdjsonPhase::BeforeRoot,
            depth: 0,
            in_string: false,
            escaped: false,
            found_done_true: false,
            has_bytes: false,
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.phase = NdjsonPhase::BeforeRoot;
        self.depth = 0;
        self.in_string = false;
        self.escaped = false;
        self.found_done_true = false;
        self.has_bytes = false;
    }

    #[inline]
    fn is_line_done(&self) -> bool {
        self.phase == NdjsonPhase::AfterRoot && self.found_done_true
    }

    fn feed_line_bytes(&mut self, mut rest: &[u8]) {
        if rest.is_empty() {
            return;
        }
        self.has_bytes = true;
        while !rest.is_empty() {
            match self.phase {
                NdjsonPhase::Invalid => return,
                NdjsonPhase::BeforeRoot => {
                    let b = rest[0];
                    rest = &rest[1..];
                    if matches!(b, b' ' | b'\t' | b'\r') {
                        continue;
                    }
                    if b == b'{' {
                        self.depth = 1;
                        self.phase = NdjsonPhase::ExpectKeyOrEnd;
                    } else {
                        self.phase = NdjsonPhase::Invalid;
                    }
                }
                NdjsonPhase::ExpectKeyOrEnd => {
                    let b = rest[0];
                    rest = &rest[1..];
                    if matches!(b, b' ' | b'\t' | b'\r') {
                        continue;
                    }
                    match b {
                        b'}' => {
                            self.depth = 0;
                            self.phase = NdjsonPhase::AfterRoot;
                        }
                        b'"' => {
                            self.phase = NdjsonPhase::ReadingKey {
                                len: 0,
                                matches_done: true,
                                escaped: false,
                            };
                        }
                        _ => self.phase = NdjsonPhase::Invalid,
                    }
                }
                NdjsonPhase::ExpectKey => {
                    let b = rest[0];
                    rest = &rest[1..];
                    if matches!(b, b' ' | b'\t' | b'\r') {
                        continue;
                    }
                    if b == b'"' {
                        self.phase = NdjsonPhase::ReadingKey {
                            len: 0,
                            matches_done: true,
                            escaped: false,
                        };
                    } else {
                        self.phase = NdjsonPhase::Invalid;
                    }
                }
                NdjsonPhase::ReadingKey {
                    mut len,
                    mut matches_done,
                    mut escaped,
                } => {
                    if escaped {
                        escaped = false;
                        matches_done = false;
                        rest = &rest[1..];
                        self.phase = NdjsonPhase::ReadingKey {
                            len,
                            matches_done,
                            escaped,
                        };
                        continue;
                    }
                    match memchr::memchr2(b'"', b'\\', rest) {
                        Some(pos) => {
                            let seg = &rest[..pos];
                            if matches_done {
                                let target = b"done";
                                let cur = usize::from(len);
                                if cur + seg.len() <= target.len()
                                    && seg == &target[cur..cur + seg.len()]
                                {
                                    len = (cur + seg.len()) as u8;
                                } else {
                                    matches_done = false;
                                }
                            }
                            if rest[pos] == b'\\' {
                                escaped = true;
                                matches_done = false;
                                self.phase = NdjsonPhase::ReadingKey {
                                    len,
                                    matches_done,
                                    escaped,
                                };
                            } else {
                                self.phase = NdjsonPhase::ExpectColon {
                                    key_is_done: matches_done && len == 4,
                                };
                            }
                            rest = &rest[pos + 1..];
                        }
                        None => {
                            if matches_done {
                                let target = b"done";
                                let cur = usize::from(len);
                                if cur + rest.len() <= target.len()
                                    && rest == &target[cur..cur + rest.len()]
                                {
                                    len = (cur + rest.len()) as u8;
                                } else {
                                    matches_done = false;
                                }
                            }
                            self.phase = NdjsonPhase::ReadingKey {
                                len,
                                matches_done,
                                escaped,
                            };
                            return;
                        }
                    }
                }
                NdjsonPhase::ExpectColon { key_is_done } => {
                    let b = rest[0];
                    rest = &rest[1..];
                    if matches!(b, b' ' | b'\t' | b'\r') {
                        continue;
                    }
                    if b == b':' {
                        if key_is_done {
                            self.found_done_true = false;
                            self.phase = NdjsonPhase::ReadingDoneValue { true_idx: 0 };
                        } else {
                            self.phase = NdjsonPhase::SkippingValue {
                                value_started: false,
                            };
                        }
                    } else {
                        self.phase = NdjsonPhase::Invalid;
                    }
                }
                NdjsonPhase::ReadingDoneValue { true_idx } => {
                    let b = rest[0];
                    rest = &rest[1..];
                    if true_idx == 0 {
                        if matches!(b, b' ' | b'\t' | b'\r') {
                            continue;
                        }
                        match b {
                            b't' => self.phase = NdjsonPhase::ReadingDoneValue { true_idx: 1 },
                            b'"' => {
                                self.in_string = true;
                                self.escaped = false;
                                self.phase = NdjsonPhase::SkippingValue {
                                    value_started: true,
                                };
                            }
                            b'{' | b'[' => {
                                self.depth = self.depth.saturating_add(1);
                                self.phase = NdjsonPhase::SkippingValue {
                                    value_started: true,
                                };
                            }
                            b',' | b'}' | b']' | b':' => self.phase = NdjsonPhase::Invalid,
                            _ => {
                                self.phase = NdjsonPhase::SkippingValue {
                                    value_started: true,
                                };
                            }
                        }
                    } else if true_idx < 4 {
                        if b == b"true"[usize::from(true_idx)] {
                            self.phase = NdjsonPhase::ReadingDoneValue {
                                true_idx: true_idx + 1,
                            };
                        } else {
                            self.phase = NdjsonPhase::Invalid;
                        }
                    } else {
                        match b {
                            b' ' | b'\t' | b'\r' => {
                                self.found_done_true = true;
                                self.phase = NdjsonPhase::AfterValue;
                            }
                            b',' => {
                                self.found_done_true = true;
                                self.phase = NdjsonPhase::ExpectKey;
                            }
                            b'}' => {
                                self.found_done_true = true;
                                self.depth = 0;
                                self.phase = NdjsonPhase::AfterRoot;
                            }
                            _ => self.phase = NdjsonPhase::Invalid,
                        }
                    }
                }
                NdjsonPhase::SkippingValue { value_started } => {
                    if self.in_string {
                        if self.escaped {
                            self.escaped = false;
                            rest = &rest[1..];
                            continue;
                        }
                        match memchr::memchr2(b'"', b'\\', rest) {
                            Some(pos) => {
                                let hit = rest[pos];
                                rest = &rest[pos + 1..];
                                if hit == b'\\' {
                                    self.escaped = true;
                                } else {
                                    self.in_string = false;
                                    if self.depth == 1 {
                                        self.phase = NdjsonPhase::AfterValue;
                                    }
                                }
                            }
                            None => return,
                        }
                    } else if self.depth > 1 {
                        // Fast scan inside nested objects/arrays.
                        let mut i = 0usize;
                        while i < rest.len() {
                            match rest[i] {
                                b'"' => {
                                    self.in_string = true;
                                    self.escaped = false;
                                    i += 1;
                                    break;
                                }
                                b'{' | b'[' => {
                                    self.depth = self.depth.saturating_add(1);
                                    i += 1;
                                }
                                b'}' | b']' => {
                                    self.depth -= 1;
                                    i += 1;
                                    if self.depth == 1 {
                                        self.phase = NdjsonPhase::AfterValue;
                                        break;
                                    }
                                }
                                _ => i += 1,
                            }
                        }
                        rest = &rest[i..];
                    } else if !value_started {
                        let b = rest[0];
                        rest = &rest[1..];
                        if matches!(b, b' ' | b'\t' | b'\r') {
                            continue;
                        }
                        match b {
                            b'"' => {
                                self.in_string = true;
                                self.escaped = false;
                                self.phase = NdjsonPhase::SkippingValue {
                                    value_started: true,
                                };
                            }
                            b'{' | b'[' => {
                                self.depth = 2;
                                self.phase = NdjsonPhase::SkippingValue {
                                    value_started: true,
                                };
                            }
                            b',' | b'}' | b']' | b':' => self.phase = NdjsonPhase::Invalid,
                            _ => {
                                self.phase = NdjsonPhase::SkippingValue {
                                    value_started: true,
                                };
                            }
                        }
                    } else {
                        let b = rest[0];
                        rest = &rest[1..];
                        match b {
                            b' ' | b'\t' | b'\r' => self.phase = NdjsonPhase::AfterValue,
                            b',' => self.phase = NdjsonPhase::ExpectKey,
                            b'}' => {
                                self.depth = 0;
                                self.phase = NdjsonPhase::AfterRoot;
                            }
                            b'"' | b'{' | b'[' | b']' | b':' => self.phase = NdjsonPhase::Invalid,
                            _ => {}
                        }
                    }
                }
                NdjsonPhase::AfterValue => {
                    let b = rest[0];
                    rest = &rest[1..];
                    if matches!(b, b' ' | b'\t' | b'\r') {
                        continue;
                    }
                    match b {
                        b',' => self.phase = NdjsonPhase::ExpectKey,
                        b'}' => {
                            self.depth = 0;
                            self.phase = NdjsonPhase::AfterRoot;
                        }
                        _ => self.phase = NdjsonPhase::Invalid,
                    }
                }
                NdjsonPhase::AfterRoot => {
                    let b = rest[0];
                    rest = &rest[1..];
                    if !matches!(b, b' ' | b'\t' | b'\r') {
                        self.phase = NdjsonPhase::Invalid;
                    }
                }
            }
        }
    }
}

impl ReplyCompletenessTracker {
    pub(super) fn new(path: &str) -> Self {
        Self {
            state: ReplyTrackState::ReadingHeader {
                line: [0u8; HEADER_LINE_MAX_BYTES],
                line_len: 0,
                status_seen: false,
                commit: StreamCommit::of(path),
                content_length: None,
                sse: false,
                ndjson: false,
                chunked: false,
            },
        }
    }

    pub(super) fn feed(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        match &mut self.state {
            ReplyTrackState::ReadingHeader {
                line,
                line_len,
                status_seen,
                commit,
                content_length,
                sse,
                ndjson,
                chunked,
            } => {
                let mut rest = bytes;
                while !rest.is_empty() {
                    let (seg, hit_nl) = match memchr::memchr(b'\n', rest) {
                        Some(pos) => (&rest[..pos], true),
                        None => (rest, false),
                    };
                    if !seg.is_empty() {
                        if *line_len < HEADER_LINE_MAX_BYTES {
                            let take = (HEADER_LINE_MAX_BYTES - *line_len).min(seg.len());
                            line[*line_len..*line_len + take].copy_from_slice(&seg[..take]);
                        }
                        *line_len = line_len.saturating_add(seg.len());
                    }
                    if !hit_nl {
                        return;
                    }
                    rest = &rest[seg.len() + 1..];
                    let raw_len = *line_len;
                    *line_len = 0;
                    if raw_len > HEADER_LINE_MAX_BYTES {
                        if !*status_seen {
                            self.state = ReplyTrackState::Failed;
                            return;
                        }
                        // Ignore oversized non-framing headers (e.g. Set-Cookie / trace metadata).
                        continue;
                    }
                    let trimmed_len = if raw_len > 0 && line[raw_len - 1] == b'\r' {
                        raw_len - 1
                    } else {
                        raw_len
                    };
                    let header_line = &line[..trimmed_len];
                    if !*status_seen {
                        if !is_http_2xx_response_head(header_line) {
                            self.state = ReplyTrackState::Failed;
                            return;
                        }
                        *status_seen = true;
                        continue;
                    }
                    if header_line.is_empty() {
                        let commit = *commit;
                        let cl = *content_length;
                        let is_sse = *sse;
                        let is_ndjson = *ndjson;
                        let is_chunked = *chunked;
                        self.state = if is_sse {
                            ReplyTrackState::EventStream {
                                commit,
                                block_head: [0u8; SSE_BLOCK_HEAD_BYTES],
                                block_len: 0,
                                pending_cr: false,
                                pending_nl: false,
                                last_block_closed: false,
                            }
                        } else if is_ndjson {
                            ReplyTrackState::Ndjson {
                                scanner: NdjsonLineScanner::new(),
                                last_line_done: false,
                            }
                        } else if let Some(expected) = cl {
                            ReplyTrackState::ContentLength {
                                expected,
                                received: 0,
                            }
                        } else if is_chunked {
                            ReplyTrackState::Chunked(ChunkedState::SizeLine {
                                size: 0,
                                saw_digit: false,
                                in_ext: false,
                                pending_cr: false,
                            })
                        } else {
                            ReplyTrackState::Failed
                        };
                        if !rest.is_empty() {
                            self.feed(rest);
                        }
                        return;
                    }
                    let Ok(line_str) = std::str::from_utf8(header_line) else {
                        continue;
                    };
                    let Some((key, value)) = line_str.split_once(':') else {
                        continue;
                    };
                    let k = key.trim();
                    let v = value.trim();
                    if k.eq_ignore_ascii_case("content-length") {
                        match v.parse::<usize>() {
                            Ok(parsed) => {
                                if let Some(prev) = *content_length {
                                    if prev != parsed {
                                        self.state = ReplyTrackState::Failed;
                                        return;
                                    }
                                } else {
                                    *content_length = Some(parsed);
                                }
                            }
                            Err(_) => {
                                self.state = ReplyTrackState::Failed;
                                return;
                            }
                        }
                    } else if k.eq_ignore_ascii_case("content-type") {
                        let media = v.split(';').next().unwrap_or("").trim();
                        if media.eq_ignore_ascii_case("text/event-stream") {
                            *sse = true;
                        } else if media.eq_ignore_ascii_case("application/x-ndjson") {
                            *ndjson = true;
                        }
                    } else if k.eq_ignore_ascii_case("transfer-encoding")
                        && v.split(',')
                            .any(|tok| tok.trim().eq_ignore_ascii_case("chunked"))
                    {
                        *chunked = true;
                    }
                }
            }
            ReplyTrackState::ContentLength { received, .. } => {
                *received = received.saturating_add(bytes.len());
            }
            ReplyTrackState::EventStream {
                commit,
                block_head,
                block_len,
                pending_cr,
                pending_nl,
                last_block_closed,
            } => {
                feed_sse_bytes(
                    *commit,
                    block_head,
                    block_len,
                    pending_cr,
                    pending_nl,
                    last_block_closed,
                    bytes,
                );
            }
            ReplyTrackState::Ndjson {
                scanner,
                last_line_done,
            } => {
                feed_ndjson_bytes(scanner, last_line_done, bytes);
            }
            ReplyTrackState::Chunked(chunked_state) => {
                if !feed_chunked_bytes(chunked_state, bytes) {
                    self.state = ReplyTrackState::Failed;
                }
            }
            ReplyTrackState::Failed => {}
        }
    }

    pub(super) fn is_complete(&self) -> bool {
        match &self.state {
            ReplyTrackState::ContentLength { expected, received } => {
                *expected > 0 && *received == *expected
            }
            ReplyTrackState::EventStream {
                block_len,
                pending_cr,
                pending_nl,
                last_block_closed,
                ..
            } => *last_block_closed && *block_len == 0 && !*pending_cr && !*pending_nl,
            ReplyTrackState::Ndjson {
                scanner,
                last_line_done,
            } => *last_line_done && !scanner.has_bytes,
            ReplyTrackState::Chunked(state) => matches!(state, ChunkedState::Done),
            ReplyTrackState::ReadingHeader { .. } | ReplyTrackState::Failed => false,
        }
    }
}

fn append_sse_slice(
    block_head: &mut [u8; SSE_BLOCK_HEAD_BYTES],
    block_len: &mut usize,
    data: &[u8],
) {
    if *block_len < SSE_BLOCK_HEAD_BYTES {
        let take = (SSE_BLOCK_HEAD_BYTES - *block_len).min(data.len());
        block_head[*block_len..*block_len + take].copy_from_slice(&data[..take]);
    }
    *block_len = block_len.saturating_add(data.len());
}

fn eval_sse_commit(
    commit: StreamCommit,
    block_head: &[u8; SSE_BLOCK_HEAD_BYTES],
    block_len: usize,
) -> bool {
    let head = &block_head[..block_len.min(SSE_BLOCK_HEAD_BYTES)];
    match commit {
        StreamCommit::Done => block_len == 12 && head == b"data: [DONE]",
        StreamCommit::MessageStop | StreamCommit::Responses => commit.closes(head),
    }
}

fn feed_sse_bytes(
    commit: StreamCommit,
    block_head: &mut [u8; SSE_BLOCK_HEAD_BYTES],
    block_len: &mut usize,
    pending_cr: &mut bool,
    pending_nl: &mut bool,
    last_block_closed: &mut bool,
    mut rest: &[u8],
) {
    while !rest.is_empty() {
        if *pending_cr {
            *pending_cr = false;
            if rest[0] == b'\n' {
                rest = &rest[1..];
                if *pending_nl {
                    *last_block_closed = eval_sse_commit(commit, block_head, *block_len);
                    *block_len = 0;
                    *pending_nl = false;
                } else {
                    *pending_nl = true;
                }
                continue;
            }
            // Lone `\r` not followed by `\n` belongs to the block body.
            if *pending_nl {
                append_sse_slice(block_head, block_len, b"\n");
                *pending_nl = false;
            }
            append_sse_slice(block_head, block_len, b"\r");
            continue;
        }
        if *pending_nl {
            match rest[0] {
                b'\n' => {
                    *last_block_closed = eval_sse_commit(commit, block_head, *block_len);
                    *block_len = 0;
                    *pending_nl = false;
                    rest = &rest[1..];
                    continue;
                }
                b'\r' => {
                    *pending_cr = true;
                    rest = &rest[1..];
                    continue;
                }
                _ => {
                    // The prior `\n` was an intra-block newline, not `\n\n`.
                    append_sse_slice(block_head, block_len, b"\n");
                    *pending_nl = false;
                }
            }
        }
        match memchr::memchr2(b'\n', b'\r', rest) {
            Some(pos) => {
                if pos > 0 {
                    append_sse_slice(block_head, block_len, &rest[..pos]);
                }
                if rest[pos] == b'\r' {
                    *pending_cr = true;
                } else {
                    *pending_nl = true;
                }
                rest = &rest[pos + 1..];
            }
            None => {
                append_sse_slice(block_head, block_len, rest);
                break;
            }
        }
    }
}

fn feed_ndjson_bytes(scanner: &mut NdjsonLineScanner, last_line_done: &mut bool, mut rest: &[u8]) {
    while !rest.is_empty() {
        match memchr::memchr(b'\n', rest) {
            Some(pos) => {
                scanner.feed_line_bytes(&rest[..pos]);
                *last_line_done = scanner.is_line_done();
                scanner.reset();
                rest = &rest[pos + 1..];
            }
            None => {
                scanner.feed_line_bytes(rest);
                break;
            }
        }
    }
}

/// Streaming HTTP/1.1 `Transfer-Encoding: chunked` state machine. Returns
/// `false` on any framing error or trailing bytes past the terminal empty line.
fn feed_chunked_bytes(state: &mut ChunkedState, mut rest: &[u8]) -> bool {
    while !rest.is_empty() {
        match state {
            ChunkedState::SizeLine {
                size,
                saw_digit,
                in_ext,
                pending_cr,
            } => {
                let b = rest[0];
                rest = &rest[1..];
                if *pending_cr {
                    if b != b'\n' {
                        return false;
                    }
                    if !*saw_digit {
                        return false;
                    }
                    let chunk_len = *size;
                    *state = if chunk_len == 0 {
                        ChunkedState::Trailers {
                            line_empty: true,
                            pending_cr: false,
                        }
                    } else {
                        ChunkedState::Data {
                            remaining: chunk_len,
                        }
                    };
                    continue;
                }
                match b {
                    b'\r' => *pending_cr = true,
                    b'\n' => {
                        if !*saw_digit {
                            return false;
                        }
                        let chunk_len = *size;
                        *state = if chunk_len == 0 {
                            ChunkedState::Trailers {
                                line_empty: true,
                                pending_cr: false,
                            }
                        } else {
                            ChunkedState::Data {
                                remaining: chunk_len,
                            }
                        };
                    }
                    b';' => {
                        if !*saw_digit {
                            return false;
                        }
                        *in_ext = true;
                    }
                    _ if *in_ext => {}
                    b' ' | b'\t' => {
                        if *saw_digit {
                            *in_ext = true;
                        } else {
                            return false;
                        }
                    }
                    _ => {
                        let digit = match b {
                            b'0'..=b'9' => (b - b'0') as usize,
                            b'a'..=b'f' => (b - b'a' + 10) as usize,
                            b'A'..=b'F' => (b - b'A' + 10) as usize,
                            _ => return false,
                        };
                        let Some(next) = size.checked_mul(16).and_then(|v| v.checked_add(digit))
                        else {
                            return false;
                        };
                        *size = next;
                        *saw_digit = true;
                    }
                }
            }
            ChunkedState::Data { remaining } => {
                let skip = (*remaining).min(rest.len());
                *remaining -= skip;
                rest = &rest[skip..];
                if *remaining == 0 {
                    *state = ChunkedState::DataCrLf { expect_lf: false };
                }
            }
            ChunkedState::DataCrLf { expect_lf } => {
                let b = rest[0];
                rest = &rest[1..];
                if *expect_lf {
                    if b != b'\n' {
                        return false;
                    }
                    *state = ChunkedState::SizeLine {
                        size: 0,
                        saw_digit: false,
                        in_ext: false,
                        pending_cr: false,
                    };
                } else if b == b'\r' {
                    *expect_lf = true;
                } else {
                    return false;
                }
            }
            ChunkedState::Trailers {
                line_empty,
                pending_cr,
            } => {
                let b = rest[0];
                rest = &rest[1..];
                if *pending_cr {
                    if b != b'\n' {
                        return false;
                    }
                    if *line_empty {
                        *state = ChunkedState::Done;
                    } else {
                        *line_empty = true;
                        *pending_cr = false;
                    }
                    continue;
                }
                match b {
                    b'\r' => *pending_cr = true,
                    b'\n' => {
                        if *line_empty {
                            *state = ChunkedState::Done;
                        } else {
                            *line_empty = true;
                        }
                    }
                    _ => *line_empty = false,
                }
            }
            ChunkedState::Done => return false,
        }
    }
    true
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn process_hash_salt() -> u64 {
    static SALT: OnceLock<u64> = OnceLock::new();
    *SALT.get_or_init(|| {
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u64(0x9e37_79b9_7f4a_7c15);
        h.finish() | 1
    })
}

#[derive(Clone, Copy)]
struct FastU64BuildHasher {
    salt: u64,
}

impl FastU64BuildHasher {
    fn new() -> Self {
        Self {
            salt: process_hash_salt(),
        }
    }
}

struct FastU64Hasher {
    state: u64,
}

impl Hasher for FastU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.state
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.state;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.state = h;
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.state = splitmix64(self.state ^ value);
    }
}

impl BuildHasher for FastU64BuildHasher {
    type Hasher = FastU64Hasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastU64Hasher { state: self.salt }
    }
}

type FastU64Map<V> = HashMap<u64, V, FastU64BuildHasher>;

const MIN_WARM_TRACKER_ENTRIES: usize = 4_096;
const MAX_WARM_TRACKER_ENTRIES: usize = 65_536;
const WARM_TRACKER_ENTRIES_PER_LANE: usize = 4;

struct WarmSet {
    seen: FastU64Map<u64>,
    ring: VecDeque<(u64, u64)>,
    tick: u64,
    insert_epoch: u64,
    evict_epoch: u64,
}

impl WarmSet {
    fn new() -> Self {
        Self {
            seen: HashMap::with_hasher(FastU64BuildHasher::new()),
            ring: VecDeque::new(),
            tick: 0,
            insert_epoch: 0,
            evict_epoch: 0,
        }
    }

    fn mark_locked(&mut self, max_entries: usize, affinity_hash: u64) {
        let refresh_window = (max_entries / 2).max(1) as u64;
        let prev = self.seen.get(&affinity_hash).copied();
        if let Some(prev_tick) = prev {
            if self.tick.saturating_sub(prev_tick) < refresh_window {
                return;
            }
        }
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        if prev.is_none() {
            self.insert_epoch = self.insert_epoch.wrapping_add(1);
        }
        self.seen.insert(affinity_hash, tick);
        self.ring.push_back((affinity_hash, tick));

        // Keep `ring` strictly bounded by `2 * max_entries` even under fixed-set
        // refresh-only traffic where the oldest live entry sits pinned at the front.
        // Popping stale leading entries is O(1); when `ring` still exceeds `2 * cap`
        // we compact once in O(cap), yielding strictly amortized O(1) cost while
        // preserving exact LRU eviction order.
        let max_ring = max_entries.saturating_mul(2);
        while self.ring.len() > max_ring {
            if let Some((old_hash, old_tick)) = self.ring.front().copied() {
                if self.seen.get(&old_hash) != Some(&old_tick) {
                    self.ring.pop_front();
                    continue;
                }
            }
            break;
        }
        if self.ring.len() > max_ring {
            let seen = &self.seen;
            self.ring.retain(|(h, t)| seen.get(h) == Some(t));
        }
        while self.seen.len() > max_entries {
            let Some((old_hash, old_tick)) = self.ring.pop_front() else {
                break;
            };
            if self.seen.get(&old_hash) == Some(&old_tick) {
                self.seen.remove(&old_hash);
                self.evict_epoch = self.evict_epoch.wrapping_add(1);
            }
        }
    }
}

struct WarmTrackerInner {
    /// Primary session keys (one per completed session, full `max_entries` cap).
    primary: WarmSet,
    /// Optional legacy-affinity secondary keys for single-message turns, kept in
    /// a dedicated bounded LRU so single-message traffic never steals primary
    /// session capacity (`#2381 rev #9366` NOTE 2). Stays empty under normal
    /// multi-message sessions.
    secondary: WarmSet,
}

impl WarmTrackerInner {
    #[inline]
    fn is_empty(&self) -> bool {
        self.primary.seen.is_empty() && self.secondary.seen.is_empty()
    }

    #[inline]
    fn contains_key(&self, affinity_hash: u64) -> bool {
        self.primary.seen.contains_key(&affinity_hash)
            || (!self.secondary.seen.is_empty() && self.secondary.seen.contains_key(&affinity_hash))
    }

    #[inline]
    fn insert_epoch(&self) -> u64 {
        self.primary
            .insert_epoch
            .wrapping_add(self.secondary.insert_epoch)
    }

    #[inline]
    fn evict_epoch(&self) -> u64 {
        self.primary
            .evict_epoch
            .wrapping_add(self.secondary.evict_epoch)
    }
}

/// Bounded amortized-`O(1)` set of DP-EP session affinity hashes that have
/// completed at least one turn cleanly on a rank.
///
/// Recording only on clean turn completion (before client TCP FIN) guarantees:
/// - Cold-arrival storms (`t = 0`, 0 completed turns) observe [`Self::is_empty`]
///   without locking and stay 100% pure FIFO.
/// - Returning multi-turn continuations arriving immediately after Turn 0's
///   `[DONE]` frame already observe their hash registered as warm.
pub(super) struct WarmSessionTracker {
    max_entries: usize,
    non_empty: AtomicBool,
    inner: Mutex<WarmTrackerInner>,
}

impl WarmSessionTracker {
    pub(super) fn for_fleet_capacity(fleet_capacity: usize) -> Self {
        let cap = fleet_capacity
            .saturating_mul(WARM_TRACKER_ENTRIES_PER_LANE)
            .clamp(MIN_WARM_TRACKER_ENTRIES, MAX_WARM_TRACKER_ENTRIES);
        Self::with_capacity(cap)
    }

    pub(super) fn with_capacity(max_entries: usize) -> Self {
        let cap = max_entries.max(1);
        Self {
            max_entries: cap,
            non_empty: AtomicBool::new(false),
            inner: Mutex::new(WarmTrackerInner {
                primary: WarmSet::new(),
                secondary: WarmSet::new(),
            }),
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        !self.non_empty.load(Ordering::Acquire)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn mark_warm(&self, affinity_hash: u64) {
        self.mark_warm_pair(affinity_hash, None);
    }

    pub(super) fn mark_warm_pair(&self, primary: u64, secondary: Option<u64>) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.primary.mark_locked(self.max_entries, primary);
        if let Some(extra) = secondary {
            if extra != primary {
                inner.secondary.mark_locked(self.max_entries, extra);
            }
        }
        self.non_empty.store(!inner.is_empty(), Ordering::Release);
    }

    #[cfg(test)]
    pub(super) fn is_warm(&self, affinity_hash: u64) -> bool {
        if self.is_empty() {
            return false;
        }
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.contains_key(affinity_hash)
    }

    #[cfg(test)]
    pub(super) fn is_warm_request(&self, request: &super::wire::Request) -> bool {
        if self.is_empty() {
            return false;
        }
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        request_matches_warm_set(request, |h| inner.contains_key(h))
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .primary
            .seen
            .len()
    }

    #[cfg(test)]
    pub(super) fn ring_len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .primary
            .ring
            .len()
    }

    #[cfg(test)]
    pub(super) fn secondary_len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .secondary
            .seen
            .len()
    }

    #[cfg(test)]
    pub(super) fn secondary_ring_len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .secondary
            .ring
            .len()
    }
}

/// Token attached to a dispatched continuous DP-EP [`super::relay_mux::LaneJob`]
/// and explicitly recorded only when the turn finishes cleanly on the owner rank.
pub(super) struct WarmSessionMark {
    tracker: Arc<WarmSessionTracker>,
    primary: u64,
    secondary: Option<u64>,
}

impl WarmSessionMark {
    pub(super) fn new_with_secondary(
        tracker: Arc<WarmSessionTracker>,
        primary: u64,
        secondary: Option<u64>,
    ) -> Self {
        Self {
            tracker,
            primary,
            secondary,
        }
    }

    pub(super) fn record(self) {
        self.tracker.mark_warm_pair(self.primary, self.secondary);
    }
}

/// Sentinel slot index for null links / exhausted cursors in [`QueueSlab`].
const SLAB_NONE: u32 = u32::MAX;

const WARM_CACHE_UNKNOWN: u8 = 0;
const WARM_CACHE_COLD: u8 = 1;
const WARM_CACHE_WARM: u8 = 2;

/// Compact exact tag for the standard DP-EP generation routes so mixed-route
/// scans compare 1 byte in [`SlotMeta`] without touching the ~700 B [`Incoming`]
/// payload or allocating a `String` for `selected_path`.
#[inline]
fn route_path_tag(path: &str) -> u8 {
    match path {
        "/v1/chat/completions" => 1,
        "/v1/responses" => 2,
        "/v1/messages" => 3,
        "/anthropic/v1/messages" => 4,
        "/v1/completions" => 5,
        "/api/chat" => 6,
        _ => 0,
    }
}

/// Compact 32-byte L1-resident metadata stored in Structure-of-Arrays layout
/// alongside [`QueueSlab::payloads`], keeping cold-prefix and route scans inside
/// L1 cache without touching [`Incoming`] payloads.
#[derive(Clone, Copy)]
struct SlotMeta {
    prev: u32,
    next: u32,
    seq: u64,
    warm_stamp: u64,
    warm_state: u8,
    path_tag: u8,
    live: bool,
}

/// Intrusive doubly-linked slab queue with Structure-of-Arrays metadata.
///
/// Supports O(1) push at tail and O(1) unlink/removal at any position (front,
/// middle, tail, dead client, or warm bypass) with zero `Incoming` copies,
/// zero per-pop scratch `Vec` allocations, and L1-compact cursor traversal.
struct QueueSlab {
    meta: Vec<SlotMeta>,
    payloads: Vec<Option<Incoming>>,
    /// Intrusive singly-linked free list threaded through `SlotMeta::next` of
    /// dead slots (`SLAB_NONE` when empty), avoiding any separate `Vec<u32>`
    /// allocation or reallocation during pops.
    free_head: u32,
    head: u32,
    tail: u32,
    len: usize,
    next_seq: u64,
}

impl QueueSlab {
    fn new() -> Self {
        Self {
            meta: Vec::new(),
            payloads: Vec::new(),
            free_head: SLAB_NONE,
            head: SLAB_NONE,
            tail: SLAB_NONE,
            len: 0,
            next_seq: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn is_live(&self, idx: u32) -> bool {
        self.meta.get(idx as usize).is_some_and(|m| m.live)
    }

    #[inline]
    fn next_of(&self, idx: u32) -> u32 {
        self.meta[idx as usize].next
    }

    #[inline]
    fn seq_of(&self, idx: u32) -> u64 {
        self.meta[idx as usize].seq
    }

    #[inline]
    fn path_tag_of(&self, idx: u32) -> u8 {
        self.meta[idx as usize].path_tag
    }

    #[inline]
    fn payload(&self, idx: u32) -> &Incoming {
        self.payloads[idx as usize]
            .as_ref()
            .expect("live slab slot holds Incoming")
    }

    fn push_back(&mut self, incoming: Incoming) -> u32 {
        let tag = route_path_tag(&incoming.request.path);
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        let old_tail = self.tail;
        let meta = SlotMeta {
            prev: old_tail,
            next: SLAB_NONE,
            seq,
            warm_stamp: 0,
            warm_state: WARM_CACHE_UNKNOWN,
            path_tag: tag,
            live: true,
        };
        let idx = if self.free_head != SLAB_NONE {
            let reused = self.free_head;
            self.free_head = self.meta[reused as usize].next;
            self.meta[reused as usize] = meta;
            self.payloads[reused as usize] = Some(incoming);
            reused
        } else {
            let idx = u32::try_from(self.meta.len()).expect("queue slot count fits u32");
            self.meta.push(meta);
            self.payloads.push(Some(incoming));
            idx
        };
        if old_tail != SLAB_NONE {
            self.meta[old_tail as usize].next = idx;
        } else {
            self.head = idx;
        }
        self.tail = idx;
        self.len += 1;
        idx
    }

    #[inline]
    fn unlink_and_take(&mut self, idx: u32) -> (u32, u32, Incoming) {
        let m = &mut self.meta[idx as usize];
        debug_assert!(m.live, "unlinking dead slab slot");
        let prev = m.prev;
        let next = m.next;
        m.live = false;
        m.prev = SLAB_NONE;
        m.next = self.free_head;
        self.free_head = idx;
        if prev != SLAB_NONE {
            self.meta[prev as usize].next = next;
        } else {
            self.head = next;
        }
        if next != SLAB_NONE {
            self.meta[next as usize].prev = prev;
        } else {
            self.tail = prev;
        }
        self.len = self.len.saturating_sub(1);
        let item = self.payloads[idx as usize]
            .take()
            .expect("live slab slot holds Incoming");
        (prev, next, item)
    }

    #[inline]
    fn maybe_compact(&mut self) {
        if self.len == 0 && self.meta.len() > 256 {
            self.meta.clear();
            self.payloads.clear();
            self.meta.shrink_to(256);
            self.payloads.shrink_to(256);
            self.free_head = SLAB_NONE;
        }
    }

    fn drain_to_deque(&mut self) -> VecDeque<Incoming> {
        let mut out = VecDeque::with_capacity(self.len);
        let mut cur = self.head;
        while cur != SLAB_NONE {
            let next = self.meta[cur as usize].next;
            if let Some(item) = self.payloads[cur as usize].take() {
                out.push_back(item);
            }
            cur = next;
        }
        self.meta.clear();
        self.payloads.clear();
        self.free_head = SLAB_NONE;
        self.head = SLAB_NONE;
        self.tail = SLAB_NONE;
        self.len = 0;
        out
    }

    #[cfg(test)]
    fn from_deque(entries: VecDeque<Incoming>) -> Self {
        let mut slab = Self {
            meta: Vec::with_capacity(entries.len()),
            payloads: Vec::with_capacity(entries.len()),
            free_head: SLAB_NONE,
            head: SLAB_NONE,
            tail: SLAB_NONE,
            len: 0,
            next_seq: 0,
        };
        for item in entries {
            slab.push_back(item);
        }
        slab
    }

    #[cfg(test)]
    fn iter(&self) -> QueueSlabIter<'_> {
        QueueSlabIter {
            slab: self,
            cur: self.head,
        }
    }
}

#[cfg(test)]
struct QueueSlabIter<'a> {
    slab: &'a QueueSlab,
    cur: u32,
}

#[cfg(test)]
impl<'a> Iterator for QueueSlabIter<'a> {
    type Item = &'a Incoming;

    fn next(&mut self) -> Option<Self::Item> {
        if self.cur == SLAB_NONE {
            return None;
        }
        let idx = self.cur;
        self.cur = self.slab.next_of(idx);
        Some(self.slab.payload(idx))
    }
}

struct QueueState {
    entries: QueueSlab,
    warm_bypasses: usize,
    prune_cursor: u32,
    /// Tail node of the leading contiguous prefix proven cold at
    /// `cold_prefix_epoch` (`SLAB_NONE` when empty). Maintained in O(1) on
    /// push and removal so subsequent warm-bypass scans skip known-cold fronts
    /// in a single jump.
    cold_prefix_tail: u32,
    cold_prefix_epoch: u64,
    last_prune: Option<Instant>,
    closed: bool,
}

impl QueueState {
    fn new() -> Self {
        Self {
            entries: QueueSlab::new(),
            warm_bypasses: 0,
            prune_cursor: SLAB_NONE,
            cold_prefix_tail: SLAB_NONE,
            cold_prefix_epoch: 0,
            last_prune: None,
            closed: false,
        }
    }

    #[cfg(test)]
    fn from_deque(entries: VecDeque<Incoming>, warm_bypasses: usize) -> Self {
        Self {
            entries: QueueSlab::from_deque(entries),
            warm_bypasses,
            prune_cursor: SLAB_NONE,
            cold_prefix_tail: SLAB_NONE,
            cold_prefix_epoch: 0,
            last_prune: None,
            closed: false,
        }
    }

    #[inline]
    fn remove_slot(&mut self, idx: u32) -> Incoming {
        let (prev, next, item) = self.entries.unlink_and_take(idx);
        if self.prune_cursor == idx {
            self.prune_cursor = next;
        }
        if self.cold_prefix_tail == idx {
            self.cold_prefix_tail = prev;
        }
        if self.entries.is_empty() {
            self.prune_cursor = SLAB_NONE;
            self.cold_prefix_tail = SLAB_NONE;
            self.entries.maybe_compact();
        }
        item
    }

    /// Extend `cold_prefix_tail` forward across any leading contiguous nodes
    /// already cached as cold for `insert_epoch` (amortized O(1) per node).
    #[inline]
    fn advance_cold_prefix_tail(&mut self, insert_epoch: u64) {
        if self.cold_prefix_epoch != insert_epoch {
            self.cold_prefix_epoch = insert_epoch;
            self.cold_prefix_tail = SLAB_NONE;
        }
        let mut cur = if self.cold_prefix_tail == SLAB_NONE {
            self.entries.head
        } else {
            self.entries.next_of(self.cold_prefix_tail)
        };
        while cur != SLAB_NONE {
            let m = &self.entries.meta[cur as usize];
            if m.warm_state == WARM_CACHE_COLD && m.warm_stamp == insert_epoch {
                self.cold_prefix_tail = cur;
                cur = m.next;
            } else {
                break;
            }
        }
    }
}

/// Bounded DP-EP continuous admission queue shared between the accept path
/// ([`DpEpAdmissionSender`]) and the single collector loop in [`super::dp_ep::run_dp_ep`].
pub(super) struct DpEpAdmissionQueue {
    max_queue: usize,
    warm_tracker: Arc<WarmSessionTracker>,
    senders: AtomicUsize,
    state: Mutex<QueueState>,
    wake: Condvar,
}

/// Cloneable non-blocking producer handle held by [`super::admission::IncomingSink::DpEp`].
///
/// Tracks live producer count via an atomic refcount so dropping all accept
/// producers wakes the collector with clean disconnection semantics matching
/// `std::sync::mpsc::SyncSender`.
pub(super) struct DpEpAdmissionSender {
    queue: Arc<DpEpAdmissionQueue>,
}

impl Clone for DpEpAdmissionSender {
    fn clone(&self) -> Self {
        self.queue.senders.fetch_add(1, Ordering::Relaxed);
        Self {
            queue: Arc::clone(&self.queue),
        }
    }
}

impl Drop for DpEpAdmissionSender {
    fn drop(&mut self) {
        if self.queue.senders.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _guard = self
                .queue
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.queue.wake.notify_all();
        }
    }
}

impl DpEpAdmissionSender {
    pub(super) fn try_push(&self, incoming: Incoming) -> Result<(), Box<Incoming>> {
        self.queue.try_push(incoming)
    }
}

fn drop_closed_clients(dead: Vec<Incoming>) {
    for mut item in dead {
        super::client_capture::client_gone(&mut item);
    }
}

/// Probe at most `budget` queued entries starting from `state.prune_cursor`
/// (wrapping around the slab list) for disconnected TCP peers, unlinking dead
/// sockets into `dead` in O(1) each with zero memmoves. When `stop_on_first` is
/// true (`try_push` full-queue path), returns immediately once a single slot
/// has been freed.
fn extract_closed_entries_bounded(
    state: &mut QueueState,
    budget: usize,
    stop_on_first: bool,
    dead: &mut Vec<Incoming>,
) {
    if state.entries.is_empty() || budget == 0 {
        state.prune_cursor = SLAB_NONE;
        return;
    }
    let mut cur = if state.prune_cursor != SLAB_NONE && state.entries.is_live(state.prune_cursor) {
        state.prune_cursor
    } else {
        state.entries.head
    };
    let limit = budget.min(state.entries.len());
    for _ in 0..limit {
        if cur == SLAB_NONE {
            cur = state.entries.head;
            if cur == SLAB_NONE {
                break;
            }
        }
        let next = state.entries.next_of(cur);
        if state.entries.payload(cur).stream.peer_closed() {
            dead.push(state.remove_slot(cur));
            cur = next;
            if stop_on_first {
                break;
            }
        } else {
            cur = next;
        }
    }
    state.prune_cursor = if state.entries.is_empty() {
        SLAB_NONE
    } else {
        cur
    };
}

fn pop_first_live(state: &mut QueueState, dead: &mut Vec<Incoming>) -> Option<Incoming> {
    while state.entries.head != SLAB_NONE {
        let head = state.entries.head;
        let item = state.remove_slot(head);
        if item.stream.peer_closed() {
            dead.push(item);
        } else {
            return Some(item);
        }
    }
    None
}

/// Pop up to `width` items matching `(path_tag, path)` in exact FIFO order from
/// `state.entries`, leaving other-path items in their original relative order
/// with O(1) per-node unlinks and zero `Incoming` copies.
fn pop_fifo_matching(
    state: &mut QueueState,
    wave: &mut Vec<Incoming>,
    width: usize,
    path_tag: u8,
    path: &str,
    dead: &mut Vec<Incoming>,
) {
    let mut cur = state.entries.head;
    while wave.len() < width && cur != SLAB_NONE {
        let next = state.entries.next_of(cur);
        if state.entries.payload(cur).stream.peer_closed() {
            dead.push(state.remove_slot(cur));
            cur = next;
            continue;
        }
        let matches = if path_tag != 0 {
            state.entries.path_tag_of(cur) == path_tag
        } else {
            state.entries.path_tag_of(cur) == 0 && state.entries.payload(cur).request.path == path
        };
        if matches {
            wave.push(state.remove_slot(cur));
        }
        cur = next;
    }
}

#[inline]
fn is_warm_slot(
    idx: u32,
    entries: &mut QueueSlab,
    warm_inner: &WarmTrackerInner,
    insert_epoch: u64,
    evict_epoch: u64,
) -> bool {
    let m = &entries.meta[idx as usize];
    if m.warm_state == WARM_CACHE_WARM && m.warm_stamp == evict_epoch {
        return true;
    }
    if m.warm_state == WARM_CACHE_COLD && m.warm_stamp == insert_epoch {
        return false;
    }
    let warm = request_matches_warm_set(&entries.payload(idx).request, |h| {
        warm_inner.contains_key(h)
    });
    let m = &mut entries.meta[idx as usize];
    if warm {
        m.warm_state = WARM_CACHE_WARM;
        m.warm_stamp = evict_epoch;
    } else {
        m.warm_state = WARM_CACHE_COLD;
        m.warm_stamp = insert_epoch;
    }
    warm
}

/// Pop up to `width` live items under contention (`entries.len() > width`) using
/// warm-continuation prioritization guarded by [`WARM_ADMISSION_BURST_CAP`].
///
/// Runs with O(1) in-place intrusive slab unlinks (zero `Incoming` copies and
/// zero per-pop scratch allocations), epoch-cached per-entry warm checks,
/// O(1) cold-prefix skipping via `cold_prefix_tail`, and rate-limited
/// speculative `peer_closed()` sweeps.
///
/// Lock ordering is strictly `queue.state` -> `warm_tracker.inner`; callers must
/// never acquire `queue.state` while holding `warm_tracker.inner`.
fn pop_prioritized_batch(
    state: &mut QueueState,
    warm_tracker: &WarmSessionTracker,
    width: usize,
    dead: &mut Vec<Incoming>,
) -> Vec<Incoming> {
    if state.entries.is_empty() || width == 0 {
        return Vec::new();
    }
    let now = Instant::now();
    if state
        .last_prune
        .is_none_or(|t| now.saturating_duration_since(t) >= SPECULATIVE_PRUNE_INTERVAL)
    {
        state.last_prune = Some(now);
        extract_closed_entries_bounded(state, PRUNE_SCAN_BUDGET, false, dead);
        if state.entries.is_empty() {
            state.warm_bypasses = 0;
            return Vec::new();
        }
    }

    // Uncontested or cold-ramp fast path: exact arrival-order FIFO.
    if state.entries.len() <= width || warm_tracker.is_empty() {
        let Some(first) = pop_first_live(state, dead) else {
            state.warm_bypasses = 0;
            return Vec::new();
        };
        let path_tag = route_path_tag(&first.request.path);
        let custom_path = (path_tag == 0).then(|| first.request.path.clone());
        let mut wave = Vec::with_capacity(width.min(state.entries.len() + 1));
        wave.push(first);
        pop_fifo_matching(
            state,
            &mut wave,
            width,
            path_tag,
            custom_path.as_deref().unwrap_or(""),
            dead,
        );
        if state.entries.is_empty() {
            state.warm_bypasses = 0;
        }
        return wave;
    }

    let warm_inner = warm_tracker
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if warm_inner.is_empty() {
        drop(warm_inner);
        let Some(first) = pop_first_live(state, dead) else {
            state.warm_bypasses = 0;
            return Vec::new();
        };
        let path_tag = route_path_tag(&first.request.path);
        let custom_path = (path_tag == 0).then(|| first.request.path.clone());
        let mut wave = Vec::with_capacity(width.min(state.entries.len() + 1));
        wave.push(first);
        pop_fifo_matching(
            state,
            &mut wave,
            width,
            path_tag,
            custom_path.as_deref().unwrap_or(""),
            dead,
        );
        if state.entries.is_empty() {
            state.warm_bypasses = 0;
        }
        return wave;
    }

    let insert_epoch = warm_inner.insert_epoch();
    let evict_epoch = warm_inner.evict_epoch();
    if state.cold_prefix_epoch != insert_epoch {
        state.cold_prefix_epoch = insert_epoch;
        state.cold_prefix_tail = SLAB_NONE;
    }

    let mut wave = Vec::with_capacity(width.min(state.entries.len()));
    let mut has_selected_path = false;
    let mut selected_path_tag: u8 = 0;
    let mut selected_custom_path: Option<String> = None;

    let mut oldest_cursor = state.entries.head;
    let mut warm_cursor = SLAB_NONE;
    let mut warm_exhausted = false;

    while wave.len() < width {
        while oldest_cursor != SLAB_NONE && has_selected_path {
            let matches = if selected_path_tag != 0 {
                state.entries.path_tag_of(oldest_cursor) == selected_path_tag
            } else {
                state.entries.path_tag_of(oldest_cursor) == 0
                    && state.entries.payload(oldest_cursor).request.path
                        == selected_custom_path.as_deref().unwrap_or("")
            };
            if matches {
                break;
            }
            oldest_cursor = state.entries.next_of(oldest_cursor);
        }
        if oldest_cursor == SLAB_NONE {
            break;
        }
        if state.entries.payload(oldest_cursor).stream.peer_closed() {
            let next = state.entries.next_of(oldest_cursor);
            if warm_cursor == oldest_cursor {
                warm_cursor = next;
            }
            dead.push(state.remove_slot(oldest_cursor));
            oldest_cursor = next;
            continue;
        }

        let oldest_warm = is_warm_slot(
            oldest_cursor,
            &mut state.entries,
            &warm_inner,
            insert_epoch,
            evict_epoch,
        );
        if oldest_warm {
            let next = state.entries.next_of(oldest_cursor);
            if warm_cursor == oldest_cursor {
                warm_cursor = next;
            }
            let item = state.remove_slot(oldest_cursor);
            oldest_cursor = next;
            if !has_selected_path {
                has_selected_path = true;
                selected_path_tag = route_path_tag(&item.request.path);
                if selected_path_tag == 0 {
                    selected_custom_path = Some(item.request.path.clone());
                }
            }
            wave.push(item);
            continue;
        }

        if state.warm_bypasses < WARM_ADMISSION_BURST_CAP && !warm_exhausted {
            let oldest_seq = state.entries.seq_of(oldest_cursor);
            if warm_cursor == SLAB_NONE || state.entries.seq_of(warm_cursor) <= oldest_seq {
                warm_cursor = state.entries.next_of(oldest_cursor);
            }
            if state.cold_prefix_tail != SLAB_NONE && warm_cursor != SLAB_NONE {
                let tail_seq = state.entries.seq_of(state.cold_prefix_tail);
                if state.entries.seq_of(warm_cursor) <= tail_seq {
                    warm_cursor = state.entries.next_of(state.cold_prefix_tail);
                }
            }

            let mut found_warm = SLAB_NONE;
            while warm_cursor != SLAB_NONE {
                let matches = if !has_selected_path {
                    true
                } else if selected_path_tag != 0 {
                    state.entries.path_tag_of(warm_cursor) == selected_path_tag
                } else {
                    state.entries.path_tag_of(warm_cursor) == 0
                        && state.entries.payload(warm_cursor).request.path
                            == selected_custom_path.as_deref().unwrap_or("")
                };
                if matches
                    && is_warm_slot(
                        warm_cursor,
                        &mut state.entries,
                        &warm_inner,
                        insert_epoch,
                        evict_epoch,
                    )
                {
                    found_warm = warm_cursor;
                    break;
                }
                warm_cursor = state.entries.next_of(warm_cursor);
            }

            if found_warm != SLAB_NONE {
                warm_cursor = state.entries.next_of(found_warm);
                if warm_cursor == SLAB_NONE {
                    warm_exhausted = true;
                }
                if state.entries.payload(found_warm).stream.peer_closed() {
                    dead.push(state.remove_slot(found_warm));
                    continue;
                }
                let item = state.remove_slot(found_warm);
                state.warm_bypasses += 1;
                if !has_selected_path {
                    has_selected_path = true;
                    selected_path_tag = route_path_tag(&item.request.path);
                    if selected_path_tag == 0 {
                        selected_custom_path = Some(item.request.path.clone());
                    }
                }
                wave.push(item);
                continue;
            }
            warm_exhausted = true;
        }

        // Bounded anti-starvation guarantee (or no matching warm entries remain):
        // oldest waiting cold arrival admits now.
        let resets_bypass = oldest_cursor == state.entries.head;
        let next = state.entries.next_of(oldest_cursor);
        if warm_cursor == oldest_cursor {
            warm_cursor = next;
        }
        let item = state.remove_slot(oldest_cursor);
        oldest_cursor = next;
        if resets_bypass {
            state.warm_bypasses = 0;
        }
        if !has_selected_path {
            has_selected_path = true;
            selected_path_tag = route_path_tag(&item.request.path);
            if selected_path_tag == 0 {
                selected_custom_path = Some(item.request.path.clone());
            }
        }
        wave.push(item);
    }

    state.advance_cold_prefix_tail(insert_epoch);
    if state.warm_bypasses > 0 {
        let any_cold_remaining = if state.cold_prefix_tail != SLAB_NONE {
            true
        } else {
            let mut cur = state.entries.head;
            let mut found_cold = false;
            while cur != SLAB_NONE {
                if !is_warm_slot(
                    cur,
                    &mut state.entries,
                    &warm_inner,
                    insert_epoch,
                    evict_epoch,
                ) {
                    found_cold = true;
                    break;
                }
                cur = state.entries.next_of(cur);
            }
            found_cold
        };
        if !any_cold_remaining {
            state.warm_bypasses = 0;
        }
    }
    drop(warm_inner);
    wave
}

impl DpEpAdmissionQueue {
    pub(super) fn new(
        max_queue: usize,
        warm_tracker: Arc<WarmSessionTracker>,
    ) -> (DpEpAdmissionSender, Arc<Self>) {
        let queue = Arc::new(Self {
            max_queue: max_queue.max(1),
            warm_tracker,
            senders: AtomicUsize::new(1),
            state: Mutex::new(QueueState::new()),
            wake: Condvar::new(),
        });
        let sender = DpEpAdmissionSender {
            queue: Arc::clone(&queue),
        };
        (sender, queue)
    }

    pub(super) fn try_push(&self, incoming: Incoming) -> Result<(), Box<Incoming>> {
        let mut dead = Vec::new();
        let result = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.closed {
                Err(Box::new(incoming))
            } else {
                if state.entries.len() >= self.max_queue {
                    extract_closed_entries_bounded(&mut state, PRUNE_SCAN_BUDGET, true, &mut dead);
                }
                if state.entries.len() >= self.max_queue {
                    Err(Box::new(incoming))
                } else {
                    state.entries.push_back(incoming);
                    self.wake.notify_one();
                    Ok(())
                }
            }
        };
        drop_closed_clients(dead);
        result
    }

    /// Reap disconnected queued clients (bounded to [`PRUNE_SCAN_BUDGET`] probes
    /// per call across a rotating cursor so large `--max-queue` values never
    /// serialize on `O(max_queue)` syscalls), freeing `--max-queue` slots,
    /// `Drain` lanes, and prompt memory outside the queue lock.
    pub(super) fn prune_closed(&self) -> usize {
        let mut dead = Vec::new();
        {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.last_prune = Some(Instant::now());
            extract_closed_entries_bounded(&mut state, PRUNE_SCAN_BUDGET, false, &mut dead);
        }
        let pruned = dead.len();
        drop_closed_clients(dead);
        pruned
    }

    pub(super) fn close(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.closed = true;
        self.wake.notify_all();
    }

    pub(super) fn drain_all(&self) -> VecDeque<Incoming> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.prune_cursor = SLAB_NONE;
        state.cold_prefix_tail = SLAB_NONE;
        state.warm_bypasses = 0;
        state.entries.drain_to_deque()
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .len()
    }

    /// Wait for the next continuous DP-EP batch, resolving post-wake free
    /// capacity (`fleet_capacity - inflight`) and idle-vs-active gather policy
    /// after the first live arrival wakes the collector.
    ///
    /// Under contention (`queued > width`), selects returning warm continuations
    /// ahead of brand-new cold Turn-0 arrivals subject to
    /// [`WARM_ADMISSION_BURST_CAP`].
    pub(super) fn collect_continuous_wave(
        &self,
        fleet_capacity: usize,
        current_inflight: impl Fn() -> usize,
        epoch_active: impl Fn() -> bool,
        world_aborted: impl Fn() -> bool,
        heads: &HeadArrivals,
        idle_gather: GatherPolicy,
    ) -> Option<Vec<Incoming>> {
        let (mut wave, width) = loop {
            let mut dead = Vec::new();
            let got = {
                let mut state = self
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                loop {
                    if crate::serve::shutdown::requested() || world_aborted() {
                        break None;
                    }
                    if !state.entries.is_empty() {
                        let w = fleet_capacity.saturating_sub(current_inflight()).max(1);
                        let picked =
                            pop_prioritized_batch(&mut state, &self.warm_tracker, w, &mut dead);
                        if !picked.is_empty() {
                            break Some(Some((picked, w)));
                        }
                        if !dead.is_empty() {
                            // Release the queue mutex and drop closed sockets before parking.
                            break Some(None);
                        }
                    }
                    if self.senders.load(Ordering::Acquire) == 0 {
                        break None;
                    }
                    let (next, _) = self
                        .wake
                        .wait_timeout(state, SHUTDOWN_POLL)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    state = next;
                }
            };
            drop_closed_clients(dead);
            match got {
                Some(Some(ready)) => break ready,
                Some(None) => continue,
                None => return None,
            }
        };

        if wave.len() >= width
            || idle_gather.settle.is_zero()
            || idle_gather.cap.is_zero()
            || epoch_active()
        {
            return Some(wave);
        }

        // Idle-epoch adaptive gather: collect same-route companions arriving
        // within `quiet_gap` (bounded by `cap`), bridging in-flight body reads.
        let path_tag = route_path_tag(&wave[0].request.path);
        let custom_path = (path_tag == 0).then(|| wave[0].request.path.clone());
        let cap_deadline = Instant::now() + idle_gather.cap;
        let mut quiet_deadline =
            wave.last().expect("wave has at least one arrival").head_at + idle_gather.quiet_gap;
        let mut dead = Vec::new();
        {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            loop {
                let prev_len = wave.len();
                pop_fifo_matching(
                    &mut state,
                    &mut wave,
                    width,
                    path_tag,
                    custom_path.as_deref().unwrap_or(""),
                    &mut dead,
                );
                if wave.len() > prev_len {
                    for added in &wave[prev_len..] {
                        quiet_deadline = quiet_deadline.max(added.head_at + idle_gather.quiet_gap);
                    }
                }
                if wave.len() >= width {
                    break;
                }
                if crate::serve::shutdown::requested() || world_aborted() {
                    break;
                }
                let now = Instant::now();
                if now >= cap_deadline {
                    break;
                }
                if now >= quiet_deadline && heads.outstanding() == 0 {
                    break;
                }
                if self.senders.load(Ordering::Acquire) == 0 && state.entries.is_empty() {
                    break;
                }
                let wake_at = if now < quiet_deadline {
                    quiet_deadline.min(cap_deadline)
                } else {
                    (now + BUSY_POLL).min(cap_deadline)
                };
                let wait = wake_at.saturating_duration_since(now).min(SHUTDOWN_POLL);
                if wait.is_zero() {
                    continue;
                }
                let (next, _) = self
                    .wake
                    .wait_timeout(state, wait)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                state = next;
            }
            pop_fifo_matching(
                &mut state,
                &mut wave,
                width,
                path_tag,
                custom_path.as_deref().unwrap_or(""),
                &mut dead,
            );
        }
        drop_closed_clients(dead);
        Some(wave)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admission::SettleMode;
    use crate::world_proxy::admission::ClientStream;
    use crate::world_proxy::wire::Request;
    use crate::world_proxy::TestSink;
    use std::net::{TcpListener, TcpStream};
    use std::time::Duration;

    fn make_incoming(path: &str, session: &str, body: &str) -> Incoming {
        Incoming {
            stream: ClientStream::Sink(TestSink::default()),
            request: Request {
                method: "POST".into(),
                path: path.into(),
                headers: vec![("X-Session-Id".into(), session.into())],
                body: body.as_bytes().to_vec(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            },
            head_at: Instant::now(),
            _lane: crate::serve::drain::Lane::untracked(),
            capture: None,
        }
    }

    fn make_tcp_incoming(stream: TcpStream, session: &str) -> Incoming {
        Incoming {
            stream: ClientStream::tcp(stream, false),
            request: Request {
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                headers: vec![("X-Session-Id".into(), session.into())],
                body: br#"{"messages":[{"role":"user","content":"hi"}]}"#.to_vec(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            },
            head_at: Instant::now(),
            _lane: crate::serve::drain::Lane::untracked(),
            capture: None,
        }
    }

    fn zero_gather() -> GatherPolicy {
        GatherPolicy {
            settle: Duration::ZERO,
            mode: SettleMode::Adaptive,
            quiet_gap: Duration::ZERO,
            cap: Duration::ZERO,
        }
    }

    fn session_hash(session: &str) -> u64 {
        let incoming = make_incoming("/v1/chat/completions", session, "{}");
        request_affinity_hash(&incoming.request).expect("session header yields affinity hash")
    }

    fn session_label(item: &Incoming) -> &str {
        item.request
            .headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("x-session-id"))
            .map(|(_, v)| v.as_str())
            .unwrap_or("")
    }

    #[test]
    fn warm_session_tracker_bounds_capacity_and_evicts_oldest() {
        let tracker = WarmSessionTracker::with_capacity(4);
        assert!(tracker.is_empty());
        for h in 1..=4u64 {
            tracker.mark_warm(h);
        }
        assert!(!tracker.is_empty());
        assert_eq!(tracker.len(), 4);
        for h in 1..=4u64 {
            assert!(tracker.is_warm(h));
        }

        // Refreshing `1` after advancing tick past refresh_window keeps `1` alive when `5` arrives,
        // evicting `2` (now oldest) instead.
        tracker.mark_warm(1);
        tracker.mark_warm(5);
        assert_eq!(tracker.len(), 4);
        assert!(tracker.is_warm(1), "refreshed entry 1 must stay warm");
        assert!(
            !tracker.is_warm(2),
            "oldest unrefreshed entry 2 must evict at cap=4"
        );
        assert!(tracker.is_warm(5));

        // Burst of 100 distinct hashes never exceeds capacity.
        for h in 100..200u64 {
            tracker.mark_warm(h);
            assert!(tracker.len() <= 4);
        }
        assert!(tracker.is_warm(199));
        assert!(!tracker.is_warm(100));
    }

    #[test]
    fn dp_ep_queue_preserves_fifo_when_cold_or_uncontested() {
        let tracker = Arc::new(WarmSessionTracker::with_capacity(64));
        let (tx, queue) = DpEpAdmissionQueue::new(16, Arc::clone(&tracker));
        let heads = HeadArrivals::default();

        // Cold ramp (`tracker.is_empty()`): strict FIFO even under contention (`width = 2`, 5 queued).
        for i in 0..5 {
            tx.try_push(make_incoming(
                "/v1/chat/completions",
                &format!("cold-{i}"),
                "{}",
            ))
            .ok()
            .expect("push cold");
        }
        let w1 = queue
            .collect_continuous_wave(2, || 0, || true, || false, &heads, zero_gather())
            .expect("wave 1");
        let names1: Vec<&str> = w1.iter().map(session_label).collect();
        assert_eq!(names1, vec!["cold-0", "cold-1"]);

        // Uncontested (`entries.len() <= width`): strict FIFO even when warm sessions exist.
        tracker.mark_warm(session_hash("cold-4"));
        let w2 = queue
            .collect_continuous_wave(4, || 0, || true, || false, &heads, zero_gather())
            .expect("wave 2");
        let names2: Vec<&str> = w2.iter().map(session_label).collect();
        assert_eq!(names2, vec!["cold-2", "cold-3", "cold-4"]);
    }

    #[test]
    fn dp_ep_queue_prioritizes_warm_continuations_with_bounded_anti_starvation() {
        let tracker = Arc::new(WarmSessionTracker::with_capacity(64));
        for i in 0..6 {
            tracker.mark_warm(session_hash(&format!("warm-{i}")));
        }
        let (tx, queue) = DpEpAdmissionQueue::new(32, Arc::clone(&tracker));
        let heads = HeadArrivals::default();

        // Enqueue 3 cold Turn-0 arrivals ahead of 6 returning warm continuations.
        for i in 0..3 {
            tx.try_push(make_incoming(
                "/v1/chat/completions",
                &format!("cold-{i}"),
                "{}",
            ))
            .ok()
            .expect("push cold");
        }
        for i in 0..6 {
            tx.try_push(make_incoming(
                "/v1/chat/completions",
                &format!("warm-{i}"),
                "{}",
            ))
            .ok()
            .expect("push warm");
        }

        // Drain 1 slot at a time (`fleet_capacity = 4, inflight = 3 -> width = 1`).
        let mut order = Vec::new();
        for _ in 0..9 {
            let w = queue
                .collect_continuous_wave(4, || 3, || true, || false, &heads, zero_gather())
                .expect("admitted");
            assert_eq!(w.len(), 1);
            order.push(session_label(&w[0]).to_string());
        }

        // At most `WARM_ADMISSION_BURST_CAP` (4) warm continuations may bypass `cold-0`,
        // then `cold-0` is unconditionally admitted and the burst cap resets.
        assert_eq!(
            order,
            vec![
                "warm-0", "warm-1", "warm-2", "warm-3", "cold-0", "warm-4", "warm-5", "cold-1",
                "cold-2"
            ]
        );
    }

    #[test]
    fn dp_ep_queue_prunes_closed_clients_before_queue_full_and_keeps_live_bound() {
        let tracker = Arc::new(WarmSessionTracker::with_capacity(64));
        let (tx, queue) = DpEpAdmissionQueue::new(4, Arc::clone(&tracker));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let mut clients = Vec::new();
        let mut servers = Vec::new();
        for _ in 0..6 {
            let c = TcpStream::connect(addr).unwrap();
            let (s, _) = listener.accept().unwrap();
            clients.push(c);
            servers.push(s);
        }

        // Fill `max_queue = 4` with live clients.
        for i in 0..4 {
            let s = servers.remove(0);
            tx.try_push(make_tcp_incoming(s, &format!("s-{i}")))
                .ok()
                .expect("queue has space");
        }
        assert_eq!(queue.len(), 4);

        // 5th live client must be refused (`429 queue_full`) while all 4 are alive.
        let s4 = servers.remove(0);
        let rejected = tx
            .try_push(make_tcp_incoming(s4, "s-4"))
            .expect_err("live full queue must refuse");
        assert_eq!(session_label(&rejected), "s-4");

        // Close clients 0 and 2 while queued.
        let _closed_0 = clients.remove(0);
        let _closed_2 = clients.remove(1);
        drop(_closed_0);
        drop(_closed_2);
        // Wait until kernel delivers TCP FIN so `peer_closed` observes both dead sockets.
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            let remaining_if_pruned = {
                let state = queue.state.lock().unwrap();
                state
                    .entries
                    .iter()
                    .filter(|e| !e.stream.peer_closed())
                    .count()
            };
            if remaining_if_pruned == 2 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }

        // Now pushing 2 new healthy clients succeeds by pruning the 2 dead sockets first!
        tx.try_push(*rejected)
            .ok()
            .expect("dead sockets must be pruned before returning queue_full");
        let s5 = servers.remove(0);
        tx.try_push(make_tcp_incoming(s5, "s-5"))
            .ok()
            .expect("second pruned slot accepts live client");
        assert_eq!(queue.len(), 4);

        // Pop wave of width 4 and verify only the 4 live clients remain.
        let heads = HeadArrivals::default();
        let wave = queue
            .collect_continuous_wave(4, || 0, || true, || false, &heads, zero_gather())
            .expect("wave");
        let labels: Vec<&str> = wave.iter().map(session_label).collect();
        assert_eq!(labels, vec!["s-1", "s-3", "s-4", "s-5"]);
        drop(clients);
    }

    #[test]
    fn dp_ep_queue_preserves_same_path_grouping_under_priority_selection() {
        let tracker = Arc::new(WarmSessionTracker::with_capacity(64));
        tracker.mark_warm(session_hash("warm-msg"));
        tracker.mark_warm(session_hash("warm-chat"));

        let (tx, queue) = DpEpAdmissionQueue::new(16, Arc::clone(&tracker));
        let heads = HeadArrivals::default();

        tx.try_push(make_incoming("/v1/chat/completions", "cold-chat", "{}"))
            .ok()
            .unwrap();
        tx.try_push(make_incoming("/v1/messages", "warm-msg", "{}"))
            .ok()
            .unwrap();
        tx.try_push(make_incoming("/v1/chat/completions", "warm-chat", "{}"))
            .ok()
            .unwrap();
        tx.try_push(make_incoming("/v1/messages", "cold-msg", "{}"))
            .ok()
            .unwrap();

        // Contested width=2: first selected is `warm-msg` (`/v1/messages`), so
        // wave 1 takes only `/v1/messages` items (`warm-msg`, `cold-msg`).
        let w1 = queue
            .collect_continuous_wave(4, || 2, || true, || false, &heads, zero_gather())
            .expect("messages wave");
        assert!(w1.iter().all(|i| i.request.path == "/v1/messages"));
        let labels1: Vec<&str> = w1.iter().map(session_label).collect();
        assert_eq!(labels1, vec!["warm-msg", "cold-msg"]);

        // Remaining `/v1/chat/completions` items admit cleanly on wave 2.
        let w2 = queue
            .collect_continuous_wave(4, || 2, || true, || false, &heads, zero_gather())
            .expect("chat wave");
        assert!(w2.iter().all(|i| i.request.path == "/v1/chat/completions"));
        let labels2: Vec<&str> = w2.iter().map(session_label).collect();
        assert_eq!(labels2, vec!["cold-chat", "warm-chat"]);
    }

    #[test]
    fn dp_ep_queue_disconnects_cleanly_when_all_senders_drop() {
        let tracker = Arc::new(WarmSessionTracker::with_capacity(16));
        let (tx, queue) = DpEpAdmissionQueue::new(8, tracker);
        let tx2 = tx.clone();
        tx.try_push(make_incoming("/v1/chat/completions", "one", "{}"))
            .ok()
            .unwrap();
        drop(tx);
        drop(tx2);

        let heads = HeadArrivals::default();
        let w1 = queue
            .collect_continuous_wave(4, || 0, || true, || false, &heads, zero_gather())
            .expect("queued item drains before disconnect");
        assert_eq!(w1.len(), 1);
        assert!(
            queue
                .collect_continuous_wave(4, || 0, || true, || false, &heads, zero_gather())
                .is_none(),
            "empty disconnected queue must return None"
        );
    }

    #[test]
    fn dp_ep_queue_reduces_warm_queue_wait_under_saturated_cold_churn_while_bounding_cold_wait() {
        // Deterministic saturated admission model matching continuous 15% cold-arrival
        // churn bursts at C256 / C512 / C1024 / C2048: a burst of cold Turn-0 sessions
        // arrives ahead of returning warm continuations while fleet slots free steadily
        // (`width` slots/tick). Compare FIFO vs `DpEpAdmissionQueue`.
        for (label, cold_burst, warm_burst, width) in [
            ("C256-churn", 32usize, 64usize, 4usize),
            ("C512-churn", 64, 128, 8),
            ("C1024-churn", 128, 256, 16),
            ("C2048-churn", 256, 512, 32),
        ] {
            let total = cold_burst + warm_burst;
            let tracker = Arc::new(WarmSessionTracker::with_capacity(warm_burst * 2));
            for w in 0..warm_burst {
                tracker.mark_warm(session_hash(&format!("warm-{w}")));
            }
            let (tx, queue) = DpEpAdmissionQueue::new(total, Arc::clone(&tracker));
            let heads = HeadArrivals::default();

            for c in 0..cold_burst {
                tx.try_push(make_incoming(
                    "/v1/chat/completions",
                    &format!("cold-{c}"),
                    "{}",
                ))
                .ok()
                .unwrap();
            }
            for w in 0..warm_burst {
                tx.try_push(make_incoming(
                    "/v1/chat/completions",
                    &format!("warm-{w}"),
                    "{}",
                ))
                .ok()
                .unwrap();
            }

            let mut warm_pos_prio = Vec::with_capacity(warm_burst);
            let mut cold_pos_prio = Vec::with_capacity(cold_burst);
            let mut admitted = 0usize;
            while admitted < total {
                let wave = queue
                    .collect_continuous_wave(
                        width * 2,
                        || width,
                        || true,
                        || false,
                        &heads,
                        zero_gather(),
                    )
                    .expect("wave");
                for item in &wave {
                    if session_label(item).starts_with("warm-") {
                        warm_pos_prio.push(admitted);
                    } else {
                        cold_pos_prio.push(admitted);
                    }
                    admitted += 1;
                }
            }

            // Measure an actual plain-FIFO queue draining the exact same workload
            // in batches of `width` (rather than an arithmetic model).
            let mut fifo_entries: VecDeque<Incoming> = VecDeque::with_capacity(total);
            for c in 0..cold_burst {
                fifo_entries.push_back(make_incoming(
                    "/v1/chat/completions",
                    &format!("cold-{c}"),
                    "{}",
                ));
            }
            for w in 0..warm_burst {
                fifo_entries.push_back(make_incoming(
                    "/v1/chat/completions",
                    &format!("warm-{w}"),
                    "{}",
                ));
            }
            let mut warm_pos_fifo = Vec::with_capacity(warm_burst);
            let mut fifo_admitted = 0usize;
            while !fifo_entries.is_empty() {
                for _ in 0..width {
                    let Some(item) = fifo_entries.pop_front() else {
                        break;
                    };
                    if session_label(&item).starts_with("warm-") {
                        warm_pos_fifo.push(fifo_admitted);
                    }
                    fifo_admitted += 1;
                }
            }
            assert_eq!(fifo_admitted, total);
            assert_eq!(warm_pos_fifo.len(), warm_burst);

            let fifo_warm_p50 = warm_pos_fifo[warm_burst / 2];
            let fifo_warm_p95 = warm_pos_fifo[(warm_burst * 95) / 100];
            let prio_warm_p50 = warm_pos_prio[warm_burst / 2];
            let prio_warm_p95 = warm_pos_prio[(warm_burst * 95) / 100];
            let prio_cold_first = cold_pos_prio[0];
            let prio_cold_max = *cold_pos_prio.last().unwrap();

            assert!(
                prio_warm_p50 < fifo_warm_p50,
                "{label}: warm p50 wait position must improve ({prio_warm_p50} vs measured FIFO {fifo_warm_p50})"
            );
            assert_eq!(
                prio_cold_first, WARM_ADMISSION_BURST_CAP,
                "{label}: oldest cold arrival must admit right after WARM_ADMISSION_BURST_CAP warm bypasses"
            );
            assert!(
                prio_cold_max < total,
                "{label}: every cold arrival must complete within the drained queue"
            );
            eprintln!(
                "[dp_ep_queue_ab] {label}: warm_pos p50={prio_warm_p50} (measured FIFO {fifo_warm_p50}), \
                 p95={prio_warm_p95} (measured FIFO {fifo_warm_p95}), cold_first={prio_cold_first}, cold_max={prio_cold_max}"
            );
        }
    }

    #[test]
    fn warm_session_tracker_ring_stays_strictly_bounded_under_fixed_session_refreshes() {
        // Reproduces #2234 rev=8649 Note [2]: cap=8 filled with 8 hashes, hash 1
        // retires pinned at the front while hashes 2..=8 refresh 20,000 times.
        let tracker = WarmSessionTracker::with_capacity(8);
        for h in 1..=8u64 {
            tracker.mark_warm(h);
        }
        for step in 0..20_000u64 {
            let h = 2 + (step % 7);
            tracker.mark_warm(h);
            assert!(
                tracker.ring_len() <= 16,
                "ring_len {} exceeded 2*cap at step {step}",
                tracker.ring_len()
            );
            assert_eq!(tracker.len(), 8);
        }
        // Hash 1 remained live at the front until a 9th distinct hash arrives,
        // when hash 1 (oldest LRU) evicts cleanly.
        assert!(tracker.is_warm(1));
        tracker.mark_warm(9);
        assert_eq!(tracker.len(), 8);
        assert!(!tracker.is_warm(1));
        assert!(tracker.is_warm(9));
        assert!(tracker.ring_len() <= 16);
    }

    #[test]
    fn is_http_2xx_response_head_accepts_only_2xx_status_lines() {
        assert!(is_http_2xx_response_head(b"HTTP/1.1 200 OK\r"));
        assert!(is_http_2xx_response_head(b"HTTP/1.0 200 OK\r"));
        assert!(is_http_2xx_response_head(b"HTTP/1.1 201 Cre"));
        assert!(!is_http_2xx_response_head(b"HTTP/1.1 400 Bad"));
        assert!(!is_http_2xx_response_head(b"HTTP/1.1 429 Too"));
        assert!(!is_http_2xx_response_head(b"HTTP/1.1 500 Int"));
        assert!(!is_http_2xx_response_head(b"HTTP/1.1 503 Ser"));
        assert!(!is_http_2xx_response_head(b"HTTP/1.1 20"));
        assert!(!is_http_2xx_response_head(b""));
    }

    #[test]
    fn dp_ep_queue_prioritizes_headerless_append_only_multiturn_continuation() {
        // #2234 rev=8649 Note [4]: real multi-turn chat body without `X-Session-Id`
        // where Turn 2 appends assistant + follow-up user messages onto Turn 0.
        let make_headerless = |body: &str| Incoming {
            stream: ClientStream::Sink(TestSink::default()),
            request: Request {
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                headers: Vec::new(),
                body: body.as_bytes().to_vec(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            },
            head_at: Instant::now(),
            _lane: crate::serve::drain::Lane::untracked(),
            capture: None,
        };

        let turn0_body = r#"{"model":"dsv41","messages":[{"role":"system","content":"You are a coding agent working on ember."},{"role":"user","content":"Inspect session cache eviction."}]}"#;
        let turn2_body = r#"{"model":"dsv41","messages":[{"role":"system","content":"You are a coding agent working on ember."},{"role":"user","content":"Inspect session cache eviction."},{"role":"assistant","content":"Checking serve/cache/eviction.rs now."},{"role":"user","content":"Now write a regression test for dense rings."}]}"#;
        let cold_body = r#"{"model":"dsv41","messages":[{"role":"system","content":"You are a coding agent working on ember."},{"role":"user","content":"Brand new cold session question."}]}"#;

        let turn0 = make_headerless(turn0_body);
        let turn2 = make_headerless(turn2_body);
        let cold = make_headerless(cold_body);

        let h0 = request_affinity_hash(&turn0.request).expect("turn0 affinity hash");
        let h2 = request_affinity_hash(&turn2.request).expect("turn2 affinity hash");
        let hc = request_affinity_hash(&cold.request).expect("cold affinity hash");
        assert_eq!(
            h0, h2,
            "append-only Turn 2 body must keep Turn 0's prefix affinity hash without X-Session-Id"
        );
        assert_ne!(
            h0, hc,
            "distinct cold first-user turn must hash differently"
        );

        let tracker = Arc::new(WarmSessionTracker::with_capacity(64));
        tracker.mark_warm(h0);
        let (tx, queue) = DpEpAdmissionQueue::new(16, Arc::clone(&tracker));
        let heads = HeadArrivals::default();

        // Enqueue cold Turn-0 strictly before headerless append-only Turn-2.
        tx.try_push(cold).ok().expect("push cold");
        tx.try_push(turn2).ok().expect("push turn2");

        // Contested width=1 must prioritize Turn-2 ahead of the older cold arrival.
        let w1 = queue
            .collect_continuous_wave(2, || 1, || true, || false, &heads, zero_gather())
            .expect("first wave");
        assert_eq!(w1.len(), 1);
        assert_eq!(w1[0].request.body, turn2_body.as_bytes());
        let w2 = queue
            .collect_continuous_wave(2, || 1, || true, || false, &heads, zero_gather())
            .expect("second wave");
        assert_eq!(w2.len(), 1);
        assert_eq!(w2[0].request.body, cold_body.as_bytes());
    }

    #[test]
    fn dp_ep_queue_bounded_prune_sweeps_deep_queue_across_rotating_cursor() {
        // #2234 rev=8649 Note [3]: with a deep queue (`> PRUNE_SCAN_BUDGET`), a dead
        // socket sitting past index `PRUNE_SCAN_BUDGET` is still reaped cleanly via
        // rotating cursor sweeps and never admitted on pop.
        let tracker = Arc::new(WarmSessionTracker::with_capacity(64));
        let depth = PRUNE_SCAN_BUDGET * 2 + 4;
        let (tx, queue) = DpEpAdmissionQueue::new(depth, Arc::clone(&tracker));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let client_dead = TcpStream::connect(addr).unwrap();
        let (server_dead, _) = listener.accept().unwrap();

        for i in 0..(depth - 1) {
            tx.try_push(make_incoming(
                "/v1/chat/completions",
                &format!("live-{i}"),
                "{}",
            ))
            .ok()
            .expect("push live");
        }
        tx.try_push(make_tcp_incoming(server_dead, "deep-dead"))
            .ok()
            .expect("push deep dead");
        assert_eq!(queue.len(), depth);

        drop(client_dead);
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut total_pruned = 0usize;
        while total_pruned == 0 && Instant::now() < deadline {
            total_pruned += queue.prune_closed();
            if total_pruned == 0 {
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        assert_eq!(
            total_pruned, 1,
            "rotating bounded prune cursor must reap dead socket past PRUNE_SCAN_BUDGET"
        );
        assert_eq!(queue.len(), depth - 1);
    }

    #[test]
    fn reply_completeness_tracker_matches_protocol_framing_and_rejects_truncated_2xx() {
        let check_chunks = |path: &str, wire: &[u8], expected: bool| {
            // Whole buffer in one chunk.
            let mut whole = ReplyCompletenessTracker::new(path);
            whole.feed(wire);
            assert_eq!(
                whole.is_complete(),
                expected,
                "whole-chunk mismatch on {path}"
            );
            // 1-byte chunks to exercise every header/delimiter/boundary split.
            let mut bytewise = ReplyCompletenessTracker::new(path);
            for b in wire.chunks(1) {
                bytewise.feed(b);
            }
            assert_eq!(
                bytewise.is_complete(),
                expected,
                "bytewise mismatch on {path}"
            );
        };

        // Content-Length: complete vs short vs empty vs non-2xx.
        check_chunks(
            "/v1/chat/completions",
            b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}",
            true,
        );
        check_chunks(
            "/v1/chat/completions",
            b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\n{}",
            false,
        );
        check_chunks(
            "/v1/chat/completions",
            b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n",
            false,
        );
        check_chunks(
            "/v1/chat/completions",
            b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 2\r\n\r\n{}",
            false,
        );
        check_chunks(
            "/v1/chat/completions",
            b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n{}",
            false,
        );

        // Chat SSE (`data: [DONE]\n\n`).
        check_chunks(
            "/v1/chat/completions",
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: {\"a\":1}\n\ndata: [DONE]\n\n",
            true,
        );
        check_chunks(
            "/v1/chat/completions",
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: [DONE]\n",
            false,
        );
        check_chunks(
            "/v1/chat/completions",
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: {\"a\":1}\n\n",
            false,
        );
        check_chunks(
            "/v1/chat/completions",
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: [DONE]\n\njunk",
            false,
        );

        // Anthropic Messages SSE (`event: message_stop`).
        check_chunks(
            "/v1/messages",
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\nevent: content_block_delta\ndata: {}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
            true,
        );
        check_chunks(
            "/v1/messages",
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\nevent: content_block_delta\ndata: {}\n\n",
            false,
        );

        // Responses SSE (`event: response.completed` with >64-byte payload).
        let big_responses = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\nevent: response.completed\ndata: {{\"pad\":\"{}\"}}\n\n",
            "x".repeat(200)
        );
        check_chunks("/v1/responses", big_responses.as_bytes(), true);
        check_chunks(
            "/v1/responses",
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\nevent: response.output_text.delta\ndata: {}\n\n",
            false,
        );

        // NDJSON (normal + oversized >512B line with straddling `"done":true`).
        check_chunks(
            "/api/chat",
            b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{\"done\":false}\n{\"done\":true}\n",
            true,
        );
        check_chunks(
            "/api/chat",
            b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{\"done\":false}\n",
            false,
        );
        let long_ndjson = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{{\"pad\":\"{}\",\"done\":true}}\n",
            "y".repeat(500)
        );
        check_chunks("/api/chat", long_ndjson.as_bytes(), true);

        // Generic chunked body (standard, multi-chunk, extensions, trailers, and
        // fail-closed rejection of truncated chunk bodies ending in `0\r\n\r\n`).
        check_chunks(
            "/v1/chat/completions",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n",
            true,
        );
        check_chunks(
            "/v1/chat/completions",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n",
            false,
        );
        check_chunks(
            "/v1/chat/completions",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4;ext=foo\r\n{\"a\"\r\n3\r\n:1}\r\n0;last=1\r\nX-Checksum: deadbeef\r\nX-Trace: ok\r\n\r\n",
            true,
        );
        check_chunks(
            "/v1/chat/completions",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\njunk",
            false,
        );
        // A truncated 16-byte chunk whose payload happens to contain `0\r\n\r\n`
        // must NOT be falsely accepted as complete.
        check_chunks(
            "/v1/chat/completions",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n10\r\nabcdef0\r\n\r\n",
            false,
        );

        // Large header blocks (> 512 B) + oversized single non-framing header line (> 256 B).
        let big_header_cl = format!(
            "HTTP/1.1 200 OK\r\nX-Trace: {}\r\nX-Extra-1: {}\r\nContent-Length: 2\r\n\r\n{{}}",
            "t".repeat(400),
            "h".repeat(200),
        );
        assert!(big_header_cl.len() > 600);
        check_chunks("/v1/chat/completions", big_header_cl.as_bytes(), true);
        let big_header_sse = format!(
            "HTTP/1.1 200 OK\r\nX-Pad-A: {}\r\nX-Pad-B: {}\r\nContent-Type: text/event-stream; charset=utf-8\r\n\r\ndata: {{\"a\":1}}\r\n\r\ndata: [DONE]\r\n\r\n",
            "a".repeat(320),
            "b".repeat(320),
        );
        check_chunks("/v1/chat/completions", big_header_sse.as_bytes(), true);

        // Conflicting / malformed Content-Length must fail closed.
        check_chunks(
            "/v1/chat/completions",
            b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\n{}",
            false,
        );
        check_chunks(
            "/v1/chat/completions",
            b"HTTP/1.1 200 OK\r\nContent-Length: nope\r\n\r\n{}",
            false,
        );

        // CRLF-terminated SSE blocks across all three StreamCommit routes.
        check_chunks(
            "/v1/chat/completions",
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: {\"a\":1}\r\n\r\ndata: [DONE]\r\n\r\n",
            true,
        );
        check_chunks(
            "/v1/chat/completions",
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: [DONE]\r\n\r",
            false,
        );
        check_chunks(
            "/v1/messages",
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\nevent: message_stop\r\ndata: {\"type\":\"message_stop\"}\r\n\r\n",
            true,
        );
        check_chunks(
            "/v1/responses",
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\nevent: response.completed\r\ndata: {}\r\n\r\n",
            true,
        );

        // NDJSON structural edge cases: embedded strings, nested objects, duplicate
        // keys, whitespace, CRLF, trailing comma, and oversized >512 B false-positive traps.
        check_chunks(
            "/api/chat",
            b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{\"content\":\"\\\"done\\\":true\",\"done\":false}\n",
            false,
        );
        check_chunks(
            "/api/chat",
            b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{\"meta\":{\"done\":true},\"done\":false}\n",
            false,
        );
        check_chunks(
            "/api/chat",
            b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{\"done\":true,\"done\":false}\n",
            false,
        );
        check_chunks(
            "/api/chat",
            b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{\"done\":false,\"done\" : true}\r\n",
            true,
        );
        check_chunks(
            "/api/chat",
            b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{\"done\":true,}\n",
            false,
        );
        let long_ndjson_trap = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{{\"pad\":\"{}\",\"text\":\"\\\"done\\\":true\",\"nested\":{{\"done\":true}},\"done\":false}}\n",
            "z".repeat(1_024)
        );
        check_chunks("/api/chat", long_ndjson_trap.as_bytes(), false);
        let long_ndjson_true = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{{\"pad\":\"{}\",\"done\":true}}\n",
            "z".repeat(2_048)
        );
        check_chunks("/api/chat", long_ndjson_true.as_bytes(), true);
    }

    #[test]
    fn ndjson_scanner_matches_serde_json_value_oracle_across_randomized_objects() {
        let mut rng = 0xD1B5_4A32_D192_ED03u64;
        let header = b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n";
        let keys = ["msg", "done", "meta", "usage", "content", "done_reason"];
        let vals = [
            "true",
            "false",
            "null",
            "42",
            "-3.14e2",
            "\"hello\\\"done\\\":true\\\\\"",
            "{\"done\":true,\"arr\":[1,2,{\"done\":true}]}",
            "[\"\\\"done\\\":true\",{\"done\":false}]",
            "\"true\"",
        ];
        for trial in 0..500u64 {
            rng = splitmix64(rng ^ trial);
            let n_fields = (rng as usize) % 7;
            let mut line = String::from("{");
            for f in 0..n_fields {
                rng = splitmix64(rng);
                if f > 0 {
                    line.push(',');
                }
                if (rng & 1) != 0 {
                    line.push(' ');
                }
                let k = keys[((rng >> 2) as usize) % keys.len()];
                let v = vals[((rng >> 8) as usize) % vals.len()];
                line.push('"');
                line.push_str(k);
                line.push('"');
                if (rng & 2) != 0 {
                    line.push(' ');
                }
                line.push(':');
                if (rng & 4) != 0 {
                    line.push(' ');
                }
                line.push_str(v);
            }
            // Inject occasional malformed syntax to ensure fail-closed parity.
            let broken = trial % 19 == 0;
            if broken {
                match (rng >> 16) % 4 {
                    0 => line.push_str(",}"),
                    1 => line.push_str("} trailing"),
                    2 => {} // unclosed `{`
                    _ => line.push_str(",\"done\":truex}"),
                }
            } else {
                line.push('}');
            }
            let expected = serde_json::from_slice::<serde_json::Value>(line.as_bytes())
                .ok()
                .is_some_and(|v| {
                    v.as_object()
                        .is_some_and(|m| m.get("done") == Some(&serde_json::Value::Bool(true)))
                });

            let mut wire = Vec::with_capacity(header.len() + line.len() + 2);
            wire.extend_from_slice(header);
            wire.extend_from_slice(line.as_bytes());
            if trial % 3 == 0 {
                wire.push(b'\r');
            }
            wire.push(b'\n');

            let mut whole = ReplyCompletenessTracker::new("/api/chat");
            whole.feed(&wire);
            assert_eq!(
                whole.is_complete(),
                expected,
                "whole-chunk NDJSON oracle mismatch trial={trial} line={line}"
            );

            let chunk_size = 1 + ((rng >> 24) as usize % 7);
            let mut chunked = ReplyCompletenessTracker::new("/api/chat");
            for chunk in wire.chunks(chunk_size) {
                chunked.feed(chunk);
            }
            assert_eq!(
                chunked.is_complete(),
                expected,
                "chunked({chunk_size}) NDJSON oracle mismatch trial={trial} line={line}"
            );
        }
    }

    #[test]
    fn cold_ramp_mixed_route_early_exit_matches_reference_oracle_at_1024_and_with_dead_peers() {
        let paths = ["/v1/chat/completions", "/v1/messages", "/v1/responses"];
        let mut rng = 0x517C_C1B7_2722_0A95u64;

        // 1. Cold ramp (empty warm tracker) at depth=1024 with mixed routes & varying widths.
        for &(depth, width) in &[(1_024usize, 4usize), (1_024, 16), (1_024, 64), (256, 3)] {
            let tracker = WarmSessionTracker::with_capacity(2_048);
            let ref_seen: HashMap<u64, u64> = HashMap::new();
            let mut ref_entries = VecDeque::with_capacity(depth);
            let mut opt_entries = VecDeque::with_capacity(depth);
            for i in 0..depth {
                rng = splitmix64(rng);
                // Put a non-matching route at index 1..5 to guarantee the early-exit rotate_right
                // branch is exercised on every wave.
                let path = if i == 0 {
                    paths[0]
                } else if i <= 3 {
                    paths[1]
                } else {
                    paths[(rng as usize) % paths.len()]
                };
                let sid = format!("cr-{depth}-{width}-{i}");
                ref_entries.push_back(make_incoming(path, &sid, "{}"));
                opt_entries.push_back(make_incoming(path, &sid, "{}"));
            }
            let mut ref_state = ReferenceQueueState::new(ref_entries, 0);
            let mut opt_state = QueueState::from_deque(opt_entries, 0);
            while !ref_state.entries.is_empty() {
                let mut ref_dead = Vec::new();
                let mut opt_dead = Vec::new();
                let rw = reference_pop_prioritized_batch(
                    &mut ref_state,
                    &ref_seen,
                    width,
                    &mut ref_dead,
                );
                let ow = pop_prioritized_batch(&mut opt_state, &tracker, width, &mut opt_dead);
                let rl: Vec<&str> = rw.iter().map(session_label).collect();
                let ol: Vec<&str> = ow.iter().map(session_label).collect();
                assert_eq!(
                    ol, rl,
                    "cold-ramp wave mismatch depth={depth} width={width}"
                );
                let rr: Vec<&str> = ref_state.entries.iter().map(session_label).collect();
                let or: Vec<&str> = opt_state.entries.iter().map(session_label).collect();
                assert_eq!(
                    or, rr,
                    "cold-ramp remaining mismatch depth={depth} width={width}"
                );
            }
            assert!(opt_state.entries.is_empty());
        }

        // 2. Real TCP peers with dead sockets interspersed across mixed routes during cold ramp.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let n = 48usize;
        let mut live_clients_ref = Vec::new();
        let mut live_clients_opt = Vec::new();
        let mut ref_entries = VecDeque::with_capacity(n);
        let mut opt_entries = VecDeque::with_capacity(n);
        for i in 0..n {
            let dead_peer = i % 5 == 0 || i == 2;
            let path = if i == 0 {
                paths[0]
            } else if i <= 4 {
                paths[1]
            } else {
                paths[i % 2]
            };
            let label = format!("tcp-{i}");
            let c1 = std::net::TcpStream::connect(addr).unwrap();
            let (s1, _) = listener.accept().unwrap();
            let mut inc1 = make_tcp_incoming(s1, &label);
            inc1.request.path = path.to_owned();
            let c2 = std::net::TcpStream::connect(addr).unwrap();
            let (s2, _) = listener.accept().unwrap();
            let mut inc2 = make_tcp_incoming(s2, &label);
            inc2.request.path = path.to_owned();
            if dead_peer {
                drop(c1);
                drop(c2);
            } else {
                live_clients_ref.push(c1);
                live_clients_opt.push(c2);
            }
            ref_entries.push_back(inc1);
            opt_entries.push_back(inc2);
        }
        // Wait briefly for loopback FIN delivery on closed peers.
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            let ready = ref_entries
                .iter()
                .enumerate()
                .all(|(i, e)| !(i % 5 == 0 || i == 2) || e.stream.peer_closed())
                && opt_entries
                    .iter()
                    .enumerate()
                    .all(|(i, e)| !(i % 5 == 0 || i == 2) || e.stream.peer_closed());
            if ready {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        let tracker = WarmSessionTracker::with_capacity(256);
        let ref_seen: HashMap<u64, u64> = HashMap::new();
        let mut ref_state = ReferenceQueueState::new(ref_entries, 0);
        let mut opt_state = QueueState::from_deque(opt_entries, 0);
        while !ref_state.entries.is_empty() {
            let mut ref_dead = Vec::new();
            let mut opt_dead = Vec::new();
            let rw = reference_pop_prioritized_batch(&mut ref_state, &ref_seen, 4, &mut ref_dead);
            let ow = pop_prioritized_batch(&mut opt_state, &tracker, 4, &mut opt_dead);
            assert_eq!(
                ow.iter().map(session_label).collect::<Vec<_>>(),
                rw.iter().map(session_label).collect::<Vec<_>>()
            );
            assert_eq!(
                opt_dead.iter().map(session_label).collect::<Vec<_>>(),
                ref_dead.iter().map(session_label).collect::<Vec<_>>()
            );
            assert_eq!(
                opt_state
                    .entries
                    .iter()
                    .map(session_label)
                    .collect::<Vec<_>>(),
                ref_state
                    .entries
                    .iter()
                    .map(session_label)
                    .collect::<Vec<_>>()
            );
        }
        drop(live_clients_ref);
        drop(live_clients_opt);
    }

    struct ReferenceQueueState {
        entries: VecDeque<Incoming>,
        warm_bypasses: usize,
        prune_cursor: usize,
    }

    impl ReferenceQueueState {
        fn new(entries: VecDeque<Incoming>, warm_bypasses: usize) -> Self {
            Self {
                entries,
                warm_bypasses,
                prune_cursor: 0,
            }
        }
    }

    fn reference_extract_closed_entries_bounded(
        entries: &mut VecDeque<Incoming>,
        cursor: &mut usize,
        budget: usize,
        dead: &mut Vec<Incoming>,
    ) {
        if entries.is_empty() || budget == 0 {
            *cursor = 0;
            return;
        }
        let mut idx = *cursor % entries.len();
        let mut probed = 0usize;
        let limit = budget.min(entries.len());
        while probed < limit && !entries.is_empty() {
            if idx >= entries.len() {
                idx = 0;
            }
            probed += 1;
            if entries[idx].stream.peer_closed() {
                if let Some(removed) = entries.remove(idx) {
                    dead.push(removed);
                }
            } else {
                idx += 1;
            }
        }
        *cursor = if entries.is_empty() {
            0
        } else {
            idx % entries.len()
        };
    }

    fn reference_pop_first_live(
        entries: &mut VecDeque<Incoming>,
        dead: &mut Vec<Incoming>,
    ) -> Option<Incoming> {
        while let Some(front) = entries.pop_front() {
            if front.stream.peer_closed() {
                dead.push(front);
            } else {
                return Some(front);
            }
        }
        None
    }

    /// Verbatim pre-optimization `O(width * depth)` reference implementation of
    /// `pop_prioritized_batch` (with `VecDeque::remove(idx)` and per-step linear
    /// scans) used as an exact differential parity oracle and A/B baseline.
    fn reference_pop_prioritized_batch(
        state: &mut ReferenceQueueState,
        warm_seen: &HashMap<u64, u64>,
        width: usize,
        dead: &mut Vec<Incoming>,
    ) -> Vec<Incoming> {
        reference_extract_closed_entries_bounded(
            &mut state.entries,
            &mut state.prune_cursor,
            PRUNE_SCAN_BUDGET,
            dead,
        );
        if state.entries.is_empty() || width == 0 {
            return Vec::new();
        }
        if state.entries.len() <= width || warm_seen.is_empty() {
            let Some(first) = reference_pop_first_live(&mut state.entries, dead) else {
                state.warm_bypasses = 0;
                return Vec::new();
            };
            let path = first.request.path.clone();
            let mut wave = Vec::with_capacity(width.min(state.entries.len() + 1));
            wave.push(first);
            let mut i = 0;
            while wave.len() < width && i < state.entries.len() {
                if state.entries[i].stream.peer_closed() {
                    if let Some(removed) = state.entries.remove(i) {
                        dead.push(removed);
                    }
                    continue;
                }
                if state.entries[i].request.path == path {
                    if let Some(item) = state.entries.remove(i) {
                        wave.push(item);
                    }
                } else {
                    i += 1;
                }
            }
            if state.entries.is_empty() {
                state.warm_bypasses = 0;
            }
            return wave;
        }
        let is_warm = |item: &Incoming| -> bool {
            request_affinity_hash(&item.request).is_some_and(|h| warm_seen.contains_key(&h))
        };
        let mut wave = Vec::with_capacity(width);
        let mut selected_path: Option<String> = None;
        while wave.len() < width {
            let oldest_idx = match selected_path.as_deref() {
                None => (!state.entries.is_empty()).then_some(0),
                Some(path) => state.entries.iter().position(|e| e.request.path == path),
            };
            let Some(oldest_idx) = oldest_idx else {
                break;
            };
            if state.entries[oldest_idx].stream.peer_closed() {
                if let Some(removed) = state.entries.remove(oldest_idx) {
                    dead.push(removed);
                }
                continue;
            }
            let (pick_idx, is_bypass, resets_bypass) = if is_warm(&state.entries[oldest_idx]) {
                (oldest_idx, false, false)
            } else if state.warm_bypasses < WARM_ADMISSION_BURST_CAP {
                let warm_behind = state
                    .entries
                    .iter()
                    .enumerate()
                    .skip(oldest_idx + 1)
                    .find(|(_, e)| {
                        selected_path
                            .as_deref()
                            .is_none_or(|path| e.request.path == path)
                            && is_warm(e)
                    })
                    .map(|(idx, _)| idx);
                if let Some(warm_idx) = warm_behind {
                    (warm_idx, true, false)
                } else {
                    (oldest_idx, false, oldest_idx == 0)
                }
            } else {
                (oldest_idx, false, oldest_idx == 0)
            };
            let item = state.entries.remove(pick_idx).unwrap();
            if pick_idx != oldest_idx && item.stream.peer_closed() {
                dead.push(item);
                continue;
            }
            if is_bypass {
                state.warm_bypasses += 1;
            } else if resets_bypass {
                state.warm_bypasses = 0;
            }
            if selected_path.is_none() {
                selected_path = Some(item.request.path.clone());
            }
            wave.push(item);
        }
        if !state.entries.iter().any(|e| !is_warm(e)) {
            state.warm_bypasses = 0;
        }
        wave
    }

    #[test]
    fn pop_prioritized_batch_matches_reference_oracle_across_randomized_mixed_queues() {
        let paths = ["/v1/chat/completions", "/v1/messages", "/v1/responses"];
        let mut rng = 0xCAFE_BABE_1234_5678u64;

        for trial in 0..120u64 {
            rng = splitmix64(rng ^ trial);
            let depth = if trial % 20 == 0 {
                1_100 // exercises Heap fallback past INLINE_SLOT_STATE_CAP = 1024
            } else {
                4 + ((rng as usize) % 96)
            };
            let width = 1 + (((rng >> 12) as usize) % 24);
            let init_bypasses = ((rng >> 20) as usize) % (WARM_ADMISSION_BURST_CAP + 2);
            let warm_pct = ((rng >> 28) % 101) as usize;

            let tracker = WarmSessionTracker::with_capacity(2_048);
            let mut ref_seen: HashMap<u64, u64> = HashMap::new();
            let mut ref_entries = VecDeque::with_capacity(depth);
            let mut opt_entries = VecDeque::with_capacity(depth);

            for i in 0..depth {
                rng = splitmix64(rng);
                let path = paths[(rng as usize) % paths.len()];
                let is_warm = ((rng >> 8) as usize % 100) < warm_pct;
                let sid = if is_warm {
                    format!("warm-{trial}-{i}")
                } else {
                    format!("cold-{trial}-{i}")
                };
                let mut inc_ref = make_incoming(path, &sid, "{}");
                let h = request_affinity_hash(&inc_ref.request).unwrap();
                inc_ref.request.body_affinity_hash = Some(Some(h));
                let mut inc_opt = make_incoming(path, &sid, "{}");
                inc_opt.request.body_affinity_hash = Some(Some(h));
                if is_warm {
                    tracker.mark_warm(h);
                    ref_seen.insert(h, i as u64 + 1);
                }
                ref_entries.push_back(inc_ref);
                opt_entries.push_back(inc_opt);
            }

            let mut ref_state = ReferenceQueueState::new(ref_entries, init_bypasses);
            let mut opt_state = QueueState::from_deque(opt_entries, init_bypasses);

            let mut step = 0usize;
            while !ref_state.entries.is_empty() {
                let mut ref_dead = Vec::new();
                let mut opt_dead = Vec::new();
                let ref_wave = reference_pop_prioritized_batch(
                    &mut ref_state,
                    &ref_seen,
                    width,
                    &mut ref_dead,
                );
                let opt_wave =
                    pop_prioritized_batch(&mut opt_state, &tracker, width, &mut opt_dead);

                let ref_labels: Vec<&str> = ref_wave.iter().map(session_label).collect();
                let opt_labels: Vec<&str> = opt_wave.iter().map(session_label).collect();
                assert_eq!(
                    opt_labels, ref_labels,
                    "wave mismatch on trial={trial} step={step} depth={depth} width={width}"
                );
                assert_eq!(
                    opt_state.warm_bypasses, ref_state.warm_bypasses,
                    "warm_bypasses mismatch on trial={trial} step={step}"
                );
                let ref_rem: Vec<&str> = ref_state.entries.iter().map(session_label).collect();
                let opt_rem: Vec<&str> = opt_state.entries.iter().map(session_label).collect();
                assert_eq!(
                    opt_rem, ref_rem,
                    "remaining queue mismatch on trial={trial} step={step}"
                );
                step += 1;
            }
            assert!(opt_state.entries.is_empty());
        }
    }

    #[test]
    #[ignore = "timed release microbenchmark: run with --release --ignored --nocapture --test-threads=1"]
    fn bench_dp_ep_queue_pop_prioritized_batch_ab() {
        use std::hint::black_box;

        for &(label, depth, width, cold_prefix, iters) in &[
            ("max_queue_64_w16", 64usize, 16usize, 24usize, 4_000usize),
            ("max_queue_256_w64", 256, 64, 96, 1_500),
            ("max_queue_1024_w64", 1_024, 64, 384, 400),
            ("max_queue_1024_w256", 1_024, 256, 384, 200),
        ] {
            let tracker = WarmSessionTracker::with_capacity(4_096);
            let mut ref_seen: HashMap<u64, u64> = HashMap::new();
            let mut template: Vec<(String, u64, bool)> = Vec::with_capacity(depth);
            for i in 0..depth {
                let is_warm = i >= cold_prefix && (i % 5 != 0);
                let sid = format!("s-{i}");
                let h = session_hash(&sid);
                if is_warm {
                    tracker.mark_warm(h);
                    ref_seen.insert(h, i as u64 + 1);
                }
                template.push((sid, h, is_warm));
            }

            let build_queue = || -> VecDeque<Incoming> {
                template
                    .iter()
                    .map(|(sid, h, _)| {
                        let mut inc = make_incoming("/v1/chat/completions", sid, "{}");
                        inc.request.body_affinity_hash = Some(Some(*h));
                        inc
                    })
                    .collect()
            };

            let mut ref_times = [0.0f64; 3];
            let mut opt_times = [0.0f64; 3];
            for run in 0..3 {
                let mut ref_sink = 0u64;
                let mut ref_ns = 0u128;
                for _ in 0..iters {
                    let mut st = ReferenceQueueState::new(build_queue(), 0);
                    let mut dead = Vec::new();
                    let t0 = Instant::now();
                    let w = reference_pop_prioritized_batch(&mut st, &ref_seen, width, &mut dead);
                    ref_ns += t0.elapsed().as_nanos();
                    ref_sink ^= w.len() as u64;
                    if let Some(last) = w.last() {
                        ref_sink = ref_sink
                            .wrapping_add(last.request.body_affinity_hash.flatten().unwrap_or(0));
                    }
                    black_box(st.entries.len());
                }
                black_box(ref_sink);
                ref_times[run] = (ref_ns as f64) / 1e3 / (iters as f64);

                let mut opt_sink = 0u64;
                let mut opt_ns = 0u128;
                for _ in 0..iters {
                    let mut st = QueueState::from_deque(build_queue(), 0);
                    let mut dead = Vec::new();
                    let t0 = Instant::now();
                    let w = pop_prioritized_batch(&mut st, &tracker, width, &mut dead);
                    opt_ns += t0.elapsed().as_nanos();
                    opt_sink ^= w.len() as u64;
                    if let Some(last) = w.last() {
                        opt_sink = opt_sink
                            .wrapping_add(last.request.body_affinity_hash.flatten().unwrap_or(0));
                    }
                    black_box(st.entries.len());
                }
                black_box(opt_sink);
                assert_eq!(ref_sink, opt_sink);
                opt_times[run] = (opt_ns as f64) / 1e3 / (iters as f64);
            }
            let mut r_sorted = ref_times;
            let mut o_sorted = opt_times;
            r_sorted.sort_by(|a, b| a.total_cmp(b));
            o_sorted.sort_by(|a, b| a.total_cmp(b));
            eprintln!(
                "BENCH_DP_EP_QUEUE {label}: ref_med={:.2}us opt_med={:.2}us speedup={:.2}x (runs_ref={:?} runs_opt={:?})",
                r_sorted[1],
                o_sorted[1],
                r_sorted[1] / o_sorted[1],
                ref_times,
                opt_times,
            );
        }
    }

    #[test]
    #[ignore = "timed release microbenchmark for cold-ramp pop and zero-alloc ReplyCompletenessTracker A/B"]
    fn bench_cold_ramp_pop_and_reply_tracker_ab() {
        use std::hint::black_box;

        // 1. Cold-ramp mixed-route `pop_prioritized_batch` (depth=1024, non-matching head prefix).
        for &(label, width, iters) in &[
            ("cold_ramp_1024_w4", 4usize, 2_000usize),
            ("cold_ramp_1024_w16", 16, 1_500),
            ("cold_ramp_1024_w64", 64, 1_000),
        ] {
            let depth = 1_024usize;
            let tracker = WarmSessionTracker::with_capacity(4_096);
            let template: Vec<(&'static str, String)> = (0..depth)
                .map(|i| {
                    let path = if i == 0 || i > 2 {
                        "/v1/chat/completions"
                    } else {
                        "/v1/messages"
                    };
                    (path, format!("c-{i}"))
                })
                .collect();
            let build = || -> VecDeque<Incoming> {
                template
                    .iter()
                    .map(|(p, sid)| make_incoming(p, sid, "{}"))
                    .collect()
            };
            let mut total_ns = 0u128;
            let mut chk = 0u64;
            for _ in 0..iters {
                let mut st = QueueState::from_deque(build(), 0);
                let mut dead = Vec::new();
                let t0 = Instant::now();
                let w = pop_prioritized_batch(&mut st, &tracker, width, &mut dead);
                total_ns += t0.elapsed().as_nanos();
                chk = chk
                    .rotate_left(3)
                    .wrapping_add((w.len() as u64) * 31 + st.entries.len() as u64);
                black_box(&w);
            }
            let us = total_ns as f64 / 1e3 / iters as f64;
            eprintln!("COLD_RAMP_BENCH {label}: us={us:.2} chk={chk:016x}");
        }

        // 2. Streaming `ReplyCompletenessTracker` throughput (128-chunk NDJSON, SSE, chunked).
        let mut ndjson_chunks: Vec<Vec<u8>> = Vec::with_capacity(130);
        ndjson_chunks
            .push(b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n".to_vec());
        for i in 0..127 {
            ndjson_chunks.push(
                format!(
                    "{{\"model\":\"dsv41\",\"message\":{{\"role\":\"assistant\",\"content\":\"tok_{i} hello world\"}},\"done\":false}}\n"
                )
                .into_bytes(),
            );
        }
        ndjson_chunks.push(
            b"{\"model\":\"dsv41\",\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":true,\"eval_count\":128}\n"
                .to_vec(),
        );

        let mut sse_chunks: Vec<Vec<u8>> = Vec::with_capacity(130);
        sse_chunks.push(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n".to_vec());
        for i in 0..127 {
            sse_chunks.push(
                format!("data: {{\"id\":\"c\",\"choices\":[{{\"delta\":{{\"content\":\"t{i}\"}}}}]}}\n\n")
                    .into_bytes(),
            );
        }
        sse_chunks.push(b"data: [DONE]\n\n".to_vec());

        let mut chunked_chunks: Vec<Vec<u8>> = Vec::with_capacity(130);
        chunked_chunks.push(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec());
        for i in 0..127 {
            let payload = format!("{{\"i\":{i},\"text\":\"payload_bytes_0123456789\"}}");
            chunked_chunks.push(format!("{:x}\r\n{payload}\r\n", payload.len()).into_bytes());
        }
        chunked_chunks.push(b"0\r\n\r\n".to_vec());

        let stream_iters = 2_000usize;
        for &(label, path, chunks) in &[
            ("reply_ndjson_128", "/api/chat", &ndjson_chunks),
            ("reply_sse_128", "/v1/chat/completions", &sse_chunks),
            ("reply_chunked_128", "/v1/chat/completions", &chunked_chunks),
        ] {
            let t0 = Instant::now();
            let mut complete_count = 0usize;
            for _ in 0..stream_iters {
                let mut tr = ReplyCompletenessTracker::new(path);
                for ch in chunks {
                    tr.feed(black_box(ch));
                }
                complete_count += usize::from(tr.is_complete());
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / stream_iters as f64;
            assert_eq!(complete_count, stream_iters);
            eprintln!("REPLY_TRACKER_BENCH {label}: us={us:.2} complete={complete_count}");
        }
    }

    #[test]
    fn dp_ep_queue_progressive_warm_tracking_eliminates_few_shot_false_warm_collisions() {
        let make_scanned = |body: &str| -> Incoming {
            let (summary, body_cache_salt) =
                super::super::json_scan::scan_request_json_with_header_and_body_salt(
                    body.as_bytes(),
                    None,
                );
            Incoming {
                stream: ClientStream::Sink(TestSink::default()),
                request: Request {
                    method: "POST".into(),
                    path: "/v1/chat/completions".into(),
                    headers: Vec::new(),
                    body: body.as_bytes().to_vec(),
                    stream: summary.stream,
                    body_affinity_hash: Some(summary.affinity_hash),
                    body_content_prefixes: Some(super::super::wire::CachedBodyPrefixes {
                        content_prefixes: summary.content_prefixes,
                        has_prompt_cache_key: summary.has_prompt_cache_key,
                        has_explicit_prompt_cache_key: summary.has_explicit_prompt_cache_key,
                        continuation: summary
                            .continuation_id
                            .map(crate::serve::continuations::dispatch::Dispatch::Pending),
                        body_cache_salt,
                        continuation_prefix_tokens: 0,
                        continuation_routing_id: 0,
                    }),
                },
                head_at: Instant::now(),
                _lane: crate::serve::drain::Lane::untracked(),
                capture: None,
            }
        };

        let turn0_a_body = r#"{"model":"dsv41","messages":[{"role":"system","content":"You are Aider."},{"role":"user","content":"Few-shot example question."},{"role":"assistant","content":"Few-shot example answer."},{"role":"user","content":"Session A task."}]}"#;
        let turn1_a_body = r#"{"model":"dsv41","messages":[{"role":"system","content":"You are Aider."},{"role":"user","content":"Few-shot example question."},{"role":"assistant","content":"Few-shot example answer."},{"role":"user","content":"Session A task."},{"role":"assistant","content":"Session A reply."},{"role":"user","content":"Session A follow-up."}]}"#;
        let cold_b_body = r#"{"model":"dsv41","messages":[{"role":"system","content":"You are Aider."},{"role":"user","content":"Few-shot example question."},{"role":"assistant","content":"Few-shot example answer."},{"role":"user","content":"Session B brand-new cold task."}]}"#;

        let turn0_a = make_scanned(turn0_a_body);
        let turn1_a = make_scanned(turn1_a_body);
        let cold_b = make_scanned(cold_b_body);

        // Confirm legacy affinity_hash collided here (proving why progressive tracking matters).
        assert_eq!(
            request_affinity_hash(&turn0_a.request),
            request_affinity_hash(&cold_b.request)
        );

        let tracker = Arc::new(WarmSessionTracker::with_capacity(64));
        let (primary, secondary) =
            super::super::dp_ep::request_warm_mark_keys(&turn0_a.request).unwrap();
        WarmSessionMark::new_with_secondary(Arc::clone(&tracker), primary, secondary).record();

        let (tx, queue) = DpEpAdmissionQueue::new(16, Arc::clone(&tracker));
        let heads = HeadArrivals::default();
        // Enqueue cold sibling strictly before returning warm Turn-1.
        tx.try_push(cold_b).ok().expect("push cold_b");
        tx.try_push(turn1_a).ok().expect("push turn1_a");

        // Contested width=1 must admit warm Turn-1 ahead of cold sibling B.
        let w1 = queue
            .collect_continuous_wave(2, || 1, || true, || false, &heads, zero_gather())
            .expect("first wave");
        assert_eq!(w1.len(), 1);
        assert_eq!(w1[0].request.body, turn1_a_body.as_bytes());
        let w2 = queue
            .collect_continuous_wave(2, || 1, || true, || false, &heads, zero_gather())
            .expect("second wave");
        assert_eq!(w2.len(), 1);
        assert_eq!(w2[0].request.body, cold_b_body.as_bytes());
    }

    #[test]
    #[ignore = "timed release microbenchmark: run with --release --ignored --nocapture --test-threads=1"]
    fn bench_explicit_session_salt_cache_ab() {
        use std::hint::black_box;

        for &(label, pad_bytes, depth, width, iters) in &[
            (
                "explicit_64k_q256_w64",
                64 * 1024usize,
                256usize,
                64usize,
                10usize,
            ),
            ("explicit_256k_q128_w32", 256 * 1024, 128, 32, 8),
        ] {
            let filler = "x".repeat(pad_bytes);
            let body_str = format!(
                r#"{{"model":"dsv41","stream":true,"messages":[{{"role":"system","content":"{filler}"}},{{"role":"user","content":"solve"}}],"max_tokens":64}}"#
            );
            let body_bytes = body_str.into_bytes();
            let (summary, body_cache_salt) =
                super::super::json_scan::scan_request_json_with_header_and_body_salt(
                    &body_bytes,
                    None,
                );
            let cached_meta = super::super::wire::CachedBodyPrefixes {
                content_prefixes: summary.content_prefixes,
                has_prompt_cache_key: summary.has_prompt_cache_key,
                has_explicit_prompt_cache_key: summary.has_explicit_prompt_cache_key,
                continuation: summary
                    .continuation_id
                    .map(crate::serve::continuations::dispatch::Dispatch::Pending),
                body_cache_salt,
                continuation_prefix_tokens: 0,
                continuation_routing_id: 0,
            };

            let tracker = WarmSessionTracker::with_capacity(4_096);
            let mut sids = Vec::with_capacity(depth);
            for i in 0..depth {
                let sid = format!("replay-{i}");
                if i >= depth / 3 && i % 3 != 0 {
                    tracker.mark_warm(session_hash(&sid));
                }
                sids.push(sid);
            }

            let build = |with_cache: bool| -> VecDeque<Incoming> {
                sids.iter()
                    .map(|sid| Incoming {
                        stream: ClientStream::Sink(TestSink::default()),
                        request: Request {
                            method: "POST".into(),
                            path: "/v1/chat/completions".into(),
                            headers: vec![("X-Agent-Replay-Session".into(), sid.clone())],
                            body: body_bytes.clone(),
                            stream: true,
                            body_affinity_hash: Some(summary.affinity_hash),
                            body_content_prefixes: with_cache.then(|| cached_meta.clone()),
                        },
                        head_at: Instant::now(),
                        _lane: crate::serve::drain::Lane::untracked(),
                        capture: None,
                    })
                    .collect()
            };

            let mut uncached_us = [0.0f64; 3];
            let mut cached_us = [0.0f64; 3];
            for run in 0..3 {
                let mut ns_uncached = 0u128;
                let mut sink_u = 0usize;
                for _ in 0..iters {
                    let mut st = QueueState::from_deque(build(false), 0);
                    let mut dead = Vec::new();
                    let t0 = Instant::now();
                    let w = pop_prioritized_batch(&mut st, &tracker, width, &mut dead);
                    ns_uncached += t0.elapsed().as_nanos();
                    sink_u += w.len();
                    black_box(&w);
                }
                uncached_us[run] = ns_uncached as f64 / 1e3 / iters as f64;

                let mut ns_cached = 0u128;
                let mut sink_c = 0usize;
                for _ in 0..iters {
                    let mut st = QueueState::from_deque(build(true), 0);
                    let mut dead = Vec::new();
                    let t0 = Instant::now();
                    let w = pop_prioritized_batch(&mut st, &tracker, width, &mut dead);
                    ns_cached += t0.elapsed().as_nanos();
                    sink_c += w.len();
                    black_box(&w);
                }
                assert_eq!(sink_u, sink_c);
                cached_us[run] = ns_cached as f64 / 1e3 / iters as f64;
            }
            uncached_us.sort_by(|a, b| a.total_cmp(b));
            cached_us.sort_by(|a, b| a.total_cmp(b));
            eprintln!(
                "BENCH_EXPLICIT_SALT_CACHE {label}: uncached_med={:.1}us cached_med={:.2}us speedup={:.1}x",
                uncached_us[1],
                cached_us[1],
                uncached_us[1] / cached_us[1],
            );
        }
    }

    #[test]
    fn warm_tracker_secondary_keys_never_evict_primary_sessions() {
        // Closes #2381 rev #9366 NOTE 2: 100% single-message traffic calling
        // `mark_warm_pair(primary, Some(secondary))` must retain the full
        // `max_entries` primary session capacity while bounding both rings.
        let cap = 8usize;
        let tracker = WarmSessionTracker::with_capacity(cap);
        for i in 0..cap {
            let primary = 1_000 + i as u64;
            let secondary = 2_000 + i as u64;
            tracker.mark_warm_pair(primary, Some(secondary));
        }
        assert_eq!(tracker.len(), cap);
        assert_eq!(tracker.secondary_len(), cap);
        assert!(tracker.ring_len() <= cap * 2);
        assert!(tracker.secondary_ring_len() <= cap * 2);
        for i in 0..cap {
            assert!(
                tracker.is_warm(1_000 + i as u64),
                "primary session {i} was prematurely evicted by secondary key"
            );
            assert!(
                tracker.is_warm(2_000 + i as u64),
                "secondary key {i} should remain warm within its own cap"
            );
        }
        // Overflow both tables and verify strict LRU eviction & ring bounds.
        for i in cap..(cap * 3) {
            tracker.mark_warm_pair(1_000 + i as u64, Some(2_000 + i as u64));
            assert!(tracker.len() <= cap);
            assert!(tracker.secondary_len() <= cap);
            assert!(tracker.ring_len() <= cap * 2);
            assert!(tracker.secondary_ring_len() <= cap * 2);
        }
        assert!(!tracker.is_warm(1_000));
        assert!(!tracker.is_warm(2_000));
        assert!(tracker.is_warm(1_000 + (cap * 3 - 1) as u64));
        assert!(tracker.is_warm(2_000 + (cap * 3 - 1) as u64));
    }

    #[test]
    fn queue_slab_epoch_cache_and_cold_prefix_match_oracle_across_inserts_evictions_and_pushes() {
        let paths = [
            "/v1/chat/completions",
            "/v1/responses",
            "/v1/messages",
            "/v1/custom/route",
        ];
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        // Small tracker capacity (16) forces frequent `evict_epoch` transitions
        // alongside `insert_epoch` transitions and refreshes.
        let tracker = WarmSessionTracker::with_capacity(16);
        let mut ref_state = ReferenceQueueState::new(VecDeque::new(), 0);
        let mut opt_state = QueueState::new();
        let mut next_id = 0u64;

        let make_pair = |path: &str, sid: &str| -> (Incoming, Incoming, u64) {
            let mut a = make_incoming(path, sid, "{}");
            let h = request_affinity_hash(&a.request).unwrap();
            a.request.body_affinity_hash = Some(Some(h));
            let mut b = make_incoming(path, sid, "{}");
            b.request.body_affinity_hash = Some(Some(h));
            (a, b, h)
        };

        for step in 0..160usize {
            rng = splitmix64(rng ^ step as u64);
            // Push 0..=8 new arrivals (mix of fresh cold and returning sessions).
            let pushes = (rng as usize) % 9;
            for _ in 0..pushes {
                rng = splitmix64(rng);
                let path = paths[(rng as usize) % paths.len()];
                let sid = if (rng >> 8).is_multiple_of(3) && next_id > 0 {
                    format!("sess-{}", ((rng >> 16) % next_id.min(48)))
                } else {
                    let s = format!("sess-{next_id}");
                    next_id += 1;
                    s
                };
                let (a, b, _) = make_pair(path, &sid);
                ref_state.entries.push_back(a);
                opt_state.entries.push_back(b);
            }

            // Randomly mark 0..=3 sessions warm (causing inserts, refreshes, and LRU evictions).
            let marks = ((rng >> 24) as usize) % 4;
            for _ in 0..marks {
                rng = splitmix64(rng);
                if next_id > 0 {
                    let target = (rng % next_id.min(48)) as usize;
                    let sid = format!("sess-{target}");
                    let h = session_hash(&sid);
                    let sec = ((rng >> 10) & 1 != 0).then_some(h ^ 0x55AA_55AA_55AA_55AA);
                    tracker.mark_warm_pair(h, sec);
                }
            }

            // Snapshot exact warm set from tracker for the reference oracle.
            let ref_seen: HashMap<u64, u64> = {
                let inner = tracker.inner.lock().unwrap();
                let mut m: HashMap<u64, u64> =
                    inner.primary.seen.iter().map(|(&k, &v)| (k, v)).collect();
                for (&k, &v) in &inner.secondary.seen {
                    m.entry(k).or_insert(v);
                }
                m
            };

            let width = 1 + (((rng >> 32) as usize) % 6);
            let mut ref_dead = Vec::new();
            let mut opt_dead = Vec::new();
            let ref_wave =
                reference_pop_prioritized_batch(&mut ref_state, &ref_seen, width, &mut ref_dead);
            let opt_wave = pop_prioritized_batch(&mut opt_state, &tracker, width, &mut opt_dead);

            let ref_labels: Vec<&str> = ref_wave.iter().map(session_label).collect();
            let opt_labels: Vec<&str> = opt_wave.iter().map(session_label).collect();
            assert_eq!(opt_labels, ref_labels, "step={step} wave mismatch");
            assert_eq!(
                opt_state.warm_bypasses, ref_state.warm_bypasses,
                "step={step} warm_bypasses mismatch"
            );
            let ref_rem: Vec<&str> = ref_state.entries.iter().map(session_label).collect();
            let opt_rem: Vec<&str> = opt_state.entries.iter().map(session_label).collect();
            assert_eq!(opt_rem, ref_rem, "step={step} remaining queue mismatch");
        }
    }

    #[test]
    fn pop_prioritized_batch_rate_limits_speculative_prune_while_blocking_dead_candidates() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let tracker = WarmSessionTracker::with_capacity(64);
        let mut live_clients = Vec::new();
        let mut state = QueueState::new();

        // Push 4 live TCP clients, then 1 that we will close AFTER the first pop.
        let mut close_after_first: Option<TcpStream> = None;
        for i in 0..5usize {
            let c = TcpStream::connect(addr).unwrap();
            let (s, _) = listener.accept().unwrap();
            let inc = make_tcp_incoming(s, &format!("tcp-rl-{i}"));
            if i == 2 {
                close_after_first = Some(c);
            } else {
                live_clients.push(c);
            }
            state.entries.push_back(inc);
        }

        // First pop runs the initial speculative prune and stamps `last_prune`.
        let mut dead = Vec::new();
        let w1 = pop_prioritized_batch(&mut state, &tracker, 1, &mut dead);
        assert_eq!(w1.len(), 1);
        assert_eq!(session_label(&w1[0]), "tcp-rl-0");
        assert!(dead.is_empty());
        assert!(state.last_prune.is_some());

        // Close client #2 and wait for loopback FIN delivery.
        drop(close_after_first);
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            let closed = state
                .entries
                .iter()
                .find(|e| session_label(e) == "tcp-rl-2")
                .is_some_and(|e| e.stream.peer_closed());
            if closed {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }

        // Immediate second pop (within SPECULATIVE_PRUNE_INTERVAL) admits live #1
        // without speculatively sweeping #2 yet.
        let mut dead2 = Vec::new();
        let w2 = pop_prioritized_batch(&mut state, &tracker, 1, &mut dead2);
        assert_eq!(w2.len(), 1);
        assert_eq!(session_label(&w2[0]), "tcp-rl-1");

        // Third pop reaches dead #2 directly: MUST reap #2 into `dead` and admit #3.
        let mut dead3 = Vec::new();
        let w3 = pop_prioritized_batch(&mut state, &tracker, 1, &mut dead3);
        assert_eq!(w3.len(), 1);
        assert_eq!(session_label(&w3[0]), "tcp-rl-3");
        assert_eq!(dead3.len() + dead2.len(), 1);
        drop(live_clients);
    }

    #[test]
    #[ignore = "timed release microbenchmark: persistent 1024-deep steady-state warm tail & cold prefix"]
    fn bench_dp_ep_queue_persistent_steady_state_ab() {
        use std::hint::black_box;

        // Simulates steady-state C1024 saturation: 1,000 cold Turn-0 arrivals
        // queued in front while returning warm continuations arrive at the back
        // (with an already-warm session ID) and are popped one-by-one or in
        // small bursts.
        const COLD_DEPTH: usize = 1_000;
        const ITERS: usize = 4_000;

        let tracker = WarmSessionTracker::with_capacity(4_096);
        let mut ref_seen: HashMap<u64, u64> = HashMap::new();
        let warm_sid = "warm-tail-session";
        let warm_h = session_hash(warm_sid);
        tracker.mark_warm(warm_h);
        ref_seen.insert(warm_h, 1);

        let make_entry = |sid: &str, h: u64| -> Incoming {
            let mut inc = make_incoming("/v1/chat/completions", sid, "{}");
            inc.request.body_affinity_hash = Some(Some(h));
            inc
        };

        let mut cold_sids: Vec<(String, u64)> = Vec::with_capacity(COLD_DEPTH);
        for i in 0..COLD_DEPTH {
            let sid = format!("cold-front-{i}");
            let h = session_hash(&sid);
            cold_sids.push((sid, h));
        }

        let mut ref_state = ReferenceQueueState::new(
            cold_sids.iter().map(|(s, h)| make_entry(s, *h)).collect(),
            0,
        );
        let mut opt_state = QueueState::from_deque(
            cold_sids.iter().map(|(s, h)| make_entry(s, *h)).collect(),
            0,
        );

        // Warm 1 pop so `opt_state` populates `cold_prefix_tail` and `last_prune`.
        {
            let mut d = Vec::new();
            ref_state.entries.push_back(make_entry(warm_sid, warm_h));
            opt_state.entries.push_back(make_entry(warm_sid, warm_h));
            let rw = reference_pop_prioritized_batch(&mut ref_state, &ref_seen, 1, &mut d);
            let ow = pop_prioritized_batch(&mut opt_state, &tracker, 1, &mut d);
            assert_eq!(session_label(&rw[0]), warm_sid);
            assert_eq!(session_label(&ow[0]), warm_sid);
        }

        let mut ref_ns = 0u128;
        let mut opt_ns = 0u128;
        let mut chk = 0u64;
        for it in 0..ITERS {
            // Replenish when anti-starvation pops a cold front entry every 5th wave.
            let push_warm = make_entry(warm_sid, warm_h);
            ref_state.entries.push_back(push_warm);
            let mut d_ref = Vec::new();
            let t0 = Instant::now();
            let rw = reference_pop_prioritized_batch(&mut ref_state, &ref_seen, 1, &mut d_ref);
            ref_ns += t0.elapsed().as_nanos();
            if session_label(&rw[0]) != warm_sid {
                let (ref s, h) = cold_sids[it % COLD_DEPTH];
                ref_state.entries.push_back(make_entry(s, h));
            }

            let push_warm_opt = make_entry(warm_sid, warm_h);
            opt_state.entries.push_back(push_warm_opt);
            let mut d_opt = Vec::new();
            let t1 = Instant::now();
            let ow = pop_prioritized_batch(&mut opt_state, &tracker, 1, &mut d_opt);
            opt_ns += t1.elapsed().as_nanos();
            assert_eq!(session_label(&ow[0]), session_label(&rw[0]));
            if session_label(&ow[0]) != warm_sid {
                let (ref s, h) = cold_sids[it % COLD_DEPTH];
                opt_state.entries.push_back(make_entry(s, h));
            }
            chk ^= (ow.len() as u64).wrapping_add(it as u64);
        }
        black_box(chk);
        let ref_us = ref_ns as f64 / 1e3 / ITERS as f64;
        let opt_us = opt_ns as f64 / 1e3 / ITERS as f64;
        eprintln!(
            "BENCH_DP_EP_QUEUE_PERSISTENT_TAIL1000: ref={:.2}us opt={:.3}us speedup={:.1}x",
            ref_us,
            opt_us,
            ref_us / opt_us
        );
    }
}
