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
use super::dp_ep::{request_matches_warm_set, request_priority_tier};
use super::json_scan::{PROXY_PRIORITY_BACKGROUND, PROXY_PRIORITY_INTERACTIVE};
use super::wire::StreamCommit;
use super::{BUSY_POLL, SHUTDOWN_POLL};

/// Maximum number of consecutive warm-continuation admissions allowed to bypass
/// an older waiting cold arrival before the oldest waiting cold arrival is
/// unconditionally admitted next.
pub(super) const WARM_ADMISSION_BURST_CAP: usize = 4;

/// Maximum number of consecutive `Normal` admissions allowed to bypass an older
/// waiting `Background` arrival before the oldest waiting `Background` arrival
/// is guaranteed an admission slot (bounded anti-starvation).
pub(super) const NON_BG_ADMISSION_BURST_CAP: usize = 8;

/// Maximum number of consecutive `Interactive` admissions allowed to bypass an
/// older waiting `Normal`/`Background` arrival before one non-interactive slot
/// is guaranteed admission (bounded anti-starvation under sustained interactive
/// floods).
pub(super) const INTERACTIVE_ADMISSION_BURST_CAP: usize = 8;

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
    priority: u8,
    live: bool,
}

const _: () = assert!(std::mem::size_of::<SlotMeta>() == 32);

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
    interactive_count: usize,
    background_count: usize,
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
            interactive_count: 0,
            background_count: 0,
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
    fn priority_of(&self, idx: u32) -> u8 {
        self.meta[idx as usize].priority
    }

    #[inline]
    fn payload(&self, idx: u32) -> &Incoming {
        self.payloads[idx as usize]
            .as_ref()
            .expect("live slab slot holds Incoming")
    }

    fn push_back(&mut self, incoming: Incoming) -> u32 {
        let tag = route_path_tag(&incoming.request.path);
        let priority = request_priority_tier(&incoming.request);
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
            priority,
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
        if priority == PROXY_PRIORITY_INTERACTIVE {
            self.interactive_count += 1;
        } else if priority == PROXY_PRIORITY_BACKGROUND {
            self.background_count += 1;
        }
        idx
    }

    #[inline]
    fn unlink_and_take(&mut self, idx: u32) -> (u32, u32, Incoming) {
        let m = &mut self.meta[idx as usize];
        debug_assert!(m.live, "unlinking dead slab slot");
        let prev = m.prev;
        let next = m.next;
        let priority = m.priority;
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
        if priority == PROXY_PRIORITY_INTERACTIVE {
            self.interactive_count = self.interactive_count.saturating_sub(1);
        } else if priority == PROXY_PRIORITY_BACKGROUND {
            self.background_count = self.background_count.saturating_sub(1);
        }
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
        self.interactive_count = 0;
        self.background_count = 0;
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
            interactive_count: 0,
            background_count: 0,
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
    non_bg_bypasses: usize,
    interactive_bypasses: usize,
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
            non_bg_bypasses: 0,
            interactive_bypasses: 0,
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
            non_bg_bypasses: 0,
            interactive_bypasses: 0,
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
#[inline]
fn matches_selected_path(
    entries: &QueueSlab,
    idx: u32,
    selected_path_tag: u8,
    selected_custom_path: Option<&str>,
) -> bool {
    if selected_path_tag != 0 {
        entries.path_tag_of(idx) == selected_path_tag
    } else {
        entries.path_tag_of(idx) == 0
            && entries.payload(idx).request.path == selected_custom_path.unwrap_or("")
    }
}

/// Bounded-probe, single-pass O(Q) QoS-prioritized batch pop invoked ONLY when
/// the queue holds at least one `Interactive` or `Background` entry (zero
/// overhead on default all-`Normal` workloads).
///
/// Enforces:
/// 1. `PRUNE_SCAN_BUDGET` cap on speculative `peer_closed()` syscalls under the
///    queue mutex (never O(width * Q) probes).
/// 2. Bounded `INTERACTIVE_ADMISSION_BURST_CAP` anti-starvation for `Normal` /
///    `Background` under sustained `Interactive` floods.
/// 3. Bounded `NON_BG_ADMISSION_BURST_CAP` anti-starvation for `Background`.
/// 4. Bounded `WARM_ADMISSION_BURST_CAP` with `warm_bypasses` reset whenever
///    the oldest eligible cold `Normal` slot is admitted (even if a `Background`
///    slot sits at `entries.head`).
fn pop_qos_prioritized_batch(
    state: &mut QueueState,
    warm_tracker: &WarmSessionTracker,
    width: usize,
    dead: &mut Vec<Incoming>,
) -> Vec<Incoming> {
    let mut wave = Vec::with_capacity(width.min(state.entries.len()));
    let mut probes_left = PRUNE_SCAN_BUDGET;

    let tiers_full = |entries: &QueueSlab,
                      inter_len: usize,
                      bg_len: usize,
                      warm_norm_len: usize,
                      cold_norm_len: usize,
                      has_warm: bool| {
        let normal_count = entries
            .len()
            .saturating_sub(entries.interactive_count + entries.background_count);
        let inter_full = inter_len >= width.min(entries.interactive_count);
        let bg_full = bg_len >= width.min(entries.background_count);
        let norm_full = if normal_count == 0 {
            true
        } else if !has_warm {
            cold_norm_len >= width.min(normal_count)
        } else {
            (warm_norm_len >= width && cold_norm_len >= width)
                || warm_norm_len + cold_norm_len >= normal_count
        };
        inter_full && bg_full && norm_full
    };

    // Single pass under optional warm_guard (acquired only when `Normal`
    // entries are present and `warm_tracker` is non-empty): partition live
    // entries into arrival-ordered per-tier candidate lists
    // `(slot, arrival_ord, already_probed)`, capped at `width` candidates per
    // tier with exact count-aware early exit so we never scan past satisfied
    // tiers or duplicate `peer_closed()` syscalls in assembly.
    let mut inter_slots: Vec<(u32, usize, bool)> = Vec::new();
    let mut warm_norm_slots: Vec<(u32, usize, bool)> = Vec::new();
    let mut cold_norm_slots: Vec<(u32, usize, bool)> = Vec::new();
    let mut bg_slots: Vec<(u32, usize, bool)> = Vec::new();

    {
        let has_normal = state.entries.len()
            > state
                .entries
                .interactive_count
                .saturating_add(state.entries.background_count);
        let warm_guard = (has_normal && !warm_tracker.is_empty()).then(|| {
            warm_tracker
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        });
        let warm_epochs = warm_guard
            .as_ref()
            .filter(|w| !w.is_empty())
            .map(|w| (w.insert_epoch(), w.evict_epoch()));

        let mut ord = 0usize;
        let mut cur = state.entries.head;
        while cur != SLAB_NONE {
            let next = state.entries.next_of(cur);
            let probed = if probes_left > 0 {
                probes_left -= 1;
                if state.entries.payload(cur).stream.peer_closed() {
                    dead.push(state.remove_slot(cur));
                    if tiers_full(
                        &state.entries,
                        inter_slots.len(),
                        bg_slots.len(),
                        warm_norm_slots.len(),
                        cold_norm_slots.len(),
                        warm_epochs.is_some(),
                    ) {
                        break;
                    }
                    cur = next;
                    continue;
                }
                true
            } else {
                false
            };
            let prio = state.entries.priority_of(cur);
            if prio == PROXY_PRIORITY_INTERACTIVE {
                if inter_slots.len() < width {
                    inter_slots.push((cur, ord, probed));
                }
            } else if prio == PROXY_PRIORITY_BACKGROUND {
                if bg_slots.len() < width {
                    bg_slots.push((cur, ord, probed));
                }
            } else {
                let is_warm = match (warm_guard.as_deref(), warm_epochs) {
                    (Some(warm_inner), Some((ins_ep, ev_ep))) => {
                        is_warm_slot(cur, &mut state.entries, warm_inner, ins_ep, ev_ep)
                    }
                    _ => false,
                };
                if is_warm {
                    if warm_norm_slots.len() < width {
                        warm_norm_slots.push((cur, ord, probed));
                    }
                } else if cold_norm_slots.len() < width {
                    cold_norm_slots.push((cur, ord, probed));
                }
            }
            ord += 1;
            if tiers_full(
                &state.entries,
                inter_slots.len(),
                bg_slots.len(),
                warm_norm_slots.len(),
                cold_norm_slots.len(),
                warm_epochs.is_some(),
            ) {
                break;
            }
            cur = next;
        }
    }

    // Assemble wave in O(width) with zero locks held on `warm_tracker`.
    let mut i_pos = 0usize;
    let mut wn_pos = 0usize;
    let mut cn_pos = 0usize;
    let mut b_pos = 0usize;
    let mut has_selected_path = false;
    let mut selected_path_tag: u8 = 0;
    let mut selected_custom_path: Option<String> = None;

    let advance_to_live_matching = |state: &mut QueueState,
                                    dead: &mut Vec<Incoming>,
                                    slots: &[(u32, usize, bool)],
                                    pos: &mut usize,
                                    has_path: bool,
                                    path_tag: u8,
                                    custom_path: Option<&str>|
     -> Option<(u32, usize)> {
        while *pos < slots.len() {
            let (slot, ord, already_probed) = slots[*pos];
            if !already_probed && state.entries.payload(slot).stream.peer_closed() {
                dead.push(state.remove_slot(slot));
                *pos += 1;
                continue;
            }
            if has_path && !matches_selected_path(&state.entries, slot, path_tag, custom_path) {
                *pos += 1;
                continue;
            }
            return Some((slot, ord));
        }
        None
    };

    while wave.len() < width {
        let cand_i = advance_to_live_matching(
            state,
            dead,
            &inter_slots,
            &mut i_pos,
            has_selected_path,
            selected_path_tag,
            selected_custom_path.as_deref(),
        );
        let cand_wn = advance_to_live_matching(
            state,
            dead,
            &warm_norm_slots,
            &mut wn_pos,
            has_selected_path,
            selected_path_tag,
            selected_custom_path.as_deref(),
        );
        let cand_cn = advance_to_live_matching(
            state,
            dead,
            &cold_norm_slots,
            &mut cn_pos,
            has_selected_path,
            selected_path_tag,
            selected_custom_path.as_deref(),
        );
        let cand_b = advance_to_live_matching(
            state,
            dead,
            &bg_slots,
            &mut b_pos,
            has_selected_path,
            selected_path_tag,
            selected_custom_path.as_deref(),
        );

        let oldest_non_inter_ord = [cand_wn, cand_cn, cand_b]
            .into_iter()
            .flatten()
            .map(|(_, o)| o)
            .min();

        // Tier 1: Interactive preemption (bounded by INTERACTIVE_ADMISSION_BURST_CAP
        // whenever an older non-interactive entry is waiting).
        let pick_interactive = match (cand_i, oldest_non_inter_ord) {
            (Some(_), None) => true,
            (Some((_, i_ord)), Some(ni_ord)) => {
                i_ord < ni_ord || state.interactive_bypasses < INTERACTIVE_ADMISSION_BURST_CAP
            }
            (None, _) => false,
        };

        let chosen_slot = if pick_interactive {
            let (slot, i_ord) = cand_i.expect("pick_interactive requires cand_i");
            i_pos += 1;
            if oldest_non_inter_ord.is_some_and(|ni_ord| ni_ord < i_ord) {
                state.interactive_bypasses += 1;
            } else {
                state.interactive_bypasses = 0;
            }
            slot
        } else {
            // Admitting a non-interactive entry resets interactive anti-starvation burst.
            state.interactive_bypasses = 0;

            let oldest_norm = match (cand_wn, cand_cn) {
                (Some(w), Some(c)) => Some(if w.1 < c.1 { w } else { c }),
                (Some(w), None) => Some(w),
                (None, Some(c)) => Some(c),
                (None, None) => None,
            };

            let pick_bg = match (cand_b, oldest_norm) {
                (Some(_), None) => true,
                (Some((_, b_ord)), Some((_, n_ord))) => {
                    b_ord < n_ord && state.non_bg_bypasses >= NON_BG_ADMISSION_BURST_CAP
                }
                (None, _) => false,
            };

            if pick_bg {
                let (slot, _) = cand_b.expect("pick_bg requires cand_b");
                b_pos += 1;
                state.non_bg_bypasses = 0;
                slot
            } else if oldest_norm.is_some() {
                // Choose between oldest warm normal and oldest cold normal, honoring
                // WARM_ADMISSION_BURST_CAP and resetting warm_bypasses whenever the
                // oldest eligible cold Normal slot is admitted (regardless of any
                // Background slot sitting at `entries.head`).
                let (slot, picked_ord) = match (cand_wn, cand_cn) {
                    (Some((ws, wo)), Some((cs, co))) => {
                        if wo < co {
                            wn_pos += 1;
                            (ws, wo)
                        } else if state.warm_bypasses < WARM_ADMISSION_BURST_CAP {
                            wn_pos += 1;
                            state.warm_bypasses += 1;
                            (ws, wo)
                        } else {
                            cn_pos += 1;
                            state.warm_bypasses = 0;
                            (cs, co)
                        }
                    }
                    (Some((ws, wo)), None) => {
                        wn_pos += 1;
                        (ws, wo)
                    }
                    (None, Some((cs, co))) => {
                        cn_pos += 1;
                        state.warm_bypasses = 0;
                        (cs, co)
                    }
                    (None, None) => unreachable!(),
                };
                if cand_b.is_some_and(|(_, b_ord)| b_ord < picked_ord) {
                    state.non_bg_bypasses += 1;
                } else {
                    state.non_bg_bypasses = 0;
                }
                slot
            } else {
                break;
            }
        };

        let item = state.remove_slot(chosen_slot);
        if !has_selected_path {
            has_selected_path = true;
            selected_path_tag = route_path_tag(&item.request.path);
            if selected_path_tag == 0 {
                selected_custom_path = Some(item.request.path.clone());
            }
        }
        wave.push(item);
    }

    if state.entries.is_empty() {
        state.warm_bypasses = 0;
        state.non_bg_bypasses = 0;
        state.interactive_bypasses = 0;
    } else {
        if state.entries.background_count == 0 {
            state.non_bg_bypasses = 0;
        }
        if state.entries.interactive_count == 0 {
            state.interactive_bypasses = 0;
        }
    }
    wave
}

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
            state.non_bg_bypasses = 0;
            state.interactive_bypasses = 0;
            return Vec::new();
        }
    }

    if state.entries.interactive_count > 0 || state.entries.background_count > 0 {
        // Homogeneous all-Interactive or all-Background queues have zero
        // cross-tier arbitration and do not consult `warm_tracker`: take the
        // zero-allocation FIFO fast path directly.
        if state.entries.interactive_count == state.entries.len()
            || state.entries.background_count == state.entries.len()
        {
            state.interactive_bypasses = 0;
            state.non_bg_bypasses = 0;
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
        return pop_qos_prioritized_batch(state, warm_tracker, width, dead);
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
        state.non_bg_bypasses = 0;
        state.interactive_bypasses = 0;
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
mod tests;
