//! Single-pass SWAR RFC 8259 JSON scanner for world-proxy request metadata.
//!
//! Extracts both `stream: bool` (for SSE relay routing) and the deterministic
//! 64-bit FNV-1a DP-EP prefix-affinity hash (`prompt_cache_key`, or
//! `system`/`instructions` + first non-system turn on separate byte budgets)
//! in **one** allocation-free pass over the HTTP body during parallel accept
//! reads, avoiding two separate `serde_json` character-by-character scans and
//! eliminating serialized JSON scanning on the single-threaded DP4-EP4 wave
//! collector.

/// Maximum bytes hashed from the leading system/instructions prompt.
pub(super) const AFFINITY_SYSTEM_BYTES: usize = 256;
/// Maximum bytes hashed from the first non-system (user) prompt. Kept on a
/// separate budget from `AFFINITY_SYSTEM_BYTES` so concurrent coding agents
/// that share a large 4-20 KiB system prompt still hash to distinct keys.
pub(super) const AFFINITY_USER_BYTES: usize = 512;
/// Maximum JSON container nesting depth (matches `serde_json`'s 128 default).
const MAX_JSON_DEPTH: usize = 128;

/// Compact wire-side QoS priority tier values shared by the proxy admission
/// queue and DP-EP rank router (`Background < Normal < Interactive`).
pub(super) const PROXY_PRIORITY_BACKGROUND: u8 = 0;
pub(super) const PROXY_PRIORITY_NORMAL: u8 = 1;
pub(super) const PROXY_PRIORITY_INTERACTIVE: u8 = 2;

/// Parse an explicit `"priority"` / `X-Ember-Priority` token into a compact
/// proxy priority tier (`0 = background`, `1 = normal`, `2 = interactive`).
pub(super) fn parse_proxy_priority_str(raw: &str) -> Option<u8> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Some(PROXY_PRIORITY_NORMAL);
    }
    if trimmed.eq_ignore_ascii_case("interactive")
        || trimmed.eq_ignore_ascii_case("high")
        || trimmed.eq_ignore_ascii_case("priority")
    {
        Some(PROXY_PRIORITY_INTERACTIVE)
    } else if trimmed.eq_ignore_ascii_case("normal")
        || trimmed.eq_ignore_ascii_case("default")
        || trimmed.eq_ignore_ascii_case("auto")
    {
        Some(PROXY_PRIORITY_NORMAL)
    } else if trimmed.eq_ignore_ascii_case("background")
        || trimmed.eq_ignore_ascii_case("low")
        || trimmed.eq_ignore_ascii_case("flex")
        || trimmed.eq_ignore_ascii_case("batch")
    {
        Some(PROXY_PRIORITY_BACKGROUND)
    } else {
        None
    }
}

/// Soft fallback parser for OpenAI `"service_tier"` (`"priority"` / `"flex"`).
fn parse_proxy_service_tier_str(raw: &str) -> Option<u8> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("priority") {
        Some(PROXY_PRIORITY_INTERACTIVE)
    } else if trimmed.eq_ignore_ascii_case("flex") {
        Some(PROXY_PRIORITY_BACKGROUND)
    } else {
        None
    }
}

/// Metadata extracted from a request JSON body in one pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct RequestJsonSummary {
    pub(super) continuation_id: Option<String>,
    /// True iff `body` is valid JSON whose top-level `"stream"` field is `true`.
    pub(super) stream: bool,
    /// Deterministic 64-bit FNV-1a prefix-affinity hash, matching the DOM
    /// oracle byte-for-byte.
    pub(super) affinity_hash: Option<u64>,
    /// Progressive cumulative message-prefix fingerprints for deepest-prefix
    /// DP-EP rank routing (`david/ember#2008`).
    pub(super) content_prefixes: crate::dp_ep_router::ContentPrefixes,
    /// True iff the request supplied a non-empty top-level `"prompt_cache_key"`
    /// string (or standalone `"continuation_id"` fallback before continuation
    /// routing enrichment).
    pub(super) has_prompt_cache_key: bool,
    /// True iff the request explicitly supplied a non-empty top-level
    /// `"prompt_cache_key"` string (never set from `"continuation_id"`).
    pub(super) has_explicit_prompt_cache_key: bool,
    /// Effective combined (`X-Ember-Cache-Salt` header + JSON `"cache_salt"`)
    /// isolation salt extracted during the same pass.
    pub(super) cache_salt: Option<crate::prefix_cache::CacheSalt>,
    /// Optional top-level JSON `"priority"` (or soft `"service_tier"`) tier
    /// extracted during the same pass (`0 = background`, `1 = normal`,
    /// `2 = interactive`).
    pub(super) priority_tier: Option<u8>,
}

/// 64-bit FNV-1a hasher used for session-header and prefix-affinity keys.
#[derive(Debug, Clone, Copy)]
pub(super) struct Fnv1a64(u64);

impl Fnv1a64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    pub(super) const fn new() -> Self {
        Self(Self::OFFSET)
    }

    #[inline]
    pub(super) fn update(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    pub(super) const fn finish(self) -> u64 {
        self.0
    }
}

#[inline]
fn hash_bounded_raw(hasher: &mut Fnv1a64, raw: &[u8]) {
    const HEAD_CAP: usize = 3_840;
    const TAIL_CAP: usize = 256;
    hasher.update(b"\x1e");
    hasher.update(&(raw.len() as u64).to_le_bytes());
    if raw.len() <= HEAD_CAP + TAIL_CAP {
        hasher.update(raw);
    } else {
        hasher.update(&raw[..HEAD_CAP]);
        hasher.update(&raw[raw.len() - TAIL_CAP..]);
    }
}

/// Scan `body` once, validating RFC 8259 syntax and UTF-8 inline while
/// extracting both top-level `"stream": true` and the DP-EP prefix-affinity
/// hash.
#[cfg(test)]
pub(super) fn scan_request_json(body: &[u8]) -> RequestJsonSummary {
    scan_request_json_with_header_salt(body, None)
}

/// Like [`scan_request_json`], combining an optional outer `X-Ember-Cache-Salt`
/// header salt with any JSON `"cache_salt"` field to scope both
/// `affinity_hash` and progressive `content_prefixes`. When no salt is present
/// on either side, every hash is bit-identical to [`scan_request_json`].
pub(super) fn scan_request_json_with_header_salt(
    body: &[u8],
    header_salt: Option<crate::prefix_cache::CacheSalt>,
) -> RequestJsonSummary {
    scan_request_json_with_header_and_body_salt(body, header_salt).0
}

/// Like [`scan_request_json_with_header_salt`], also returning the raw JSON
/// body `"cache_salt"` digest (independent of `header_salt`) so
/// [`super::wire::Request`] can cache it for O(1) `explicit_session_header_hash`
/// lookups without changing [`RequestJsonSummary`] equality semantics.
pub(super) fn scan_request_json_with_header_and_body_salt(
    body: &[u8],
    header_salt: Option<crate::prefix_cache::CacheSalt>,
) -> (RequestJsonSummary, Option<crate::prefix_cache::CacheSalt>) {
    scan_request_json_with_continuation_base_inner(body, header_salt, None)
}

/// Extend an incremental [`MessagePrefixCursor`] with the `"messages"` array
/// inside a `/v1/continuations` create or `/append` JSON body.
///
/// Mirrors [`scan_request_json`]'s `read_messages_array` byte-for-byte so
/// later delta `/v1/chat/completions` turns produce the exact same progressive
/// `ContentPrefixes` and leading `system + first_user` affinity hash as an
/// unstripped full-history request.
pub(crate) fn extend_continuation_cursor(
    base: Option<&MessagePrefixCursor>,
    body: &[u8],
) -> Option<MessagePrefixCursor> {
    if body.is_empty() {
        return None;
    }
    let mut scanner = JsonScanner {
        bytes: body,
        pos: 0,
        saw_complex_number: false,
        #[cfg(target_arch = "x86_64")]
        has_avx2: std::arch::is_x86_feature_detected!("avx2"),
    };
    scanner.scan_continuation_messages(base).ok()
}

/// Re-scan a delta `/v1/chat/completions` body seeded with a resolved
/// continuation's [`MessagePrefixCursor`] and inherited body `cache_salt`,
/// producing the exact `ContentPrefixes`, `affinity_hash`, and `cache_salt`
/// of the expanded full conversation without treating the rotating
/// `continuation_id` as an explicit `prompt_cache_key`.
pub(super) fn scan_request_json_with_continuation_base(
    body: &[u8],
    header_salt: Option<crate::prefix_cache::CacheSalt>,
    base: &MessagePrefixCursor,
    inherited_body_salt: Option<crate::prefix_cache::CacheSalt>,
) -> (RequestJsonSummary, Option<crate::prefix_cache::CacheSalt>) {
    scan_request_json_with_continuation_base_inner(
        body,
        header_salt,
        Some((base, inherited_body_salt)),
    )
}

fn scan_request_json_with_continuation_base_inner(
    body: &[u8],
    header_salt: Option<crate::prefix_cache::CacheSalt>,
    continuation_base: Option<(&MessagePrefixCursor, Option<crate::prefix_cache::CacheSalt>)>,
) -> (RequestJsonSummary, Option<crate::prefix_cache::CacheSalt>) {
    let empty_summary = |cache_salt| RequestJsonSummary {
        stream: false,
        affinity_hash: None,
        content_prefixes: crate::dp_ep_router::ContentPrefixes::EMPTY,
        has_prompt_cache_key: false,
        has_explicit_prompt_cache_key: false,
        continuation_id: None,
        cache_salt,
        priority_tier: None,
    };
    if body.is_empty() {
        return (empty_summary(header_salt), None);
    }
    let mut scanner = JsonScanner {
        bytes: body,
        pos: 0,
        saw_complex_number: false,
        #[cfg(target_arch = "x86_64")]
        has_avx2: std::arch::is_x86_feature_detected!("avx2"),
    };
    scanner
        .scan_root(header_salt, continuation_base)
        .unwrap_or((empty_summary(header_salt), None))
}

/// Outcome of the zero-DOM [`rewrite_force_buffered`] pass.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum ForceBufferedScan {
    /// Body is invalid JSON, not a root object, or has `"stream"` != `true`:
    /// caller keeps the original body untouched.
    NotStreaming,
    /// Body was valid JSON with `"stream": true` and has been spliced to
    /// `"stream": false` with `"stream_options"` removed.
    Rewritten(Vec<u8>),
    /// Body contained duplicate `"stream"`/`"stream_options"` keys or a wide /
    /// exponent number that may overflow `f64`; caller falls back to
    /// `serde_json` for exact parity.
    Fallback,
}

/// Rewrite a top-level `"stream": true` JSON object to `"stream": false` and
/// elide `"stream_options"` in a single AVX2/SWAR RFC 8259 validating pass
/// without building or re-serializing a `serde_json::Value` DOM tree for
/// `"messages"`, `"tools"`, or other fields.
pub(super) fn rewrite_force_buffered(body: &[u8]) -> ForceBufferedScan {
    if body.is_empty() {
        return ForceBufferedScan::NotStreaming;
    }
    let mut scanner = JsonScanner {
        bytes: body,
        pos: 0,
        saw_complex_number: false,
        #[cfg(target_arch = "x86_64")]
        has_avx2: std::arch::is_x86_feature_detected!("avx2"),
    };
    scanner.scan_force_buffered()
}

/// Lookup table for single-byte RFC 8259 simple escape selectors following `\`.
static SIMPLE_ESCAPE: [u8; 256] = {
    let mut table = [0u8; 256];
    table[b'"' as usize] = 1;
    table[b'\\' as usize] = 1;
    table[b'/' as usize] = 1;
    table[b'b' as usize] = 1;
    table[b'f' as usize] = 1;
    table[b'n' as usize] = 1;
    table[b'r' as usize] = 1;
    table[b't' as usize] = 1;
    table
};

/// Validate one UTF-8 scalar value starting at `bytes[i]` (where `bytes[i] >= 0x80`)
/// according to RFC 3629, returning its byte length (`2`, `3`, or `4`).
#[inline]
fn validate_utf8_char(bytes: &[u8], i: usize) -> Result<usize, ()> {
    let b0 = *bytes.get(i).ok_or(())?;
    match b0 {
        0xC2..=0xDF => {
            let b1 = *bytes.get(i + 1).ok_or(())?;
            if (b1 & 0xC0) == 0x80 {
                Ok(2)
            } else {
                Err(())
            }
        }
        0xE0 => {
            let b1 = *bytes.get(i + 1).ok_or(())?;
            let b2 = *bytes.get(i + 2).ok_or(())?;
            if (0xA0..=0xBF).contains(&b1) && (b2 & 0xC0) == 0x80 {
                Ok(3)
            } else {
                Err(())
            }
        }
        0xE1..=0xEC | 0xEE..=0xEF => {
            let b1 = *bytes.get(i + 1).ok_or(())?;
            let b2 = *bytes.get(i + 2).ok_or(())?;
            if (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 {
                Ok(3)
            } else {
                Err(())
            }
        }
        0xED => {
            let b1 = *bytes.get(i + 1).ok_or(())?;
            let b2 = *bytes.get(i + 2).ok_or(())?;
            // Reject UTF-16 surrogate code points U+D800..=U+DFFF.
            if (0x80..=0x9F).contains(&b1) && (b2 & 0xC0) == 0x80 {
                Ok(3)
            } else {
                Err(())
            }
        }
        0xF0 => {
            let b1 = *bytes.get(i + 1).ok_or(())?;
            let b2 = *bytes.get(i + 2).ok_or(())?;
            let b3 = *bytes.get(i + 3).ok_or(())?;
            if (0x90..=0xBF).contains(&b1) && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80 {
                Ok(4)
            } else {
                Err(())
            }
        }
        0xF1..=0xF3 => {
            let b1 = *bytes.get(i + 1).ok_or(())?;
            let b2 = *bytes.get(i + 2).ok_or(())?;
            let b3 = *bytes.get(i + 3).ok_or(())?;
            if (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80 {
                Ok(4)
            } else {
                Err(())
            }
        }
        0xF4 => {
            let b1 = *bytes.get(i + 1).ok_or(())?;
            let b2 = *bytes.get(i + 2).ok_or(())?;
            let b3 = *bytes.get(i + 3).ok_or(())?;
            // Reject code points above U+10FFFF.
            if (0x80..=0x8F).contains(&b1) && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80 {
                Ok(4)
            } else {
                Err(())
            }
        }
        _ => Err(()),
    }
}

/// Bounded byte accumulator for streaming JSON prefix extraction.
#[derive(Clone, Debug)]
struct BoundedPrefix {
    bytes: Vec<u8>,
    limit: usize,
}

impl BoundedPrefix {
    fn new(limit: usize) -> Self {
        Self {
            bytes: Vec::new(),
            limit,
        }
    }

    #[inline]
    fn is_full(&self) -> bool {
        self.bytes.len() >= self.limit
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.limit.saturating_sub(self.bytes.len())
    }

    #[inline]
    fn push_bytes(&mut self, src: &[u8]) {
        let take = src.len().min(self.remaining());
        if take > 0 {
            if self.bytes.is_empty() {
                self.bytes.reserve(self.limit.min(src.len()));
            }
            self.bytes.extend_from_slice(&src[..take]);
        }
    }
}

/// Incremental prefix-routing state accumulated over a stored continuation's
/// canonical message history.
#[derive(Clone, Debug)]
pub(crate) struct MessagePrefixCursor {
    cum_hash: Fnv1a64,
    cum_bytes: u32,
    content_prefixes: crate::dp_ep_router::ContentPrefixes,
    sys: BoundedPrefix,
    first_user: Option<BoundedPrefix>,
}

impl Default for MessagePrefixCursor {
    fn default() -> Self {
        let mut cum_hash = Fnv1a64::new();
        cum_hash.update(b"msgs:");
        Self {
            cum_hash,
            cum_bytes: 0,
            content_prefixes: crate::dp_ep_router::ContentPrefixes::EMPTY,
            sys: BoundedPrefix::new(AFFINITY_SYSTEM_BYTES),
            first_user: None,
        }
    }
}

impl MessagePrefixCursor {
    fn into_messages_prefix(self) -> MessagesPrefix {
        MessagesPrefix {
            sys: self.sys,
            first_user: self.first_user,
            content_prefixes: self.content_prefixes,
        }
    }
}

struct MessagesPrefix {
    sys: BoundedPrefix,
    first_user: Option<BoundedPrefix>,
    content_prefixes: crate::dp_ep_router::ContentPrefixes,
}

enum InputField {
    Array(MessagesPrefix),
    String(BoundedPrefix),
    Other(BoundedPrefix),
}

enum TopKey {
    Stream,
    PromptCacheKey,
    ContinuationId,
    CacheSalt,
    Priority,
    ServiceTier,
    System,
    Instructions,
    Messages,
    Input,
    Prompt,
    Other,
}

enum ObjFieldKey {
    Role,
    Content,
    Text,
    Other,
}

struct JsonScanner<'a> {
    bytes: &'a [u8],
    pos: usize,
    saw_complex_number: bool,
    #[cfg(target_arch = "x86_64")]
    has_avx2: bool,
}

impl<'a> JsonScanner<'a> {
    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn skip_ws(&mut self) {
        let bytes = self.bytes;
        let mut i = self.pos;
        while i < bytes.len() {
            match bytes[i] {
                b' ' | b'\t' | b'\n' | b'\r' => i += 1,
                _ => break,
            }
        }
        self.pos = i;
    }

    #[inline]
    fn expect_byte(&mut self, expected: u8) -> Result<(), ()> {
        if self.bytes.get(self.pos) == Some(&expected) {
            self.pos += 1;
            Ok(())
        } else {
            Err(())
        }
    }

    #[inline]
    fn parse_hex4(&self, at: usize) -> Result<u16, ()> {
        if at + 4 > self.bytes.len() {
            return Err(());
        }
        let mut val = 0u16;
        for &b in &self.bytes[at..at + 4] {
            let d = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => return Err(()),
            };
            val = (val << 4) | d;
        }
        Ok(val)
    }

    /// Decode a `\uXXXX` escape (and any required UTF-16 low surrogate pair)
    /// starting at `self.bytes[at] == b'\\'`, returning `(decoded_char, next_pos)`.
    #[cold]
    fn decode_unicode_escape(&self, at: usize) -> Result<(char, usize), ()> {
        debug_assert!(self.bytes.get(at) == Some(&b'\\') && self.bytes.get(at + 1) == Some(&b'u'));
        let u1 = self.parse_hex4(at + 2)?;
        let next = at + 6;
        if (0xD800..=0xDBFF).contains(&u1) {
            if self.bytes.get(next) != Some(&b'\\') || self.bytes.get(next + 1) != Some(&b'u') {
                return Err(());
            }
            let u2 = self.parse_hex4(next + 2)?;
            if !(0xDC00..=0xDFFF).contains(&u2) {
                return Err(());
            }
            let code = 0x10000 + ((u32::from(u1 - 0xD800)) << 10) + u32::from(u2 - 0xDC00);
            let ch = char::from_u32(code).ok_or(())?;
            Ok((ch, next + 6))
        } else if (0xDC00..=0xDFFF).contains(&u1) {
            Err(())
        } else {
            let ch = char::from_u32(u32::from(u1)).ok_or(())?;
            Ok((ch, next))
        }
    }

    /// Find the next byte `>= start` that is `"`, `\`, `< 0x20`, or `>= 0x80`
    /// using a safe 8-byte SWAR scan over `chunks_exact(8)`. Every byte strictly
    /// before the returned index is guaranteed printable ASCII (`0x20..=0x7F`,
    /// valid UTF-8) and neither `"` nor `\`.
    #[inline]
    fn find_string_special_ascii(bytes: &[u8], start: usize) -> usize {
        const LO_20: u64 = 0x2020_2020_2020_2020;
        const LO_01: u64 = 0x0101_0101_0101_0101;
        const HI_80: u64 = 0x8080_8080_8080_8080;
        const QUOTE: u64 = 0x2222_2222_2222_2222;
        const SLASH: u64 = 0x5c5c_5c5c_5c5c_5c5c;

        let slice = &bytes[start..];
        let mut off = 0usize;
        let chunks = slice.chunks_exact(8);
        let rem = chunks.remainder();
        for chunk in chunks {
            let w = u64::from_le_bytes(chunk.try_into().unwrap());
            // For each byte b: if b >= 0x80, (w & HI_80) has bit 7 set; if all
            // bytes < 0x80, (w.wrapping_sub(LO_20) & HI_80) catches b < 0x20
            // with zero false positives on printable ASCII 0x20..=0x7F.
            let non_print_ascii = (w.wrapping_sub(LO_20) | w) & HI_80;
            let q = w ^ QUOTE;
            let has_quote = q.wrapping_sub(LO_01) & !q & HI_80;
            let s = w ^ SLASH;
            let has_slash = s.wrapping_sub(LO_01) & !s & HI_80;
            let mask = non_print_ascii | has_quote | has_slash;
            if mask != 0 {
                return start + off + (mask.trailing_zeros() >> 3) as usize;
            }
            off += 8;
        }
        for (j, &b) in rem.iter().enumerate() {
            if b == b'"' || b == b'\\' || !(0x20..0x80).contains(&b) {
                return start + off + j;
            }
        }
        bytes.len()
    }

    /// Skip past a JSON string whose opening `"` was already consumed,
    /// validating RFC 8259 escapes, forbidden control bytes, and UTF-8 inline.
    #[inline]
    fn skip_string(&mut self) -> Result<(), ()> {
        #[cfg(target_arch = "x86_64")]
        if self.has_avx2 && self.bytes.len().saturating_sub(self.pos) >= 64 {
            // SAFETY: `self.has_avx2` was initialized from
            // `std::arch::is_x86_feature_detected!("avx2")`, establishing AVX2
            // support on the current CPU before invoking the target-feature fn.
            return unsafe { self.skip_string_avx2() };
        }
        self.skip_string_swar()
    }

    /// Safe 8-byte SWAR string skipper with inline UTF-8 and escape validation.
    #[inline]
    fn skip_string_swar(&mut self) -> Result<(), ()> {
        let bytes = self.bytes;
        let len = bytes.len();
        let mut i = self.pos;
        loop {
            i = Self::find_string_special_ascii(bytes, i);
            if i >= len {
                return Err(());
            }
            let b = bytes[i];
            if b == b'"' {
                self.pos = i + 1;
                return Ok(());
            }
            if b == b'\\' {
                if i + 1 >= len {
                    return Err(());
                }
                let esc = bytes[i + 1];
                if SIMPLE_ESCAPE[esc as usize] != 0 {
                    i += 2;
                    continue;
                }
                if esc == b'u' {
                    let (_, next) = self.decode_unicode_escape(i)?;
                    i = next;
                    continue;
                }
                return Err(());
            }
            if b >= 0x80 {
                i += validate_utf8_char(bytes, i)?;
                continue;
            }
            // Control byte `< 0x20` inside string is invalid RFC 8259 JSON.
            return Err(());
        }
    }

    /// 64-byte AVX2 branchless string skipper with `vpshufb` parallel escape
    /// validation and inline UTF-8 verification.
    ///
    /// # Safety
    /// Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn skip_string_avx2(&mut self) -> Result<(), ()> {
        use std::arch::x86_64::*;

        let bytes = self.bytes;
        let len = bytes.len();
        let ptr = bytes.as_ptr();
        let mut i = self.pos;

        let v_quote = _mm256_set1_epi8(b'"' as i8);
        let v_slash = _mm256_set1_epi8(b'\\' as i8);
        // Signed i8 comparison `0x20 > byte` matches BOTH control bytes
        // `0x00..=0x1F` (0..=31) AND non-ASCII bytes `0x80..=0xFF` (-128..=-1)
        // in a single instruction.
        let v_ctrl = _mm256_set1_epi8(0x20i8);
        let v_zero = _mm256_setzero_si256();
        let v_0f = _mm256_set1_epi8(0x0f);
        // Nibble classification tables for the 8 RFC 8259 simple escapes:
        // `"` (0x22), `/` (0x2f), `\` (0x5c), `b` (0x62), `f` (0x66),
        // `n` (0x6e), `r` (0x72), `t` (0x74).
        // High nibble bitmask: hi=2 -> 0x04, hi=5 -> 0x20, hi=6 -> 0x40, hi=7 -> 0x80.
        let hi_tbl = _mm256_setr_epi8(
            0, 0, 0x04, 0, 0, 0x20, 0x40, -128i8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x04, 0, 0, 0x20,
            0x40, -128i8, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        // Low nibble allowed high-nibble mask:
        // lo=2: hi 2|6|7 (0xc4=-60), lo=4: hi 7 (0x80=-128), lo=6: hi 6 (0x40),
        // lo=c: hi 5 (0x20), lo=e: hi 6 (0x40), lo=f: hi 2 (0x04).
        let lo_tbl = _mm256_setr_epi8(
            0, 0, -60i8, 0, -128i8, 0, 0x40, 0, 0, 0, 0, 0, 0x20, 0, 0x40, 0x04, 0, 0, -60i8, 0,
            -128i8, 0, 0x40, 0, 0, 0, 0, 0, 0x20, 0, 0x40, 0x04,
        );

        // Invariant: `prev_escaped` is `1` iff `i > self.pos` and `bytes[i - 1]`
        // was an unescaped `\`, and `0` otherwise.
        let mut prev_escaped: u64 = 0;

        while i + 64 <= len {
            // SAFETY: loop condition guarantees `i + 64 <= len`, so both
            // unaligned 32-byte loads at `ptr.add(i)` and `ptr.add(i + 32)` lie
            // strictly inside `self.bytes`.
            let v0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let v1 = _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i);

            let b_or =
                _mm256_or_si256(_mm256_cmpgt_epi8(v_ctrl, v0), _mm256_cmpgt_epi8(v_ctrl, v1));
            let q0 = _mm256_cmpeq_epi8(v0, v_quote);
            let q1 = _mm256_cmpeq_epi8(v1, v_quote);
            let s0 = _mm256_cmpeq_epi8(v0, v_slash);
            let s1 = _mm256_cmpeq_epi8(v1, v_slash);

            let hi0 = _mm256_shuffle_epi8(hi_tbl, _mm256_and_si256(_mm256_srli_epi16(v0, 4), v_0f));
            let lo0 = _mm256_shuffle_epi8(lo_tbl, _mm256_and_si256(v0, v_0f));
            let bad_esc0 = _mm256_cmpeq_epi8(_mm256_and_si256(hi0, lo0), v_zero);

            let hi1 = _mm256_shuffle_epi8(hi_tbl, _mm256_and_si256(_mm256_srli_epi16(v1, 4), v_0f));
            let lo1 = _mm256_shuffle_epi8(lo_tbl, _mm256_and_si256(v1, v_0f));
            let bad_esc1 = _mm256_cmpeq_epi8(_mm256_and_si256(hi1, lo1), v_zero);

            let s_mask = (_mm256_movemask_epi8(s0) as u32 as u64)
                | ((_mm256_movemask_epi8(s1) as u32 as u64) << 32);
            let q_mask = (_mm256_movemask_epi8(q0) as u32 as u64)
                | ((_mm256_movemask_epi8(q1) as u32 as u64) << 32);
            let invalid_esc = (_mm256_movemask_epi8(bad_esc0) as u32 as u64)
                | ((_mm256_movemask_epi8(bad_esc1) as u32 as u64) << 32);

            let shifted = (s_mask << 1) | prev_escaped;
            let unescaped_q = q_mask & !shifted;
            let bad_any = _mm256_testz_si256(b_or, b_or) == 0;

            // Fast path 1: all 64 bytes are printable ASCII, no adjacent `\\`,
            // no unescaped closing `"`, and every escaped byte is a valid simple escape.
            if !bad_any && (unescaped_q | (s_mask & shifted) | (shifted & invalid_esc)) == 0 {
                prev_escaped = s_mask >> 63;
                i += 64;
                continue;
            }
            // Fast path 2: closing unescaped `"` inside this 64-byte block with
            // all bytes printable ASCII, no `\\`, and every escape strictly
            // before `q_pos` valid.
            if !bad_any && (s_mask & shifted) == 0 && unescaped_q != 0 {
                let q_pos = unescaped_q.trailing_zeros() as usize;
                let before_q = (1u64 << q_pos).wrapping_sub(1);
                if (shifted & before_q & invalid_esc) == 0 {
                    self.pos = i + q_pos + 1;
                    return Ok(());
                }
            }

            // Slow path for this 64-byte block: handles `\\`, `\uXXXX`,
            // multi-byte UTF-8, control characters, or invalid escapes.
            if prev_escaped != 0 {
                // `i - 1` holds an unescaped `\`, and `i < len` by `i + 64 <= len`.
                let esc = bytes[i];
                if SIMPLE_ESCAPE[esc as usize] != 0 {
                    i += 1;
                    prev_escaped = 0;
                    continue;
                }
                if esc == b'u' {
                    let (_, next) = self.decode_unicode_escape(i - 1)?;
                    i = next;
                    prev_escaped = 0;
                    continue;
                }
                return Err(());
            }
            let mut cur = i;
            let end = i + 64;
            while cur < end {
                let b = bytes[cur];
                if b == b'"' {
                    self.pos = cur + 1;
                    return Ok(());
                }
                if b == b'\\' {
                    if cur + 1 >= len {
                        return Err(());
                    }
                    let esc = bytes[cur + 1];
                    if SIMPLE_ESCAPE[esc as usize] != 0 {
                        cur += 2;
                        continue;
                    }
                    if esc == b'u' {
                        let (_, next) = self.decode_unicode_escape(cur)?;
                        cur = next;
                        continue;
                    }
                    return Err(());
                }
                if b >= 0x80 {
                    cur += validate_utf8_char(bytes, cur)?;
                    continue;
                }
                if b < 0x20 {
                    return Err(());
                }
                cur += 1;
            }
            i = cur;
            prev_escaped = 0;
        }

        if prev_escaped != 0 {
            if i >= len {
                return Err(());
            }
            let esc = bytes[i];
            if SIMPLE_ESCAPE[esc as usize] != 0 {
                i += 1;
            } else if esc == b'u' {
                let (_, next) = self.decode_unicode_escape(i - 1)?;
                i = next;
            } else {
                return Err(());
            }
        }
        self.pos = i;
        self.skip_string_swar()
    }

    /// Read an object key (opening `"` NOT yet consumed) and classify it with
    /// `classify` using zero heap allocations even when the key contains
    /// `\uXXXX` escapes or multi-byte UTF-8.
    #[inline]
    fn read_key_with<T>(&mut self, classify: impl FnOnce(&[u8]) -> T) -> Result<T, ()> {
        self.expect_byte(b'"')?;
        let start = self.pos;
        let bytes = self.bytes;
        let special = Self::find_string_special_ascii(bytes, start);
        if special >= bytes.len() {
            return Err(());
        }
        if bytes[special] == b'"' {
            self.pos = special + 1;
            return Ok(classify(&bytes[start..special]));
        }
        if bytes[special] < 0x20 {
            return Err(());
        }
        // Slow path: key contains an escape sequence or non-ASCII UTF-8. All
        // matched keys are at most 16 bytes (`"prompt_cache_key"`), so decode
        // up to 32 bytes on the stack and validate any remainder with `skip_string`.
        let mut buf = [0u8; 32];
        let mut len = 0usize;
        let mut overflow = false;
        let push_slice = |src: &[u8], buf: &mut [u8; 32], len: &mut usize, overflow: &mut bool| {
            if *overflow || *len + src.len() > buf.len() {
                *overflow = true;
            } else {
                buf[*len..*len + src.len()].copy_from_slice(src);
                *len += src.len();
            }
        };
        push_slice(&bytes[start..special], &mut buf, &mut len, &mut overflow);
        let mut i = special;
        loop {
            if i >= bytes.len() {
                return Err(());
            }
            let b = bytes[i];
            if b == b'"' {
                self.pos = i + 1;
                return Ok(if overflow {
                    classify(&[])
                } else {
                    classify(&buf[..len])
                });
            }
            let next = if b == b'\\' {
                if i + 1 >= bytes.len() {
                    return Err(());
                }
                match bytes[i + 1] {
                    b'"' => {
                        push_slice(b"\"", &mut buf, &mut len, &mut overflow);
                        i + 2
                    }
                    b'\\' => {
                        push_slice(b"\\", &mut buf, &mut len, &mut overflow);
                        i + 2
                    }
                    b'/' => {
                        push_slice(b"/", &mut buf, &mut len, &mut overflow);
                        i + 2
                    }
                    b'b' => {
                        push_slice(b"\x08", &mut buf, &mut len, &mut overflow);
                        i + 2
                    }
                    b'f' => {
                        push_slice(b"\x0c", &mut buf, &mut len, &mut overflow);
                        i + 2
                    }
                    b'n' => {
                        push_slice(b"\n", &mut buf, &mut len, &mut overflow);
                        i + 2
                    }
                    b'r' => {
                        push_slice(b"\r", &mut buf, &mut len, &mut overflow);
                        i + 2
                    }
                    b't' => {
                        push_slice(b"\t", &mut buf, &mut len, &mut overflow);
                        i + 2
                    }
                    b'u' => {
                        let (ch, next) = self.decode_unicode_escape(i)?;
                        let mut enc = [0u8; 4];
                        let s = ch.encode_utf8(&mut enc);
                        push_slice(s.as_bytes(), &mut buf, &mut len, &mut overflow);
                        next
                    }
                    _ => return Err(()),
                }
            } else if b >= 0x80 {
                let n = validate_utf8_char(bytes, i)?;
                push_slice(&bytes[i..i + n], &mut buf, &mut len, &mut overflow);
                i + n
            } else {
                return Err(());
            };
            if overflow {
                self.pos = next;
                self.skip_string()?;
                return Ok(classify(&[]));
            }
            let run_end = Self::find_string_special_ascii(bytes, next);
            if run_end >= bytes.len() {
                return Err(());
            }
            if run_end > next {
                push_slice(&bytes[next..run_end], &mut buf, &mut len, &mut overflow);
            }
            i = run_end;
        }
    }

    /// Read a short unescaped ASCII JSON string into a fixed 16-byte stack buffer
    /// (zero heap allocation; oversized or escaped strings skip cleanly and return `Ok(None)`).
    fn read_short_ascii_string(&mut self, buf: &mut [u8; 16]) -> Result<Option<usize>, ()> {
        let start = self.pos;
        let bytes = self.bytes;
        let special = Self::find_string_special_ascii(bytes, start);
        if special >= bytes.len() {
            return Err(());
        }
        if bytes[special] == b'"' {
            self.pos = special + 1;
            let raw = &bytes[start..special];
            if raw.len() <= buf.len() && raw.is_ascii() {
                buf[..raw.len()].copy_from_slice(raw);
                return Ok(Some(raw.len()));
            }
            return Ok(None);
        }
        self.skip_string()?;
        Ok(None)
    }

    /// Decode a full JSON string (opening `"` already consumed). Used only for
    /// `"prompt_cache_key"`.
    fn read_full_string(&mut self) -> Result<String, ()> {
        let start = self.pos;
        let bytes = self.bytes;
        let special = Self::find_string_special_ascii(bytes, start);
        if special >= bytes.len() {
            return Err(());
        }
        if bytes[special] == b'"' {
            self.pos = special + 1;
            let text = std::str::from_utf8(&bytes[start..special]).map_err(|_| ())?;
            return Ok(text.to_owned());
        }
        if bytes[special] < 0x20 {
            return Err(());
        }
        let mut out = String::new();
        if special > start {
            out.push_str(std::str::from_utf8(&bytes[start..special]).map_err(|_| ())?);
        }
        let mut i = special;
        loop {
            if i >= bytes.len() {
                return Err(());
            }
            let b = bytes[i];
            if b == b'"' {
                self.pos = i + 1;
                return Ok(out);
            }
            let next = if b == b'\\' {
                if i + 1 >= bytes.len() {
                    return Err(());
                }
                match bytes[i + 1] {
                    b'"' => {
                        out.push('"');
                        i + 2
                    }
                    b'\\' => {
                        out.push('\\');
                        i + 2
                    }
                    b'/' => {
                        out.push('/');
                        i + 2
                    }
                    b'b' => {
                        out.push('\x08');
                        i + 2
                    }
                    b'f' => {
                        out.push('\x0c');
                        i + 2
                    }
                    b'n' => {
                        out.push('\n');
                        i + 2
                    }
                    b'r' => {
                        out.push('\r');
                        i + 2
                    }
                    b't' => {
                        out.push('\t');
                        i + 2
                    }
                    b'u' => {
                        let (ch, next) = self.decode_unicode_escape(i)?;
                        out.push(ch);
                        next
                    }
                    _ => return Err(()),
                }
            } else if b >= 0x80 {
                let n = validate_utf8_char(bytes, i)?;
                out.push_str(std::str::from_utf8(&bytes[i..i + n]).map_err(|_| ())?);
                i + n
            } else {
                return Err(());
            };
            let run_end = Self::find_string_special_ascii(bytes, next);
            if run_end >= bytes.len() {
                return Err(());
            }
            if run_end > next {
                out.push_str(std::str::from_utf8(&bytes[next..run_end]).map_err(|_| ())?);
            }
            i = run_end;
        }
    }

    /// Decode a JSON string (opening `"` already consumed) into `out` up to its
    /// remaining budget, then validate the tail with `skip_string`. Returns
    /// `true` iff the complete decoded string fit without truncation.
    fn read_string_into(&mut self, out: &mut BoundedPrefix) -> Result<bool, ()> {
        let bytes = self.bytes;
        let len = bytes.len();
        let mut i = self.pos;
        let mut complete = true;
        loop {
            let special = Self::find_string_special_ascii(bytes, i);
            if special >= len {
                return Err(());
            }
            if special > i {
                let run = &bytes[i..special];
                if run.len() > out.remaining() {
                    complete = false;
                }
                out.push_bytes(run);
            }
            let b = bytes[special];
            if b == b'"' {
                self.pos = special + 1;
                return Ok(complete);
            }
            if out.is_full() {
                // At least one decoded byte remains (from this escape or UTF-8
                // char), so the string does not fit; finish with SIMD skip.
                self.pos = special;
                self.skip_string()?;
                return Ok(false);
            }
            let next = if b == b'\\' {
                if special + 1 >= len {
                    return Err(());
                }
                match bytes[special + 1] {
                    b'"' => {
                        out.push_bytes(b"\"");
                        special + 2
                    }
                    b'\\' => {
                        out.push_bytes(b"\\");
                        special + 2
                    }
                    b'/' => {
                        out.push_bytes(b"/");
                        special + 2
                    }
                    b'b' => {
                        out.push_bytes(b"\x08");
                        special + 2
                    }
                    b'f' => {
                        out.push_bytes(b"\x0c");
                        special + 2
                    }
                    b'n' => {
                        out.push_bytes(b"\n");
                        special + 2
                    }
                    b'r' => {
                        out.push_bytes(b"\r");
                        special + 2
                    }
                    b't' => {
                        out.push_bytes(b"\t");
                        special + 2
                    }
                    b'u' => {
                        let (ch, next) = self.decode_unicode_escape(special)?;
                        let mut enc = [0u8; 4];
                        let s = ch.encode_utf8(&mut enc);
                        if s.len() > out.remaining() {
                            complete = false;
                        }
                        out.push_bytes(s.as_bytes());
                        next
                    }
                    _ => return Err(()),
                }
            } else if b >= 0x80 {
                let n = validate_utf8_char(bytes, special)?;
                if n > out.remaining() {
                    complete = false;
                }
                out.push_bytes(&bytes[special..special + n]);
                special + n
            } else {
                return Err(());
            };
            i = next;
            if out.is_full() {
                // Peek whether the string ends immediately at `"` so `complete`
                // stays exact when decoded length == limit.
                if bytes.get(i) == Some(&b'"') {
                    self.pos = i + 1;
                    return Ok(complete);
                }
                self.pos = i;
                self.skip_string()?;
                return Ok(false);
            }
        }
    }

    fn skip_number(&mut self) -> Result<(), ()> {
        let bytes = self.bytes;
        let len = bytes.len();
        let start = self.pos;
        let mut i = start;
        if i < len && bytes[i] == b'-' {
            i += 1;
        }
        if i >= len {
            return Err(());
        }
        match bytes[i] {
            b'0' => {
                i += 1;
                if i < len && bytes[i].is_ascii_digit() {
                    return Err(());
                }
            }
            b'1'..=b'9' => {
                i += 1;
                while i < len && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            _ => return Err(()),
        }
        if i < len && bytes[i] == b'.' {
            i += 1;
            if i >= len || !bytes[i].is_ascii_digit() {
                return Err(());
            }
            while i < len && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        let mut has_exp = false;
        if i < len && matches!(bytes[i], b'e' | b'E') {
            has_exp = true;
            i += 1;
            if i < len && matches!(bytes[i], b'+' | b'-') {
                i += 1;
            }
            if i >= len || !bytes[i].is_ascii_digit() {
                return Err(());
            }
            while i < len && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        if has_exp || i - start >= 19 {
            self.saw_complex_number = true;
        }
        self.pos = i;
        Ok(())
    }

    fn skip_literal(&mut self, lit: &[u8]) -> Result<(), ()> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(())
        }
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), ()> {
        self.skip_ws();
        match self.peek().ok_or(())? {
            b'"' => {
                self.pos += 1;
                self.skip_string()
            }
            b'{' => {
                if depth >= MAX_JSON_DEPTH {
                    return Err(());
                }
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.expect_byte(b'"')?;
                    self.skip_string()?;
                    self.skip_ws();
                    self.expect_byte(b':')?;
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.peek().ok_or(())? {
                        b',' => {
                            self.pos += 1;
                            self.skip_ws();
                        }
                        b'}' => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(()),
                    }
                }
            }
            b'[' => {
                if depth >= MAX_JSON_DEPTH {
                    return Err(());
                }
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    self.skip_ws();
                    match self.peek().ok_or(())? {
                        b',' => {
                            self.pos += 1;
                            self.skip_ws();
                        }
                        b']' => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(()),
                    }
                }
            }
            b't' => self.skip_literal(b"true"),
            b'f' => self.skip_literal(b"false"),
            b'n' => self.skip_literal(b"null"),
            b'-' | b'0'..=b'9' => self.skip_number(),
            _ => Err(()),
        }
    }

    fn classify_obj_key(key: &[u8]) -> ObjFieldKey {
        match key {
            b"role" => ObjFieldKey::Role,
            b"content" => ObjFieldKey::Content,
            b"text" => ObjFieldKey::Text,
            _ => ObjFieldKey::Other,
        }
    }

    fn read_prefix_value(&mut self, out: &mut BoundedPrefix, depth: usize) -> Result<(), ()> {
        self.skip_ws();
        if out.is_full() {
            return self.skip_value(depth);
        }
        match self.peek().ok_or(())? {
            b'"' => {
                self.pos += 1;
                let _ = self.read_string_into(out)?;
                Ok(())
            }
            b'[' => {
                if depth >= MAX_JSON_DEPTH {
                    return Err(());
                }
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    if out.is_full() {
                        self.skip_value(depth + 1)?;
                    } else {
                        self.read_prefix_value(out, depth + 1)?;
                    }
                    self.skip_ws();
                    match self.peek().ok_or(())? {
                        b',' => {
                            self.pos += 1;
                            self.skip_ws();
                        }
                        b']' => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(()),
                    }
                }
            }
            b'{' => {
                if depth >= MAX_JSON_DEPTH {
                    return Err(());
                }
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                let rem = out.remaining();
                let mut role: Option<BoundedPrefix> = None;
                let mut content: Option<BoundedPrefix> = None;
                let mut text: Option<BoundedPrefix> = None;
                loop {
                    let key = self.read_key_with(Self::classify_obj_key)?;
                    self.skip_ws();
                    self.expect_byte(b':')?;
                    match key {
                        ObjFieldKey::Role => {
                            let mut buf = BoundedPrefix::new(rem);
                            self.read_prefix_value(&mut buf, depth + 1)?;
                            role = Some(buf);
                        }
                        ObjFieldKey::Content => {
                            let mut buf = BoundedPrefix::new(rem);
                            self.read_prefix_value(&mut buf, depth + 1)?;
                            content = Some(buf);
                        }
                        ObjFieldKey::Text => {
                            if content.is_some() {
                                self.skip_value(depth + 1)?;
                            } else {
                                let mut buf = BoundedPrefix::new(rem);
                                self.read_prefix_value(&mut buf, depth + 1)?;
                                text = Some(buf);
                            }
                        }
                        ObjFieldKey::Other => {
                            self.skip_value(depth + 1)?;
                        }
                    }
                    self.skip_ws();
                    match self.peek().ok_or(())? {
                        b',' => {
                            self.pos += 1;
                            self.skip_ws();
                        }
                        b'}' => {
                            self.pos += 1;
                            break;
                        }
                        _ => return Err(()),
                    }
                }
                if let Some(role) = role {
                    out.push_bytes(&role.bytes);
                }
                if let Some(content) = content {
                    out.push_bytes(&content.bytes);
                } else if let Some(text) = text {
                    out.push_bytes(&text.bytes);
                }
                Ok(())
            }
            _ => self.skip_value(depth),
        }
    }

    fn read_role_value(&mut self, limit: usize, depth: usize) -> Result<(bool, BoundedPrefix), ()> {
        self.skip_ws();
        match self.peek().ok_or(())? {
            b'"' => {
                self.pos += 1;
                // Ensure we always inspect at least 9 bytes (`"developer".len()`)
                // for exact role equality even if `limit < 9`.
                let mut probe = BoundedPrefix::new(limit.max(9));
                let complete = self.read_string_into(&mut probe)?;
                let is_system =
                    complete && matches!(probe.bytes.as_slice(), b"system" | b"developer");
                probe.bytes.truncate(limit);
                probe.limit = limit;
                Ok((is_system, probe))
            }
            b'[' | b'{' => {
                let mut prefix = BoundedPrefix::new(limit);
                self.read_prefix_value(&mut prefix, depth)?;
                Ok((false, prefix))
            }
            _ => {
                self.skip_value(depth)?;
                Ok((false, BoundedPrefix::new(0)))
            }
        }
    }

    fn read_message_elem(
        &mut self,
        sys_remaining: usize,
        depth: usize,
    ) -> Result<(bool, BoundedPrefix), ()> {
        self.skip_ws();
        match self.peek().ok_or(())? {
            b'"' => {
                self.pos += 1;
                let mut prefix = BoundedPrefix::new(AFFINITY_USER_BYTES);
                let _ = self.read_string_into(&mut prefix)?;
                Ok((false, prefix))
            }
            b'[' => {
                let mut prefix = BoundedPrefix::new(AFFINITY_USER_BYTES);
                self.read_prefix_value(&mut prefix, depth)?;
                Ok((false, prefix))
            }
            b'{' => {
                if depth >= MAX_JSON_DEPTH {
                    return Err(());
                }
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok((false, BoundedPrefix::new(AFFINITY_USER_BYTES)));
                }
                let cap = sys_remaining.max(AFFINITY_USER_BYTES);
                let mut role_is_sys = false;
                let mut role: Option<BoundedPrefix> = None;
                let mut content: Option<BoundedPrefix> = None;
                let mut text: Option<BoundedPrefix> = None;
                loop {
                    let key = self.read_key_with(Self::classify_obj_key)?;
                    self.skip_ws();
                    self.expect_byte(b':')?;
                    match key {
                        ObjFieldKey::Role => {
                            let (is_sys, prefix) = self.read_role_value(cap, depth + 1)?;
                            role_is_sys = is_sys;
                            role = Some(prefix);
                        }
                        ObjFieldKey::Content => {
                            let mut buf = BoundedPrefix::new(cap);
                            self.read_prefix_value(&mut buf, depth + 1)?;
                            content = Some(buf);
                        }
                        ObjFieldKey::Text => {
                            if content.is_some() {
                                self.skip_value(depth + 1)?;
                            } else {
                                let mut buf = BoundedPrefix::new(cap);
                                self.read_prefix_value(&mut buf, depth + 1)?;
                                text = Some(buf);
                            }
                        }
                        ObjFieldKey::Other => {
                            self.skip_value(depth + 1)?;
                        }
                    }
                    self.skip_ws();
                    match self.peek().ok_or(())? {
                        b',' => {
                            self.pos += 1;
                            self.skip_ws();
                        }
                        b'}' => {
                            self.pos += 1;
                            break;
                        }
                        _ => return Err(()),
                    }
                }
                let limit = if role_is_sys {
                    sys_remaining
                } else {
                    AFFINITY_USER_BYTES
                };
                let mut out = BoundedPrefix::new(limit);
                if let Some(role) = role {
                    out.push_bytes(&role.bytes);
                }
                if let Some(content) = content {
                    out.push_bytes(&content.bytes);
                } else if let Some(text) = text {
                    out.push_bytes(&text.bytes);
                }
                Ok((role_is_sys, out))
            }
            _ => {
                self.skip_value(depth)?;
                Ok((false, BoundedPrefix::new(0)))
            }
        }
    }

    /// Parse a JSON array of messages (opening `[` already consumed) into an
    /// incremental [`MessagePrefixCursor`].
    fn read_messages_array_into(
        &mut self,
        depth: usize,
        cursor: &mut MessagePrefixCursor,
    ) -> Result<(), ()> {
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_ws();
            let elem_start = self.pos;
            if cursor.first_user.is_none() {
                let (is_sys, prefix) = self.read_message_elem(cursor.sys.remaining(), depth + 1)?;
                if is_sys {
                    cursor.sys.push_bytes(&prefix.bytes);
                } else {
                    cursor.first_user = Some(prefix);
                }
            } else {
                self.skip_value(depth + 1)?;
            }
            let elem_end = self.pos;
            if elem_end > elem_start {
                let raw = &self.bytes[elem_start..elem_end];
                hash_bounded_raw(&mut cursor.cum_hash, raw);
                cursor.cum_bytes = cursor
                    .cum_bytes
                    .saturating_add(raw.len().min(u32::MAX as usize) as u32);
                cursor
                    .content_prefixes
                    .push(cursor.cum_hash.finish(), cursor.cum_bytes);
            }
            self.skip_ws();
            match self.peek().ok_or(())? {
                b',' => {
                    self.pos += 1;
                    self.skip_ws();
                }
                b']' => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => return Err(()),
            }
        }
    }

    /// Parse a JSON array of messages (opening `[` already consumed).
    fn read_messages_array(&mut self, depth: usize) -> Result<MessagesPrefix, ()> {
        let mut cursor = MessagePrefixCursor::default();
        self.read_messages_array_into(depth, &mut cursor)?;
        Ok(cursor.into_messages_prefix())
    }

    fn scan_continuation_messages(
        &mut self,
        base: Option<&MessagePrefixCursor>,
    ) -> Result<MessagePrefixCursor, ()> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return Err(());
        }
        self.pos += 1;
        self.skip_ws();
        let mut out: Option<MessagePrefixCursor> = None;
        if self.peek() == Some(b'}') {
            self.pos += 1;
        } else {
            loop {
                let key = self.read_key_with(Self::classify_top_key)?;
                self.skip_ws();
                self.expect_byte(b':')?;
                match key {
                    TopKey::Messages => {
                        self.skip_ws();
                        if self.peek() == Some(b'[') {
                            self.pos += 1;
                            let mut cur = base.cloned().unwrap_or_default();
                            self.read_messages_array_into(1, &mut cur)?;
                            out = Some(cur);
                        } else {
                            self.skip_value(1)?;
                            out = None;
                        }
                    }
                    _ => {
                        self.skip_value(1)?;
                    }
                }
                self.skip_ws();
                match self.peek().ok_or(())? {
                    b',' => {
                        self.pos += 1;
                        self.skip_ws();
                    }
                    b'}' => {
                        self.pos += 1;
                        break;
                    }
                    _ => return Err(()),
                }
            }
        }
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(());
        }
        Ok(out.unwrap_or_else(|| base.cloned().unwrap_or_default()))
    }

    fn read_stream_bool(&mut self, depth: usize) -> Result<Option<bool>, ()> {
        self.skip_ws();
        match self.peek().ok_or(())? {
            b't' => {
                self.skip_literal(b"true")?;
                Ok(Some(true))
            }
            b'f' => {
                self.skip_literal(b"false")?;
                Ok(Some(false))
            }
            _ => {
                self.skip_value(depth)?;
                Ok(None)
            }
        }
    }

    fn classify_top_key(key: &[u8]) -> TopKey {
        match key {
            b"stream" => TopKey::Stream,
            b"prompt_cache_key" => TopKey::PromptCacheKey,
            b"continuation_id" => TopKey::ContinuationId,
            b"cache_salt" => TopKey::CacheSalt,
            b"priority" => TopKey::Priority,
            b"service_tier" => TopKey::ServiceTier,
            b"system" => TopKey::System,
            b"instructions" => TopKey::Instructions,
            b"messages" => TopKey::Messages,
            b"input" => TopKey::Input,
            b"prompt" => TopKey::Prompt,
            _ => TopKey::Other,
        }
    }

    fn scan_root(
        &mut self,
        header_salt: Option<crate::prefix_cache::CacheSalt>,
        continuation_base: Option<(&MessagePrefixCursor, Option<crate::prefix_cache::CacheSalt>)>,
    ) -> Result<(RequestJsonSummary, Option<crate::prefix_cache::CacheSalt>), ()> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            self.skip_value(0)?;
            self.skip_ws();
            if self.pos != self.bytes.len() {
                return Err(());
            }
            return Ok((
                RequestJsonSummary {
                    stream: false,
                    affinity_hash: None,
                    content_prefixes: crate::dp_ep_router::ContentPrefixes::EMPTY,
                    has_prompt_cache_key: false,
                    has_explicit_prompt_cache_key: false,
                    continuation_id: None,
                    cache_salt: header_salt,
                    priority_tier: None,
                },
                None,
            ));
        }
        self.pos += 1;
        self.skip_ws();
        let mut stream: Option<bool> = None;
        let mut prompt_cache_key: Option<String> = None;
        let mut continuation_id: Option<String> = None;
        let mut body_cache_salt: Option<String> = None;
        let mut explicit_priority: Option<u8> = None;
        let mut service_tier_priority: Option<u8> = None;
        let mut system: Option<BoundedPrefix> = None;
        let mut instructions: Option<BoundedPrefix> = None;
        let mut sys_raw: Option<(u64, u32)> = None;
        let mut instr_raw: Option<(u64, u32)> = None;
        let mut messages: Option<MessagesPrefix> = None;
        let mut input: Option<InputField> = None;
        let mut input_raw: Option<(u64, u32)> = None;
        let mut prompt: Option<BoundedPrefix> = None;
        let mut prompt_raw: Option<(u64, u32)> = None;

        if self.peek() == Some(b'}') {
            self.pos += 1;
        } else {
            loop {
                let key = self.read_key_with(Self::classify_top_key)?;
                self.skip_ws();
                self.expect_byte(b':')?;
                match key {
                    TopKey::Stream => {
                        stream = self.read_stream_bool(1)?;
                    }
                    TopKey::PromptCacheKey => {
                        self.skip_ws();
                        if self.peek() == Some(b'"') {
                            self.pos += 1;
                            let s = self.read_full_string()?;
                            prompt_cache_key = (!s.is_empty()).then_some(s);
                        } else {
                            self.skip_value(1)?;
                            prompt_cache_key = None;
                        }
                    }
                    TopKey::ContinuationId => {
                        self.skip_ws();
                        if self.peek() == Some(b'"') {
                            self.pos += 1;
                            let s = self.read_full_string()?;
                            continuation_id = (!s.is_empty()).then_some(s);
                        } else {
                            self.skip_value(1)?;
                            continuation_id = None;
                        }
                    }
                    TopKey::CacheSalt => {
                        self.skip_ws();
                        if self.peek() == Some(b'"') {
                            self.pos += 1;
                            let s = self.read_full_string()?;
                            body_cache_salt = (!s.is_empty()).then_some(s);
                        } else {
                            self.skip_value(1)?;
                            body_cache_salt = None;
                        }
                    }
                    TopKey::Priority => {
                        self.skip_ws();
                        if self.peek() == Some(b'"') {
                            self.pos += 1;
                            let mut buf = [0u8; 16];
                            explicit_priority = self
                                .read_short_ascii_string(&mut buf)?
                                .and_then(|n| std::str::from_utf8(&buf[..n]).ok())
                                .and_then(parse_proxy_priority_str);
                        } else {
                            self.skip_value(1)?;
                            explicit_priority = None;
                        }
                    }
                    TopKey::ServiceTier => {
                        self.skip_ws();
                        if self.peek() == Some(b'"') {
                            self.pos += 1;
                            let mut buf = [0u8; 16];
                            service_tier_priority = self
                                .read_short_ascii_string(&mut buf)?
                                .and_then(|n| std::str::from_utf8(&buf[..n]).ok())
                                .and_then(parse_proxy_service_tier_str);
                        } else {
                            self.skip_value(1)?;
                            service_tier_priority = None;
                        }
                    }
                    TopKey::System => {
                        self.skip_ws();
                        let start = self.pos;
                        let mut buf = BoundedPrefix::new(AFFINITY_SYSTEM_BYTES);
                        self.read_prefix_value(&mut buf, 1)?;
                        let end = self.pos;
                        if end > start {
                            let mut h = Fnv1a64::new();
                            h.update(b"sys:");
                            hash_bounded_raw(&mut h, &self.bytes[start..end]);
                            sys_raw =
                                Some((h.finish(), (end - start).min(u32::MAX as usize) as u32));
                        }
                        system = Some(buf);
                    }
                    TopKey::Instructions => {
                        if system.is_some() {
                            self.skip_value(1)?;
                        } else {
                            self.skip_ws();
                            let start = self.pos;
                            let mut buf = BoundedPrefix::new(AFFINITY_SYSTEM_BYTES);
                            self.read_prefix_value(&mut buf, 1)?;
                            let end = self.pos;
                            if end > start {
                                let mut h = Fnv1a64::new();
                                h.update(b"sys:");
                                hash_bounded_raw(&mut h, &self.bytes[start..end]);
                                instr_raw =
                                    Some((h.finish(), (end - start).min(u32::MAX as usize) as u32));
                            }
                            instructions = Some(buf);
                        }
                    }
                    TopKey::Messages => {
                        self.skip_ws();
                        if self.peek() == Some(b'[') {
                            self.pos += 1;
                            if let Some((base_cursor, _)) = continuation_base {
                                let mut cur = base_cursor.clone();
                                self.read_messages_array_into(1, &mut cur)?;
                                messages = Some(cur.into_messages_prefix());
                            } else {
                                messages = Some(self.read_messages_array(1)?);
                            }
                        } else {
                            self.skip_value(1)?;
                            messages = None;
                        }
                    }
                    TopKey::Input => {
                        self.skip_ws();
                        let start = self.pos;
                        match self.peek().ok_or(())? {
                            b'[' => {
                                self.pos += 1;
                                input = Some(InputField::Array(self.read_messages_array(1)?));
                                input_raw = None;
                            }
                            b'"' => {
                                self.pos += 1;
                                let mut buf = BoundedPrefix::new(AFFINITY_USER_BYTES);
                                let _ = self.read_string_into(&mut buf)?;
                                let end = self.pos;
                                let mut h = Fnv1a64::new();
                                h.update(b"inp:");
                                hash_bounded_raw(&mut h, &self.bytes[start..end]);
                                input_raw =
                                    Some((h.finish(), (end - start).min(u32::MAX as usize) as u32));
                                input = Some(InputField::String(buf));
                            }
                            b'{' => {
                                let mut buf = BoundedPrefix::new(AFFINITY_USER_BYTES);
                                self.read_prefix_value(&mut buf, 1)?;
                                input = Some(InputField::Other(buf));
                                input_raw = None;
                            }
                            _ => {
                                self.skip_value(1)?;
                                input = Some(InputField::Other(BoundedPrefix::new(0)));
                                input_raw = None;
                            }
                        }
                    }
                    TopKey::Prompt => {
                        self.skip_ws();
                        let start = self.pos;
                        let mut buf = BoundedPrefix::new(AFFINITY_USER_BYTES);
                        self.read_prefix_value(&mut buf, 1)?;
                        let end = self.pos;
                        if end > start {
                            let mut h = Fnv1a64::new();
                            h.update(b"prm:");
                            hash_bounded_raw(&mut h, &self.bytes[start..end]);
                            prompt_raw =
                                Some((h.finish(), (end - start).min(u32::MAX as usize) as u32));
                        }
                        prompt = Some(buf);
                    }
                    TopKey::Other => {
                        self.skip_value(1)?;
                    }
                }
                self.skip_ws();
                match self.peek().ok_or(())? {
                    b',' => {
                        self.pos += 1;
                        self.skip_ws();
                    }
                    b'}' => {
                        self.pos += 1;
                        break;
                    }
                    _ => return Err(()),
                }
            }
        }
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(());
        }

        if messages.is_none() {
            if let Some((base_cursor, _)) = continuation_base {
                messages = Some(base_cursor.clone().into_messages_prefix());
            }
        }

        let has_explicit_prompt_cache_key = prompt_cache_key.is_some();
        // When the continuation prefix cursor is resolved, route on the true
        // expanded conversation prefixes/affinity rather than treating the
        // rotating child `continuation_id` as an explicit cache key.
        let explicit_cache_key = if continuation_base.is_some() {
            prompt_cache_key.as_deref()
        } else {
            prompt_cache_key.as_deref().or(continuation_id.as_deref())
        };
        let has_prompt_cache_key = explicit_cache_key.is_some();
        let is_responses_string =
            !has_prompt_cache_key && messages.is_none() && input_raw.is_some();
        let is_responses_array = !has_prompt_cache_key
            && messages.is_none()
            && matches!(input, Some(InputField::Array(_)));
        // Always retain progressive `content_prefixes` even when
        // `prompt_cache_key` is set so multi-subagent harnesses sharing one
        // `prompt_cache_key` can disambiguate returning continuations by
        // deepest message prefix without extra JSON scanning.
        let mut content_prefixes = if let Some(ref msgs) = messages {
            msgs.content_prefixes
        } else if let Some(InputField::Array(ref arr)) = input {
            arr.content_prefixes
        } else if let Some((h, len)) = input_raw {
            let mut cp = crate::dp_ep_router::ContentPrefixes::EMPTY;
            cp.push(h, len);
            cp
        } else if let Some((h, len)) = prompt_raw {
            let mut cp = crate::dp_ep_router::ContentPrefixes::EMPTY;
            cp.push(h, len);
            cp
        } else {
            crate::dp_ep_router::ContentPrefixes::EMPTY
        };
        let body_salt = body_cache_salt
            .as_deref()
            .and_then(crate::prefix_cache::CacheSalt::from_raw)
            .or_else(|| continuation_base.and_then(|(_, inherited)| inherited));
        let effective_salt = crate::prefix_cache::CacheSalt::combine(header_salt, body_salt);

        if !content_prefixes.is_empty() {
            if let Some((sh, sl)) = sys_raw.or(instr_raw) {
                content_prefixes.mix_system(sh, sl);
            }
            if let Some(salt) = effective_salt {
                content_prefixes.mix_salt(salt);
            }
        }

        let affinity_hash = finalize_affinity_hash(
            effective_salt,
            explicit_cache_key,
            system,
            instructions,
            messages,
            input,
            prompt,
        );
        // Bridge `/v1/responses` Turn 1 (`"input": "..."` string) to Turn 2
        // (`"input": [{"role":"user",...}, ...]`) across both `DpRankAssigner`
        // (Wide & Narrow) and `WarmSessionTracker`: `affinity_hash` already
        // hashes `effective_salt + instructions + "user" + first_input`
        // identically across both wire shapes. Domain-tag it so string Turn 1
        // seeds a single entry and array Turn 2 falls back to it only when no
        // deeper `"msgs:"` entry matches.
        if let Some(aff) = affinity_hash {
            if is_responses_string || is_responses_array {
                let mut h = Fnv1a64::new();
                h.update(b"resp-inp:");
                h.update(&aff.to_le_bytes());
                let resp_bridge = h.finish();
                if is_responses_string {
                    let bytes = content_prefixes.total_bytes().max(1);
                    let mut bridged = crate::dp_ep_router::ContentPrefixes::EMPTY;
                    bridged.push(resp_bridge, bytes);
                    content_prefixes = bridged;
                } else if !content_prefixes.is_empty() {
                    let first_bytes = content_prefixes
                        .as_slice()
                        .first()
                        .map_or(1, |&(_, b)| b.max(1));
                    content_prefixes.prepend_shallow(resp_bridge, first_bytes);
                }
            }
        }
        Ok((
            RequestJsonSummary {
                stream: stream == Some(true),
                affinity_hash,
                content_prefixes,
                has_prompt_cache_key,
                has_explicit_prompt_cache_key,
                continuation_id,
                cache_salt: effective_salt,
                priority_tier: explicit_priority.or(service_tier_priority),
            },
            body_salt,
        ))
    }

    fn scan_force_buffered(&mut self) -> ForceBufferedScan {
        enum Member {
            Kept(std::ops::Range<usize>),
            StreamFalse,
            StreamOptions,
        }
        enum BuffKey {
            Stream,
            StreamOptions,
            Other,
        }

        self.skip_ws();
        if self.peek() != Some(b'{') {
            return ForceBufferedScan::NotStreaming;
        }
        self.pos += 1;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.skip_ws();
            return ForceBufferedScan::NotStreaming;
        }

        let mut members: Vec<Member> = Vec::with_capacity(16);
        let mut stream_count = 0usize;
        let mut stream_opts_count = 0usize;
        let mut stream_opts_idx: Option<usize> = None;
        let mut stream_true = false;

        loop {
            let entry_start = self.pos;
            let Ok(key) = self.read_key_with(|k| match k {
                b"stream" => BuffKey::Stream,
                b"stream_options" => BuffKey::StreamOptions,
                _ => BuffKey::Other,
            }) else {
                return ForceBufferedScan::NotStreaming;
            };
            self.skip_ws();
            if self.expect_byte(b':').is_err() {
                return ForceBufferedScan::NotStreaming;
            }
            match key {
                BuffKey::Stream => {
                    stream_count += 1;
                    let Ok(val) = self.read_stream_bool(1) else {
                        return ForceBufferedScan::NotStreaming;
                    };
                    stream_true = val == Some(true);
                    members.push(Member::StreamFalse);
                }
                BuffKey::StreamOptions => {
                    stream_opts_count += 1;
                    if self.skip_value(1).is_err() {
                        return ForceBufferedScan::NotStreaming;
                    }
                    stream_opts_idx = Some(members.len());
                    members.push(Member::StreamOptions);
                }
                BuffKey::Other => {
                    if self.skip_value(1).is_err() {
                        return ForceBufferedScan::NotStreaming;
                    }
                    members.push(Member::Kept(entry_start..self.pos));
                }
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return ForceBufferedScan::NotStreaming,
            }
        }
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return ForceBufferedScan::NotStreaming;
        }
        if self.saw_complex_number || stream_count > 1 || stream_opts_count > 1 {
            return ForceBufferedScan::Fallback;
        }
        if !stream_true {
            return ForceBufferedScan::NotStreaming;
        }
        // Match `serde_json::Map::remove` (`IndexMap::swap_remove`) exact key
        // order so even `preserve_order` top-level key iteration is identical.
        if let Some(idx) = stream_opts_idx {
            members.swap_remove(idx);
        }

        let mut out = Vec::with_capacity(self.bytes.len() + 2);
        out.push(b'{');
        for (idx, member) in members.into_iter().enumerate() {
            if idx > 0 {
                out.push(b',');
            }
            match member {
                Member::Kept(range) => out.extend_from_slice(&self.bytes[range]),
                Member::StreamFalse => out.extend_from_slice(b"\"stream\":false"),
                Member::StreamOptions => unreachable!("stream_options was removed"),
            }
        }
        out.push(b'}');
        ForceBufferedScan::Rewritten(out)
    }
}

fn finalize_affinity_hash(
    cache_salt: Option<crate::prefix_cache::CacheSalt>,
    prompt_cache_key: Option<&str>,
    system: Option<BoundedPrefix>,
    instructions: Option<BoundedPrefix>,
    messages: Option<MessagesPrefix>,
    input: Option<InputField>,
    prompt: Option<BoundedPrefix>,
) -> Option<u64> {
    let mut hasher = Fnv1a64::new();
    if let Some(salt) = cache_salt {
        hasher.update(b"salt:");
        hasher.update(salt.as_bytes());
    }

    if let Some(cache_key) = prompt_cache_key.filter(|s| !s.is_empty()) {
        hasher.update(b"key:");
        hasher.update(cache_key.as_bytes());
        return Some(hasher.finish());
    }

    let mut sys_fed = 0usize;
    if let Some(system) = system.or(instructions) {
        let take = system.bytes.len().min(AFFINITY_SYSTEM_BYTES - sys_fed);
        hasher.update(&system.bytes[..take]);
        sys_fed += take;
    }

    let mut user_fed = 0usize;
    let (msg_arr, input_fallback) = match (messages, input) {
        (Some(messages), _) => (Some(messages), None),
        (None, Some(InputField::Array(messages))) => (Some(messages), None),
        (None, Some(InputField::String(text))) => (None, Some((text, true))),
        (None, Some(InputField::Other(other))) => (None, Some((other, false))),
        (None, None) => (None, None),
    };
    if let Some(messages) = msg_arr {
        let take_sys = messages
            .sys
            .bytes
            .len()
            .min(AFFINITY_SYSTEM_BYTES - sys_fed);
        hasher.update(&messages.sys.bytes[..take_sys]);
        sys_fed += take_sys;
        if let Some(first_user) = messages.first_user {
            // Separate domain byte before the first user turn, then stop so
            // subsequent assistant/tool turns never perturb turn-1 affinity.
            hasher.update(&[0xff]);
            let take_user = first_user.bytes.len().min(AFFINITY_USER_BYTES - user_fed);
            hasher.update(&first_user.bytes[..take_user]);
            user_fed += take_user;
        }
    } else if let Some((prompt, implicit_user_role)) =
        prompt.map(|prompt| (prompt, false)).or(input_fallback)
    {
        hasher.update(&[0xff]);
        // Responses parses string `input` as a message with role `user`. Its
        // next turn can only append history in array form, where the role
        // already consumes four bytes of this same hash budget.
        if implicit_user_role {
            let role = b"user";
            hasher.update(role);
            user_fed = role.len();
        }
        let take_user = prompt.bytes.len().min(AFFINITY_USER_BYTES - user_fed);
        hasher.update(&prompt.bytes[..take_user]);
        user_fed += take_user;
    }

    (sys_fed > 0 || user_fed > 0).then(|| hasher.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swar_find_string_special_ascii_is_exact_for_all_256_bytes_and_lanes() {
        for lane in 0..8usize {
            for b in 0u8..=255 {
                let mut buf = [b'a'; 16];
                buf[lane] = b;
                // Place a closing quote at byte 15 so printable non-special ASCII advances to 15.
                buf[15] = b'"';
                let expected = if b < 0x20 || b == b'"' || b == b'\\' || b >= 0x80 {
                    lane
                } else {
                    15
                };
                assert_eq!(
                    JsonScanner::find_string_special_ascii(&buf, 0),
                    expected,
                    "SWAR mismatch for byte 0x{b:02x} at lane {lane}"
                );
            }
        }
    }

    #[test]
    fn validate_utf8_char_matches_std_utf8_across_boundaries() {
        // Exhaustive 2-byte prefixes
        for b0 in 0x80u8..=0xFF {
            let one = [b0];
            assert!(validate_utf8_char(&one, 0).is_err());
            for b1 in [0x00u8, 0x7F, 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0, 0xFF] {
                let two = [b0, b1];
                let want2 = std::str::from_utf8(&two).is_ok();
                assert_eq!(
                    validate_utf8_char(&two, 0) == Ok(2),
                    want2,
                    "2-byte mismatch [{b0:#04x}, {b1:#04x}]"
                );
                for b2 in [0x7Fu8, 0x80, 0xBF, 0xC0] {
                    let three = [b0, b1, b2];
                    let want3 = std::str::from_utf8(&three).is_ok()
                        && std::str::from_utf8(&three).unwrap().chars().count() == 1;
                    assert_eq!(
                        validate_utf8_char(&three, 0) == Ok(3),
                        want3,
                        "3-byte mismatch [{b0:#04x}, {b1:#04x}, {b2:#04x}]"
                    );
                }
            }
        }
        // 4-byte boundary sequences (valid min/max, overlong F0 8F, >U+10FFFF F4 90, F5)
        let four_cases: &[([u8; 4], bool)] = &[
            ([0xF0, 0x8F, 0xBF, 0xBF], false),
            ([0xF0, 0x90, 0x80, 0x80], true),
            ([0xF3, 0xBF, 0xBF, 0xBF], true),
            ([0xF4, 0x8F, 0xBF, 0xBF], true),
            ([0xF4, 0x90, 0x80, 0x80], false),
            ([0xF5, 0x80, 0x80, 0x80], false),
        ];
        for &(seq, want) in four_cases {
            assert_eq!(std::str::from_utf8(&seq).is_ok(), want);
            assert_eq!(validate_utf8_char(&seq, 0) == Ok(4), want, "{seq:02x?}");
        }
    }

    #[test]
    fn avx2_and_swar_skip_string_match_across_boundaries_escapes_and_utf8() {
        let mut cases: Vec<Vec<u8>> = Vec::new();
        // Plain strings of lengths 0..=140
        for len in 0..=140usize {
            let mut s = vec![b'x'; len];
            s.push(b'"');
            s.extend_from_slice(b",\"tail\":true}");
            cases.push(s);
        }
        // Escape sequences straddling every offset 58..=68 around the 64-byte boundary
        let frags: &[&[u8]] = &[
            br#"\""#,
            br#"\\"#,
            br#"\\\""#,
            br#"\\\\"#,
            br#"\n"#,
            br#"\t"#,
            br#"\u0041"#,
            br#"\uD83D\uDE00"#,
            br#"\uD800"#,
            br#"\q"#,
            "é".as_bytes(),
            "🚀".as_bytes(),
            &[0xED, 0xA0, 0x80], // UTF-8 surrogate (invalid)
            &[0xC0, 0xAF],       // overlong (invalid)
            &[0x01],             // raw control char (invalid)
        ];
        for pad in 58..=68usize {
            for frag in frags {
                // Case 1: fragment followed by more text and closing quote
                let mut s = vec![b'a'; pad];
                s.extend_from_slice(frag);
                s.extend_from_slice(&[b'b'; 70]);
                s.push(b'"');
                s.push(b'\n'); // control byte AFTER closing quote must be ignored
                cases.push(s);

                // Case 2: fragment immediately before closing quote (and trailing newline)
                let mut s2 = vec![b'a'; pad];
                s2.extend_from_slice(frag);
                s2.push(b'"');
                s2.extend_from_slice(&[b'\n'; 70]);
                cases.push(s2);
            }
            // Truncated backslash right at EOF after `pad` bytes
            let mut trunc = vec![b'a'; pad];
            trunc.push(b'\\');
            cases.push(trunc);
        }

        for body in &cases {
            let mut swar = JsonScanner {
                bytes: body,
                pos: 0,
                saw_complex_number: false,
                #[cfg(target_arch = "x86_64")]
                has_avx2: false,
            };
            let swar_res = swar.skip_string_swar().map(|()| swar.pos);

            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                let mut avx2 = JsonScanner {
                    bytes: body,
                    pos: 0,
                    saw_complex_number: false,
                    has_avx2: true,
                };
                // SAFETY: `is_x86_feature_detected!("avx2")` checked directly above.
                let avx2_res = unsafe { avx2.skip_string_avx2() }.map(|()| avx2.pos);
                assert_eq!(
                    avx2_res,
                    swar_res,
                    "AVX2 vs SWAR mismatch on len={} body={:?}",
                    body.len(),
                    String::from_utf8_lossy(body)
                );
            }
        }
    }

    #[test]
    fn scan_request_json_rejects_rfc8259_edge_errors_and_accepts_escaped_keys() {
        let mut long_bad_utf8 = Vec::new();
        long_bad_utf8.extend_from_slice(br#"{"messages":[{"role":"user","content":""#);
        long_bad_utf8.extend_from_slice(&[b'a'; 80]);
        long_bad_utf8.extend_from_slice(&[0xFF, 0xFE]);
        long_bad_utf8.extend_from_slice(&[b'b'; 80]);
        long_bad_utf8.extend_from_slice(br#""}],"stream":true}"#);

        let invalid_cases: Vec<&[u8]> = vec![
            br#"{"stream":true,}"#,
            br#"{"messages":[{"role":"user","content":"bad\uD800lone"}],"stream":true}"#,
            br#"{"messages":[{"role":"user","content":"bad\uDC00low"}],"stream":true}"#,
            br#"{"messages":[{"role":"user","content":"bad\uD83D\u0041pair"}],"stream":true}"#,
            b"{\"messages\":[{\"role\":\"user\",\"content\":\"raw\x01ctrl\"}],\"stream\":true}",
            b"{\"messages\":[{\"role\":\"user\",\"content\":\"raw\ncrlf\"}],\"stream\":true}",
            br#"{"n":01,"stream":true}"#,
            br#"{"n":1.,"stream":true}"#,
            br#"{"n":1e,"stream":true}"#,
            br#"{"n":1e+,"stream":true}"#,
            br#"{"n":-,"stream":true}"#,
            br#"{"stream":true,"bad":"\q"}"#,
            br#"{"stream":true} extra"#,
            b"{\"k\x80\":1,\"stream\":true}",
            b"{\"prompt_cache_key\":\"bad\xC0\xAF\",\"stream\":true}",
            long_bad_utf8.as_slice(),
        ];
        for body in invalid_cases {
            let summary = scan_request_json(body);
            assert_eq!(
                summary,
                RequestJsonSummary {
                    stream: false,
                    affinity_hash: None,
                    content_prefixes: crate::dp_ep_router::ContentPrefixes::EMPTY,
                    has_prompt_cache_key: false,
                    has_explicit_prompt_cache_key: false,
                    continuation_id: None,
                    cache_salt: None,
                    priority_tier: None,
                },
                "expected invalid JSON to produce (false, None): {:?}",
                String::from_utf8_lossy(body)
            );
        }

        // Deep nesting past MAX_JSON_DEPTH must fail cleanly without stack overflow.
        let mut deep = Vec::with_capacity(600);
        deep.extend_from_slice(br#"{"stream":true,"deep":"#);
        deep.resize(deep.len() + 200, b'[');
        deep.resize(deep.len() + 200, b']');
        deep.push(b'}');
        assert_eq!(
            scan_request_json(&deep),
            RequestJsonSummary {
                stream: false,
                affinity_hash: None,
                content_prefixes: crate::dp_ep_router::ContentPrefixes::EMPTY,
                has_prompt_cache_key: false,
                has_explicit_prompt_cache_key: false,
                continuation_id: None,
                cache_salt: None,
                priority_tier: None,
            }
        );

        // Unicode-escaped keys match unescaped keys for both stream & affinity,
        // and multi-byte UTF-8 keys/values/cache keys succeed cleanly.
        let escaped = br#"{"str\u0065am":true,"prompt_\u0063ache_key":"k-1"}"#;
        let plain = br#"{"stream":true,"prompt_cache_key":"k-1"}"#;
        assert_eq!(scan_request_json(escaped), scan_request_json(plain));
        assert!(scan_request_json(escaped).stream);
        assert!(scan_request_json(escaped).affinity_hash.is_some());

        let utf8_body = format!(
            r#"{{"clé":"🚀","prompt_cache_key":"sess-é-🚀","extra":"{}🚀{}","stream":true}}"#,
            "x".repeat(62),
            "y".repeat(80)
        );
        let s_utf8 = scan_request_json(utf8_body.as_bytes());
        assert!(s_utf8.stream);
        assert!(s_utf8.affinity_hash.is_some());

        // Exact 9-byte `"developer"` role matches even when `sys_remaining < 9`,
        // while `"developer_extra"` does not.
        let dev_after_full_sys = serde_json::json!({
            "messages": [
                {"role": "system", "content": "S".repeat(300)},
                {"role": "developer", "content": "dev-ignored-past-256"},
                {"role": "user", "content": "real-user-turn"}
            ],
            "stream": true
        })
        .to_string();
        let non_dev = serde_json::json!({
            "messages": [
                {"role": "system", "content": "S".repeat(300)},
                {"role": "developer_extra", "content": "first-non-system"},
                {"role": "user", "content": "later-turn"}
            ],
            "stream": true
        })
        .to_string();
        let s_dev = scan_request_json(dev_after_full_sys.as_bytes());
        let s_non = scan_request_json(non_dev.as_bytes());
        assert!(s_dev.stream && s_non.stream);
        assert_ne!(s_dev.affinity_hash, s_non.affinity_hash);
    }

    #[test]
    fn rewrite_force_buffered_matches_serde_json_oracle_across_edge_cases() {
        let oracle = |raw: &[u8]| -> Option<Vec<u8>> {
            let mut val: serde_json::Value = serde_json::from_slice(raw).ok()?;
            let obj = val.as_object_mut()?;
            if !obj.get("stream").and_then(|v| v.as_bool()).unwrap_or(false) {
                return None;
            }
            obj.insert("stream".into(), serde_json::Value::Bool(false));
            obj.remove("stream_options");
            serde_json::to_vec(&*obj).ok()
        };

        let large_msg = "x".repeat(4096);
        let large_body = serde_json::json!({
            "model": "qwen3.8",
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": large_msg},
            ],
            "stream_options": {"include_usage": true},
            "max_tokens": 256,
            "stream": true,
            "temperature": 0.7,
        })
        .to_string();

        let cases: Vec<Vec<u8>> = vec![
            br#"{"stream":true}"#.to_vec(),
            br#"{"stream":false}"#.to_vec(),
            br#"{"stream":"true"}"#.to_vec(),
            br#"{"model":"m"}"#.to_vec(),
            br#"{}"#.to_vec(),
            br#"[1,2,3]"#.to_vec(),
            br#"{"stream":true,"stream_options":{"include_usage":true}}"#.to_vec(),
            br#"{"stream_options":{"include_usage":true},"stream":true}"#.to_vec(),
            // `stream_options` sandwiched between two kept keys (must NOT merge them across it!)
            br#"{"a":1,"stream_options":{"include_usage":true},"b":2,"stream":true,"c":3}"#
                .to_vec(),
            br#"{"a": 1, "stream": true, "stream_options": {"include_usage": true}, "b": 2}"#
                .to_vec(),
            br#"{"str\u0065am":true,"stream_\u006fptions":{"include_usage":true},"k":"v"}"#
                .to_vec(),
            // Duplicate keys and wide/exponent numbers take the Fallback path safely.
            br#"{"stream":true,"stream":false,"a":1}"#.to_vec(),
            br#"{"stream":false,"stream":true,"a":1}"#.to_vec(),
            br#"{"stream_options":{"a":1},"stream":true,"stream_options":{"b":2}}"#.to_vec(),
            br#"{"stream":true,"temp":1e-5,"n":12345678901234567890}"#.to_vec(),
            br#"{"stream":true,"overflow":1e9999}"#.to_vec(),
            // Invalid JSON / trailing garbage / invalid UTF-8
            br#"{"stream":true,"bad":[}"#.to_vec(),
            br#"{"stream":true} trailing"#.to_vec(),
            b"{\"stream\":true,\"bad\":\"\xff\"}".to_vec(),
            large_body.into_bytes(),
        ];

        for raw in &cases {
            let want = oracle(raw);
            let req = super::super::wire::Request {
                method: "POST".into(),
                path: "/api/chat".into(),
                headers: Vec::new(),
                body: raw.clone(),
                stream: true,
                body_affinity_hash: None,
                body_content_prefixes: None,
            };
            let got = super::super::wire::force_buffered(&req).unwrap();
            match want {
                None => {
                    assert_eq!(
                        got.body,
                        *raw,
                        "non-streaming/invalid body must remain verbatim: {:?}",
                        String::from_utf8_lossy(raw)
                    );
                }
                Some(want_bytes) => {
                    assert!(!got.stream);
                    let got_val: serde_json::Value = serde_json::from_slice(&got.body).unwrap();
                    let want_val: serde_json::Value = serde_json::from_slice(&want_bytes).unwrap();
                    assert_eq!(
                        got_val,
                        want_val,
                        "parsed JSON mismatch for {:?}",
                        String::from_utf8_lossy(raw)
                    );
                    // Preserve exact top-level key insertion order too.
                    let got_keys: Vec<&str> = got_val
                        .as_object()
                        .unwrap()
                        .keys()
                        .map(String::as_str)
                        .collect();
                    let want_keys: Vec<&str> = want_val
                        .as_object()
                        .unwrap()
                        .keys()
                        .map(String::as_str)
                        .collect();
                    assert_eq!(got_keys, want_keys);
                    assert!(got_val.get("stream_options").is_none());
                    assert_eq!(got_val.get("stream"), Some(&serde_json::Value::Bool(false)));
                }
            }
        }
    }

    #[test]
    fn content_prefixes_track_progressive_message_boundaries_and_anthropic_system() {
        let sys = "You are a coding assistant. ".repeat(20);
        let ex_u = "Example user prompt";
        let ex_a = "Example assistant reply";
        let repo_a = "Repository files for exercise A ".repeat(30);
        let repo_b = "Repository files for exercise B ".repeat(30);

        let a_t1 = serde_json::json!({
            "model": "dsv41",
            "messages": [
                {"role": "system", "content": sys},
                {"role": "user", "content": ex_u},
                {"role": "assistant", "content": ex_a},
                {"role": "user", "content": repo_a},
                {"role": "user", "content": "Solve exercise A"}
            ]
        })
        .to_string();
        let a_t2 = serde_json::json!({
            "model": "dsv41",
            "messages": [
                {"role": "system", "content": sys},
                {"role": "user", "content": ex_u},
                {"role": "assistant", "content": ex_a},
                {"role": "user", "content": repo_a},
                {"role": "assistant", "content": "Here is my patch for A"},
                {"role": "user", "content": "Test failure output"}
            ]
        })
        .to_string();
        let b_t1 = serde_json::json!({
            "model": "dsv41",
            "messages": [
                {"role": "system", "content": sys},
                {"role": "user", "content": ex_u},
                {"role": "assistant", "content": ex_a},
                {"role": "user", "content": repo_b},
                {"role": "user", "content": "Solve exercise B"}
            ]
        })
        .to_string();

        let sa1 = scan_request_json(a_t1.as_bytes()).content_prefixes;
        let sa2 = scan_request_json(a_t2.as_bytes()).content_prefixes;
        let sb1 = scan_request_json(b_t1.as_bytes()).content_prefixes;

        assert_eq!(sa1.len(), 5);
        assert_eq!(sa2.len(), 6);
        assert_eq!(sb1.len(), 5);
        // Shared preamble (messages 0..=2) matches across all three.
        assert_eq!(sa1.as_slice()[..3], sa2.as_slice()[..3]);
        assert_eq!(sa1.as_slice()[..3], sb1.as_slice()[..3]);
        // Exercise A's repo prefix (index 3) matches between T1 and T2, and differs from B.
        assert_eq!(sa1.as_slice()[3], sa2.as_slice()[3]);
        assert_ne!(sa1.as_slice()[3], sb1.as_slice()[3]);

        // Anthropic top-level `system` mixes into `content_prefixes` independent of key order.
        let anth1 = serde_json::json!({
            "system": "sys-alpha",
            "messages": [{"role": "user", "content": "hello"}]
        })
        .to_string();
        let anth2 = serde_json::json!({
            "messages": [{"role": "user", "content": "hello"}],
            "system": "sys-alpha"
        })
        .to_string();
        let anth_diff = serde_json::json!({
            "system": "sys-beta",
            "messages": [{"role": "user", "content": "hello"}]
        })
        .to_string();
        assert_eq!(
            scan_request_json(anth1.as_bytes()).content_prefixes,
            scan_request_json(anth2.as_bytes()).content_prefixes
        );
        assert_ne!(
            scan_request_json(anth1.as_bytes()).content_prefixes,
            scan_request_json(anth_diff.as_bytes()).content_prefixes
        );
    }

    #[test]
    fn cache_salt_isolates_routing_hashes_and_preserves_unsalted_identity() {
        // 1. Progressive `content_prefixes` + `affinity_hash` (without prompt_cache_key).
        let base_body = serde_json::json!({
            "model": "dsv41",
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": "Solve task 1."}
            ]
        })
        .to_string();
        let empty_salt_body = serde_json::json!({
            "model": "dsv41",
            "cache_salt": "",
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": "Solve task 1."}
            ]
        })
        .to_string();
        let null_salt_body = serde_json::json!({
            "model": "dsv41",
            "cache_salt": null,
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": "Solve task 1."}
            ]
        })
        .to_string();

        // Class A identity: absent, empty, and null cache_salt match unsalted scan bit-for-bit.
        let s_base = scan_request_json(base_body.as_bytes());
        let s_hdr_none = scan_request_json_with_header_salt(base_body.as_bytes(), None);
        let s_empty = scan_request_json_with_header_salt(empty_salt_body.as_bytes(), None);
        let s_null = scan_request_json_with_header_salt(null_salt_body.as_bytes(), None);
        assert!(!s_base.content_prefixes.is_empty());
        assert_eq!(s_base, s_hdr_none);
        assert_eq!(s_base, s_empty);
        assert_eq!(s_base, s_null);

        // Body-only and header-only single-source salts match identically regardless of JSON key order.
        let salt_a_first = serde_json::json!({
            "cache_salt": "tenant-a",
            "model": "dsv41",
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": "Solve task 1."}
            ]
        })
        .to_string();
        let salt_a_last = serde_json::json!({
            "model": "dsv41",
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": "Solve task 1."}
            ],
            "cache_salt": "tenant-a"
        })
        .to_string();
        let salt_b_body = serde_json::json!({
            "model": "dsv41",
            "cache_salt": "tenant-b",
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": "Solve task 1."}
            ]
        })
        .to_string();

        let s_a1 = scan_request_json(salt_a_first.as_bytes());
        let s_a2 = scan_request_json(salt_a_last.as_bytes());
        let s_a_hdr = scan_request_json_with_header_salt(
            base_body.as_bytes(),
            crate::prefix_cache::CacheSalt::from_raw("tenant-a"),
        );
        let s_b = scan_request_json(salt_b_body.as_bytes());

        assert_eq!(s_a1, s_a2);
        assert_eq!(s_a1, s_a_hdr);

        // Distinct salts diverge on both affinity_hash and every progressive content_prefix.
        assert_ne!(s_a1.affinity_hash, s_base.affinity_hash);
        assert_ne!(s_a1.affinity_hash, s_b.affinity_hash);
        assert_ne!(s_a1.content_prefixes, s_base.content_prefixes);
        assert_ne!(s_a1.content_prefixes, s_b.content_prefixes);

        // Header salt cannot be escaped by body salt.
        let hdr_outer = crate::prefix_cache::CacheSalt::from_raw("outer-tenant");
        let s_comb_a = scan_request_json_with_header_salt(salt_a_first.as_bytes(), hdr_outer);
        let s_comb_b = scan_request_json_with_header_salt(salt_b_body.as_bytes(), hdr_outer);
        assert_ne!(s_comb_a.affinity_hash, s_a1.affinity_hash);
        assert_ne!(s_comb_a.affinity_hash, s_comb_b.affinity_hash);
        assert_ne!(s_comb_a.content_prefixes, s_comb_b.content_prefixes);

        // 2. Identical explicit `prompt_cache_key` still isolates by `cache_salt`.
        let pck_u = serde_json::json!({
            "prompt_cache_key": "shared-key",
            "messages": [{"role": "user", "content": "hi"}]
        })
        .to_string();
        let pck_a = serde_json::json!({
            "prompt_cache_key": "shared-key",
            "cache_salt": "tenant-a",
            "messages": [{"role": "user", "content": "hi"}]
        })
        .to_string();
        let pck_b = serde_json::json!({
            "prompt_cache_key": "shared-key",
            "cache_salt": "tenant-b",
            "messages": [{"role": "user", "content": "hi"}]
        })
        .to_string();
        let sp_u = scan_request_json(pck_u.as_bytes());
        let sp_a = scan_request_json(pck_a.as_bytes());
        let sp_a_hdr = scan_request_json_with_header_salt(
            pck_u.as_bytes(),
            crate::prefix_cache::CacheSalt::from_raw("tenant-a"),
        );
        let sp_b = scan_request_json(pck_b.as_bytes());
        assert_eq!(sp_a.affinity_hash, sp_a_hdr.affinity_hash);
        assert_ne!(sp_u.affinity_hash, sp_a.affinity_hash);
        assert_ne!(sp_a.affinity_hash, sp_b.affinity_hash);
    }

    #[test]
    fn continuation_id_provides_explicit_dp_ep_affinity_when_prompt_cache_key_absent() {
        let turn1 = serde_json::json!({
            "continuation_id": "cont-abc123",
            "messages": [{"role": "user", "content": "delta one"}]
        })
        .to_string();
        let turn2 = serde_json::json!({
            "continuation_id": "cont-abc123",
            "messages": [{"role": "user", "content": "completely different delta two"}]
        })
        .to_string();
        let other = serde_json::json!({
            "continuation_id": "cont-xyz999",
            "messages": [{"role": "user", "content": "delta one"}]
        })
        .to_string();
        let s1 = scan_request_json(turn1.as_bytes());
        let s2 = scan_request_json(turn2.as_bytes());
        let s_other = scan_request_json(other.as_bytes());
        assert!(s1.has_prompt_cache_key);
        assert!(s1.affinity_hash.is_some());
        assert_eq!(s1.affinity_hash, s2.affinity_hash);
        assert_ne!(s1.affinity_hash, s_other.affinity_hash);
    }

    #[test]
    fn explicit_blank_priority_resolves_normal_over_service_tier() {
        let blank_over_tier = br#"{"service_tier":"priority","priority":"","messages":[{"role":"user","content":"hi"}]}"#;
        let s = scan_request_json(blank_over_tier);
        assert_eq!(s.priority_tier, Some(PROXY_PRIORITY_NORMAL));

        let null_clears_priority = br#"{"priority":"interactive","priority":null,"messages":[{"role":"user","content":"hi"}]}"#;
        assert_eq!(scan_request_json(null_clears_priority).priority_tier, None);

        let auto_clears_tier = br#"{"service_tier":"priority","service_tier":"auto","messages":[{"role":"user","content":"hi"}]}"#;
        assert_eq!(scan_request_json(auto_clears_tier).priority_tier, None);
    }
}
