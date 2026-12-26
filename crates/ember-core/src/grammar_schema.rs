//! The enforced JSON Schema subset for structured output.
//!
//! Design record: `docs/74-structured-output-serving.md`; grammar bridge:
//! [`crate::grammar`]. A request's `response_format`/`json_schema` is compiled by
//! llguidance into a token mask, and llguidance's compiler is deliberately
//! permissive: keywords it does not implement are either ignored in lenient mode
//! or reported as an opaque `Unimplemented keys: [...]` string, and a schema
//! object whose keys are *all* unknown is silently treated as `Any` (an
//! unconstrained grammar). Serving an unchecked schema therefore risks either a
//! late, non-deterministic failure or a request that merely looks constrained.
//! This module is the gate in front of the compiler: every keyword in a request
//! schema must be on the subset below, every sub-schema is shape-checked, local
//! `$ref`s must resolve, and the document is bounded in size, depth and total
//! validation work. Refusals are typed ([`SchemaRefusal`]) and carry the
//! JSON-pointer path of the offending keyword, so the serving layer can return a
//! deterministic `400` naming the keyword without touching the compiler.
//!
//! The subset is llguidance 1.9.1's implemented keyword set minus `oneOf`
//! (its default is not to coerce alternatives, so `anyOf` is the only supported
//! union), plus the annotations that are accepted and ignored by generation.
//! Everything else — including every unknown keyword — is refused.
//!
//! Choices worth naming:
//!
//! * A boolean schema is accepted. `true` is the trivially-true schema; `false`
//!   is a valid but unsatisfiable schema, and the grammar compiler reports it as
//!   unsatisfiable. That is a compiler-level answer, not a subset violation, so
//!   it is not second-guessed here.
//! * Structural failures that have no keyword of their own (the document is not
//!   an object/boolean, the depth or byte limit is exceeded) use
//!   [`DOCUMENT_KEYWORD`] (`$schema`) as the keyword label: it denotes the
//!   document rather than a constraint. Every other refusal names the keyword
//!   that caused it.
//! * `format` accepts exactly the names llguidance knows. `unknown` is
//!   llguidance's wildcard format (it generates any string), so it is accepted
//!   by name rather than widened into "any format string".
//! * `patternProperties` and `pattern` values are accepted without compiling
//!   them here; a malformed regex is the compiler's refusal, not a subset
//!   question.
//!
//! Validation is deterministic: object keys are visited in bytewise order and
//! arrays in index order, so the *first* refusal is stable for a given document.
//! A `$ref` target is validated once per `(reference, target depth)` and skipped
//! on later paths at the same depth; the memo only stores successes, so a
//! refusal still comes from the first site that reaches it.

use std::collections::HashSet;
use std::fmt;

use serde_json::Value;

mod exact_bounds;
mod simd;
pub use exact_bounds::{
    validate_raw_continuation_fork_schema_bounds, validate_raw_request_schema_bounds,
};

/// The largest canonical schema this crate will hand to the grammar compiler.
///
/// The limit is checked against [`canonical_bytes`], not raw request bytes, so a
/// document cannot pass by carrying redundant whitespace or a reordered object.
pub const MAX_SCHEMA_BYTES: usize = 256 * 1024;

/// The deepest sub-schema nesting accepted, with the root document at depth 0.
///
/// Deeper documents are refused before validation descends further, which also
/// keeps the recursive walk (and [`canonical_bytes`]) within a bounded stack.
pub const MAX_SCHEMA_DEPTH: usize = 64;

/// The most schema nodes one document may visit during validation.
///
/// `$ref` targets are memoized per `(reference, target depth)`, so this budget
/// is a defence against a document with many distinct references to the same
/// large target, not the mechanism that keeps simple fan-out linear. A
/// canonical [`MAX_SCHEMA_BYTES`] document has at most ~131k nodes; two times
/// that bound lets a maximum-size document and its memoized targets be walked
/// while refusing pathological reference sharing.
pub const MAX_SCHEMA_VALIDATIONS: usize = 2 * MAX_SCHEMA_BYTES;

/// The keyword label used for refusals about the document itself rather than a
/// constraint: non-schema roots, the nesting limit and the byte limit.
const DOCUMENT_KEYWORD: &str = "$schema";

/// One segment of the active JSON-pointer path during validation.
///
/// Kept as a borrowed stack on the happy path and formatted into an escaped
/// JSON-pointer `String` only when returning a [`SchemaRefusal`].
#[derive(Clone, Copy)]
enum PathSeg<'a> {
    Key(&'a str),
    Index(usize),
}

/// Inline capacity of [`ValidationState`]'s path stack before spilling to a
/// heap `Vec`, eliminating heap allocation for typical schema depths.
const INLINE_PATH_CAP: usize = 32;

/// Walk state shared by the recursive validator.
struct ValidationState<'a> {
    root: &'a Value,
    /// Optional raw JSON mirror of `root`, preserving original decimal tokens
    /// before binary64 deserialization rounding.
    raw_root: Option<&'a exact_bounds::RawJson<'a>>,
    /// Current JSON-pointer segments from `#`; formatted only on refusal.
    path_inline: [PathSeg<'a>; INLINE_PATH_CAP],
    path_len: usize,
    path_overflow: Vec<PathSeg<'a>>,
    /// References on the current path, used only to break cycles.
    refs: Vec<&'a str>,
    /// References already validated successfully, keyed by the target's depth
    /// so a target accepted at one depth is re-checked if reached deeper.
    validated: HashSet<(&'a str, usize)>,
    visits: usize,
    budget: usize,
    /// Exact canonical byte length accumulated during the primary document walk
    /// (`self.refs.is_empty()`), avoiding a second full DOM traversal.
    canonical_len: usize,
    /// When true, objects are walked directly in map order without copying or
    /// sorting keys; any refusal or `$ref` on an unsorted document triggers a
    /// cold deterministic sorted re-validation.
    unsorted_mode: bool,
    saw_unsorted: bool,
    saw_ref: bool,
    saw_any_bound: bool,
}

impl<'a> ValidationState<'a> {
    #[inline(always)]
    pub(super) fn push_path(&mut self, seg: PathSeg<'a>) {
        if self.path_len < INLINE_PATH_CAP {
            self.path_inline[self.path_len] = seg;
        } else {
            self.path_overflow.push(seg);
        }
        self.path_len += 1;
    }

    #[inline(always)]
    pub(super) fn pop_path(&mut self) {
        if self.path_len > INLINE_PATH_CAP {
            self.path_overflow.pop();
        }
        self.path_len -= 1;
    }

    #[cold]
    fn format_path(&self) -> String {
        if self.path_len == 0 {
            return "#".to_string();
        }
        let mut out = String::with_capacity(1 + self.path_len * 12);
        out.push('#');
        let inline_count = self.path_len.min(INLINE_PATH_CAP);
        for seg in self.path_inline[..inline_count]
            .iter()
            .chain(self.path_overflow.iter())
        {
            out.push('/');
            match *seg {
                PathSeg::Key(token) => {
                    if !token.contains('~') && !token.contains('/') {
                        out.push_str(token);
                    } else {
                        for ch in token.chars() {
                            match ch {
                                '~' => out.push_str("~0"),
                                '/' => out.push_str("~1"),
                                _ => out.push(ch),
                            }
                        }
                    }
                }
                PathSeg::Index(idx) => {
                    use std::fmt::Write as _;
                    let _ = write!(&mut out, "{idx}");
                }
            }
        }
        out
    }

    #[cold]
    fn refuse(&self, keyword: &str, reason: impl Into<String>) -> SchemaRefusal {
        SchemaRefusal::new(self.format_path(), keyword, reason)
    }
}

/// JSON Schema primitive type names accepted by `type`.
const TYPES: [&str; 7] = [
    "null", "boolean", "number", "integer", "string", "array", "object",
];

/// `format` names llguidance 1.9.1 can generate. `unknown` is its wildcard
/// (matches any string) and is accepted only when named explicitly.
const KNOWN_FORMATS: [&str; 11] = [
    "date-time",
    "time",
    "date",
    "duration",
    "email",
    "hostname",
    "ipv4",
    "ipv6",
    "uuid",
    "uri",
    "unknown",
];

/// A schema that is outside the enforced subset.
///
/// `path` is the JSON pointer of the offending keyword (for example
/// `#/properties/x/oneOf`); for document-level refusals it is the pointer of the
/// offending schema and `keyword` is [`DOCUMENT_KEYWORD`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaRefusal {
    /// JSON-pointer path of the refusal inside the request schema.
    pub path: String,
    /// The keyword that caused the refusal.
    pub keyword: String,
    /// Human-readable explanation, safe to surface to a client.
    pub reason: String,
}

impl SchemaRefusal {
    /// The stable machine-readable refusal code. It is the same for every
    /// subset violation; the `keyword` and `path` fields carry the detail.
    pub fn code(&self) -> &'static str {
        "unsupported_schema"
    }

    fn new(path: impl Into<String>, keyword: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            keyword: keyword.into(),
            reason: reason.into(),
        }
    }
}

impl fmt::Display for SchemaRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: keyword `{}` at `{}`: {}",
            self.code(),
            self.keyword,
            self.path,
            self.reason
        )
    }
}

impl std::error::Error for SchemaRefusal {}

/// Check a request schema against the enforced subset.
///
/// Returns `Ok(())` for a document llguidance 1.9.1 can compile as intended, and
/// otherwise the first [`SchemaRefusal`] in deterministic document order.
/// Boolean schemas are accepted (see the module notes on `false`).
///
/// The walk is bounded by [`MAX_SCHEMA_DEPTH`] before it recurses, so malformed
/// input cannot overflow the stack; the byte bound is enforced afterwards on the
/// canonical form.
pub fn validate(schema: &Value) -> Result<(), SchemaRefusal> {
    validate_with_budget_and_raw(schema, None, MAX_SCHEMA_VALIDATIONS).0
}

/// [`validate`] paired with the raw JSON text `schema` was parsed from,
/// preserving exact decimal numeric bound tokens before binary64 rounding.
pub fn validate_with_raw(schema: &Value, raw_json: &str) -> Result<(), SchemaRefusal> {
    if !exact_bounds::raw_schema_may_have_numeric_bound(raw_json) {
        if !exact_bounds::validate_raw_json_syntax(raw_json) {
            return Err(SchemaRefusal::new(
                "#",
                DOCUMENT_KEYWORD,
                "failed to parse raw schema JSON for exact numeric bound validation",
            ));
        }
        let (res, _, saw_any_bound) =
            validate_with_budget_and_raw_tracked(schema, None, MAX_SCHEMA_VALIDATIONS);
        if !saw_any_bound {
            return res;
        }
        // Only reachable when a caller pairs a bounded `Value` with a different
        // raw JSON text that lacks numeric bound keywords.
        return validate_with_raw_known_bounded(schema, raw_json);
    }
    if !exact_bounds::schema_has_numeric_bound(schema) {
        if !exact_bounds::validate_raw_json_syntax(raw_json) {
            return Err(SchemaRefusal::new(
                "#",
                DOCUMENT_KEYWORD,
                "failed to parse raw schema JSON for exact numeric bound validation",
            ));
        }
        return validate_with_budget_and_raw(schema, None, MAX_SCHEMA_VALIDATIONS).0;
    }
    validate_with_raw_known_bounded(schema, raw_json)
}

/// [`validate_with_raw`] entry point for callers that have already confirmed
/// `schema` contains at least one numeric bound keyword.
pub(super) fn validate_with_raw_known_bounded(
    schema: &Value,
    raw_json: &str,
) -> Result<(), SchemaRefusal> {
    let raw_root = exact_bounds::RawJson::parse(raw_json).ok_or_else(|| {
        SchemaRefusal::new(
            "#",
            DOCUMENT_KEYWORD,
            "failed to parse raw schema JSON for exact numeric bound validation",
        )
    })?;
    validate_with_budget_and_raw(schema, Some(&raw_root), MAX_SCHEMA_VALIDATIONS).0
}

/// [`validate`] with an explicit visit budget, returning the visit count too.
/// Tests use the count to prove a shared target is not walked again, and a
/// small budget exercises the refusal without a document that reaches the real
/// limit.
#[cfg(test)]
fn validate_with_budget(schema: &Value, budget: usize) -> (Result<(), SchemaRefusal>, usize) {
    validate_with_budget_and_raw(schema, None, budget)
}

fn run_validation_pass<'a>(
    schema: &'a Value,
    raw_root: Option<&'a exact_bounds::RawJson<'a>>,
    budget: usize,
    unsorted_mode: bool,
) -> (Result<(), SchemaRefusal>, ValidationState<'a>) {
    let mut state = ValidationState {
        root: schema,
        raw_root,
        path_inline: [PathSeg::Index(0); INLINE_PATH_CAP],
        path_len: 0,
        path_overflow: Vec::new(),
        refs: Vec::new(),
        validated: HashSet::new(),
        visits: 0,
        budget,
        canonical_len: 0,
        unsorted_mode,
        saw_unsorted: false,
        saw_ref: false,
        saw_any_bound: false,
    };
    let raw_node = raw_root.map(exact_bounds::RawJson::root);
    let result = validate_schema(schema, raw_node, 0, DOCUMENT_KEYWORD, &mut state);
    (result, state)
}

fn validate_with_budget_and_raw_tracked<'a>(
    schema: &'a Value,
    raw_root: Option<&'a exact_bounds::RawJson<'a>>,
    budget: usize,
) -> (Result<(), SchemaRefusal>, usize, bool) {
    let (mut result, mut state) = run_validation_pass(schema, raw_root, budget, true);
    if result.is_err() || (state.saw_ref && state.saw_unsorted) {
        let (sorted_result, sorted_state) = run_validation_pass(schema, raw_root, budget, false);
        result = sorted_result;
        state = sorted_state;
    }
    let visits = state.visits;
    let saw_any_bound = state.saw_any_bound;
    let result = result.and_then(|()| {
        #[cfg(test)]
        debug_assert_eq!(state.canonical_len, canonical_byte_len(schema));
        let size = state.canonical_len;
        if size > MAX_SCHEMA_BYTES {
            Err(SchemaRefusal::new(
                "#",
                DOCUMENT_KEYWORD,
                format!(
                    "canonical schema is {size} bytes, over MAX_SCHEMA_BYTES \
                     ({MAX_SCHEMA_BYTES})"
                ),
            ))
        } else {
            Ok(())
        }
    });
    (result, visits, saw_any_bound)
}

fn validate_with_budget_and_raw<'a>(
    schema: &'a Value,
    raw_root: Option<&'a exact_bounds::RawJson<'a>>,
    budget: usize,
) -> (Result<(), SchemaRefusal>, usize) {
    let (res, visits, _) = validate_with_budget_and_raw_tracked(schema, raw_root, budget);
    (res, visits)
}

/// The deterministic serialization hashed by [`schema_sha256`]: objects rebuilt
/// with bytewise-sorted keys, arrays in order, compact `serde_json` encoding.
///
/// Two documents that differ only in key order or in insignificant whitespace
/// have identical canonical bytes. Call [`validate`] first when the input is
/// untrusted: this function does not bound nesting depth.
pub fn canonical_bytes(schema: &Value) -> Vec<u8> {
    let mut out = Vec::with_capacity(256);
    write_canonical_value(schema, &mut out);
    out
}

/// Returns the index of the first byte in `bytes` that requires JSON string
/// escaping (`< 0x20`, `'"'`, or `'\\'`), or `None` when the entire slice can
/// be emitted verbatim inside quotes.
#[inline]
pub(super) fn first_json_escape_byte(bytes: &[u8]) -> Option<usize> {
    simd::first_json_escape_byte(bytes)
}

#[inline]
fn u64_decimal_len(u: u64) -> usize {
    if u == 0 {
        1
    } else {
        u.ilog10() as usize + 1
    }
}

#[inline]
fn json_str_len(s: &str) -> usize {
    // serde_json leaves UTF-8 intact. Only quotes, backslashes and
    // ASCII controls add bytes to the quoted string.
    const ESCAPE_EXTRA: [u8; 256] = {
        let mut extra = [0; 256];
        let mut i = 0;
        while i < extra.len() {
            extra[i] = match i as u8 {
                b'"' | b'\\' | 0x08 | 0x0c | b'\n' | b'\r' | b'\t' => 1,
                0x00..=0x1f => 5, // `\u00XX`
                _ => 0,
            };
            i += 1;
        }
        extra
    };
    let bytes = s.as_bytes();
    let Some(first) = first_json_escape_byte(bytes) else {
        return bytes.len() + 2;
    };
    let mut extra = 0usize;
    for &b in &bytes[first..] {
        extra += ESCAPE_EXTRA[b as usize] as usize;
    }
    bytes.len() + 2 + extra
}

fn canonical_value_len(value: &Value) -> usize {
    match value {
        Value::Null => 4,
        Value::Bool(true) => 4,
        Value::Bool(false) => 5,
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                u64_decimal_len(u)
            } else if let Some(i) = n.as_i64() {
                // `as_u64()` already handled `>= 0`, so `i < 0` and `unsigned_abs() >= 1`.
                2 + i.unsigned_abs().ilog10() as usize
            } else {
                struct Count(usize);
                impl std::io::Write for Count {
                    #[inline]
                    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                        self.0 += buf.len();
                        Ok(buf.len())
                    }
                    #[inline]
                    fn flush(&mut self) -> std::io::Result<()> {
                        Ok(())
                    }
                }
                let mut c = Count(0);
                serde_json::to_writer(&mut c, n).expect("number serialization never fails");
                c.0
            }
        }
        Value::String(s) => json_str_len(s),
        Value::Array(items) => {
            let mut len = 2 + items.len().saturating_sub(1);
            for item in items {
                len += canonical_value_len(item);
            }
            len
        }
        Value::Object(map) => {
            // Canonical byte length is invariant to key permutation.
            let mut len = 2 + map.len().saturating_sub(1) + map.len();
            for (k, v) in map {
                len += json_str_len(k) + canonical_value_len(v);
            }
            len
        }
    }
}

/// Exact byte length of [`canonical_bytes`] without allocating or cloning the
/// schema DOM (retained in tests to cross-check fused validation counting).
#[cfg(test)]
fn canonical_byte_len(schema: &Value) -> usize {
    canonical_value_len(schema)
}

/// Internal byte sink for [`canonical_bytes`] and [`schema_sha256`], avoiding
/// per-token `std::io::Result` overhead on infallible `Vec<u8>` and buffered
/// SHA-256 writers.
trait CanonicalSink {
    fn push_byte(&mut self, b: u8);
    fn push_bytes(&mut self, data: &[u8]);
    fn push_quoted_plain(&mut self, bytes: &[u8]) {
        self.push_byte(b'"');
        self.push_bytes(bytes);
        self.push_byte(b'"');
    }
    fn push_entry_key_plain(&mut self, with_comma: bool, bytes: &[u8]) {
        if with_comma {
            self.push_byte(b',');
        }
        self.push_quoted_plain(bytes);
        self.push_byte(b':');
    }
    fn write_serde<T: serde::Serialize + ?Sized>(&mut self, value: &T);
}

impl CanonicalSink for Vec<u8> {
    #[inline]
    fn push_byte(&mut self, b: u8) {
        self.push(b);
    }
    #[inline]
    fn push_bytes(&mut self, data: &[u8]) {
        self.extend_from_slice(data);
    }
    #[inline]
    fn push_quoted_plain(&mut self, bytes: &[u8]) {
        self.reserve(bytes.len() + 2);
        self.push(b'"');
        self.extend_from_slice(bytes);
        self.push(b'"');
    }
    #[inline]
    fn push_entry_key_plain(&mut self, with_comma: bool, bytes: &[u8]) {
        self.reserve(bytes.len() + 3 + usize::from(with_comma));
        if with_comma {
            self.push(b',');
        }
        self.push(b'"');
        self.extend_from_slice(bytes);
        self.push(b'"');
        self.push(b':');
    }
    #[inline]
    fn write_serde<T: serde::Serialize + ?Sized>(&mut self, value: &T) {
        serde_json::to_writer(&mut *self, value).expect("writing to Vec<u8> never fails");
    }
}

impl CanonicalSink for simd::FastSha256 {
    #[inline]
    fn push_byte(&mut self, b: u8) {
        simd::FastSha256::push_byte(self, b);
    }
    #[inline]
    fn push_bytes(&mut self, data: &[u8]) {
        simd::FastSha256::push_bytes(self, data);
    }
    #[inline]
    fn push_quoted_plain(&mut self, bytes: &[u8]) {
        simd::FastSha256::push_quoted_plain(self, bytes);
    }
    #[inline]
    fn push_entry_key_plain(&mut self, with_comma: bool, bytes: &[u8]) {
        simd::FastSha256::push_entry_key_plain(self, with_comma, bytes);
    }
    #[inline]
    fn write_serde<T: serde::Serialize + ?Sized>(&mut self, value: &T) {
        serde_json::to_writer(&mut *self, value).expect("sha256 writer never fails");
    }
}

/// SHA-256 of [`canonical_bytes`], streamed directly into the hasher without
/// cloning the schema DOM or allocating a serialized buffer.
pub fn schema_sha256(schema: &Value) -> [u8; 32] {
    let mut sink = simd::FastSha256::new();
    write_canonical_value(schema, &mut sink);
    sink.finalize()
}

/// Lowercase hex SHA-256 of [`canonical_bytes`].
pub fn schema_sha256_hex(schema: &Value) -> String {
    hex::encode(schema_sha256(schema))
}

#[inline]
fn write_canonical_u64(mut n: u64, negative: bool, sink: &mut impl CanonicalSink) {
    let mut buf = [0u8; 24];
    let mut idx = buf.len();
    loop {
        idx -= 1;
        buf[idx] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if negative {
        idx -= 1;
        buf[idx] = b'-';
    }
    sink.push_bytes(&buf[idx..]);
}

#[inline]
fn write_canonical_str(s: &str, sink: &mut impl CanonicalSink) {
    let bytes = s.as_bytes();
    if first_json_escape_byte(bytes).is_none() {
        sink.push_quoted_plain(bytes);
    } else {
        sink.write_serde(s);
    }
}

#[inline]
fn write_canonical_entry_key(with_comma: bool, k: &str, sink: &mut impl CanonicalSink) {
    let bytes = k.as_bytes();
    if first_json_escape_byte(bytes).is_none() {
        sink.push_entry_key_plain(with_comma, bytes);
    } else {
        if with_comma {
            sink.push_byte(b',');
        }
        sink.write_serde(k);
        sink.push_byte(b':');
    }
}

fn write_canonical_value(value: &Value, sink: &mut impl CanonicalSink) {
    match value {
        Value::Null => sink.push_bytes(b"null"),
        Value::Bool(true) => sink.push_bytes(b"true"),
        Value::Bool(false) => sink.push_bytes(b"false"),
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                write_canonical_u64(u, false, sink);
            } else if let Some(i) = n.as_i64() {
                write_canonical_u64(i.unsigned_abs(), true, sink);
            } else {
                sink.write_serde(n);
            }
        }
        Value::String(s) => write_canonical_str(s, sink),
        Value::Array(items) => {
            sink.push_byte(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    sink.push_byte(b',');
                }
                write_canonical_value(item, sink);
            }
            sink.push_byte(b']');
        }
        Value::Object(map) => {
            sink.push_byte(b'{');
            let len = map.len();
            if len == 1 {
                if let Some((k, v)) = map.iter().next() {
                    write_canonical_entry_key(false, k, sink);
                    write_canonical_value(v, sink);
                }
            } else if len == 2 {
                let mut it = map.iter();
                if let (Some((k0, v0)), Some((k1, v1))) = (it.next(), it.next()) {
                    let (a, b) = if k0.as_bytes() <= k1.as_bytes() {
                        ((k0.as_str(), v0), (k1.as_str(), v1))
                    } else {
                        ((k1.as_str(), v1), (k0.as_str(), v0))
                    };
                    write_canonical_entry_key(false, a.0, sink);
                    write_canonical_value(a.1, sink);
                    write_canonical_entry_key(true, b.0, sink);
                    write_canonical_value(b.1, sink);
                }
            } else if len == 3 {
                let mut it = map.iter();
                if let (Some((k0, v0)), Some((k1, v1)), Some((k2, v2))) =
                    (it.next(), it.next(), it.next())
                {
                    let mut e0 = (k0.as_str(), v0);
                    let mut e1 = (k1.as_str(), v1);
                    let mut e2 = (k2.as_str(), v2);
                    if e0.0.as_bytes() > e1.0.as_bytes() {
                        std::mem::swap(&mut e0, &mut e1);
                    }
                    if e1.0.as_bytes() > e2.0.as_bytes() {
                        std::mem::swap(&mut e1, &mut e2);
                    }
                    if e0.0.as_bytes() > e1.0.as_bytes() {
                        std::mem::swap(&mut e0, &mut e1);
                    }
                    write_canonical_entry_key(false, e0.0, sink);
                    write_canonical_value(e0.1, sink);
                    write_canonical_entry_key(true, e1.0, sink);
                    write_canonical_value(e1.1, sink);
                    write_canonical_entry_key(true, e2.0, sink);
                    write_canonical_value(e2.1, sink);
                }
            } else if len <= 16 {
                let mut stack = [("", &Value::Null); 16];
                let mut sorted = true;
                let mut prev: &[u8] = &[];
                for (slot, (k, v)) in stack[..len].iter_mut().zip(map.iter()) {
                    let ks = k.as_str();
                    if ks.as_bytes() < prev {
                        sorted = false;
                    }
                    prev = ks.as_bytes();
                    *slot = (ks, v);
                }
                if !sorted {
                    stack[..len].sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
                }
                for (i, &(k, v)) in stack[..len].iter().enumerate() {
                    write_canonical_entry_key(i > 0, k, sink);
                    write_canonical_value(v, sink);
                }
            } else if len > 16 {
                let mut entries: Vec<(&str, &Value)> = Vec::with_capacity(len);
                let mut sorted = true;
                let mut prev: &[u8] = &[];
                for (k, v) in map {
                    let ks = k.as_str();
                    if ks.as_bytes() < prev {
                        sorted = false;
                    }
                    prev = ks.as_bytes();
                    entries.push((ks, v));
                }
                if !sorted {
                    entries.sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
                }
                for (i, &(k, v)) in entries.iter().enumerate() {
                    write_canonical_entry_key(i > 0, k, sink);
                    write_canonical_value(v, sink);
                }
            }
            sink.push_byte(b'}');
        }
    }
}

fn validate_schema<'a>(
    schema: &'a Value,
    raw_node: Option<exact_bounds::RawNodeId>,
    depth: usize,
    introduced_by: &str,
    state: &mut ValidationState<'a>,
) -> Result<(), SchemaRefusal> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err(state.refuse(
            introduced_by,
            format!("schema nesting exceeds MAX_SCHEMA_DEPTH ({MAX_SCHEMA_DEPTH})"),
        ));
    }
    state.visits += 1;
    if state.visits > state.budget {
        return Err(SchemaRefusal::new(
            "#",
            DOCUMENT_KEYWORD,
            format!(
                "schema validation exceeded MAX_SCHEMA_VALIDATIONS ({}) visits",
                state.budget
            ),
        ));
    }
    let count = state.refs.is_empty();
    let map = match schema {
        // `true` admits anything; `false` is a valid unsatisfiable schema that
        // the compiler reports. Neither is a subset violation.
        Value::Bool(b) => {
            if count {
                state.canonical_len += if *b { 4 } else { 5 };
            }
            return Ok(());
        }
        Value::Object(map) => map,
        other => {
            return Err(state.refuse(
                introduced_by,
                format!(
                    "a schema must be an object or a boolean, found {}",
                    json_kind(other)
                ),
            ));
        }
    };

    let raw_fields = raw_node.and_then(|id| state.raw_root?.as_object(id));
    let mut bounds = exact_bounds::NodeBounds::default();
    let len = map.len();
    if count {
        state.canonical_len += 2 + len.saturating_sub(1) + len;
    }

    if state.unsorted_mode || len <= 1 {
        let mut prev: &[u8] = &[];
        for (key, value) in map {
            let k = key.as_str();
            if !state.saw_unsorted {
                if k.as_bytes() < prev {
                    state.saw_unsorted = true;
                } else {
                    prev = k.as_bytes();
                }
            }
            validate_keyword(k, value, raw_fields, depth, count, &mut bounds, state)?;
        }
    } else if len <= 16 {
        let mut stack: [(&'a str, &'a Value); 16] = [("", &Value::Null); 16];
        let mut sorted = true;
        let mut prev: &[u8] = &[];
        for (slot, (k, v)) in stack[..len].iter_mut().zip(map.iter()) {
            let ks = k.as_str();
            if ks.as_bytes() < prev {
                sorted = false;
            }
            prev = ks.as_bytes();
            *slot = (ks, v);
        }
        if !sorted {
            stack[..len].sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        }
        for &(key, value) in &stack[..len] {
            validate_keyword(key, value, raw_fields, depth, count, &mut bounds, state)?;
        }
    } else {
        let mut entries: Vec<(&'a str, &'a Value)> = Vec::with_capacity(len);
        let mut sorted = true;
        let mut prev: &[u8] = &[];
        for (k, v) in map {
            let ks = k.as_str();
            if ks.as_bytes() < prev {
                sorted = false;
            }
            prev = ks.as_bytes();
            entries.push((ks, v));
        }
        if !sorted {
            entries.sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        }
        for (key, value) in entries {
            validate_keyword(key, value, raw_fields, depth, count, &mut bounds, state)?;
        }
    }
    if bounds.has_any() {
        exact_bounds::validate_node_exact_bounds(&bounds, raw_fields, state)?;
    }
    Ok(())
}

fn validate_keyword<'a>(
    key: &'a str,
    value: &'a Value,
    raw_fields: Option<exact_bounds::RawObjectId>,
    depth: usize,
    count: bool,
    bounds: &mut exact_bounds::NodeBounds<'a>,
    state: &mut ValidationState<'a>,
) -> Result<(), SchemaRefusal> {
    // Every accepted JSON Schema keyword in this subset is pure unescaped ASCII,
    // so its canonical quoted key length is exactly `key.len() + 2`.
    if count {
        state.canonical_len += key.len() + 2;
    }
    state.push_path(PathSeg::Key(key));
    let res = match key {
        // Core.
        "type" => {
            bounds.type_val = Some(value);
            check_type(value, count, state)
        }
        "const" => {
            if count {
                state.canonical_len += canonical_value_len(value);
            }
            Ok(()) // any JSON value is a legal constant
        }
        "enum" => {
            let Some(items) = value.as_array() else {
                return Err(state.refuse(key, "must be an array of values"));
            };
            if items.is_empty() {
                return Err(state.refuse(key, "must not be empty"));
            }
            if count {
                state.canonical_len += canonical_value_len(value);
            }
            Ok(())
        }
        "anyOf" | "allOf" => {
            let subs = non_empty_schema_array(value, key, state)?;
            if count {
                state.canonical_len += 2 + subs.len().saturating_sub(1);
            }
            let raw_subs = raw_fields
                .and_then(|fields| state.raw_root?.object_get(fields, key))
                .and_then(|id| state.raw_root?.as_array(id));
            for (index, sub) in subs.iter().enumerate() {
                state.push_path(PathSeg::Index(index));
                let raw_sub = raw_subs.and_then(|items| items.get(index).copied());
                let r = validate_schema(sub, raw_sub, depth + 1, key, state);
                state.pop_path();
                r?;
            }
            Ok(())
        }
        "$ref" => check_ref(value, depth, count, state),
        "$defs" | "definitions" | "properties" | "patternProperties" => {
            let Some(entries) = value.as_object() else {
                return Err(state.refuse(key, "must be an object of schemas"));
            };
            if count {
                state.canonical_len += 2 + entries.len().saturating_sub(1) + entries.len();
            }
            let raw_entries = raw_fields
                .and_then(|fields| state.raw_root?.object_get(fields, key))
                .and_then(|id| state.raw_root?.as_object(id));
            for (name, sub) in entries {
                if count {
                    state.canonical_len += json_str_len(name);
                }
                state.push_path(PathSeg::Key(name.as_str()));
                let raw_sub =
                    raw_entries.and_then(|obj| state.raw_root?.object_get(obj, name.as_str()));
                let r = validate_schema(sub, raw_sub, depth + 1, key, state);
                state.pop_path();
                r?;
            }
            Ok(())
        }

        // Object.
        "required" => check_required(value, count, state),
        "additionalProperties" => {
            let raw_sub = raw_fields.and_then(|fields| state.raw_root?.object_get(fields, key));
            check_schema_or_bool(value, raw_sub, depth, key, count, state)
        }
        "minProperties" | "maxProperties" => check_count(value, key, count, state),

        // Array.
        "items" => {
            let raw_sub = raw_fields.and_then(|fields| state.raw_root?.object_get(fields, key));
            check_items(value, raw_sub, depth, key, count, state)
        }
        "prefixItems" => {
            let Some(items) = value.as_array() else {
                return Err(state.refuse(key, "must be an array of schemas (a tuple prefix)"));
            };
            if count {
                state.canonical_len += 2 + items.len().saturating_sub(1);
            }
            let raw_items = raw_fields
                .and_then(|fields| state.raw_root?.object_get(fields, key))
                .and_then(|id| state.raw_root?.as_array(id));
            for (index, sub) in items.iter().enumerate() {
                state.push_path(PathSeg::Index(index));
                let raw_sub = raw_items.and_then(|arr| arr.get(index).copied());
                let r = validate_schema(sub, raw_sub, depth + 1, key, state);
                state.pop_path();
                r?;
            }
            Ok(())
        }
        "additionalItems" => {
            let raw_sub = raw_fields.and_then(|fields| state.raw_root?.object_get(fields, key));
            check_schema_or_bool(value, raw_sub, depth, key, count, state)
        }
        "minItems" | "maxItems" => check_count(value, key, count, state),

        // String.
        "minLength" | "maxLength" => check_count(value, key, count, state),
        "pattern" => {
            let Some(s) = value.as_str() else {
                return Err(state.refuse(key, "must be a regular-expression string"));
            };
            if count {
                state.canonical_len += json_str_len(s);
            }
            Ok(())
        }
        "format" => check_format(value, count, state),

        // Number.
        "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" => {
            match key {
                "minimum" => bounds.minimum = Some(value),
                "maximum" => bounds.maximum = Some(value),
                "exclusiveMinimum" => bounds.exclusive_minimum = Some(value),
                _ => bounds.exclusive_maximum = Some(value),
            }
            state.saw_any_bound = true;
            if value.as_f64().filter(|x| x.is_finite()).is_none() {
                return Err(state.refuse(key, "must be a finite number"));
            }
            if count {
                state.canonical_len += canonical_value_len(value);
            }
            Ok(())
        }
        "multipleOf" => match value.as_f64() {
            Some(step) if step.is_finite() && step > 0.0 => {
                if count {
                    state.canonical_len += canonical_value_len(value);
                }
                Ok(())
            }
            _ => Err(state.refuse(key, "must be a positive, finite number")),
        },

        // Annotations: accepted and ignored by generation.
        "$schema" | "$id" | "id" | "$anchor" | "$comment" | "title" | "description" | "default"
        | "examples" | "readOnly" | "writeOnly" | "contentMediaType" | "contentEncoding" => {
            if count {
                state.canonical_len += canonical_value_len(value);
            }
            Ok(())
        }

        // Explicit refusals, with the reason the subset exists.
        "oneOf" => Err(state.refuse(
            key,
            "not supported: llguidance does not coerce oneOf alternatives; use anyOf",
        )),
        "not" => Err(state.refuse(
            key,
            "not supported: a negated schema is not part of the enforced subset",
        )),
        "if" | "then" | "else" => Err(state.refuse(
            key,
            "not supported: conditional schemas are not part of the enforced subset",
        )),
        "dependentSchemas" | "dependentRequired" => Err(state.refuse(
            key,
            "not supported: dependencies are not part of the enforced subset",
        )),
        "unevaluatedProperties" | "unevaluatedItems" => Err(state.refuse(
            key,
            "not supported: unevaluated-location keywords are not part of the enforced subset",
        )),
        "contains" | "minContains" | "maxContains" => Err(state.refuse(
            key,
            "not supported: contains bounds are not part of the enforced subset",
        )),
        "uniqueItems" => Err(state.refuse(
            key,
            "not supported: uniqueItems is not part of the enforced subset",
        )),
        "propertyNames" => Err(state.refuse(
            key,
            "not supported: propertyNames is not part of the enforced subset",
        )),
        "$dynamicRef" | "$recursiveRef" | "$recursiveAnchor" => Err(state.refuse(
            key,
            "not supported: dynamic and recursive references are not part of the enforced subset",
        )),
        "contentSchema" => Err(state.refuse(
            key,
            "not supported: contentSchema is not part of the enforced subset",
        )),

        other => Err(state.refuse(
            other,
            "unknown keyword: not part of the enforced JSON Schema subset",
        )),
    };
    state.pop_path();
    res
}

fn type_bit(name: &str) -> Option<u8> {
    match name {
        "null" => Some(1 << 0),
        "boolean" => Some(1 << 1),
        "number" => Some(1 << 2),
        "integer" => Some(1 << 3),
        "string" => Some(1 << 4),
        "array" => Some(1 << 5),
        "object" => Some(1 << 6),
        _ => None,
    }
}

fn check_type(
    value: &Value,
    count: bool,
    state: &mut ValidationState<'_>,
) -> Result<(), SchemaRefusal> {
    let mut added_len = 0usize;
    let ok = match value {
        Value::String(name) => {
            let valid = type_bit(name).is_some();
            if valid && count {
                added_len = name.len() + 2;
            }
            valid
        }
        Value::Array(items) => {
            let mut mask = 0u8;
            let mut valid = !items.is_empty();
            if count {
                added_len = 2 + items.len().saturating_sub(1);
            }
            for item in items {
                let Some(s) = item.as_str() else {
                    valid = false;
                    break;
                };
                let Some(bit) = type_bit(s) else {
                    valid = false;
                    break;
                };
                if (mask & bit) != 0 {
                    valid = false;
                    break;
                }
                mask |= bit;
                if count {
                    added_len += s.len() + 2;
                }
            }
            valid
        }
        _ => false,
    };
    if ok {
        if count {
            state.canonical_len += added_len;
        }
        Ok(())
    } else {
        Err(state.refuse(
            "type",
            format!(
                "must be one of {} as a string, or a non-empty array of unique such names",
                TYPES.join("/")
            ),
        ))
    }
}

fn check_required(
    value: &Value,
    count: bool,
    state: &mut ValidationState<'_>,
) -> Result<(), SchemaRefusal> {
    let Some(names) = value.as_array() else {
        return Err(state.refuse("required", "must be an array of strings"));
    };
    let mut added_len = if count {
        2 + names.len().saturating_sub(1)
    } else {
        0
    };
    if names.len() <= 16 {
        let mut seen = [""; 16];
        for (i, item) in names.iter().enumerate() {
            let Some(name) = item.as_str() else {
                return Err(state.refuse("required", "must contain only strings"));
            };
            if seen[..i].contains(&name) {
                return Err(state.refuse("required", "must not repeat a property name"));
            }
            seen[i] = name;
            if count {
                added_len += json_str_len(name);
            }
        }
        if count {
            state.canonical_len += added_len;
        }
        return Ok(());
    }
    let mut seen: Vec<&str> = Vec::with_capacity(names.len());
    for item in names {
        let Some(name) = item.as_str() else {
            return Err(state.refuse("required", "must contain only strings"));
        };
        if count {
            added_len += json_str_len(name);
        }
        seen.push(name);
    }
    let len = seen.len();
    seen.sort_unstable();
    seen.dedup();
    if seen.len() != len {
        return Err(state.refuse("required", "must not repeat a property name"));
    }
    if count {
        state.canonical_len += added_len;
    }
    Ok(())
}

fn check_count(
    value: &Value,
    keyword: &str,
    count: bool,
    state: &mut ValidationState<'_>,
) -> Result<(), SchemaRefusal> {
    if let Some(u) = value.as_u64() {
        if count {
            state.canonical_len += u64_decimal_len(u);
        }
        Ok(())
    } else {
        Err(state.refuse(keyword, "must be a non-negative integer"))
    }
}

fn check_format(
    value: &Value,
    count: bool,
    state: &mut ValidationState<'_>,
) -> Result<(), SchemaRefusal> {
    let Some(name) = value.as_str() else {
        return Err(state.refuse("format", "must be a string"));
    };
    if KNOWN_FORMATS.contains(&name) {
        if count {
            state.canonical_len += name.len() + 2;
        }
        Ok(())
    } else {
        Err(state.refuse(
            "format",
            format!(
                "unknown format `{name}`: the grammar compiler supports {}",
                KNOWN_FORMATS.join(", ")
            ),
        ))
    }
}

/// `additionalProperties` / `additionalItems`: a boolean or a sub-schema.
fn check_schema_or_bool<'a>(
    value: &'a Value,
    raw_node: Option<exact_bounds::RawNodeId>,
    depth: usize,
    keyword: &str,
    count: bool,
    state: &mut ValidationState<'a>,
) -> Result<(), SchemaRefusal> {
    match value {
        Value::Bool(b) => {
            if count {
                state.canonical_len += if *b { 4 } else { 5 };
            }
            Ok(())
        }
        Value::Object(_) => validate_schema(value, raw_node, depth + 1, keyword, state),
        other => Err(state.refuse(
            keyword,
            format!("must be a boolean or a schema, found {}", json_kind(other)),
        )),
    }
}

/// `items`: a single schema, a tuple array of schemas, or a boolean.
fn check_items<'a>(
    value: &'a Value,
    raw_node: Option<exact_bounds::RawNodeId>,
    depth: usize,
    keyword: &str,
    count: bool,
    state: &mut ValidationState<'a>,
) -> Result<(), SchemaRefusal> {
    match value {
        Value::Bool(_) | Value::Object(_) => {
            validate_schema(value, raw_node, depth + 1, keyword, state)
        }
        Value::Array(items) => {
            if count {
                state.canonical_len += 2 + items.len().saturating_sub(1);
            }
            let raw_items = raw_node.and_then(|id| state.raw_root?.as_array(id));
            for (index, sub) in items.iter().enumerate() {
                state.push_path(PathSeg::Index(index));
                let raw_sub = raw_items.and_then(|arr| arr.get(index).copied());
                let r = validate_schema(sub, raw_sub, depth + 1, keyword, state);
                state.pop_path();
                r?;
            }
            Ok(())
        }
        other => Err(state.refuse(
            keyword,
            format!(
                "must be a schema, a boolean, or an array of schemas, found {}",
                json_kind(other)
            ),
        )),
    }
}

fn non_empty_schema_array<'a>(
    value: &'a Value,
    keyword: &str,
    state: &ValidationState<'_>,
) -> Result<&'a Vec<Value>, SchemaRefusal> {
    let Some(items) = value.as_array() else {
        return Err(state.refuse(keyword, "must be a non-empty array of schemas"));
    };
    if items.is_empty() {
        return Err(state.refuse(keyword, "must not be empty"));
    }
    Ok(items)
}

/// `$ref` must be a local fragment that resolves inside the root document to
/// something schema-shaped. External URIs and plain-name anchors are refused
/// because neither can be compiled from the request alone.
fn check_ref<'a>(
    value: &'a Value,
    depth: usize,
    count: bool,
    state: &mut ValidationState<'a>,
) -> Result<(), SchemaRefusal> {
    state.saw_ref = true;
    let Some(reference) = value.as_str() else {
        return Err(state.refuse("$ref", "must be a string"));
    };
    if reference != "#" && !reference.starts_with("#/") {
        return Err(state.refuse(
            "$ref",
            format!(
                "`{reference}` is not a local fragment: only `#` and `#/...` are supported \
                 (external references and plain-name anchors are not)"
            ),
        ));
    }
    let fragment = &reference[1..];
    let Some(target) = resolve_pointer(state.root, fragment) else {
        return Err(state.refuse(
            "$ref",
            format!("`{reference}` does not resolve: no value at JSON pointer `{fragment}`"),
        ));
    };
    if !matches!(target, Value::Object(_) | Value::Bool(_)) {
        return Err(state.refuse(
            "$ref",
            format!(
                "`{reference}` resolves to {}, not a schema",
                json_kind(target)
            ),
        ));
    }
    if count {
        state.canonical_len += json_str_len(reference);
    }
    // Validate the target as a schema too: a pointer can land inside an
    // annotation (for example `examples`), and llguidance would otherwise see
    // keywords this gate never checked. The success cache is keyed by the
    // target's depth, because a target accepted at one depth can exceed
    // MAX_SCHEMA_DEPTH at a deeper one. A reference already on the path is a
    // legal recursive schema; the stack breaks the cycle.
    let cache_key = (reference, depth + 1);
    if state.validated.contains(&cache_key) {
        return Ok(());
    }
    if state.refs.contains(&reference) {
        return Ok(());
    }
    let raw_target = state
        .raw_root
        .and_then(|root| exact_bounds::resolve_raw_pointer(root, fragment));
    state.refs.push(reference);
    let result = validate_schema(target, raw_target, depth + 1, "$ref", state);
    state.refs.pop();
    if result.is_ok() {
        state.validated.insert(cache_key);
    }
    result
}

fn resolve_pointer<'a>(root: &'a Value, pointer: &str) -> Option<&'a Value> {
    if pointer.is_empty() {
        return Some(root);
    }
    if !pointer.starts_with('/') {
        return None;
    }
    let mut current = root;
    for token in pointer[1..].split('/') {
        if !token.contains('~') {
            current = match current {
                Value::Object(map) => map.get(token)?,
                Value::Array(items) => items.get(token.parse::<usize>().ok()?)?,
                _ => return None,
            };
        } else {
            let unescaped = token.replace("~1", "/").replace("~0", "~");
            current = match current {
                Value::Object(map) => map.get(&unescaped)?,
                Value::Array(items) => items.get(unescaped.parse::<usize>().ok()?)?,
                _ => return None,
            };
        }
    }
    Some(current)
}

/// Rebase every local `$ref` in a schema that is being embedded at `prefix`.
///
/// `prefix` is the escaped JSON-pointer fragment of the document's new root,
/// for example `#/properties/arguments`. A local ref `#` becomes `prefix` and
/// `#/x` becomes `prefix/x`; the existing fragment is concatenated, never
/// re-escaped, so `#/$defs/a~1b` stays `.../$defs/a~1b`.
///
/// The walk follows schema positions only. Values of `const`, `enum`,
/// `default` and `examples` are arbitrary JSON data and are never inspected;
/// keys of `properties`, `patternProperties`, `$defs` and `definitions` are
/// names, not keywords. Call [`validate`] first: this helper assumes the
/// document is already inside the enforced subset, so an unknown keyword is
/// treated as data.
///
/// The helper is not idempotent: rebasing the same value twice prefixes it
/// twice. It is for an embedded copy, not the original document.
pub fn rebase_local_refs(schema: &mut Value, prefix: &str) {
    debug_assert!(prefix == "#" || prefix.starts_with("#/"));
    let Value::Object(map) = schema else {
        return;
    };
    for (keyword, value) in map.iter_mut() {
        match keyword.as_str() {
            "$ref" => {
                if let Value::String(reference) = value {
                    if let Some(rebased) = prefixed_reference(reference, prefix) {
                        *reference = rebased;
                    }
                }
            }
            "anyOf" | "allOf" | "prefixItems" => {
                if let Value::Array(items) = value {
                    for item in items {
                        rebase_local_refs(item, prefix);
                    }
                }
            }
            "items" => match value {
                Value::Array(items) => {
                    for item in items {
                        rebase_local_refs(item, prefix);
                    }
                }
                other => rebase_local_refs(other, prefix),
            },
            "additionalProperties" | "additionalItems" => rebase_local_refs(value, prefix),
            "$defs" | "definitions" | "properties" | "patternProperties" => {
                if let Value::Object(entries) = value {
                    for sub in entries.values_mut() {
                        rebase_local_refs(sub, prefix);
                    }
                }
            }
            // `const`/`enum`/`default`/`examples` are data; scalar keywords
            // and annotations cannot contain a schema.
            _ => {}
        }
    }
}

/// `#` and `#/...` are rebased under `prefix`; other references are left
/// untouched (they cannot reach here after [`validate`]).
fn prefixed_reference(reference: &str, prefix: &str) -> Option<String> {
    let rest = reference.strip_prefix('#')?;
    if rest.is_empty() {
        return Some(prefix.to_owned());
    }
    if !rest.starts_with('/') {
        return None;
    }
    let mut out = String::with_capacity(prefix.len() + rest.len());
    out.push_str(prefix);
    out.push_str(rest);
    Some(out)
}

fn json_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use sha2::{Digest, Sha256};

    fn err(schema: Value) -> SchemaRefusal {
        match validate(&schema) {
            Ok(()) => panic!("schema unexpectedly accepted: {schema}"),
            Err(refusal) => refusal,
        }
    }

    #[test]
    fn accepts_every_allowed_keyword_and_annotation() {
        let schema = json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": "https://example.test/schemas/all.json",
            "id": "legacy-id",
            "$anchor": "root",
            "$comment": "every annotation and allowed keyword",
            "title": "All allowed keywords",
            "description": "annotations are accepted and ignored",
            "default": null,
            "examples": [{"name": "a"}],
            "readOnly": false,
            "writeOnly": false,
            "contentMediaType": "application/json",
            "contentEncoding": "identity",
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "pattern": "^[a-z]+$",
                    "format": "hostname"
                },
                "when": {"type": "string", "format": "date-time"},
                "kind": {"type": "string", "format": "unknown"},
                "score": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 100,
                    "exclusiveMinimum": -1,
                    "exclusiveMaximum": 101,
                    "multipleOf": 0.5
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "prefixItems": [{"type": "string"}, {"type": "integer"}],
                    "additionalItems": false,
                    "minItems": 0,
                    "maxItems": 16
                },
                "meta": {
                    "type": "object",
                    "properties": {"k": {"type": "boolean"}},
                    "patternProperties": {"^x-": {"type": "string"}},
                    "additionalProperties": false,
                    "required": ["k"],
                    "minProperties": 0,
                    "maxProperties": 8
                },
                "choice": {
                    "anyOf": [
                        {"type": "null"},
                        {"enum": ["a", "b"]},
                        {"const": "c"}
                    ]
                },
                "both": {"allOf": [{"type": "object"}, {"required": []}]},
                "node": {"$ref": "#/$defs/node"},
                "maybe": {"type": ["string", "null"]}
            },
            "required": ["name"],
            "additionalProperties": {"$ref": "#/$defs/tail"},
            "definitions": {"legacy": {"type": "boolean"}},
            "$defs": {
                "tail": {"type": "object", "properties": {"n": {"$ref": "#/$defs/leaf"}}},
                "leaf": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "node": {"items": [{"type": "string"}], "additionalItems": true}
            }
        });
        validate(&schema).expect("the full allowed subset must validate");
    }

    #[test]
    fn accepts_boolean_schemas_and_rejects_non_schema_roots() {
        validate(&json!(true)).expect("true is the trivially-true schema");
        // `false` is unsatisfiable, not malformed: the compiler reports it.
        validate(&json!(false)).expect("false is a valid unsatisfiable schema");
        validate(&json!({"properties": {"x": false}})).expect("false sub-schemas are valid");

        for bad in [
            json!(5),
            json!("object"),
            json!(null),
            json!([{"type": "string"}]),
        ] {
            let refusal = err(bad.clone());
            assert_eq!(refusal.keyword, DOCUMENT_KEYWORD);
            assert_eq!(refusal.path, "#");
            assert!(refusal.reason.contains("object or a boolean"), "{refusal}");
        }
    }

    #[test]
    fn refuses_each_explicitly_unsupported_keyword_with_its_path() {
        let cases: [&str; 18] = [
            "oneOf",
            "not",
            "if",
            "then",
            "else",
            "dependentSchemas",
            "dependentRequired",
            "unevaluatedProperties",
            "unevaluatedItems",
            "contains",
            "minContains",
            "maxContains",
            "uniqueItems",
            "propertyNames",
            "$dynamicRef",
            "$recursiveRef",
            "$recursiveAnchor",
            "contentSchema",
        ];
        for keyword in cases {
            let schema = json!({
                "type": "object",
                "properties": {"x": {keyword: true}}
            });
            let refusal = err(schema);
            assert_eq!(refusal.keyword, keyword, "keyword for {keyword}");
            assert_eq!(
                refusal.path,
                format!("#/properties/x/{keyword}"),
                "path for {keyword}"
            );
            assert!(!refusal.reason.is_empty(), "reason for {keyword}");
        }
    }

    #[test]
    fn refuses_unknown_keywords_including_unknown_only_schemas() {
        let refusal = err(json!({"definitelyNotAKeyword": true}));
        assert_eq!(refusal.keyword, "definitelyNotAKeyword");
        assert_eq!(refusal.path, "#/definitelyNotAKeyword");
        assert!(refusal.reason.contains("unknown keyword"));

        // The llguidance silent-Any trap: every key unknown, so the compiler
        // would treat the schema as unconstrained. It must be refused here.
        let refusal = err(json!({"alpha": 1, "beta": 2}));
        assert_eq!(refusal.keyword, "alpha", "bytewise-first key wins");
        assert_eq!(refusal.path, "#/alpha");

        let refusal = err(json!({"$defs": {"ok": {"type": "string"}}, "zzz": {}}));
        assert_eq!(refusal.keyword, "zzz");
    }

    #[test]
    fn refuses_malformed_keyword_shapes() {
        let cases = [
            (json!({"type": ["string", "string"]}), "type", "#/type"),
            (json!({"type": []}), "type", "#/type"),
            (json!({"type": "int"}), "type", "#/type"),
            (json!({"type": 3}), "type", "#/type"),
            (json!({"enum": []}), "enum", "#/enum"),
            (json!({"enum": "a"}), "enum", "#/enum"),
            (json!({"required": ["a", 1]}), "required", "#/required"),
            (json!({"required": ["a", "a"]}), "required", "#/required"),
            (json!({"required": "a"}), "required", "#/required"),
            (
                json!({"properties": {"x": 7}}),
                "properties",
                "#/properties/x",
            ),
            (json!({"properties": []}), "properties", "#/properties"),
            (
                json!({"patternProperties": {"^a$": 7}}),
                "patternProperties",
                "#/patternProperties/^a$",
            ),
            (
                json!({"additionalProperties": "no"}),
                "additionalProperties",
                "#/additionalProperties",
            ),
            (
                json!({"additionalItems": []}),
                "additionalItems",
                "#/additionalItems",
            ),
            (json!({"items": "no"}), "items", "#/items"),
            (
                json!({"items": [{"type": "string"}, 4]}),
                "items",
                "#/items/1",
            ),
            (
                json!({"prefixItems": {"type": "string"}}),
                "prefixItems",
                "#/prefixItems",
            ),
            (
                json!({"prefixItems": [false, "no"]}),
                "prefixItems",
                "#/prefixItems/1",
            ),
            (json!({"anyOf": []}), "anyOf", "#/anyOf"),
            (json!({"allOf": {}}), "allOf", "#/allOf"),
            (
                json!({"anyOf": [{"type": "string"}, {"oneOf": []}]}),
                "oneOf",
                "#/anyOf/1/oneOf",
            ),
            (json!({"minLength": -1}), "minLength", "#/minLength"),
            (json!({"maxItems": 1.5}), "maxItems", "#/maxItems"),
            (
                json!({"minProperties": "1"}),
                "minProperties",
                "#/minProperties",
            ),
            (json!({"multipleOf": 0}), "multipleOf", "#/multipleOf"),
            (json!({"multipleOf": -2}), "multipleOf", "#/multipleOf"),
            (json!({"minimum": "0"}), "minimum", "#/minimum"),
            (json!({"pattern": 5}), "pattern", "#/pattern"),
            (json!({"format": "json-pointer"}), "format", "#/format"),
            (json!({"format": 5}), "format", "#/format"),
            (json!({"$defs": []}), "$defs", "#/$defs"),
            (
                json!({"$defs": {"bad": {"oneOf": []}}}),
                "oneOf",
                "#/$defs/bad/oneOf",
            ),
        ];
        for (schema, keyword, path) in cases {
            let refusal = err(schema.clone());
            assert_eq!(refusal.keyword, keyword, "keyword for {schema}");
            assert_eq!(refusal.path, path, "path for {schema}");
        }
    }

    #[test]
    fn refusal_pointer_locates_the_keyword_in_the_submitted_schema() {
        for name in ["x", "café", "a/b~c", "café/menu~draft", "工具~/𐍈"] {
            let schema = json!({"properties": {(name): {"oneOf": [true, false]}}});
            let refusal = validate(&schema).unwrap_err();
            assert_eq!(refusal.keyword, "oneOf");
            let pointer = refusal.path.strip_prefix('#').unwrap();
            assert_eq!(
                schema.pointer(pointer),
                Some(&schema["properties"][name]["oneOf"]),
                "reported path {} for property {name}",
                refusal.path
            );
        }
    }

    #[test]
    fn accepts_local_refs_and_validates_definitions() {
        let schema = json!({
            "$ref": "#",
            "$defs": {
                "leaf": {"type": "string"},
                "a/b": {"type": "integer"}
            },
            "properties": {
                "one": {"$ref": "#/$defs/leaf"},
                "escaped": {"$ref": "#/$defs/a~1b"},
                "self": {"$ref": "#"}
            }
        });
        validate(&schema).expect("root and escaped local references resolve");

        let refusal = err(json!({"$ref": "#/$defs/nope", "$defs": {"leaf": {}}}));
        assert_eq!(refusal.keyword, "$ref");
        assert_eq!(refusal.path, "#/$ref");
        assert!(refusal.reason.contains("does not resolve"), "{refusal}");

        let refusal = err(json!({
            "properties": {"x": {"$ref": "https://example.test/other.json#/x"}}
        }));
        assert_eq!(refusal.keyword, "$ref");
        assert_eq!(refusal.path, "#/properties/x/$ref");

        let refusal = err(json!({"$ref": "#anchor"}));
        assert_eq!(refusal.keyword, "$ref");
        assert!(refusal.reason.contains("not a local fragment"), "{refusal}");

        let refusal = err(json!({"$ref": 7}));
        assert_eq!(refusal.keyword, "$ref");
        assert!(refusal.reason.contains("string"), "{refusal}");

        let refusal = err(json!({"$ref": "#/title", "title": "not a schema"}));
        assert_eq!(refusal.keyword, "$ref");
        assert!(refusal.reason.contains("not a schema"), "{refusal}");

        // A reference that lands inside an annotation is still a schema: the
        // target is validated, so an unsupported keyword cannot hide there.
        let refusal = err(json!({
            "$ref": "#/examples/0",
            "examples": [{"type": "object", "oneOf": [{"type": "string"}]}]
        }));
        assert_eq!(refusal.keyword, "oneOf");
        assert!(
            refusal.path.contains("$ref"),
            "the refusal is under the reference path: {refusal}"
        );
    }

    fn fanout_schema(depth: usize, leaf: Value) -> Value {
        let mut defs = serde_json::Map::new();
        for index in 0..depth {
            let next = format!("#/$defs/d{}", index + 1);
            defs.insert(
                format!("d{index}"),
                json!({"anyOf": [{"$ref": next.clone()}, {"$ref": next}]}),
            );
        }
        defs.insert(format!("d{depth}"), leaf);
        json!({
            "anyOf": [{"$ref": "#/$defs/d0"}, {"$ref": "#/$defs/d0"}],
            "$defs": defs,
        })
    }

    #[test]
    fn ref_fanout_is_memoized_across_paths() {
        // Without memoization this is 2^20 validations of the same leaf
        // (the reviewer measured ~33 s debug). The work counter makes the
        // regression a cheap deterministic failure instead of a timeout.
        let schema = fanout_schema(20, json!({"type": "string"}));
        let (result, visits) = validate_with_budget(&schema, MAX_SCHEMA_VALIDATIONS);
        result.expect("the fan-out schema is valid");
        assert!(
            visits < 16_384,
            "shared refs were revalidated: {visits} visits"
        );
    }

    #[test]
    fn ref_fanout_still_finds_a_refusal_in_the_target() {
        let schema = fanout_schema(20, json!({"oneOf": [{"type": "string"}]}));
        let refusal = err(schema);
        assert_eq!(refusal.keyword, "oneOf");
    }

    #[test]
    fn ref_memoization_is_depth_aware() {
        // `$defs/t` is reached first at depth 2 (accepted) and later under 61
        // nested `properties` wrappers at depth 63. A cache keyed only by the
        // reference string would reuse the shallow success and accept a target
        // that overruns MAX_SCHEMA_DEPTH here.
        let target = json!({"properties": {"x": {"properties": {"y": {"type": "string"}}}}});
        let mut deep = json!({"$ref": "#/$defs/t"});
        for _ in 0..61 {
            deep = json!({"properties": {"x": deep}});
        }
        let schema = json!({
            "allOf": [{"$ref": "#/$defs/t"}, deep],
            "$defs": {"t": target},
        });
        let refusal = err(schema);
        assert_eq!(refusal.keyword, "properties");
        assert!(refusal.reason.contains("MAX_SCHEMA_DEPTH"), "{refusal}");
    }

    #[test]
    fn validation_budget_refuses_before_exhaustion() {
        let schema = json!({"anyOf": [{"type": "string"}, {"type": "integer"}]});
        let (result, visits) = validate_with_budget(&schema, 2);
        let refusal = result.expect_err("three nodes exceed a two-visit budget");
        assert_eq!(refusal.keyword, DOCUMENT_KEYWORD);
        assert_eq!(refusal.path, "#");
        assert!(
            refusal.reason.contains("MAX_SCHEMA_VALIDATIONS"),
            "{refusal}"
        );
        assert_eq!(
            visits, 3,
            "the walk stops at the first visit over the limit"
        );
    }

    #[test]
    fn ref_memoization_keeps_the_first_refusal_path() {
        // The target lives under `examples`, so only references reach it.
        // `properties` is walked in bytewise order; `a` is the first site and
        // the refusal must name a's path, not b's and not a cached path.
        let schema = json!({
            "examples": [{"oneOf": [{"type": "string"}]}],
            "properties": {
                "a": {"$ref": "#/examples/0"},
                "b": {"$ref": "#/examples/0"}
            }
        });
        let refusal = err(schema);
        assert_eq!(refusal.keyword, "oneOf");
        assert_eq!(refusal.path, "#/properties/a/$ref/oneOf");
    }

    #[test]
    fn a_recursive_ref_graph_stays_bounded_and_legal() {
        let schema = json!({
            "anyOf": [{"$ref": "#/$defs/a"}, {"$ref": "#/$defs/a"}],
            "$defs": {
                "a": {"anyOf": [{"$ref": "#/$defs/b"}, {"$ref": "#/$defs/b"}]},
                "b": {"anyOf": [{"$ref": "#/$defs/a"}, {"type": "string"}]}
            }
        });
        let (result, visits) = validate_with_budget(&schema, MAX_SCHEMA_VALIDATIONS);
        result.expect("cycles are legal");
        assert!(
            visits < 16_384,
            "a ref cycle re-walked without bound: {visits}"
        );
    }

    #[test]
    fn rebase_local_refs_prefixes_schema_refs_and_skips_data() {
        let fixture = json!({
            "type": "object",
            "properties": {
                "a": {"$ref": "#/$defs/leaf"},
                "escaped": {"$ref": "#/$defs/a~1b"},
                "self": {"$ref": "#"},
                "$ref": {"$ref": "#/$defs/leaf"}, // property name, not a keyword
            },
            "patternProperties": {"^p": {"$ref": "#/$defs/leaf"}},
            "definitions": {"d": {"$ref": "#/$defs/leaf"}},
            "$defs": {
                "leaf": {"type": "string"},
                "a/b": {"type": "integer"},
                "$ref": {"type": "boolean"}, // definition name, not a keyword
            },
            "additionalProperties": {"$ref": "#/$defs/leaf"},
            "items": [{"$ref": "#/$defs/leaf"}],
            "prefixItems": [{"$ref": "#/$defs/leaf"}],
            "additionalItems": {"$ref": "#/$defs/leaf"},
            "anyOf": [{"$ref": "#/$defs/leaf"}],
            "allOf": [{"$ref": "#/$defs/leaf"}],
            "const": {"$ref": "#/$defs/leaf"},
            "enum": [{"$ref": "#/$defs/leaf"}],
            "default": {"$ref": "#/$defs/leaf"},
            "examples": [{"$ref": "#/$defs/leaf"}],
        });
        validate(&fixture).expect("fixture is inside the enforced subset");

        let mut wrapper = json!({"anyOf": [{"properties": {"arguments": fixture}}]});
        let prefix = "#/anyOf/0/properties/arguments";
        let embedded = &mut wrapper["anyOf"][0]["properties"]["arguments"];
        rebase_local_refs(embedded, prefix);

        let leaf = json!(format!("{prefix}/$defs/leaf"));
        assert_eq!(embedded["properties"]["a"]["$ref"], leaf);
        assert_eq!(
            embedded["properties"]["escaped"]["$ref"],
            json!(format!("{prefix}/$defs/a~1b"))
        );
        assert_eq!(embedded["properties"]["self"]["$ref"], json!(prefix));
        assert_eq!(embedded["properties"]["$ref"]["$ref"], leaf);
        assert_eq!(embedded["patternProperties"]["^p"]["$ref"], leaf);
        assert_eq!(embedded["definitions"]["d"]["$ref"], leaf);
        assert_eq!(embedded["additionalProperties"]["$ref"], leaf);
        assert_eq!(embedded["items"][0]["$ref"], leaf);
        assert_eq!(embedded["prefixItems"][0]["$ref"], leaf);
        assert_eq!(embedded["additionalItems"]["$ref"], leaf);
        assert_eq!(embedded["anyOf"][0]["$ref"], leaf);
        assert_eq!(embedded["allOf"][0]["$ref"], leaf);

        // Data positions are untouched, including a literal `$ref` key.
        assert_eq!(embedded["const"], json!({"$ref": "#/$defs/leaf"}));
        assert_eq!(embedded["enum"], json!([{"$ref": "#/$defs/leaf"}]));
        assert_eq!(embedded["default"], json!({"$ref": "#/$defs/leaf"}));
        assert_eq!(embedded["examples"], json!([{"$ref": "#/$defs/leaf"}]));
        assert_eq!(embedded["$defs"]["$ref"], json!({"type": "boolean"}));

        // The relocated document still validates in place.
        validate(&wrapper).expect("every rebased local ref resolves in the wrapper");
    }

    #[test]
    fn canonical_hash_is_key_order_and_whitespace_independent() {
        let compact: Value = serde_json::from_str(
            r#"{"type":"object","properties":{"b":{"type":"string"},"a":{"type":"integer"}}}"#,
        )
        .unwrap();
        let reordered: Value = serde_json::from_str(
            "{\n  \"properties\" : {\n    \"a\" : {\"type\" : \"integer\"},\n    \"b\" : {\"type\":\"string\"}\n  },\n  \"type\": \"object\"\n}",
        )
        .unwrap();
        assert_eq!(canonical_bytes(&compact), canonical_bytes(&reordered));
        assert_eq!(schema_sha256(&compact), schema_sha256(&reordered));
        assert_eq!(schema_sha256_hex(&compact), schema_sha256_hex(&reordered));

        assert_eq!(
            canonical_bytes(&json!({"b": 1, "a": [2, {"d": 3, "c": 4}]})),
            br#"{"a":[2,{"c":4,"d":3}],"b":1}"#.to_vec()
        );

        let changed: Value = serde_json::from_str(
            r#"{"type":"array","properties":{"b":{"type":"string"},"a":{"type":"integer"}}}"#,
        )
        .unwrap();
        assert_ne!(schema_sha256(&compact), schema_sha256(&changed));

        let hex = schema_sha256_hex(&compact);
        assert_eq!(hex.len(), 64);
        assert!(hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
        assert_eq!(hex, hex.to_ascii_lowercase());
    }

    #[test]
    fn depth_limit_triggers_without_stack_overflow() {
        // Exactly at the limit: the leaf sits at depth MAX_SCHEMA_DEPTH.
        let mut at_limit = json!({"type": "string"});
        for _ in 0..MAX_SCHEMA_DEPTH {
            at_limit = json!({"properties": {"x": at_limit}});
        }
        validate(&at_limit).expect("a schema at exactly MAX_SCHEMA_DEPTH is accepted");

        // One level deeper is refused, and far deeper input must not recurse.
        let mut too_deep = json!({"type": "string"});
        for _ in 0..MAX_SCHEMA_DEPTH + 1 {
            too_deep = json!({"properties": {"x": too_deep}});
        }
        let refusal = err(too_deep);
        assert_eq!(refusal.keyword, "properties");
        assert!(refusal.reason.contains("MAX_SCHEMA_DEPTH"), "{refusal}");

        let mut very_deep = json!({"type": "string"});
        for _ in 0..(MAX_SCHEMA_DEPTH * 4) {
            very_deep = json!({"properties": {"x": very_deep}});
        }
        let refusal = err(very_deep);
        assert!(refusal.reason.contains("MAX_SCHEMA_DEPTH"), "{refusal}");
    }

    #[test]
    fn byte_limit_is_checked_against_canonical_bytes() {
        let oversized = "x".repeat(MAX_SCHEMA_BYTES + 1);
        let refusal = err(json!({"enum": [oversized]}));
        assert_eq!(refusal.keyword, DOCUMENT_KEYWORD);
        assert_eq!(refusal.path, "#");
        assert!(refusal.reason.contains("MAX_SCHEMA_BYTES"), "{refusal}");

        let fine = "x".repeat(1024);
        validate(&json!({"enum": [fine]})).expect("a small schema is accepted");
    }

    #[test]
    fn escaped_keys_and_values_at_canonical_byte_limit() {
        let mut text: String = (0..=0x7f).map(char::from).collect();
        text.push_str("\u{80}\u{800}\u{10000}");
        let mut schema = json!({"default": {(&text): &text}, "description": ""});
        let padding = MAX_SCHEMA_BYTES - serde_json::to_vec(&schema).unwrap().len();
        schema["description"] = Value::String("x".repeat(padding));
        assert_eq!(serde_json::to_vec(&schema).unwrap().len(), MAX_SCHEMA_BYTES);
        validate(&schema).unwrap();

        schema["description"] = Value::String("x".repeat(padding + 1));
        let refusal = err(schema);
        assert_eq!(refusal.path, "#");
        assert_eq!(refusal.keyword, DOCUMENT_KEYWORD);
        assert_eq!(
            refusal.reason,
            format!(
                "canonical schema is {} bytes, over MAX_SCHEMA_BYTES ({MAX_SCHEMA_BYTES})",
                MAX_SCHEMA_BYTES + 1
            )
        );
    }

    #[test]
    fn refusal_carries_the_stable_code_and_error_surface() {
        let refusal = err(json!({"oneOf": [{"type": "string"}]}));
        assert_eq!(refusal.code(), "unsupported_schema");
        let display = refusal.to_string();
        assert!(display.starts_with("unsupported_schema:"), "{display}");
        assert!(display.contains("oneOf"), "{display}");
        assert!(display.contains("#/oneOf"), "{display}");

        let as_error: &dyn std::error::Error = &refusal;
        assert!(as_error.to_string().contains("oneOf"));
    }

    #[test]
    fn first_refusal_is_deterministic_in_document_order() {
        let refusal = err(json!({"zzz": 1, "minLength": -1}));
        assert_eq!(refusal.keyword, "minLength");

        let refusal = err(json!({"b": 1, "a": 2}));
        assert_eq!(refusal.keyword, "a");

        let first = err(json!({"oneOf": [], "not": {}}));
        let second = err(json!({"oneOf": [], "not": {}}));
        assert_eq!(first, second);
        assert_eq!(first.keyword, "not", "`not` sorts before `oneOf`");
    }

    #[test]
    fn streaming_canonical_and_sha256_match_reference_dom_across_escapes_and_ordering() {
        fn ref_canonical(value: &Value) -> Value {
            match value {
                Value::Object(map) => {
                    let mut keys: Vec<&String> = map.keys().collect();
                    keys.sort_unstable_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
                    let mut out = serde_json::Map::new();
                    for key in keys {
                        out.insert(key.clone(), ref_canonical(&map[key]));
                    }
                    Value::Object(out)
                }
                Value::Array(items) => Value::Array(items.iter().map(ref_canonical).collect()),
                other => other.clone(),
            }
        }

        // Exercise >16 keys (heap sort path), <=16 unsorted keys (stack sort),
        // already-sorted keys, control chars 0x00..=0x1f, quotes, backslashes,
        // Unicode, ints, floats, booleans, null, and escaped JSON-pointer refs.
        let mut big_props = serde_json::Map::new();
        for i in (0..20).rev() {
            big_props.insert(format!("prop_{i:02}"), json!({"type": "string"}));
        }
        let all_ctrl: String = (0u8..=0x25).map(char::from).collect();
        let schema = json!({
            "type": "object",
            "title": format!("quote\"slash\\ctrl{all_ctrl}日本語"),
            "$defs": {
                "a/b~c": {
                    "type": ["string", "null"],
                    "default": [1, -42, 3.5, true, false, null, {"z": "\u{0000}\u{0008}\u{000c}\n\r\t", "a": "ok"}]
                }
            },
            "properties": big_props,
            "additionalProperties": {"$ref": "#/$defs/a~1b~0c"},
            "required": ["prop_00", "prop_01", "prop_02"]
        });

        validate(&schema).expect("complex escaped schema is valid");
        let expected = serde_json::to_vec(&ref_canonical(&schema)).unwrap();
        let got = canonical_bytes(&schema);
        assert_eq!(got, expected);
        assert_eq!(canonical_byte_len(&schema), expected.len());
        assert_eq!(schema_sha256(&schema)[..], Sha256::digest(&expected)[..]);

        // Verify lazy path formatting escapes `~` and `/` identically on refusal,
        // including multi-byte UTF-8 keys mixed with JSON Pointer escapes.
        let bad = json!({
            "type": "object",
            "properties": {
                "x~y/z": {
                    "anyOf": [
                        {"type": "string"},
                        {"oneOf": [{"type": "integer"}]}
                    ]
                }
            }
        });
        let refusal = err(bad);
        assert_eq!(refusal.path, "#/properties/x~0y~1z/anyOf/1/oneOf");
        assert_eq!(refusal.keyword, "oneOf");

        let utf8_bad = json!({
            "type": "object",
            "properties": {
                "café/menu~draft": {
                    "oneOf": [{"type": "string"}]
                }
            }
        });
        let utf8_refusal = err(utf8_bad);
        assert_eq!(utf8_refusal.path, "#/properties/café~1menu~0draft/oneOf");
        assert_eq!(utf8_refusal.keyword, "oneOf");
    }

    #[test]
    fn exact_decimal_integer_bounds_reject_f64_rounding_and_i64_min() {
        // Exact representable boundaries are accepted, including agreed-empty
        // integer branches inside satisfiable type unions or anyOf.
        for ok in [
            r#"{"type":"integer","minimum":-9007199254740992,"maximum":9007199254740992}"#,
            r#"{"type":"integer","minimum":9007199254740992,"maximum":9007199254740992}"#,
            r#"{"type":"integer","exclusiveMinimum":-9007199254740992,"exclusiveMaximum":9007199254740992}"#,
            r#"{"type":"integer","minimum":1.25,"maximum":4.75}"#,
            r#"{"type":"integer","minimum":-4.75,"maximum":-1.25}"#,
            r#"{"type":["integer","null"],"minimum":5,"maximum":2}"#,
            r#"{"anyOf":[{"type":"integer","minimum":5,"maximum":2},{"type":"string"}]}"#,
        ] {
            let v: Value = serde_json::from_str(ok).unwrap();
            validate(&v).unwrap_or_else(|e| panic!("expected ok for {ok}, got {e}"));
            validate_with_raw(&v, ok)
                .unwrap_or_else(|e| panic!("expected raw ok for {ok}, got {e}"));
        }

        // Integer bounds distorted by binary64 conversion, exclusive adjustment,
        // or i64::MIN negation must be refused even without raw text.
        for (bad, expected_kw) in [
            (
                r#"{"type":"integer","minimum":9007199254740993}"#,
                "minimum",
            ),
            (
                r#"{"type":"integer","maximum":9007199254740993}"#,
                "maximum",
            ),
            (
                r#"{"type":"integer","minimum":-9007199254740993}"#,
                "minimum",
            ),
            (
                r#"{"type":"integer","maximum":-9007199254740993}"#,
                "maximum",
            ),
            (
                r#"{"type":"integer","exclusiveMinimum":9007199254740992}"#,
                "exclusiveMinimum",
            ),
            (
                r#"{"type":"integer","exclusiveMaximum":-9007199254740992}"#,
                "exclusiveMaximum",
            ),
            (
                r#"{"type":"integer","maximum":9223372036854775806}"#,
                "maximum",
            ),
            (
                r#"{"type":"integer","minimum":-9223372036854775808}"#,
                "minimum",
            ),
            // Exact interval is empty (9007199254740993..=9007199254740992) while
            // binary64 rounds both endpoints to 9007199254740992 (non-empty).
            (
                r#"{"type":"integer","minimum":9007199254740993,"maximum":9007199254740992}"#,
                "maximum",
            ),
        ] {
            let v: Value = serde_json::from_str(bad).unwrap();
            let refusal = validate(&v).expect_err(&format!("expected refusal for {bad}"));
            assert_eq!(refusal.keyword, expected_kw, "for {bad}: {refusal}");
            let raw_refusal =
                validate_with_raw(&v, bad).expect_err(&format!("expected raw refusal for {bad}"));
            assert_eq!(
                raw_refusal.keyword, expected_kw,
                "raw for {bad}: {raw_refusal}"
            );
        }

        // Fractional bounds near an integer boundary that serde_json rounds to
        // an exact integer in binary64 must be refused by `validate_with_raw`.
        for (bad, expected_kw) in [
            (
                r#"{"type":"integer","minimum":9007199254740992.5}"#,
                "minimum",
            ),
            (
                r#"{"type":"integer","maximum":-9007199254740992.5}"#,
                "maximum",
            ),
            (
                r#"{"type":"integer","minimum":1.00000000000000001}"#,
                "minimum",
            ),
            (
                r#"{"type":"integer","maximum":0.99999999999999999}"#,
                "maximum",
            ),
        ] {
            let v: Value = serde_json::from_str(bad).unwrap();
            let raw_refusal =
                validate_with_raw(&v, bad).expect_err(&format!("expected raw refusal for {bad}"));
            assert_eq!(
                raw_refusal.keyword, expected_kw,
                "raw for {bad}: {raw_refusal}"
            );
        }
    }

    #[test]
    fn exact_decimal_number_bounds_reject_precision_loss_and_rx_float_range_bugs() {
        for ok in [
            r#"{"type":"number","minimum":0,"maximum":1}"#,
            r#"{"type":"number","minimum":-0.5,"maximum":0.5}"#,
            r#"{"type":"number","exclusiveMinimum":0,"maximum":1.5}"#,
            r#"{"type":"number","minimum":-1.5,"exclusiveMaximum":0}"#,
            r#"{"type":"number","minimum":0.25,"maximum":0.75}"#,
            r#"{"type":"number","minimum":0.0,"maximum":0.0}"#,
            r#"{"type":"number","exclusiveMinimum":0.5,"maximum":0.5}"#,
            r#"{"minimum":0,"maximum":10}"#,
        ] {
            let v: Value = serde_json::from_str(ok).unwrap();
            validate(&v).unwrap_or_else(|e| panic!("expected ok for {ok}, got {e}"));
            validate_with_raw(&v, ok)
                .unwrap_or_else(|e| panic!("expected raw ok for {ok}, got {e}"));
        }

        // llguidance `rx_float_range` boundary bugs must be refused on both
        // `validate` and `validate_with_raw` (including omitted `type`).
        for (bad, expected_kw) in [
            (
                r#"{"type":"number","exclusiveMinimum":0,"maximum":0.5}"#,
                "exclusiveMinimum",
            ),
            (
                r#"{"type":"number","exclusiveMinimum":2,"maximum":2.5}"#,
                "exclusiveMinimum",
            ),
            (
                r#"{"type":"number","minimum":-0.5,"exclusiveMaximum":0}"#,
                "exclusiveMaximum",
            ),
            (
                r#"{"type":"number","minimum":-1.5,"exclusiveMaximum":-1}"#,
                "exclusiveMaximum",
            ),
            (
                r#"{"type":"number","minimum":-0.0,"maximum":-0.0}"#,
                "minimum",
            ),
            (
                r#"{"exclusiveMinimum":0,"maximum":0.5}"#,
                "exclusiveMinimum",
            ),
            (r#"{"type":"number","minimum":9007199254740993}"#, "minimum"),
        ] {
            let v: Value = serde_json::from_str(bad).unwrap();
            let refusal = validate(&v).expect_err(&format!("expected refusal for {bad}"));
            assert_eq!(refusal.keyword, expected_kw, "for {bad}: {refusal}");
            let raw_refusal =
                validate_with_raw(&v, bad).expect_err(&format!("expected raw refusal for {bad}"));
            assert_eq!(
                raw_refusal.keyword, expected_kw,
                "raw for {bad}: {raw_refusal}"
            );
        }

        // High-precision fractional literals rounded by `serde_json` before
        // `Value` admission must be refused via `validate_with_raw`, including
        // when reached through a local `$ref` with escaped tokens.
        let nested_raw = r##"{
            "type": "object",
            "$defs": {
                "a/b": {
                    "type": "number",
                    "minimum": 0.30000000000000001
                }
            },
            "properties": {
                "x": { "$ref": "#/$defs/a~1b" }
            }
        }"##;
        let nested_val: Value = serde_json::from_str(nested_raw).unwrap();
        let refusal = validate_with_raw(&nested_val, nested_raw)
            .expect_err("raw fractional precision loss through $ref must be refused");
        assert_eq!(refusal.keyword, "minimum");
        assert_eq!(refusal.path, "#/$defs/a~1b/minimum");
    }

    #[test]
    fn raw_request_schema_bounds_covers_all_surfaces_and_ignores_prose() {
        // Prose mentioning "minimum" with no numeric bounds in schemas fast-paths.
        let prose = br#"{"messages":[{"role":"user","content":"minimum: 0.30000000000000001"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"s":{"type":"string"}}}}}]}"#;
        let prose_val: Value = serde_json::from_slice(prose).unwrap();
        validate_raw_request_schema_bounds(&prose_val, prose).unwrap();

        // Chat tool, Chat response_format, Responses tool + text.format,
        // Messages input_schema + output_config, and Ollama format all catch
        // raw high-precision fractional tokens.
        for body in [
            br#"{"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"x":{"type":"number","minimum":0.30000000000000001}}}}}]}"#.as_slice(),
            br#"{"response_format":{"type":"json_schema","json_schema":{"name":"r","schema":{"type":"object","properties":{"x":{"type":"integer","minimum":1.00000000000000001}}}}}}"#.as_slice(),
            br#"{"tools":[{"type":"function","name":"f","parameters":{"type":"object","properties":{"x":{"type":"number","maximum":0.30000000000000001}}}}]}"#.as_slice(),
            br#"{"tools":[{"type":"namespace","name":"ns","tools":[{"type":"function","name":"f","parameters":{"type":"object","properties":{"x":{"type":"integer","minimum":9007199254740992.5}}}}]}]}"#.as_slice(),
            br#"{"text":{"format":{"type":"json_schema","name":"r","schema":{"type":"object","properties":{"x":{"type":"number","minimum":0.30000000000000001}}}}}}"#.as_slice(),
            br#"{"tools":[{"name":"f","input_schema":{"type":"object","properties":{"x":{"type":"number","minimum":0.30000000000000001}}}}]}"#.as_slice(),
            br#"{"output_config":{"format":{"type":"json_schema","schema":{"type":"object","properties":{"x":{"type":"number","minimum":0.30000000000000001}}}}}}"#.as_slice(),
            br#"{"format":{"type":"object","properties":{"x":{"type":"number","minimum":0.30000000000000001}}}}"#.as_slice(),
        ] {
            let val: Value = serde_json::from_slice(body).unwrap();
            let err = validate_raw_request_schema_bounds(&val, body)
                .expect_err(&format!("expected raw bound refusal for {}", String::from_utf8_lossy(body)));
            assert_eq!(err.code(), "unsupported_schema");
        }
    }

    #[test]
    fn swar_escape_skip_and_len_match_scalar_reference_exhaustively() {
        fn scalar_first_escape(bytes: &[u8]) -> Option<usize> {
            bytes
                .iter()
                .position(|&b| b < 0x20 || b == b'"' || b == b'\\')
        }
        fn scalar_skip_string(bytes: &[u8], start: usize) -> Option<usize> {
            if bytes.get(start) != Some(&b'"') {
                return None;
            }
            let mut i = start + 1;
            while let Some(&b) = bytes.get(i) {
                match b {
                    b'"' => return Some(i + 1),
                    b'\\' => i = i.checked_add(2)?,
                    _ => i += 1,
                }
            }
            None
        }

        // Test every byte 0..=255 at every alignment 0..16 with surrounding
        // printable and non-ASCII bytes to cover SWAR lanes, borrows, and tail.
        for len in 0..=18 {
            let mut buf = vec![b'a'; len];
            assert_eq!(first_json_escape_byte(&buf), scalar_first_escape(&buf));
            for pos in 0..len {
                for byte in 0u8..=255 {
                    buf[pos] = byte;
                    assert_eq!(
                        first_json_escape_byte(&buf),
                        scalar_first_escape(&buf),
                        "len={len} pos={pos} byte=0x{byte:02x}"
                    );
                }
                buf[pos] = 0xc3; // UTF-8 lead byte (>= 0x80)
                assert_eq!(first_json_escape_byte(&buf), scalar_first_escape(&buf));
                buf[pos] = b'a';
            }
        }
        // Adjacent-lane borrow stress pairs across word boundaries.
        for &a in &[
            0x00u8, 0x01, 0x1f, 0x20, b'"', b'\\', 0x7f, 0x80, 0xfe, 0xff,
        ] {
            for &b in &[
                0x00u8, 0x01, 0x1f, 0x20, b'"', b'\\', 0x7f, 0x80, 0xfe, 0xff,
            ] {
                for prefix in 0..=9 {
                    let mut buf = vec![b'x'; prefix + 10];
                    buf[prefix] = a;
                    buf[prefix + 1] = b;
                    assert_eq!(
                        first_json_escape_byte(&buf),
                        scalar_first_escape(&buf),
                        "prefix={prefix} a=0x{a:02x} b=0x{b:02x}"
                    );
                }
            }
        }

        // Exhaustive alignment check for `skip_json_string`.
        for prefix in 0..=16 {
            for suffix in ["", "\\\"tail", "\\\\", "\\\\\\\"end", "café\\n\\t"] {
                let mut s = String::new();
                s.push('"');
                for _ in 0..prefix {
                    s.push('p');
                }
                s.push_str(suffix);
                s.push('"');
                s.push_str(",\"next\":1");
                let bytes = s.as_bytes();
                assert_eq!(
                    exact_bounds::skip_json_string(bytes, 0),
                    scalar_skip_string(bytes, 0),
                    "s={s:?}"
                );
            }
        }
        for malformed in [
            b"\"unterminated".as_slice(),
            b"\"trailing\\".as_slice(),
            b"\"escaped\\\"".as_slice(),
            b"\"0123456789abcdef\\\"".as_slice(),
            b"not_a_string".as_slice(),
        ] {
            assert_eq!(
                exact_bounds::skip_json_string(malformed, 0),
                scalar_skip_string(malformed, 0)
            );
        }

        // Integer/float/string canonical_byte_len & canonical_bytes parity.
        let nums = json!([
            0,
            1,
            9,
            10,
            99,
            100,
            999_999_999u64,
            1_000_000_000u64,
            -1,
            -9,
            -10,
            -99,
            -100,
            i64::MIN,
            i64::MAX,
            u64::MAX,
            0.0,
            -0.5,
            3.25125,
            1e25
        ]);
        let serialized = serde_json::to_vec(&nums).unwrap();
        assert_eq!(canonical_bytes(&nums), serialized);
        assert_eq!(canonical_byte_len(&nums), serialized.len());
    }

    #[test]
    fn validate_raw_json_syntax_matches_raw_json_parse_differentially() {
        let mut cases: Vec<String> = vec![
            String::new(),
            "   ".into(),
            "null".into(),
            "true".into(),
            "false".into(),
            "0".into(),
            "-123.45e+6".into(),
            r#""hello""#.into(),
            r#""hello \"world\" \\ \n \u0041 café""#.into(),
            "{}".into(),
            "[]".into(),
            r#"{"a":1,"b":[true,false,null,"str",{"nested":{}}]}"#.into(),
            r#"{"\u006dinimum":1,"a\"b\\c":2}"#.into(),
            r#"{"a":1,"a":2}"#.into(),
            // Malformed cases:
            "{".into(),
            "}".into(),
            "[".into(),
            "]".into(),
            r#"{"a":1,}"#.into(),
            r#"{"a":1} trailing"#.into(),
            r#"[1,2,]"#.into(),
            r#"{"a" 1}"#.into(),
            r#"{1:2}"#.into(),
            "{\"a\nb\":1}".into(),
            "{\"a\x00b\":1}".into(),
            r#"{"\uD800":1}"#.into(),
            r#"{"\x20":1}"#.into(),
            r#"{"\u123":1}"#.into(),
            r#"{"unterminated": "abc"#.into(),
            r#"{"a": [1, 2}"#.into(),
            r#"[{"a": 1]]"#.into(),
        ];

        // Exact nesting boundary checks: bitstack (63, 64, 65) and MAX_RAW_JSON_DEPTH (255, 256, 257).
        for depth in [1usize, 63, 64, 65, 128, 255, 256, 257] {
            let mut obj_leaf = String::from("1");
            let mut obj_empty = String::from("{}");
            let mut arr_leaf = String::from("1");
            let mut arr_empty = String::from("[]");
            let mut mixed = String::from("1");
            for d in 0..depth {
                obj_leaf = format!(r#"{{"k":{obj_leaf}}}"#);
                obj_empty = format!(r#"{{"k":{obj_empty}}}"#);
                arr_leaf = format!("[{arr_leaf}]");
                arr_empty = format!("[{arr_empty}]");
                mixed = if d % 2 == 0 {
                    format!(r#"{{"m":[{mixed}]}}"#)
                } else {
                    format!(r#"[{{"m":{mixed}}}]"#)
                };
            }
            cases.push(obj_leaf);
            cases.push(obj_empty);
            cases.push(arr_leaf);
            cases.push(arr_empty);
            cases.push(mixed);
        }

        // Deterministic pseudo-random JSON generator + single-byte corruption.
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        fn gen_json(rng: &mut impl FnMut() -> u64, depth: usize, out: &mut String) {
            let choice = if depth == 0 { rng() % 5 } else { rng() % 7 };
            match choice {
                0 => out.push_str("null"),
                1 => out.push_str(if rng().is_multiple_of(2) {
                    "true"
                } else {
                    "false"
                }),
                2 => {
                    let n = (rng() % 10_000) as i64 - 5_000;
                    out.push_str(&n.to_string());
                }
                3 => out.push_str(r#""plain_string_0123456789""#),
                4 => out.push_str(r#""esc\"\\\/\n\t\u0061""#),
                5 => {
                    out.push('[');
                    let len = (rng() % 4) as usize;
                    for i in 0..len {
                        if i > 0 {
                            out.push(',');
                        }
                        gen_json(rng, depth - 1, out);
                    }
                    out.push(']');
                }
                _ => {
                    out.push('{');
                    let len = (rng() % 4) as usize;
                    for i in 0..len {
                        if i > 0 {
                            out.push(',');
                        }
                        if rng().is_multiple_of(5) {
                            out.push_str(r#""k_\u0061""#);
                        } else {
                            out.push_str(&format!(r#""key_{}""#, rng() % 8));
                        }
                        out.push(':');
                        gen_json(rng, depth - 1, out);
                    }
                    out.push('}');
                }
            }
        }
        for _ in 0..120 {
            let mut s = String::new();
            gen_json(&mut next_u64, 5, &mut s);
            let mut corrupted = s.clone();
            if !corrupted.is_empty() {
                let idx = (next_u64() as usize) % corrupted.len();
                if corrupted.is_char_boundary(idx) && corrupted.is_char_boundary(idx + 1) {
                    corrupted.replace_range(idx..idx + 1, ":");
                    cases.push(corrupted);
                }
            }
            cases.push(s);
        }

        for case in &cases {
            let syntax_ok = exact_bounds::validate_raw_json_syntax(case);
            let parse_ok = exact_bounds::RawJson::parse(case).is_some();
            assert_eq!(
                syntax_ok,
                parse_ok,
                "syntax/parse mismatch for len={}: {:?}",
                case.len(),
                &case[..case.len().min(120)]
            );
        }
    }

    #[test]
    fn validate_with_raw_fast_path_and_request_extraction_edge_cases() {
        // 1. Deep schema at exactly MAX_SCHEMA_DEPTH (64 schema levels = 129 JSON
        //    object levels) with a high-precision fractional bound at the leaf must
        //    NOT skip raw parsing and must still refuse the bound. Construct `val_deep`
        //    directly since `serde_json::from_str` caps recursion at 128.
        let mut raw_deep = String::from(r#"{"type":"number","minimum":0.30000000000000001}"#);
        let mut val_deep: Value = serde_json::from_str(&raw_deep).unwrap();
        for _ in 0..MAX_SCHEMA_DEPTH {
            raw_deep = format!(r#"{{"type":"object","properties":{{"x":{raw_deep}}}}}"#);
            val_deep = json!({"type": "object", "properties": {"x": val_deep}});
        }
        assert!(exact_bounds::schema_has_numeric_bound(&val_deep));
        let refusal = validate_with_raw(&val_deep, &raw_deep)
            .expect_err("deep leaf fractional bound must be refused");
        assert_eq!(refusal.keyword, "minimum");

        // 2. Non-bound valid schema paired with malformed raw JSON still refuses
        //    with the exact document refusal via the zero-alloc syntax fast path.
        let simple = json!({"type": "object", "properties": {"a": {"type": "string"}}});
        for bad_raw in [
            r#"{"type":"object"} trailing"#,
            r#"{"type":"object""#,
            r#"{"\uD800":"object"}"#,
            "{\"bad\nkey\":1}",
        ] {
            let refusal = validate_with_raw(&simple, bad_raw)
                .expect_err(&format!("expected raw syntax refusal for {bad_raw:?}"));
            assert_eq!(refusal.path, "#");
            assert_eq!(refusal.keyword, DOCUMENT_KEYWORD);
        }

        // 3. `validate_raw_request_schema_bounds` with large messages prose,
        //    unicode-escaped bound keyword `\u006dinimum`, and duplicate top-level
        //    `tools` keys (last-key-wins semantics).
        let big_prose = "lorem ipsum dolor sit amet ".repeat(4000);
        let escaped_kw = format!(
            r#"{{"messages":[{{"role":"user","content":"{big_prose}"}}],"tools":[{{"type":"function","function":{{"name":"f","parameters":{{"type":"object","properties":{{"x":{{"type":"number","\u006dinimum":0.30000000000000001}}}}}}}}}}]}}"#
        );
        let escaped_val: Value = serde_json::from_str(&escaped_kw).unwrap();
        let refusal = validate_raw_request_schema_bounds(&escaped_val, escaped_kw.as_bytes())
            .expect_err("unicode-escaped minimum keyword must be caught");
        assert_eq!(refusal.keyword, "minimum");

        // Duplicate top-level `tools`: first invalid, second valid -> last wins (Ok).
        let dup_last_ok = br#"{"tools":[{"type":"function","function":{"name":"bad","parameters":{"type":"number","minimum":0.30000000000000001}}}],"tools":[{"type":"function","function":{"name":"ok","parameters":{"type":"number","minimum":0.5}}}]}"#;
        let dup_last_ok_val: Value = serde_json::from_slice(dup_last_ok).unwrap();
        validate_raw_request_schema_bounds(&dup_last_ok_val, dup_last_ok)
            .expect("last duplicate tools field is valid");

        // Duplicate top-level `tools`: first valid, second invalid -> last wins (Err).
        let dup_last_bad = br#"{"tools":[{"type":"function","function":{"name":"ok","parameters":{"type":"number","minimum":0.5}}}],"tools":[{"type":"function","function":{"name":"bad","parameters":{"type":"number","minimum":0.30000000000000001}}}]}"#;
        let dup_last_bad_val: Value = serde_json::from_slice(dup_last_bad).unwrap();
        let refusal = validate_raw_request_schema_bounds(&dup_last_bad_val, dup_last_bad)
            .expect_err("last duplicate tools field is invalid");
        assert_eq!(refusal.keyword, "minimum");

        // Unbounded tool whose description contains `"imum"` alongside a bounded
        // valid tool exercises the SWAR false-positive fallback cleanly.
        let imum_prose = br#"{"tools":[{"type":"function","function":{"name":"t0","parameters":{"type":"object","description":"optimum and maximum prose only","properties":{"s":{"type":"string"}}}}},{"type":"function","function":{"name":"t1","parameters":{"type":"object","properties":{"n":{"type":"integer","minimum":1,"maximum":100}}}}}]}"#;
        let imum_prose_val: Value = serde_json::from_slice(imum_prose).unwrap();
        validate_raw_request_schema_bounds(&imum_prose_val, imum_prose)
            .expect("valid bounded tool + prose containing 'imum' must succeed");
    }

    #[test]
    fn arena_large_objects_tls_reentrancy_path_overflow_and_long_decimals() {
        // 1. Large object (> SMALL_OBJECT_MAX = 24 keys) promotes to `LargeObject`,
        //    preserves last-key-wins on duplicate/escaped keys, and still catches
        //    precision-losing bounds in property #30.
        let mut raw_props = String::from("{");
        for i in 0..32 {
            if i > 0 {
                raw_props.push(',');
            }
            if i == 30 {
                // First occurrence valid, second occurrence (escaped key) invalid -> last wins.
                raw_props.push_str(
                    r#""p30":{"type":"number","minimum":0.5,"\u006dinimum":0.30000000000000001}"#,
                );
            } else {
                raw_props.push_str(&format!(r#""p{i}":{{"type":"string"}}"#));
            }
        }
        raw_props.push('}');
        let large_raw = format!(r#"{{"type":"object","properties":{raw_props}}}"#);
        let large_val: Value = serde_json::from_str(&large_raw).unwrap();
        let refusal = validate_with_raw(&large_val, &large_raw)
            .expect_err("large-object property p30 precision loss must refuse");
        assert_eq!(refusal.path, "#/properties/p30/minimum");
        assert_eq!(refusal.keyword, "minimum");

        // 2. Simultaneous live `RawJson` arenas on the same thread (TLS fallback).
        let a = exact_bounds::RawJson::parse(r#"{"a":1,"b":{"c":2}}"#).unwrap();
        let b = exact_bounds::RawJson::parse(r#"{"x":[10,20,30]}"#).unwrap();
        let obj_a = a.as_object(a.root()).unwrap();
        let obj_b = b.as_object(b.root()).unwrap();
        assert!(a.object_get(obj_a, "b").is_some());
        assert!(b.object_get(obj_b, "x").is_some());
        drop(a);
        drop(b);

        // 3. Path stack spill past INLINE_PATH_CAP (32 segments -> 40 segments):
        //    refusal at leaf must format the full 41-segment JSON pointer path.
        let mut nested = json!({"type": "integer", "oneOf": [{"type": "integer"}]});
        for _ in 0..20 {
            nested = json!({"type": "object", "properties": {"p": nested}});
        }
        let err = validate(&nested).expect_err("deep unsupported keyword must refuse");
        let expected_path = format!("#{}/oneOf", "/properties/p".repeat(20));
        assert_eq!(err.path, expected_path);
        assert_eq!(err.keyword, "oneOf");

        // 4. ExactDecimal with > 32 significant digits exercises `SmallDigits::Heap`
        //    and refuses precision-losing fractional number bounds cleanly.
        let long_raw = r#"{"type":"number","minimum":1.123456789012345678901234567890123456789}"#;
        let long_val: Value = serde_json::from_str(long_raw).unwrap();
        let long_err = validate_with_raw(&long_val, long_raw)
            .expect_err("40-digit fractional decimal must refuse");
        assert_eq!(long_err.keyword, "minimum");

        // 5. Unsorted schema with `$ref` still enforces deterministic refusal ordering
        //    and identical visit accounting.
        let unsorted_ref = json!({
            "type": "object",
            "properties": {
                "z": {"$ref": "#/$defs/node"},
                "a": {"$ref": "#/$defs/node"}
            },
            "$defs": {
                "node": {
                    "zzz": 1,
                    "minLength": "not_an_int"
                }
            }
        });
        let ref_err = validate(&unsorted_ref).expect_err("unsorted $ref target must refuse");
        assert_eq!(ref_err.keyword, "minLength");
        assert_eq!(ref_err.path, "#/$defs/node/minLength");
    }

    #[test]
    #[ignore = "microbenchmark: run explicitly with --release -- --ignored --nocapture --test-threads=1"]
    fn bench_grammar_schema_hot_paths_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        fn build_tool_schema(idx: usize, with_bounds: bool) -> Value {
            let mut props = serde_json::Map::new();
            props.insert(
                "query".into(),
                json!({"type": "string", "description": "Search query expression to evaluate"}),
            );
            props.insert(
                "namespace".into(),
                json!({"type": "string", "enum": ["default", "prod", "staging", "canary"]}),
            );
            props.insert(
                "filters".into(),
                json!({
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "field": {"type": "string"},
                            "op": {"type": "string", "enum": ["eq", "ne", "gt", "lt", "in"]},
                            "value": {"type": ["string", "integer", "boolean"]}
                        },
                        "required": ["field", "op", "value"],
                        "additionalProperties": false
                    }
                }),
            );
            if with_bounds {
                props.insert(
                    "limit".into(),
                    json!({"type": "integer", "minimum": 1, "maximum": 500}),
                );
                props.insert(
                    "threshold".into(),
                    json!({"type": "number", "minimum": 0.0, "maximum": 1.0}),
                );
            } else {
                props.insert("limit".into(), json!({"type": "integer"}));
                props.insert("threshold".into(), json!({"type": "number"}));
            }
            json!({
                "type": "object",
                "title": format!("tool_{idx:02}_arguments"),
                "description": format!("Structured parameters for tool_{idx:02}"),
                "properties": props,
                "required": ["query", "namespace"],
                "additionalProperties": false
            })
        }

        let schema_nobound = json!({
            "type": "object",
            "properties": {
                "calls": {
                    "type": "array",
                    "items": {
                        "anyOf": (0..16).map(|i| build_tool_schema(i, false)).collect::<Vec<_>>()
                    }
                }
            },
            "required": ["calls"],
            "additionalProperties": false
        });
        let raw_nobound = serde_json::to_string(&schema_nobound).unwrap();

        let schema_bounded = json!({
            "type": "object",
            "properties": {
                "calls": {
                    "type": "array",
                    "items": {
                        "anyOf": (0..16).map(|i| build_tool_schema(i, true)).collect::<Vec<_>>()
                    }
                }
            },
            "required": ["calls"],
            "additionalProperties": false
        });
        let raw_bounded = serde_json::to_string(&schema_bounded).unwrap();

        // Realistic 150 KiB chat request with 16 tools where 1 tool carries numeric bounds.
        let mut messages = Vec::new();
        for turn in 0usize..30 {
            messages.push(json!({
                "role": if turn.is_multiple_of(2) { "user" } else { "assistant" },
                "content": format!("Turn {turn}: {}", "The quick brown fox jumps over the lazy dog in a structured tool-calling session. ".repeat(60))
            }));
        }
        let tools: Vec<Value> = (0..16)
            .map(|i| {
                json!({
                    "type": "function",
                    "function": {
                        "name": format!("tool_{i:02}"),
                        "description": format!("Execute operation {i:02}"),
                        "parameters": build_tool_schema(i, i == 15)
                    }
                })
            })
            .collect();
        let req_val = json!({
            "model": "deepseek-v4",
            "messages": messages,
            "tools": tools,
            "temperature": 0.6,
            "max_tokens": 4096
        });
        let req_raw = serde_json::to_vec(&req_val).unwrap();

        // Warmup & verify validity.
        validate(&schema_nobound).unwrap();
        validate_with_raw(&schema_nobound, &raw_nobound).unwrap();
        validate_with_raw(&schema_bounded, &raw_bounded).unwrap();
        validate_raw_request_schema_bounds(&req_val, &req_raw).unwrap();
        let _ = black_box(schema_sha256(&schema_nobound));

        let mut checksum = 0u64;
        let mut run = |name: &str, iters: usize, f: &mut dyn FnMut() -> u64| {
            for _ in 0..50 {
                checksum ^= black_box(f());
            }
            let start = Instant::now();
            for _ in 0..iters {
                checksum = checksum.wrapping_add(black_box(f()));
            }
            let elapsed_ns = start.elapsed().as_nanos() as f64;
            println!(
                "BENCH {name}: {:.1} ns/op ({iters} iters, {:.2} ms)",
                elapsed_ns / iters as f64,
                elapsed_ns / 1e6
            );
        };

        run("validate_16tools_nobound", 5_000, &mut || {
            validate(black_box(&schema_nobound)).is_ok() as u64
        });
        run("validate_with_raw_16tools_nobound", 5_000, &mut || {
            validate_with_raw(black_box(&schema_nobound), black_box(&raw_nobound)).is_ok() as u64
        });
        run("validate_with_raw_16tools_bounded", 2_000, &mut || {
            validate_with_raw(black_box(&schema_bounded), black_box(&raw_bounded)).is_ok() as u64
        });
        run(
            "validate_raw_request_150kb_16tools_1bounded",
            2_000,
            &mut || {
                validate_raw_request_schema_bounds(black_box(&req_val), black_box(&req_raw)).is_ok()
                    as u64
            },
        );
        run("schema_sha256_16tools", 5_000, &mut || {
            u64::from(schema_sha256(black_box(&schema_nobound))[0])
        });
        println!("BENCH checksum={checksum} req_raw_bytes={}", req_raw.len());
    }
}
