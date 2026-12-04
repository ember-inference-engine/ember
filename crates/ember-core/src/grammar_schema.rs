//! The enforced JSON Schema subset for structured output.
//!
//! Design record:; grammar bridge:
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
//!   an object/boolean, the depth or byte limit is exceeded use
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

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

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

/// Walk state shared by the recursive validator.
struct ValidationState<'a> {
    root: &'a Value,
    /// Current JSON-pointer segments from `#`; formatted only on refusal.
    path: Vec<PathSeg<'a>>,
    /// References on the current path, used only to break cycles.
    refs: Vec<&'a str>,
    /// References already validated successfully, keyed by the target's depth
    /// so a target accepted at one depth is re-checked if reached deeper.
    validated: HashSet<(&'a str, usize)>,
    visits: usize,
    budget: usize,
}

impl ValidationState<'_> {
    #[cold]
    fn format_path(&self) -> String {
        if self.path.is_empty() {
            return "#".to_string();
        }
        let mut out = String::with_capacity(1 + self.path.len() * 12);
        out.push('#');
        for seg in &self.path {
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
/// Returns `Ok()` for a document llguidance 1.9.1 can compile as intended, and
/// otherwise the first [`SchemaRefusal`] in deterministic document order.
/// Boolean schemas are accepted (see the module notes on `false`).
///
/// The walk is bounded by [`MAX_SCHEMA_DEPTH`] before it recurses, so malformed
/// input cannot overflow the stack; the byte bound is enforced afterwards on the
/// canonical form.
pub fn validate(schema: &Value) -> Result<(), SchemaRefusal> {
    validate_with_budget(schema, MAX_SCHEMA_VALIDATIONS).0
}

/// [`validate`] with an explicit visit budget, returning the visit count too.
/// Tests use the count to prove a shared target is not walked again, and a
/// small budget exercises the refusal without a document that reaches the real
/// limit.
fn validate_with_budget(schema: &Value, budget: usize) -> (Result<(), SchemaRefusal>, usize) {
    let mut state = ValidationState {
        root: schema,
        path: Vec::with_capacity(16),
        refs: Vec::new(),
        validated: HashSet::new(),
        visits: 0,
        budget,
    };
    let result = validate_schema(schema, 0, DOCUMENT_KEYWORD, &mut state);
    let visits = state.visits;
    let result = result.and_then(|()| {
        let size = canonical_byte_len(schema);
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
    (result, visits)
}

/// The deterministic serialization hashed by [`schema_sha256`]: objects rebuilt
/// with bytewise-sorted keys, arrays in order, compact `serde_json` encoding.
///
/// Two documents that differ only in key order or in insignificant whitespace
/// have identical canonical bytes. Call [`validate`] first when the input is
/// untrusted: this function does not bound nesting depth.
pub fn canonical_bytes(schema: &Value) -> Vec<u8> {
    let mut out = Vec::with_capacity(256);
    write_canonical_value(schema, &mut out).expect("writing to Vec<u8> never fails");
    out
}

/// Exact byte length of [`canonical_bytes`] without allocating or cloning the
/// schema DOM.
fn canonical_byte_len(schema: &Value) -> usize {
    #[inline]
    fn json_str_len(s: &str) -> usize {
        let bytes = s.as_bytes();
        let mut len = bytes.len() + 2;
        for &b in bytes {
            if b < 0x20 || b == b'"' || b == b'\\' {
                len += match b {
                    b'"' | b'\\' | 0x08 | 0x0c | b'\n' | b'\r' | b'\t' => 1,
                    _ => 5, // `\u00XX`
                };
            }
        }
        len
    }

    fn value_len(value: &Value) -> usize {
        match value {
            Value::Null => 4,
            Value::Bool(true) => 4,
            Value::Bool(false) => 5,
            Value::Number(n) => {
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
            Value::String(s) => json_str_len(s),
            Value::Array(items) => {
                let mut len = 2 + items.len().saturating_sub(1);
                for item in items {
                    len += value_len(item);
                }
                len
            }
            Value::Object(map) => {
                // Canonical byte length is invariant to key permutation.
                let mut len = 2 + map.len().saturating_sub(1) + map.len();
                for (k, v) in map {
                    len += json_str_len(k) + value_len(v);
                }
                len
            }
        }
    }

    value_len(schema)
}

/// SHA-256 of [`canonical_bytes`], streamed directly into the hasher without
/// cloning the schema DOM or allocating a serialized buffer.
pub fn schema_sha256(schema: &Value) -> [u8; 32] {
    struct ShaWriter {
        hasher: Sha256,
        buf: [u8; 1024],
        len: usize,
    }
    impl ShaWriter {
        fn flush_buf(&mut self) {
            if self.len > 0 {
                self.hasher.update(&self.buf[..self.len]);
                self.len = 0;
            }
        }
    }
    impl std::io::Write for ShaWriter {
        #[inline]
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            if data.len() > self.buf.len() - self.len {
                self.flush_buf();
                if data.len() >= self.buf.len() {
                    self.hasher.update(data);
                    return Ok(data.len());
                }
            }
            self.buf[self.len..self.len + data.len()].copy_from_slice(data);
            self.len += data.len();
            Ok(data.len())
        }
        #[inline]
        fn flush(&mut self) -> std::io::Result<()> {
            self.flush_buf();
            Ok(())
        }
    }
    let mut writer = ShaWriter {
        hasher: Sha256::new(),
        buf: [0u8; 1024],
        len: 0,
    };
    write_canonical_value(schema, &mut writer).expect("sha256 writer never fails");
    writer.flush_buf();
    writer.hasher.finalize().into()
}

/// Lowercase hex SHA-256 of [`canonical_bytes`].
pub fn schema_sha256_hex(schema: &Value) -> String {
    hex::encode(schema_sha256(schema))
}

#[inline]
fn write_canonical_str(s: &str, w: &mut impl std::io::Write) -> std::io::Result<()> {
    let bytes = s.as_bytes();
    if bytes.iter().all(|&b| b >= 0x20 && b != b'"' && b != b'\\') {
        w.write_all(b"\"")?;
        w.write_all(bytes)?;
        w.write_all(b"\"")
    } else {
        serde_json::to_writer(&mut *w, s).map_err(std::io::Error::other)
    }
}

#[inline]
fn map_keys_sorted(map: &Map<String, Value>) -> bool {
    let mut prev: Option<&[u8]> = None;
    for key in map.keys() {
        let kb = key.as_bytes();
        if let Some(p) = prev {
            if kb < p {
                return false;
            }
        }
        prev = Some(kb);
    }
    true
}

fn write_canonical_value(value: &Value, w: &mut impl std::io::Write) -> std::io::Result<()> {
    match value {
        Value::Null => w.write_all(b"null"),
        Value::Bool(true) => w.write_all(b"true"),
        Value::Bool(false) => w.write_all(b"false"),
        Value::Number(n) => serde_json::to_writer(&mut *w, n).map_err(std::io::Error::other),
        Value::String(s) => write_canonical_str(s, w),
        Value::Array(items) => {
            w.write_all(b"[")?;
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    w.write_all(b",")?;
                }
                write_canonical_value(item, w)?;
            }
            w.write_all(b"]")
        }
        Value::Object(map) => {
            w.write_all(b"{")?;
            if map.len() <= 1 || map_keys_sorted(map) {
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        w.write_all(b",")?;
                    }
                    write_canonical_str(k, w)?;
                    w.write_all(b":")?;
                    write_canonical_value(v, w)?;
                }
            } else if map.len() <= 16 {
                let mut stack = [("", &Value::Null); 16];
                let len = map.len();
                for (slot, (k, v)) in stack[..len].iter_mut().zip(map.iter()) {
                    *slot = (k.as_str(), v);
                }
                stack[..len].sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
                for (i, &(k, v)) in stack[..len].iter().enumerate() {
                    if i > 0 {
                        w.write_all(b",")?;
                    }
                    write_canonical_str(k, w)?;
                    w.write_all(b":")?;
                    write_canonical_value(v, w)?;
                }
            } else {
                let mut entries: Vec<(&str, &Value)> =
                    map.iter().map(|(k, v)| (k.as_str(), v)).collect();
                entries.sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
                for (i, &(k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        w.write_all(b",")?;
                    }
                    write_canonical_str(k, w)?;
                    w.write_all(b":")?;
                    write_canonical_value(v, w)?;
                }
            }
            w.write_all(b"}")
        }
    }
}

fn validate_schema<'a>(
    schema: &'a Value,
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
    let map = match schema {
        // `true` admits anything; `false` is a valid unsatisfiable schema that
        // the compiler reports. Neither is a subset violation.
        Value::Bool(_) => return Ok(()),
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

    if map.len() <= 16 {
        let mut stack: [(&'a str, &'a Value); 16] = [("", &Value::Null); 16];
        let len = map.len();
        for (slot, (k, v)) in stack[..len].iter_mut().zip(map.iter()) {
            *slot = (k.as_str(), v);
        }
        if len > 1
            && !stack[..len]
                .windows(2)
                .all(|w| w[0].0.as_bytes() <= w[1].0.as_bytes())
        {
            stack[..len].sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        }
        for &(key, value) in &stack[..len] {
            validate_keyword(key, value, depth, state)?;
        }
    } else {
        let mut entries: Vec<(&'a str, &'a Value)> =
            map.iter().map(|(k, v)| (k.as_str(), v)).collect();
        entries.sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        for (key, value) in entries {
            validate_keyword(key, value, depth, state)?;
        }
    }
    Ok(())
}

fn validate_keyword<'a>(
    key: &'a str,
    value: &'a Value,
    depth: usize,
    state: &mut ValidationState<'a>,
) -> Result<(), SchemaRefusal> {
    state.path.push(PathSeg::Key(key));
    let res = match key {
        // Core.
        "type" => check_type(value, state),
        "const" => Ok(()), // any JSON value is a legal constant
        "enum" => {
            let Some(items) = value.as_array() else {
                return Err(state.refuse(key, "must be an array of values"));
            };
            if items.is_empty() {
                return Err(state.refuse(key, "must not be empty"));
            }
            Ok(())
        }
        "anyOf" | "allOf" => {
            let subs = non_empty_schema_array(value, key, state)?;
            for (index, sub) in subs.iter().enumerate() {
                state.path.push(PathSeg::Index(index));
                let r = validate_schema(sub, depth + 1, key, state);
                state.path.pop();
                r?;
            }
            Ok(())
        }
        "$ref" => check_ref(value, depth, state),
        "$defs" | "definitions" | "properties" | "patternProperties" => {
            let Some(entries) = value.as_object() else {
                return Err(state.refuse(key, "must be an object of schemas"));
            };
            for (name, sub) in entries {
                state.path.push(PathSeg::Key(name.as_str()));
                let r = validate_schema(sub, depth + 1, key, state);
                state.path.pop();
                r?;
            }
            Ok(())
        }

        // Object.
        "required" => check_required(value, state),
        "additionalProperties" => check_schema_or_bool(value, depth, key, state),
        "minProperties" | "maxProperties" => check_count(value, key, state),

        // Array.
        "items" => check_items(value, depth, key, state),
        "prefixItems" => {
            let Some(items) = value.as_array() else {
                return Err(state.refuse(key, "must be an array of schemas (a tuple prefix)"));
            };
            for (index, sub) in items.iter().enumerate() {
                state.path.push(PathSeg::Index(index));
                let r = validate_schema(sub, depth + 1, key, state);
                state.path.pop();
                r?;
            }
            Ok(())
        }
        "additionalItems" => check_schema_or_bool(value, depth, key, state),
        "minItems" | "maxItems" => check_count(value, key, state),

        // String.
        "minLength" | "maxLength" => check_count(value, key, state),
        "pattern" => {
            if !value.is_string() {
                return Err(state.refuse(key, "must be a regular-expression string"));
            }
            Ok(())
        }
        "format" => check_format(value, state),

        // Number.
        "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" => {
            if !value.is_number() {
                return Err(state.refuse(key, "must be a number"));
            }
            Ok(())
        }
        "multipleOf" => match value.as_f64() {
            Some(step) if step.is_finite() && step > 0.0 => Ok(()),
            _ => Err(state.refuse(key, "must be a positive, finite number")),
        },

        // Annotations: accepted and ignored by generation.
        "$schema" | "$id" | "id" | "$anchor" | "$comment" | "title" | "description" | "default"
        | "examples" | "readOnly" | "writeOnly" | "contentMediaType" | "contentEncoding" => Ok(()),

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
    state.path.pop();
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

fn check_type(value: &Value, state: &ValidationState<'_>) -> Result<(), SchemaRefusal> {
    let ok = match value {
        Value::String(name) => type_bit(name).is_some(),
        Value::Array(items) => {
            let mut mask = 0u8;
            let mut valid = !items.is_empty();
            for item in items {
                let Some(bit) = item.as_str().and_then(type_bit) else {
                    valid = false;
                    break;
                };
                if (mask & bit) != 0 {
                    valid = false;
                    break;
                }
                mask |= bit;
            }
            valid
        }
        _ => false,
    };
    if ok {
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

fn check_required(value: &Value, state: &ValidationState<'_>) -> Result<(), SchemaRefusal> {
    let Some(names) = value.as_array() else {
        return Err(state.refuse("required", "must be an array of strings"));
    };
    if names.len() <= 16 {
        let mut seen = [""; 16];
        for (count, item) in names.iter().enumerate() {
            let Some(name) = item.as_str() else {
                return Err(state.refuse("required", "must contain only strings"));
            };
            if seen[..count].contains(&name) {
                return Err(state.refuse("required", "must not repeat a property name"));
            }
            seen[count] = name;
        }
        return Ok(());
    }
    let mut seen: Vec<&str> = Vec::with_capacity(names.len());
    for item in names {
        let Some(name) = item.as_str() else {
            return Err(state.refuse("required", "must contain only strings"));
        };
        seen.push(name);
    }
    let len = seen.len();
    seen.sort_unstable();
    seen.dedup();
    if seen.len() != len {
        return Err(state.refuse("required", "must not repeat a property name"));
    }
    Ok(())
}

fn check_count(
    value: &Value,
    keyword: &str,
    state: &ValidationState<'_>,
) -> Result<(), SchemaRefusal> {
    if value.as_u64().is_some() {
        Ok(())
    } else {
        Err(state.refuse(keyword, "must be a non-negative integer"))
    }
}

fn check_format(value: &Value, state: &ValidationState<'_>) -> Result<(), SchemaRefusal> {
    let Some(name) = value.as_str() else {
        return Err(state.refuse("format", "must be a string"));
    };
    if KNOWN_FORMATS.contains(&name) {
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
    depth: usize,
    keyword: &str,
    state: &mut ValidationState<'a>,
) -> Result<(), SchemaRefusal> {
    match value {
        Value::Bool(_) => Ok(()),
        Value::Object(_) => validate_schema(value, depth + 1, keyword, state),
        other => Err(state.refuse(
            keyword,
            format!("must be a boolean or a schema, found {}", json_kind(other)),
        )),
    }
}

/// `items`: a single schema, a tuple array of schemas, or a boolean.
fn check_items<'a>(
    value: &'a Value,
    depth: usize,
    keyword: &str,
    state: &mut ValidationState<'a>,
) -> Result<(), SchemaRefusal> {
    match value {
        Value::Bool(_) | Value::Object(_) => validate_schema(value, depth + 1, keyword, state),
        Value::Array(items) => {
            for (index, sub) in items.iter().enumerate() {
                state.path.push(PathSeg::Index(index));
                let r = validate_schema(sub, depth + 1, keyword, state);
                state.path.pop();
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
    state: &mut ValidationState<'a>,
) -> Result<(), SchemaRefusal> {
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
    state.refs.push(reference);
    let result = validate_schema(target, depth + 1, "$ref", state);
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
        // (the earlier checker measured ~33 s debug). The work counter makes the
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
                    let mut out = Map::new();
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
        let mut big_props = Map::new();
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
}
