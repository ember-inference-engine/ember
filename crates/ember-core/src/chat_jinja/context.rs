//! Direct `minijinja::value::Object` context and bounded LRU cache for parsed
//! chat-template `tools` definitions.
//!
//! Shipped Qwen 3.8 and GLM 5.3 templates evaluate `tools` on every turn of a
//! conversation via `tool | tojson` or `tool.items()` + `v | tojson`. Caching
//! the compiled `Value` tree per exact `tools` slice (preserving object key
//! order and integer/float distinction) avoids rebuilding hundreds of nested
//! maps per render, precomputes exact `ContentBudget` Display bounds once, and
//! memoizes default `tojson` and `.items()` outputs behind lock-free
//! `OnceLock`s.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, OnceLock};

use minijinja::value::{Enumerator, Kwargs, Object, ObjectExt, ObjectRepr, Value};
use serde_json::Value as Json;

use crate::chat::{Message, RenderOptions};

use super::render_cache::{CachedMsg, MessagesSeqObj};
use super::{
    debug_string_len, write_cached_map, write_cached_seq, write_slice_map, ChatFamily,
    LimitedOutput, ValidatedToolArgs, DEFAULT_JSON_FMT, MAX_RENDER_OUTPUT_BYTES,
    MAX_VALUE_ELEMENTS, MAX_VALUE_NESTING, VALUE_STRUCTURE_BYTES,
};

/// Maximum distinct `tools` lists retained per compiled `JinjaChatTemplate`.
pub(super) const TOOLS_CACHE_CAPACITY: usize = 32;
/// Maximum JSON nesting depth accepted into the `tools` cache (well below
/// `MAX_TOJSON_NESTING` so recursive hashing/construction stays stack-safe).
const MAX_CACHED_JSON_DEPTH: usize = 64;
/// Maximum JSON nodes in a cached `tools` slice.
const MAX_CACHED_TOOLS_NODES: usize = 16_384;
/// Maximum total string bytes in a cached `tools` slice.
const MAX_CACHED_TOOLS_BYTES: usize = 256 * 1024;
/// Maps larger than this build an O(1) key-index table once when cached;
/// smaller maps scan their contiguous entry slice directly in L1 cache.
const MAP_INDEX_THRESHOLD: usize = 12;

/// Exact `ContentBudget` Display-mode cost of a `CachedJsonMap` or
/// `CachedJsonSeq` subtree. Matches `ContentBudget::charge_value` byte-for-byte
/// and element-for-element; `None` on a node forces the live iterative walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CachedDisplayBounds {
    pub(super) bytes: usize,
    pub(super) elements: usize,
    pub(super) max_rel_depth: usize,
}

/// Pre-materialized `[key, value]` pair iterable matching
/// `minijinja::filters::items` (`ObjectRepr::Iterable`, exact `len`, `<iterator>`
/// Debug spelling) without re-allocating `[k, v]` arrays on every render.
struct CachedItemsObj(Box<[Value]>);

impl fmt::Debug for CachedItemsObj {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("<iterator>").finish()
    }
}

impl Object for CachedItemsObj {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Iterable
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        self.mapped_enumerator(|this| Box::new(this.0.iter().cloned()))
    }

    fn enumerator_len(self: &Arc<Self>) -> Option<usize> {
        Some(self.0.len())
    }
}

/// Direct `.items()` iterable over a `JsonMapObj`, avoiding the nested
/// `make_object_iterable` + `try_iter_pairs` double-boxing.
pub(super) struct JsonMapItemsObj(pub(super) Arc<JsonMapObj>);

impl fmt::Debug for JsonMapItemsObj {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("<iterator>").finish()
    }
}

impl Object for JsonMapItemsObj {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Iterable
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        self.mapped_enumerator(|this| {
            Box::new(
                this.0
                    .entries
                    .iter()
                    .map(|(k, v)| Value::from([k.clone(), v.clone()])),
            )
        })
    }

    fn enumerator_len(self: &Arc<Self>) -> Option<usize> {
        Some(self.0.entries.len())
    }
}

/// Immutable cached JSON object exposed directly to minijinja.
#[derive(Debug)]
pub(super) struct CachedJsonMap {
    pub(super) entries: Box<[(Value, Value)]>,
    index: Option<HashMap<String, usize>>,
    pub(super) display_bounds: Option<CachedDisplayBounds>,
    default_tojson: OnceLock<Option<Value>>,
    cached_items: OnceLock<Value>,
    cached_dictsort: OnceLock<Option<Value>>,
}

impl CachedJsonMap {
    pub(super) fn default_tojson_value(&self) -> Option<Value> {
        self.default_tojson
            .get_or_init(|| {
                let mut out = LimitedOutput::with_capacity(256, MAX_RENDER_OUTPUT_BYTES);
                write_cached_map(self, &DEFAULT_JSON_FMT, 0, &mut out).ok()?;
                let text = std::str::from_utf8(&out.bytes).ok()?;
                Some(Value::from(text))
            })
            .clone()
    }

    pub(super) fn cached_items_value(&self) -> Value {
        self.cached_items
            .get_or_init(|| {
                let pairs: Box<[Value]> = self
                    .entries
                    .iter()
                    .map(|(k, v)| Value::from([k.clone(), v.clone()]))
                    .collect();
                Value::from_object(CachedItemsObj(pairs))
            })
            .clone()
    }

    pub(super) fn cached_dictsort_value(&self, value: &Value) -> Option<Value> {
        self.cached_dictsort
            .get_or_init(|| {
                minijinja::filters::dictsort(
                    value,
                    Kwargs::from_iter(std::iter::empty::<(&str, Value)>()),
                )
                .ok()
            })
            .clone()
    }
}

impl Object for CachedJsonMap {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Map
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        self.get_value_by_str(key.as_str()?)
    }

    fn get_value_by_str(self: &Arc<Self>, key: &str) -> Option<Value> {
        if let Some(index) = &self.index {
            let &pos = index.get(key)?;
            return Some(self.entries[pos].1.clone());
        }
        for (k, v) in &self.entries {
            if k.as_str() == Some(key) {
                return Some(v.clone());
            }
        }
        None
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        self.mapped_rev_key_value_enumerator(|this| {
            Box::new(this.entries.iter().map(|(k, v)| (k.clone(), v.clone())))
        })
    }

    fn enumerator_len(self: &Arc<Self>) -> Option<usize> {
        Some(self.entries.len())
    }

    fn is_true(self: &Arc<Self>) -> bool {
        !self.entries.is_empty()
    }
}

/// Immutable cached JSON array exposed directly to minijinja.
#[derive(Debug)]
pub(super) struct CachedJsonSeq {
    pub(super) items: Box<[Value]>,
    pub(super) display_bounds: Option<CachedDisplayBounds>,
    default_tojson: OnceLock<Option<Value>>,
}

impl CachedJsonSeq {
    pub(super) fn default_tojson_value(&self) -> Option<Value> {
        self.default_tojson
            .get_or_init(|| {
                let mut out = LimitedOutput::with_capacity(256, MAX_RENDER_OUTPUT_BYTES);
                write_cached_seq(self, &DEFAULT_JSON_FMT, 0, &mut out).ok()?;
                let text = std::str::from_utf8(&out.bytes).ok()?;
                Some(Value::from(text))
            })
            .clone()
    }
}

impl Object for CachedJsonSeq {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Seq
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        self.items.get(key.as_usize()?).cloned()
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Seq(self.items.len())
    }

    fn enumerator_len(self: &Arc<Self>) -> Option<usize> {
        Some(self.items.len())
    }

    fn is_true(self: &Arc<Self>) -> bool {
        !self.items.is_empty()
    }
}

/// Lean JSON object for per-request `tool_call.arguments` without
/// `serde::Serialize` or `IndexMap` construction overhead, carrying precomputed
/// `ContentBudget` Display bounds and lock-free `OnceLock` caches for default
/// `tojson`, `.items()`, and default `| dictsort` so reused Turn N->N+1
/// message prefixes hit O(1) memoized values across the conversation.
#[derive(Debug)]
pub(super) struct JsonMapObj {
    pub(super) entries: Box<[(Value, Value)]>,
    pub(super) display_bounds: Option<CachedDisplayBounds>,
    default_tojson: OnceLock<Option<Value>>,
    cached_items: OnceLock<Value>,
    cached_dictsort: OnceLock<Option<Value>>,
}

impl JsonMapObj {
    pub(super) fn default_tojson_value(&self) -> Option<Value> {
        self.default_tojson
            .get_or_init(|| {
                let mut out = LimitedOutput::with_capacity(128, MAX_RENDER_OUTPUT_BYTES);
                write_slice_map(&self.entries, &DEFAULT_JSON_FMT, 0, &mut out).ok()?;
                let text = std::str::from_utf8(&out.bytes).ok()?;
                Some(Value::from(text))
            })
            .clone()
    }

    pub(super) fn cached_items_value(&self) -> Value {
        self.cached_items
            .get_or_init(|| {
                let pairs: Box<[Value]> = self
                    .entries
                    .iter()
                    .map(|(k, v)| Value::from([k.clone(), v.clone()]))
                    .collect();
                Value::from_object(CachedItemsObj(pairs))
            })
            .clone()
    }

    pub(super) fn cached_dictsort_value(&self, value: &Value) -> Option<Value> {
        self.cached_dictsort
            .get_or_init(|| {
                minijinja::filters::dictsort(
                    value,
                    Kwargs::from_iter(std::iter::empty::<(&str, Value)>()),
                )
                .ok()
            })
            .clone()
    }
}

impl Object for JsonMapObj {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Map
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        self.get_value_by_str(key.as_str()?)
    }

    fn get_value_by_str(self: &Arc<Self>, key: &str) -> Option<Value> {
        for (k, v) in &self.entries {
            if k.as_str() == Some(key) {
                return Some(v.clone());
            }
        }
        None
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        self.mapped_rev_key_value_enumerator(|this| {
            Box::new(this.entries.iter().map(|(k, v)| (k.clone(), v.clone())))
        })
    }

    fn enumerator_len(self: &Arc<Self>) -> Option<usize> {
        Some(self.entries.len())
    }

    fn is_true(self: &Arc<Self>) -> bool {
        !self.entries.is_empty()
    }
}

/// Extract precomputed Display-mode `ContentBudget` bounds from a cached JSON
/// container if present.
#[inline]
pub(super) fn cached_display_bounds(value: &Value) -> Option<CachedDisplayBounds> {
    let obj = value.as_object()?;
    if let Some(map) = obj.downcast_ref::<CachedJsonMap>() {
        return map.display_bounds;
    }
    if let Some(map) = obj.downcast_ref::<JsonMapObj>() {
        return map.display_bounds;
    }
    if let Some(seq) = obj.downcast_ref::<CachedJsonSeq>() {
        return seq.display_bounds;
    }
    None
}

/// Return the memoized default `tojson` string `Value` for a cached JSON
/// container if available.
#[inline]
pub(super) fn cached_default_tojson(value: &Value) -> Option<Value> {
    let obj = value.as_object()?;
    if let Some(map) = obj.downcast_ref::<CachedJsonMap>() {
        return map.default_tojson_value();
    }
    if let Some(map) = obj.downcast_ref::<JsonMapObj>() {
        return map.default_tojson_value();
    }
    if let Some(seq) = obj.downcast_ref::<CachedJsonSeq>() {
        return seq.default_tojson_value();
    }
    None
}

// ---------------------------------------------------------------------------
// Lossless order-preserving canonical JSON encoding and bounded LRU tools cache
// ---------------------------------------------------------------------------

const TAG_NULL: u8 = 0x00;
const TAG_FALSE: u8 = 0x01;
const TAG_TRUE: u8 = 0x02;
const TAG_U64: u8 = 0x03;
const TAG_I64: u8 = 0x04;
const TAG_F64: u8 = 0x05;
const TAG_NUM_STR: u8 = 0x06;
const TAG_ABSENT: u8 = 0x07;
/// Arrays with 0..=14 elements encode their length in the low nibble; longer
/// arrays emit `TAG_ARRAY_LONG` followed by a 4-byte LE `u32` length.
const TAG_ARRAY_BASE: u8 = 0x10;
const TAG_ARRAY_MAX_INLINE: usize = 14;
const TAG_ARRAY_LONG: u8 = 0x1f;
/// Objects with 0..=14 entries encode their length in the low nibble; longer
/// objects emit `TAG_OBJECT_LONG` followed by a 4-byte LE `u32` length.
const TAG_OBJECT_BASE: u8 = 0x20;
const TAG_OBJECT_MAX_INLINE: usize = 14;
const TAG_OBJECT_LONG: u8 = 0x2f;
/// Strings of 0..=190 bytes encode their length directly in `0x40..=0xfe`;
/// longer strings emit `TAG_STR_LONG` followed by a 4-byte LE `u32` length.
const TAG_STR_BASE: u8 = 0x40;
const TAG_STR_MAX_INLINE: usize = 190;
const TAG_STR_LONG: u8 = 0xff;

struct KeyEncoder {
    buf: Vec<u8>,
    nodes: usize,
    str_bytes: usize,
}

impl KeyEncoder {
    fn new(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            nodes: 0,
            str_bytes: 0,
        }
    }

    #[inline]
    fn put_u32(&mut self, v: usize) -> bool {
        let Ok(v) = u32::try_from(v) else {
            return false;
        };
        self.buf.extend_from_slice(&v.to_le_bytes());
        true
    }

    #[inline]
    fn put_short_len(&mut self, v: usize) -> bool {
        if v < 0xff {
            self.buf.push(v as u8);
            true
        } else {
            self.buf.push(0xff);
            self.put_u32(v)
        }
    }

    #[inline]
    fn put_key_str(&mut self, s: &str) -> bool {
        self.str_bytes = self.str_bytes.saturating_add(s.len());
        if self.str_bytes > MAX_CACHED_TOOLS_BYTES {
            return false;
        }
        if !self.put_short_len(s.len()) {
            return false;
        }
        self.buf.extend_from_slice(s.as_bytes());
        true
    }

    #[inline]
    fn put_str_val(&mut self, s: &str) -> bool {
        self.str_bytes = self.str_bytes.saturating_add(s.len());
        if self.str_bytes > MAX_CACHED_TOOLS_BYTES {
            return false;
        }
        let bytes = s.as_bytes();
        if bytes.len() <= TAG_STR_MAX_INLINE {
            self.buf.push(TAG_STR_BASE + bytes.len() as u8);
        } else {
            self.buf.push(TAG_STR_LONG);
            if !self.put_u32(bytes.len()) {
                return false;
            }
        }
        self.buf.extend_from_slice(bytes);
        true
    }

    fn encode_json(&mut self, value: &Json, depth: usize) -> bool {
        if depth > MAX_CACHED_JSON_DEPTH {
            return false;
        }
        self.nodes = self.nodes.saturating_add(1);
        if self.nodes > MAX_CACHED_TOOLS_NODES {
            return false;
        }
        match value {
            Json::Null => self.buf.push(TAG_NULL),
            Json::Bool(false) => self.buf.push(TAG_FALSE),
            Json::Bool(true) => self.buf.push(TAG_TRUE),
            Json::Number(n) => {
                // Distinguish unsigned int, signed int, and IEEE-754 float bit
                // pattern so `1`, `1.0`, `0.0`, and `-0.0` never alias.
                if let Some(u) = n.as_u64() {
                    self.buf.push(TAG_U64);
                    self.buf.extend_from_slice(&u.to_le_bytes());
                } else if let Some(i) = n.as_i64() {
                    self.buf.push(TAG_I64);
                    self.buf.extend_from_slice(&i.to_le_bytes());
                } else if let Some(f) = n.as_f64() {
                    self.buf.push(TAG_F64);
                    self.buf.extend_from_slice(&f.to_bits().to_le_bytes());
                } else {
                    self.buf.push(TAG_NUM_STR);
                    if !self.put_key_str(&n.to_string()) {
                        return false;
                    }
                }
            }
            Json::String(s) => {
                if !self.put_str_val(s) {
                    return false;
                }
            }
            Json::Array(items) => {
                if items.len() <= TAG_ARRAY_MAX_INLINE {
                    self.buf.push(TAG_ARRAY_BASE + items.len() as u8);
                } else {
                    self.buf.push(TAG_ARRAY_LONG);
                    if !self.put_u32(items.len()) {
                        return false;
                    }
                }
                for item in items {
                    if !self.encode_json(item, depth + 1) {
                        return false;
                    }
                }
            }
            Json::Object(map) => {
                if map.len() <= TAG_OBJECT_MAX_INLINE {
                    self.buf.push(TAG_OBJECT_BASE + map.len() as u8);
                } else {
                    self.buf.push(TAG_OBJECT_LONG);
                    if !self.put_u32(map.len()) {
                        return false;
                    }
                }
                for (k, v) in map {
                    if !self.put_key_str(k) {
                        return false;
                    }
                    if !self.encode_json(v, depth + 1) {
                        return false;
                    }
                }
            }
        }
        true
    }
}

pub(crate) fn encode_json_slice(tools: &[Json]) -> Option<Vec<u8>> {
    let mut enc = KeyEncoder::new(tools.len().saturating_mul(512).min(64 * 1024));
    if !enc.put_u32(tools.len()) {
        return None;
    }
    for tool in tools {
        if !enc.encode_json(tool, 1) {
            return None;
        }
    }
    Some(enc.buf)
}

#[inline(always)]
fn bytes_eq_fast(a: &[u8], b: &[u8]) -> bool {
    debug_assert_eq!(a.len(), b.len());
    let len = a.len();
    if len <= 16 {
        if len >= 8 {
            let head_a = u64::from_ne_bytes(a[..8].try_into().unwrap());
            let head_b = u64::from_ne_bytes(b[..8].try_into().unwrap());
            let tail_a = u64::from_ne_bytes(a[len - 8..].try_into().unwrap());
            let tail_b = u64::from_ne_bytes(b[len - 8..].try_into().unwrap());
            return (head_a ^ head_b) | (tail_a ^ tail_b) == 0;
        }
        if len >= 4 {
            let head_a = u32::from_ne_bytes(a[..4].try_into().unwrap());
            let head_b = u32::from_ne_bytes(b[..4].try_into().unwrap());
            let tail_a = u32::from_ne_bytes(a[len - 4..].try_into().unwrap());
            let tail_b = u32::from_ne_bytes(b[len - 4..].try_into().unwrap());
            return (head_a ^ head_b) | (tail_a ^ tail_b) == 0;
        }
        if len >= 2 {
            let head_a = u16::from_ne_bytes(a[..2].try_into().unwrap());
            let head_b = u16::from_ne_bytes(b[..2].try_into().unwrap());
            let tail_a = u16::from_ne_bytes(a[len - 2..].try_into().unwrap());
            let tail_b = u16::from_ne_bytes(b[len - 2..].try_into().unwrap());
            return (head_a ^ head_b) | (tail_a ^ tail_b) == 0;
        }
        return len == 0 || a[0] == b[0];
    }
    a == b
}

#[inline(always)]
fn extract_serving_tool<'a>(tool: &'a Json) -> Option<(&'a str, &'a str, Option<&'a Json>, bool)> {
    let obj = tool.as_object()?;
    let mut function = None;
    let mut defer_loading = false;
    for (k, v) in obj {
        match k.as_bytes() {
            b"function" => function = v.as_object(),
            b"defer_loading" => {
                if v.as_bool() == Some(true) {
                    defer_loading = true;
                }
            }
            _ => {}
        }
    }
    let function = function?;
    let mut name: Option<&'a str> = None;
    let mut description: &'a str = "";
    let mut parameters: Option<&'a Json> = None;
    for (k, v) in function {
        match k.as_bytes() {
            b"name" => name = v.as_str(),
            b"description" => {
                if let Some(s) = v.as_str() {
                    description = s;
                }
            }
            b"parameters" => parameters = Some(v),
            b"defer_loading" => {
                if v.as_bool() == Some(true) {
                    defer_loading = true;
                }
            }
            _ => {}
        }
    }
    Some((name?, description, parameters, defer_loading))
}

/// Canonical lossless encoding of the exact serving-tool projection consumed by
/// `dsml::append_serving_tool`: `(defer_loading, function.name,
/// function.description_or_empty, function.parameters)`. Returns `None` if any
/// tool lacks the required object / `function` / string `name` or exceeds the
/// cache node/byte/depth caps.
pub(crate) fn encode_serving_tools_key(tools: &[Json]) -> Option<Vec<u8>> {
    let mut enc = KeyEncoder::new(tools.len().saturating_mul(512).min(64 * 1024));
    if !enc.put_u32(tools.len()) {
        return None;
    }
    for tool in tools {
        let (name, description, parameters, defer_loading) = extract_serving_tool(tool)?;
        enc.buf
            .push(if defer_loading { TAG_TRUE } else { TAG_FALSE });
        if !enc.put_key_str(name) || !enc.put_key_str(description) {
            return None;
        }
        match parameters {
            None => enc.buf.push(TAG_ABSENT),
            Some(params) => {
                if !enc.encode_json(params, 1) {
                    return None;
                }
            }
        }
    }
    Some(enc.buf)
}

#[inline(always)]
fn consume_u32(cur: &[u8]) -> Option<(usize, &[u8])> {
    if cur.len() < 4 {
        return None;
    }
    let (head, rest) = cur.split_at(4);
    Some((
        u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize,
        rest,
    ))
}

#[inline(always)]
fn consume_u64(cur: &[u8]) -> Option<(u64, &[u8])> {
    if cur.len() < 8 {
        return None;
    }
    let (head, rest) = cur.split_at(8);
    Some((
        u64::from_le_bytes([
            head[0], head[1], head[2], head[3], head[4], head[5], head[6], head[7],
        ]),
        rest,
    ))
}

#[inline(always)]
fn consume_key_str<'a>(cur: &'a [u8], expected: &str) -> Option<&'a [u8]> {
    let bytes = expected.as_bytes();
    let (&first, rest) = cur.split_first()?;
    let (len, rest) = if first < 0xff {
        (usize::from(first), rest)
    } else {
        consume_u32(rest)?
    };
    if len != bytes.len() || rest.len() < len {
        return None;
    }
    let (head, tail) = rest.split_at(len);
    bytes_eq_fast(head, bytes).then_some(tail)
}

#[inline(always)]
fn consume_str_val<'a>(cur: &'a [u8], expected: &str) -> Option<&'a [u8]> {
    let bytes = expected.as_bytes();
    let (&tag, rest) = cur.split_first()?;
    let rest = if bytes.len() <= TAG_STR_MAX_INLINE {
        if tag != TAG_STR_BASE + bytes.len() as u8 {
            return None;
        }
        rest
    } else {
        if tag != TAG_STR_LONG {
            return None;
        }
        let (len, after) = consume_u32(rest)?;
        if len != bytes.len() {
            return None;
        }
        after
    };
    if rest.len() < bytes.len() {
        return None;
    }
    let (head, tail) = rest.split_at(bytes.len());
    bytes_eq_fast(head, bytes).then_some(tail)
}

#[inline(always)]
fn consume_leaf_or_recurse<'a>(cur: &'a [u8], value: &Json, depth: usize) -> Option<&'a [u8]> {
    match value {
        Json::String(s) => consume_str_val(cur, s),
        Json::Bool(b) => {
            let (&tag, rest) = cur.split_first()?;
            (tag == if *b { TAG_TRUE } else { TAG_FALSE }).then_some(rest)
        }
        Json::Null => {
            let (&tag, rest) = cur.split_first()?;
            (tag == TAG_NULL).then_some(rest)
        }
        Json::Number(n) => {
            let (&tag, rest) = cur.split_first()?;
            if let Some(u) = n.as_u64() {
                if tag != TAG_U64 {
                    return None;
                }
                let (v, tail) = consume_u64(rest)?;
                (v == u).then_some(tail)
            } else if let Some(i) = n.as_i64() {
                if tag != TAG_I64 {
                    return None;
                }
                let (v, tail) = consume_u64(rest)?;
                (v == i as u64).then_some(tail)
            } else if let Some(f) = n.as_f64() {
                if tag != TAG_F64 {
                    return None;
                }
                let (v, tail) = consume_u64(rest)?;
                (v == f.to_bits()).then_some(tail)
            } else if tag == TAG_NUM_STR {
                consume_key_str(rest, &n.to_string())
            } else {
                None
            }
        }
        Json::Array(_) | Json::Object(_) => match_encoded_json(cur, value, depth),
    }
}

/// Streaming single-pass match of a live `serde_json::Value` against a
/// contiguous canonical byte slice. Passes the cursor in registers (`&[u8] ->
/// Option<&[u8]>`) and inlines leaf scalars/strings inside container loops so
/// 85%+ of JSON schema nodes avoid recursive function calls.
fn match_encoded_json<'a>(cur: &'a [u8], value: &Json, depth: usize) -> Option<&'a [u8]> {
    if depth > MAX_CACHED_JSON_DEPTH {
        return None;
    }
    match value {
        Json::Array(items) => {
            let (&tag, rest) = cur.split_first()?;
            let mut rest = if items.len() <= TAG_ARRAY_MAX_INLINE {
                if tag != TAG_ARRAY_BASE + items.len() as u8 {
                    return None;
                }
                rest
            } else {
                if tag != TAG_ARRAY_LONG {
                    return None;
                }
                let (len, after) = consume_u32(rest)?;
                if len != items.len() {
                    return None;
                }
                after
            };
            let next_depth = depth + 1;
            if next_depth > MAX_CACHED_JSON_DEPTH && !items.is_empty() {
                return None;
            }
            for item in items {
                rest = consume_leaf_or_recurse(rest, item, next_depth)?;
            }
            Some(rest)
        }
        Json::Object(map) => {
            let (&tag, rest) = cur.split_first()?;
            let mut rest = if map.len() <= TAG_OBJECT_MAX_INLINE {
                if tag != TAG_OBJECT_BASE + map.len() as u8 {
                    return None;
                }
                rest
            } else {
                if tag != TAG_OBJECT_LONG {
                    return None;
                }
                let (len, after) = consume_u32(rest)?;
                if len != map.len() {
                    return None;
                }
                after
            };
            let next_depth = depth + 1;
            if next_depth > MAX_CACHED_JSON_DEPTH && !map.is_empty() {
                return None;
            }
            for (k, v) in map {
                rest = consume_key_str(rest, k)?;
                rest = consume_leaf_or_recurse(rest, v, next_depth)?;
            }
            Some(rest)
        }
        _ => consume_leaf_or_recurse(cur, value, depth),
    }
}

pub(crate) fn match_encoded_slice(tools: &[Json], cur: &[u8]) -> bool {
    let Some((len, mut rest)) = consume_u32(cur) else {
        return false;
    };
    if len != tools.len() {
        return false;
    }
    for tool in tools {
        let Some(next) = match_encoded_json(rest, tool, 1) else {
            return false;
        };
        rest = next;
    }
    rest.is_empty()
}

/// Zero-allocation streaming match of a live serving `tools` slice against an
/// [`encode_serving_tools_key`] buffer (zero `IndexMap` SipHash lookups).
pub(crate) fn match_serving_tools_key(tools: &[Json], cur: &[u8]) -> bool {
    let Some((len, mut rest)) = consume_u32(cur) else {
        return false;
    };
    if len != tools.len() {
        return false;
    }
    for tool in tools {
        let Some((name, description, parameters, defer_loading)) = extract_serving_tool(tool)
        else {
            return false;
        };
        let Some((&defer_tag, after_defer)) = rest.split_first() else {
            return false;
        };
        if defer_tag != if defer_loading { TAG_TRUE } else { TAG_FALSE } {
            return false;
        }
        let Some(after_name) = consume_key_str(after_defer, name) else {
            return false;
        };
        let Some(after_desc) = consume_key_str(after_name, description) else {
            return false;
        };
        rest = match parameters {
            None => {
                let Some((&tag, tail)) = after_desc.split_first() else {
                    return false;
                };
                if tag != TAG_ABSENT {
                    return false;
                }
                tail
            }
            Some(params) => {
                let Some(tail) = match_encoded_json(after_desc, params, 1) else {
                    return false;
                };
                tail
            }
        };
    }
    rest.is_empty()
}

/// O(1)-per-tool zero-SipHash structural pre-filter fingerprint for multi-menu
/// caches (`ToolsValueCache` and `dsml::ToolCache`). Exact match is always
/// verified via [`match_encoded_slice`] or [`match_serving_tools_key`].
#[inline]
fn mix_u64(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(0x1000_0000_01b3)
}

pub(crate) fn serving_tools_quick_sig(tools: &[Json]) -> Option<u64> {
    let mut h = mix_u64(0xcbf2_9ce4_8422_2325, tools.len() as u64);
    for tool in tools {
        let (name, description, parameters, defer_loading) = extract_serving_tool(tool)?;
        h = mix_u64(h, u64::from(defer_loading));
        h = mix_u64(h, hash_bytes(name.as_bytes()));
        h = mix_u64(h, description.len() as u64);
        let param_hint = match parameters {
            None => 0u64,
            Some(Json::Object(map)) => {
                let mut props = 0usize;
                let mut req = 0usize;
                for (k, v) in map {
                    match k.as_str() {
                        "properties" => {
                            props = v.as_object().map_or(0, serde_json::Map::len);
                        }
                        "required" => {
                            req = v.as_array().map_or(0, Vec::len);
                        }
                        _ => {}
                    }
                }
                1u64 | ((map.len() as u64) << 4) | ((props as u64) << 16) | ((req as u64) << 32)
            }
            Some(_) => 2u64,
        };
        h = mix_u64(h, param_hint);
    }
    Some(h)
}

fn tools_quick_sig(tools: &[Json]) -> u64 {
    let mut h = mix_u64(0xcbf2_9ce4_8422_2325, tools.len() as u64);
    for tool in tools {
        match tool.as_object() {
            Some(obj) => {
                h = mix_u64(h, obj.len() as u64);
                for (k, v) in obj {
                    match k.as_str() {
                        "type" => {
                            if let Some(kind) = v.as_str() {
                                h = mix_u64(h, hash_bytes(kind.as_bytes()));
                            }
                        }
                        "name" => {
                            if let Some(name) = v.as_str() {
                                h = mix_u64(h, hash_bytes(name.as_bytes()));
                            }
                        }
                        "function" => {
                            if let Some(func) = v.as_object() {
                                h = mix_u64(h, func.len() as u64);
                                for (fk, fv) in func {
                                    match fk.as_str() {
                                        "name" => {
                                            if let Some(name) = fv.as_str() {
                                                h = mix_u64(h, hash_bytes(name.as_bytes()));
                                            }
                                        }
                                        "description" => {
                                            if let Some(desc) = fv.as_str() {
                                                h = mix_u64(h, desc.len() as u64);
                                            }
                                        }
                                        "parameters" => {
                                            if let Some(params) = fv.as_object() {
                                                let mut props = 0usize;
                                                for (pk, pv) in params {
                                                    if pk == "properties" {
                                                        props = pv
                                                            .as_object()
                                                            .map_or(0, serde_json::Map::len);
                                                        break;
                                                    }
                                                }
                                                h = mix_u64(
                                                    h,
                                                    ((params.len() as u64) << 16) | (props as u64),
                                                );
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            None => {
                h = mix_u64(h, 0x9e37_79b9_7f4a_7c15);
            }
        }
    }
    h
}

pub(super) fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let w = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        h ^= w;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        h ^= u64::from_le_bytes(tail);
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h ^ (bytes.len() as u64)
}

fn json_scalar_to_value(value: &Json) -> Value {
    match value {
        Json::Null => Value::from(()),
        Json::Bool(b) => Value::from(*b),
        Json::Number(n) => {
            if let Some(u) = n.as_u64() {
                Value::from(u)
            } else if let Some(i) = n.as_i64() {
                Value::from(i)
            } else if let Some(f) = n.as_f64() {
                Value::from(f)
            } else {
                Value::from_serialize(n)
            }
        }
        Json::String(s) => Value::from(s.as_str()),
        Json::Array(_) | Json::Object(_) => unreachable!("non-scalar JSON"),
    }
}

/// Build a cached `Value` tree from a JSON value while computing exact
/// Display-mode `ContentBudget` bounds for every map and sequence node.
fn build_cached_json(value: &Json) -> (Value, Option<CachedDisplayBounds>) {
    match value {
        Json::Null | Json::Bool(_) | Json::Number(_) | Json::String(_) => {
            (json_scalar_to_value(value), None)
        }
        Json::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            let mut bytes = Some(2usize);
            let mut elements = Some(0usize);
            let mut max_rel_depth = 0usize;
            for item in items {
                elements = elements
                    .and_then(|e| e.checked_add(1))
                    .filter(|&e| e <= MAX_VALUE_ELEMENTS);
                bytes = bytes
                    .and_then(|b| b.checked_add(VALUE_STRUCTURE_BYTES))
                    .filter(|&b| b <= MAX_RENDER_OUTPUT_BYTES);
                match item {
                    Json::String(s) => {
                        let slen = debug_string_len(s);
                        bytes = bytes
                            .zip(slen)
                            .and_then(|(b, add)| b.checked_add(add))
                            .filter(|&b| b <= MAX_RENDER_OUTPUT_BYTES);
                        out.push(Value::from(s.as_str()));
                    }
                    Json::Array(_) | Json::Object(_) => {
                        let (child_val, child_bounds) = build_cached_json(item);
                        if let Some(cb) = child_bounds {
                            bytes = bytes
                                .and_then(|b| b.checked_add(cb.bytes))
                                .filter(|&b| b <= MAX_RENDER_OUTPUT_BYTES);
                            elements = elements
                                .and_then(|e| e.checked_add(cb.elements))
                                .filter(|&e| e <= MAX_VALUE_ELEMENTS);
                            max_rel_depth = max_rel_depth.max(cb.max_rel_depth.saturating_add(1));
                        } else {
                            bytes = None;
                        }
                        out.push(child_val);
                    }
                    _ => {
                        bytes = bytes
                            .and_then(|b| b.checked_add(1))
                            .filter(|&b| b <= MAX_RENDER_OUTPUT_BYTES);
                        out.push(json_scalar_to_value(item));
                    }
                }
            }
            let display_bounds = match (bytes, elements) {
                (Some(bytes), Some(elements)) if max_rel_depth <= MAX_VALUE_NESTING => {
                    Some(CachedDisplayBounds {
                        bytes,
                        elements,
                        max_rel_depth,
                    })
                }
                _ => None,
            };
            let seq = Value::from_object(CachedJsonSeq {
                items: out.into_boxed_slice(),
                display_bounds,
                default_tojson: OnceLock::new(),
            });
            (seq, display_bounds)
        }
        Json::Object(map) => {
            let mut entries = Vec::with_capacity(map.len());
            let mut index =
                (map.len() > MAP_INDEX_THRESHOLD).then(|| HashMap::with_capacity(map.len()));
            let mut bytes = Some(2usize);
            let mut elements = Some(0usize);
            let mut max_rel_depth = 0usize;
            for (pos, (k, v)) in map.iter().enumerate() {
                if let Some(ref mut idx) = index {
                    idx.insert(k.clone(), pos);
                }
                elements = elements
                    .and_then(|e| e.checked_add(1))
                    .filter(|&e| e <= MAX_VALUE_ELEMENTS);
                // Key structure + escaped key string + value structure.
                let klen = debug_string_len(k);
                bytes = bytes
                    .and_then(|b| b.checked_add(VALUE_STRUCTURE_BYTES))
                    .zip(klen)
                    .and_then(|(b, add)| b.checked_add(add))
                    .and_then(|b| b.checked_add(VALUE_STRUCTURE_BYTES))
                    .filter(|&b| b <= MAX_RENDER_OUTPUT_BYTES);
                let val = match v {
                    Json::String(s) => {
                        let slen = debug_string_len(s);
                        bytes = bytes
                            .zip(slen)
                            .and_then(|(b, add)| b.checked_add(add))
                            .filter(|&b| b <= MAX_RENDER_OUTPUT_BYTES);
                        Value::from(s.as_str())
                    }
                    Json::Array(_) | Json::Object(_) => {
                        let (child_val, child_bounds) = build_cached_json(v);
                        if let Some(cb) = child_bounds {
                            bytes = bytes
                                .and_then(|b| b.checked_add(cb.bytes))
                                .filter(|&b| b <= MAX_RENDER_OUTPUT_BYTES);
                            elements = elements
                                .and_then(|e| e.checked_add(cb.elements))
                                .filter(|&e| e <= MAX_VALUE_ELEMENTS);
                            max_rel_depth = max_rel_depth.max(cb.max_rel_depth.saturating_add(1));
                        } else {
                            bytes = None;
                        }
                        child_val
                    }
                    _ => {
                        bytes = bytes
                            .and_then(|b| b.checked_add(1))
                            .filter(|&b| b <= MAX_RENDER_OUTPUT_BYTES);
                        json_scalar_to_value(v)
                    }
                };
                entries.push((Value::from(k.as_str()), val));
            }
            let display_bounds = match (bytes, elements) {
                (Some(bytes), Some(elements)) if max_rel_depth <= MAX_VALUE_NESTING => {
                    Some(CachedDisplayBounds {
                        bytes,
                        elements,
                        max_rel_depth,
                    })
                }
                _ => None,
            };
            let obj = Value::from_object(CachedJsonMap {
                entries: entries.into_boxed_slice(),
                index,
                display_bounds,
                default_tojson: OnceLock::new(),
                cached_items: OnceLock::new(),
                cached_dictsort: OnceLock::new(),
            });
            (obj, display_bounds)
        }
    }
}

fn build_cached_tools_value(tools: &[Json]) -> Value {
    let mut items = Vec::with_capacity(tools.len());
    let mut bytes = Some(2usize);
    let mut elements = Some(0usize);
    let mut max_rel_depth = 0usize;
    for tool in tools {
        elements = elements
            .and_then(|e| e.checked_add(1))
            .filter(|&e| e <= MAX_VALUE_ELEMENTS);
        bytes = bytes
            .and_then(|b| b.checked_add(VALUE_STRUCTURE_BYTES))
            .filter(|&b| b <= MAX_RENDER_OUTPUT_BYTES);
        match tool {
            Json::String(s) => {
                let slen = debug_string_len(s);
                bytes = bytes
                    .zip(slen)
                    .and_then(|(b, add)| b.checked_add(add))
                    .filter(|&b| b <= MAX_RENDER_OUTPUT_BYTES);
                items.push(Value::from(s.as_str()));
            }
            Json::Array(_) | Json::Object(_) => {
                let (child_val, child_bounds) = build_cached_json(tool);
                if let Some(cb) = child_bounds {
                    bytes = bytes
                        .and_then(|b| b.checked_add(cb.bytes))
                        .filter(|&b| b <= MAX_RENDER_OUTPUT_BYTES);
                    elements = elements
                        .and_then(|e| e.checked_add(cb.elements))
                        .filter(|&e| e <= MAX_VALUE_ELEMENTS);
                    max_rel_depth = max_rel_depth.max(cb.max_rel_depth.saturating_add(1));
                } else {
                    bytes = None;
                }
                items.push(child_val);
            }
            _ => {
                bytes = bytes
                    .and_then(|b| b.checked_add(1))
                    .filter(|&b| b <= MAX_RENDER_OUTPUT_BYTES);
                items.push(json_scalar_to_value(tool));
            }
        }
    }
    let display_bounds = match (bytes, elements) {
        (Some(bytes), Some(elements)) if max_rel_depth <= MAX_VALUE_NESTING => {
            Some(CachedDisplayBounds {
                bytes,
                elements,
                max_rel_depth,
            })
        }
        _ => None,
    };
    Value::from_object(CachedJsonSeq {
        items: items.into_boxed_slice(),
        display_bounds,
        default_tojson: OnceLock::new(),
    })
}

fn json_to_uncached_value(value: &Json, depth: usize) -> (Value, Option<CachedDisplayBounds>) {
    if depth > MAX_CACHED_JSON_DEPTH {
        return (Value::from_serialize(value), None);
    }
    match value {
        Json::Null | Json::Bool(_) | Json::Number(_) | Json::String(_) => {
            (json_scalar_to_value(value), None)
        }
        Json::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            let mut bytes = Some(2usize);
            let mut elements = Some(0usize);
            let mut max_rel_depth = 0usize;
            for item in items {
                elements = elements
                    .and_then(|e| e.checked_add(1))
                    .filter(|&e| e <= MAX_VALUE_ELEMENTS);
                bytes = bytes
                    .and_then(|b| b.checked_add(VALUE_STRUCTURE_BYTES))
                    .filter(|&b| b <= MAX_RENDER_OUTPUT_BYTES);
                match item {
                    Json::String(s) => {
                        let slen = debug_string_len(s);
                        bytes = bytes
                            .zip(slen)
                            .and_then(|(b, add)| b.checked_add(add))
                            .filter(|&b| b <= MAX_RENDER_OUTPUT_BYTES);
                        out.push(Value::from(s.as_str()));
                    }
                    Json::Array(_) | Json::Object(_) => {
                        let (child_val, child_bounds) = json_to_uncached_value(item, depth + 1);
                        if let Some(cb) = child_bounds {
                            bytes = bytes
                                .and_then(|b| b.checked_add(cb.bytes))
                                .filter(|&b| b <= MAX_RENDER_OUTPUT_BYTES);
                            elements = elements
                                .and_then(|e| e.checked_add(cb.elements))
                                .filter(|&e| e <= MAX_VALUE_ELEMENTS);
                            max_rel_depth = max_rel_depth.max(cb.max_rel_depth.saturating_add(1));
                        } else {
                            bytes = None;
                        }
                        out.push(child_val);
                    }
                    _ => {
                        bytes = bytes
                            .and_then(|b| b.checked_add(1))
                            .filter(|&b| b <= MAX_RENDER_OUTPUT_BYTES);
                        out.push(json_scalar_to_value(item));
                    }
                }
            }
            let display_bounds = match (bytes, elements) {
                (Some(bytes), Some(elements)) if max_rel_depth <= MAX_VALUE_NESTING => {
                    Some(CachedDisplayBounds {
                        bytes,
                        elements,
                        max_rel_depth,
                    })
                }
                _ => None,
            };
            let seq = Value::from_object(CachedJsonSeq {
                items: out.into_boxed_slice(),
                display_bounds,
                default_tojson: OnceLock::new(),
            });
            (seq, display_bounds)
        }
        Json::Object(map) => {
            let mut entries = Vec::with_capacity(map.len());
            let mut bytes = Some(2usize);
            let mut elements = Some(0usize);
            let mut max_rel_depth = 0usize;
            for (k, v) in map {
                elements = elements
                    .and_then(|e| e.checked_add(1))
                    .filter(|&e| e <= MAX_VALUE_ELEMENTS);
                let klen = debug_string_len(k);
                bytes = bytes
                    .and_then(|b| b.checked_add(VALUE_STRUCTURE_BYTES))
                    .zip(klen)
                    .and_then(|(b, add)| b.checked_add(add))
                    .and_then(|b| b.checked_add(VALUE_STRUCTURE_BYTES))
                    .filter(|&b| b <= MAX_RENDER_OUTPUT_BYTES);
                let val = match v {
                    Json::String(s) => {
                        let slen = debug_string_len(s);
                        bytes = bytes
                            .zip(slen)
                            .and_then(|(b, add)| b.checked_add(add))
                            .filter(|&b| b <= MAX_RENDER_OUTPUT_BYTES);
                        Value::from(s.as_str())
                    }
                    Json::Array(_) | Json::Object(_) => {
                        let (child_val, child_bounds) = json_to_uncached_value(v, depth + 1);
                        if let Some(cb) = child_bounds {
                            bytes = bytes
                                .and_then(|b| b.checked_add(cb.bytes))
                                .filter(|&b| b <= MAX_RENDER_OUTPUT_BYTES);
                            elements = elements
                                .and_then(|e| e.checked_add(cb.elements))
                                .filter(|&e| e <= MAX_VALUE_ELEMENTS);
                            max_rel_depth = max_rel_depth.max(cb.max_rel_depth.saturating_add(1));
                        } else {
                            bytes = None;
                        }
                        child_val
                    }
                    _ => {
                        bytes = bytes
                            .and_then(|b| b.checked_add(1))
                            .filter(|&b| b <= MAX_RENDER_OUTPUT_BYTES);
                        json_scalar_to_value(v)
                    }
                };
                entries.push((Value::from(k.as_str()), val));
            }
            let display_bounds = match (bytes, elements) {
                (Some(bytes), Some(elements)) if max_rel_depth <= MAX_VALUE_NESTING => {
                    Some(CachedDisplayBounds {
                        bytes,
                        elements,
                        max_rel_depth,
                    })
                }
                _ => None,
            };
            let obj = Value::from_object(JsonMapObj {
                entries: entries.into_boxed_slice(),
                display_bounds,
                default_tojson: OnceLock::new(),
                cached_items: OnceLock::new(),
                cached_dictsort: OnceLock::new(),
            });
            (obj, display_bounds)
        }
    }
}

/// Canonical lossless binary encoding of a `tools` JSON array plus its 64-bit
/// hash, used to prove `tools` equality against cached Jinja renders via O(1)
/// `Arc::ptr_eq` / SIMD `memcmp` instead of re-walking the JSON AST.
#[derive(Clone)]
pub struct EncodedToolsKey {
    pub(super) hash: u64,
    pub(super) bytes: Arc<[u8]>,
}

impl EncodedToolsKey {
    /// Encode `tools` into a lossless canonical key (preserving object key
    /// order and numeric spelling), returning `None` if `tools` exceeds
    /// `ToolsValueCache` nesting/node/byte limits.
    #[must_use]
    pub fn encode(tools: &[Json]) -> Option<Self> {
        let encoded_vec = encode_json_slice(tools)?;
        let hash = hash_bytes(&encoded_vec);
        Some(Self {
            hash,
            bytes: Arc::from(encoded_vec.into_boxed_slice()),
        })
    }
}

/// Hashed canonical encoding of a `tools` JSON slice returned by [`ToolsValueCache`].
pub(super) type EncodedToolsBytes = (u64, Arc<[u8]>);

struct ToolsCacheEntry {
    tools_len: usize,
    quick_sig: u64,
    hash: u64,
    encoded: Arc<[u8]>,
    value: Value,
}

/// Bounded LRU cache of pre-built `tools` `Value` trees keyed by exact JSON
/// content (preserving object key insertion order and number spelling).
pub(super) struct ToolsValueCache {
    entries: Vec<ToolsCacheEntry>,
}

impl ToolsValueCache {
    pub(super) fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(super) fn get_or_build_with_key(
        cache: &Mutex<Self>,
        tools: &[Json],
    ) -> (Value, Option<EncodedToolsBytes>) {
        let tools_len = tools.len();
        // Fast path for single-menu deployments: check MRU directly without
        // computing a quick signature first.
        let single_mru = {
            let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            if guard.entries.len() == 1 && guard.entries[0].tools_len == tools_len {
                Some((
                    guard.entries[0].hash,
                    Arc::clone(&guard.entries[0].encoded),
                    guard.entries[0].value.clone(),
                ))
            } else {
                None
            }
        };
        if let Some((hash0, enc0, val0)) = single_mru {
            if match_encoded_slice(tools, &enc0) {
                return (val0, Some((hash0, enc0)));
            }
        }

        // Multi-menu fast path: pre-filter all cached entries by O(1)
        // `(tools_len, quick_sig)` under a brief lock, then run zero-allocation
        // streaming verification outside the lock across up to 4 candidates so
        // alternating multi-menu traffic avoids heap-allocating
        // `encode_json_slice` on non-MRU hits.
        type ToolsCand = (bool, u64, Arc<[u8]>, Value);
        let quick_sig = tools_quick_sig(tools);
        let mut cands: [Option<ToolsCand>; 4] = [None, None, None, None];
        let mut cand_count = 0usize;
        {
            let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            for (idx, e) in guard.entries.iter().enumerate() {
                if e.tools_len == tools_len && e.quick_sig == quick_sig {
                    cands[cand_count] =
                        Some((idx == 0, e.hash, Arc::clone(&e.encoded), e.value.clone()));
                    cand_count += 1;
                    if cand_count == cands.len() {
                        break;
                    }
                }
            }
        }
        for slot in cands.into_iter().take(cand_count) {
            let Some((is_mru, hash, enc, val)) = slot else {
                continue;
            };
            if match_encoded_slice(tools, &enc) {
                if !is_mru {
                    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(pos) = guard
                        .entries
                        .iter()
                        .position(|e| Arc::ptr_eq(&e.encoded, &enc))
                    {
                        if pos != 0 {
                            guard.entries[..=pos].rotate_right(1);
                        }
                    }
                }
                return (val, Some((hash, enc)));
            }
        }

        // Slow path: encode once outside the lock (also enforces depth/node/byte
        // caps), hash, and check remaining LRU entries before building.
        let Some(encoded_vec) = encode_json_slice(tools) else {
            return (Value::from_serialize(tools), None);
        };
        let hash = hash_bytes(&encoded_vec);
        {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = guard
                .entries
                .iter()
                .position(|e| e.hash == hash && e.encoded.as_ref() == encoded_vec.as_slice())
            {
                if pos != 0 {
                    guard.entries[..=pos].rotate_right(1);
                }
                return (
                    guard.entries[0].value.clone(),
                    Some((hash, Arc::clone(&guard.entries[0].encoded))),
                );
            }
        }

        let built = build_cached_tools_value(tools);
        let encoded: Arc<[u8]> = Arc::from(encoded_vec.into_boxed_slice());
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard
            .entries
            .iter()
            .position(|e| e.hash == hash && e.encoded.as_ref() == encoded.as_ref())
        {
            if pos != 0 {
                guard.entries[..=pos].rotate_right(1);
            }
            return (
                guard.entries[0].value.clone(),
                Some((hash, Arc::clone(&guard.entries[0].encoded))),
            );
        }
        guard.entries.insert(
            0,
            ToolsCacheEntry {
                tools_len,
                quick_sig,
                hash,
                encoded: Arc::clone(&encoded),
                value: built.clone(),
            },
        );
        if guard.entries.len() > TOOLS_CACHE_CAPACITY {
            guard.entries.pop();
        }
        (built, Some((hash, encoded)))
    }

    #[cfg(test)]
    pub(super) fn get_or_build(cache: &Mutex<Self>, tools: &[Json]) -> Value {
        Self::get_or_build_with_key(cache, tools).0
    }
}

// ---------------------------------------------------------------------------
// Direct `Object` render context (zero `serde::Serialize` overhead)
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct RenderContextObj {
    messages: Value,
    tools: Option<Value>,
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<Value>,
    preserve_thinking: Option<bool>,
    clear_thinking: Option<bool>,
}

impl Object for RenderContextObj {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Map
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        self.get_value_by_str(key.as_str()?)
    }

    fn get_value_by_str(self: &Arc<Self>, key: &str) -> Option<Value> {
        match key {
            "messages" => Some(self.messages.clone()),
            "tools" => self.tools.clone(),
            "add_generation_prompt" => Some(Value::from(self.add_generation_prompt)),
            "enable_thinking" => self.enable_thinking.map(Value::from),
            "reasoning_effort" => self.reasoning_effort.clone(),
            "preserve_thinking" => self.preserve_thinking.map(Value::from),
            "clear_thinking" => self.clear_thinking.map(Value::from),
            _ => None,
        }
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        let mut keys = Vec::with_capacity(self.enumerator_len().unwrap_or(7));
        keys.push(Value::from("messages"));
        if self.tools.is_some() {
            keys.push(Value::from("tools"));
        }
        keys.push(Value::from("add_generation_prompt"));
        if self.enable_thinking.is_some() {
            keys.push(Value::from("enable_thinking"));
        }
        if self.reasoning_effort.is_some() {
            keys.push(Value::from("reasoning_effort"));
        }
        if self.preserve_thinking.is_some() {
            keys.push(Value::from("preserve_thinking"));
        }
        if self.clear_thinking.is_some() {
            keys.push(Value::from("clear_thinking"));
        }
        Enumerator::Values(keys)
    }

    fn enumerator_len(self: &Arc<Self>) -> Option<usize> {
        let mut count = 2usize;
        if self.tools.is_some() {
            count += 1;
        }
        if self.enable_thinking.is_some() {
            count += 1;
        }
        if self.reasoning_effort.is_some() {
            count += 1;
        }
        if self.preserve_thinking.is_some() {
            count += 1;
        }
        if self.clear_thinking.is_some() {
            count += 1;
        }
        Some(count)
    }
}

#[derive(Debug)]
struct MessageObj {
    role: Value,
    content: Value,
    reasoning_content: Option<Value>,
    tool_calls: Option<Value>,
    tool_call_id: Option<Value>,
}

impl Object for MessageObj {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Map
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        self.get_value_by_str(key.as_str()?)
    }

    fn get_value_by_str(self: &Arc<Self>, key: &str) -> Option<Value> {
        match key {
            "role" => Some(self.role.clone()),
            "content" => Some(self.content.clone()),
            "reasoning_content" => self.reasoning_content.clone(),
            "tool_calls" => self.tool_calls.clone(),
            "tool_call_id" => self.tool_call_id.clone(),
            _ => None,
        }
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        let keys: &'static [&'static str] = match (
            self.reasoning_content.is_some(),
            self.tool_calls.is_some(),
            self.tool_call_id.is_some(),
        ) {
            (false, false, false) => &["role", "content"],
            (true, false, false) => &["role", "content", "reasoning_content"],
            (false, true, false) => &["role", "content", "tool_calls"],
            (false, false, true) => &["role", "content", "tool_call_id"],
            (true, true, false) => &["role", "content", "reasoning_content", "tool_calls"],
            (true, false, true) => &["role", "content", "reasoning_content", "tool_call_id"],
            (false, true, true) => &["role", "content", "tool_calls", "tool_call_id"],
            (true, true, true) => &[
                "role",
                "content",
                "reasoning_content",
                "tool_calls",
                "tool_call_id",
            ],
        };
        Enumerator::Str(keys)
    }

    fn enumerator_len(self: &Arc<Self>) -> Option<usize> {
        let mut count = 2usize;
        if self.reasoning_content.is_some() {
            count += 1;
        }
        if self.tool_calls.is_some() {
            count += 1;
        }
        if self.tool_call_id.is_some() {
            count += 1;
        }
        Some(count)
    }
}

#[derive(Debug)]
struct ToolCallObj {
    id: Option<Value>,
    function: Value,
}

impl Object for ToolCallObj {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Map
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        self.get_value_by_str(key.as_str()?)
    }

    fn get_value_by_str(self: &Arc<Self>, key: &str) -> Option<Value> {
        match key {
            "id" => self.id.clone(),
            "type" => Some(Value::from("function")),
            "function" => Some(self.function.clone()),
            _ => None,
        }
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        if self.id.is_some() {
            Enumerator::Str(&["id", "type", "function"])
        } else {
            Enumerator::Str(&["type", "function"])
        }
    }

    fn enumerator_len(self: &Arc<Self>) -> Option<usize> {
        Some(if self.id.is_some() { 3 } else { 2 })
    }
}

#[derive(Debug)]
struct FunctionObj {
    name: Value,
    arguments: Value,
}

impl Object for FunctionObj {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Map
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        self.get_value_by_str(key.as_str()?)
    }

    fn get_value_by_str(self: &Arc<Self>, key: &str) -> Option<Value> {
        match key {
            "name" => Some(self.name.clone()),
            "arguments" => Some(self.arguments.clone()),
            _ => None,
        }
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Str(&["name", "arguments"])
    }

    fn enumerator_len(self: &Arc<Self>) -> Option<usize> {
        Some(2)
    }
}

#[inline]
fn role_value(role: &str) -> Value {
    static SYSTEM: OnceLock<Value> = OnceLock::new();
    static USER: OnceLock<Value> = OnceLock::new();
    static ASSISTANT: OnceLock<Value> = OnceLock::new();
    static TOOL: OnceLock<Value> = OnceLock::new();
    match role {
        "system" => SYSTEM.get_or_init(|| Value::from("system")).clone(),
        "user" => USER.get_or_init(|| Value::from("user")).clone(),
        "assistant" => ASSISTANT.get_or_init(|| Value::from("assistant")).clone(),
        "tool" => TOOL.get_or_init(|| Value::from("tool")).clone(),
        other => Value::from(other),
    }
}

pub(super) fn build_msgs_arc_with_prefix_and_raw(
    prefix_msgs: &[Arc<CachedMsg>],
    suffix_messages: &[Message],
    suffix_raw_args: Option<Vec<Vec<Option<Box<str>>>>>,
    suffix_tool_args: &[ValidatedToolArgs<'_>],
) -> (Arc<[Arc<CachedMsg>]>, usize) {
    let mut cached_msgs = Vec::with_capacity(prefix_msgs.len() + suffix_messages.len());
    let mut total_charge = 0usize;
    for msg in prefix_msgs {
        total_charge = total_charge.saturating_add(msg.charge);
        cached_msgs.push(Arc::clone(msg));
    }
    let mut raw_iter = suffix_raw_args.into_iter().flatten();
    let mut arg_cursor = 0usize;
    for message in suffix_messages {
        let n = message.tool_calls.len();
        let tool_calls = if n == 0 {
            None
        } else {
            let args = &suffix_tool_args[arg_cursor..arg_cursor + n];
            arg_cursor += n;
            let mut calls = Vec::with_capacity(n);
            for (call, arg) in message.tool_calls.iter().zip(args.iter()) {
                let (arguments, _) = json_to_uncached_value(arg.as_json(), 0);
                let function = Value::from_object(FunctionObj {
                    name: Value::from(call.name.as_str()),
                    arguments,
                });
                calls.push(Value::from_object(ToolCallObj {
                    id: call.id.as_deref().map(Value::from),
                    function,
                }));
            }
            Some(Value::from(calls))
        };
        let value = Value::from_object(MessageObj {
            role: role_value(&message.role),
            content: Value::from(message.content.as_str()),
            reasoning_content: message.reasoning.as_deref().map(Value::from),
            tool_calls,
            tool_call_id: message.tool_call_id.as_deref().map(Value::from),
        });
        let raw_args = raw_iter.next().unwrap_or_default();
        let cached = CachedMsg::with_raw_args(message, raw_args, value);
        total_charge = total_charge.saturating_add(cached.charge);
        cached_msgs.push(cached);
    }
    (Arc::from(cached_msgs.into_boxed_slice()), total_charge)
}

pub(super) fn build_render_context_for_msgs(
    msgs_arc: &Arc<[Arc<CachedMsg>]>,
    tools: Option<Value>,
    opts: &RenderOptions,
    family: Option<ChatFamily>,
) -> Value {
    Value::from_object(RenderContextObj {
        messages: Value::from_object(MessagesSeqObj(Arc::clone(msgs_arc))),
        tools,
        add_generation_prompt: opts.add_generation_prompt,
        enable_thinking: opts.enable_thinking,
        reasoning_effort: opts.reasoning_effort.as_deref().map(Value::from),
        preserve_thinking: opts.preserve_thinking,
        clear_thinking: (family == Some(ChatFamily::Glm53)).then_some(false),
    })
}

#[cfg(test)]
mod compact_key_tests {
    use super::*;
    use serde_json::{json, Map};

    #[test]
    fn compact_json_key_handles_inline_and_long_boundaries_and_preserves_order_and_numbers() {
        let mut big_obj = Map::new();
        for i in 0..16 {
            big_obj.insert(format!("k{i:02}"), json!(i));
        }
        let long_key = "k".repeat(260);
        big_obj.insert(long_key, json!("v".repeat(200)));

        let samples: Vec<Vec<Json>> = vec![
            vec![json!({
                "s0": "",
                "s190": "a".repeat(190),
                "s191": "a".repeat(191),
                "a14": (0..14).collect::<Vec<i32>>(),
                "a15": (0..15).collect::<Vec<i32>>(),
                "big_obj": Json::Object(big_obj),
                "u": 1u64,
                "i": -7i64,
                "f1": 1.0f64,
                "f0": 0.0f64,
                "fn0": -0.0f64,
                "b": [true, false, null],
            })],
            vec![json!({"a": 1, "b": 2})],
            vec![json!({"b": 2, "a": 1})],
            vec![json!({"v": 1})],
            vec![json!({"v": 1.0})],
            vec![json!({"v": 0.0})],
            vec![json!({"v": -0.0})],
        ];

        let encoded: Vec<Vec<u8>> = samples
            .iter()
            .map(|s| encode_json_slice(s).expect("within caps"))
            .collect();
        for (i, si) in samples.iter().enumerate() {
            for (j, ej) in encoded.iter().enumerate() {
                assert_eq!(
                    match_encoded_slice(si, ej),
                    i == j,
                    "sample {i} vs encoded {j}"
                );
            }
        }
    }

    #[test]
    fn tools_value_cache_multi_menu_and_quick_sig_collisions_stay_exact() {
        let cache = Mutex::new(ToolsValueCache::new());
        let menu_a = vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
            }
        })];
        let menu_b = vec![json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Edit a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
            }
        })];
        // Same quick_sig as menu_a (same name, desc len, property count),
        // different inner property type.
        let menu_a_collide = vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "integer"}}}
            }
        })];
        assert_eq!(tools_quick_sig(&menu_a), tools_quick_sig(&menu_a_collide));

        let (_, k_a) = ToolsValueCache::get_or_build_with_key(&cache, &menu_a);
        let (_, k_b) = ToolsValueCache::get_or_build_with_key(&cache, &menu_b);
        let (_, k_ac) = ToolsValueCache::get_or_build_with_key(&cache, &menu_a_collide);
        assert_eq!(cache.lock().unwrap().len(), 3);

        // Alternating lookups hit exact Arc keys without rebuilding or aliasing.
        for _ in 0..4 {
            let (_, got_a) = ToolsValueCache::get_or_build_with_key(&cache, &menu_a);
            let (_, got_b) = ToolsValueCache::get_or_build_with_key(&cache, &menu_b);
            let (_, got_ac) = ToolsValueCache::get_or_build_with_key(&cache, &menu_a_collide);
            assert!(Arc::ptr_eq(
                &got_a.as_ref().unwrap().1,
                &k_a.as_ref().unwrap().1
            ));
            assert!(Arc::ptr_eq(
                &got_b.as_ref().unwrap().1,
                &k_b.as_ref().unwrap().1
            ));
            assert!(Arc::ptr_eq(
                &got_ac.as_ref().unwrap().1,
                &k_ac.as_ref().unwrap().1
            ));
        }
    }
}
