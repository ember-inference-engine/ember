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

use minijinja::value::{Enumerator, Object, ObjectExt, ObjectRepr, Value};
use serde_json::Value as Json;

use crate::chat::{Message, RenderOptions};

use super::{
    debug_string_len, write_cached_map, write_cached_seq, ChatFamily, LimitedOutput,
    ValidatedToolArgs, DEFAULT_JSON_FMT, MAX_RENDER_OUTPUT_BYTES, MAX_VALUE_ELEMENTS,
    MAX_VALUE_NESTING, VALUE_STRUCTURE_BYTES,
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
}

impl CachedJsonMap {
    pub(super) fn default_tojson_value(self: &Arc<Self>) -> Option<Value> {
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
    pub(super) fn default_tojson_value(self: &Arc<Self>) -> Option<Value> {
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

/// Lean uncached JSON object for per-request `tool_call.arguments` without
/// `serde::Serialize` or `IndexMap` construction overhead.
#[derive(Debug)]
pub(super) struct JsonMapObj {
    pub(super) entries: Box<[(Value, Value)]>,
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
    if let Some(map) = obj.downcast::<CachedJsonMap>() {
        return map.default_tojson_value();
    }
    if let Some(seq) = obj.downcast::<CachedJsonSeq>() {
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
const TAG_STR: u8 = 0x07;
const TAG_ARRAY: u8 = 0x08;
const TAG_OBJECT: u8 = 0x09;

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
    fn put_str(&mut self, s: &str) -> bool {
        self.str_bytes = self.str_bytes.saturating_add(s.len());
        if self.str_bytes > MAX_CACHED_TOOLS_BYTES {
            return false;
        }
        if !self.put_u32(s.len()) {
            return false;
        }
        self.buf.extend_from_slice(s.as_bytes());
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
                    if !self.put_str(&n.to_string()) {
                        return false;
                    }
                }
            }
            Json::String(s) => {
                self.buf.push(TAG_STR);
                if !self.put_str(s) {
                    return false;
                }
            }
            Json::Array(items) => {
                self.buf.push(TAG_ARRAY);
                if !self.put_u32(items.len()) {
                    return false;
                }
                for item in items {
                    if !self.encode_json(item, depth + 1) {
                        return false;
                    }
                }
            }
            Json::Object(map) => {
                self.buf.push(TAG_OBJECT);
                if !self.put_u32(map.len()) {
                    return false;
                }
                for (k, v) in map {
                    if !self.put_str(k) {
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

fn encode_json_slice(tools: &[Json]) -> Option<Vec<u8>> {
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

#[inline]
fn take_u8(cursor: &mut &[u8]) -> Option<u8> {
    let (&first, rest) = cursor.split_first()?;
    *cursor = rest;
    Some(first)
}

#[inline]
fn take_u32(cursor: &mut &[u8]) -> Option<usize> {
    if cursor.len() < 4 {
        return None;
    }
    let (head, rest) = cursor.split_at(4);
    *cursor = rest;
    Some(u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize)
}

#[inline]
fn take_u64(cursor: &mut &[u8]) -> Option<u64> {
    if cursor.len() < 8 {
        return None;
    }
    let (head, rest) = cursor.split_at(8);
    *cursor = rest;
    Some(u64::from_le_bytes([
        head[0], head[1], head[2], head[3], head[4], head[5], head[6], head[7],
    ]))
}

#[inline]
fn match_str(cursor: &mut &[u8], expected: &str) -> bool {
    let bytes = expected.as_bytes();
    let Some(len) = take_u32(cursor) else {
        return false;
    };
    if len != bytes.len() || cursor.len() < len {
        return false;
    }
    let (head, rest) = cursor.split_at(len);
    *cursor = rest;
    head == bytes
}

/// Streaming single-pass match of a live `serde_json::Value` against a
/// contiguous canonical byte slice. Zero allocations and zero pointer chasing
/// on the cached side.
fn match_encoded_json(cursor: &mut &[u8], value: &Json, depth: usize) -> bool {
    if depth > MAX_CACHED_JSON_DEPTH {
        return false;
    }
    let Some(tag) = take_u8(cursor) else {
        return false;
    };
    match value {
        Json::Null => tag == TAG_NULL,
        Json::Bool(false) => tag == TAG_FALSE,
        Json::Bool(true) => tag == TAG_TRUE,
        Json::Number(n) => {
            if let Some(u) = n.as_u64() {
                tag == TAG_U64 && take_u64(cursor) == Some(u)
            } else if let Some(i) = n.as_i64() {
                tag == TAG_I64 && take_u64(cursor) == Some(i as u64)
            } else if let Some(f) = n.as_f64() {
                tag == TAG_F64 && take_u64(cursor) == Some(f.to_bits())
            } else {
                tag == TAG_NUM_STR && match_str(cursor, &n.to_string())
            }
        }
        Json::String(s) => tag == TAG_STR && match_str(cursor, s),
        Json::Array(items) => {
            if tag != TAG_ARRAY || take_u32(cursor) != Some(items.len()) {
                return false;
            }
            for item in items {
                if !match_encoded_json(cursor, item, depth + 1) {
                    return false;
                }
            }
            true
        }
        Json::Object(map) => {
            if tag != TAG_OBJECT || take_u32(cursor) != Some(map.len()) {
                return false;
            }
            for (k, v) in map {
                if !match_str(cursor, k) || !match_encoded_json(cursor, v, depth + 1) {
                    return false;
                }
            }
            true
        }
    }
}

fn match_encoded_slice(tools: &[Json], mut cursor: &[u8]) -> bool {
    if take_u32(&mut cursor) != Some(tools.len()) {
        return false;
    }
    for tool in tools {
        if !match_encoded_json(&mut cursor, tool, 1) {
            return false;
        }
    }
    cursor.is_empty()
}

fn hash_bytes(bytes: &[u8]) -> u64 {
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

fn json_to_uncached_value(value: &Json, depth: usize) -> Value {
    if depth > MAX_CACHED_JSON_DEPTH {
        return Value::from_serialize(value);
    }
    match value {
        Json::Null | Json::Bool(_) | Json::Number(_) | Json::String(_) => {
            json_scalar_to_value(value)
        }
        Json::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(json_to_uncached_value(item, depth + 1));
            }
            Value::from(out)
        }
        Json::Object(map) => {
            let mut entries = Vec::with_capacity(map.len());
            for (k, v) in map {
                entries.push((
                    Value::from(k.as_str()),
                    json_to_uncached_value(v, depth + 1),
                ));
            }
            Value::from_object(JsonMapObj {
                entries: entries.into_boxed_slice(),
            })
        }
    }
}

struct ToolsCacheEntry {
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

    pub(super) fn get_or_build(cache: &Mutex<Self>, tools: &[Json]) -> Value {
        // Fast path: check MRU entry (index 0) via single-pass streaming match
        // against its contiguous canonical byte slice, outside the lock.
        let mru = {
            let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .entries
                .first()
                .map(|e| (Arc::clone(&e.encoded), e.value.clone()))
        };
        if let Some((enc0, val0)) = mru {
            if match_encoded_slice(tools, &enc0) {
                return val0;
            }
        }

        // Slow path: encode once outside the lock (also enforces depth/node/byte
        // caps), hash, and check remaining LRU entries before building.
        let Some(encoded_vec) = encode_json_slice(tools) else {
            return Value::from_serialize(tools);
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
                return guard.entries[0].value.clone();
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
            return guard.entries[0].value.clone();
        }
        guard.entries.insert(
            0,
            ToolsCacheEntry {
                hash,
                encoded,
                value: built.clone(),
            },
        );
        if guard.entries.len() > TOOLS_CACHE_CAPACITY {
            guard.entries.pop();
        }
        built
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

pub(super) fn build_render_context(
    messages: &[Message],
    tool_args: &[ValidatedToolArgs<'_>],
    tools: Option<Value>,
    opts: &RenderOptions,
    family: Option<ChatFamily>,
) -> Value {
    let mut msg_values = Vec::with_capacity(messages.len());
    let mut arg_cursor = 0usize;
    for message in messages {
        let n = message.tool_calls.len();
        let tool_calls = if n == 0 {
            None
        } else {
            let args = &tool_args[arg_cursor..arg_cursor + n];
            arg_cursor += n;
            let mut calls = Vec::with_capacity(n);
            for (call, arg) in message.tool_calls.iter().zip(args.iter()) {
                let function = Value::from_object(FunctionObj {
                    name: Value::from(call.name.as_str()),
                    arguments: json_to_uncached_value(arg.as_json(), 0),
                });
                calls.push(Value::from_object(ToolCallObj {
                    id: call.id.as_deref().map(Value::from),
                    function,
                }));
            }
            Some(Value::from(calls))
        };
        msg_values.push(Value::from_object(MessageObj {
            role: Value::from(message.role.as_str()),
            content: Value::from(message.content.as_str()),
            reasoning_content: message.reasoning.as_deref().map(Value::from),
            tool_calls,
            tool_call_id: message.tool_call_id.as_deref().map(Value::from),
        }));
    }
    Value::from_object(RenderContextObj {
        messages: Value::from(msg_values),
        tools,
        add_generation_prompt: opts.add_generation_prompt,
        enable_thinking: opts.enable_thinking,
        reasoning_effort: opts.reasoning_effort.as_deref().map(Value::from),
        preserve_thinking: opts.preserve_thinking,
        clear_thinking: (family == Some(ChatFamily::Glm53)).then_some(false),
    })
}
