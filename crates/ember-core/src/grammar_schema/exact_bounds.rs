//! Exact decimal validation for JSON Schema numeric range bounds (`minimum`,
//! `maximum`, `exclusiveMinimum`, `exclusiveMaximum`).
//!
//! `llguidance` compiles numeric ranges by converting JSON Schema bounds into
//! binary64 (`f64`), adjusting exclusive integer bounds in `f64`, casting to
//! `i64`, and generating float regexes via `rx_float_range`. Without exact
//! decimal verification:
//! - `integer` bounds at or above `2^53` in magnitude, fractional bounds near
//!   an integer boundary (e.g. `1.00000000000000001`, `9007199254740992.5`),
//!   or `i64::MIN` can round or overflow, admitting out-of-range values or
//!   rejecting valid ones.
//! - `number` bounds with more decimal precision than binary64 formatting
//!   preserves (e.g. `0.30000000000000001`) round silently during
//!   `serde_json::from_slice::<Value>`.
//! - `llguidance`'s `rx_float_range` makes the fractional suffix optional when
//!   both endpoints share an integer part and the lower-magnitude bound is an
//!   exclusive integer (over-admitting `0` for `exclusiveMinimum: 0,
//!   maximum: 0.5` or `-0` for `minimum: -0.5, exclusiveMaximum: 0`), and emits
//!   `(-0)` for a singleton `-0.0` bound.
//!
//! Every bound that cannot be enforced at its exact decimal value is refused
//! with a typed [`SchemaRefusal`] naming the offending keyword and JSON pointer.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::hash_map::RandomState;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::hash::{BuildHasher, Hasher};
use std::sync::OnceLock;

use serde_json::Value;

use super::simd;
use super::{first_json_escape_byte, PathSeg, SchemaRefusal, ValidationState};

const MAX_RAW_JSON_DEPTH: usize = 256;

/// Per-process randomly seeded fast hasher for short-lived `RawJson` object
/// maps, replacing SipHash-1-3 with 8-byte word mixing while keeping table
/// ordering unpredictable across processes (`0` `unsafe`).
#[derive(Clone, Copy)]
pub(super) struct FastStrBuildHasher {
    seed: u64,
}

impl Default for FastStrBuildHasher {
    #[inline]
    fn default() -> Self {
        static SEED: OnceLock<u64> = OnceLock::new();
        let seed = *SEED.get_or_init(|| {
            let s = RandomState::new();
            let mut h = s.build_hasher();
            h.write_u64(0x9e37_79b9_7f4a_7c15);
            h.finish()
        });
        Self { seed }
    }
}

pub(super) struct FastStrHasher(u64);

impl FastStrHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FastStrHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut z = self.0;
        z ^= z >> 33;
        z = z.wrapping_mul(0xff51_afd7_ed55_8ccd);
        z ^= z >> 33;
        z
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut i = 0usize;
        let len = bytes.len();
        self.mix(len as u64);
        while i + 8 <= len {
            let word = u64::from_le_bytes([
                bytes[i],
                bytes[i + 1],
                bytes[i + 2],
                bytes[i + 3],
                bytes[i + 4],
                bytes[i + 5],
                bytes[i + 6],
                bytes[i + 7],
            ]);
            self.mix(word);
            i += 8;
        }
        if i < len {
            let mut tail = [0u8; 8];
            tail[..len - i].copy_from_slice(&bytes[i..]);
            self.mix(u64::from_le_bytes(tail));
        }
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

impl BuildHasher for FastStrBuildHasher {
    type Hasher = FastStrHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastStrHasher(self.seed)
    }
}

/// Objects with at most this many entries stay inline in the flat arena slice
/// and use reverse linear scan (exact last-key-wins, zero per-object `HashMap`
/// allocations). Larger objects promote into a `HashMap` to guarantee O(1)
/// lookups without quadratic worst-case behavior.
const SMALL_OBJECT_MAX: usize = 24;

type LargeObjectMap = HashMap<String, RawNodeId, FastStrBuildHasher>;

/// Compact `'static` key reference into either the raw JSON source slice
/// (zero-copy unescaped key) or `RawArenaStorage::escaped_keys` (escaped key).
#[derive(Clone, Copy, Debug)]
enum RawKey {
    Span { start: u32, len: u32 },
    Escaped(u32),
}

/// Compact index into [`RawJson`]'s flat node arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RawNodeId(u32);

impl RawNodeId {
    /// Sentinel for non-container, non-number JSON scalars (`string`, `bool`,
    /// `null`), avoiding any push into `RawArenaStorage::nodes`.
    const OTHER: Self = Self(u32::MAX);
}

/// Handle to a JSON object stored inside [`RawJson`].
#[derive(Clone, Copy, Debug)]
pub(super) enum RawObjectId {
    Small { start: u32, len: u32 },
    Large(u32),
}

#[derive(Clone, Copy)]
enum RawNode {
    SmallObject { start: u32, len: u32 },
    LargeObject(u32),
    Array { start: u32, len: u32 },
    Number { start: u32, len: u32 },
}

#[derive(Clone, Copy)]
enum ParseFrame {
    Object { start: usize, key: RawKey },
    Array { start: usize },
}

/// Reusable `'static` arena storage backing [`RawJson`], pooled per thread so
/// steady-state `validate_with_raw` calls perform zero heap allocations and
/// zero per-key `Drop` traversals.
struct RawArenaStorage {
    nodes: Vec<RawNode>,
    entries: Vec<(RawKey, RawNodeId)>,
    items: Vec<RawNodeId>,
    escaped_keys: Vec<String>,
    large_maps: Vec<LargeObjectMap>,
    obj_staging: Vec<(RawKey, RawNodeId)>,
    arr_staging: Vec<RawNodeId>,
    stack: Vec<ParseFrame>,
}

impl RawArenaStorage {
    fn new() -> Self {
        Self {
            nodes: Vec::with_capacity(256),
            entries: Vec::with_capacity(512),
            items: Vec::with_capacity(128),
            escaped_keys: Vec::new(),
            large_maps: Vec::new(),
            obj_staging: Vec::with_capacity(64),
            arr_staging: Vec::with_capacity(32),
            stack: Vec::with_capacity(16),
        }
    }

    fn clear_and_trim(&mut self) {
        self.nodes.clear();
        self.entries.clear();
        self.items.clear();
        self.escaped_keys.clear();
        self.large_maps.clear();
        self.obj_staging.clear();
        self.arr_staging.clear();
        self.stack.clear();
        if self.nodes.capacity() > 4096 {
            self.nodes.shrink_to(1024);
        }
        if self.entries.capacity() > 8192 {
            self.entries.shrink_to(2048);
        }
        if self.items.capacity() > 4096 {
            self.items.shrink_to(1024);
        }
        if self.escaped_keys.capacity() > 64 {
            self.escaped_keys.shrink_to(16);
        }
        if self.large_maps.capacity() > 8 {
            self.large_maps.shrink_to(0);
        }
        if self.obj_staging.capacity() > 512 {
            self.obj_staging.shrink_to(64);
        }
        if self.arr_staging.capacity() > 512 {
            self.arr_staging.shrink_to(32);
        }
        if self.stack.capacity() > 64 {
            self.stack.shrink_to(16);
        }
    }
}

thread_local! {
    static RAW_ARENA_SCRATCH: RefCell<Option<RawArenaStorage>> = const { RefCell::new(None) };
}

fn take_raw_arena_storage() -> RawArenaStorage {
    RAW_ARENA_SCRATCH
        .try_with(|cell| cell.try_borrow_mut().ok().and_then(|mut s| s.take()))
        .ok()
        .flatten()
        .unwrap_or_else(RawArenaStorage::new)
}

fn return_raw_arena_storage(mut storage: RawArenaStorage) {
    storage.clear_and_trim();
    let _ = RAW_ARENA_SCRATCH.try_with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut() {
            if slot.is_none() {
                *slot = Some(storage);
            }
        }
    });
}

/// Numeric-bound keyword values captured during `validate_schema`'s single
/// object walk, eliminating duplicate `IndexMap` SipHash lookups in
/// [`validate_node_exact_bounds`].
#[derive(Clone, Copy, Default)]
pub(super) struct NodeBounds<'a> {
    pub(super) type_val: Option<&'a Value>,
    pub(super) minimum: Option<&'a Value>,
    pub(super) maximum: Option<&'a Value>,
    pub(super) exclusive_minimum: Option<&'a Value>,
    pub(super) exclusive_maximum: Option<&'a Value>,
}

impl NodeBounds<'_> {
    #[inline]
    pub(super) fn has_any(&self) -> bool {
        self.minimum.is_some()
            || self.maximum.is_some()
            || self.exclusive_minimum.is_some()
            || self.exclusive_maximum.is_some()
    }

    #[inline]
    fn first_present_kw(&self) -> &'static str {
        if self.exclusive_maximum.is_some() {
            "exclusiveMaximum"
        } else if self.exclusive_minimum.is_some() {
            "exclusiveMinimum"
        } else if self.maximum.is_some() {
            "maximum"
        } else {
            "minimum"
        }
    }
}

struct StackFmtBuf {
    buf: [u8; 64],
    len: usize,
}

impl StackFmtBuf {
    #[inline]
    fn new() -> Self {
        Self {
            buf: [0u8; 64],
            len: 0,
        }
    }

    /// Returns the buffered bytes as `&str`, or `None` if the internal buffer
    /// is ever non-UTF-8. Callers pair this with `write!`'s `Result` and fall
    /// back to `Display::to_string()` defensively (zero `unsafe`), even though
    /// finite JSON numbers always write valid ASCII well within 64 bytes.
    #[inline]
    fn as_str(&self) -> Option<&str> {
        std::str::from_utf8(&self.buf[..self.len]).ok()
    }
}

impl std::fmt::Write for StackFmtBuf {
    #[inline]
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let bytes = s.as_bytes();
        let end = self.len.checked_add(bytes.len()).ok_or(std::fmt::Error)?;
        if end > self.buf.len() {
            return Err(std::fmt::Error);
        }
        self.buf[self.len..end].copy_from_slice(bytes);
        self.len = end;
        Ok(())
    }
}

/// Inline small-buffer decimal digit storage avoiding heap allocation for all
/// realistic JSON numeric bounds (`<= 32` significant decimal digits).
#[derive(Clone, Debug)]
enum SmallDigits {
    Inline { buf: [u8; 32], len: u8 },
    Heap(String),
}

impl SmallDigits {
    #[inline]
    fn empty() -> Self {
        Self::Inline {
            buf: [0u8; 32],
            len: 0,
        }
    }

    #[inline]
    fn from_ascii_digits(s: &str) -> Self {
        let bytes = s.as_bytes();
        if bytes.len() <= 32 {
            let mut buf = [0u8; 32];
            buf[..bytes.len()].copy_from_slice(bytes);
            Self::Inline {
                buf,
                len: bytes.len() as u8,
            }
        } else {
            Self::Heap(s.to_owned())
        }
    }

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Inline { buf, len } => &buf[..*len as usize],
            Self::Heap(s) => s.as_bytes(),
        }
    }

    #[inline]
    fn as_str(&self) -> &str {
        match self {
            Self::Inline { buf, len } => {
                std::str::from_utf8(&buf[..*len as usize]).unwrap_or_default()
            }
            Self::Heap(s) => s.as_str(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.as_bytes().is_empty()
    }

    #[inline]
    fn len(&self) -> usize {
        self.as_bytes().len()
    }
}

impl PartialEq for SmallDigits {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

impl Eq for SmallDigits {}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct ExactDecimal {
    negative: bool,
    digits: SmallDigits,
    exp10: i128,
}

impl ExactDecimal {
    pub(super) fn parse(raw: &str) -> Option<Self> {
        let s = raw.trim();
        let bytes = s.as_bytes();
        let mut i = 0usize;
        let negative = if bytes.get(i) == Some(&b'-') {
            i += 1;
            true
        } else {
            false
        };
        let int_start = i;
        match *bytes.get(i)? {
            b'0' => i += 1,
            b'1'..=b'9' => {
                i += 1;
                while bytes.get(i).is_some_and(u8::is_ascii_digit) {
                    i += 1;
                }
            }
            _ => return None,
        }
        let int_digits = &s[int_start..i];
        let frac_digits = if bytes.get(i) == Some(&b'.') {
            i += 1;
            let frac_start = i;
            while bytes.get(i).is_some_and(u8::is_ascii_digit) {
                i += 1;
            }
            if i == frac_start {
                return None;
            }
            &s[frac_start..i]
        } else {
            ""
        };
        let parsed_exp = if matches!(bytes.get(i), Some(b'e' | b'E')) {
            i += 1;
            let exp_neg = match bytes.get(i) {
                Some(b'-') => {
                    i += 1;
                    true
                }
                Some(b'+') => {
                    i += 1;
                    false
                }
                _ => false,
            };
            let exp_start = i;
            while bytes.get(i).is_some_and(u8::is_ascii_digit) {
                i += 1;
            }
            if i == exp_start {
                return None;
            }
            let mut exp_mag: i128 = 0;
            for &b in &bytes[exp_start..i] {
                exp_mag = exp_mag.checked_mul(10)?.checked_add(i128::from(b - b'0'))?;
            }
            if exp_neg {
                exp_mag.checked_neg()?
            } else {
                exp_mag
            }
        } else {
            0i128
        };
        if i != bytes.len() {
            return None;
        }
        if frac_digits.is_empty() {
            let trimmed = int_digits.trim_start_matches('0');
            if trimmed.is_empty() {
                return Some(Self {
                    negative: false,
                    digits: SmallDigits::empty(),
                    exp10: 0,
                });
            }
            let trimmed_end = trimmed.trim_end_matches('0');
            let trailing_zeros = (trimmed.len() - trimmed_end.len()) as i128;
            let exp10 = parsed_exp.checked_add(trailing_zeros)?;
            return Some(Self {
                negative,
                digits: SmallDigits::from_ascii_digits(trimmed_end),
                exp10,
            });
        }
        if int_digits == "0" {
            let trimmed = frac_digits.trim_start_matches('0');
            if trimmed.is_empty() {
                return Some(Self {
                    negative: false,
                    digits: SmallDigits::empty(),
                    exp10: 0,
                });
            }
            let trimmed_end = trimmed.trim_end_matches('0');
            let trailing_zeros = (trimmed.len() - trimmed_end.len()) as i128;
            let exp10 = parsed_exp
                .checked_sub(frac_digits.len() as i128)?
                .checked_add(trailing_zeros)?;
            return Some(Self {
                negative,
                digits: SmallDigits::from_ascii_digits(trimmed_end),
                exp10,
            });
        }
        let combined_len = int_digits.len() + frac_digits.len();
        if combined_len <= 32 {
            let mut stack = [0u8; 32];
            stack[..int_digits.len()].copy_from_slice(int_digits.as_bytes());
            stack[int_digits.len()..combined_len].copy_from_slice(frac_digits.as_bytes());
            let mut start = 0usize;
            while start < combined_len && stack[start] == b'0' {
                start += 1;
            }
            if start == combined_len {
                return Some(Self {
                    negative: false,
                    digits: SmallDigits::empty(),
                    exp10: 0,
                });
            }
            let mut end = combined_len;
            while end > start && stack[end - 1] == b'0' {
                end -= 1;
            }
            let trailing_zeros = (combined_len - end) as i128;
            let exp10 = parsed_exp
                .checked_sub(frac_digits.len() as i128)?
                .checked_add(trailing_zeros)?;
            let mut buf = [0u8; 32];
            let len = end - start;
            buf[..len].copy_from_slice(&stack[start..end]);
            return Some(Self {
                negative,
                digits: SmallDigits::Inline {
                    buf,
                    len: len as u8,
                },
                exp10,
            });
        }
        let mut all_digits = String::with_capacity(combined_len);
        all_digits.push_str(int_digits);
        all_digits.push_str(frac_digits);
        let trimmed = all_digits.trim_start_matches('0');
        if trimmed.is_empty() {
            return Some(Self {
                negative: false,
                digits: SmallDigits::empty(),
                exp10: 0,
            });
        }
        let trimmed_end = trimmed.trim_end_matches('0');
        let trailing_zeros = (trimmed.len() - trimmed_end.len()) as i128;
        let exp10 = parsed_exp
            .checked_sub(frac_digits.len() as i128)?
            .checked_add(trailing_zeros)?;
        Some(Self {
            negative,
            digits: SmallDigits::from_ascii_digits(trimmed_end),
            exp10,
        })
    }

    fn neg_u128_to_i128(mag: u128) -> Option<i128> {
        if mag == (i128::MAX as u128) + 1 {
            Some(i128::MIN)
        } else {
            i128::try_from(mag).ok().map(|v| -v)
        }
    }

    fn exact_int_i128(&self) -> Option<i128> {
        if self.digits.is_empty() {
            return Some(0);
        }
        if self.exp10 < 0 || self.exp10 > 39 {
            return None;
        }
        let mut mag: u128 = 0;
        for &b in self.digits.as_bytes() {
            mag = mag.checked_mul(10)?.checked_add(u128::from(b - b'0'))?;
        }
        for _ in 0..self.exp10 {
            mag = mag.checked_mul(10)?;
        }
        if self.negative {
            Self::neg_u128_to_i128(mag)
        } else {
            i128::try_from(mag).ok()
        }
    }

    fn floor_i128(&self) -> Option<i128> {
        if self.digits.is_empty() || self.exp10 >= 0 {
            return self.exact_int_i128();
        }
        let frac_len = self.exp10.unsigned_abs();
        if frac_len >= self.digits.len() as u128 {
            return Some(if self.negative { -1 } else { 0 });
        }
        let int_len = self.digits.len() - (frac_len as usize);
        let mag: u128 = self.digits.as_str()[..int_len].parse().ok()?;
        if self.negative {
            Self::neg_u128_to_i128(mag.checked_add(1)?)
        } else {
            i128::try_from(mag).ok()
        }
    }

    fn ceil_i128(&self) -> Option<i128> {
        if self.digits.is_empty() || self.exp10 >= 0 {
            return self.exact_int_i128();
        }
        let frac_len = self.exp10.unsigned_abs();
        if frac_len >= self.digits.len() as u128 {
            return Some(if self.negative { 0 } else { 1 });
        }
        let int_len = self.digits.len() - (frac_len as usize);
        let mag: u128 = self.digits.as_str()[..int_len].parse().ok()?;
        if self.negative {
            Self::neg_u128_to_i128(mag)
        } else {
            i128::try_from(mag.checked_add(1)?).ok()
        }
    }
}

/// Flat-arena structural view of JSON text preserving raw numeric tokens in a
/// single iterative linear pass with borrowed unescaped keys, key unescaping,
/// and last-key-wins object semantics matching `serde_json::Value`.
///
/// Backed by a thread-local reusable `'static` [`RawArenaStorage`] so
/// steady-state calls avoid heap allocations and per-key `Drop` loops.
pub(super) struct RawJson<'a> {
    raw: &'a str,
    storage: Option<RawArenaStorage>,
    root: RawNodeId,
}

impl Drop for RawJson<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some(storage) = self.storage.take() {
            return_raw_arena_storage(storage);
        }
    }
}

#[inline]
fn parse_raw_key(
    raw: &str,
    bytes: &[u8],
    start: usize,
    escaped_keys: &mut Vec<String>,
) -> Option<(RawKey, usize)> {
    if bytes.get(start) != Some(&b'"') {
        return None;
    }
    let body_start = start + 1;
    let first = first_json_escape_byte(&bytes[body_start..])?;
    let hit_pos = body_start + first;
    match bytes[hit_pos] {
        b'"' => {
            let s = u32::try_from(body_start).ok()?;
            let l = u32::try_from(first).ok()?;
            Some((RawKey::Span { start: s, len: l }, hit_pos + 1))
        }
        b'\\' => {
            let next = hit_pos.checked_add(2)?;
            let end = skip_json_string_body(bytes, next)?;
            let unescaped: String = serde_json::from_str(&raw[start..end]).ok()?;
            let idx = u32::try_from(escaped_keys.len()).ok()?;
            escaped_keys.push(unescaped);
            Some((RawKey::Escaped(idx), end))
        }
        // Unescaped ASCII control character `< 0x20` is rejected by `serde_json::from_str`.
        _ => None,
    }
}

impl<'a> RawJson<'a> {
    fn parse_into(raw: &str, storage: &mut RawArenaStorage) -> Option<RawNodeId> {
        let bytes = raw.as_bytes();
        let mut pos = skip_json_ws(bytes, 0);
        let mut hasher: Option<FastStrBuildHasher> = None;

        #[inline]
        fn push_node(nodes: &mut Vec<RawNode>, node: RawNode) -> Option<RawNodeId> {
            let idx = nodes.len();
            if idx >= (u32::MAX - 1) as usize {
                return None;
            }
            nodes.push(node);
            Some(RawNodeId(idx as u32))
        }

        loop {
            pos = skip_json_ws(bytes, pos);
            let mut value = match *bytes.get(pos)? {
                b'{' => {
                    pos = skip_json_ws(bytes, pos + 1);
                    if bytes.get(pos) == Some(&b'}') {
                        pos += 1;
                        push_node(
                            &mut storage.nodes,
                            RawNode::SmallObject { start: 0, len: 0 },
                        )?
                    } else {
                        if storage.stack.len() >= MAX_RAW_JSON_DEPTH {
                            return None;
                        }
                        let (key, key_end) =
                            parse_raw_key(raw, bytes, pos, &mut storage.escaped_keys)?;
                        pos = skip_json_ws(bytes, key_end);
                        if bytes.get(pos) != Some(&b':') {
                            return None;
                        }
                        pos += 1;
                        storage.stack.push(ParseFrame::Object {
                            start: storage.obj_staging.len(),
                            key,
                        });
                        continue;
                    }
                }
                b'[' => {
                    pos = skip_json_ws(bytes, pos + 1);
                    if bytes.get(pos) == Some(&b']') {
                        pos += 1;
                        push_node(&mut storage.nodes, RawNode::Array { start: 0, len: 0 })?
                    } else {
                        if storage.stack.len() >= MAX_RAW_JSON_DEPTH {
                            return None;
                        }
                        storage.stack.push(ParseFrame::Array {
                            start: storage.arr_staging.len(),
                        });
                        continue;
                    }
                }
                b'"' => {
                    pos = skip_json_string(bytes, pos)?;
                    RawNodeId::OTHER
                }
                b'-' | b'0'..=b'9' => {
                    let start = pos;
                    let end = skip_json_scalar(bytes, start)?;
                    pos = end;
                    let s = u32::try_from(start).ok()?;
                    let l = u32::try_from(end - start).ok()?;
                    push_node(&mut storage.nodes, RawNode::Number { start: s, len: l })?
                }
                _ => {
                    pos = skip_json_scalar(bytes, pos)?;
                    RawNodeId::OTHER
                }
            };

            loop {
                let Some(top) = storage.stack.last_mut() else {
                    return (skip_json_ws(bytes, pos) == bytes.len()).then_some(value);
                };
                match top {
                    ParseFrame::Object { key, .. } => {
                        let k = *key;
                        storage.obj_staging.push((k, value));
                        pos = skip_json_ws(bytes, pos);
                        match *bytes.get(pos)? {
                            b',' => {
                                pos = skip_json_ws(bytes, pos + 1);
                                let (next_key, key_end) =
                                    parse_raw_key(raw, bytes, pos, &mut storage.escaped_keys)?;
                                pos = skip_json_ws(bytes, key_end);
                                if bytes.get(pos) != Some(&b':') {
                                    return None;
                                }
                                pos += 1;
                                *key = next_key;
                                break;
                            }
                            b'}' => {
                                pos += 1;
                                let Some(ParseFrame::Object { start, .. }) = storage.stack.pop()
                                else {
                                    return None;
                                };
                                let len = storage.obj_staging.len() - start;
                                let node = if len <= SMALL_OBJECT_MAX {
                                    let entry_start = u32::try_from(storage.entries.len()).ok()?;
                                    let entry_len = u32::try_from(len).ok()?;
                                    storage
                                        .entries
                                        .extend_from_slice(&storage.obj_staging[start..]);
                                    storage.obj_staging.truncate(start);
                                    RawNode::SmallObject {
                                        start: entry_start,
                                        len: entry_len,
                                    }
                                } else {
                                    let build =
                                        *hasher.get_or_insert_with(FastStrBuildHasher::default);
                                    let mut map = HashMap::with_capacity_and_hasher(len, build);
                                    for &(ek, ev) in &storage.obj_staging[start..] {
                                        let ks = match ek {
                                            RawKey::Span { start: s, len: l } => {
                                                let s = s as usize;
                                                raw[s..s + l as usize].to_owned()
                                            }
                                            RawKey::Escaped(idx) => {
                                                storage.escaped_keys[idx as usize].clone()
                                            }
                                        };
                                        map.insert(ks, ev);
                                    }
                                    storage.obj_staging.truncate(start);
                                    let map_idx = u32::try_from(storage.large_maps.len()).ok()?;
                                    storage.large_maps.push(map);
                                    RawNode::LargeObject(map_idx)
                                };
                                value = push_node(&mut storage.nodes, node)?;
                            }
                            _ => return None,
                        }
                    }
                    ParseFrame::Array { .. } => {
                        storage.arr_staging.push(value);
                        pos = skip_json_ws(bytes, pos);
                        match *bytes.get(pos)? {
                            b',' => {
                                pos += 1;
                                break;
                            }
                            b']' => {
                                pos += 1;
                                let Some(ParseFrame::Array { start }) = storage.stack.pop() else {
                                    return None;
                                };
                                let item_start = u32::try_from(storage.items.len()).ok()?;
                                let item_len =
                                    u32::try_from(storage.arr_staging.len() - start).ok()?;
                                storage
                                    .items
                                    .extend_from_slice(&storage.arr_staging[start..]);
                                storage.arr_staging.truncate(start);
                                value = push_node(
                                    &mut storage.nodes,
                                    RawNode::Array {
                                        start: item_start,
                                        len: item_len,
                                    },
                                )?;
                            }
                            _ => return None,
                        }
                    }
                }
            }
        }
    }

    pub(super) fn parse(raw: &'a str) -> Option<Self> {
        let mut storage = take_raw_arena_storage();
        if let Some(root) = Self::parse_into(raw, &mut storage) {
            Some(Self {
                raw,
                storage: Some(storage),
                root,
            })
        } else {
            return_raw_arena_storage(storage);
            None
        }
    }

    #[inline]
    fn storage(&self) -> &RawArenaStorage {
        self.storage
            .as_ref()
            .expect("RawJson storage is always present until Drop")
    }

    #[inline]
    pub(super) fn root(&self) -> RawNodeId {
        self.root
    }

    #[inline]
    pub(super) fn as_object(&self, id: RawNodeId) -> Option<RawObjectId> {
        if id == RawNodeId::OTHER {
            return None;
        }
        match self.storage().nodes.get(id.0 as usize)? {
            RawNode::SmallObject { start, len } => Some(RawObjectId::Small {
                start: *start,
                len: *len,
            }),
            RawNode::LargeObject(idx) => Some(RawObjectId::Large(*idx)),
            _ => None,
        }
    }

    #[inline]
    pub(super) fn object_get(&self, obj: RawObjectId, key: &str) -> Option<RawNodeId> {
        let storage = self.storage();
        match obj {
            RawObjectId::Small { start, len } => {
                let s = start as usize;
                let e = s + len as usize;
                let key_bytes = key.as_bytes();
                let key_len = key_bytes.len();
                let raw_bytes = self.raw.as_bytes();
                // Reverse scan preserves exact last-key-wins semantics on duplicate keys.
                for &(k, id) in storage.entries[s..e].iter().rev() {
                    let matched = match k {
                        RawKey::Span { start: ks, len: kl } => {
                            kl as usize == key_len
                                && &raw_bytes[ks as usize..ks as usize + key_len] == key_bytes
                        }
                        RawKey::Escaped(idx) => {
                            storage.escaped_keys[idx as usize].as_bytes() == key_bytes
                        }
                    };
                    if matched {
                        return Some(id);
                    }
                }
                None
            }
            RawObjectId::Large(idx) => storage.large_maps[idx as usize].get(key).copied(),
        }
    }

    #[inline]
    pub(super) fn as_array(&self, id: RawNodeId) -> Option<&[RawNodeId]> {
        if id == RawNodeId::OTHER {
            return None;
        }
        let storage = self.storage();
        match storage.nodes.get(id.0 as usize)? {
            RawNode::Array { start, len } => {
                let s = *start as usize;
                Some(&storage.items[s..s + *len as usize])
            }
            _ => None,
        }
    }

    #[inline]
    fn as_number_token(&self, id: RawNodeId) -> Option<&'a str> {
        if id == RawNodeId::OTHER {
            return None;
        }
        match self.storage().nodes.get(id.0 as usize)? {
            RawNode::Number { start, len } => {
                let s = *start as usize;
                Some(&self.raw[s..s + *len as usize])
            }
            _ => None,
        }
    }
}

/// Zero-allocation syntax validator matching [`RawJson::parse`]'s exact grammar,
/// key-escape validation, and [`MAX_RAW_JSON_DEPTH`] limit without constructing
/// a `RawJson` DOM tree.
pub(super) fn validate_raw_json_syntax(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    let mut pos = skip_json_ws(bytes, 0);
    // Inline 64-level bitstack (`1` = Object, `0` = Array) + overflow vector
    // for nesting depths 64..MAX_RAW_JSON_DEPTH.
    let mut stack_bits: u64 = 0;
    let mut stack_overflow: Vec<bool> = Vec::new();
    let mut depth: usize = 0;

    loop {
        pos = skip_json_ws(bytes, pos);
        let Some(&b) = bytes.get(pos) else {
            return false;
        };
        match b {
            b'{' => {
                pos = skip_json_ws(bytes, pos + 1);
                if bytes.get(pos) == Some(&b'}') {
                    pos += 1;
                } else {
                    if depth >= MAX_RAW_JSON_DEPTH {
                        return false;
                    }
                    let Some(key_end) = validate_json_string_key(raw, bytes, pos) else {
                        return false;
                    };
                    pos = skip_json_ws(bytes, key_end);
                    if bytes.get(pos) != Some(&b':') {
                        return false;
                    }
                    pos += 1;
                    if depth < 64 {
                        stack_bits |= 1u64 << depth;
                    } else {
                        stack_overflow.push(true);
                    }
                    depth += 1;
                    continue;
                }
            }
            b'[' => {
                pos = skip_json_ws(bytes, pos + 1);
                if bytes.get(pos) == Some(&b']') {
                    pos += 1;
                } else {
                    if depth >= MAX_RAW_JSON_DEPTH {
                        return false;
                    }
                    if depth < 64 {
                        stack_bits &= !(1u64 << depth);
                    } else {
                        stack_overflow.push(false);
                    }
                    depth += 1;
                    continue;
                }
            }
            b'"' => {
                let Some(next) = skip_json_string(bytes, pos) else {
                    return false;
                };
                pos = next;
            }
            _ => {
                let Some(next) = skip_json_scalar(bytes, pos) else {
                    return false;
                };
                pos = next;
            }
        }

        loop {
            if depth == 0 {
                return skip_json_ws(bytes, pos) == bytes.len();
            }
            let top_is_object = if depth <= 64 {
                (stack_bits & (1u64 << (depth - 1))) != 0
            } else {
                stack_overflow[depth - 65]
            };
            pos = skip_json_ws(bytes, pos);
            let Some(&delim) = bytes.get(pos) else {
                return false;
            };
            if top_is_object {
                match delim {
                    b',' => {
                        pos = skip_json_ws(bytes, pos + 1);
                        let Some(key_end) = validate_json_string_key(raw, bytes, pos) else {
                            return false;
                        };
                        pos = skip_json_ws(bytes, key_end);
                        if bytes.get(pos) != Some(&b':') {
                            return false;
                        }
                        pos += 1;
                        break;
                    }
                    b'}' => {
                        pos += 1;
                        if depth > 64 {
                            stack_overflow.pop();
                        }
                        depth -= 1;
                    }
                    _ => return false,
                }
            } else {
                match delim {
                    b',' => {
                        pos += 1;
                        break;
                    }
                    b']' => {
                        pos += 1;
                        if depth > 64 {
                            stack_overflow.pop();
                        }
                        depth -= 1;
                    }
                    _ => return false,
                }
            }
        }
    }
}

pub(super) fn resolve_raw_pointer(arena: &RawJson<'_>, pointer: &str) -> Option<RawNodeId> {
    let mut current = arena.root();
    if pointer.is_empty() {
        return Some(current);
    }
    if !pointer.starts_with('/') {
        return None;
    }
    for token in pointer[1..].split('/') {
        if !token.contains('~') {
            if let Some(obj) = arena.as_object(current) {
                current = arena.object_get(obj, token)?;
            } else if let Some(items) = arena.as_array(current) {
                current = *items.get(token.parse::<usize>().ok()?)?;
            } else {
                return None;
            }
        } else {
            let unescaped = token.replace("~1", "/").replace("~0", "~");
            if let Some(obj) = arena.as_object(current) {
                current = arena.object_get(obj, unescaped.as_str())?;
            } else if let Some(items) = arena.as_array(current) {
                current = *items.get(unescaped.parse::<usize>().ok()?)?;
            } else {
                return None;
            }
        }
    }
    Some(current)
}

#[inline(always)]
fn skip_json_ws(bytes: &[u8], mut i: usize) -> usize {
    // Compact JSON has > 99% bytes `> b' '`, so short-circuit with one compare.
    while let Some(&b) = bytes.get(i) {
        if b > b' ' || !matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            break;
        }
        i += 1;
    }
    i
}

#[inline]
fn skip_json_string_body(bytes: &[u8], i: usize) -> Option<usize> {
    simd::skip_json_string_body(bytes, i)
}

#[inline]
pub(super) fn skip_json_string(bytes: &[u8], start: usize) -> Option<usize> {
    if bytes.get(start) != Some(&b'"') {
        return None;
    }
    skip_json_string_body(bytes, start + 1)
}

/// Parse a JSON object key at `start`, borrowing `&raw[start+1..end-1]` with
/// zero allocation when no escape or control character is present, and falling
/// back to `serde_json::from_str::<String>` for escaped keys.
#[inline]
fn parse_json_string_key<'a>(
    raw: &'a str,
    bytes: &[u8],
    start: usize,
) -> Option<(Cow<'a, str>, usize)> {
    if bytes.get(start) != Some(&b'"') {
        return None;
    }
    let body_start = start + 1;
    let first = first_json_escape_byte(&bytes[body_start..])?;
    let hit_pos = body_start + first;
    match bytes[hit_pos] {
        b'"' => Some((Cow::Borrowed(&raw[body_start..hit_pos]), hit_pos + 1)),
        b'\\' => {
            let next = hit_pos.checked_add(2)?;
            let end = skip_json_string_body(bytes, next)?;
            let unescaped: String = serde_json::from_str(&raw[start..end]).ok()?;
            Some((Cow::Owned(unescaped), end))
        }
        // Unescaped ASCII control character `< 0x20` is rejected by `serde_json::from_str`.
        _ => None,
    }
}

/// Validate a JSON object key at `start` with zero heap allocation on unescaped
/// keys, matching `serde_json::from_str::<String>(&raw[start..end]).is_ok()`.
#[inline]
fn validate_json_string_key(raw: &str, bytes: &[u8], start: usize) -> Option<usize> {
    if bytes.get(start) != Some(&b'"') {
        return None;
    }
    let body_start = start + 1;
    let first = first_json_escape_byte(&bytes[body_start..])?;
    let hit_pos = body_start + first;
    match bytes[hit_pos] {
        b'"' => Some(hit_pos + 1),
        b'\\' => {
            let next = hit_pos.checked_add(2)?;
            let end = skip_json_string_body(bytes, next)?;
            let _: String = serde_json::from_str(&raw[start..end]).ok()?;
            Some(end)
        }
        _ => None,
    }
}

const SCALAR_STOP: [bool; 256] = {
    let mut t = [false; 256];
    t[b' ' as usize] = true;
    t[b'\t' as usize] = true;
    t[b'\r' as usize] = true;
    t[b'\n' as usize] = true;
    t[b',' as usize] = true;
    t[b'}' as usize] = true;
    t[b']' as usize] = true;
    t
};

#[inline]
fn skip_json_scalar(bytes: &[u8], start: usize) -> Option<usize> {
    let mut pos = start;
    while let Some(&b) = bytes.get(pos) {
        if SCALAR_STOP[b as usize] {
            break;
        }
        pos += 1;
    }
    (pos > start).then_some(pos)
}

#[inline]
fn skip_json_value(bytes: &[u8], start: usize) -> Option<usize> {
    let i = skip_json_ws(bytes, start);
    match *bytes.get(i)? {
        b'"' => skip_json_string(bytes, i),
        b'{' | b'[' => simd::skip_json_container_body(bytes, i + 1),
        _ => skip_json_scalar(bytes, i),
    }
}

/// Scans top-level fields of a JSON object without allocating a `HashMap`,
/// extracting only the keys named in `wanted` (keeping the last occurrence on
/// duplicate keys to match `serde_json::Value` and `raw_json_object_fields`).
///
/// Scanning stops at the top-level closing `}` and ignores any trailing bytes
/// (unlike [`raw_json_array_elements`], which requires exact end-of-input), so
/// `validate_raw_request_schema_bounds` still validates the leading JSON object
/// even if trailing junk follows it. All serving callers pass bodies already
/// validated by `serde_json`.
fn extract_object_fields<'a, const N: usize>(
    raw: &'a str,
    wanted: [&str; N],
) -> Option<[Option<&'a str>; N]> {
    let s = raw.trim();
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'{') {
        return None;
    }
    let mut found = [None; N];
    let mut pos = skip_json_ws(bytes, 1);
    if bytes.get(pos) == Some(&b'}') {
        return Some(found);
    }
    loop {
        let (key, key_end) = parse_json_string_key(s, bytes, pos)?;
        pos = skip_json_ws(bytes, key_end);
        if bytes.get(pos) != Some(&b':') {
            return None;
        }
        pos = skip_json_ws(bytes, pos + 1);
        let val_start = pos;
        let val_end = skip_json_value(bytes, val_start)?;
        let key_str: &str = key.as_ref();
        for (slot, &target) in found.iter_mut().zip(&wanted) {
            if key_str == target {
                *slot = Some(s[val_start..val_end].trim());
            }
        }
        pos = skip_json_ws(bytes, val_end);
        match *bytes.get(pos)? {
            b',' => pos = skip_json_ws(bytes, pos + 1),
            b'}' => return Some(found),
            _ => return None,
        }
    }
}

/// Scans top-level elements of a `serde_json`-validated JSON array.
fn raw_json_array_elements(raw: &str) -> Option<Vec<&str>> {
    let s = raw.trim();
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'[') {
        return None;
    }
    let mut out = Vec::with_capacity(8);
    let mut pos = skip_json_ws(bytes, 1);
    if bytes.get(pos) == Some(&b']') {
        return (skip_json_ws(bytes, pos + 1) == bytes.len()).then_some(out);
    }
    loop {
        let val_start = pos;
        let val_end = skip_json_value(bytes, val_start)?;
        out.push(s[val_start..val_end].trim());
        pos = skip_json_ws(bytes, val_end);
        match *bytes.get(pos)? {
            b',' => pos = skip_json_ws(bytes, pos + 1),
            b']' => return (skip_json_ws(bytes, pos + 1) == bytes.len()).then_some(out),
            _ => return None,
        }
    }
}

struct ParsedBound {
    decimal: ExactDecimal,
    f64_val: f64,
}

fn refuse_bound(state: &mut ValidationState<'_>, kw: &'static str, reason: &str) -> SchemaRefusal {
    state.push_path(PathSeg::Key(kw));
    let refusal = state.refuse(kw, reason);
    state.pop_path();
    refusal
}

fn parse_numeric_bound(
    kw: &'static str,
    val: Option<&Value>,
    raw_fields: Option<RawObjectId>,
    state: &mut ValidationState<'_>,
) -> Result<Option<ParsedBound>, SchemaRefusal> {
    let Some(v) = val else {
        return Ok(None);
    };
    let Some(f64_val) = v.as_f64().filter(|x| x.is_finite()) else {
        return Err(refuse_bound(state, kw, "must be a finite number"));
    };
    let mut stack_buf = StackFmtBuf::new();
    let raw_token_owned;
    let raw_token = match (state.raw_root, raw_fields) {
        (Some(arena), Some(fields)) => arena
            .object_get(fields, kw)
            .and_then(|id| arena.as_number_token(id))
            .ok_or_else(|| refuse_bound(state, kw, "must be a finite number"))?,
        _ => match write!(&mut stack_buf, "{v}")
            .ok()
            .and_then(|()| stack_buf.as_str())
        {
            Some(s) => s,
            None => {
                raw_token_owned = v.to_string();
                raw_token_owned.as_str()
            }
        },
    };
    let decimal = ExactDecimal::parse(raw_token)
        .ok_or_else(|| refuse_bound(state, kw, "must be a finite number"))?;
    Ok(Some(ParsedBound { decimal, f64_val }))
}

fn effective_f64_min(min: Option<f64>, excl_min: Option<f64>) -> (Option<f64>, bool) {
    match (min, excl_min) {
        (Some(mn), Some(xmn)) => {
            if xmn >= mn {
                (Some(xmn), true)
            } else {
                (Some(mn), false)
            }
        }
        (Some(mn), None) => (Some(mn), false),
        (None, Some(xmn)) => (Some(xmn), true),
        (None, None) => (None, false),
    }
}

fn effective_f64_max(max: Option<f64>, excl_max: Option<f64>) -> (Option<f64>, bool) {
    match (max, excl_max) {
        (Some(mx), Some(xmx)) => {
            if xmx <= mx {
                (Some(xmx), true)
            } else {
                (Some(mx), false)
            }
        }
        (Some(mx), None) => (Some(mx), false),
        (None, Some(xmx)) => (Some(xmx), true),
        (None, None) => (None, false),
    }
}

fn numeric_modes(type_val: Option<&Value>) -> (bool, bool) {
    match type_val {
        // An omitted `type` with numeric bounds compiles as a numeric (float)
        // constraint in llguidance.
        None => (false, true),
        Some(Value::String(s)) => (s == "integer", s == "number"),
        Some(Value::Array(items)) => {
            let mut is_int = false;
            let mut is_num = false;
            for item in items {
                if let Some(s) = item.as_str() {
                    if s == "integer" {
                        is_int = true;
                    } else if s == "number" {
                        is_num = true;
                    }
                }
            }
            (is_int, is_num)
        }
        Some(_) => (false, false),
    }
}

/// Verify that every numeric range bound captured in `bounds` can be enforced
/// by `llguidance` at its exact decimal value.
pub(super) fn validate_node_exact_bounds(
    bounds: &NodeBounds<'_>,
    raw_fields: Option<RawObjectId>,
    state: &mut ValidationState<'_>,
) -> Result<(), SchemaRefusal> {
    if !bounds.has_any() {
        return Ok(());
    }
    let (checks_integer, checks_number) = numeric_modes(bounds.type_val);
    if !checks_integer && !checks_number {
        return Ok(());
    }

    let min = parse_numeric_bound("minimum", bounds.minimum, raw_fields, state)?;
    let max = parse_numeric_bound("maximum", bounds.maximum, raw_fields, state)?;
    let excl_min = parse_numeric_bound(
        "exclusiveMinimum",
        bounds.exclusive_minimum,
        raw_fields,
        state,
    )?;
    let excl_max = parse_numeric_bound(
        "exclusiveMaximum",
        bounds.exclusive_maximum,
        raw_fields,
        state,
    )?;

    let (llg_min_f, llg_min_excl) = effective_f64_min(
        min.as_ref().map(|b| b.f64_val),
        excl_min.as_ref().map(|b| b.f64_val),
    );
    let (llg_max_f, llg_max_excl) = effective_f64_max(
        max.as_ref().map(|b| b.f64_val),
        excl_max.as_ref().map(|b| b.f64_val),
    );

    if checks_integer {
        let min_incl = match &min {
            Some(b) => Some(b.decimal.ceil_i128().ok_or_else(|| {
                refuse_bound(
                    state,
                    "minimum",
                    "cannot be represented exactly as an integer range bound",
                )
            })?),
            None => None,
        };
        let min_excl = match &excl_min {
            Some(b) => Some(
                b.decimal
                    .floor_i128()
                    .and_then(|v| v.checked_add(1))
                    .ok_or_else(|| {
                        refuse_bound(
                            state,
                            "exclusiveMinimum",
                            "cannot be represented exactly as an integer range bound",
                        )
                    })?,
            ),
            None => None,
        };
        let (exact_min, min_kw) = match (min_incl, min_excl) {
            (Some(a), Some(b)) => {
                if b >= a {
                    (Some(b), "exclusiveMinimum")
                } else {
                    (Some(a), "minimum")
                }
            }
            (Some(a), None) => (Some(a), "minimum"),
            (None, Some(b)) => (Some(b), "exclusiveMinimum"),
            (None, None) => (None, "minimum"),
        };

        let max_incl = match &max {
            Some(b) => Some(b.decimal.floor_i128().ok_or_else(|| {
                refuse_bound(
                    state,
                    "maximum",
                    "cannot be represented exactly as an integer range bound",
                )
            })?),
            None => None,
        };
        let max_excl = match &excl_max {
            Some(b) => Some(
                b.decimal
                    .ceil_i128()
                    .and_then(|v| v.checked_sub(1))
                    .ok_or_else(|| {
                        refuse_bound(
                            state,
                            "exclusiveMaximum",
                            "cannot be represented exactly as an integer range bound",
                        )
                    })?,
            ),
            None => None,
        };
        let (exact_max, max_kw) = match (max_incl, max_excl) {
            (Some(a), Some(b)) => {
                if b <= a {
                    (Some(b), "exclusiveMaximum")
                } else {
                    (Some(a), "maximum")
                }
            }
            (Some(a), None) => (Some(a), "maximum"),
            (None, Some(b)) => (Some(b), "exclusiveMaximum"),
            (None, None) => (None, "maximum"),
        };

        // Mirror llguidance's binary64 integer-bound normalization and reject
        // whenever binary64 conversion, exclusive adjustment, saturating casts,
        // or `i64::MIN` would distort the enforced integer interval.
        let llg_int_min = llg_min_f.map(|v| {
            let adj = if llg_min_excl {
                if v.fract() != 0.0 {
                    v.ceil()
                } else {
                    v + 1.0
                }
            } else {
                v.ceil()
            };
            adj as i64
        });
        let llg_int_max = llg_max_f.map(|v| {
            let adj = if llg_max_excl {
                if v.fract() != 0.0 {
                    v.floor()
                } else {
                    v - 1.0
                }
            } else {
                v.floor()
            };
            adj as i64
        });

        let exact_int_empty = matches!((exact_min, exact_max), (Some(lo), Some(hi)) if lo > hi);
        let llg_int_empty = matches!((llg_int_min, llg_int_max), (Some(lo), Some(hi)) if lo > hi)
            || matches!(
                (llg_min_f, llg_max_f),
                (Some(mn), Some(mx)) if mn > mx || (mn == mx && (llg_min_excl || llg_max_excl))
            );
        if exact_int_empty != llg_int_empty {
            let kw = bounds.first_present_kw();
            return Err(refuse_bound(
                state,
                kw,
                "integer range cannot be enforced at its exact decimal value",
            ));
        }
        // When both exact arithmetic and llguidance agree the integer branch is
        // empty, delegate satisfiability to llguidance (rejecting standalone
        // integer schemas while keeping satisfiable type-array / anyOf branches).
        if !exact_int_empty {
            if let Some(exact_lo) = exact_min {
                if !llg_int_min.is_some_and(|lo| lo != i64::MIN && i128::from(lo) == exact_lo) {
                    return Err(refuse_bound(
                        state,
                        min_kw,
                        "integer lower bound cannot be enforced at its exact decimal value",
                    ));
                }
            }
            if let Some(exact_hi) = exact_max {
                if !llg_int_max.is_some_and(|hi| hi != i64::MIN && i128::from(hi) == exact_hi) {
                    return Err(refuse_bound(
                        state,
                        max_kw,
                        "integer upper bound cannot be enforced at its exact decimal value",
                    ));
                }
            }
        }
    }

    if checks_number {
        for (kw, bound) in [
            ("exclusiveMaximum", &excl_max),
            ("exclusiveMinimum", &excl_min),
            ("maximum", &max),
            ("minimum", &min),
        ] {
            if let Some(b) = bound {
                // Fast path: every exact integer `|v| < 2^53` is exact in IEEE-754
                // binary64 and round-trips through shortest `f64` Display identically,
                // avoiding float formatting and decimal re-parsing for bounds like `0.0`/`1.0`.
                if let Some(iv) = b.decimal.exact_int_i128() {
                    if iv.unsigned_abs() < (1u128 << 53) && b.f64_val == (iv as f64) {
                        continue;
                    }
                }
                let mut stack_buf = StackFmtBuf::new();
                let owned;
                let formatted = match write!(&mut stack_buf, "{}", b.f64_val)
                    .ok()
                    .and_then(|()| stack_buf.as_str())
                {
                    Some(s) => s,
                    None => {
                        owned = format!("{}", b.f64_val);
                        owned.as_str()
                    }
                };
                if ExactDecimal::parse(formatted).as_ref() != Some(&b.decimal) {
                    return Err(refuse_bound(
                        state,
                        kw,
                        "cannot be enforced at its exact decimal value",
                    ));
                }
            }
        }

        if let (Some(lo), Some(hi)) = (llg_min_f, llg_max_f) {
            let num_empty = lo > hi || (lo == hi && (llg_min_excl || llg_max_excl));
            if !num_empty {
                // llguidance's `rx_float_range` emits `(-0)` for a singleton
                // `-0.0` bound (rejecting `0`) and makes the fractional suffix
                // optional when both endpoints share an integer part and the
                // lower-magnitude bound is an exclusive integer (over-admitting
                // the excluded integer endpoint or `-0`).
                let neg_zero_singleton =
                    lo == hi && lo == 0.0 && (lo.is_sign_negative() || hi.is_sign_negative());
                let same_pos_int_excl_lo = lo < hi
                    && lo >= 0.0
                    && llg_min_excl
                    && lo.fract() == 0.0
                    && lo.trunc() == hi.trunc();
                let same_neg_int_excl_hi = lo < hi
                    && hi < 0.0
                    && llg_max_excl
                    && hi.fract() == 0.0
                    && (-lo).trunc() == (-hi).trunc();
                let straddles_neg_unit_excl_zero =
                    lo < 0.0 && hi == 0.0 && llg_max_excl && (-lo).trunc() == 0.0;
                if neg_zero_singleton
                    || same_pos_int_excl_lo
                    || same_neg_int_excl_hi
                    || straddles_neg_unit_excl_zero
                {
                    let kw = if same_pos_int_excl_lo {
                        "exclusiveMinimum"
                    } else if same_neg_int_excl_hi || straddles_neg_unit_excl_zero {
                        "exclusiveMaximum"
                    } else if bounds.minimum.is_some() {
                        "minimum"
                    } else {
                        bounds.first_present_kw()
                    };
                    return Err(refuse_bound(
                        state,
                        kw,
                        "numeric range cannot be enforced at its exact decimal boundary",
                    ));
                }
            }
        }
    }

    Ok(())
}

/// Returns `true` if `value` contains any of the four numeric bound keywords
/// within `MAX_RAW_JSON_DEPTH`.
///
/// `MAX_RAW_JSON_DEPTH` (256) serves as a recursion-depth guard for walking
/// arbitrary already-parsed `serde_json::Value` trees across both full request
/// envelopes and nested schema subtrees (where each `MAX_SCHEMA_DEPTH = 64`
/// combinator can add both an object and an array level; `serde_json::from_str`
/// enforces its own 128-level recursion cap when parsing raw schema slices).
pub(super) fn schema_has_numeric_bound(value: &Value) -> bool {
    value_has_numeric_bound(value, 0)
}

#[inline]
fn is_bound_keyword_bytes(b: &[u8]) -> bool {
    match b.len() {
        7 => b == b"minimum" || b == b"maximum",
        16 => b == b"exclusiveMinimum" || b == b"exclusiveMaximum",
        _ => false,
    }
}

fn value_has_numeric_bound(value: &Value, depth: usize) -> bool {
    if depth > MAX_RAW_JSON_DEPTH {
        return false;
    }
    match value {
        Value::Object(map) => {
            // Single linear pass over `(k, v)` avoids 4 SipHash `contains_key`
            // probes per object (typically 2-5 keys).
            for (k, v) in map {
                if is_bound_keyword_bytes(k.as_bytes()) || value_has_numeric_bound(v, depth + 1) {
                    return true;
                }
            }
            false
        }
        Value::Array(items) => items
            .iter()
            .any(|item| value_has_numeric_bound(item, depth + 1)),
        _ => false,
    }
}

fn request_has_any_numeric_bound(req: &Value) -> bool {
    let Some(obj) = req.as_object() else {
        return false;
    };
    if let Some(rf) = obj.get("response_format") {
        if value_has_numeric_bound(rf, 0) {
            return true;
        }
    }
    if let Some(text) = obj.get("text") {
        if value_has_numeric_bound(text, 0) {
            return true;
        }
    }
    if let Some(output_config) = obj.get("output_config") {
        if value_has_numeric_bound(output_config, 0) {
            return true;
        }
    }
    if let Some(fmt) = obj.get("format").filter(|v| v.is_object()) {
        if value_has_numeric_bound(fmt, 0) {
            return true;
        }
    }
    if let Some(tools) = obj.get("tools").and_then(Value::as_array) {
        if tools.iter().any(|tool| value_has_numeric_bound(tool, 0)) {
            return true;
        }
    }
    false
}

/// Every numeric bound keyword (`minimum`, `maximum`, `exclusiveMinimum`,
/// `exclusiveMaximum`) contains the exact ASCII substring `"imum"`. When a raw
/// JSON slice contains neither `'\\'` (which could encode a `\uXXXX` escape)
/// nor `"imum"`, it cannot contain any numeric bound keyword.
#[inline]
pub(super) fn raw_schema_may_have_numeric_bound(raw_schema: &str) -> bool {
    simd::raw_schema_may_have_numeric_bound(raw_schema.as_bytes())
}

/// Recursion cap matching `serde_json::from_str`'s default nesting limit (128).
const RAW_VALUE_MATCH_MAX_DEPTH: usize = 128;

/// Zero-allocation exact structural & value check verifying that `raw_schema`
/// parses to the exact same JSON document as `expected`.
///
/// Because `ember-core` enables `serde_json`'s `preserve_order` feature, objects
/// parsed from `raw_body` preserve exact wire key order and have pairwise-distinct
/// keys, so lockstep comparison against `expected` simultaneously proves exact
/// key/value equality and the absence of duplicate keys in `raw_schema`. Any
/// mismatch, duplicate key, key reordering, syntax error, or nesting deeper than
/// `RAW_VALUE_MATCH_MAX_DEPTH` returns `false`, causing the caller to fall back to
/// `serde_json::from_str::<Value>(raw_schema)`.
fn raw_json_matches_value(raw_schema: &str, expected: &Value) -> bool {
    let bytes = raw_schema.as_bytes();
    let Some(end) = raw_json_matches_value_at(raw_schema, bytes, 0, expected, 0) else {
        return false;
    };
    skip_json_ws(bytes, end) == bytes.len()
}

fn raw_json_matches_value_at(
    raw: &str,
    bytes: &[u8],
    start: usize,
    expected: &Value,
    depth: usize,
) -> Option<usize> {
    if depth >= RAW_VALUE_MATCH_MAX_DEPTH {
        return None;
    }
    let mut pos = skip_json_ws(bytes, start);
    let &b = bytes.get(pos)?;
    match (b, expected) {
        (b'n', Value::Null) => {
            let end = skip_json_scalar(bytes, pos)?;
            (&raw[pos..end] == "null").then_some(end)
        }
        (b't', Value::Bool(true)) => {
            let end = skip_json_scalar(bytes, pos)?;
            (&raw[pos..end] == "true").then_some(end)
        }
        (b'f', Value::Bool(false)) => {
            let end = skip_json_scalar(bytes, pos)?;
            (&raw[pos..end] == "false").then_some(end)
        }
        (b'"', Value::String(expected_s)) => {
            let (parsed_s, end) = parse_json_string_key(raw, bytes, pos)?;
            (parsed_s.as_ref() == expected_s.as_str()).then_some(end)
        }
        (b'-' | b'0'..=b'9', Value::Number(expected_num)) => {
            let end = skip_json_scalar(bytes, pos)?;
            let parsed_num: serde_json::Number = serde_json::from_str(&raw[pos..end]).ok()?;
            if &parsed_num != expected_num {
                return None;
            }
            if let (Some(a), Some(b)) = (parsed_num.as_f64(), expected_num.as_f64()) {
                if a.to_bits() != b.to_bits() {
                    return None;
                }
            }
            Some(end)
        }
        (b'[', Value::Array(items)) => {
            pos = skip_json_ws(bytes, pos + 1);
            if items.is_empty() {
                return (bytes.get(pos) == Some(&b']')).then_some(pos + 1);
            }
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    if bytes.get(pos) != Some(&b',') {
                        return None;
                    }
                    pos += 1;
                }
                pos = raw_json_matches_value_at(raw, bytes, pos, item, depth + 1)?;
                pos = skip_json_ws(bytes, pos);
            }
            (bytes.get(pos) == Some(&b']')).then_some(pos + 1)
        }
        (b'{', Value::Object(map)) => {
            pos = skip_json_ws(bytes, pos + 1);
            if map.is_empty() {
                return (bytes.get(pos) == Some(&b'}')).then_some(pos + 1);
            }
            for (idx, (expected_k, expected_v)) in map.iter().enumerate() {
                if idx > 0 {
                    if bytes.get(pos) != Some(&b',') {
                        return None;
                    }
                    pos = skip_json_ws(bytes, pos + 1);
                }
                let (key, key_end) = parse_json_string_key(raw, bytes, pos)?;
                if key.as_ref() != expected_k.as_str() {
                    return None;
                }
                pos = skip_json_ws(bytes, key_end);
                if bytes.get(pos) != Some(&b':') {
                    return None;
                }
                pos = raw_json_matches_value_at(raw, bytes, pos + 1, expected_v, depth + 1)?;
                pos = skip_json_ws(bytes, pos);
            }
            (bytes.get(pos) == Some(&b'}')).then_some(pos + 1)
        }
        _ => None,
    }
}

fn check_raw_schema_slice(raw_schema: &str, parsed: Option<&Value>) -> Result<(), SchemaRefusal> {
    if !raw_schema_may_have_numeric_bound(raw_schema) {
        return Ok(());
    }
    if let Some(value) = parsed.filter(|v| raw_json_matches_value(raw_schema, v)) {
        if !value.is_object() || !value_has_numeric_bound(value, 0) {
            return Ok(());
        }
        return super::validate_with_raw_known_bounded(value, raw_schema);
    }
    let Ok(value) = serde_json::from_str::<Value>(raw_schema) else {
        return Ok(());
    };
    if !value.is_object() || !value_has_numeric_bound(&value, 0) {
        return Ok(());
    }
    super::validate_with_raw_known_bounded(&value, raw_schema)
}

/// Validate exact raw decimal numeric bounds for every structured-output and
/// tool schema carried in a raw HTTP request body (Chat Completions, Responses,
/// Messages, and Ollama surfaces).
///
/// Fast-paths in O(schema nodes) with zero scanning of `raw_body` when `req`
/// carries no numeric bound keywords (`minimum`, `maximum`, `exclusiveMinimum`,
/// `exclusiveMaximum`) in any schema container.
pub fn validate_raw_request_schema_bounds(
    req: &Value,
    raw_body: &[u8],
) -> Result<(), SchemaRefusal> {
    if !request_has_any_numeric_bound(req) {
        return Ok(());
    }
    let Ok(raw_text) = simd::fast_from_utf8(raw_body) else {
        return Ok(());
    };
    let Some([rf_raw, text_raw, oc_raw, fmt_raw, tools_raw]) = extract_object_fields(
        raw_text,
        [
            "response_format",
            "text",
            "output_config",
            "format",
            "tools",
        ],
    ) else {
        return Ok(());
    };
    let req_obj = req.as_object();
    if let Some(rf_raw) = rf_raw.filter(|s| raw_schema_may_have_numeric_bound(s)) {
        if let Some([Some(js_raw)]) = extract_object_fields(rf_raw, ["json_schema"]) {
            if let Some([Some(schema_raw)]) = extract_object_fields(js_raw, ["schema"]) {
                let parsed = req_obj
                    .and_then(|o| o.get("response_format"))
                    .and_then(|v| v.get("json_schema"))
                    .and_then(|v| v.get("schema"));
                check_raw_schema_slice(schema_raw, parsed)?;
            }
        }
    }
    if let Some(text_raw) = text_raw.filter(|s| raw_schema_may_have_numeric_bound(s)) {
        if let Some([Some(fmt_raw)]) = extract_object_fields(text_raw, ["format"]) {
            if let Some([Some(schema_raw)]) = extract_object_fields(fmt_raw, ["schema"]) {
                let parsed = req_obj
                    .and_then(|o| o.get("text"))
                    .and_then(|v| v.get("format"))
                    .and_then(|v| v.get("schema"));
                check_raw_schema_slice(schema_raw, parsed)?;
            }
        }
    }
    if let Some(oc_raw) = oc_raw.filter(|s| raw_schema_may_have_numeric_bound(s)) {
        if let Some([Some(fmt_raw)]) = extract_object_fields(oc_raw, ["format"]) {
            if let Some([Some(schema_raw)]) = extract_object_fields(fmt_raw, ["schema"]) {
                let parsed = req_obj
                    .and_then(|o| o.get("output_config"))
                    .and_then(|v| v.get("format"))
                    .and_then(|v| v.get("schema"));
                check_raw_schema_slice(schema_raw, parsed)?;
            }
        }
    }
    if let Some(fmt_raw) = fmt_raw {
        if fmt_raw.starts_with('{') {
            let parsed = req_obj.and_then(|o| o.get("format"));
            check_raw_schema_slice(fmt_raw, parsed)?;
        }
    }
    if let Some(tools_raw) = tools_raw.filter(|s| raw_schema_may_have_numeric_bound(s)) {
        if let Some(tools) = raw_json_array_elements(tools_raw) {
            let req_tools = req_obj
                .and_then(|o| o.get("tools"))
                .and_then(Value::as_array)
                .filter(|arr| arr.len() == tools.len());
            for (idx, tool_raw) in tools.into_iter().enumerate() {
                if !raw_schema_may_have_numeric_bound(tool_raw) {
                    continue;
                }
                let req_tool = req_tools.and_then(|arr| arr.get(idx));
                let Some([func_raw, params_raw, input_schema_raw, nested_tools_raw]) =
                    extract_object_fields(
                        tool_raw,
                        ["function", "parameters", "input_schema", "tools"],
                    )
                else {
                    continue;
                };
                if let Some(func_raw) = func_raw.filter(|s| raw_schema_may_have_numeric_bound(s)) {
                    if let Some([Some(params_raw)]) =
                        extract_object_fields(func_raw, ["parameters"])
                    {
                        let parsed = req_tool
                            .and_then(|t| t.get("function"))
                            .and_then(|f| f.get("parameters"));
                        check_raw_schema_slice(params_raw, parsed)?;
                    }
                }
                if let Some(params_raw) = params_raw {
                    let parsed = req_tool.and_then(|t| t.get("parameters"));
                    check_raw_schema_slice(params_raw, parsed)?;
                }
                if let Some(input_schema_raw) = input_schema_raw {
                    let parsed = req_tool.and_then(|t| t.get("input_schema"));
                    check_raw_schema_slice(input_schema_raw, parsed)?;
                }
                if let Some(nested_tools_raw) =
                    nested_tools_raw.filter(|s| raw_schema_may_have_numeric_bound(s))
                {
                    if let Some(nested_tools) = raw_json_array_elements(nested_tools_raw) {
                        let req_nested_tools = req_tool
                            .and_then(|t| t.get("tools"))
                            .and_then(Value::as_array)
                            .filter(|arr| arr.len() == nested_tools.len());
                        for (nidx, nested_raw) in nested_tools.into_iter().enumerate() {
                            if !raw_schema_may_have_numeric_bound(nested_raw) {
                                continue;
                            }
                            if let Some([Some(params_raw)]) =
                                extract_object_fields(nested_raw, ["parameters"])
                            {
                                let parsed = req_nested_tools
                                    .and_then(|arr| arr.get(nidx))
                                    .and_then(|nt| nt.get("parameters"));
                                check_raw_schema_slice(params_raw, parsed)?;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Validate exact raw decimal numeric bounds for every branch's `tools` schema
/// carried in a `POST /v1/continuations/{id}/fork` body.
///
/// Fast-paths without scanning `raw_body` when no branch in `body["branches"]`
/// carries a numeric bound keyword.
pub fn validate_raw_continuation_fork_schema_bounds(
    body: &Value,
    raw_body: &[u8],
) -> Result<(), SchemaRefusal> {
    let Some(branches) = body.get("branches").and_then(Value::as_array) else {
        return Ok(());
    };
    if !branches.iter().any(request_has_any_numeric_bound) {
        return Ok(());
    }
    let Ok(raw_text) = simd::fast_from_utf8(raw_body) else {
        return Ok(());
    };
    let Some([Some(branches_raw)]) = extract_object_fields(raw_text, ["branches"]) else {
        return Ok(());
    };
    let Some(raw_branches) = raw_json_array_elements(branches_raw) else {
        return Ok(());
    };
    for (idx, branch_raw) in raw_branches.into_iter().enumerate() {
        if let Some(branch_val) = branches.get(idx) {
            validate_raw_request_schema_bounds(branch_val, branch_raw.as_bytes())?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod review_notes_tests {
    use super::*;

    #[test]
    fn stack_fmt_buf_returns_none_on_invalid_utf8_instead_of_empty_str() {
        let mut buf = StackFmtBuf::new();
        buf.buf[0] = 0xFF;
        buf.len = 1;
        assert_eq!(buf.as_str(), None);

        let mut ok = StackFmtBuf::new();
        write!(&mut ok, "42.5").unwrap();
        assert_eq!(ok.as_str(), Some("42.5"));
    }

    #[test]
    fn validate_raw_request_schema_bounds_still_checks_body_with_trailing_bytes() {
        let valid_body = r#"{"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"number","minimum":0.30000000000000001}}}}"#;
        let req_val: Value = serde_json::from_str(valid_body).unwrap();
        let err_clean =
            validate_raw_request_schema_bounds(&req_val, valid_body.as_bytes()).unwrap_err();
        let trailing_body = format!("{valid_body} trailing");
        let err_trailing =
            validate_raw_request_schema_bounds(&req_val, trailing_body.as_bytes()).unwrap_err();
        assert_eq!(err_clean.to_string(), err_trailing.to_string());
    }

    /// Regression test for `#2443` review NOTE 1: `check_raw_schema_slice` must
    /// verify that a reused `parsed` subtree matches `raw_schema` instead of
    /// trusting it blindly; any structural, value, sign-of-zero, or duplicate-key
    /// divergence must fall back to parsing `raw_schema`.
    #[test]
    fn check_raw_schema_slice_falls_back_when_parsed_subtree_diverges_from_raw() {
        let bad_raw = r#"{"type":"number","minimum":0.30000000000000001}"#;
        let expected_err = check_raw_schema_slice(bad_raw, None).unwrap_err();

        // Case A: `parsed` has no numeric bound at all — must NOT short-circuit `Ok(())`.
        let unbounded_val = serde_json::json!({"type": "string"});
        let err_unbounded = check_raw_schema_slice(bad_raw, Some(&unbounded_val)).unwrap_err();
        assert_eq!(err_unbounded.to_string(), expected_err.to_string());

        // Case B: `parsed` has a different valid bound — must validate `bad_raw`, not `parsed`.
        let valid_other_val = serde_json::json!({"type": "number", "minimum": 1});
        let err_other = check_raw_schema_slice(bad_raw, Some(&valid_other_val)).unwrap_err();
        assert_eq!(err_other.to_string(), expected_err.to_string());

        // Case C: `-0.0` vs `+0.0` singleton bound — sign bit must NOT be treated as matching.
        let neg_zero_raw = r#"{"type":"number","minimum":-0.0,"maximum":-0.0}"#;
        let pos_zero_val = serde_json::json!({"type": "number", "minimum": 0.0, "maximum": 0.0});
        assert!(!raw_json_matches_value(neg_zero_raw, &pos_zero_val));
        let err_neg_zero = check_raw_schema_slice(neg_zero_raw, Some(&pos_zero_val)).unwrap_err();
        let expected_neg_zero = check_raw_schema_slice(neg_zero_raw, None).unwrap_err();
        assert_eq!(err_neg_zero.to_string(), expected_neg_zero.to_string());

        // Case D: End-to-end `validate_raw_request_schema_bounds` when `req` carries a bound
        // in one slot (`tools[0]`) while its `response_format` schema diverges from `raw_body`.
        let raw_body = r#"{"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"number","minimum":0.30000000000000001}}},"tools":[{"type":"function","function":{"name":"t","parameters":{"type":"object","properties":{"n":{"type":"integer","minimum":1}}}}}]}"#;
        let mismatched_req = serde_json::json!({
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "x",
                    "schema": {"type": "string"}
                }
            },
            "tools": [{
                "type": "function",
                "function": {
                    "name": "t",
                    "parameters": {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1}}}
                }
            }]
        });
        let err_req =
            validate_raw_request_schema_bounds(&mismatched_req, raw_body.as_bytes()).unwrap_err();
        assert_eq!(err_req.to_string(), expected_err.to_string());

        // Case E: Exact matching subtree uses zero-reparse match fast path (`true`).
        let matched_val: Value = serde_json::from_str(bad_raw).unwrap();
        assert!(raw_json_matches_value(bad_raw, &matched_val));
        let err_matched = check_raw_schema_slice(bad_raw, Some(&matched_val)).unwrap_err();
        assert_eq!(err_matched.to_string(), expected_err.to_string());
    }

    #[test]
    fn validate_raw_continuation_fork_schema_bounds_catches_invalid_branch_tools() {
        let ok_raw = r#"{"branches":[{"messages":[{"role":"user","content":"a"}]},{"messages":[{"role":"user","content":"b"}],"tools":[{"type":"function","function":{"name":"ok","parameters":{"type":"object","properties":{"x":{"type":"integer","minimum":1,"maximum":10}}}}}]}]}"#;
        let ok_val: Value = serde_json::from_str(ok_raw).unwrap();
        validate_raw_continuation_fork_schema_bounds(&ok_val, ok_raw.as_bytes())
            .expect("valid fork branch bounds pass");

        let bad_raw = r#"{"branches":[{"messages":[{"role":"user","content":"a"}]},{"messages":[{"role":"user","content":"b"}],"tools":[{"type":"function","function":{"name":"calc","parameters":{"type":"object","properties":{"x":{"type":"number","minimum":1000000000000000000001,"maximum":1000000000000000000000}}}}}]}]}"#;
        let bad_val: Value = serde_json::from_str(bad_raw).unwrap();
        let err = validate_raw_continuation_fork_schema_bounds(&bad_val, bad_raw.as_bytes())
            .expect_err("inverted exact decimal branch tool bounds must fail");
        assert_eq!(err.path, "#/properties/x/minimum");
    }
}
