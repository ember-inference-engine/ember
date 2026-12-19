//! Generic source-derived incremental continuation for compiled Jinja chat
//! templates.
//!
//! Multi-turn conversations on native Jinja templates (such as Qwen 3.8,
//! GLM 5.3, and standard ChatML templates) grow by appending a small suffix of
//! messages on each turn while `messages[0..prefix_len]`, `tools`, and
//! `RenderOptions` stay byte-identical. Executing the full template from index
//! `0` on every turn re-renders the tools preamble, re-runs any pre-scan loop,
//! and re-executes the main `for <var> in messages` loop across the entire
//! history in `O(N)`.
//!
//! At [`super::JinjaChatTemplate::compile`] time, [`IncrementalPlan::analyze`]
//! inspects the publisher's own template source purely syntactically (zero
//! model-specific prose) and, when every soundness condition holds, derives
//! compiled helper templates strictly from slices of `source`:
//!
//! 1. `chat_tracked`: the original template with zero-output iteration markers
//!    inserted at the main `for` open and `endfor` tags (preserving exact
//!    `trim_blocks` / `lstrip_blocks` / `{%-` / `-%}` semantics). On cold
//!    renders it records exact per-iteration byte offsets, cumulative VM fuel,
//!    and post-preamble immutable exports.
//! 2. `chat_prescan_suffix` (optional): runs an O(suffix) incremental update of
//!    a proven forward-overwrite or reverse-first-match pre-scan loop over only
//!    `messages[prefix_len..]`.
//! 3. `chat_resume`: defines the preamble's macros and executes the main loop
//!    from `cut..messages.len()` (with outer `loop.*` properties shifted
//!    exactly) plus the epilogue, splicing the rendered suffix directly onto
//!    the cached prefix bytes `parent.rendered[..iter_offsets[cut]]`.
//!
//! Any unsupported construct, outer-namespace mutation, fuel margin approach,
//! or runtime error fails closed to the unmodified `"chat"` template so output,
//! errors, and resource bounds remain byte-for-byte identical.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;

use minijinja::value::{Enumerator, Object, ObjectRepr, Value, ValueKind};
use minijinja::{Environment, Error as MjError, State};

use crate::chat::{Message, RenderOptions};

use super::render_cache::CachedMsg;
use super::{ChatFamily, LimitedOutput, MAX_RENDER_OUTPUT_BYTES, RENDER_FUEL};

pub(super) const TRACKED_TEMPLATE_NAME: &str = "__ember_chat_tracked";
pub(super) const RESUME_TEMPLATE_NAME: &str = "__ember_chat_resume";
pub(super) const PRESCAN_TEMPLATE_NAME: &str = "__ember_chat_prescan";
pub(super) const GUARD_TEMPLATE_NAME: &str = "__ember_chat_guard";
pub(super) const MARK_FN_NAME: &str = "__ember_mark";

// ---------------------------------------------------------------------------
// Thread-local zero-unsafe iteration offset & fuel tracker
// ---------------------------------------------------------------------------

type OwnedNsSnap = (String, Vec<(String, Value)>);
type BoxedFields = Box<[(Box<str>, Value)]>;
type OuterNsSnap = (Box<str>, BoxedFields);
type SharedOuterNsSnap = Arc<[OuterNsSnap]>;
type PerIterOuterNs = Box<[SharedOuterNsSnap]>;
type NsFieldInit = (String, Range<usize>);

struct ActiveTracker {
    written: Rc<Cell<usize>>,
    offsets: Vec<usize>,
    fuels: Vec<u64>,
    outer_ns_names: Vec<String>,
    capture_per_iter: bool,
    initial_outer_ns: Option<SharedOuterNsSnap>,
    per_iter_outer_ns: Vec<SharedOuterNsSnap>,
    outer_ns_mutated: bool,
}

thread_local! {
    static TRACKER: RefCell<Option<ActiveTracker>> = const { RefCell::new(None) };
}

pub(super) struct TrackerResult {
    pub(super) offsets: Vec<usize>,
    pub(super) fuels: Vec<u64>,
    pub(super) outer_ns_snapshots: Option<SharedOuterNsSnap>,
    pub(super) per_iter_outer_ns: Option<Vec<SharedOuterNsSnap>>,
    pub(super) outer_ns_mutated: bool,
}

pub(super) struct TrackerGuard {
    active: bool,
}

fn box_owned_ns_snaps(snaps: Vec<OwnedNsSnap>) -> SharedOuterNsSnap {
    let boxed: Vec<OuterNsSnap> = snaps
        .into_iter()
        .map(|(name, fields)| {
            let boxed_fields: Box<[(Box<str>, Value)]> = fields
                .into_iter()
                .map(|(k, v)| (k.into_boxed_str(), v))
                .collect();
            (name.into_boxed_str(), boxed_fields)
        })
        .collect();
    Arc::from(boxed)
}

impl TrackerGuard {
    pub(super) fn start(
        written: Rc<Cell<usize>>,
        expected_marks: usize,
        outer_ns_names: &[String],
        expected_initial_outer_ns: Option<SharedOuterNsSnap>,
        capture_per_iter: bool,
    ) -> Self {
        let initial_outer_ns = if capture_per_iter {
            None
        } else {
            expected_initial_outer_ns
        };
        let per_iter_cap = if capture_per_iter && !outer_ns_names.is_empty() {
            expected_marks
        } else {
            0
        };
        TRACKER.with(|slot| {
            *slot.borrow_mut() = Some(ActiveTracker {
                written,
                offsets: Vec::with_capacity(expected_marks),
                fuels: Vec::with_capacity(expected_marks),
                outer_ns_names: outer_ns_names.to_vec(),
                capture_per_iter,
                initial_outer_ns,
                per_iter_outer_ns: Vec::with_capacity(per_iter_cap),
                outer_ns_mutated: false,
            });
        });
        Self { active: true }
    }

    pub(super) fn finish(mut self) -> TrackerResult {
        self.active = false;
        let tracker = TRACKER.with(|slot| slot.borrow_mut().take());
        match tracker {
            Some(t) => {
                let outer_ns_snapshots = if t.outer_ns_mutated || t.capture_per_iter {
                    None
                } else {
                    t.initial_outer_ns
                };
                let per_iter_outer_ns = if t.outer_ns_mutated || !t.capture_per_iter {
                    None
                } else {
                    Some(t.per_iter_outer_ns)
                };
                TrackerResult {
                    offsets: t.offsets,
                    fuels: t.fuels,
                    outer_ns_snapshots,
                    per_iter_outer_ns,
                    outer_ns_mutated: t.outer_ns_mutated,
                }
            }
            None => TrackerResult {
                offsets: Vec::new(),
                fuels: Vec::new(),
                outer_ns_snapshots: None,
                per_iter_outer_ns: None,
                outer_ns_mutated: true,
            },
        }
    }
}

impl Drop for TrackerGuard {
    fn drop(&mut self) {
        if self.active {
            TRACKER.with(|slot| {
                *slot.borrow_mut() = None;
            });
        }
    }
}

fn is_immutable_scalar(v: &Value) -> bool {
    matches!(
        v.kind(),
        ValueKind::Undefined
            | ValueKind::None
            | ValueKind::Bool
            | ValueKind::Number
            | ValueKind::String
            | ValueKind::Bytes
    )
}

fn value_strict_eq(a: &Value, b: &Value) -> bool {
    if a.kind() != b.kind() {
        return false;
    }
    match a.kind() {
        ValueKind::Undefined | ValueKind::None => true,
        ValueKind::Bool => a.is_true() == b.is_true(),
        ValueKind::String => a.as_str() == b.as_str(),
        ValueKind::Bytes => a.as_bytes() == b.as_bytes(),
        ValueKind::Number => {
            if let (Some(i1), Some(i2)) = (a.as_i64(), b.as_i64()) {
                i1 == i2
            } else if let (Ok(u1), Ok(u2)) = (u64::try_from(a.clone()), u64::try_from(b.clone())) {
                u1 == u2
            } else if let (Ok(f1), Ok(f2)) = (f64::try_from(a.clone()), f64::try_from(b.clone())) {
                f1.to_bits() == f2.to_bits()
            } else {
                a == b
            }
        }
        _ => false,
    }
}

fn snapshot_namespace(val: &Value) -> Option<Vec<(String, Value)>> {
    let obj = val.as_object()?;
    if !matches!(obj.repr(), ObjectRepr::Map) {
        return None;
    }
    let pairs = obj.try_iter_pairs()?;
    let mut fields = Vec::new();
    for (k, v) in pairs {
        let key = k.as_str()?.to_owned();
        if !is_immutable_scalar(&v) {
            return None;
        }
        fields.push((key, v));
    }
    fields.sort_by(|a, b| a.0.cmp(&b.0));
    Some(fields)
}

fn snapshot_outer_namespaces(state: &State, names: &[String]) -> Option<Vec<OwnedNsSnap>> {
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let val = state.lookup(name)?;
        let fields = snapshot_namespace(&val)?;
        out.push((name.clone(), fields));
    }
    Some(out)
}

/// Zero-allocation check verifying a live MiniJinja namespace `val` equals the
/// sorted immutable-scalar field snapshot `exp_fields` (falling back to
/// `snapshot_namespace` only when `exp_fields.len() > 64`).
fn namespace_matches(val: &Value, exp_fields: &[(Box<str>, Value)]) -> bool {
    let Some(obj) = val.as_object() else {
        return false;
    };
    if !matches!(obj.repr(), ObjectRepr::Map) {
        return false;
    }
    if exp_fields.len() > 64 {
        let Some(cur_fields) = snapshot_namespace(val) else {
            return false;
        };
        if cur_fields.len() != exp_fields.len() {
            return false;
        }
        return cur_fields
            .iter()
            .zip(exp_fields.iter())
            .all(|((k1, v1), (k2, v2))| k1.as_str() == k2.as_ref() && value_strict_eq(v1, v2));
    }
    let Some(pairs) = obj.try_iter_pairs() else {
        return false;
    };
    let mut seen_mask = 0u64;
    let mut matched = 0usize;
    for (k, v) in pairs {
        let Some(k_str) = k.as_str() else {
            return false;
        };
        if !is_immutable_scalar(&v) {
            return false;
        }
        let pos = if exp_fields.len() <= 8 {
            exp_fields.iter().position(|(ek, _)| ek.as_ref() == k_str)
        } else {
            exp_fields
                .binary_search_by(|(ek, _)| ek.as_ref().cmp(k_str))
                .ok()
        };
        let Some(idx) = pos else {
            return false;
        };
        let bit = 1u64 << idx;
        if (seen_mask & bit) != 0 || !value_strict_eq(&v, &exp_fields[idx].1) {
            return false;
        }
        seen_mask |= bit;
        matched += 1;
    }
    matched == exp_fields.len()
}

fn outer_ns_matches(state: &State, expected: &[OuterNsSnap]) -> bool {
    for (name, exp_fields) in expected {
        let Some(val) = state.lookup(name) else {
            return false;
        };
        if !namespace_matches(&val, exp_fields) {
            return false;
        }
    }
    true
}

fn ember_mark(state: &State, _idx: usize) -> std::result::Result<Value, MjError> {
    TRACKER.with(|slot| {
        let mut borrow = slot.borrow_mut();
        if let Some(tracker) = borrow.as_mut() {
            tracker.offsets.push(tracker.written.get());
            tracker
                .fuels
                .push(state.fuel_levels().map_or(0, |(consumed, _)| consumed));
            if !tracker.outer_ns_names.is_empty() && !tracker.outer_ns_mutated {
                if tracker.capture_per_iter {
                    // Reuse the previous iteration's `Arc<[OuterNsSnap]>` with zero
                    // allocations whenever no outer namespace field changed.
                    if let Some(prev) = tracker.per_iter_outer_ns.last() {
                        if outer_ns_matches(state, prev) {
                            let shared = Arc::clone(prev);
                            tracker.per_iter_outer_ns.push(shared);
                            return;
                        }
                    }
                    if let Some(snap) = snapshot_outer_namespaces(state, &tracker.outer_ns_names) {
                        tracker.per_iter_outer_ns.push(box_owned_ns_snaps(snap));
                    } else {
                        tracker.outer_ns_mutated = true;
                    }
                } else {
                    match &tracker.initial_outer_ns {
                        None => {
                            if let Some(snap) =
                                snapshot_outer_namespaces(state, &tracker.outer_ns_names)
                            {
                                tracker.initial_outer_ns = Some(box_owned_ns_snaps(snap));
                            } else {
                                tracker.outer_ns_mutated = true;
                            }
                        }
                        Some(expected) => {
                            if !outer_ns_matches(state, expected) {
                                tracker.outer_ns_mutated = true;
                            }
                        }
                    }
                }
            }
        }
    });
    Ok(Value::UNDEFINED)
}

// ---------------------------------------------------------------------------
// Zero-copy suffix message views & overlay context objects
// ---------------------------------------------------------------------------

struct MessagesSliceObj {
    msgs: Arc<[Arc<CachedMsg>]>,
    start: usize,
}

impl fmt::Debug for MessagesSliceObj {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list()
            .entries(self.msgs[self.start..].iter().map(|m| &m.value))
            .finish()
    }
}

impl Object for MessagesSliceObj {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Seq
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        let idx = key.as_usize()?;
        self.msgs
            .get(self.start.checked_add(idx)?)
            .map(|m| m.value.clone())
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Seq(self.msgs.len().saturating_sub(self.start))
    }

    fn enumerator_len(self: &Arc<Self>) -> Option<usize> {
        Some(self.msgs.len().saturating_sub(self.start))
    }

    fn is_true(self: &Arc<Self>) -> bool {
        self.start < self.msgs.len()
    }
}

struct MessagesRevSliceObj {
    msgs: Arc<[Arc<CachedMsg>]>,
    start: usize,
}

impl fmt::Debug for MessagesRevSliceObj {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list()
            .entries(self.msgs[self.start..].iter().rev().map(|m| &m.value))
            .finish()
    }
}

impl Object for MessagesRevSliceObj {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Seq
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        let idx = key.as_usize()?;
        let len = self.msgs.len().saturating_sub(self.start);
        if idx >= len {
            return None;
        }
        self.msgs
            .get(self.msgs.len() - 1 - idx)
            .map(|m| m.value.clone())
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Seq(self.msgs.len().saturating_sub(self.start))
    }

    fn enumerator_len(self: &Arc<Self>) -> Option<usize> {
        Some(self.msgs.len().saturating_sub(self.start))
    }

    fn is_true(self: &Arc<Self>) -> bool {
        self.start < self.msgs.len()
    }
}

#[derive(Debug)]
struct SmallMapObj(Vec<(Box<str>, Value)>);

impl Object for SmallMapObj {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Map
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        self.get_value_by_str(key.as_str()?)
    }

    fn get_value_by_str(self: &Arc<Self>, key: &str) -> Option<Value> {
        self.0
            .iter()
            .find(|(k, _)| k.as_ref() == key)
            .map(|(_, v)| v.clone())
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Values(
            self.0
                .iter()
                .map(|(k, _)| Value::from(k.as_ref()))
                .collect(),
        )
    }

    fn enumerator_len(self: &Arc<Self>) -> Option<usize> {
        Some(self.0.len())
    }
}

fn build_fresh_namespace(fields: &[(Box<str>, Value)]) -> Option<Value> {
    let pairs: Vec<(Box<str>, Value)> =
        fields.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    minijinja::functions::namespace(Some(Value::from_object(SmallMapObj(pairs)))).ok()
}

#[derive(Debug)]
struct OverlayContextObj {
    messages: Value,
    tools: Option<Value>,
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<Value>,
    preserve_thinking: Option<bool>,
    clear_thinking: Option<bool>,
    extras: Vec<(Box<str>, Value)>,
}

impl Object for OverlayContextObj {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Map
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        self.get_value_by_str(key.as_str()?)
    }

    fn get_value_by_str(self: &Arc<Self>, key: &str) -> Option<Value> {
        if let Some((_, v)) = self.extras.iter().find(|(k, _)| k.as_ref() == key) {
            return Some(v.clone());
        }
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
        let mut keys = Vec::with_capacity(7 + self.extras.len());
        let has_extra = |name: &str| self.extras.iter().any(|(k, _)| k.as_ref() == name);
        for (k, _) in &self.extras {
            keys.push(Value::from(k.as_ref()));
        }
        if !has_extra("messages") {
            keys.push(Value::from("messages"));
        }
        if self.tools.is_some() && !has_extra("tools") {
            keys.push(Value::from("tools"));
        }
        if !has_extra("add_generation_prompt") {
            keys.push(Value::from("add_generation_prompt"));
        }
        if self.enable_thinking.is_some() && !has_extra("enable_thinking") {
            keys.push(Value::from("enable_thinking"));
        }
        if self.reasoning_effort.is_some() && !has_extra("reasoning_effort") {
            keys.push(Value::from("reasoning_effort"));
        }
        if self.preserve_thinking.is_some() && !has_extra("preserve_thinking") {
            keys.push(Value::from("preserve_thinking"));
        }
        if self.clear_thinking.is_some() && !has_extra("clear_thinking") {
            keys.push(Value::from("clear_thinking"));
        }
        Enumerator::Values(keys)
    }

    fn enumerator_len(self: &Arc<Self>) -> Option<usize> {
        let has_extra = |name: &str| self.extras.iter().any(|(k, _)| k.as_ref() == name);
        let mut count = self.extras.len();
        if !has_extra("messages") {
            count += 1;
        }
        if self.tools.is_some() && !has_extra("tools") {
            count += 1;
        }
        if !has_extra("add_generation_prompt") {
            count += 1;
        }
        if self.enable_thinking.is_some() && !has_extra("enable_thinking") {
            count += 1;
        }
        if self.reasoning_effort.is_some() && !has_extra("reasoning_effort") {
            count += 1;
        }
        if self.preserve_thinking.is_some() && !has_extra("preserve_thinking") {
            count += 1;
        }
        if self.clear_thinking.is_some() && !has_extra("clear_thinking") {
            count += 1;
        }
        Some(count)
    }
}

// ---------------------------------------------------------------------------
// Per-entry incremental state stored inside `RenderCacheEntry`
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(super) struct PrescanSnapshot {
    pub(super) index_value: i64,
    pub(super) fields: Arc<[(Box<str>, Value)]>,
}

#[derive(Clone)]
pub(super) enum OuterNsCache {
    Constant(SharedOuterNsSnap),
    PerIter(PerIterOuterNs),
}

impl OuterNsCache {
    fn at_start(&self) -> Option<&[OuterNsSnap]> {
        match self {
            Self::Constant(snaps) => Some(snaps.as_ref()),
            Self::PerIter(rows) => rows.first().map(|r| r.as_ref()),
        }
    }

    fn at_iter_shared(&self, idx: usize) -> Option<&SharedOuterNsSnap> {
        match self {
            Self::Constant(snaps) => Some(snaps),
            Self::PerIter(rows) => rows.get(idx),
        }
    }

    fn charge(&self) -> usize {
        fn snap_charge(snaps: &[OuterNsSnap]) -> usize {
            let mut bytes = 0usize;
            for (n, fields) in snaps {
                bytes = bytes.saturating_add(n.len());
                for (k, v) in fields {
                    bytes = bytes
                        .saturating_add(k.len())
                        .saturating_add(v.as_str().map_or(16, str::len));
                }
            }
            bytes
        }
        match self {
            Self::Constant(snaps) => snap_charge(snaps),
            Self::PerIter(rows) => rows
                .iter()
                .fold(0usize, |acc, r| acc.saturating_add(snap_charge(r))),
        }
    }
}

pub(super) struct IncrementalCacheData {
    pub(super) seq_offset: u8,
    pub(super) iter_offsets: Box<[usize]>,
    pub(super) iter_fuel: Box<[u64]>,
    pub(super) exports: Arc<[(Box<str>, Value)]>,
    pub(super) outer_ns: OuterNsCache,
    pub(super) prescan: Option<PrescanSnapshot>,
}

impl IncrementalCacheData {
    pub(super) fn charge(&self) -> usize {
        let mut bytes = std::mem::size_of::<Self>()
            .saturating_add(
                self.iter_offsets
                    .len()
                    .saturating_mul(std::mem::size_of::<usize>()),
            )
            .saturating_add(
                self.iter_fuel
                    .len()
                    .saturating_mul(std::mem::size_of::<u64>()),
            );
        for (k, v) in self.exports.iter() {
            bytes = bytes
                .saturating_add(k.len())
                .saturating_add(v.as_str().map_or(16, str::len));
        }
        bytes = bytes.saturating_add(self.outer_ns.charge());
        if let Some(p) = &self.prescan {
            for (k, v) in p.fields.iter() {
                bytes = bytes
                    .saturating_add(k.len())
                    .saturating_add(v.as_str().map_or(16, str::len));
            }
        }
        bytes
    }
}

// ---------------------------------------------------------------------------
// Jinja template lexer & expression tokenizer
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum JinjaTok {
    Text(Range<usize>),
    Comment,
    Var {
        #[allow(dead_code)]
        span: Range<usize>,
        expr_span: Range<usize>,
    },
    Tag {
        span: Range<usize>,
        body_span: Range<usize>,
        keyword: String,
        trim_left: bool,
        trim_right: bool,
    },
}

fn find_jinja_close(bytes: &[u8], mut i: usize, end0: u8, end1: u8) -> Option<usize> {
    let mut quote: Option<u8> = None;
    while i + 1 < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if b == b'\'' || b == b'"' {
            quote = Some(b);
            i += 1;
            continue;
        }
        if b == end0 && bytes[i + 1] == end1 {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn lex_jinja(source: &str) -> Option<Vec<JinjaTok>> {
    let bytes = source.as_bytes();
    let mut toks = Vec::new();
    let mut i = 0usize;
    let mut text_start = 0usize;

    while i + 1 < bytes.len() {
        if bytes[i] == b'{' && matches!(bytes[i + 1], b'%' | b'{' | b'#') {
            if i > text_start {
                toks.push(JinjaTok::Text(text_start..i));
            }
            let kind = bytes[i + 1];
            match kind {
                b'#' => {
                    let close = find_jinja_close(bytes, i + 2, b'#', b'}')?;
                    toks.push(JinjaTok::Comment);
                    i = close + 2;
                    text_start = i;
                }
                b'{' => {
                    let close = find_jinja_close(bytes, i + 2, b'}', b'}')?;
                    let mut expr_start = i + 2;
                    let mut expr_end = close;
                    if expr_start < expr_end && matches!(bytes[expr_start], b'-' | b'+') {
                        expr_start += 1;
                    }
                    if expr_start < expr_end && matches!(bytes[expr_end - 1], b'-' | b'+') {
                        expr_end -= 1;
                    }
                    toks.push(JinjaTok::Var {
                        span: i..close + 2,
                        expr_span: expr_start..expr_end,
                    });
                    i = close + 2;
                    text_start = i;
                }
                b'%' => {
                    let close = find_jinja_close(bytes, i + 2, b'%', b'}')?;
                    let mut body_start = i + 2;
                    let mut body_end = close;
                    let trim_left = if body_start < body_end && bytes[body_start] == b'-' {
                        body_start += 1;
                        true
                    } else if body_start < body_end && bytes[body_start] == b'+' {
                        // Explicit `+` whitespace override: fail closed.
                        return None;
                    } else {
                        false
                    };
                    let trim_right = if body_start < body_end && bytes[body_end - 1] == b'-' {
                        body_end -= 1;
                        true
                    } else if body_start < body_end && bytes[body_end - 1] == b'+' {
                        return None;
                    } else {
                        false
                    };
                    let body = source[body_start..body_end].trim();
                    let kw = body
                        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                        .next()
                        .unwrap_or("");
                    if kw == "raw" || kw == "endraw" {
                        return None;
                    }
                    toks.push(JinjaTok::Tag {
                        span: i..close + 2,
                        body_span: body_start..body_end,
                        keyword: kw.to_owned(),
                        trim_left,
                        trim_right,
                    });
                    i = close + 2;
                    text_start = i;
                }
                _ => unreachable!(),
            }
        } else {
            i += 1;
        }
    }
    if text_start < bytes.len() {
        toks.push(JinjaTok::Text(text_start..bytes.len()));
    }
    Some(toks)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ExprKind {
    Ident,
    Str,
    Int,
    Punct,
}

#[derive(Debug, Clone)]
struct ExprTok {
    kind: ExprKind,
    span: Range<usize>,
}

fn lex_expr(slice: &str, base_offset: usize) -> Vec<ExprTok> {
    let bytes = slice.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'\'' || b == b'"' {
            let start = i;
            let q = b;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(bytes.len());
                    continue;
                }
                if bytes[i] == q {
                    i += 1;
                    break;
                }
                i += 1;
            }
            out.push(ExprTok {
                kind: ExprKind::Str,
                span: (base_offset + start)..(base_offset + i),
            });
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(ExprTok {
                kind: ExprKind::Ident,
                span: (base_offset + start)..(base_offset + i),
            });
            continue;
        }
        if b.is_ascii_digit() {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            out.push(ExprTok {
                kind: ExprKind::Int,
                span: (base_offset + start)..(base_offset + i),
            });
            continue;
        }
        let start = i;
        if i + 1 < bytes.len()
            && matches!(
                (b, bytes[i + 1]),
                (b'=', b'=')
                    | (b'!', b'=')
                    | (b'<', b'=')
                    | (b'>', b'=')
                    | (b'/', b'/')
                    | (b'*', b'*')
            )
        {
            i += 2;
        } else {
            i += 1;
        }
        out.push(ExprTok {
            kind: ExprKind::Punct,
            span: (base_offset + start)..(base_offset + i),
        });
    }
    out
}

fn unquote_jinja_str(raw: &str) -> Option<String> {
    if raw.len() < 2 {
        return None;
    }
    let bytes = raw.as_bytes();
    let q = bytes[0];
    if (q != b'\'' && q != b'"') || bytes[raw.len() - 1] != q {
        return None;
    }
    let inner = &raw[1..raw.len() - 1];
    if inner.contains('\\') {
        return None;
    }
    Some(inner.to_owned())
}

fn tok_text<'a>(source: &'a str, tok: &ExprTok) -> &'a str {
    &source[tok.span.clone()]
}

fn is_ident(source: &str, tok: &ExprTok, name: &str) -> bool {
    tok.kind == ExprKind::Ident && tok_text(source, tok) == name
}

fn is_punct(source: &str, tok: &ExprTok, p: &str) -> bool {
    tok.kind == ExprKind::Punct && tok_text(source, tok) == p
}

/// Returns `true` if `toks[idx]` is a bare identifier (not immediately preceded
/// by `.`, so attribute accesses like `obj.messages` do not count).
fn is_bare_ident(source: &str, toks: &[ExprTok], idx: usize, name: &str) -> bool {
    if !is_ident(source, &toks[idx], name) {
        return false;
    }
    if idx > 0 && is_punct(source, &toks[idx - 1], ".") {
        return false;
    }
    true
}

fn is_set_block_form(source: &str, body_span: Range<usize>) -> bool {
    let etoks = lex_expr(&source[body_span.clone()], body_span.start);
    // `set <target> = <expr>` has a top-level `=` punctuation token.
    // Block form `{% set x %}...{% endset %}` has no `=`.
    let mut paren = 0i32;
    let mut bracket = 0i32;
    for t in etoks.iter().skip(1) {
        match tok_text(source, t) {
            "(" => paren += 1,
            ")" => paren -= 1,
            "[" => bracket += 1,
            "]" => bracket -= 1,
            "=" if paren == 0 && bracket == 0 => return false,
            _ => {}
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Analyzed template structures
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum Lookahead {
    None,
    OneStep,
    TrailingRoleRun {
        role: String,
        also_one_step: bool,
    },
    StopOnNotRole {
        role: String,
        scan_loops: usize,
        also_one_step: bool,
    },
}

#[derive(Debug, Clone)]
enum PrescanUsage {
    /// Every occurrence of `<ns>` in the main loop is `loop.index0 > <ns>.<field>`.
    GreaterThanIndex { has_short_circuit_guard: bool },
    /// General usage: if the pre-scan value changed, fall back to full render.
    General,
}

#[derive(Debug, Clone)]
enum PrescanKind {
    ForwardOverwrite {
        ns_name: String,
        field_name: String,
    },
    ForwardIndexOverwrite {
        ns_name: String,
        field_name: String,
    },
    ReverseFirstMatch {
        ns_name: String,
        flag_name: String,
        field_name: String,
    },
}

#[derive(Debug, Clone)]
struct PrescanSpec {
    kind: PrescanKind,
    usage: PrescanUsage,
}

impl PrescanSpec {
    fn ns_name(&self) -> &str {
        match &self.kind {
            PrescanKind::ForwardOverwrite { ns_name, .. }
            | PrescanKind::ForwardIndexOverwrite { ns_name, .. }
            | PrescanKind::ReverseFirstMatch { ns_name, .. } => ns_name,
        }
    }

    fn field_name(&self) -> &str {
        match &self.kind {
            PrescanKind::ForwardOverwrite { field_name, .. }
            | PrescanKind::ForwardIndexOverwrite { field_name, .. }
            | PrescanKind::ReverseFirstMatch { field_name, .. } => field_name,
        }
    }
}

pub(super) struct IncrementalPlan {
    tracked_source: String,
    resume_source: String,
    prescan_source: Option<String>,
    guard_source: Option<String>,
    seq_var: String,
    lookahead: Lookahead,
    prescan: Option<PrescanSpec>,
    outer_namespaces: Vec<String>,
    outer_ns_mutated_in_main: bool,
    needed_preamble_vars: Vec<String>,
    #[cfg(test)]
    resume_hits: std::sync::atomic::AtomicUsize,
}

#[derive(Debug, Clone)]
struct MacroDef {
    name: String,
    params: Vec<String>,
    open_tok_idx: usize,
    close_tok_idx: usize,
    span: Range<usize>,
}

#[derive(Debug, Clone)]
struct TopFor {
    open_tok_idx: usize,
    close_tok_idx: usize,
    var_name: String,
    iter_kind: ForIterKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ForIterKind {
    Seq(String),
    SeqReversed(String),
    SeqIndexRange(String),
    Other,
}

fn parse_for_header(source: &str, body_span: Range<usize>) -> Option<(String, ForIterKind)> {
    let etoks = lex_expr(&source[body_span.clone()], body_span.start);
    // `for <var> in <expr>`
    if etoks.len() < 4 || !is_ident(source, &etoks[0], "for") {
        return None;
    }
    if etoks.iter().any(|t| is_ident(source, t, "recursive")) {
        return None;
    }
    if etoks[1].kind != ExprKind::Ident || !is_ident(source, &etoks[2], "in") {
        return Some((String::new(), ForIterKind::Other));
    }
    let var_name = tok_text(source, &etoks[1]).to_owned();
    let rest = &etoks[3..];
    // Reject `for x in ... if ...` filter clause.
    if rest.iter().any(|t| is_ident(source, t, "if")) {
        return Some((var_name, ForIterKind::Other));
    }
    if rest.len() == 1 && rest[0].kind == ExprKind::Ident {
        return Some((
            var_name,
            ForIterKind::Seq(tok_text(source, &rest[0]).to_owned()),
        ));
    }
    // `<seq>[::-1]`
    if rest.len() == 7
        && rest[0].kind == ExprKind::Ident
        && is_punct(source, &rest[1], "[")
        && is_punct(source, &rest[2], ":")
        && is_punct(source, &rest[3], ":")
        && is_punct(source, &rest[4], "-")
        && rest[5].kind == ExprKind::Int
        && tok_text(source, &rest[5]) == "1"
        && is_punct(source, &rest[6], "]")
    {
        return Some((
            var_name,
            ForIterKind::SeqReversed(tok_text(source, &rest[0]).to_owned()),
        ));
    }
    // `range(<seq> | length)`
    if rest.len() == 6
        && is_ident(source, &rest[0], "range")
        && is_punct(source, &rest[1], "(")
        && rest[2].kind == ExprKind::Ident
        && is_punct(source, &rest[3], "|")
        && is_ident(source, &rest[4], "length")
        && is_punct(source, &rest[5], ")")
    {
        return Some((
            var_name,
            ForIterKind::SeqIndexRange(tok_text(source, &rest[2]).to_owned()),
        ));
    }
    Some((var_name, ForIterKind::Other))
}

fn parse_macro_header(source: &str, body_span: Range<usize>) -> Option<(String, Vec<String>)> {
    let etoks = lex_expr(&source[body_span.clone()], body_span.start);
    if etoks.len() < 4
        || !is_ident(source, &etoks[0], "macro")
        || etoks[1].kind != ExprKind::Ident
        || !is_punct(source, &etoks[2], "(")
    {
        return None;
    }
    let name = tok_text(source, &etoks[1]).to_owned();
    let mut params = Vec::new();
    let mut i = 3usize;
    let mut depth = 1i32;
    let mut expect_param = true;
    while i < etoks.len() && depth > 0 {
        let t = &etoks[i];
        if is_punct(source, t, "(") {
            depth += 1;
        } else if is_punct(source, t, ")") {
            depth -= 1;
            if depth == 0 {
                break;
            }
        } else if depth == 1 && is_punct(source, t, ",") {
            expect_param = true;
        } else if depth == 1 && expect_param && t.kind == ExprKind::Ident {
            params.push(tok_text(source, t).to_owned());
            expect_param = false;
        }
        i += 1;
    }
    Some((name, params))
}

/// Parse `set <name> = namespace(k1=v1, k2=v2, ...)` into `(name, Vec<(key, val_span)>)`.
fn parse_set_namespace(
    source: &str,
    body_span: Range<usize>,
) -> Option<(String, Vec<NsFieldInit>)> {
    let etoks = lex_expr(&source[body_span.clone()], body_span.start);
    if etoks.len() < 6
        || !is_ident(source, &etoks[0], "set")
        || etoks[1].kind != ExprKind::Ident
        || !is_punct(source, &etoks[2], "=")
        || !is_ident(source, &etoks[3], "namespace")
        || !is_punct(source, &etoks[4], "(")
        || !is_punct(source, etoks.last()?, ")")
    {
        return None;
    }
    let ns_name = tok_text(source, &etoks[1]).to_owned();
    let inner = &etoks[5..etoks.len() - 1];
    let mut fields = Vec::new();
    let mut i = 0usize;
    while i < inner.len() {
        if inner[i].kind != ExprKind::Ident {
            return None;
        }
        let key = tok_text(source, &inner[i]).to_owned();
        if i + 2 >= inner.len() || !is_punct(source, &inner[i + 1], "=") {
            return None;
        }
        let val_start = inner[i + 2].span.start;
        let mut j = i + 2;
        let mut depth = 0i32;
        while j < inner.len() {
            match tok_text(source, &inner[j]) {
                "(" | "[" | "{" => depth += 1,
                ")" | "]" | "}" => depth -= 1,
                "," if depth == 0 => break,
                _ => {}
            }
            j += 1;
        }
        if j <= i + 2 {
            return None;
        }
        let val_end = inner[j - 1].span.end;
        fields.push((key, val_start..val_end));
        i = if j < inner.len() { j + 1 } else { j };
    }
    Some((ns_name, fields))
}

/// Parse simple `set <var> = ...` (not `<ns>.<field> = ...`), returning `<var>`.
fn parse_set_var_name(source: &str, body_span: Range<usize>) -> Option<String> {
    let etoks = lex_expr(&source[body_span.clone()], body_span.start);
    if etoks.len() >= 4
        && is_ident(source, &etoks[0], "set")
        && etoks[1].kind == ExprKind::Ident
        && is_punct(source, &etoks[2], "=")
    {
        Some(tok_text(source, &etoks[1]).to_owned())
    } else {
        None
    }
}

/// Parse `set <ns>.<field> = <rhs_expr>`, returning `(ns, field, rhs_tokens)`.
fn parse_set_ns_field(
    source: &str,
    body_span: Range<usize>,
) -> Option<(String, String, Vec<ExprTok>)> {
    let etoks = lex_expr(&source[body_span.clone()], body_span.start);
    if etoks.len() >= 6
        && is_ident(source, &etoks[0], "set")
        && etoks[1].kind == ExprKind::Ident
        && is_punct(source, &etoks[2], ".")
        && etoks[3].kind == ExprKind::Ident
        && is_punct(source, &etoks[4], "=")
    {
        Some((
            tok_text(source, &etoks[1]).to_owned(),
            tok_text(source, &etoks[3]).to_owned(),
            etoks[5..].to_vec(),
        ))
    } else {
        None
    }
}

fn token_expr_spans(tok: &JinjaTok) -> Option<Range<usize>> {
    match tok {
        JinjaTok::Var { expr_span, .. } => Some(expr_span.clone()),
        JinjaTok::Tag { body_span, .. } => Some(body_span.clone()),
        JinjaTok::Text(_) | JinjaTok::Comment => None,
    }
}

/// Check if `rhs` is strictly `messages` or `messages[1:]`.
fn is_messages_or_tail1_slice(source: &str, rhs: &[ExprTok]) -> bool {
    if rhs.len() == 1 && is_ident(source, &rhs[0], "messages") {
        return true;
    }
    rhs.len() == 5
        && is_ident(source, &rhs[0], "messages")
        && is_punct(source, &rhs[1], "[")
        && rhs[2].kind == ExprKind::Int
        && tok_text(source, &rhs[2]) == "1"
        && is_punct(source, &rhs[3], ":")
        && is_punct(source, &rhs[4], "]")
}

/// Check that every `messages` occurrence in `toks[range]` (skipping macros)
/// is either `messages[0]`, a bare boolean check (`not messages` / `if messages`),
/// or (when `seq_var != "messages"`) the RHS of `set <seq_var> = messages` /
/// `set <seq_var> = messages[1:]`. When `seq_var != "messages"`, also verify
/// that `<seq_var>` is initialized at top level before `range.end`, only ever
/// assigned `messages` or `messages[1:]` at `for_depth == 0`, and never read
/// in `toks[range]`.
fn preamble_messages_only_index0_or_bool(
    source: &str,
    toks: &[JinjaTok],
    range: Range<usize>,
    macro_tok_ranges: &[Range<usize>],
    seq_var: &str,
) -> bool {
    let in_macro = |idx: usize| macro_tok_ranges.iter().any(|r| r.contains(&idx));
    let mut if_depth = 0usize;
    let mut for_depth = 0usize;
    let mut saw_top_seq_init = seq_var == "messages";

    for (idx, tok) in toks.iter().enumerate().take(range.end).skip(range.start) {
        if in_macro(idx) {
            continue;
        }
        if let JinjaTok::Tag {
            keyword, body_span, ..
        } = tok
        {
            match keyword.as_str() {
                "if" => if_depth += 1,
                "endif" => if_depth = if_depth.saturating_sub(1),
                "for" => for_depth += 1,
                "endfor" => for_depth = for_depth.saturating_sub(1),
                "set" if seq_var != "messages" => {
                    if let Some(var) = parse_set_var_name(source, body_span.clone()) {
                        if var == seq_var {
                            let etoks = lex_expr(&source[body_span.clone()], body_span.start);
                            let rhs = &etoks[3..];
                            if for_depth != 0 || !is_messages_or_tail1_slice(source, rhs) {
                                return false;
                            }
                            if if_depth == 0 && rhs.len() == 1 {
                                saw_top_seq_init = true;
                            }
                            continue;
                        }
                    }
                }
                _ => {}
            }
        }
        let Some(espan) = token_expr_spans(tok) else {
            continue;
        };
        let etoks = lex_expr(&source[espan.clone()], espan.start);
        let mut i = 0usize;
        while i < etoks.len() {
            if seq_var != "messages" && is_bare_ident(source, &etoks, i, seq_var) {
                return false;
            }
            if is_bare_ident(source, &etoks, i, "messages") {
                if i + 3 < etoks.len()
                    && is_punct(source, &etoks[i + 1], "[")
                    && etoks[i + 2].kind == ExprKind::Int
                    && tok_text(source, &etoks[i + 2]) == "0"
                    && is_punct(source, &etoks[i + 3], "]")
                {
                    i += 4;
                    continue;
                }
                // Bare boolean test: must not be followed by `[`, `.`, `|`, `(`.
                let next_ok = etoks
                    .get(i + 1)
                    .is_none_or(|nxt| !matches!(tok_text(source, nxt), "[" | "." | "|" | "("));
                // And must be preceded by `if`, `elif`, `not`, `and`, `or`, `(`.
                let prev_ok = i > 0
                    && matches!(
                        tok_text(source, &etoks[i - 1]),
                        "if" | "elif" | "not" | "and" | "or" | "("
                    );
                if !(next_ok && prev_ok) {
                    return false;
                }
            }
            i += 1;
        }
    }
    saw_top_seq_init
}

/// Check that `toks[range]` emits zero output (no `Var` tokens and no
/// non-whitespace `Text` tokens).
fn emits_zero_output(source: &str, toks: &[JinjaTok], range: Range<usize>) -> bool {
    for tok in &toks[range] {
        match tok {
            JinjaTok::Var { .. } => return false,
            JinjaTok::Text(span) => {
                if !source[span.clone()].trim().is_empty() {
                    return false;
                }
            }
            JinjaTok::Comment | JinjaTok::Tag { .. } => {}
        }
    }
    true
}

/// Verify an optional post-prescan guard between `prescan_close + 1` and
/// `main_open`: only whitespace, comments, or `{% if <ns>.<flag> %}...{% endif %}`
/// (which cannot execute when `<ns>.<flag>` is false).
fn check_post_prescan_gap(
    source: &str,
    toks: &[JinjaTok],
    range: Range<usize>,
    flag_guard: Option<(&str, &str)>,
) -> bool {
    let mut i = range.start;
    while i < range.end {
        match &toks[i] {
            JinjaTok::Comment => i += 1,
            JinjaTok::Text(span) if source[span.clone()].trim().is_empty() => i += 1,
            JinjaTok::Tag {
                keyword, body_span, ..
            } if keyword == "if" => {
                let Some((ns_name, flag_name)) = flag_guard else {
                    return false;
                };
                let etoks = lex_expr(&source[body_span.clone()], body_span.start);
                let exact_flag = etoks.len() == 4
                    && is_ident(source, &etoks[0], "if")
                    && is_ident(source, &etoks[1], ns_name)
                    && is_punct(source, &etoks[2], ".")
                    && is_ident(source, &etoks[3], flag_name);
                if !exact_flag {
                    return false;
                }
                // Advance to matching `endif`, refusing any `else`/`elif`.
                let mut depth = 1usize;
                i += 1;
                while i < range.end && depth > 0 {
                    if let JinjaTok::Tag { keyword, .. } = &toks[i] {
                        match keyword.as_str() {
                            "if" => depth += 1,
                            "endif" => depth -= 1,
                            "else" | "elif" if depth == 1 => return false,
                            _ => {}
                        }
                    }
                    i += 1;
                }
                if depth != 0 {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}

/// Rewrite outer (`inner_for_depth == 0`) `loop.<attr>` references in `toks[body_range]`.
/// Also rewrites `loop.<attr>` appearing in the header expression of a direct
/// inner `for` tag (evaluated in the outer loop's scope in Jinja2/MiniJinja).
/// Returns `(rewritten_body, uses_one_step_lookahead)` or `None` if an
/// unsupported `loop.*` attribute or bare `loop` is encountered.
fn rewrite_main_loop_body(
    source: &str,
    toks: &[JinjaTok],
    body_start_byte: usize,
    body_end_byte: usize,
    body_tok_range: Range<usize>,
    seq_var: &str,
) -> Option<(String, bool)> {
    let mut edits: Vec<(Range<usize>, String)> = Vec::new();
    let mut inner_for_depth = 0usize;
    let mut uses_one_step = false;

    for tok in &toks[body_tok_range] {
        let mut is_inner_for_open = false;
        if let JinjaTok::Tag { keyword, .. } = tok {
            if keyword == "for" {
                is_inner_for_open = true;
            } else if keyword == "endfor" {
                inner_for_depth = inner_for_depth.checked_sub(1)?;
                continue;
            } else if inner_for_depth == 0 && matches!(keyword.as_str(), "break" | "continue") {
                return None;
            }
        }
        if inner_for_depth == 0 {
            if let Some(espan) = token_expr_spans(tok) {
                let etoks = lex_expr(&source[espan.clone()], espan.start);
                let mut i = 0usize;
                while i < etoks.len() {
                    if is_bare_ident(source, &etoks, i, "loop") {
                        // Must be `loop.<attr>` and not called as a function.
                        if i + 2 >= etoks.len()
                            || !is_punct(source, &etoks[i + 1], ".")
                            || etoks[i + 2].kind != ExprKind::Ident
                        {
                            return None;
                        }
                        if etoks
                            .get(i + 3)
                            .is_some_and(|nxt| is_punct(source, nxt, "("))
                        {
                            return None;
                        }
                        let attr = tok_text(source, &etoks[i + 2]);
                        let full_span = etoks[i].span.start..etoks[i + 2].span.end;
                        match attr {
                            "index0" => {
                                edits.push((full_span, "(__ember_cut + loop.index0)".to_owned()));
                            }
                            "index" => {
                                edits.push((full_span, "(__ember_cut + loop.index)".to_owned()));
                            }
                            "first" => {
                                edits.push((
                                    full_span,
                                    "(__ember_cut == 0 and loop.first)".to_owned(),
                                ));
                            }
                            "previtem" => edits.push((
                                full_span,
                                format!(
                                    "({seq_var}[__ember_cut - 1] if loop.first and __ember_cut > 0 else loop.previtem)"
                                ),
                            )),
                            "last" | "nextitem" => {
                                uses_one_step = true;
                            }
                            "depth" | "depth0" => {}
                            // `length`, `revindex`, `revindex0`, `cycle`, `changed`, etc. -> fail closed.
                            _ => return None,
                        }
                        i += 3;
                        continue;
                    }
                    i += 1;
                }
            }
        }
        if is_inner_for_open {
            inner_for_depth += 1;
        }
    }

    let mut out = String::with_capacity(body_end_byte - body_start_byte + edits.len() * 32);
    let mut cursor = body_start_byte;
    for (span, repl) in edits {
        out.push_str(&source[cursor..span.start]);
        out.push_str(&repl);
        cursor = span.end;
    }
    out.push_str(&source[cursor..body_end_byte]);
    Some((out, uses_one_step))
}

/// Rewrite `loop.index0` -> `(__ember_prefix_len + loop.index0)` inside a
/// forward pre-scan loop body (for `ForwardOverwrite`).
fn rewrite_prescan_forward_body(
    source: &str,
    toks: &[JinjaTok],
    body_start_byte: usize,
    body_end_byte: usize,
    body_tok_range: Range<usize>,
) -> Option<String> {
    let mut edits: Vec<(Range<usize>, &'static str)> = Vec::new();
    let mut inner_for_depth = 0usize;
    for tok in &toks[body_tok_range] {
        if let JinjaTok::Tag { keyword, .. } = tok {
            if keyword == "for" {
                inner_for_depth += 1;
            } else if keyword == "endfor" {
                inner_for_depth = inner_for_depth.checked_sub(1)?;
            } else if inner_for_depth == 0 && matches!(keyword.as_str(), "break" | "continue") {
                return None;
            }
        }
        if inner_for_depth != 0 {
            continue;
        }
        let Some(espan) = token_expr_spans(tok) else {
            continue;
        };
        let etoks = lex_expr(&source[espan.clone()], espan.start);
        let mut i = 0usize;
        while i < etoks.len() {
            if is_bare_ident(source, &etoks, i, "loop") {
                if i + 2 >= etoks.len()
                    || !is_punct(source, &etoks[i + 1], ".")
                    || !is_ident(source, &etoks[i + 2], "index0")
                {
                    return None;
                }
                edits.push((
                    etoks[i].span.start..etoks[i + 2].span.end,
                    "(__ember_prefix_len + loop.index0)",
                ));
                i += 3;
                continue;
            }
            i += 1;
        }
    }
    let mut out = String::with_capacity(body_end_byte - body_start_byte + edits.len() * 32);
    let mut cursor = body_start_byte;
    for (span, repl) in edits {
        out.push_str(&source[cursor..span.start]);
        out.push_str(repl);
        cursor = span.end;
    }
    out.push_str(&source[cursor..body_end_byte]);
    Some(out)
}

/// Analyze an optional pre-scan `for` loop immediately preceding `main_for`.
/// Returns `(prescan_start_tok_idx, PrescanKind, prescan_source_body)`.
fn analyze_prescan(
    source: &str,
    toks: &[JinjaTok],
    prescan_for: &TopFor,
    main_open_tok_idx: usize,
    macros: &[MacroDef],
    seq_var: &str,
) -> Option<(usize, PrescanKind, String)> {
    if !emits_zero_output(
        source,
        toks,
        (prescan_for.open_tok_idx + 1)..prescan_for.close_tok_idx,
    ) {
        return None;
    }

    // Find the `set <ns> = namespace(...)` tag immediately before `prescan_for`
    // (skipping whitespace and comments).
    let mut init_tok_idx = prescan_for.open_tok_idx.checked_sub(1)?;
    loop {
        match &toks[init_tok_idx] {
            JinjaTok::Comment => {}
            JinjaTok::Text(span) if source[span.clone()].trim().is_empty() => {}
            JinjaTok::Tag { keyword, .. } if keyword == "set" => break,
            _ => return None,
        }
        init_tok_idx = init_tok_idx.checked_sub(1)?;
    }

    let JinjaTok::Tag {
        body_span: init_body_span,
        ..
    } = &toks[init_tok_idx]
    else {
        return None;
    };
    let (ns_name, ns_fields) = parse_set_namespace(source, init_body_span.clone())?;
    let body_range = (prescan_for.open_tok_idx + 1)..prescan_for.close_tok_idx;

    let JinjaTok::Tag {
        span: open_span,
        trim_right: open_tr,
        ..
    } = &toks[prescan_for.open_tok_idx]
    else {
        return None;
    };
    let JinjaTok::Tag {
        span: close_span,
        trim_left: close_tl,
        ..
    } = &toks[prescan_for.close_tok_idx]
    else {
        return None;
    };

    // Collect macros transitively called inside `prescan_for`.
    let used_macros = collect_called_macros(source, toks, body_range.clone(), macros);
    let mut macro_prefix = String::new();
    for m in macros {
        if used_macros.contains(&m.name) {
            push_trimmed_macro(&mut macro_prefix, source, m);
        }
    }

    match &prescan_for.iter_kind {
        ForIterKind::Seq(iter_seq) if iter_seq == seq_var => {
            // ForwardOverwrite: single field `ns = namespace(field=init)`,
            // body only sets `ns.field = loop.index0`, never reads `ns` or
            // `messages`/`seq_var` or other `loop.*` properties.
            if ns_fields.len() != 1 {
                return None;
            }
            let field_name = ns_fields[0].0.clone();
            if !check_post_prescan_gap(
                source,
                toks,
                (prescan_for.close_tok_idx + 1)..main_open_tok_idx,
                None,
            ) {
                return None;
            }
            let mut saw_assign = false;
            for tok in &toks[body_range.clone()] {
                let Some(espan) = token_expr_spans(tok) else {
                    continue;
                };
                if let JinjaTok::Tag {
                    keyword, body_span, ..
                } = tok
                {
                    if keyword == "set" {
                        if let Some((target_ns, target_field, rhs)) =
                            parse_set_ns_field(source, body_span.clone())
                        {
                            if target_ns != ns_name || target_field != field_name {
                                return None;
                            }
                            if rhs.len() != 3
                                || !is_ident(source, &rhs[0], "loop")
                                || !is_punct(source, &rhs[1], ".")
                                || !is_ident(source, &rhs[2], "index0")
                            {
                                return None;
                            }
                            saw_assign = true;
                            continue;
                        }
                    }
                }
                let etoks = lex_expr(&source[espan.clone()], espan.start);
                for i in 0..etoks.len() {
                    if is_bare_ident(source, &etoks, i, &ns_name)
                        || is_bare_ident(source, &etoks, i, "messages")
                        || is_bare_ident(source, &etoks, i, seq_var)
                        || is_bare_ident(source, &etoks, i, "loop")
                    {
                        return None;
                    }
                }
            }
            if !saw_assign {
                return None;
            }
            let rewritten_body = rewrite_prescan_forward_body(
                source,
                toks,
                open_span.end,
                close_span.start,
                body_range,
            )?;
            let mut prescan_src = macro_prefix;
            prescan_src.push_str("{%- for ");
            prescan_src.push_str(&prescan_for.var_name);
            prescan_src.push_str(" in __ember_suffix_msgs ");
            if *open_tr {
                prescan_src.push('-');
            }
            prescan_src.push_str("%}");
            prescan_src.push_str(&rewritten_body);
            prescan_src.push_str(if *close_tl {
                "{%- endfor -%}"
            } else {
                "{% endfor -%}"
            });
            Some((
                init_tok_idx,
                PrescanKind::ForwardOverwrite {
                    ns_name,
                    field_name,
                },
                prescan_src,
            ))
        }
        ForIterKind::SeqIndexRange(iter_seq) if iter_seq == seq_var => {
            // ForwardIndexOverwrite: `for <idx> in range(<seq>|length)` with
            // single field `ns = namespace(field=init)`, body only assigns
            // `ns.field = <idx>` and reads `<seq>` strictly as `<seq>[<idx>]`.
            if ns_fields.len() != 1 || prescan_for.var_name.is_empty() {
                return None;
            }
            let field_name = ns_fields[0].0.clone();
            let idx_var = prescan_for.var_name.as_str();
            if !check_post_prescan_gap(
                source,
                toks,
                (prescan_for.close_tok_idx + 1)..main_open_tok_idx,
                None,
            ) {
                return None;
            }
            let mut saw_assign = false;
            for tok in &toks[body_range.clone()] {
                if let JinjaTok::Tag {
                    keyword, body_span, ..
                } = tok
                {
                    match keyword.as_str() {
                        "for" | "endfor" | "break" | "continue" => return None,
                        "set" => {
                            if let Some((target_ns, target_field, rhs)) =
                                parse_set_ns_field(source, body_span.clone())
                            {
                                if target_ns != ns_name || target_field != field_name {
                                    return None;
                                }
                                if rhs.len() != 1 || !is_ident(source, &rhs[0], idx_var) {
                                    return None;
                                }
                                saw_assign = true;
                                continue;
                            }
                            if let Some(var) = parse_set_var_name(source, body_span.clone()) {
                                if var == idx_var || var == ns_name || var == seq_var {
                                    return None;
                                }
                            } else {
                                return None;
                            }
                        }
                        _ => {}
                    }
                }
                let Some(espan) = token_expr_spans(tok) else {
                    continue;
                };
                let etoks = lex_expr(&source[espan.clone()], espan.start);
                let mut i = 0usize;
                while i < etoks.len() {
                    if is_bare_ident(source, &etoks, i, &ns_name)
                        || is_bare_ident(source, &etoks, i, "loop")
                        || (seq_var != "messages" && is_bare_ident(source, &etoks, i, "messages"))
                    {
                        return None;
                    }
                    if is_bare_ident(source, &etoks, i, seq_var) {
                        let indexed_by_idx = i + 3 < etoks.len()
                            && is_punct(source, &etoks[i + 1], "[")
                            && is_ident(source, &etoks[i + 2], idx_var)
                            && is_punct(source, &etoks[i + 3], "]");
                        if !indexed_by_idx {
                            return None;
                        }
                        i += 4;
                        continue;
                    }
                    i += 1;
                }
            }
            if !saw_assign {
                return None;
            }
            let mut prescan_src = macro_prefix;
            prescan_src.push_str("{%- for __ember_off in range(__ember_suffix_len) -%}{%- set ");
            prescan_src.push_str(idx_var);
            prescan_src.push_str(" = __ember_prefix_len + __ember_off ");
            if *open_tr {
                prescan_src.push('-');
            }
            prescan_src.push_str("%}");
            prescan_src.push_str(&source[open_span.end..close_span.start]);
            prescan_src.push_str(if *close_tl {
                "{%- endfor -%}"
            } else {
                "{% endfor -%}"
            });
            Some((
                init_tok_idx,
                PrescanKind::ForwardIndexOverwrite {
                    ns_name,
                    field_name,
                },
                prescan_src,
            ))
        }
        ForIterKind::SeqReversed(iter_seq) if iter_seq == seq_var => {
            // ReverseFirstMatch: `ns = namespace(flag=true, field=...)` (2 fields),
            // loop over `<seq>[::-1]`, single guarded transition
            // `if ns.flag ...: set ns.flag = false; set ns.field = index`.
            if ns_fields.len() != 2 {
                return None;
            }
            let (flag_name, field_name) = if source[ns_fields[0].1.clone()].trim() == "true" {
                (ns_fields[0].0.clone(), ns_fields[1].0.clone())
            } else if source[ns_fields[1].1.clone()].trim() == "true" {
                (ns_fields[1].0.clone(), ns_fields[0].0.clone())
            } else {
                return None;
            };
            if !check_post_prescan_gap(
                source,
                toks,
                (prescan_for.close_tok_idx + 1)..main_open_tok_idx,
                Some((&ns_name, &flag_name)),
            ) {
                return None;
            }

            // Track local `index` aliases of `(<seq>|length - 1) - loop.index0`
            // and verify every `ns` read/write and `messages`/`seq_var`/`loop` access.
            let mut idx_var: Option<String> = None;
            let mut flag_guard_depth: Option<usize> = None;
            let mut if_depth = 0usize;
            let mut saw_flag_false = false;
            let mut saw_field_set = false;

            for tok in &toks[body_range.clone()] {
                let JinjaTok::Tag {
                    keyword, body_span, ..
                } = tok
                else {
                    continue;
                };
                let etoks = lex_expr(&source[body_span.clone()], body_span.start);
                match keyword.as_str() {
                    "if" => {
                        if_depth += 1;
                        // Check if this `if` starts with `ns.flag` (optionally `and ...`).
                        if flag_guard_depth.is_none()
                            && etoks.len() >= 4
                            && is_ident(source, &etoks[1], &ns_name)
                            && is_punct(source, &etoks[2], ".")
                            && is_ident(source, &etoks[3], &flag_name)
                            && (etoks.len() == 4 || is_ident(source, &etoks[4], "and"))
                        {
                            // Ensure `or` does not appear at top level of this condition.
                            let mut paren = 0i32;
                            let mut has_top_or = false;
                            for t in &etoks[4..] {
                                match tok_text(source, t) {
                                    "(" => paren += 1,
                                    ")" => paren -= 1,
                                    "or" if paren == 0 => has_top_or = true,
                                    _ => {}
                                }
                            }
                            if !has_top_or {
                                flag_guard_depth = Some(if_depth);
                            }
                        }
                        // Reject `messages`, `seq_var`, `loop`, or `ns.field` inside `if` condition.
                        for (i, _) in etoks.iter().enumerate() {
                            if is_bare_ident(source, &etoks, i, "messages")
                                || is_bare_ident(source, &etoks, i, seq_var)
                                || is_bare_ident(source, &etoks, i, "loop")
                            {
                                return None;
                            }
                            if is_bare_ident(source, &etoks, i, &ns_name)
                                && !(i + 2 < etoks.len()
                                    && is_punct(source, &etoks[i + 1], ".")
                                    && is_ident(source, &etoks[i + 2], &flag_name))
                            {
                                return None;
                            }
                        }
                    }
                    "elif" | "else" => {
                        if flag_guard_depth == Some(if_depth) {
                            flag_guard_depth = None;
                        }
                    }
                    "endif" => {
                        if flag_guard_depth == Some(if_depth) {
                            flag_guard_depth = None;
                        }
                        if_depth = if_depth.checked_sub(1)?;
                    }
                    "set" => {
                        if let Some((target_ns, target_field, rhs)) =
                            parse_set_ns_field(source, body_span.clone())
                        {
                            // Must be inside `if ns.flag and ...` and mutate only `ns`.
                            if flag_guard_depth.is_none() || target_ns != ns_name {
                                return None;
                            }
                            if target_field == flag_name {
                                if rhs.len() != 1 || !is_ident(source, &rhs[0], "false") {
                                    return None;
                                }
                                saw_flag_false = true;
                            } else if target_field == field_name {
                                let matches_idx_var = idx_var.as_deref().is_some_and(|v| {
                                    rhs.len() == 1 && is_ident(source, &rhs[0], v)
                                });
                                if !matches_idx_var && !is_reverse_index_expr(source, &rhs, seq_var)
                                {
                                    return None;
                                }
                                saw_field_set = true;
                            } else {
                                return None;
                            }
                        } else if let Some(var) = parse_set_var_name(source, body_span.clone()) {
                            let rhs = &etoks[3..];
                            if is_reverse_index_expr(source, rhs, seq_var) {
                                idx_var = Some(var);
                            } else {
                                // Local computation (e.g. `content = render_content(...)`):
                                // must be independent of `messages`/`seq_var`/`loop`/`ns`.
                                for (i, _) in rhs.iter().enumerate() {
                                    if is_bare_ident(source, rhs, i, "messages")
                                        || is_bare_ident(source, rhs, i, seq_var)
                                        || is_bare_ident(source, rhs, i, "loop")
                                        || is_bare_ident(source, rhs, i, &ns_name)
                                    {
                                        return None;
                                    }
                                }
                            }
                        } else {
                            return None;
                        }
                    }
                    "for" | "endfor" => return None,
                    _ => return None,
                }
            }
            if !saw_flag_false || !saw_field_set {
                return None;
            }

            let mut prescan_src = macro_prefix;
            prescan_src.push_str("{%- ");
            prescan_src.push_str(source[init_body_span.clone()].trim());
            prescan_src.push_str(" -%}{%- for ");
            prescan_src.push_str(&prescan_for.var_name);
            prescan_src.push_str(" in __ember_rev_suffix_msgs ");
            if *open_tr {
                prescan_src.push('-');
            }
            prescan_src.push_str("%}");
            prescan_src.push_str(&source[open_span.end..close_span.start]);
            prescan_src.push_str(if *close_tl {
                "{%- endfor -%}"
            } else {
                "{% endfor -%}"
            });

            Some((
                init_tok_idx,
                PrescanKind::ReverseFirstMatch {
                    ns_name,
                    flag_name,
                    field_name,
                },
                prescan_src,
            ))
        }
        _ => None,
    }
}

/// Recognizes `(<seq>|length - 1) - loop.index0` (with or without outer parens).
fn is_reverse_index_expr(source: &str, etoks: &[ExprTok], seq_var: &str) -> bool {
    let s = etoks;
    // Strip optional matching parens around the left `(<seq>|length - 1)`.
    if s.len() == 11
        && is_punct(source, &s[0], "(")
        && is_ident(source, &s[1], seq_var)
        && is_punct(source, &s[2], "|")
        && is_ident(source, &s[3], "length")
        && is_punct(source, &s[4], "-")
        && s[5].kind == ExprKind::Int
        && tok_text(source, &s[5]) == "1"
        && is_punct(source, &s[6], ")")
        && is_punct(source, &s[7], "-")
        && is_ident(source, &s[8], "loop")
        && is_punct(source, &s[9], ".")
        && is_ident(source, &s[10], "index0")
    {
        return true;
    }
    if s.len() == 9
        && is_ident(source, &s[0], seq_var)
        && is_punct(source, &s[1], "|")
        && is_ident(source, &s[2], "length")
        && is_punct(source, &s[3], "-")
        && s[4].kind == ExprKind::Int
        && tok_text(source, &s[4]) == "1"
        && is_punct(source, &s[5], "-")
        && is_ident(source, &s[6], "loop")
        && is_punct(source, &s[7], ".")
        && is_ident(source, &s[8], "index0")
    {
        return true;
    }
    false
}

/// Emit a macro definition slice with outer `{%- macro ... endmacro -%}` trim
/// markers so concatenating hoisted macros produces zero bytes.
fn push_trimmed_macro(out: &mut String, source: &str, m: &MacroDef) {
    let slice = &source[m.span.clone()];
    // Replace leading `{%` (without `-`) with `{%-`, and trailing `%}` (without `-`) with `-%}`.
    if let Some(rest) = slice.strip_prefix("{%-") {
        out.push_str("{%-");
        if let Some(body) = rest.strip_suffix("-%}") {
            out.push_str(body);
            out.push_str("-%}");
        } else if let Some(body) = rest.strip_suffix("%}") {
            out.push_str(body);
            out.push_str("-%}");
        } else {
            out.push_str(rest);
        }
    } else if let Some(rest) = slice.strip_prefix("{%") {
        out.push_str("{%-");
        if let Some(body) = rest.strip_suffix("-%}") {
            out.push_str(body);
            out.push_str("-%}");
        } else if let Some(body) = rest.strip_suffix("%}") {
            out.push_str(body);
            out.push_str("-%}");
        } else {
            out.push_str(rest);
        }
    } else {
        out.push_str(slice);
    }
}

/// Collect names of all macros transitively referenced by `toks[range]`.
fn collect_called_macros(
    source: &str,
    toks: &[JinjaTok],
    range: Range<usize>,
    macros: &[MacroDef],
) -> HashSet<String> {
    let macro_map: HashMap<&str, &MacroDef> = macros.iter().map(|m| (m.name.as_str(), m)).collect();
    let mut visited = HashSet::new();
    let mut queue = Vec::new();
    let scan = |r: Range<usize>, visited: &mut HashSet<String>, queue: &mut Vec<String>| {
        for tok in &toks[r] {
            let Some(espan) = token_expr_spans(tok) else {
                continue;
            };
            let etoks = lex_expr(&source[espan.clone()], espan.start);
            for (i, t) in etoks.iter().enumerate() {
                if t.kind == ExprKind::Ident && (i == 0 || !is_punct(source, &etoks[i - 1], ".")) {
                    let name = tok_text(source, t);
                    if macro_map.contains_key(name) && visited.insert(name.to_owned()) {
                        queue.push(name.to_owned());
                    }
                }
            }
        }
    };
    scan(range, &mut visited, &mut queue);
    while let Some(name) = queue.pop() {
        if let Some(m) = macro_map.get(name.as_str()) {
            scan(
                (m.open_tok_idx + 1)..m.close_tok_idx,
                &mut visited,
                &mut queue,
            );
        }
    }
    visited
}

/// Check if a macro's ONLY `<seq_var>` reads are inside `for <k> in range(<p0>, <p1> + 1)`
/// as `<seq_var>[<k>]`, where `<p0>` and `<p1>` are its first two parameters.
fn macro_messages_only_bounded_range(
    source: &str,
    toks: &[JinjaTok],
    m: &MacroDef,
    seq_var: &str,
) -> bool {
    let mut has_seq = false;
    let body = (m.open_tok_idx + 1)..m.close_tok_idx;
    for tok in &toks[body.clone()] {
        let Some(espan) = token_expr_spans(tok) else {
            continue;
        };
        let etoks = lex_expr(&source[espan.clone()], espan.start);
        for i in 0..etoks.len() {
            if seq_var != "messages" && is_bare_ident(source, &etoks, i, "messages") {
                return false;
            }
            if is_bare_ident(source, &etoks, i, seq_var) {
                has_seq = true;
            }
        }
    }
    if !has_seq {
        return false;
    }
    if m.params.len() < 2 {
        return false;
    }
    let p0 = &m.params[0];
    let p1 = &m.params[1];
    let mut bounded_vars: Vec<Option<String>> = Vec::new();
    for tok in &toks[body] {
        if let JinjaTok::Tag {
            keyword, body_span, ..
        } = tok
        {
            if keyword == "for" {
                let etoks = lex_expr(&source[body_span.clone()], body_span.start);
                // `for <k> in range(p0, p1 + 1)`
                let bvar = if etoks.len() == 11
                    && is_ident(source, &etoks[0], "for")
                    && etoks[1].kind == ExprKind::Ident
                    && is_ident(source, &etoks[2], "in")
                    && is_ident(source, &etoks[3], "range")
                    && is_punct(source, &etoks[4], "(")
                    && is_ident(source, &etoks[5], p0)
                    && is_punct(source, &etoks[6], ",")
                    && is_ident(source, &etoks[7], p1)
                    && is_punct(source, &etoks[8], "+")
                    && etoks[9].kind == ExprKind::Int
                    && tok_text(source, &etoks[9]) == "1"
                    && is_punct(source, &etoks[10], ")")
                {
                    Some(tok_text(source, &etoks[1]).to_owned())
                } else {
                    None
                };
                bounded_vars.push(bvar);
            } else if keyword == "endfor" {
                bounded_vars.pop();
            }
        }
        let Some(espan) = token_expr_spans(tok) else {
            continue;
        };
        let etoks = lex_expr(&source[espan.clone()], espan.start);
        let mut i = 0usize;
        while i < etoks.len() {
            if is_bare_ident(source, &etoks, i, seq_var) {
                if i + 3 >= etoks.len()
                    || !is_punct(source, &etoks[i + 1], "[")
                    || etoks[i + 2].kind != ExprKind::Ident
                    || !is_punct(source, &etoks[i + 3], "]")
                {
                    return false;
                }
                let idx_name = tok_text(source, &etoks[i + 2]);
                if !bounded_vars.iter().any(|v| v.as_deref() == Some(idx_name)) {
                    return false;
                }
                i += 4;
                continue;
            }
            i += 1;
        }
    }
    true
}

/// Analyze `<seq_var>` (and `messages`) references inside `main_for` and macros
/// called from it. Accepts:
/// - Zero direct `<seq_var>` / `messages` references -> `Lookahead::None` / `OneStep`
/// - A bounded consecutive role-run scan inside `if/elif <var>.role == '<R>'`
///   -> `Lookahead::TrailingRoleRun { role: '<R>', also_one_step }`
/// - One or more forward-until-not-role inner loops
///   `for <k> in range(loop.index0 + 1, <seq_var> | length)` guarded by a fresh
///   stop-flag namespace -> `Lookahead::StopOnNotRole { role: '<R>', scan_loops, also_one_step }`.
fn analyze_main_loop_messages(
    source: &str,
    toks: &[JinjaTok],
    main_for: &TopFor,
    macros: &[MacroDef],
    uses_one_step: bool,
    seq_var: &str,
    outer_namespaces: &[String],
) -> Option<Lookahead> {
    let body_range = (main_for.open_tok_idx + 1)..main_for.close_tok_idx;
    let called = collect_called_macros(source, toks, body_range.clone(), macros);

    // Classify every called macro that reads `messages` or `seq_var`.
    let mut bounded_range_macros: HashSet<String> = HashSet::new();
    for m in macros {
        if !called.contains(&m.name) {
            continue;
        }
        let mbody = (m.open_tok_idx + 1)..m.close_tok_idx;
        let reads_seq_or_msgs = toks[mbody].iter().any(|tok| {
            token_expr_spans(tok).is_some_and(|espan| {
                let etoks = lex_expr(&source[espan.clone()], espan.start);
                etoks.iter().enumerate().any(|(i, _)| {
                    is_bare_ident(source, &etoks, i, "messages")
                        || is_bare_ident(source, &etoks, i, seq_var)
                })
            })
        });
        if reads_seq_or_msgs {
            if macro_messages_only_bounded_range(source, toks, m, seq_var) {
                bounded_range_macros.insert(m.name.clone());
            } else {
                return None;
            }
        }
    }

    let direct_seq_or_msgs = toks[body_range.clone()].iter().any(|tok| {
        token_expr_spans(tok).is_some_and(|espan| {
            let etoks = lex_expr(&source[espan.clone()], espan.start);
            etoks.iter().enumerate().any(|(i, _)| {
                is_bare_ident(source, &etoks, i, "messages")
                    || is_bare_ident(source, &etoks, i, seq_var)
            })
        })
    });

    if !direct_seq_or_msgs && bounded_range_macros.is_empty() {
        return Some(if uses_one_step {
            Lookahead::OneStep
        } else {
            Lookahead::None
        });
    }

    // Track `if/elif <var>.role == '<R>'` branches, role-run bounds, and verify
    // every `<seq_var>` / `messages` read and every call to `bounded_range_macros`.
    let mut if_stack: Vec<Option<String>> = Vec::new();
    let mut detected_role: Option<String> = None;
    let mut stop_not_role: Option<String> = None;
    let mut stop_scan_loops = 0usize;
    let mut start_var: Option<String> = None;
    let mut blk_ns_end: Option<(String, String)> = None;
    let mut role_run_scanned = false;
    let mut scan_if_depth: Option<usize> = None;

    // For-loop stack: None = ordinary inner loop, Some(var) = bounded run loop
    let mut for_stack: Vec<Option<String>> = Vec::new();

    let mut ti = body_range.start;
    while ti < body_range.end {
        let tok = &toks[ti];
        if let JinjaTok::Tag {
            keyword, body_span, ..
        } = tok
        {
            let etoks = lex_expr(&source[body_span.clone()], body_span.start);
            match keyword.as_str() {
                "if" => {
                    let role_match = parse_var_role_eq(source, &etoks, &main_for.var_name);
                    if_stack.push(role_match);
                }
                "elif" => {
                    let role_match = parse_var_role_eq(source, &etoks, &main_for.var_name);
                    if let Some(top) = if_stack.last_mut() {
                        *top = role_match;
                    }
                    // Entering a sibling branch at or above the scan's `if` depth
                    // invalidates per-branch scan state.
                    if if_stack.len() == 1 || scan_if_depth.is_some_and(|d| if_stack.len() <= d) {
                        start_var = None;
                        blk_ns_end = None;
                        role_run_scanned = false;
                        scan_if_depth = None;
                    }
                }
                "else" => {
                    if let Some(top) = if_stack.last_mut() {
                        *top = None;
                    }
                    if if_stack.len() == 1 || scan_if_depth.is_some_and(|d| if_stack.len() <= d) {
                        start_var = None;
                        blk_ns_end = None;
                        role_run_scanned = false;
                        scan_if_depth = None;
                    }
                }
                "endif" => {
                    if_stack.pop();
                    if if_stack.is_empty() || scan_if_depth.is_some_and(|d| if_stack.len() < d) {
                        start_var = None;
                        blk_ns_end = None;
                        role_run_scanned = false;
                        scan_if_depth = None;
                    }
                }
                "set" => {
                    // Reject any mutation of `start_var` or `blk_ns.end_field`
                    // after the verified role-run scan.
                    if let Some((tns, tfield, _)) = parse_set_ns_field(source, body_span.clone()) {
                        if let Some((bns, bfield)) = &blk_ns_end {
                            if tns == *bns && tfield == *bfield {
                                return None;
                            }
                        }
                    }
                    // Detect `set <start_var> = loop.index0`
                    if let Some(v) = parse_set_var_name(source, body_span.clone()) {
                        if start_var.as_deref() == Some(v.as_str()) {
                            return None;
                        }
                        if blk_ns_end.as_ref().is_some_and(|(bns, _)| *bns == v) {
                            return None;
                        }
                        let rhs = &etoks[3..];
                        if rhs.len() == 3
                            && is_ident(source, &rhs[0], "loop")
                            && is_punct(source, &rhs[1], ".")
                            && is_ident(source, &rhs[2], "index0")
                        {
                            start_var = Some(v);
                        }
                    }
                    // Detect `set <blk_ns> = namespace(<end_field>=<start_var>)`
                    if let Some(sv) = &start_var {
                        if let Some((ns, fields)) = parse_set_namespace(source, body_span.clone()) {
                            if fields.len() == 1
                                && source[fields[0].1.clone()].trim() == sv.as_str()
                            {
                                blk_ns_end = Some((ns, fields[0].0.clone()));
                            }
                        }
                    }
                }
                "for" => {
                    // Check 0: forward-scan-until-not-role lookahead loop
                    // `for <k> in range(loop.index0 + 1, <seq_var> | length)`
                    if for_stack.is_empty() {
                        if let Some(kvar) = parse_for_range_next_to_seq_len(source, &etoks, seq_var)
                        {
                            let close_idx = find_matching_endfor(toks, ti, body_range.end)?;
                            let (flag_ns, false_fields) = find_preceding_false_flag_ns(
                                source,
                                toks,
                                body_range.start,
                                ti,
                                outer_namespaces,
                            )?;
                            let role = verify_stop_on_not_role_body(
                                source,
                                toks,
                                (ti + 1)..close_idx,
                                &kvar,
                                seq_var,
                                &flag_ns,
                                &false_fields,
                                &bounded_range_macros,
                            )?;
                            if let Some(prev) = &stop_not_role {
                                if *prev != role {
                                    return None;
                                }
                            } else {
                                stop_not_role = Some(role);
                            }
                            stop_scan_loops += 1;
                            ti = close_idx + 1;
                            continue;
                        }
                    }
                    // Check 1: role-run forward scanner
                    // `for <j> in range(<start_var>, <seq_var>|length)`
                    if let (Some(sv), Some((bns, bfield)), Some(Some(branch_role))) =
                        (&start_var, &blk_ns_end, if_stack.first())
                    {
                        if let Some(jvar) =
                            parse_for_range_to_messages_len(source, &etoks, sv, seq_var)
                        {
                            let close_idx = find_matching_endfor(toks, ti, body_range.end)?;
                            if verify_role_run_scan_body(
                                source,
                                toks,
                                (ti + 1)..close_idx,
                                &jvar,
                                branch_role,
                                bns,
                                bfield,
                                seq_var,
                            ) {
                                if let Some(prev) = &detected_role {
                                    if prev != branch_role {
                                        return None;
                                    }
                                } else {
                                    detected_role = Some(branch_role.clone());
                                }
                                role_run_scanned = true;
                                scan_if_depth = Some(if_stack.len());
                                ti = close_idx + 1;
                                continue;
                            } else {
                                return None;
                            }
                        }
                    }
                    // Check 2: bounded loop `for <k> in range(<start_var>, <blk_ns>.<end_field> + 1)`
                    let bounded_k = if role_run_scanned {
                        if let (Some(sv), Some((bns, bfield))) = (&start_var, &blk_ns_end) {
                            parse_for_range_bounded(source, &etoks, sv, bns, bfield)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    for_stack.push(bounded_k);
                }
                "endfor" => {
                    for_stack.pop();
                }
                _ => {}
            }
        }

        // Verify any `<seq_var>` / `messages` access and any `bounded_range_macros` call in this token.
        if let Some(espan) = token_expr_spans(tok) {
            let etoks = lex_expr(&source[espan.clone()], espan.start);
            let mut i = 0usize;
            while i < etoks.len() {
                if seq_var != "messages" && is_bare_ident(source, &etoks, i, "messages") {
                    return None;
                }
                if is_bare_ident(source, &etoks, i, seq_var) {
                    // Allowed 1: `<seq>[loop.index0 - 1]` or `<seq>[<start_var> - 1]`
                    let back_loop = i + 7 < etoks.len()
                        && is_punct(source, &etoks[i + 1], "[")
                        && is_ident(source, &etoks[i + 2], "loop")
                        && is_punct(source, &etoks[i + 3], ".")
                        && is_ident(source, &etoks[i + 4], "index0")
                        && is_punct(source, &etoks[i + 5], "-")
                        && etoks[i + 6].kind == ExprKind::Int
                        && tok_text(source, &etoks[i + 6]) == "1"
                        && is_punct(source, &etoks[i + 7], "]");
                    if back_loop {
                        i += 8;
                        continue;
                    }
                    let back_sv = start_var.as_deref().is_some_and(|sv| {
                        i + 5 < etoks.len()
                            && is_punct(source, &etoks[i + 1], "[")
                            && is_ident(source, &etoks[i + 2], sv)
                            && is_punct(source, &etoks[i + 3], "-")
                            && etoks[i + 4].kind == ExprKind::Int
                            && tok_text(source, &etoks[i + 4]) == "1"
                            && is_punct(source, &etoks[i + 5], "]")
                    });
                    if back_sv {
                        i += 6;
                        continue;
                    }
                    // Allowed 2: `<seq>[<k>]` where `<k>` is an active bounded loop var.
                    let in_bounded = i + 3 < etoks.len()
                        && is_punct(source, &etoks[i + 1], "[")
                        && etoks[i + 2].kind == ExprKind::Ident
                        && is_punct(source, &etoks[i + 3], "]")
                        && for_stack
                            .iter()
                            .any(|v| v.as_deref() == Some(tok_text(source, &etoks[i + 2])));
                    if in_bounded {
                        i += 4;
                        continue;
                    }
                    return None;
                }
                // Check calls to any macro in `bounded_range_macros`:
                // first two args must be `(<start_var>, <blk_ns>.<end_field>, ...)`.
                if etoks[i].kind == ExprKind::Ident
                    && (i == 0 || !is_punct(source, &etoks[i - 1], "."))
                    && bounded_range_macros.contains(tok_text(source, &etoks[i]))
                {
                    if !role_run_scanned {
                        return None;
                    }
                    let (Some(sv), Some((bns, bfield))) = (&start_var, &blk_ns_end) else {
                        return None;
                    };
                    let ok_call = i + 6 < etoks.len()
                        && is_punct(source, &etoks[i + 1], "(")
                        && is_ident(source, &etoks[i + 2], sv)
                        && is_punct(source, &etoks[i + 3], ",")
                        && is_ident(source, &etoks[i + 4], bns)
                        && is_punct(source, &etoks[i + 5], ".")
                        && is_ident(source, &etoks[i + 6], bfield)
                        && etoks
                            .get(i + 7)
                            .is_some_and(|t| is_punct(source, t, ",") || is_punct(source, t, ")"));
                    if !ok_call {
                        return None;
                    }
                }
                i += 1;
            }
        }
        ti += 1;
    }

    match (detected_role, stop_not_role) {
        (Some(_), Some(_)) => None,
        (Some(role), None) => Some(Lookahead::TrailingRoleRun {
            role,
            also_one_step: uses_one_step,
        }),
        (None, Some(role)) => Some(Lookahead::StopOnNotRole {
            role,
            scan_loops: stop_scan_loops,
            also_one_step: uses_one_step,
        }),
        (None, None) => {
            // Only backward `<seq>[loop.index0 - 1]` reads appeared!
            Some(if uses_one_step {
                Lookahead::OneStep
            } else {
                Lookahead::None
            })
        }
    }
}

fn parse_for_range_next_to_seq_len(
    source: &str,
    etoks: &[ExprTok],
    seq_var: &str,
) -> Option<String> {
    // `for <k> in range(loop.index0 + 1, <seq_var> | length)`
    if etoks.len() == 15
        && is_ident(source, &etoks[0], "for")
        && etoks[1].kind == ExprKind::Ident
        && is_ident(source, &etoks[2], "in")
        && is_ident(source, &etoks[3], "range")
        && is_punct(source, &etoks[4], "(")
        && is_ident(source, &etoks[5], "loop")
        && is_punct(source, &etoks[6], ".")
        && is_ident(source, &etoks[7], "index0")
        && is_punct(source, &etoks[8], "+")
        && etoks[9].kind == ExprKind::Int
        && tok_text(source, &etoks[9]) == "1"
        && is_punct(source, &etoks[10], ",")
        && is_ident(source, &etoks[11], seq_var)
        && is_punct(source, &etoks[12], "|")
        && is_ident(source, &etoks[13], "length")
        && is_punct(source, &etoks[14], ")")
    {
        return Some(tok_text(source, &etoks[1]).to_owned());
    }
    None
}

fn find_preceding_false_flag_ns(
    source: &str,
    toks: &[JinjaTok],
    floor_idx: usize,
    for_idx: usize,
    outer_namespaces: &[String],
) -> Option<(String, Vec<String>)> {
    let mut idx = for_idx.checked_sub(1)?;
    while idx >= floor_idx {
        match &toks[idx] {
            JinjaTok::Comment => {}
            JinjaTok::Text(span) if source[span.clone()].trim().is_empty() => {}
            JinjaTok::Tag {
                keyword, body_span, ..
            } if keyword == "set" => {
                let (ns_name, fields) = parse_set_namespace(source, body_span.clone())?;
                if outer_namespaces.contains(&ns_name) {
                    return None;
                }
                let false_fields: Vec<String> = fields
                    .into_iter()
                    .filter(|(_, span)| source[span.clone()].trim() == "false")
                    .map(|(k, _)| k)
                    .collect();
                if false_fields.is_empty() {
                    return None;
                }
                return Some((ns_name, false_fields));
            }
            _ => return None,
        }
        if idx == floor_idx {
            break;
        }
        idx -= 1;
    }
    None
}

fn trim_ws_and_comments<'a>(source: &str, slice: &'a [JinjaTok]) -> &'a [JinjaTok] {
    let is_ignorable = |t: &JinjaTok| match t {
        JinjaTok::Comment => true,
        JinjaTok::Text(span) => source[span.clone()].trim().is_empty(),
        _ => false,
    };
    let start = slice
        .iter()
        .position(|t| !is_ignorable(t))
        .unwrap_or(slice.len());
    let end = slice
        .iter()
        .rposition(|t| !is_ignorable(t))
        .map_or(start, |p| p + 1);
    &slice[start..end]
}

/// Match `<seq>[<k>]['role'] != '<R>'` or `<seq>[<k>].role != '<R>'`.
fn parse_seq_idx_role_ne(
    source: &str,
    cond: &[ExprTok],
    seq_var: &str,
    kvar: &str,
) -> Option<String> {
    // `<seq>[<k>]['role'] != '<R>'`
    if cond.len() == 9
        && is_ident(source, &cond[0], seq_var)
        && is_punct(source, &cond[1], "[")
        && is_ident(source, &cond[2], kvar)
        && is_punct(source, &cond[3], "]")
        && is_punct(source, &cond[4], "[")
        && cond[5].kind == ExprKind::Str
        && unquote_jinja_str(tok_text(source, &cond[5])).as_deref() == Some("role")
        && is_punct(source, &cond[6], "]")
        && is_punct(source, &cond[7], "!=")
        && cond[8].kind == ExprKind::Str
    {
        return unquote_jinja_str(tok_text(source, &cond[8]));
    }
    // `<seq>[<k>].role != '<R>'`
    if cond.len() == 8
        && is_ident(source, &cond[0], seq_var)
        && is_punct(source, &cond[1], "[")
        && is_ident(source, &cond[2], kvar)
        && is_punct(source, &cond[3], "]")
        && is_punct(source, &cond[4], ".")
        && is_ident(source, &cond[5], "role")
        && is_punct(source, &cond[6], "!=")
        && cond[7].kind == ExprKind::Str
    {
        return unquote_jinja_str(tok_text(source, &cond[7]));
    }
    None
}

/// Verify a payload token slice inside a verified stop-on-not-role loop:
/// - zero `break`/`continue` targeting the forward-scan loop (`rel_for_depth == 0`)
/// - every bare `<seq_var>` access is strictly `<seq_var>[<kvar>]`
/// - zero bare `messages` references when `seq_var != "messages"`
/// - never writes `<flag_ns>.<flag>` (unless `allow_flag_true` is set, in which
///   case only `set <flag_ns>.<flag> = true` is allowed and we track whether it
///   occurred unconditionally at top depth)
/// - never reassigns `<flag_ns>` or `<kvar>` or calls a `seq`-reading macro.
#[allow(clippy::too_many_arguments)]
fn verify_stop_scan_payload(
    source: &str,
    slice: &[JinjaTok],
    kvar: &str,
    seq_var: &str,
    flag_ns: &str,
    flag_field: &str,
    allow_flag_true: bool,
    seq_macros: &HashSet<String>,
) -> Option<bool> {
    let mut rel_for_depth = 0usize;
    let mut rel_if_depth = 0usize;
    let mut saw_unconditional_flag_true = false;

    for tok in slice {
        if let JinjaTok::Tag {
            keyword, body_span, ..
        } = tok
        {
            match keyword.as_str() {
                "for" => rel_for_depth += 1,
                "endfor" => rel_for_depth = rel_for_depth.checked_sub(1)?,
                "if" => rel_if_depth += 1,
                "endif" => rel_if_depth = rel_if_depth.checked_sub(1)?,
                "break" | "continue" if rel_for_depth == 0 => return None,
                "set" => {
                    if let Some((tns, tfield, rhs)) = parse_set_ns_field(source, body_span.clone())
                    {
                        if tns == flag_ns && tfield == flag_field {
                            if !allow_flag_true
                                || rhs.len() != 1
                                || !is_ident(source, &rhs[0], "true")
                            {
                                return None;
                            }
                            if rel_for_depth == 0 && rel_if_depth == 0 {
                                saw_unconditional_flag_true = true;
                            }
                            continue;
                        }
                    } else if let Some(var) = parse_set_var_name(source, body_span.clone()) {
                        if var == flag_ns || var == kvar || var == seq_var {
                            return None;
                        }
                    }
                }
                _ => {}
            }
        }
        let Some(espan) = token_expr_spans(tok) else {
            continue;
        };
        let etoks = lex_expr(&source[espan.clone()], espan.start);
        let mut i = 0usize;
        while i < etoks.len() {
            if seq_var != "messages" && is_bare_ident(source, &etoks, i, "messages") {
                return None;
            }
            if is_bare_ident(source, &etoks, i, seq_var) {
                let indexed_by_k = i + 3 < etoks.len()
                    && is_punct(source, &etoks[i + 1], "[")
                    && is_ident(source, &etoks[i + 2], kvar)
                    && is_punct(source, &etoks[i + 3], "]");
                if !indexed_by_k {
                    return None;
                }
                i += 4;
                continue;
            }
            if etoks[i].kind == ExprKind::Ident
                && (i == 0 || !is_punct(source, &etoks[i - 1], "."))
                && seq_macros.contains(tok_text(source, &etoks[i]))
            {
                return None;
            }
            i += 1;
        }
    }
    if rel_for_depth != 0 || rel_if_depth != 0 {
        return None;
    }
    Some(saw_unconditional_flag_true)
}

/// Verify Form A (`if ns.flag: <empty> elif seq[k]['role'] != R: set ns.flag = true else: ... endif`)
/// or Form B (`if not ns.flag: if seq[k]['role'] != R: ... set ns.flag = true endif endif`).
#[allow(clippy::too_many_arguments)]
fn verify_stop_on_not_role_body(
    source: &str,
    toks: &[JinjaTok],
    range: Range<usize>,
    kvar: &str,
    seq_var: &str,
    flag_ns: &str,
    false_fields: &[String],
    seq_macros: &HashSet<String>,
) -> Option<String> {
    let inner = trim_ws_and_comments(source, &toks[range]);
    if inner.len() < 2 {
        return None;
    }
    let JinjaTok::Tag {
        keyword: open_kw,
        body_span: open_body,
        ..
    } = &inner[0]
    else {
        return None;
    };
    if open_kw != "if" {
        return None;
    }
    // Find depth-1 branch tags and verify the single `if` closes at the final token.
    let mut depth = 1usize;
    let mut depth1_elifs = Vec::new();
    let mut depth1_else: Option<usize> = None;
    let mut outer_endif: Option<usize> = None;
    for (idx, tok) in inner.iter().enumerate().skip(1) {
        if let JinjaTok::Tag { keyword, .. } = tok {
            match keyword.as_str() {
                "if" => depth += 1,
                "elif" if depth == 1 => depth1_elifs.push(idx),
                "else" if depth == 1 => {
                    if depth1_else.is_some() {
                        return None;
                    }
                    depth1_else = Some(idx);
                }
                "endif" => {
                    depth = depth.checked_sub(1)?;
                    if depth == 0 {
                        outer_endif = Some(idx);
                        break;
                    }
                }
                _ => {}
            }
        }
    }
    if outer_endif != Some(inner.len() - 1) {
        return None;
    }

    let open_etoks = lex_expr(&source[open_body.clone()], open_body.start);

    // Form A: `if <flag_ns>.<flag>` / `elif <seq>[<k>]['role'] != '<R>'` / `else`
    if open_etoks.len() == 4
        && is_ident(source, &open_etoks[1], flag_ns)
        && is_punct(source, &open_etoks[2], ".")
        && open_etoks[3].kind == ExprKind::Ident
    {
        let flag_field = tok_text(source, &open_etoks[3]);
        if !false_fields.iter().any(|f| f == flag_field) {
            return None;
        }
        if depth1_elifs.len() != 1 {
            return None;
        }
        let elif_idx = depth1_elifs[0];
        let else_idx = depth1_else?;
        if else_idx <= elif_idx {
            return None;
        }
        // Branch 1 (`if ns.flag`) must be strictly empty.
        if !trim_ws_and_comments(source, &inner[1..elif_idx]).is_empty() {
            return None;
        }
        // Branch 2 (`elif seq[k]['role'] != '<R>'`) must set `ns.flag = true` and nothing else.
        let JinjaTok::Tag {
            body_span: elif_body,
            ..
        } = &inner[elif_idx]
        else {
            return None;
        };
        let elif_etoks = lex_expr(&source[elif_body.clone()], elif_body.start);
        if elif_etoks.is_empty() || !is_ident(source, &elif_etoks[0], "elif") {
            return None;
        }
        let role = parse_seq_idx_role_ne(source, &elif_etoks[1..], seq_var, kvar)?;
        let stop_branch = trim_ws_and_comments(source, &inner[(elif_idx + 1)..else_idx]);
        if stop_branch.len() != 1 {
            return None;
        }
        let JinjaTok::Tag {
            keyword,
            body_span: set_body,
            ..
        } = &stop_branch[0]
        else {
            return None;
        };
        if keyword != "set" {
            return None;
        }
        let (tns, tfield, rhs) = parse_set_ns_field(source, set_body.clone())?;
        if tns != flag_ns
            || tfield != flag_field
            || rhs.len() != 1
            || !is_ident(source, &rhs[0], "true")
        {
            return None;
        }
        // Branch 3 (`else`) runs only for matching `<R>` messages before the first mismatch.
        verify_stop_scan_payload(
            source,
            &inner[(else_idx + 1)..(inner.len() - 1)],
            kvar,
            seq_var,
            flag_ns,
            flag_field,
            false,
            seq_macros,
        )?;
        return Some(role);
    }

    // Form B: `if not <flag_ns>.<flag>` containing a single `if <seq>[<k>]['role'] != '<R>'`
    if open_etoks.len() == 5
        && is_ident(source, &open_etoks[1], "not")
        && is_ident(source, &open_etoks[2], flag_ns)
        && is_punct(source, &open_etoks[3], ".")
        && open_etoks[4].kind == ExprKind::Ident
    {
        let flag_field = tok_text(source, &open_etoks[4]);
        if !false_fields.iter().any(|f| f == flag_field) {
            return None;
        }
        if !depth1_elifs.is_empty() || depth1_else.is_some() {
            return None;
        }
        let mid = trim_ws_and_comments(source, &inner[1..(inner.len() - 1)]);
        if mid.len() < 2 {
            return None;
        }
        let JinjaTok::Tag {
            keyword: inner_kw,
            body_span: inner_body,
            ..
        } = &mid[0]
        else {
            return None;
        };
        if inner_kw != "if" {
            return None;
        }
        let mut inner_depth = 1usize;
        let mut inner_endif: Option<usize> = None;
        for (idx, tok) in mid.iter().enumerate().skip(1) {
            if let JinjaTok::Tag { keyword, .. } = tok {
                match keyword.as_str() {
                    "if" => inner_depth += 1,
                    "elif" | "else" if inner_depth == 1 => return None,
                    "endif" => {
                        inner_depth = inner_depth.checked_sub(1)?;
                        if inner_depth == 0 {
                            inner_endif = Some(idx);
                            break;
                        }
                    }
                    _ => {}
                }
            }
        }
        if inner_endif != Some(mid.len() - 1) {
            return None;
        }
        let inner_etoks = lex_expr(&source[inner_body.clone()], inner_body.start);
        if inner_etoks.is_empty() || !is_ident(source, &inner_etoks[0], "if") {
            return None;
        }
        let role = parse_seq_idx_role_ne(source, &inner_etoks[1..], seq_var, kvar)?;
        let saw_flag_true = verify_stop_scan_payload(
            source,
            &mid[1..(mid.len() - 1)],
            kvar,
            seq_var,
            flag_ns,
            flag_field,
            true,
            seq_macros,
        )?;
        if !saw_flag_true {
            return None;
        }
        return Some(role);
    }

    None
}

fn parse_var_role_eq(source: &str, etoks: &[ExprTok], var_name: &str) -> Option<String> {
    // `if/elif <var>.role == '<lit>'`
    if etoks.len() == 6
        && is_ident(source, &etoks[1], var_name)
        && is_punct(source, &etoks[2], ".")
        && is_ident(source, &etoks[3], "role")
        && is_punct(source, &etoks[4], "==")
        && etoks[5].kind == ExprKind::Str
    {
        return unquote_jinja_str(tok_text(source, &etoks[5]));
    }
    None
}

fn parse_for_range_to_messages_len(
    source: &str,
    etoks: &[ExprTok],
    start_var: &str,
    seq_var: &str,
) -> Option<String> {
    // `for <j> in range(<start_var>, <seq_var>|length)`
    if etoks.len() == 11
        && is_ident(source, &etoks[0], "for")
        && etoks[1].kind == ExprKind::Ident
        && is_ident(source, &etoks[2], "in")
        && is_ident(source, &etoks[3], "range")
        && is_punct(source, &etoks[4], "(")
        && is_ident(source, &etoks[5], start_var)
        && is_punct(source, &etoks[6], ",")
        && is_ident(source, &etoks[7], seq_var)
        && is_punct(source, &etoks[8], "|")
        && is_ident(source, &etoks[9], "length")
        && is_punct(source, &etoks[10], ")")
    {
        return Some(tok_text(source, &etoks[1]).to_owned());
    }
    None
}

fn parse_for_range_bounded(
    source: &str,
    etoks: &[ExprTok],
    start_var: &str,
    blk_ns: &str,
    end_field: &str,
) -> Option<String> {
    // `for <k> in range(<start_var>, <blk_ns>.<end_field> + 1)`
    if etoks.len() == 13
        && is_ident(source, &etoks[0], "for")
        && etoks[1].kind == ExprKind::Ident
        && is_ident(source, &etoks[2], "in")
        && is_ident(source, &etoks[3], "range")
        && is_punct(source, &etoks[4], "(")
        && is_ident(source, &etoks[5], start_var)
        && is_punct(source, &etoks[6], ",")
        && is_ident(source, &etoks[7], blk_ns)
        && is_punct(source, &etoks[8], ".")
        && is_ident(source, &etoks[9], end_field)
        && is_punct(source, &etoks[10], "+")
        && etoks[11].kind == ExprKind::Int
        && tok_text(source, &etoks[11]) == "1"
        && is_punct(source, &etoks[12], ")")
    {
        return Some(tok_text(source, &etoks[1]).to_owned());
    }
    None
}

fn find_matching_endfor(toks: &[JinjaTok], open_idx: usize, limit: usize) -> Option<usize> {
    let mut depth = 1usize;
    let mut i = open_idx + 1;
    while i < limit {
        if let JinjaTok::Tag { keyword, .. } = &toks[i] {
            if keyword == "for" {
                depth += 1;
            } else if keyword == "endfor" {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
        }
        i += 1;
    }
    None
}

/// Verify the body of `for <j> in range(start_var, <seq_var>|length)` is exactly:
/// `if <seq_var>[j].role == '<role>': set blk_ns.end_field = j else: break`.
#[allow(clippy::too_many_arguments)]
fn verify_role_run_scan_body(
    source: &str,
    toks: &[JinjaTok],
    range: Range<usize>,
    jvar: &str,
    role: &str,
    blk_ns: &str,
    end_field: &str,
    seq_var: &str,
) -> bool {
    if !emits_zero_output(source, toks, range.clone()) {
        return false;
    }
    let tags: Vec<(&str, Range<usize>)> = toks[range]
        .iter()
        .filter_map(|t| match t {
            JinjaTok::Tag {
                keyword, body_span, ..
            } => Some((keyword.as_str(), body_span.clone())),
            _ => None,
        })
        .collect();
    if tags.len() != 5 {
        return false;
    }
    if tags[0].0 != "if"
        || tags[1].0 != "set"
        || tags[2].0 != "else"
        || tags[3].0 != "break"
        || tags[4].0 != "endif"
    {
        return false;
    }
    let if_toks = lex_expr(&source[tags[0].1.clone()], tags[0].1.start);
    let if_ok = if_toks.len() == 9
        && is_ident(source, &if_toks[1], seq_var)
        && is_punct(source, &if_toks[2], "[")
        && is_ident(source, &if_toks[3], jvar)
        && is_punct(source, &if_toks[4], "]")
        && is_punct(source, &if_toks[5], ".")
        && is_ident(source, &if_toks[6], "role")
        && is_punct(source, &if_toks[7], "==")
        && if_toks[8].kind == ExprKind::Str
        && unquote_jinja_str(tok_text(source, &if_toks[8])).as_deref() == Some(role);
    if !if_ok {
        return false;
    }
    let Some((tns, tfield, rhs)) = parse_set_ns_field(source, tags[1].1.clone()) else {
        return false;
    };
    tns == blk_ns && tfield == end_field && rhs.len() == 1 && is_ident(source, &rhs[0], jvar)
}

/// Inspect every reference to `<ns>` inside `main_for` to see whether it is
/// strictly `loop.index0 > <ns>.<field>` (and optionally extract an immutable
/// top-level `or`-sibling guard expression that short-circuits it).
fn analyze_prescan_usage(
    source: &str,
    toks: &[JinjaTok],
    main_for: &TopFor,
    prescan_kind: &PrescanKind,
    local_vars_forbidden_in_guard: &HashSet<String>,
) -> (PrescanUsage, Option<String>) {
    let (ns_name, field_name) = match prescan_kind {
        PrescanKind::ForwardOverwrite {
            ns_name,
            field_name,
        }
        | PrescanKind::ForwardIndexOverwrite {
            ns_name,
            field_name,
        }
        | PrescanKind::ReverseFirstMatch {
            ns_name,
            field_name,
            ..
        } => (ns_name.as_str(), field_name.as_str()),
    };

    let body_range = (main_for.open_tok_idx + 1)..main_for.close_tok_idx;
    let mut inner_for_depth = 0usize;
    let mut all_gt_index0 = true;
    let mut count = 0usize;
    let mut guard_expr: Option<String> = None;

    for tok in &toks[body_range] {
        if let JinjaTok::Tag { keyword, .. } = tok {
            if keyword == "for" {
                inner_for_depth += 1;
            } else if keyword == "endfor" {
                inner_for_depth = inner_for_depth.saturating_sub(1);
            }
        }
        let Some(espan) = token_expr_spans(tok) else {
            continue;
        };
        let etoks = lex_expr(&source[espan.clone()], espan.start);
        for (i, _) in etoks.iter().enumerate() {
            if !is_bare_ident(source, &etoks, i, ns_name) {
                continue;
            }
            count += 1;
            // Must be at `inner_for_depth == 0`, matching `loop.index0 > <ns>.<field>`.
            let is_gt = inner_for_depth == 0
                && i >= 4
                && i + 2 < etoks.len()
                && is_ident(source, &etoks[i - 4], "loop")
                && is_punct(source, &etoks[i - 3], ".")
                && is_ident(source, &etoks[i - 2], "index0")
                && is_punct(source, &etoks[i - 1], ">")
                && is_punct(source, &etoks[i + 1], ".")
                && is_ident(source, &etoks[i + 2], field_name);
            if !is_gt {
                all_gt_index0 = false;
                break;
            }
            // If this is the sole occurrence, check for a top-level short-circuit
            // `or`-sibling right before `loop.index0 > ns.field` (either at the
            // root of `if <G> or loop.index0 > ns.field` or inside parentheses
            // `(<G> or loop.index0 > ns.field)`).
            if count == 1 && i >= 5 && is_ident(source, &etoks[i - 5], "or") {
                if let Some(g) =
                    extract_or_guard_before(source, &etoks, i - 5, local_vars_forbidden_in_guard)
                {
                    guard_expr = Some(g);
                }
            } else {
                guard_expr = None;
            }
        }
        if !all_gt_index0 {
            break;
        }
    }

    if !all_gt_index0 {
        return (PrescanUsage::General, None);
    }
    let guard_source = guard_expr.map(|expr| format!("{{%- if {expr} -%}}1{{%- endif -%}}"));
    (
        PrescanUsage::GreaterThanIndex {
            has_short_circuit_guard: guard_source.is_some(),
        },
        guard_source,
    )
}

/// Extract an `or`-sibling expression immediately preceding `or_idx` inside
/// either `if <G> or ...` or `(<G> or ...)` when `<G>` contains no `and` at
/// its own parenthesis level and references no per-iteration local variables.
fn extract_or_guard_before(
    source: &str,
    etoks: &[ExprTok],
    or_idx: usize,
    forbidden_idents: &HashSet<String>,
) -> Option<String> {
    // Walk backwards from `or_idx - 1` to find the enclosing `(` or `if`/`elif`.
    let mut depth = 0i32;
    let mut start = or_idx;
    let mut i = or_idx;
    while i > 0 {
        i -= 1;
        let txt = tok_text(source, &etoks[i]);
        match txt {
            ")" | "]" => depth += 1,
            "(" => {
                if depth == 0 {
                    start = i + 1;
                    break;
                }
                depth -= 1;
            }
            "[" => {
                if depth == 0 {
                    return None;
                }
                depth -= 1;
            }
            "if" | "elif" if depth == 0 => {
                start = i + 1;
                break;
            }
            // An unparenthesized `and` at the same level binds tighter than `or`,
            // which would mean `<lhs> and (<mid> or loop.index0 > ns.x)`? No:
            // `A and B or C` parses as `(A and B) or C`, so `A and B` IS the
            // left operand of `or`! Only verify no `not` precedes the group.
            _ => {}
        }
        if i == 0 {
            start = 0;
        }
    }
    if start >= or_idx {
        return None;
    }
    // Check that the token immediately after the comparison `ns.field` (at `or_idx + 8`)
    // is either end-of-tag or `)` so `or` isn't tightly bound to a trailing `and`.
    let after_cmp = or_idx + 8;
    if let Some(nxt) = etoks.get(after_cmp) {
        if !is_punct(source, nxt, ")") {
            return None;
        }
    }
    // Verify `<G>` references no forbidden per-iteration variables (`loop`,
    // `messages`, loop var, local `set` vars, or prescan `ns`).
    for j in start..or_idx {
        if etoks[j].kind == ExprKind::Ident && (j == start || !is_punct(source, &etoks[j - 1], "."))
        {
            let id = tok_text(source, &etoks[j]);
            if forbidden_idents.contains(id) {
                return None;
            }
        }
    }
    let span_start = etoks[start].span.start;
    let span_end = etoks[or_idx - 1].span.end;
    Some(source[span_start..span_end].trim().to_owned())
}

impl IncrementalPlan {
    pub(super) fn analyze(source: &str) -> Option<Self> {
        if source.contains("__ember_") {
            return None;
        }
        let toks = lex_jinja(source)?;

        const FORBIDDEN_KEYWORDS: &[&str] = &[
            "include",
            "extends",
            "import",
            "from",
            "block",
            "raw",
            "call",
            "filter",
            "do",
            "autoescape",
        ];

        // Walk the token stream once to check balanced blocks, collect macros,
        // and locate top-level `for` loops.
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum BlockKind {
            For(usize),
            If,
            Macro(usize),
            With,
            SetBlock,
        }

        let mut stack: Vec<BlockKind> = Vec::new();
        let mut macros: Vec<MacroDef> = Vec::new();
        let mut top_fors: Vec<TopFor> = Vec::new();

        for (idx, tok) in toks.iter().enumerate() {
            let JinjaTok::Tag {
                span,
                body_span,
                keyword,
                ..
            } = tok
            else {
                continue;
            };
            if FORBIDDEN_KEYWORDS.contains(&keyword.as_str()) {
                return None;
            }
            match keyword.as_str() {
                "for" => {
                    stack.push(BlockKind::For(idx));
                }
                "endfor" => {
                    let Some(BlockKind::For(open_idx)) = stack.pop() else {
                        return None;
                    };
                    if stack.is_empty() {
                        let JinjaTok::Tag {
                            body_span: open_body,
                            ..
                        } = &toks[open_idx]
                        else {
                            return None;
                        };
                        let (var_name, iter_kind) = parse_for_header(source, open_body.clone())?;
                        top_fors.push(TopFor {
                            open_tok_idx: open_idx,
                            close_tok_idx: idx,
                            var_name,
                            iter_kind,
                        });
                    }
                }
                "if" => stack.push(BlockKind::If),
                "endif" => {
                    if !matches!(stack.pop(), Some(BlockKind::If)) {
                        return None;
                    }
                }
                "macro" => stack.push(BlockKind::Macro(idx)),
                "endmacro" => {
                    let Some(BlockKind::Macro(open_idx)) = stack.pop() else {
                        return None;
                    };
                    let JinjaTok::Tag {
                        span: open_span,
                        body_span: open_body,
                        ..
                    } = &toks[open_idx]
                    else {
                        return None;
                    };
                    let (name, params) = parse_macro_header(source, open_body.clone())?;
                    macros.push(MacroDef {
                        name,
                        params,
                        open_tok_idx: open_idx,
                        close_tok_idx: idx,
                        span: open_span.start..span.end,
                    });
                }
                "with" => stack.push(BlockKind::With),
                "endwith" => {
                    if !matches!(stack.pop(), Some(BlockKind::With)) {
                        return None;
                    }
                }
                "set" => {
                    if is_set_block_form(source, body_span.clone()) {
                        stack.push(BlockKind::SetBlock);
                    }
                }
                "endset" => {
                    if !matches!(stack.pop(), Some(BlockKind::SetBlock)) {
                        return None;
                    }
                }
                _ => {}
            }
        }
        if !stack.is_empty() {
            return None;
        }

        // Must have a unique last top-level `for <var> in <seq_var>` loop,
        // preceded by at most one top-level pre-scan `for` loop.
        if top_fors.is_empty() || top_fors.len() > 2 {
            return None;
        }
        let main_for = top_fors.last()?.clone();
        let ForIterKind::Seq(seq_var) = main_for.iter_kind.clone() else {
            return None;
        };

        // Reject duplicate macro names or macros defined after `main_for`.
        let mut macro_names = HashSet::new();
        let mut macro_tok_ranges = Vec::with_capacity(macros.len());
        for m in &macros {
            if m.open_tok_idx >= main_for.open_tok_idx || !macro_names.insert(m.name.clone()) {
                return None;
            }
            macro_tok_ranges.push(m.open_tok_idx..=m.close_tok_idx);
        }
        if macro_names.contains(&seq_var) {
            return None;
        }
        let macro_excl_ranges: Vec<Range<usize>> = macros
            .iter()
            .map(|m| m.open_tok_idx..(m.close_tok_idx + 1))
            .collect();

        // Reject if any macro name is tested with `is defined`/`is undefined`.
        for tok in &toks {
            let Some(espan) = token_expr_spans(tok) else {
                continue;
            };
            let etoks = lex_expr(&source[espan.clone()], espan.start);
            for i in 0..etoks.len().saturating_sub(2) {
                if etoks[i].kind == ExprKind::Ident
                    && macro_names.contains(tok_text(source, &etoks[i]))
                    && is_ident(source, &etoks[i + 1], "is")
                    && (is_ident(source, &etoks[i + 2], "defined")
                        || is_ident(source, &etoks[i + 2], "undefined"))
                {
                    return None;
                }
            }
        }

        // Analyze optional pre-scan loop.
        let (prescan_start_tok_idx, prescan_kind, prescan_source) = if top_fors.len() == 2 {
            let (start_idx, kind, src) = analyze_prescan(
                source,
                &toks,
                &top_fors[0],
                main_for.open_tok_idx,
                &macros,
                &seq_var,
            )?;
            (start_idx, Some(kind), Some(src))
        } else {
            (main_for.open_tok_idx, None, None)
        };

        // Preamble before `prescan_start_tok_idx` may only inspect `messages` as
        // boolean, `messages[0]`, or (for an aliased `seq_var`) `set <seq_var> = messages` /
        // `messages[1:]`.
        if !preamble_messages_only_index0_or_bool(
            source,
            &toks,
            0..prescan_start_tok_idx,
            &macro_excl_ranges,
            &seq_var,
        ) {
            return None;
        }

        // When `seq_var != "messages"`, reject any assignment to `seq_var`
        // inside macros or after `prescan_start_tok_idx`.
        if seq_var != "messages" {
            for (idx, tok) in toks.iter().enumerate() {
                if idx < prescan_start_tok_idx
                    && !macro_excl_ranges.iter().any(|r| r.contains(&idx))
                {
                    continue;
                }
                if let JinjaTok::Tag {
                    keyword, body_span, ..
                } = tok
                {
                    if keyword == "set"
                        && parse_set_var_name(source, body_span.clone()).as_deref()
                            == Some(seq_var.as_str())
                    {
                        return None;
                    }
                }
            }
        }

        // Epilogue (after `main_for`) must not read `messages`, `seq_var`, or `loop`.
        for tok in &toks[(main_for.close_tok_idx + 1)..] {
            let Some(espan) = token_expr_spans(tok) else {
                continue;
            };
            let etoks = lex_expr(&source[espan.clone()], espan.start);
            if etoks.iter().enumerate().any(|(i, _)| {
                is_bare_ident(source, &etoks, i, "messages")
                    || is_bare_ident(source, &etoks, i, &seq_var)
                    || is_bare_ident(source, &etoks, i, "loop")
            }) {
                return None;
            }
        }

        // Collect outer preamble `namespace`s and scalar `set` vars (excluding
        // macro bodies and `for` bodies).
        let mut outer_namespaces: Vec<String> = Vec::new();
        let mut preamble_set_vars: HashSet<String> = HashSet::new();
        let mut for_depth = 0usize;
        let in_macro = |idx: usize| macro_tok_ranges.iter().any(|r| r.contains(&idx));
        for (idx, tok) in toks.iter().enumerate().take(prescan_start_tok_idx) {
            if in_macro(idx) {
                continue;
            }
            if let JinjaTok::Tag {
                keyword, body_span, ..
            } = tok
            {
                match keyword.as_str() {
                    "for" => for_depth += 1,
                    "endfor" => for_depth = for_depth.saturating_sub(1),
                    "set" if for_depth == 0 => {
                        if let Some((ns, _)) = parse_set_namespace(source, body_span.clone()) {
                            if !outer_namespaces.contains(&ns) {
                                outer_namespaces.push(ns);
                            }
                        } else if let Some(var) = parse_set_var_name(source, body_span.clone()) {
                            preamble_set_vars.insert(var);
                        }
                    }
                    _ => {}
                }
            }
        }
        if outer_namespaces.contains(&seq_var) {
            return None;
        }

        // Collect all identifiers referenced inside `main_for`, `epilogue`, and
        // any macro called from them, so we capture only needed preamble vars.
        let mut suffix_idents: HashSet<String> = HashSet::new();
        let called_in_suffix = collect_called_macros(
            source,
            &toks,
            (main_for.open_tok_idx + 1)..toks.len(),
            &macros,
        );
        let mut collect_idents = |r: Range<usize>| {
            for tok in &toks[r] {
                let Some(espan) = token_expr_spans(tok) else {
                    continue;
                };
                let etoks = lex_expr(&source[espan.clone()], espan.start);
                for (i, t) in etoks.iter().enumerate() {
                    if t.kind == ExprKind::Ident
                        && (i == 0 || !is_punct(source, &etoks[i - 1], "."))
                    {
                        suffix_idents.insert(tok_text(source, t).to_owned());
                    }
                }
            }
        };
        collect_idents((main_for.open_tok_idx + 1)..toks.len());
        for m in &macros {
            if called_in_suffix.contains(&m.name) {
                collect_idents((m.open_tok_idx + 1)..m.close_tok_idx);
            }
        }

        let mut needed_preamble_vars: Vec<String> = preamble_set_vars
            .into_iter()
            .filter(|v| {
                suffix_idents.contains(v)
                    && v != &seq_var
                    && !outer_namespaces.contains(v)
                    && !macro_names.contains(v)
                    && prescan_kind.as_ref().is_none_or(|p| {
                        let pns = match p {
                            PrescanKind::ForwardOverwrite { ns_name, .. }
                            | PrescanKind::ForwardIndexOverwrite { ns_name, .. }
                            | PrescanKind::ReverseFirstMatch { ns_name, .. } => ns_name.as_str(),
                        };
                        v.as_str() != pns
                    })
            })
            .collect();
        needed_preamble_vars.sort();

        // Reject epilogue reassignment of any exported preamble variable.
        for tok in &toks[(main_for.close_tok_idx + 1)..] {
            if let JinjaTok::Tag {
                keyword, body_span, ..
            } = tok
            {
                if keyword == "set" {
                    if let Some(var) = parse_set_var_name(source, body_span.clone()) {
                        if needed_preamble_vars.contains(&var) {
                            return None;
                        }
                    }
                }
            }
        }

        // Check whether any outer namespace is shadowed (reassigned) in prescan/main,
        // or has a field mutated inside `main_for` (requiring per-iteration snapshots).
        let mut outer_ns_mutated_in_main = false;
        for tok in &toks[prescan_start_tok_idx..main_for.close_tok_idx] {
            if let JinjaTok::Tag {
                keyword, body_span, ..
            } = tok
            {
                if keyword == "set" {
                    if let Some(var) = parse_set_var_name(source, body_span.clone()) {
                        if outer_namespaces.contains(&var) {
                            return None;
                        }
                    }
                }
            }
        }
        if !outer_namespaces.is_empty() {
            for tok in &toks[(main_for.open_tok_idx + 1)..main_for.close_tok_idx] {
                if let JinjaTok::Tag {
                    keyword, body_span, ..
                } = tok
                {
                    if keyword == "set" {
                        if let Some((tns, _, _)) = parse_set_ns_field(source, body_span.clone()) {
                            if outer_namespaces.contains(&tns) {
                                outer_ns_mutated_in_main = true;
                                break;
                            }
                        }
                    }
                }
            }
        }

        // Rewrite outer `loop.*` properties in the main loop body.
        let JinjaTok::Tag {
            span: main_open_span,
            body_span: main_open_body,
            trim_left: main_open_tl,
            trim_right: main_open_tr,
            ..
        } = &toks[main_for.open_tok_idx]
        else {
            return None;
        };
        let JinjaTok::Tag {
            span: main_close_span,
            trim_left: main_close_tl,
            trim_right: main_close_tr,
            ..
        } = &toks[main_for.close_tok_idx]
        else {
            return None;
        };

        let (rewritten_body, uses_one_step) = rewrite_main_loop_body(
            source,
            &toks,
            main_open_span.end,
            main_close_span.start,
            (main_for.open_tok_idx + 1)..main_for.close_tok_idx,
            &seq_var,
        )?;

        // Verify `<seq_var>` / `messages` accesses in the main loop and determine lookahead.
        let lookahead = analyze_main_loop_messages(
            source,
            &toks,
            &main_for,
            &macros,
            uses_one_step,
            &seq_var,
            &outer_namespaces,
        )?;

        // Collect local vars assigned inside `main_for` so a guard expression
        // never references any per-iteration local.
        let mut forbidden_in_guard: HashSet<String> = HashSet::from([
            "messages".to_owned(),
            seq_var.clone(),
            "loop".to_owned(),
            main_for.var_name.clone(),
        ]);
        for tok in &toks[(main_for.open_tok_idx + 1)..main_for.close_tok_idx] {
            if let JinjaTok::Tag {
                keyword, body_span, ..
            } = tok
            {
                if keyword == "set" {
                    if let Some(v) = parse_set_var_name(source, body_span.clone()) {
                        forbidden_in_guard.insert(v);
                    }
                }
            }
        }
        for ns in &outer_namespaces {
            forbidden_in_guard.insert(ns.clone());
        }

        let (prescan, guard_source) = match prescan_kind {
            Some(kind) => {
                let pns = match &kind {
                    PrescanKind::ForwardOverwrite { ns_name, .. }
                    | PrescanKind::ForwardIndexOverwrite { ns_name, .. }
                    | PrescanKind::ReverseFirstMatch { ns_name, .. } => ns_name.clone(),
                };
                forbidden_in_guard.insert(pns);
                let (usage, gsrc) =
                    analyze_prescan_usage(source, &toks, &main_for, &kind, &forbidden_in_guard);
                (Some(PrescanSpec { kind, usage }), gsrc)
            }
            None => (None, None),
        };

        // 1. Construct `tracked_source` by preserving exact left/right trim
        //    markers on the main `for` open and `endfor` close tags.
        let mut tracked_source = String::with_capacity(source.len() + 128);
        tracked_source.push_str(&source[..main_open_span.start]);
        tracked_source.push_str(if *main_open_tl { "{%-" } else { "{%" });
        tracked_source.push_str(&source[main_open_body.clone()]);
        tracked_source.push_str("%}{% set __ember_m = __ember_mark(loop.index0) ");
        tracked_source.push_str(if *main_open_tr { "-%}" } else { "%}" });
        tracked_source.push_str(&source[main_open_span.end..main_close_span.start]);
        tracked_source.push_str(if *main_close_tl {
            "{%- endfor %}"
        } else {
            "{% endfor %}"
        });
        tracked_source.push_str("{% set __ember_m = __ember_mark(");
        tracked_source.push_str(&seq_var);
        tracked_source.push_str("|length) ");
        tracked_source.push_str(if *main_close_tr { "-%}" } else { "%}" });
        tracked_source.push_str(&source[main_close_span.end..]);

        // 2. Construct `resume_source` strictly from macro slices + rewritten
        //    main loop + verbatim epilogue.
        let mut resume_source = String::with_capacity(source.len() + 128);
        for m in &macros {
            if called_in_suffix.contains(&m.name) {
                push_trimmed_macro(&mut resume_source, source, m);
            }
        }
        resume_source.push_str("{%- for ");
        resume_source.push_str(&main_for.var_name);
        resume_source.push_str(
            " in __ember_suffix_msgs %}{% set __ember_m = __ember_mark(__ember_cut + loop.index0) ",
        );
        resume_source.push_str(if *main_open_tr { "-%}" } else { "%}" });
        resume_source.push_str(&rewritten_body);
        resume_source.push_str(if *main_close_tl {
            "{%- endfor %}"
        } else {
            "{% endfor %}"
        });
        resume_source.push_str("{% set __ember_m = __ember_mark(");
        resume_source.push_str(&seq_var);
        resume_source.push_str("|length) ");
        resume_source.push_str(if *main_close_tr { "-%}" } else { "%}" });
        resume_source.push_str(&source[main_close_span.end..]);

        Some(Self {
            tracked_source,
            resume_source,
            prescan_source,
            guard_source,
            seq_var,
            lookahead,
            prescan,
            outer_namespaces,
            outer_ns_mutated_in_main,
            needed_preamble_vars,
            #[cfg(test)]
            resume_hits: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    #[cfg(test)]
    pub(super) fn resume_hits(&self) -> usize {
        self.resume_hits.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(super) fn has_short_circuit_guard(&self) -> bool {
        self.guard_source.is_some()
    }

    pub(super) fn install(&self, env: &mut Environment<'static>) -> bool {
        env.add_function(MARK_FN_NAME, ember_mark);
        if env
            .add_template_owned(TRACKED_TEMPLATE_NAME, self.tracked_source.clone())
            .is_err()
        {
            return false;
        }
        if env
            .add_template_owned(RESUME_TEMPLATE_NAME, self.resume_source.clone())
            .is_err()
        {
            return false;
        }
        if let Some(src) = &self.prescan_source {
            if env
                .add_template_owned(PRESCAN_TEMPLATE_NAME, src.clone())
                .is_err()
            {
                return false;
            }
        }
        if let Some(src) = &self.guard_source {
            if env
                .add_template_owned(GUARD_TEMPLATE_NAME, src.clone())
                .is_err()
            {
                return false;
            }
        }
        true
    }

    /// Execute the tracked full render on a cold/non-incremental turn. Returns
    /// `Ok((rendered, Option<IncrementalCacheData>))` on success, or `Err(())`
    /// if the caller should fall back to executing the unmodified `"chat"`
    /// template (ensuring exact error messages and exact `RENDER_FUEL` parity).
    pub(super) fn render_tracked(
        &self,
        env: &Environment<'static>,
        context: Value,
        msg_count: usize,
        est_cap: usize,
    ) -> std::result::Result<(String, Option<IncrementalCacheData>), ()> {
        let template = env.get_template(TRACKED_TEMPLATE_NAME).map_err(|_| ())?;
        let written = Rc::new(Cell::new(0usize));
        let mut output = LimitedOutput::with_capacity_and_counter(
            est_cap,
            MAX_RENDER_OUTPUT_BYTES,
            Rc::clone(&written),
        );
        let guard = TrackerGuard::start(
            written,
            msg_count + 1,
            &self.outer_namespaces,
            None,
            self.outer_ns_mutated_in_main,
        );
        let captured = template.render_captured_to(context, &mut output);
        let tracked = guard.finish();
        if output.exceeded {
            return Err(());
        }
        let captured = captured.map_err(|_| ())?;
        let rendered = String::from_utf8(output.bytes).map_err(|_| ())?;

        let inc = self.build_cache_data(msg_count, tracked, captured.state());
        Ok((rendered, inc))
    }

    fn build_cache_data(
        &self,
        msg_count: usize,
        tracked: TrackerResult,
        state: &State,
    ) -> Option<IncrementalCacheData> {
        let (seq_offset, loop_len) = if self.seq_var == "messages" {
            (0u8, msg_count)
        } else {
            let seq_val = state.lookup(&self.seq_var)?;
            let len = seq_val.len()?;
            if len == msg_count {
                (0u8, len)
            } else if msg_count >= 1 && len == msg_count - 1 {
                (1u8, len)
            } else {
                return None;
            }
        };
        if tracked.outer_ns_mutated || tracked.offsets.len() != loop_len + 1 {
            return None;
        }
        let outer_ns = if self.outer_namespaces.is_empty() {
            OuterNsCache::Constant(Arc::from([]))
        } else if self.outer_ns_mutated_in_main {
            let rows = tracked.per_iter_outer_ns?;
            if rows.len() != loop_len + 1 {
                return None;
            }
            OuterNsCache::PerIter(rows.into_boxed_slice())
        } else {
            OuterNsCache::Constant(tracked.outer_ns_snapshots?)
        };

        let mut exports = Vec::with_capacity(self.needed_preamble_vars.len());
        for name in &self.needed_preamble_vars {
            let val = state.lookup(name)?;
            if !is_immutable_scalar(&val) {
                return None;
            }
            exports.push((name.clone().into_boxed_str(), val));
        }

        let prescan = match &self.prescan {
            Some(spec) => {
                let ns_val = state.lookup(spec.ns_name())?;
                let fields = snapshot_namespace(&ns_val)?;
                let idx_val = fields
                    .iter()
                    .find(|(k, _)| k == spec.field_name())
                    .and_then(|(_, v)| v.as_i64())?;
                if let PrescanKind::ReverseFirstMatch { flag_name, .. } = &spec.kind {
                    // If `flag` remained true, the post-prescan guard did not
                    // fire; be conservative and avoid assuming flag == false.
                    let flag_is_false = fields
                        .iter()
                        .find(|(k, _)| k == flag_name)
                        .is_some_and(|(_, v)| v.kind() == ValueKind::Bool && !v.is_true());
                    if !flag_is_false {
                        return None;
                    }
                }
                let boxed_fields: Arc<[(Box<str>, Value)]> = fields
                    .into_iter()
                    .map(|(k, v)| (k.into_boxed_str(), v))
                    .collect();
                Some(PrescanSnapshot {
                    index_value: idx_val,
                    fields: boxed_fields,
                })
            }
            None => None,
        };

        Some(IncrementalCacheData {
            seq_offset,
            iter_offsets: tracked.offsets.into_boxed_slice(),
            iter_fuel: tracked.fuels.into_boxed_slice(),
            exports: Arc::from(exports),
            outer_ns,
            prescan,
        })
    }

    /// Attempt an O(suffix) incremental continuation from `parent_rendered` and
    /// `parent_data`. Returns `Some((rendered, new_data))` when every soundness
    /// and resource check passes, or `None` to fall back cleanly to full render.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_resume(
        &self,
        env: &Environment<'static>,
        parent_rendered: &str,
        parent_data: &IncrementalCacheData,
        prefix_len: usize,
        msgs_arc: &Arc<[Arc<CachedMsg>]>,
        suffix_messages: &[Message],
        tools: Option<Value>,
        opts: &RenderOptions,
        family: Option<ChatFamily>,
    ) -> Option<(String, Option<IncrementalCacheData>, usize)> {
        let total_len = msgs_arc.len();
        let seq_offset = usize::from(parent_data.seq_offset);
        if prefix_len == 0 || prefix_len < seq_offset || total_len <= prefix_len {
            return None;
        }
        let prefix_loop_len = prefix_len - seq_offset;
        let total_loop_len = total_len - seq_offset;
        if parent_data.iter_offsets.len() != prefix_loop_len + 1
            || parent_data.iter_fuel.len() != prefix_loop_len + 1
        {
            return None;
        }

        let messages_val =
            Value::from_object(super::render_cache::MessagesSeqObj(Arc::clone(msgs_arc)));

        // Step 1: O(suffix) pre-scan update, if this template has a pre-scan loop.
        let (updated_prescan, prescan_fuel) = match &self.prescan {
            Some(spec) => {
                let parent_snap = parent_data.prescan.as_ref()?;
                self.run_prescan_suffix(
                    env,
                    spec,
                    parent_snap,
                    parent_data,
                    seq_offset,
                    prefix_loop_len,
                    total_loop_len,
                    msgs_arc,
                    &messages_val,
                    tools.clone(),
                    opts,
                    family,
                )?
            }
            None => (None, 0u64),
        };

        // Step 2: Determine exact safe cut point `cut` in `0..=prefix_loop_len`.
        let mut cut = match &self.lookahead {
            Lookahead::None => prefix_loop_len,
            Lookahead::OneStep => prefix_loop_len.saturating_sub(1),
            Lookahead::TrailingRoleRun {
                role,
                also_one_step,
            } => {
                let mut c = if *also_one_step {
                    prefix_loop_len.saturating_sub(1)
                } else {
                    prefix_loop_len
                };
                if prefix_loop_len > 0
                    && msgs_arc[seq_offset + prefix_loop_len - 1].message.role == *role
                    && msgs_arc[seq_offset + prefix_loop_len].message.role == *role
                {
                    let mut start = prefix_loop_len - 1;
                    while start > 0 && msgs_arc[seq_offset + start - 1].message.role == *role {
                        start -= 1;
                    }
                    c = c.min(start);
                }
                c
            }
            Lookahead::StopOnNotRole {
                role,
                also_one_step,
                ..
            } => {
                let mut last_non_role = None;
                for m in (0..prefix_loop_len).rev() {
                    if msgs_arc[seq_offset + m].message.role != *role {
                        last_non_role = Some(m);
                        break;
                    }
                }
                let mut c = last_non_role.unwrap_or(0);
                if *also_one_step {
                    c = c.min(prefix_loop_len.saturating_sub(1));
                }
                c
            }
        };

        // If the pre-scan index changed, check whether the short-circuit guard
        // renders it dead; otherwise back up `cut` to `old_idx + 1` (or fall
        // back for general pre-scan usage).
        if let (Some(spec), Some(parent_snap), Some(new_snap)) =
            (&self.prescan, &parent_data.prescan, &updated_prescan)
        {
            if new_snap.index_value != parent_snap.index_value {
                match &spec.usage {
                    PrescanUsage::General => return None,
                    PrescanUsage::GreaterThanIndex {
                        has_short_circuit_guard,
                    } => {
                        let dead = *has_short_circuit_guard
                            && self.eval_short_circuit_guard(
                                env,
                                parent_data,
                                &messages_val,
                                tools.clone(),
                                opts,
                                family,
                            );
                        if !dead {
                            let old_idx = parent_snap.index_value;
                            let affected_start = if old_idx < 0 {
                                0usize
                            } else {
                                usize::try_from(old_idx)
                                    .ok()
                                    .and_then(|v| v.checked_add(1))
                                    .unwrap_or(0)
                            };
                            cut = cut.min(affected_start);
                        }
                    }
                }
            }
        }

        let prefix_end_byte = parent_data.iter_offsets[cut];
        if prefix_end_byte > parent_rendered.len()
            || !parent_rendered.is_char_boundary(prefix_end_byte)
        {
            return None;
        }
        let prefix_fuel = parent_data.iter_fuel[cut];
        let remaining_bytes = MAX_RENDER_OUTPUT_BYTES.checked_sub(prefix_end_byte)?;
        let cut_outer_ns_shared = parent_data.outer_ns.at_iter_shared(cut)?;
        let cut_outer_ns = cut_outer_ns_shared.as_ref();

        // Step 3: Build overlay context with zero-copy suffix view and fresh
        // namespaces, then render ONLY `cut..total_loop_len` + epilogue.
        let mut extras: Vec<(Box<str>, Value)> =
            Vec::with_capacity(parent_data.exports.len() + self.outer_namespaces.len() + 5);
        for (k, v) in parent_data.exports.iter() {
            extras.push((k.clone(), v.clone()));
        }
        for (name, fields) in cut_outer_ns {
            extras.push((name.clone(), build_fresh_namespace(fields)?));
        }
        if let (Some(spec), Some(snap)) = (&self.prescan, &updated_prescan) {
            extras.push((spec.ns_name().into(), build_fresh_namespace(&snap.fields)?));
        }
        if self.seq_var != "messages" {
            extras.push((
                self.seq_var.as_str().into(),
                Value::from_object(MessagesSliceObj {
                    msgs: Arc::clone(msgs_arc),
                    start: seq_offset,
                }),
            ));
        }
        extras.push(("__ember_cut".into(), Value::from(cut as u64)));
        extras.push((
            "__ember_suffix_msgs".into(),
            Value::from_object(MessagesSliceObj {
                msgs: Arc::clone(msgs_arc),
                start: seq_offset + cut,
            }),
        ));

        let resume_ctx = Value::from_object(OverlayContextObj {
            messages: messages_val,
            tools,
            add_generation_prompt: opts.add_generation_prompt,
            enable_thinking: opts.enable_thinking,
            reasoning_effort: opts.reasoning_effort.as_deref().map(Value::from),
            preserve_thinking: opts.preserve_thinking,
            clear_thinking: (family == Some(ChatFamily::Glm53)).then_some(false),
            extras,
        });

        let resume_tmpl = env.get_template(RESUME_TEMPLATE_NAME).ok()?;
        let est_suffix_cap = suffix_messages
            .iter()
            .map(|m| {
                m.content
                    .len()
                    .saturating_add(m.reasoning.as_ref().map_or(0, String::len))
                    .saturating_add(128)
            })
            .sum::<usize>()
            .saturating_add(512)
            .min(remaining_bytes);

        let written = Rc::new(Cell::new(0usize));
        let mut output = LimitedOutput::with_capacity_and_counter(
            est_suffix_cap,
            remaining_bytes,
            Rc::clone(&written),
        );
        let suffix_count = total_loop_len - cut;
        let expected_const_ns =
            (!self.outer_ns_mutated_in_main).then(|| Arc::clone(cut_outer_ns_shared));
        let guard = TrackerGuard::start(
            written,
            suffix_count + 1,
            &self.outer_namespaces,
            expected_const_ns,
            self.outer_ns_mutated_in_main,
        );
        let captured = resume_tmpl.render_captured_to(resume_ctx, &mut output);
        let tracked = guard.finish();
        if output.exceeded {
            // Fall back to unmodified full render to surface the exact limit error.
            return None;
        }
        let captured = captured.ok()?;
        let suffix_fuel = captured
            .state()
            .fuel_levels()
            .map_or(0, |(consumed, _)| consumed);

        // Conservative fuel parity check: if the combined full render could
        // come anywhere near `RENDER_FUEL` (including stopped-flag iterations
        // skipped by `StopOnNotRole`), fall back to unmodified full render.
        let quadratic_margin = match &self.lookahead {
            Lookahead::StopOnNotRole { scan_loops, .. } => {
                let c = cut as u64;
                let n = total_loop_len as u64;
                let pairs = c
                    .saturating_mul(n)
                    .saturating_sub(c.saturating_mul(c.saturating_add(1)) / 2);
                (*scan_loops as u64)
                    .saturating_mul(pairs)
                    .saturating_mul(12)
            }
            _ => 0,
        };
        let safety_margin = (total_len as u64)
            .saturating_mul(64)
            .saturating_add(8192)
            .saturating_add(quadratic_margin);
        if prefix_fuel
            .saturating_add(prescan_fuel)
            .saturating_add(suffix_fuel)
            .saturating_add(safety_margin)
            >= RENDER_FUEL
        {
            return None;
        }

        let suffix_str = std::str::from_utf8(&output.bytes).ok()?;
        let mut rendered = String::with_capacity(prefix_end_byte + suffix_str.len());
        rendered.push_str(&parent_rendered[..prefix_end_byte]);
        rendered.push_str(suffix_str);

        let new_data = if !tracked.outer_ns_mutated && tracked.offsets.len() == suffix_count + 1 {
            let new_outer_ns = match &parent_data.outer_ns {
                OuterNsCache::Constant(snaps) => Some(OuterNsCache::Constant(Arc::clone(snaps))),
                OuterNsCache::PerIter(parent_rows) => {
                    tracked.per_iter_outer_ns.and_then(|suffix_rows| {
                        if suffix_rows.len() != suffix_count + 1 {
                            return None;
                        }
                        let mut combined = Vec::with_capacity(total_loop_len + 1);
                        combined.extend(parent_rows[..cut].iter().cloned());
                        combined.extend(suffix_rows);
                        Some(OuterNsCache::PerIter(combined.into_boxed_slice()))
                    })
                }
            };
            new_outer_ns.map(|outer_ns| {
                let mut new_offsets = Vec::with_capacity(total_loop_len + 1);
                new_offsets.extend_from_slice(&parent_data.iter_offsets[..cut]);
                for off in tracked.offsets {
                    new_offsets.push(prefix_end_byte + off);
                }
                let mut new_fuel = Vec::with_capacity(total_loop_len + 1);
                new_fuel.extend_from_slice(&parent_data.iter_fuel[..cut]);
                for f in tracked.fuels {
                    new_fuel.push(prefix_fuel.saturating_add(f));
                }
                IncrementalCacheData {
                    seq_offset: parent_data.seq_offset,
                    iter_offsets: new_offsets.into_boxed_slice(),
                    iter_fuel: new_fuel.into_boxed_slice(),
                    exports: Arc::clone(&parent_data.exports),
                    outer_ns,
                    prescan: updated_prescan,
                }
            })
        } else {
            None
        };

        #[cfg(test)]
        self.resume_hits
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        Some((rendered, new_data, prefix_end_byte))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prescan_suffix(
        &self,
        env: &Environment<'static>,
        spec: &PrescanSpec,
        parent_snap: &PrescanSnapshot,
        parent_data: &IncrementalCacheData,
        seq_offset: usize,
        prefix_loop_len: usize,
        total_loop_len: usize,
        msgs_arc: &Arc<[Arc<CachedMsg>]>,
        messages_val: &Value,
        tools: Option<Value>,
        opts: &RenderOptions,
        family: Option<ChatFamily>,
    ) -> Option<(Option<PrescanSnapshot>, u64)> {
        let tmpl = env.get_template(PRESCAN_TEMPLATE_NAME).ok()?;
        let start_outer_ns = parent_data.outer_ns.at_start()?;
        let mut extras: Vec<(Box<str>, Value)> =
            Vec::with_capacity(parent_data.exports.len() + self.outer_namespaces.len() + 6);
        for (k, v) in parent_data.exports.iter() {
            extras.push((k.clone(), v.clone()));
        }
        let mut fresh_outer: Vec<(Box<str>, Value)> = Vec::with_capacity(start_outer_ns.len());
        for (name, fields) in start_outer_ns {
            let v = build_fresh_namespace(fields)?;
            fresh_outer.push((name.clone(), v.clone()));
            extras.push((name.clone(), v));
        }
        if self.seq_var != "messages" {
            extras.push((
                self.seq_var.as_str().into(),
                Value::from_object(MessagesSliceObj {
                    msgs: Arc::clone(msgs_arc),
                    start: seq_offset,
                }),
            ));
        }

        let mut forward_ns_handle: Option<Value> = None;
        match &spec.kind {
            PrescanKind::ForwardOverwrite { ns_name, .. } => {
                let ns_val = build_fresh_namespace(&parent_snap.fields)?;
                forward_ns_handle = Some(ns_val.clone());
                extras.push((ns_name.as_str().into(), ns_val));
                extras.push((
                    "__ember_prefix_len".into(),
                    Value::from(prefix_loop_len as u64),
                ));
                extras.push((
                    "__ember_suffix_msgs".into(),
                    Value::from_object(MessagesSliceObj {
                        msgs: Arc::clone(msgs_arc),
                        start: seq_offset + prefix_loop_len,
                    }),
                ));
            }
            PrescanKind::ForwardIndexOverwrite { ns_name, .. } => {
                let ns_val = build_fresh_namespace(&parent_snap.fields)?;
                forward_ns_handle = Some(ns_val.clone());
                extras.push((ns_name.as_str().into(), ns_val));
                extras.push((
                    "__ember_prefix_len".into(),
                    Value::from(prefix_loop_len as u64),
                ));
                extras.push((
                    "__ember_suffix_len".into(),
                    Value::from((total_loop_len - prefix_loop_len) as u64),
                ));
            }
            PrescanKind::ReverseFirstMatch { .. } => {
                extras.push((
                    "__ember_rev_suffix_msgs".into(),
                    Value::from_object(MessagesRevSliceObj {
                        msgs: Arc::clone(msgs_arc),
                        start: seq_offset + prefix_loop_len,
                    }),
                ));
            }
        }

        let ctx = Value::from_object(OverlayContextObj {
            messages: messages_val.clone(),
            tools,
            add_generation_prompt: opts.add_generation_prompt,
            enable_thinking: opts.enable_thinking,
            reasoning_effort: opts.reasoning_effort.as_deref().map(Value::from),
            preserve_thinking: opts.preserve_thinking,
            clear_thinking: (family == Some(ChatFamily::Glm53)).then_some(false),
            extras,
        });

        let mut sink = LimitedOutput::with_capacity(0, 64);
        let captured = tmpl.render_captured_to(ctx, &mut sink).ok()?;
        if !sink.bytes.is_empty() {
            return None;
        }
        let fuel = captured
            .state()
            .fuel_levels()
            .map_or(0, |(consumed, _)| consumed);

        // Verify pre-scan did not mutate any outer preamble namespace (zero-alloc).
        for ((_, exp_fields), (_, live_val)) in start_outer_ns.iter().zip(fresh_outer.iter()) {
            if !namespace_matches(live_val, exp_fields) {
                return None;
            }
        }

        match &spec.kind {
            PrescanKind::ForwardOverwrite { field_name, .. }
            | PrescanKind::ForwardIndexOverwrite { field_name, .. } => {
                let ns_val = forward_ns_handle?;
                let fields = snapshot_namespace(&ns_val)?;
                let idx_val = fields
                    .iter()
                    .find(|(k, _)| k == field_name)
                    .and_then(|(_, v)| v.as_i64())?;
                let boxed: Arc<[(Box<str>, Value)]> = fields
                    .into_iter()
                    .map(|(k, v)| (k.into_boxed_str(), v))
                    .collect();
                Some((
                    Some(PrescanSnapshot {
                        index_value: idx_val,
                        fields: boxed,
                    }),
                    fuel,
                ))
            }
            PrescanKind::ReverseFirstMatch {
                ns_name,
                flag_name,
                field_name,
            } => {
                let ns_val = captured.state().lookup(ns_name)?;
                let fields = snapshot_namespace(&ns_val)?;
                let flag_val = fields
                    .iter()
                    .find(|(k, _)| k == flag_name)
                    .map(|(_, v)| v)?;
                if flag_val.kind() != ValueKind::Bool {
                    return None;
                }
                if !flag_val.is_true() {
                    // Found a new match in the suffix!
                    let idx_val = fields
                        .iter()
                        .find(|(k, _)| k == field_name)
                        .and_then(|(_, v)| v.as_i64())?;
                    let boxed: Arc<[(Box<str>, Value)]> = fields
                        .into_iter()
                        .map(|(k, v)| (k.into_boxed_str(), v))
                        .collect();
                    Some((
                        Some(PrescanSnapshot {
                            index_value: idx_val,
                            fields: boxed,
                        }),
                        fuel,
                    ))
                } else {
                    // No match in the suffix: carry over the cached prefix match.
                    Some((Some(parent_snap.clone()), fuel))
                }
            }
        }
    }

    fn eval_short_circuit_guard(
        &self,
        env: &Environment<'static>,
        parent_data: &IncrementalCacheData,
        messages_val: &Value,
        tools: Option<Value>,
        opts: &RenderOptions,
        family: Option<ChatFamily>,
    ) -> bool {
        let Ok(tmpl) = env.get_template(GUARD_TEMPLATE_NAME) else {
            return false;
        };
        let extras: Vec<(Box<str>, Value)> = parent_data
            .exports
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let ctx = Value::from_object(OverlayContextObj {
            messages: messages_val.clone(),
            tools,
            add_generation_prompt: opts.add_generation_prompt,
            enable_thinking: opts.enable_thinking,
            reasoning_effort: opts.reasoning_effort.as_deref().map(Value::from),
            preserve_thinking: opts.preserve_thinking,
            clear_thinking: (family == Some(ChatFamily::Glm53)).then_some(false),
            extras,
        });
        let mut sink = LimitedOutput::with_capacity(4, 16);
        tmpl.render_captured_to(ctx, &mut sink).is_ok() && sink.bytes.as_slice() == b"1"
    }
}

#[cfg(test)]
mod pr4_unit_tests {
    use super::*;
    use crate::chat::{Message, RenderOptions};
    use crate::chat_jinja::context::{
        build_msgs_arc_with_prefix_and_raw, build_render_context_for_msgs,
    };
    use crate::chat_jinja::JinjaChatTemplate;

    const OUTER_NS_MUTATING_TEMPLATE: &str = r#"{%- set ns = namespace(in_tool=false, label="std") -%}
{%- set header = "<bos>" -%}
{{ header }}
{%- for message in messages -%}
{%- if message.role == "tool" -%}
{%- set ns.in_tool = true -%}
<tool>{{ message.content }}</tool>
{%- else -%}
{%- if ns.in_tool -%}
{%- set ns.in_tool = false -%}
</tools>
{%- endif -%}
<{{ message.role }}>{{ message.content }}</{{ message.role }}>
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}<assistant>{%- endif -%}"#;

    fn mk_msg(role: &str, content: String) -> Message {
        Message {
            role: role.to_owned(),
            content,
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    #[test]
    fn namespace_matches_zero_alloc_parity_and_arc_outer_ns_sharing() {
        // 1. Direct parity check on `namespace_matches` across <=8, 9..=64, and >64 fields,
        //    plus mismatch cases (missing, extra, changed value, type mismatch, non-scalar).
        for n in [0usize, 1, 5, 16, 64, 72] {
            let mut fields_vec: Vec<(Box<str>, Value)> = (0..n)
                .map(|i| (format!("k_{i:03}").into_boxed_str(), Value::from(i as i64)))
                .collect();
            fields_vec.sort_by(|a, b| a.0.cmp(&b.0));
            let map: std::collections::BTreeMap<String, Value> = fields_vec
                .iter()
                .map(|(k, v)| (k.as_ref().to_owned(), v.clone()))
                .collect();
            let val = Value::from_object(map);
            assert!(namespace_matches(&val, &fields_vec), "exact match n={n}");

            if n > 0 {
                let mut mutated = fields_vec.clone();
                mutated[n / 2].1 = Value::from(999_999i64);
                assert!(!namespace_matches(&val, &mutated), "value mismatch n={n}");

                let mut typed = fields_vec.clone();
                typed[0].1 = Value::from(false);
                assert!(!namespace_matches(&val, &typed), "type mismatch n={n}");

                let shorter = &fields_vec[..n - 1];
                assert!(!namespace_matches(&val, shorter), "extra key n={n}");
            }
            let mut extra = fields_vec.clone();
            extra.push(("zzz_missing".into(), Value::from(1i64)));
            extra.sort_by(|a, b| a.0.cmp(&b.0));
            assert!(!namespace_matches(&val, &extra), "missing key n={n}");
        }
        // Non-scalar field must fail closed identically to `snapshot_namespace`.
        let mut non_scalar = std::collections::BTreeMap::new();
        non_scalar.insert("list".to_owned(), Value::from(vec![1i64, 2]));
        let ns_list = Value::from_object(non_scalar);
        assert!(snapshot_namespace(&ns_list).is_none());
        assert!(!namespace_matches(
            &ns_list,
            &[("list".into(), Value::from(1i64))]
        ));

        // 2. End-to-end 24-turn incremental render with mutated outer namespace:
        //    exact parity with full render + `Arc::ptr_eq` sharing of unchanged PerIter rows
        //    and `exports` across turns!
        let tmpl = JinjaChatTemplate::compile(OUTER_NS_MUTATING_TEMPLATE).unwrap();
        let plan = tmpl
            .incremental
            .as_ref()
            .expect("template must compile incremental plan");
        assert!(plan.outer_ns_mutated_in_main);

        let opts = RenderOptions::default();
        let mut msgs: Vec<Message> = vec![mk_msg("user", "Turn 0".to_owned())];
        let (mut msgs_arc, _) = build_msgs_arc_with_prefix_and_raw(&[], &msgs, None, &[]);
        let ctx0 = build_render_context_for_msgs(&msgs_arc, None, &opts, None);
        let (rendered0, data0_opt) = plan
            .render_tracked(&tmpl.env, ctx0, msgs.len(), 256)
            .unwrap();
        assert_eq!(rendered0, tmpl.render(&msgs, None, &opts).unwrap());
        let mut prev_rendered = rendered0;
        let mut prev_data = data0_opt.expect("cold tracked render must yield IncrementalCacheData");
        let initial_exports = Arc::clone(&prev_data.exports);

        for turn in 1..=24usize {
            let role_msg = if turn % 5 == 0 {
                mk_msg("tool", format!("tool output {turn}"))
            } else if turn % 2 == 1 {
                mk_msg("assistant", format!("reply {turn}"))
            } else {
                mk_msg("user", format!("user turn {turn}"))
            };
            msgs.push(role_msg);
            let suffix = &msgs[msgs.len() - 1..];
            let (next_arc, _) = build_msgs_arc_with_prefix_and_raw(&msgs_arc, suffix, None, &[]);
            msgs_arc = next_arc;
            let (resumed, next_data_opt, _) = plan
                .try_resume(
                    &tmpl.env,
                    &prev_rendered,
                    &prev_data,
                    msgs.len() - 1,
                    &msgs_arc,
                    suffix,
                    None,
                    &opts,
                    None,
                )
                .expect("incremental resume must succeed");
            assert_eq!(
                resumed,
                tmpl.render(&msgs, None, &opts).unwrap(),
                "turn {turn} parity"
            );
            let next_data = next_data_opt.expect("resume must return updated IncrementalCacheData");
            assert!(
                Arc::ptr_eq(&next_data.exports, &initial_exports),
                "exports Arc must be shared without cloning on turn {turn}"
            );
            // Prefix `PerIter` rows must be Arc-shared with parent (zero deep clones).
            if let (OuterNsCache::PerIter(old_rows), OuterNsCache::PerIter(new_rows)) =
                (&prev_data.outer_ns, &next_data.outer_ns)
            {
                assert!(
                    Arc::ptr_eq(&old_rows[0], &new_rows[0]),
                    "prefix PerIter row 0 must share Arc across turns"
                );
            } else {
                panic!("expected PerIter outer_ns cache");
            }
            prev_rendered = resumed;
            prev_data = next_data;
        }
        // Within the final 25-message PerIter table (26 rows), unchanged consecutive
        // iterations must also share their Arc<[OuterNsSnap]>!
        if let OuterNsCache::PerIter(rows) = &prev_data.outer_ns {
            let unique_ptrs: HashSet<usize> = rows
                .iter()
                .map(|r| Arc::as_ptr(r) as *const () as usize)
                .collect();
            assert!(
                unique_ptrs.len() < rows.len(),
                "unchanged iterations must share Arc<[OuterNsSnap]> (unique={} total={})",
                unique_ptrs.len(),
                rows.len()
            );
        }
    }

    #[test]
    #[ignore = "PR4 off-card CPU benchmark: 64-turn Jinja incremental resume with mutated outer_ns"]
    fn bench_jinja_incremental_outer_ns_64turn() {
        use std::time::Instant;

        let tmpl = JinjaChatTemplate::compile(OUTER_NS_MUTATING_TEMPLATE).unwrap();
        let plan = tmpl.incremental.as_ref().unwrap();
        let opts = RenderOptions::default();

        const TURNS: usize = 64;
        const ITERS: usize = 20;
        let payload = "audit_module_step ".repeat(24);
        let t0 = Instant::now();
        let mut total_bytes = 0usize;
        for _ in 0..ITERS {
            let mut msgs: Vec<Message> = vec![mk_msg("user", format!("Init: {payload}"))];
            let (mut msgs_arc, _) = build_msgs_arc_with_prefix_and_raw(&[], &msgs, None, &[]);
            let ctx0 = build_render_context_for_msgs(&msgs_arc, None, &opts, None);
            let (mut prev_rendered, data0) = plan
                .render_tracked(&tmpl.env, ctx0, msgs.len(), 512)
                .unwrap();
            let mut prev_data = data0.unwrap();
            for t in 1..=TURNS {
                let m = if t % 6 == 0 {
                    mk_msg("tool", format!("tool-{t}: {payload}"))
                } else if t % 2 == 1 {
                    mk_msg("assistant", format!("asst-{t}: {payload}"))
                } else {
                    mk_msg("user", format!("user-{t}: {payload}"))
                };
                msgs.push(m);
                let suffix = &msgs[msgs.len() - 1..];
                let (next_arc, _) =
                    build_msgs_arc_with_prefix_and_raw(&msgs_arc, suffix, None, &[]);
                msgs_arc = next_arc;
                let (next_r, next_d, _) = plan
                    .try_resume(
                        &tmpl.env,
                        &prev_rendered,
                        &prev_data,
                        msgs.len() - 1,
                        &msgs_arc,
                        suffix,
                        None,
                        &opts,
                        None,
                    )
                    .unwrap();
                total_bytes += next_r.len();
                prev_rendered = next_r;
                prev_data = next_d.unwrap();
            }
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / (ITERS * TURNS) as f64;
        eprintln!(
            "PR4_BENCH jinja_incremental_outer_ns_64turn us_per_turn={us:.2} total_bytes={total_bytes}"
        );
    }
}
