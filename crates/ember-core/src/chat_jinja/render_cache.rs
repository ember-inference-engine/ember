//! Bounded exact-render and message-prefix `Value` cache for [`super::JinjaChatTemplate`].
//!
//! Shipped Jinja templates (`qwen38.jinja`, `glm53.jinja`, `gemma4*.jinja`) are
//! pure functions of `(messages, tools, RenderOptions)`. Caching rendered
//! outputs keyed by exact structure (preserving JSON object key order and
//! signed-zero / int-vs-float distinction) turns exact repeat renders (e.g.,
//! TP4/TP8 sibling ranks, retries, repeated prompts) into O(N) equality checks,
//! while sharing immutable per-message [`CachedMsg`] nodes across turns lets
//! Turn N+1 continuations reuse `messages[..prefix_len]` (both the stored
//! `Message` keys and their warm `MessageObj` / `JsonMapObj` / `CachedJsonSeq`
//! `OnceLock` caches) via O(1) refcount clones without re-cloning history.

use std::collections::HashMap;
use std::fmt;
use std::hash::{BuildHasher, Hash, Hasher};
use std::sync::{Arc, Mutex};

use minijinja::value::{Enumerator, Object, ObjectRepr, Value};
use serde_json::Value as Json;

use crate::chat::{Message, RenderOptions, ToolCallMessage};

use super::context::match_encoded_slice;

/// Maximum distinct conversations kept resident per compiled template (covers
/// C512/C1024 concurrent coding-agent batching across mixed HTTP protocols).
pub(super) const RENDER_CACHE_CAPACITY: usize = 1024;
/// Protected-tier cap for the 2-tier scan-resistant SLRU (75% protected for
/// active multi-turn continuations and repeat hits; 25% probationary absorbs
/// cold Turn-0 bursts without evicting warm sessions).
pub(super) const RENDER_CACHE_PROTECTED_CAPACITY: usize = (RENDER_CACHE_CAPACITY * 3) / 4;
/// Maximum byte charge of any single cached conversation entry (aligned with
/// `MAX_RENDER_OUTPUT_BYTES = 8 MiB` so long-context sessions past 80k tokens
/// do not fall off the incremental render and raw-body cache cliff).
pub(super) const MAX_RENDER_ENTRY_BYTES: usize = 8 * 1024 * 1024;
/// Maximum total byte charge across all cached entries per template.
pub(super) const MAX_RENDER_CACHE_BYTES: usize = 256 * 1024 * 1024;
/// Stack-allocated candidate buffer width for lock-free verification (spills
/// lazily to a heap `Vec` only if more than 8 entries collide on one lookup).
pub(super) const INLINE_CAND_CAP: usize = 8;
/// Inline fingerprint buffer width (avoids heap allocation on lookup for
/// conversations up to 128 messages).
const INLINE_FP_CAP: usize = 128;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct RenderKeyOpts {
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<String>,
    preserve_thinking: Option<bool>,
}

impl RenderKeyOpts {
    pub(super) fn from_opts(opts: &RenderOptions) -> Self {
        Self {
            add_generation_prompt: opts.add_generation_prompt,
            enable_thinking: opts.enable_thinking,
            reasoning_effort: opts.reasoning_effort.clone(),
            preserve_thinking: opts.preserve_thinking,
        }
    }

    #[inline]
    pub(super) fn matches(&self, opts: &RenderOptions) -> bool {
        self.add_generation_prompt == opts.add_generation_prompt
            && self.enable_thinking == opts.enable_thinking
            && self.reasoning_effort.as_deref() == opts.reasoning_effort.as_deref()
            && self.preserve_thinking == opts.preserve_thinking
    }
}

/// One immutable cached message shared via `Arc` across turns of a growing
/// conversation so Turn N -> Turn N+1 never deep-clones prior `Message`s,
/// `serde_json::Value` arguments, or `MessageObj`/`JsonMapObj` trees.
///
/// `raw_tool_args` optionally records the exact raw JSON string of each
/// string-encoded `tool_calls[].function.arguments` from the originating HTTP
/// request so subsequent turns can prove prefix/exact agreement directly from
/// raw `serde_json::Value` without re-running `serde_json::from_str`.
pub(super) struct CachedMsg {
    pub(super) charge: usize,
    pub(super) message: Message,
    pub(super) raw_tool_args: Vec<Option<Box<str>>>,
    pub(super) value: Value,
}

impl CachedMsg {
    pub(super) fn with_raw_args(
        message: &Message,
        raw_tool_args: Vec<Option<Box<str>>>,
        value: Value,
    ) -> Arc<Self> {
        let raw_bytes: usize = raw_tool_args
            .iter()
            .map(|opt| {
                std::mem::size_of::<Option<Box<str>>>()
                    .saturating_add(opt.as_deref().map_or(0, str::len))
            })
            .sum();
        Arc::new(Self {
            charge: message_charge(message).saturating_add(raw_bytes),
            message: message.clone(),
            raw_tool_args,
            value,
        })
    }
}

/// Direct `minijinja::value::Object` sequence over `Arc<[Arc<CachedMsg>]>` so
/// `RenderContextObj.messages` shares the cached slice with zero `Vec<Value>`
/// duplication.
pub(super) struct MessagesSeqObj(pub(super) Arc<[Arc<CachedMsg>]>);

impl fmt::Debug for MessagesSeqObj {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list()
            .entries(self.0.iter().map(|m| &m.value))
            .finish()
    }
}

impl Object for MessagesSeqObj {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Seq
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        self.0.get(key.as_usize()?).map(|m| m.value.clone())
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Seq(self.0.len())
    }

    fn enumerator_len(self: &Arc<Self>) -> Option<usize> {
        Some(self.0.len())
    }

    fn is_true(self: &Arc<Self>) -> bool {
        !self.0.is_empty()
    }
}

/// Lossless JSON equality preserving object key insertion order and
/// distinguishing `u64`, `i64`, and IEEE-754 float bit patterns (`-0.0` vs
/// `0.0`, `1` vs `1.0`).
pub(super) fn same_json_strict(a: &Json, b: &Json) -> bool {
    match (a, b) {
        (Json::Null, Json::Null) => true,
        (Json::Bool(a), Json::Bool(b)) => a == b,
        (Json::Number(a), Json::Number(b)) => {
            if let (Some(u1), Some(u2)) = (a.as_u64(), b.as_u64()) {
                u1 == u2
            } else if let (Some(i1), Some(i2)) = (a.as_i64(), b.as_i64()) {
                i1 == i2
            } else if let (Some(f1), Some(f2)) = (a.as_f64(), b.as_f64()) {
                a.as_u64().is_none()
                    && b.as_u64().is_none()
                    && a.as_i64().is_none()
                    && b.as_i64().is_none()
                    && f1.to_bits() == f2.to_bits()
            } else {
                a == b
            }
        }
        (Json::String(a), Json::String(b)) => a == b,
        (Json::Array(a), Json::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| same_json_strict(x, y))
        }
        (Json::Object(a), Json::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|((ka, va), (kb, vb))| ka == kb && same_json_strict(va, vb))
        }
        _ => false,
    }
}

#[inline]
fn same_tool_call_strict(a: &ToolCallMessage, b: &ToolCallMessage) -> bool {
    a.id == b.id && a.name == b.name && same_json_strict(&a.arguments, &b.arguments)
}

#[inline]
fn same_message_strict(a: &Message, b: &Message) -> bool {
    a.role == b.role
        && a.content == b.content
        && a.reasoning == b.reasoning
        && a.tool_call_id == b.tool_call_id
        && a.tool_calls.len() == b.tool_calls.len()
        && a.tool_calls
            .iter()
            .zip(&b.tool_calls)
            .all(|(x, y)| same_tool_call_strict(x, y))
}

#[inline]
pub(super) fn mix(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x0100_0000_01b3)
}

/// Fast string fingerprint: hashes strings up to 64 bytes completely in 8-byte
/// words (~4 ns, zero short-string collisions) and samples length plus four
/// evenly spaced 8-byte windows for longer strings. Strictly a prefilter: every
/// cache hit and prefix reuse is verified byte-for-byte with
/// [`same_message_strict`].
#[inline]
pub(super) fn str_fingerprint(s: &str) -> u64 {
    let b = s.as_bytes();
    let len = b.len();
    let mut h = len as u64;
    if len == 0 {
        return h;
    }
    if len <= 64 {
        let mut chunks = b.chunks_exact(8);
        for chunk in &mut chunks {
            let w = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            h = mix(h, w);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut t = [0u8; 8];
            t[..rem.len()].copy_from_slice(rem);
            h = mix(h, u64::from_le_bytes(t));
        }
        return h;
    }
    let read_u64 = |off: usize| -> u64 {
        u64::from_le_bytes([
            b[off],
            b[off + 1],
            b[off + 2],
            b[off + 3],
            b[off + 4],
            b[off + 5],
            b[off + 6],
            b[off + 7],
        ])
    };
    let max_off = len - 8;
    h = mix(h, read_u64(0));
    h = mix(h, read_u64((len / 3).min(max_off)));
    h = mix(h, read_u64(((len * 2) / 3).min(max_off)));
    mix(h, read_u64(max_off))
}

#[inline]
fn json_shallow_fingerprint(value: &Json) -> u64 {
    match value {
        Json::Null => 0x01,
        Json::Bool(b) => 0x02 + u64::from(*b),
        Json::Number(n) => {
            if let Some(u) = n.as_u64() {
                mix(0x04, u)
            } else if let Some(i) = n.as_i64() {
                mix(0x05, i as u64)
            } else if let Some(f) = n.as_f64() {
                mix(0x06, f.to_bits())
            } else {
                0x07
            }
        }
        Json::String(s) => mix(0x08, str_fingerprint(s)),
        Json::Array(items) => {
            let mut h = mix(0x09, items.len() as u64);
            if let Some(first) = items.first() {
                h = mix(h, json_leaf_tag(first));
            }
            if items.len() > 1 {
                if let Some(last) = items.last() {
                    h = mix(h, json_leaf_tag(last));
                }
            }
            h
        }
        Json::Object(map) => {
            let mut h = mix(0x0a, map.len() as u64);
            if let Some((k, v)) = map.iter().next() {
                h = mix(mix(h, str_fingerprint(k)), json_leaf_tag(v));
            }
            if map.len() > 1 {
                if let Some((k, v)) = map.iter().next_back() {
                    h = mix(mix(h, str_fingerprint(k)), json_leaf_tag(v));
                }
            }
            h
        }
    }
}

#[inline]
fn json_leaf_tag(value: &Json) -> u64 {
    match value {
        Json::Null => 1,
        Json::Bool(b) => 2 + u64::from(*b),
        Json::Number(n) => n
            .as_u64()
            .or_else(|| n.as_i64().map(|i| i as u64))
            .or_else(|| n.as_f64().map(f64::to_bits))
            .unwrap_or(7),
        Json::String(s) => str_fingerprint(s),
        Json::Array(a) => mix(9, a.len() as u64),
        Json::Object(o) => mix(10, o.len() as u64),
    }
}

/// O(1) message fingerprint (prefilter only; exact equality always verified).
#[inline]
pub(super) fn msg_fingerprint(message: &Message) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h = mix(h, str_fingerprint(&message.role));
    h = mix(h, str_fingerprint(&message.content));
    if let Some(reasoning) = &message.reasoning {
        h = mix(mix(h, 0x11), str_fingerprint(reasoning));
    } else {
        h = mix(h, 0x10);
    }
    if let Some(id) = &message.tool_call_id {
        h = mix(mix(h, 0x21), str_fingerprint(id));
    } else {
        h = mix(h, 0x20);
    }
    let tc_len = message.tool_calls.len();
    h = mix(h, tc_len as u64);
    if let Some(first) = message.tool_calls.first() {
        h = mix(h, str_fingerprint(&first.name));
        if let Some(id) = &first.id {
            h = mix(h, str_fingerprint(id));
        }
        h = mix(h, json_shallow_fingerprint(&first.arguments));
    }
    if tc_len > 1 {
        if let Some(last) = message.tool_calls.last() {
            h = mix(h, str_fingerprint(&last.name));
            if let Some(id) = &last.id {
                h = mix(h, str_fingerprint(id));
            }
            h = mix(h, json_shallow_fingerprint(&last.arguments));
        }
    }
    h
}

fn json_charge(value: &Json, depth: usize) -> usize {
    if depth > 64 {
        return std::mem::size_of::<Json>();
    }
    let base = std::mem::size_of::<Json>();
    match value {
        Json::String(s) => base.saturating_add(s.len()),
        Json::Array(items) => items.iter().fold(base, |acc, item| {
            acc.saturating_add(json_charge(item, depth + 1))
        }),
        Json::Object(map) => map.iter().fold(base, |acc, (k, v)| {
            acc.saturating_add(std::mem::size_of::<String>())
                .saturating_add(k.len())
                .saturating_add(json_charge(v, depth + 1))
        }),
        _ => base,
    }
}

fn message_charge(m: &Message) -> usize {
    let mut bytes = std::mem::size_of::<CachedMsg>()
        .saturating_add(m.role.len())
        .saturating_add(m.content.len())
        .saturating_add(m.reasoning.as_ref().map_or(0, String::len))
        .saturating_add(m.tool_call_id.as_ref().map_or(0, String::len));
    for call in &m.tool_calls {
        bytes = bytes
            .saturating_add(std::mem::size_of::<ToolCallMessage>())
            .saturating_add(call.id.as_ref().map_or(0, String::len))
            .saturating_add(call.name.len())
            .saturating_add(json_charge(&call.arguments, 0));
    }
    bytes
}

pub(super) fn tools_match(tools: Option<&[Json]>, cached: Option<&[u8]>) -> bool {
    match (tools, cached) {
        (None, None) => true,
        (Some(live), Some(enc)) => match_encoded_slice(live, enc),
        _ => false,
    }
}

#[inline]
pub(super) fn same_tools_encoded(
    a_hash: u64,
    a: &Option<Arc<[u8]>>,
    b_hash: u64,
    b: &Option<Arc<[u8]>>,
) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(ea), Some(eb)) => {
            Arc::ptr_eq(ea, eb) || (a_hash == b_hash && ea.as_ref() == eb.as_ref())
        }
        _ => false,
    }
}

pub(super) struct RenderCacheEntry {
    pub(super) msgs_fp: u64,
    pub(super) msg_fps: Box<[u64]>,
    pub(super) msgs: Arc<[Arc<CachedMsg>]>,
    pub(super) tail_content_len: usize,
    pub(super) tail_content_fp: u64,
    pub(super) tools_hash: u64,
    pub(super) tools_encoded: Option<Arc<[u8]>>,
    pub(super) tools_value: Option<Value>,
    pub(super) opts: RenderKeyOpts,
    pub(super) rendered: Arc<String>,
    pub(super) incremental: Option<super::incremental::IncrementalCacheData>,
    pub(super) tokenized: Mutex<Option<(u64, super::raw_cache::ExactPlainTokenized)>>,
    charge: usize,
}

impl RenderCacheEntry {
    pub(super) fn attach_tokenized(&self, cache_id: u64, ids: Arc<Vec<u32>>, max_id: u32) {
        let mut guard = self.tokenized.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some((
            cache_id,
            super::raw_cache::ExactPlainTokenized { ids, max_id },
        ));
    }

    pub(super) fn tokenized(&self, cache_id: u64) -> Option<super::raw_cache::ExactPlainTokenized> {
        let guard = self.tokenized.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .filter(|(id, _)| *id == cache_id)
            .map(|(_, tok)| tok.clone())
    }
}

pub(super) enum RenderCacheLookup {
    Exact(Arc<RenderCacheEntry>),
    Miss {
        msgs_fp: u64,
        msg_fps: Box<[u64]>,
        prefix_entry: Option<Arc<RenderCacheEntry>>,
        prefix_len: usize,
        replace_parent: bool,
    },
}

impl RenderCacheLookup {
    pub(super) fn prefix_slice(
        entry: &Option<Arc<RenderCacheEntry>>,
        len: usize,
    ) -> &[Arc<CachedMsg>] {
        match entry {
            Some(e) if len > 0 => &e.msgs[..len],
            _ => &[],
        }
    }
}

const NONE_SLOT: u32 = u32::MAX;

/// Fast zero-`unsafe` SplitMix64 hasher for internal `RenderOutputCache` maps
/// keyed on pre-mixed fingerprints, lengths, and `Arc` pointer addresses.
#[derive(Default)]
struct FastU64Hasher(u64);

impl Hasher for FastU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut z = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            h = mix(h, w);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            h = mix(h, u64::from_le_bytes(tail));
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = mix(self.0, i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = mix(self.0, i as u64);
    }
}

#[derive(Clone, Copy, Default)]
struct FastU64BuildHasher;

impl BuildHasher for FastU64BuildHasher {
    type Hasher = FastU64Hasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastU64Hasher(0)
    }
}

type FastMap<K, V> = HashMap<K, V, FastU64BuildHasher>;

#[inline]
fn fast_map<K, V>() -> FastMap<K, V> {
    HashMap::with_hasher(FastU64BuildHasher)
}

/// Inline-1 slot list avoiding heap allocation for unique hash buckets.
enum SlotBucket {
    One(u32),
    Many(Vec<u32>),
}

impl SlotBucket {
    #[inline]
    fn push(&mut self, slot: u32) {
        match self {
            Self::One(existing) => {
                let first = *existing;
                *self = Self::Many(vec![first, slot]);
            }
            Self::Many(vec) => vec.push(slot),
        }
    }

    /// Remove `slot` from the bucket; returns `true` if the bucket is now empty.
    #[inline]
    fn remove(&mut self, slot: u32) -> bool {
        match self {
            Self::One(existing) => *existing == slot,
            Self::Many(vec) => {
                if let Some(pos) = vec.iter().position(|&s| s == slot) {
                    vec.swap_remove(pos);
                }
                match vec.len() {
                    0 => true,
                    1 => {
                        let only = vec[0];
                        *self = Self::One(only);
                        false
                    }
                    _ => false,
                }
            }
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::One(slot) => std::slice::from_ref(slot),
            Self::Many(vec) => vec.as_slice(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CacheTier {
    Probationary,
    Protected,
}

struct SlotList {
    head: u32,
    tail: u32,
    len: usize,
}

impl SlotList {
    const fn new() -> Self {
        Self {
            head: NONE_SLOT,
            tail: NONE_SLOT,
            len: 0,
        }
    }

    #[inline]
    fn push_front(&mut self, slots: &mut [Option<CacheSlot>], slot: u32) {
        let old_head = self.head;
        {
            let s = slots[slot as usize].as_mut().expect("push_front live slot");
            s.prev = NONE_SLOT;
            s.next = old_head;
        }
        if old_head != NONE_SLOT {
            slots[old_head as usize]
                .as_mut()
                .expect("old head live")
                .prev = slot;
        } else {
            self.tail = slot;
        }
        self.head = slot;
        self.len += 1;
    }

    #[inline]
    fn unlink(&mut self, slots: &mut [Option<CacheSlot>], slot: u32) {
        let (prev, next) = {
            let s = slots[slot as usize].as_mut().expect("unlink live slot");
            let links = (s.prev, s.next);
            s.prev = NONE_SLOT;
            s.next = NONE_SLOT;
            links
        };
        if prev != NONE_SLOT {
            slots[prev as usize].as_mut().expect("prev live").next = next;
        } else {
            self.head = next;
        }
        if next != NONE_SLOT {
            slots[next as usize].as_mut().expect("next live").prev = prev;
        } else {
            self.tail = prev;
        }
        self.len -= 1;
    }

    #[inline]
    fn pop_back(&mut self, slots: &mut [Option<CacheSlot>]) -> Option<u32> {
        let victim = self.tail;
        if victim == NONE_SLOT {
            return None;
        }
        self.unlink(slots, victim);
        Some(victim)
    }
}

struct CacheSlot {
    entry: Arc<RenderCacheEntry>,
    tier: CacheTier,
    prev: u32,
    next: u32,
    generation: u64,
    /// Intrusive per-`msg_fps[0]` doubly-linked list kept in strictly descending
    /// `generation` order so length-1 prefix fallback picks the most-recently-used
    /// non-exact candidate in O(1) without scanning all sessions sharing a system prompt.
    root_prev: u32,
    root_next: u32,
    len_pos: u32,
    tail_pos: u32,
}

struct RootList {
    head: u32,
    tail: u32,
    len: usize,
}

impl RootList {
    const fn new() -> Self {
        Self {
            head: NONE_SLOT,
            tail: NONE_SLOT,
            len: 0,
        }
    }

    #[inline]
    fn push_front(&mut self, slots: &mut [Option<CacheSlot>], slot: u32) {
        let old_head = self.head;
        {
            let s = slots[slot as usize]
                .as_mut()
                .expect("root push_front live slot");
            s.root_prev = NONE_SLOT;
            s.root_next = old_head;
        }
        if old_head != NONE_SLOT {
            slots[old_head as usize]
                .as_mut()
                .expect("root old head live")
                .root_prev = slot;
        } else {
            self.tail = slot;
        }
        self.head = slot;
        self.len += 1;
    }

    #[inline]
    fn unlink(&mut self, slots: &mut [Option<CacheSlot>], slot: u32) {
        let (prev, next) = {
            let s = slots[slot as usize]
                .as_mut()
                .expect("root unlink live slot");
            let links = (s.root_prev, s.root_next);
            s.root_prev = NONE_SLOT;
            s.root_next = NONE_SLOT;
            links
        };
        if prev != NONE_SLOT {
            slots[prev as usize]
                .as_mut()
                .expect("root prev live")
                .root_next = next;
        } else {
            self.head = next;
        }
        if next != NONE_SLOT {
            slots[next as usize]
                .as_mut()
                .expect("root next live")
                .root_prev = prev;
        } else {
            self.tail = prev;
        }
        self.len -= 1;
    }
}

fn root_insert(
    map: &mut FastMap<u64, RootList>,
    slots: &mut [Option<CacheSlot>],
    fp0: u64,
    slot: u32,
) {
    map.entry(fp0)
        .or_insert_with(RootList::new)
        .push_front(slots, slot);
}

fn root_move_to_front(
    map: &mut FastMap<u64, RootList>,
    slots: &mut [Option<CacheSlot>],
    fp0: u64,
    slot: u32,
) {
    if let Some(list) = map.get_mut(&fp0) {
        if list.head != slot {
            list.unlink(slots, slot);
            list.push_front(slots, slot);
        }
    } else {
        debug_assert!(false, "touched slot missing from by_root index");
        // Release self-heal: only re-link at MRU front if the slot is completely
        // detached from any other `by_root` chain (so another bucket's head/tail
        // pointers are never corrupted).
        let detached = slots[slot as usize]
            .as_ref()
            .is_some_and(|s| s.root_prev == NONE_SLOT && s.root_next == NONE_SLOT);
        if detached {
            root_insert(map, slots, fp0, slot);
        }
    }
}

fn root_remove(
    map: &mut FastMap<u64, RootList>,
    slots: &mut [Option<CacheSlot>],
    fp0: u64,
    slot: u32,
) -> bool {
    let Some(list) = map.get_mut(&fp0) else {
        return false;
    };
    list.unlink(slots, slot);
    if list.len == 0 {
        map.remove(&fp0);
    }
    true
}

fn bucket_insert<K: Eq + Hash>(map: &mut FastMap<K, SlotBucket>, key: K, slot: u32) {
    match map.entry(key) {
        std::collections::hash_map::Entry::Occupied(mut e) => e.get_mut().push(slot),
        std::collections::hash_map::Entry::Vacant(e) => {
            e.insert(SlotBucket::One(slot));
        }
    }
}

fn bucket_remove<K: Eq + Hash>(map: &mut FastMap<K, SlotBucket>, key: &K, slot: u32) {
    let remove_key = if let Some(bucket) = map.get_mut(key) {
        bucket.remove(slot)
    } else {
        false
    };
    if remove_key {
        map.remove(key);
    }
}

fn indexed_vec_insert<K: Eq + Hash>(
    map: &mut FastMap<K, Vec<u32>>,
    key: K,
    slot: u32,
) -> (u32, bool) {
    match map.entry(key) {
        std::collections::hash_map::Entry::Occupied(mut e) => {
            let v = e.get_mut();
            let pos = v.len() as u32;
            v.push(slot);
            (pos, false)
        }
        std::collections::hash_map::Entry::Vacant(e) => {
            e.insert(vec![slot]);
            (0, true)
        }
    }
}

/// Removes `slot` at `pos` from `map[key]`. Returns `None` if `key` is absent
/// or `slot` is not found in the bucket. When `pos` does not point directly to
/// `slot`, debug builds trip `debug_assert!` while release builds fall back to
/// a defensive linear scan and remove `slot` whenever it is present under a
/// different position in that bucket. Returns `Some(true)` if the bucket became
/// empty and was removed, or `Some(false)` otherwise.
fn indexed_vec_remove<K: Eq + Hash>(
    map: &mut FastMap<K, Vec<u32>>,
    key: &K,
    slot: u32,
    pos: u32,
    slots: &mut [Option<CacheSlot>],
    set_pos: impl Fn(&mut CacheSlot, u32),
) -> Option<bool> {
    let v = map.get_mut(key)?;
    let idx = if v.get(pos as usize).copied() == Some(slot) {
        pos as usize
    } else {
        debug_assert!(
            false,
            "indexed_vec_remove position mismatch for slot {slot} at pos {pos}"
        );
        v.iter().position(|&s| s == slot)?
    };
    let last = v.pop().expect("non-empty indexed vec");
    if idx < v.len() {
        v[idx] = last;
        if let Some(moved) = slots[last as usize].as_mut() {
            set_pos(moved, idx as u32);
        }
    }
    if v.is_empty() {
        map.remove(key);
        Some(true)
    } else {
        Some(false)
    }
}

pub(super) struct RenderOutputCache {
    slots: Vec<Option<CacheSlot>>,
    free_slots: Vec<u32>,
    protected: SlotList,
    probationary: SlotList,
    live_count: usize,
    total_bytes: usize,
    capacity: usize,
    protected_capacity: usize,
    max_bytes: usize,
    generation: u64,
    /// `Arc::as_ptr(&entry) as usize -> slot` for O(1) touch and parent replacement.
    by_ptr: FastMap<usize, u32>,
    /// `(msgs_fp, msgs.len()) -> slots` for O(1) exact lookup and store deduplication.
    by_exact: FastMap<(u64, usize), SlotBucket>,
    /// `(msg_fps[0], msg_fps[1]) -> slots` for O(1) prefix matching (`prefix_len >= 2`)
    /// even when all concurrent sessions share the same system prompt.
    by_pair: FastMap<(u64, u64), SlotBucket>,
    /// `msg_fps[0] -> RootList` (intrusive MRU/LRU list kept in strictly descending
    /// `generation` order via `root_prev`/`root_next`) for O(1) length-1 prefix lookup.
    by_root: FastMap<u64, RootList>,
    /// `(msgs.len(), tail_content_len, tail_content_fp) -> slots` (back-indexed via `tail_pos`)
    /// for O(1) `raw_cache::lookup_raw` exact and prefix probing.
    by_raw_tail: FastMap<(usize, usize, u64), Vec<u32>>,
    /// `msgs.len() -> slots` (back-indexed via `len_pos`) for multi-part array fallback
    /// in `raw_cache::lookup_raw`.
    by_len: FastMap<usize, Vec<u32>>,
    /// Distinct resident `msgs.len() > 0` values kept sorted descending so `lookup_raw`
    /// only probes message depths actually present in the cache.
    active_lens_desc: Vec<usize>,
}

impl RenderOutputCache {
    pub(super) fn new() -> Self {
        Self::with_limits(
            RENDER_CACHE_CAPACITY,
            RENDER_CACHE_PROTECTED_CAPACITY,
            MAX_RENDER_CACHE_BYTES,
        )
    }

    pub(super) fn with_limits(
        capacity: usize,
        protected_capacity: usize,
        max_bytes: usize,
    ) -> Self {
        Self {
            slots: Vec::new(),
            free_slots: Vec::new(),
            protected: SlotList::new(),
            probationary: SlotList::new(),
            live_count: 0,
            total_bytes: 0,
            capacity,
            protected_capacity: protected_capacity.min(capacity),
            max_bytes,
            generation: 0,
            by_ptr: fast_map(),
            by_exact: fast_map(),
            by_pair: fast_map(),
            by_root: fast_map(),
            by_raw_tail: fast_map(),
            by_len: fast_map(),
            active_lens_desc: Vec::new(),
        }
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.live_count
    }

    #[cfg(test)]
    pub(super) fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[cfg(test)]
    pub(super) fn protected_len(&self) -> usize {
        self.protected.len
    }

    #[cfg(test)]
    pub(super) fn probationary_len(&self) -> usize {
        self.probationary.len
    }

    #[inline]
    fn slot_ref(&self, slot: u32) -> &CacheSlot {
        self.slots[slot as usize]
            .as_ref()
            .expect("live RenderOutputCache slot")
    }

    #[inline]
    fn is_hot_head(&self, slot: u32) -> bool {
        if self.protected_capacity > 0 {
            self.protected.head == slot
        } else {
            self.probationary.head == slot
        }
    }

    #[inline]
    pub(super) fn slot_entry(&self, slot: u32) -> (&Arc<RenderCacheEntry>, u64, bool) {
        let s = self.slot_ref(slot);
        (&s.entry, s.generation, self.is_hot_head(slot))
    }

    #[inline]
    pub(super) fn slots_by_raw_tail(
        &self,
        msg_len: usize,
        tail_len: usize,
        tail_fp: u64,
    ) -> &[u32] {
        self.by_raw_tail
            .get(&(msg_len, tail_len, tail_fp))
            .map_or(&[], Vec::as_slice)
    }

    #[inline]
    pub(super) fn slots_by_len(&self, msg_len: usize) -> &[u32] {
        self.by_len.get(&msg_len).map_or(&[], Vec::as_slice)
    }

    #[inline]
    pub(super) fn active_lens_desc(&self) -> &[usize] {
        &self.active_lens_desc
    }

    #[inline]
    fn next_generation(&mut self) -> u64 {
        self.generation = self.generation.wrapping_add(1);
        self.generation
    }

    #[inline]
    fn slot_by_entry(&self, entry: &Arc<RenderCacheEntry>) -> Option<u32> {
        let ptr_key = Arc::as_ptr(entry) as usize;
        self.by_ptr.get(&ptr_key).copied()
    }

    #[inline]
    pub(super) fn touch_entry(&mut self, entry: &Arc<RenderCacheEntry>) {
        if let Some(slot) = self.slot_by_entry(entry) {
            self.touch_slot(slot);
        }
    }

    fn touch_slot(&mut self, slot: u32) {
        let stamp = self.next_generation();
        let (tier, first_fp) = {
            let s = self.slots[slot as usize].as_mut().expect("touch_slot live");
            s.generation = stamp;
            (s.tier, s.entry.msg_fps.first().copied())
        };
        if let Some(fp0) = first_fp {
            root_move_to_front(&mut self.by_root, &mut self.slots, fp0, slot);
        }
        match tier {
            CacheTier::Protected => {
                if self.protected.head != slot {
                    self.protected.unlink(&mut self.slots, slot);
                    self.protected.push_front(&mut self.slots, slot);
                }
            }
            CacheTier::Probationary => {
                if self.protected_capacity == 0 {
                    if self.probationary.head != slot {
                        self.probationary.unlink(&mut self.slots, slot);
                        self.probationary.push_front(&mut self.slots, slot);
                    }
                } else {
                    self.probationary.unlink(&mut self.slots, slot);
                    self.slots[slot as usize]
                        .as_mut()
                        .expect("promote live")
                        .tier = CacheTier::Protected;
                    self.protected.push_front(&mut self.slots, slot);
                    self.enforce_protected_cap();
                }
            }
        }
    }

    #[inline]
    fn enforce_protected_cap(&mut self) {
        while self.protected.len > self.protected_capacity {
            if let Some(demoted) = self.protected.pop_back(&mut self.slots) {
                self.slots[demoted as usize]
                    .as_mut()
                    .expect("demoted live")
                    .tier = CacheTier::Probationary;
                self.probationary.push_front(&mut self.slots, demoted);
            } else {
                break;
            }
        }
    }

    fn insert_entry(&mut self, entry: Arc<RenderCacheEntry>, promote_to_protected: bool) -> u32 {
        let slot = if let Some(free) = self.free_slots.pop() {
            free
        } else {
            let next = self.slots.len() as u32;
            self.slots.push(None);
            next
        };
        let stamp = self.next_generation();
        let ptr_key = Arc::as_ptr(&entry) as usize;
        let msg_len = entry.msgs.len();
        let msgs_fp = entry.msgs_fp;
        let tail_len = entry.tail_content_len;
        let tail_fp = entry.tail_content_fp;
        let first_fp = entry.msg_fps.first().copied();
        let second_fp = entry.msg_fps.get(1).copied();
        let charge = entry.charge;

        self.by_ptr.insert(ptr_key, slot);
        bucket_insert(&mut self.by_exact, (msgs_fp, msg_len), slot);
        if let (Some(fp0), Some(fp1)) = (first_fp, second_fp) {
            bucket_insert(&mut self.by_pair, (fp0, fp1), slot);
        }
        let (len_pos, tail_pos) = if msg_len > 0 {
            let (lp, created) = indexed_vec_insert(&mut self.by_len, msg_len, slot);
            if created {
                let insert_at = self.active_lens_desc.partition_point(|&m| m > msg_len);
                self.active_lens_desc.insert(insert_at, msg_len);
            }
            let (tp, _) =
                indexed_vec_insert(&mut self.by_raw_tail, (msg_len, tail_len, tail_fp), slot);
            (lp, tp)
        } else {
            (NONE_SLOT, NONE_SLOT)
        };

        let tier = if promote_to_protected && self.protected_capacity > 0 {
            CacheTier::Protected
        } else {
            CacheTier::Probationary
        };
        self.slots[slot as usize] = Some(CacheSlot {
            entry,
            tier,
            prev: NONE_SLOT,
            next: NONE_SLOT,
            generation: stamp,
            root_prev: NONE_SLOT,
            root_next: NONE_SLOT,
            len_pos,
            tail_pos,
        });
        if let Some(fp0) = first_fp {
            root_insert(&mut self.by_root, &mut self.slots, fp0, slot);
        }
        match tier {
            CacheTier::Protected => {
                self.protected.push_front(&mut self.slots, slot);
                self.enforce_protected_cap();
            }
            CacheTier::Probationary => {
                self.probationary.push_front(&mut self.slots, slot);
            }
        }
        self.total_bytes += charge;
        self.live_count += 1;
        slot
    }

    fn remove_slot(&mut self, slot: u32) -> Arc<RenderCacheEntry> {
        let (tier, first_fp) = {
            let s = self.slot_ref(slot);
            (s.tier, s.entry.msg_fps.first().copied())
        };
        match tier {
            CacheTier::Protected => self.protected.unlink(&mut self.slots, slot),
            CacheTier::Probationary => self.probationary.unlink(&mut self.slots, slot),
        }
        if let Some(fp0) = first_fp {
            let root_removed = root_remove(&mut self.by_root, &mut self.slots, fp0, slot);
            debug_assert!(root_removed, "slot missing from by_root index");
        }
        let removed = self.slots[slot as usize].take().expect("remove_slot live");
        let entry = removed.entry;
        let ptr_key = Arc::as_ptr(&entry) as usize;
        let msg_len = entry.msgs.len();

        let ptr_removed = self.by_ptr.remove(&ptr_key);
        debug_assert_eq!(ptr_removed, Some(slot));
        bucket_remove(&mut self.by_exact, &(entry.msgs_fp, msg_len), slot);
        if let (Some(&fp0), Some(&fp1)) = (entry.msg_fps.first(), entry.msg_fps.get(1)) {
            bucket_remove(&mut self.by_pair, &(fp0, fp1), slot);
        }
        if msg_len > 0 {
            let len_removed = indexed_vec_remove(
                &mut self.by_len,
                &msg_len,
                slot,
                removed.len_pos,
                &mut self.slots,
                |s, p| s.len_pos = p,
            );
            debug_assert!(len_removed.is_some(), "slot missing from by_len index");
            if len_removed == Some(true) {
                if let Some(pos) = self.active_lens_desc.iter().position(|&m| m == msg_len) {
                    self.active_lens_desc.remove(pos);
                }
            }
            let tail_removed = indexed_vec_remove(
                &mut self.by_raw_tail,
                &(msg_len, entry.tail_content_len, entry.tail_content_fp),
                slot,
                removed.tail_pos,
                &mut self.slots,
                |s, p| s.tail_pos = p,
            );
            debug_assert!(
                tail_removed.is_some(),
                "slot missing from by_raw_tail index"
            );
        }

        self.total_bytes = self.total_bytes.saturating_sub(entry.charge);
        self.live_count -= 1;
        self.free_slots.push(slot);
        entry
    }

    #[inline]
    fn pop_lru(&mut self) -> Option<Arc<RenderCacheEntry>> {
        let victim = if self.probationary.tail != NONE_SLOT {
            self.probationary.tail
        } else {
            self.protected.tail
        };
        if victim == NONE_SLOT {
            return None;
        }
        Some(self.remove_slot(victim))
    }

    #[cfg(any(test, debug_assertions))]
    pub(super) fn assert_invariants(&self) {
        assert_eq!(
            self.protected.len + self.probationary.len,
            self.live_count,
            "SLRU list lengths must sum to live_count"
        );
        assert!(
            self.protected.len <= self.protected_capacity,
            "protected tier exceeded cap"
        );
        assert_eq!(self.by_ptr.len(), self.live_count);

        let verify_list = |list: &SlotList, expected_tier: CacheTier| -> usize {
            let mut cur = list.head;
            let mut prev = NONE_SLOT;
            let mut count = 0usize;
            while cur != NONE_SLOT {
                let s = self.slots[cur as usize]
                    .as_ref()
                    .expect("list points to live slot");
                assert_eq!(s.tier, expected_tier);
                assert_eq!(s.prev, prev);
                prev = cur;
                cur = s.next;
                count += 1;
            }
            assert_eq!(prev, list.tail);
            assert_eq!(count, list.len);
            count
        };
        let p_cnt = verify_list(&self.protected, CacheTier::Protected);
        let b_cnt = verify_list(&self.probationary, CacheTier::Probationary);
        assert_eq!(p_cnt + b_cnt, self.live_count);

        let mut bytes_sum = 0usize;
        let mut live_seen = 0usize;
        for (idx, maybe) in self.slots.iter().enumerate() {
            let Some(s) = maybe else {
                continue;
            };
            let slot = idx as u32;
            live_seen += 1;
            bytes_sum += s.entry.charge;
            assert_eq!(
                self.by_ptr.get(&(Arc::as_ptr(&s.entry) as usize)),
                Some(&slot)
            );
            let exact = self
                .by_exact
                .get(&(s.entry.msgs_fp, s.entry.msgs.len()))
                .expect("present in by_exact");
            assert!(exact.as_slice().contains(&slot));
            if let Some(&fp0) = s.entry.msg_fps.first() {
                assert!(self.by_root.contains_key(&fp0), "present in by_root");
                if let Some(&fp1) = s.entry.msg_fps.get(1) {
                    let pairs = self.by_pair.get(&(fp0, fp1)).expect("present in by_pair");
                    assert!(pairs.as_slice().contains(&slot));
                }
            }
            let m = s.entry.msgs.len();
            if m > 0 {
                let lens = self.by_len.get(&m).expect("present in by_len");
                assert_eq!(lens[s.len_pos as usize], slot);
                let tails = self
                    .by_raw_tail
                    .get(&(m, s.entry.tail_content_len, s.entry.tail_content_fp))
                    .expect("present in by_raw_tail");
                assert_eq!(tails[s.tail_pos as usize], slot);
            }
        }
        let mut root_seen = 0usize;
        for (&fp0, list) in &self.by_root {
            assert!(list.len > 0, "empty RootList must be removed");
            let mut cur = list.head;
            let mut prev = NONE_SLOT;
            let mut prev_gen = u64::MAX;
            let mut count = 0usize;
            while cur != NONE_SLOT {
                let s = self.slots[cur as usize]
                    .as_ref()
                    .expect("by_root points to live slot");
                assert_eq!(s.entry.msg_fps.first().copied(), Some(fp0));
                assert_eq!(s.root_prev, prev);
                assert!(
                    s.generation < prev_gen,
                    "by_root list must stay strictly descending in generation"
                );
                prev_gen = s.generation;
                prev = cur;
                cur = s.root_next;
                count += 1;
            }
            assert_eq!(prev, list.tail);
            assert_eq!(count, list.len);
            root_seen += count;
        }
        let expected_root_seen = self
            .slots
            .iter()
            .filter_map(Option::as_ref)
            .filter(|s| !s.entry.msg_fps.is_empty())
            .count();
        assert_eq!(root_seen, expected_root_seen);
        assert_eq!(live_seen, self.live_count);
        assert_eq!(bytes_sum, self.total_bytes);
        assert!(self.active_lens_desc.windows(2).all(|w| w[0] > w[1]));
        assert_eq!(self.active_lens_desc.len(), self.by_len.len());
    }

    pub(super) fn lookup(
        cache: &Mutex<Self>,
        messages: &[Message],
        tools: Option<&[Json]>,
        opts: &RenderOptions,
    ) -> RenderCacheLookup {
        let mut msgs_fp = 0xcbf2_9ce4_8422_2325u64 ^ (messages.len() as u64);
        let mut inline_fps = [0u64; INLINE_FP_CAP];
        let mut heap_fps = Vec::new();
        let fps: &[u64] = if messages.len() <= INLINE_FP_CAP {
            for (i, m) in messages.iter().enumerate() {
                let fp = msg_fingerprint(m);
                inline_fps[i] = fp;
                msgs_fp = mix(msgs_fp, fp);
            }
            &inline_fps[..messages.len()]
        } else {
            heap_fps.reserve_exact(messages.len());
            for m in messages {
                let fp = msg_fingerprint(m);
                heap_fps.push(fp);
                msgs_fp = mix(msgs_fp, fp);
            }
            heap_fps.as_slice()
        };

        // Brief lock: O(1) hash probes for exact candidates and prefix candidates.
        // All heavy message/tool equality checks happen outside the mutex.
        let mut exact_cands: [Option<(bool, u64, Arc<RenderCacheEntry>)>; INLINE_CAND_CAP] =
            [const { None }; INLINE_CAND_CAP];
        let mut exact_len = 0usize;
        let mut exact_overflow: Vec<(bool, u64, Arc<RenderCacheEntry>)> = Vec::new();
        let mut best_fp_prefix = 0usize;
        let mut best_prefix_entry: Option<Arc<RenderCacheEntry>> = None;
        {
            let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bucket) = guard.by_exact.get(&(msgs_fp, messages.len())) {
                for &slot in bucket.as_slice() {
                    let s = guard.slot_ref(slot);
                    if s.entry.opts.matches(opts) {
                        let cand = (guard.is_hot_head(slot), s.generation, Arc::clone(&s.entry));
                        if exact_len < INLINE_CAND_CAP {
                            exact_cands[exact_len] = Some(cand);
                            exact_len += 1;
                        } else {
                            exact_overflow.push(cand);
                        }
                    }
                }
            }

            let is_exact_cand = |entry: &RenderCacheEntry| -> bool {
                entry.msgs_fp == msgs_fp
                    && entry.msgs.len() == messages.len()
                    && entry.opts.matches(opts)
            };

            let mut best_gen = 0u64;
            let mut best_slot = NONE_SLOT;

            // Any prefix of length >= 2 must agree on `(fps[0], fps[1])`, so
            // probing `by_pair` stays O(1) per session even when all 1024 active
            // sessions share an identical system prompt (`fps[0]`).
            if fps.len() >= 2 {
                if let Some(bucket) = guard.by_pair.get(&(fps[0], fps[1])) {
                    for &slot in bucket.as_slice() {
                        let s = guard.slot_ref(slot);
                        let entry = &s.entry;
                        if is_exact_cand(entry) {
                            continue;
                        }
                        let max_common = fps.len().min(entry.msg_fps.len());
                        if max_common < best_fp_prefix {
                            continue;
                        }
                        let mut c = 2usize;
                        while c < max_common && entry.msg_fps[c] == fps[c] {
                            c += 1;
                        }
                        if (c, s.generation) > (best_fp_prefix, best_gen) {
                            best_fp_prefix = c;
                            best_gen = s.generation;
                            best_slot = slot;
                        }
                    }
                }
            }

            // Length-1 prefix fallback (e.g. Turn 0 sharing a system prompt):
            // `by_root` is kept in strictly descending `generation` order, so the first
            // non-exact slot from `head` is the highest-generation (MRU) candidate in O(1).
            if best_fp_prefix == 0 && !fps.is_empty() {
                if let Some(list) = guard.by_root.get(&fps[0]) {
                    let mut cur = list.head;
                    while cur != NONE_SLOT {
                        let s = guard.slot_ref(cur);
                        if !is_exact_cand(&s.entry) {
                            best_fp_prefix = 1;
                            best_slot = cur;
                            break;
                        }
                        cur = s.root_next;
                    }
                }
            }

            if best_slot != NONE_SLOT {
                best_prefix_entry = Some(Arc::clone(&guard.slot_ref(best_slot).entry));
            }
        }

        if exact_overflow.is_empty() {
            if exact_len > 1 {
                exact_cands[..exact_len].sort_by(|a, b| {
                    let ga = a.as_ref().map_or(0, |c| c.1);
                    let gb = b.as_ref().map_or(0, |c| c.1);
                    gb.cmp(&ga)
                });
            }
        } else {
            exact_overflow.extend(
                exact_cands
                    .iter_mut()
                    .take(exact_len)
                    .filter_map(Option::take),
            );
            exact_len = 0;
            exact_overflow.sort_by(|a, b| b.1.cmp(&a.1));
        }

        let exact_iter = exact_cands
            .into_iter()
            .take(exact_len)
            .flatten()
            .chain(exact_overflow);
        for (is_hot_head, _, entry) in exact_iter {
            // Check messages in reverse order BEFORE `tools_match`: a collision
            // on the tail message fails in nanoseconds without scanning tools.
            let msgs_equal = messages
                .iter()
                .rev()
                .zip(entry.msgs.iter().rev())
                .all(|(a, b)| same_message_strict(a, &b.message));
            if msgs_equal && tools_match(tools, entry.tools_encoded.as_deref()) {
                if !is_hot_head {
                    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
                    guard.touch_entry(&entry);
                }
                return RenderCacheLookup::Exact(entry);
            }
            // A candidate whose messages matched (differing only in tools) can
            // still reuse all `messages.len()` `CachedMsg` nodes.
            if msgs_equal && messages.len() > best_fp_prefix {
                best_fp_prefix = messages.len();
                best_prefix_entry = Some(entry);
            }
        }

        let mut verified_prefix = 0usize;
        if let Some(ref entry) = best_prefix_entry {
            let bound = best_fp_prefix.min(messages.len()).min(entry.msgs.len());
            while verified_prefix < bound
                && same_message_strict(
                    &messages[verified_prefix],
                    &entry.msgs[verified_prefix].message,
                )
            {
                verified_prefix += 1;
            }
        }

        let replace_parent = best_prefix_entry.as_ref().is_some_and(|entry| {
            verified_prefix > 0
                && verified_prefix == entry.msgs.len()
                && messages.len() > entry.msgs.len()
                && entry.opts.matches(opts)
        });

        let msg_fps: Box<[u64]> = if messages.len() <= INLINE_FP_CAP {
            inline_fps[..messages.len()].into()
        } else {
            heap_fps.into_boxed_slice()
        };

        RenderCacheLookup::Miss {
            msgs_fp,
            msg_fps,
            prefix_entry: if verified_prefix > 0 {
                best_prefix_entry
            } else {
                None
            },
            prefix_len: verified_prefix,
            replace_parent,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn store(
        cache: &Mutex<Self>,
        msgs_fp: u64,
        msg_fps: Box<[u64]>,
        msgs: Arc<[Arc<CachedMsg>]>,
        msgs_charge: usize,
        tools_hash: u64,
        tools_encoded: Option<Arc<[u8]>>,
        tools_value: Option<Value>,
        opts: &RenderOptions,
        rendered: Arc<String>,
        incremental: Option<super::incremental::IncrementalCacheData>,
        parent_entry: Option<Arc<RenderCacheEntry>>,
    ) -> Option<Arc<RenderCacheEntry>> {
        // Account for stored `messages`, their mirrored `Value`s, incremental
        // offset/fuel metadata, and the rendered output so resident memory
        // stays strictly bounded.
        let inc_charge = incremental
            .as_ref()
            .map_or(0, super::incremental::IncrementalCacheData::charge);
        let charge = msgs_charge
            .saturating_mul(2)
            .saturating_add(rendered.len())
            .saturating_add(inc_charge)
            .saturating_add(msgs.len().saturating_mul(std::mem::size_of::<u64>()))
            .saturating_add(std::mem::size_of::<RenderCacheEntry>());
        if charge > MAX_RENDER_ENTRY_BYTES {
            return None;
        }

        let (tail_content_len, tail_content_fp) = msgs.last().map_or((0, 0), |m| {
            (m.message.content.len(), str_fingerprint(&m.message.content))
        });

        let new_entry = Arc::new(RenderCacheEntry {
            msgs_fp,
            msg_fps,
            msgs,
            tail_content_len,
            tail_content_fp,
            tools_hash,
            tools_encoded,
            tools_value,
            opts: RenderKeyOpts::from_opts(opts),
            rendered,
            incremental,
            tokenized: Mutex::new(None),
            charge,
        });

        let mut stored_handle: Option<Arc<RenderCacheEntry>> = None;
        let mut evicted: Vec<Arc<RenderCacheEntry>> = Vec::new();
        {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            // Deduplicate concurrent renders of the same turn in O(1), preserving
            // any tokenization already attached to the existing entry.
            let dup_slot = guard
                .by_exact
                .get(&(new_entry.msgs_fp, new_entry.msgs.len()))
                .and_then(|bucket| {
                    bucket.as_slice().iter().copied().find(|&slot| {
                        let existing = &guard.slot_ref(slot).entry;
                        existing.opts == new_entry.opts
                            && same_tools_encoded(
                                existing.tools_hash,
                                &existing.tools_encoded,
                                new_entry.tools_hash,
                                &new_entry.tools_encoded,
                            )
                            && existing
                                .msgs
                                .iter()
                                .zip(new_entry.msgs.iter())
                                .all(|(a, b)| {
                                    Arc::ptr_eq(a, b) || same_message_strict(&a.message, &b.message)
                                })
                    })
                });
            if let Some(slot) = dup_slot {
                guard.touch_slot(slot);
                return Some(Arc::clone(&guard.slot_ref(slot).entry));
            }

            // Replace an extended parent turn in-place in O(1) when the same
            // session advances from Turn N to Turn N+1 with identical tools so
            // one growing session occupies one protected SLRU slot.
            let mut promote_to_protected = false;
            if let Some(parent) = parent_entry {
                let same_tools = same_tools_encoded(
                    parent.tools_hash,
                    &parent.tools_encoded,
                    new_entry.tools_hash,
                    &new_entry.tools_encoded,
                );
                if same_tools {
                    promote_to_protected = true;
                    if let Some(parent_slot) = guard.slot_by_entry(&parent) {
                        let old = guard.remove_slot(parent_slot);
                        evicted.push(old);
                    }
                }
            }

            while guard.live_count > 0
                && (guard.live_count >= guard.capacity
                    || guard.total_bytes.saturating_add(charge) > guard.max_bytes)
            {
                if let Some(old) = guard.pop_lru() {
                    evicted.push(old);
                } else {
                    break;
                }
            }
            if guard.live_count < guard.capacity
                && guard.total_bytes.saturating_add(charge) <= guard.max_bytes
            {
                stored_handle = Some(Arc::clone(&new_entry));
                guard.insert_entry(new_entry, promote_to_protected);
            }
            #[cfg(debug_assertions)]
            guard.assert_invariants();
        }
        // Drop evicted entries outside the mutex.
        drop(evicted);
        stored_handle
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_jinja::raw_cache::{self, JinjaRawLookup};
    use serde_json::json;
    use std::hint::black_box;
    use std::time::Instant;

    type EntryParts = (u64, Box<[u64]>, Arc<[Arc<CachedMsg>]>, usize);

    fn make_entry_parts(
        msgs: &[Message],
        prefix: Option<&Arc<RenderCacheEntry>>,
        prefix_len: usize,
    ) -> EntryParts {
        let mut msgs_fp = 0xcbf2_9ce4_8422_2325u64 ^ (msgs.len() as u64);
        let mut fps = Vec::with_capacity(msgs.len());
        for m in msgs {
            let fp = msg_fingerprint(m);
            fps.push(fp);
            msgs_fp = mix(msgs_fp, fp);
        }
        let mut built = Vec::with_capacity(msgs.len());
        let mut charge = 0usize;
        if let Some(p) = prefix {
            for item in &p.msgs[..prefix_len] {
                charge = charge.saturating_add(item.charge);
                built.push(Arc::clone(item));
            }
        }
        for m in &msgs[prefix_len..] {
            let item = CachedMsg::with_raw_args(m, Vec::new(), Value::UNDEFINED);
            charge = charge.saturating_add(item.charge);
            built.push(item);
        }
        (msgs_fp, fps.into_boxed_slice(), built.into(), charge)
    }

    fn msgs_to_raw(msgs: &[Message]) -> Vec<Json> {
        msgs.iter()
            .map(|m| json!({ "role": m.role, "content": m.content }))
            .collect()
    }

    fn store_turn(
        cache: &Mutex<RenderOutputCache>,
        msgs: &[Message],
        opts: &RenderOptions,
        rendered_tag: &str,
    ) -> (bool, usize, bool) {
        match RenderOutputCache::lookup(cache, msgs, None, opts) {
            RenderCacheLookup::Exact(_) => (true, msgs.len(), false),
            RenderCacheLookup::Miss {
                msgs_fp,
                msg_fps,
                prefix_entry,
                prefix_len,
                replace_parent,
            } => {
                let (_, _, msgs_arc, msgs_charge) =
                    make_entry_parts(msgs, prefix_entry.as_ref(), prefix_len);
                let parent = if replace_parent {
                    prefix_entry.clone()
                } else {
                    None
                };
                RenderOutputCache::store(
                    cache,
                    msgs_fp,
                    msg_fps,
                    msgs_arc,
                    msgs_charge,
                    0,
                    None,
                    None,
                    opts,
                    Arc::new(rendered_tag.to_string()),
                    None,
                    parent,
                );
                (false, prefix_len, replace_parent)
            }
        }
    }

    /// Verbatim pre-PR linear-scan `Vec<Arc<RenderCacheEntry>>` LRU oracle for
    /// differential parity checks and A/B benchmarking.
    struct LegacyVecRenderCache {
        entries: Vec<Arc<RenderCacheEntry>>,
        total_bytes: usize,
        capacity: usize,
        max_bytes: usize,
    }

    impl LegacyVecRenderCache {
        fn new(capacity: usize, max_bytes: usize) -> Self {
            Self {
                entries: Vec::new(),
                total_bytes: 0,
                capacity,
                max_bytes,
            }
        }

        fn lookup(
            cache: &Mutex<Self>,
            messages: &[Message],
            tools: Option<&[Json]>,
            opts: &RenderOptions,
        ) -> RenderCacheLookup {
            let mut msgs_fp = 0xcbf2_9ce4_8422_2325u64 ^ (messages.len() as u64);
            let mut fps = Vec::with_capacity(messages.len());
            for m in messages {
                let fp = msg_fingerprint(m);
                fps.push(fp);
                msgs_fp = mix(msgs_fp, fp);
            }
            let mut exact_cands: Vec<(usize, Arc<RenderCacheEntry>)> = Vec::new();
            let mut best_fp_prefix = 0usize;
            let mut best_prefix_entry: Option<Arc<RenderCacheEntry>> = None;
            {
                let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
                for (idx, entry) in guard.entries.iter().enumerate() {
                    if entry.msgs_fp == msgs_fp
                        && entry.msgs.len() == messages.len()
                        && entry.opts.matches(opts)
                    {
                        exact_cands.push((idx, Arc::clone(entry)));
                        continue;
                    }
                    let max_common = fps.len().min(entry.msg_fps.len());
                    if max_common > best_fp_prefix
                        && entry.msg_fps[0] == fps[0]
                        && entry.msg_fps[best_fp_prefix] == fps[best_fp_prefix]
                    {
                        let mut c = 0usize;
                        while c < max_common && entry.msg_fps[c] == fps[c] {
                            c += 1;
                        }
                        if c > best_fp_prefix {
                            best_fp_prefix = c;
                            best_prefix_entry = Some(Arc::clone(entry));
                        }
                    }
                }
            }
            for (idx, entry) in exact_cands {
                let msgs_equal = messages
                    .iter()
                    .rev()
                    .zip(entry.msgs.iter().rev())
                    .all(|(a, b)| same_message_strict(a, &b.message));
                if msgs_equal && tools_match(tools, entry.tools_encoded.as_deref()) {
                    if idx != 0 {
                        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(pos) = guard.entries.iter().position(|e| Arc::ptr_eq(e, &entry))
                        {
                            if pos != 0 {
                                let item = guard.entries.remove(pos);
                                guard.entries.insert(0, item);
                            }
                        }
                    }
                    return RenderCacheLookup::Exact(entry);
                }
                if msgs_equal && messages.len() > best_fp_prefix {
                    best_fp_prefix = messages.len();
                    best_prefix_entry = Some(entry);
                }
            }
            let mut verified_prefix = 0usize;
            if let Some(ref entry) = best_prefix_entry {
                let bound = best_fp_prefix.min(messages.len()).min(entry.msgs.len());
                while verified_prefix < bound
                    && same_message_strict(
                        &messages[verified_prefix],
                        &entry.msgs[verified_prefix].message,
                    )
                {
                    verified_prefix += 1;
                }
            }
            let replace_parent = best_prefix_entry.as_ref().is_some_and(|entry| {
                verified_prefix > 0
                    && verified_prefix == entry.msgs.len()
                    && messages.len() > entry.msgs.len()
                    && entry.opts.matches(opts)
            });
            RenderCacheLookup::Miss {
                msgs_fp,
                msg_fps: fps.into_boxed_slice(),
                prefix_entry: if verified_prefix > 0 {
                    best_prefix_entry
                } else {
                    None
                },
                prefix_len: verified_prefix,
                replace_parent,
            }
        }

        fn lookup_raw(
            cache: &Mutex<Self>,
            raw_messages: &[Json],
            tools: Option<&[Json]>,
            opts: &RenderOptions,
        ) -> (u8, usize, bool) {
            let n = raw_messages.len();
            if n == 0 {
                return (0, 0, false);
            }
            let tail_matches = |raw: &Json, entry: &RenderCacheEntry| -> bool {
                let Some(obj) = raw.as_object() else {
                    return true;
                };
                match obj.get("content") {
                    None
                    | Some(Json::Null)
                    | Some(Json::Bool(_))
                    | Some(Json::Number(_))
                    | Some(Json::Object(_)) => {
                        entry.tail_content_len == 0 && entry.tail_content_fp == str_fingerprint("")
                    }
                    Some(Json::String(s)) => {
                        s.len() == entry.tail_content_len
                            && str_fingerprint(s) == entry.tail_content_fp
                    }
                    Some(Json::Array(parts)) => match parts.as_slice() {
                        [] => {
                            entry.tail_content_len == 0
                                && entry.tail_content_fp == str_fingerprint("")
                        }
                        [only] => {
                            let t = only.get("text").and_then(Json::as_str).unwrap_or("");
                            t.len() == entry.tail_content_len
                                && str_fingerprint(t) == entry.tail_content_fp
                        }
                        _ => true,
                    },
                }
            };
            let mut exact_cands: Vec<(usize, Arc<RenderCacheEntry>)> = Vec::new();
            let mut prefix_cands: Vec<Arc<RenderCacheEntry>> = Vec::new();
            let last_raw = &raw_messages[n - 1];
            {
                let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
                for (idx, entry) in guard.entries.iter().enumerate() {
                    let m = entry.msgs.len();
                    if m == 0 {
                        continue;
                    }
                    if m == n && entry.opts.matches(opts) {
                        if tail_matches(last_raw, entry) {
                            exact_cands.push((idx, Arc::clone(entry)));
                        }
                    } else if m <= n && tail_matches(&raw_messages[m - 1], entry) {
                        prefix_cands.push(Arc::clone(entry));
                    }
                }
            }
            let mut msgs_exact_prefix: Option<Arc<RenderCacheEntry>> = None;
            for (idx, entry) in exact_cands {
                let eq = raw_messages
                    .iter()
                    .rev()
                    .zip(entry.msgs.iter().rev())
                    .all(|(r, c)| raw_cache::raw_matches_cached_legacy(r, c));
                if !eq {
                    continue;
                }
                if tools_match(tools, entry.tools_encoded.as_deref()) {
                    if idx != 0 {
                        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(pos) = guard.entries.iter().position(|e| Arc::ptr_eq(e, &entry))
                        {
                            if pos != 0 {
                                let item = guard.entries.remove(pos);
                                guard.entries.insert(0, item);
                            }
                        }
                    }
                    return (2, n, false);
                }
                if msgs_exact_prefix.is_none() {
                    msgs_exact_prefix = Some(entry);
                }
            }
            if let Some(entry) = msgs_exact_prefix {
                return (1, entry.msgs.len(), false);
            }
            prefix_cands.sort_by(|a, b| b.msgs.len().cmp(&a.msgs.len()));
            for entry in prefix_cands {
                let m = entry.msgs.len();
                let all_match = raw_messages[..m]
                    .iter()
                    .rev()
                    .zip(entry.msgs.iter().rev())
                    .all(|(r, c)| raw_cache::raw_matches_cached_legacy(r, c));
                if all_match {
                    let replace_parent = m < n && entry.opts.matches(opts);
                    return (1, m, replace_parent);
                }
            }
            (0, 0, false)
        }

        #[allow(clippy::too_many_arguments)]
        fn store(
            cache: &Mutex<Self>,
            msgs_fp: u64,
            msg_fps: Box<[u64]>,
            msgs: Arc<[Arc<CachedMsg>]>,
            msgs_charge: usize,
            tools_hash: u64,
            tools_encoded: Option<Arc<[u8]>>,
            tools_value: Option<Value>,
            opts: &RenderOptions,
            rendered: Arc<String>,
            incremental: Option<crate::chat_jinja::incremental::IncrementalCacheData>,
            parent_entry: Option<Arc<RenderCacheEntry>>,
        ) -> Option<Arc<RenderCacheEntry>> {
            let inc_charge = incremental.as_ref().map_or(
                0,
                crate::chat_jinja::incremental::IncrementalCacheData::charge,
            );
            let charge = msgs_charge
                .saturating_mul(2)
                .saturating_add(rendered.len())
                .saturating_add(inc_charge)
                .saturating_add(msgs.len().saturating_mul(std::mem::size_of::<u64>()))
                .saturating_add(std::mem::size_of::<RenderCacheEntry>());
            if charge > MAX_RENDER_ENTRY_BYTES {
                return None;
            }
            let (tail_content_len, tail_content_fp) = msgs.last().map_or((0, 0), |m| {
                (m.message.content.len(), str_fingerprint(&m.message.content))
            });
            let new_entry = Arc::new(RenderCacheEntry {
                msgs_fp,
                msg_fps,
                msgs,
                tail_content_len,
                tail_content_fp,
                tools_hash,
                tools_encoded,
                tools_value,
                opts: RenderKeyOpts::from_opts(opts),
                rendered,
                incremental,
                tokenized: Mutex::new(None),
                charge,
            });
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = guard.entries.iter().position(|existing| {
                existing.msgs_fp == new_entry.msgs_fp
                    && existing.msgs.len() == new_entry.msgs.len()
                    && existing.opts == new_entry.opts
                    && same_tools_encoded(
                        existing.tools_hash,
                        &existing.tools_encoded,
                        new_entry.tools_hash,
                        &new_entry.tools_encoded,
                    )
                    && existing
                        .msgs
                        .iter()
                        .zip(new_entry.msgs.iter())
                        .all(|(a, b)| {
                            Arc::ptr_eq(a, b) || same_message_strict(&a.message, &b.message)
                        })
            }) {
                if pos != 0 {
                    let item = guard.entries.remove(pos);
                    guard.entries.insert(0, item);
                }
                return Some(Arc::clone(&guard.entries[0]));
            }
            if let Some(parent) = parent_entry {
                if same_tools_encoded(
                    parent.tools_hash,
                    &parent.tools_encoded,
                    new_entry.tools_hash,
                    &new_entry.tools_encoded,
                ) {
                    if let Some(pos) = guard.entries.iter().position(|e| Arc::ptr_eq(e, &parent)) {
                        let old = guard.entries.remove(pos);
                        guard.total_bytes = guard.total_bytes.saturating_sub(old.charge);
                    }
                }
            }
            while !guard.entries.is_empty()
                && (guard.entries.len() >= guard.capacity
                    || guard.total_bytes.saturating_add(charge) > guard.max_bytes)
            {
                if let Some(old) = guard.entries.pop() {
                    guard.total_bytes = guard.total_bytes.saturating_sub(old.charge);
                }
            }
            if guard.entries.len() < guard.capacity
                && guard.total_bytes.saturating_add(charge) <= guard.max_bytes
            {
                guard.total_bytes += charge;
                let out = Arc::clone(&new_entry);
                guard.entries.insert(0, new_entry);
                return Some(out);
            }
            None
        }
    }

    #[test]
    fn slru_scan_resistance_preserves_warm_multiturn_sessions_under_cold_churn() {
        let cache = Mutex::new(RenderOutputCache::new());
        let opts = RenderOptions::default();
        let sys = Message::system("You are a shared coding agent system prompt.");

        // 1. Seed 768 active multi-turn sessions (Turn 0 -> Turn 1 promotes into protected).
        let warm_sessions = RENDER_CACHE_PROTECTED_CAPACITY;
        let mut warm_histories: Vec<Vec<Message>> = Vec::with_capacity(warm_sessions);
        for s in 0..warm_sessions {
            let mut hist = vec![
                sys.clone(),
                Message::user(format!("warm-session-{s}-turn-0")),
            ];
            let (exact0, _, _) = store_turn(&cache, &hist, &opts, &format!("warm-{s}-0"));
            assert!(!exact0);
            hist.push(Message::assistant(format!("reply-{s}-0")));
            hist.push(Message::user(format!("warm-session-{s}-turn-1")));
            let (exact1, pref1, repl1) = store_turn(&cache, &hist, &opts, &format!("warm-{s}-1"));
            assert!(!exact1);
            assert_eq!(pref1, 2);
            assert!(repl1);
            warm_histories.push(hist);
        }
        {
            let guard = cache.lock().unwrap();
            assert_eq!(guard.len(), warm_sessions);
            assert_eq!(guard.protected_len(), warm_sessions);
            assert_eq!(guard.probationary_len(), 0);
            guard.assert_invariants();
        }

        // 2. Flood 512 cold one-shot Turn-0 requests (50% of cache capacity,
        //    well beyond a 15% churn burst). Probationary absorbs all cold churn.
        for cold in 0..512usize {
            let hist = vec![sys.clone(), Message::user(format!("cold-oneshot-{cold}"))];
            let (exact, pref, repl) = store_turn(&cache, &hist, &opts, &format!("cold-{cold}"));
            assert!(!exact);
            assert_eq!(pref, 1);
            assert!(!repl);
        }
        {
            let guard = cache.lock().unwrap();
            assert_eq!(guard.len(), RENDER_CACHE_CAPACITY);
            assert_eq!(guard.protected_len(), RENDER_CACHE_PROTECTED_CAPACITY);
            assert_eq!(
                guard.probationary_len(),
                RENDER_CACHE_CAPACITY - RENDER_CACHE_PROTECTED_CAPACITY
            );
            guard.assert_invariants();
        }

        // 3. Every single warm multi-turn session survived the cold churn burst.
        for (s, hist) in warm_histories.iter().enumerate() {
            let hit = RenderOutputCache::lookup(&cache, hist, None, &opts);
            assert!(
                matches!(hit, RenderCacheLookup::Exact(_)),
                "warm multi-turn session {s} should survive cold Turn-0 churn in protected tier"
            );
        }
        cache.lock().unwrap().assert_invariants();
    }

    #[test]
    fn c1024_shared_system_prompt_multiturn_retention_and_parent_replacement() {
        let cache = Mutex::new(RenderOutputCache::new());
        let opts = RenderOptions::default();
        let sys = Message::system("DeepSeek-V4.1 coding harness shared system prompt");

        let mut sessions: Vec<Vec<Message>> = (0..RENDER_CACHE_CAPACITY)
            .map(|s| vec![sys.clone(), Message::user(format!("task-{s}-turn-0"))])
            .collect();

        // Turn 0: populate all 1,024 sessions.
        for (s, hist) in sessions.iter().enumerate() {
            let (exact, _, _) = store_turn(&cache, hist, &opts, &format!("r-{s}-0"));
            assert!(!exact);
        }
        assert_eq!(cache.lock().unwrap().len(), RENDER_CACHE_CAPACITY);

        // Turn 1 and Turn 2: every session hits its Turn N parent in O(1) and replaces in-place.
        for turn in 1..=2usize {
            for (s, hist) in sessions.iter_mut().enumerate() {
                let prev_len = hist.len();
                hist.push(Message::assistant(format!("ans-{s}-{}", turn - 1)));
                hist.push(Message::user(format!("task-{s}-turn-{turn}")));
                let (exact, pref, repl) = store_turn(&cache, hist, &opts, &format!("r-{s}-{turn}"));
                assert!(!exact);
                assert_eq!(pref, prev_len, "session {s} turn {turn} missed parent");
                assert!(repl, "session {s} turn {turn} did not replace parent");
            }
            let guard = cache.lock().unwrap();
            assert_eq!(guard.len(), RENDER_CACHE_CAPACITY);
            assert_eq!(guard.protected_len(), RENDER_CACHE_PROTECTED_CAPACITY);
            guard.assert_invariants();
        }

        // Raw lookup also resolves exact & next-turn prefix across all 1,024 sessions.
        for (s, hist) in sessions.iter().enumerate() {
            let raw_exact = msgs_to_raw(hist);
            assert!(
                matches!(
                    raw_cache::lookup_raw(&cache, &raw_exact, None, &opts, 1),
                    JinjaRawLookup::ExactRendered { .. }
                ),
                "raw exact miss for session {s}"
            );
            let mut next_raw = raw_exact;
            next_raw.push(json!({"role": "assistant", "content": format!("ans-{s}-2")}));
            next_raw.push(json!({"role": "user", "content": format!("task-{s}-turn-3")}));
            match raw_cache::lookup_raw(&cache, &next_raw, None, &opts, 1) {
                JinjaRawLookup::Prefix(hit) => {
                    assert_eq!(hit.prefix_len(), hist.len());
                    assert!(hit.replace_parent);
                }
                _ => panic!("raw prefix miss for session {s}"),
            }
        }
        cache.lock().unwrap().assert_invariants();
    }

    #[test]
    fn o1_indexed_lookup_and_raw_lookup_match_legacy_linear_scan_parity() {
        // With `protected_capacity = 0`, SLRU reduces to exact pure LRU so every
        // lookup, raw lookup, eviction, len, and byte total must match the legacy
        // linear-scan Vec implementation step-for-step.
        let cap = 48usize;
        let opt = Mutex::new(RenderOutputCache::with_limits(
            cap,
            0,
            MAX_RENDER_CACHE_BYTES,
        ));
        let leg = Mutex::new(LegacyVecRenderCache::new(cap, MAX_RENDER_CACHE_BYTES));

        let opts_a = RenderOptions::default();
        let opts_b = RenderOptions {
            add_generation_prompt: false,
            ..RenderOptions::default()
        };
        let sys_prompts = [
            Message::system("shared-system-A"),
            Message::system("shared-system-B"),
        ];
        let mut sessions: Vec<Vec<Message>> = (0..72usize)
            .map(|i| {
                vec![
                    sys_prompts[i % 2].clone(),
                    Message::user(format!("s{i}-u0")),
                ]
            })
            .collect();

        let mut rng = 0x5EED_CAFE_1234_5678u64;
        let mut next = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let tools_a: Vec<Json> = vec![json!({
            "type": "function",
            "function": {"name": "read_file", "parameters": {"type": "object"}}
        })];
        let tools_b: Vec<Json> = vec![json!({
            "type": "function",
            "function": {"name": "write_file", "parameters": {"type": "object"}}
        })];
        let enc_a: Arc<[u8]> = super::super::context::encode_json_slice(&tools_a)
            .expect("encode tools_a")
            .into();
        let enc_b: Arc<[u8]> = super::super::context::encode_json_slice(&tools_b)
            .expect("encode tools_b")
            .into();
        let hash_bytes = |b: &[u8]| -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &byte in b {
                h = (h ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
            h
        };
        let hash_a = hash_bytes(&enc_a);
        let hash_b = hash_bytes(&enc_b);

        for step in 0..800usize {
            let sid = (next() as usize) % sessions.len();
            let opts = if (next() % 5) == 0 { &opts_b } else { &opts_a };
            let (tools_slice, tools_hash, tools_enc) = match next() % 3 {
                0 => (None, 0u64, None),
                1 => (Some(tools_a.as_slice()), hash_a, Some(Arc::clone(&enc_a))),
                _ => (Some(tools_b.as_slice()), hash_b, Some(Arc::clone(&enc_b))),
            };
            let op = next() % 6;
            match op {
                0..=2 => {
                    // Advance or replay a session through `lookup` + `store`.
                    if op == 0 && sessions[sid].len() < 12 {
                        let t = sessions[sid].len();
                        sessions[sid].push(Message::assistant(format!("s{sid}-a{t}")));
                        sessions[sid].push(Message::user(format!("s{sid}-u{t}")));
                    }
                    let msgs = &sessions[sid];
                    let r_opt = RenderOutputCache::lookup(&opt, msgs, tools_slice, opts);
                    let r_leg = LegacyVecRenderCache::lookup(&leg, msgs, tools_slice, opts);
                    match (r_opt, r_leg) {
                        (RenderCacheLookup::Exact(e1), RenderCacheLookup::Exact(e2)) => {
                            assert_eq!(e1.rendered.as_str(), e2.rendered.as_str(), "step {step}");
                        }
                        (
                            RenderCacheLookup::Miss {
                                msgs_fp: fp1,
                                msg_fps: mfps1,
                                prefix_entry: p1,
                                prefix_len: pl1,
                                replace_parent: rp1,
                            },
                            RenderCacheLookup::Miss {
                                msgs_fp: fp2,
                                msg_fps: mfps2,
                                prefix_entry: p2,
                                prefix_len: pl2,
                                replace_parent: rp2,
                            },
                        ) => {
                            assert_eq!(fp1, fp2, "step {step}");
                            assert_eq!(pl1, pl2, "prefix_len mismatch at step {step}");
                            assert_eq!(rp1, rp2, "replace_parent mismatch at step {step}");
                            assert_eq!(
                                p1.as_ref().map(|e| (e.rendered.as_str(), &e.opts)),
                                p2.as_ref().map(|e| (e.rendered.as_str(), &e.opts)),
                                "prefix_entry rendered+opts mismatch at step {step}"
                            );
                            let (_, _, ma1, mc1) = make_entry_parts(msgs, p1.as_ref(), pl1);
                            let (_, _, ma2, mc2) = make_entry_parts(msgs, p2.as_ref(), pl2);
                            let tag = Arc::new(format!("out-{sid}-{}-{tools_hash}", msgs.len()));
                            RenderOutputCache::store(
                                &opt,
                                fp1,
                                mfps1,
                                ma1,
                                mc1,
                                tools_hash,
                                tools_enc.clone(),
                                None,
                                opts,
                                Arc::clone(&tag),
                                None,
                                if rp1 { p1 } else { None },
                            );
                            LegacyVecRenderCache::store(
                                &leg,
                                fp2,
                                mfps2,
                                ma2,
                                mc2,
                                tools_hash,
                                tools_enc,
                                None,
                                opts,
                                tag,
                                None,
                                if rp2 { p2 } else { None },
                            );
                        }
                        _ => panic!("exact/miss divergence at step {step}"),
                    }
                }
                3 | 4 => {
                    // Raw lookup parity (exact, prefix, or multi-part array fallback).
                    let mut raw = msgs_to_raw(&sessions[sid]);
                    if op == 4 {
                        if (next() % 2) == 0 {
                            raw.push(json!({"role": "user", "content": "extra-raw-turn"}));
                        } else if let Some(last) = raw.last_mut() {
                            // Exercise multi-part array tail fallback (`by_len`).
                            let txt = last["content"].as_str().unwrap_or("").to_string();
                            let half = txt.len() / 2;
                            *last = json!({
                                "role": last["role"],
                                "content": [
                                    {"type": "text", "text": &txt[..half]},
                                    {"type": "text", "text": &txt[half..]},
                                ]
                            });
                        }
                    }
                    let got_opt = match raw_cache::lookup_raw(&opt, &raw, tools_slice, opts, 1) {
                        JinjaRawLookup::ExactRendered { .. }
                        | JinjaRawLookup::ExactTokenized { .. } => (2u8, raw.len(), false),
                        JinjaRawLookup::Prefix(hit) => (1u8, hit.prefix_len(), hit.replace_parent),
                        JinjaRawLookup::Miss => (0u8, 0, false),
                    };
                    let got_leg = LegacyVecRenderCache::lookup_raw(&leg, &raw, tools_slice, opts);
                    assert_eq!(got_opt, got_leg, "raw lookup mismatch at step {step}");
                }
                _ => {
                    // Forked branch sharing 1+ or 2+ messages with an existing session.
                    let mut fork = sessions[sid].clone();
                    if fork.len() >= 2 {
                        fork.pop();
                        fork.push(Message::user(format!("fork-{step}")));
                    }
                    let r_opt = RenderOutputCache::lookup(&opt, &fork, tools_slice, opts);
                    let r_leg = LegacyVecRenderCache::lookup(&leg, &fork, tools_slice, opts);
                    match (r_opt, r_leg) {
                        (RenderCacheLookup::Exact(_), RenderCacheLookup::Exact(_)) => {}
                        (
                            RenderCacheLookup::Miss {
                                prefix_entry: p1,
                                prefix_len: pl1,
                                replace_parent: rp1,
                                ..
                            },
                            RenderCacheLookup::Miss {
                                prefix_entry: p2,
                                prefix_len: pl2,
                                replace_parent: rp2,
                                ..
                            },
                        ) => {
                            assert_eq!(pl1, pl2, "fork prefix_len mismatch at step {step}");
                            assert_eq!(rp1, rp2, "fork replace_parent mismatch at step {step}");
                            assert_eq!(
                                p1.as_ref().map(|e| (e.rendered.as_str(), &e.opts)),
                                p2.as_ref().map(|e| (e.rendered.as_str(), &e.opts)),
                                "fork prefix_entry rendered+opts mismatch at step {step}"
                            );
                        }
                        _ => panic!("fork exact/miss divergence at step {step}"),
                    }
                }
            }
            let g_opt = opt.lock().unwrap();
            let g_leg = leg.lock().unwrap();
            g_opt.assert_invariants();
            assert_eq!(g_opt.len(), g_leg.entries.len(), "len mismatch step {step}");
            assert_eq!(
                g_opt.total_bytes(),
                g_leg.total_bytes,
                "total_bytes mismatch step {step}"
            );
        }
    }

    #[test]
    fn by_root_length_one_parent_choice_matches_pre_pr_lru_order() {
        // Reproduces `#2258 rev=8725` Note 1:
        // Insert `[sys, x]`, then `[sys]`, then exact-hit `[sys, x]` (bumping its
        // generation above `[sys]`), then look up `[sys, y]`. Both pure-LRU
        // `RenderOutputCache` (`protected_capacity = 0`) and `LegacyVecRenderCache`
        // must choose `[sys, x]` (`prefix_len = 1, replace_parent = false`), not `[sys]`.
        let opts = RenderOptions::default();
        let opt = Mutex::new(RenderOutputCache::with_limits(
            16,
            0,
            MAX_RENDER_CACHE_BYTES,
        ));
        let leg = Mutex::new(LegacyVecRenderCache::new(16, MAX_RENDER_CACHE_BYTES));
        let sys = Message::system("shared-root");
        let m_sys_x = vec![sys.clone(), Message::user("x")];
        let m_sys = vec![sys.clone()];
        let m_sys_y = vec![sys, Message::user("y")];

        let insert_both = |msgs: &[Message], tag: &str| {
            let (fp, mfps, ma, mc) = make_entry_parts(msgs, None, 0);
            let rendered = Arc::new(tag.to_string());
            RenderOutputCache::store(
                &opt,
                fp,
                mfps.clone(),
                Arc::clone(&ma),
                mc,
                0,
                None,
                None,
                &opts,
                Arc::clone(&rendered),
                None,
                None,
            );
            LegacyVecRenderCache::store(
                &leg, fp, mfps, ma, mc, 0, None, None, &opts, rendered, None, None,
            );
        };

        insert_both(&m_sys_x, "sys-x");
        insert_both(&m_sys, "sys-only");

        // Exact hit on `[sys, x]` bumps it to MRU above `[sys]`.
        assert!(matches!(
            RenderOutputCache::lookup(&opt, &m_sys_x, None, &opts),
            RenderCacheLookup::Exact(_)
        ));
        assert!(matches!(
            LegacyVecRenderCache::lookup(&leg, &m_sys_x, None, &opts),
            RenderCacheLookup::Exact(_)
        ));

        let r_opt = RenderOutputCache::lookup(&opt, &m_sys_y, None, &opts);
        let r_leg = LegacyVecRenderCache::lookup(&leg, &m_sys_y, None, &opts);
        match (r_opt, r_leg) {
            (
                RenderCacheLookup::Miss {
                    prefix_len: pl_opt,
                    replace_parent: rp_opt,
                    prefix_entry: pe_opt,
                    ..
                },
                RenderCacheLookup::Miss {
                    prefix_len: pl_leg,
                    replace_parent: rp_leg,
                    prefix_entry: pe_leg,
                    ..
                },
            ) => {
                assert_eq!(pl_opt, 1);
                assert_eq!(pl_leg, 1);
                assert!(!rp_opt);
                assert!(!rp_leg);
                assert_eq!(pe_opt.unwrap().rendered.as_str(), "sys-x");
                assert_eq!(pe_leg.unwrap().rendered.as_str(), "sys-x");
            }
            _ => panic!("expected length-1 prefix miss for [sys, y]"),
        }
        opt.lock().unwrap().assert_invariants();
    }

    #[test]
    fn c1024_interleaved_cold_turn0_burst_pins_protected_tier_retention() {
        // Pins `#2258 rev=8725` Note 4 explicitly: at C1024 with 768 protected slots
        // and 256 probationary slots, interleaving a 15% cold Turn-0 burst (154 cold
        // one-shots) inside the C1024 multi-turn loop retains all 768 protected
        // sessions while only probationary-overflow sessions are exposed.
        let cache = Mutex::new(RenderOutputCache::new());
        let opts = RenderOptions::default();
        let sys = Message::system("DeepSeek-V4.1 coding harness shared system prompt");

        let mut sessions: Vec<Vec<Message>> = (0..RENDER_CACHE_CAPACITY)
            .map(|s| vec![sys.clone(), Message::user(format!("task-{s}-turn-0"))])
            .collect();

        // Turn 0 -> Turn 1 across all 1,024 sessions: the 768 most-recently-promoted
        // sessions (`256..1024`) occupy `protected`; the oldest 256 (`0..256`) were
        // demoted to `probationary`.
        for (s, hist) in sessions.iter().enumerate() {
            let (exact, _, _) = store_turn(&cache, hist, &opts, &format!("r-{s}-0"));
            assert!(!exact);
        }
        for (s, hist) in sessions.iter_mut().enumerate() {
            hist.push(Message::assistant(format!("ans-{s}-0")));
            hist.push(Message::user(format!("task-{s}-turn-1")));
            let (exact, pref, repl) = store_turn(&cache, hist, &opts, &format!("r-{s}-1"));
            assert!(!exact);
            assert_eq!(pref, 2);
            assert!(repl);
        }

        // Interleave a 15% cold Turn-0 burst (154 brand-new one-shot sessions)
        // before advancing to Turn 2.
        let cold_burst = 154usize;
        for cold in 0..cold_burst {
            let hist = vec![
                sys.clone(),
                Message::user(format!("cold-burst-oneshot-{cold}")),
            ];
            let (exact, pref, repl) = store_turn(&cache, &hist, &opts, &format!("cb-{cold}"));
            assert!(!exact);
            assert_eq!(pref, 1);
            assert!(!repl);
        }

        // Count Turn-2 parent hits: every one of the 768 protected sessions must hit,
        // plus the 256 - 154 = 102 newest probationary sessions (= 870 total).
        let mut protected_hits = 0usize;
        let mut probationary_hits = 0usize;
        for (s, hist) in sessions.iter().enumerate() {
            let mut next_turn = hist.clone();
            next_turn.push(Message::assistant(format!("ans-{s}-1")));
            next_turn.push(Message::user(format!("task-{s}-turn-2")));
            let hit_parent = match RenderOutputCache::lookup(&cache, &next_turn, None, &opts) {
                RenderCacheLookup::Miss {
                    prefix_len,
                    replace_parent,
                    ..
                } => prefix_len == hist.len() && replace_parent,
                RenderCacheLookup::Exact(_) => false,
            };
            if s >= RENDER_CACHE_CAPACITY - RENDER_CACHE_PROTECTED_CAPACITY {
                if hit_parent {
                    protected_hits += 1;
                }
            } else if hit_parent {
                probationary_hits += 1;
            }
        }
        assert_eq!(
            protected_hits, RENDER_CACHE_PROTECTED_CAPACITY,
            "all 768 protected sessions must survive an interleaved 15% cold Turn-0 burst"
        );
        assert_eq!(
            probationary_hits,
            (RENDER_CACHE_CAPACITY - RENDER_CACHE_PROTECTED_CAPACITY) - cold_burst,
            "exactly the non-evicted tail of probationary sessions survives"
        );
        cache.lock().unwrap().assert_invariants();
    }

    #[test]
    #[ignore = "manual release A/B benchmark (--release -- --ignored --nocapture --test-threads=1)"]
    fn bench_render_cache_c256_c512_c1024_ab() {
        let opts = RenderOptions::default();
        let sys = Message::system(
            "You are an autonomous coding agent operating on a multi-crate Rust repository.",
        );

        for &concurrency in &[256usize, 512, 1024] {
            let opt = Mutex::new(RenderOutputCache::new());
            let leg = Mutex::new(LegacyVecRenderCache::new(
                concurrency,
                MAX_RENDER_CACHE_BYTES,
            ));

            let mut sessions: Vec<Vec<Message>> = Vec::with_capacity(concurrency);
            let mut next_turns: Vec<Vec<Message>> = Vec::with_capacity(concurrency);
            let mut raw_exact: Vec<Vec<Json>> = Vec::with_capacity(concurrency);
            let mut raw_next: Vec<Vec<Json>> = Vec::with_capacity(concurrency);

            for s in 0..concurrency {
                // Realistic 6-message multi-turn history across 8 distinct depths (4..18).
                let depth_pairs = 1 + (s % 8);
                let mut hist = vec![sys.clone(), Message::user(format!("session-{s}-init"))];
                for t in 0..depth_pairs {
                    hist.push(Message::assistant(format!(
                        "Inspecting module {s} step {t} with detailed plan."
                    )));
                    hist.push(Message::user(format!("Tool result {s}:{t} ok")));
                }
                let (fp, mfps, ma, mc) = make_entry_parts(&hist, None, 0);
                let rendered = Arc::new(format!("rendered-session-{s}"));
                RenderOutputCache::store(
                    &opt,
                    fp,
                    mfps.clone(),
                    Arc::clone(&ma),
                    mc,
                    0,
                    None,
                    None,
                    &opts,
                    Arc::clone(&rendered),
                    None,
                    None,
                );
                LegacyVecRenderCache::store(
                    &leg, fp, mfps, ma, mc, 0, None, None, &opts, rendered, None, None,
                );

                let mut cont = hist.clone();
                cont.push(Message::assistant(format!("next-reply-{s}")));
                cont.push(Message::user(format!("next-user-{s}")));
                raw_exact.push(msgs_to_raw(&hist));
                raw_next.push(msgs_to_raw(&cont));
                sessions.push(hist);
                next_turns.push(cont);
            }

            let rounds = 4usize;
            let queries = concurrency * rounds;

            // 1. Exact lookup
            let t0 = Instant::now();
            let mut h_leg = 0usize;
            for r in 0..rounds {
                for s in 0..concurrency {
                    let idx = (s * 13 + r * 7) % concurrency;
                    if matches!(
                        LegacyVecRenderCache::lookup(&leg, &sessions[idx], None, &opts),
                        RenderCacheLookup::Exact(_)
                    ) {
                        h_leg += 1;
                    }
                }
            }
            let leg_exact_ns = t0.elapsed().as_nanos() as f64 / queries as f64;

            let t1 = Instant::now();
            let mut h_opt = 0usize;
            for r in 0..rounds {
                for s in 0..concurrency {
                    let idx = (s * 13 + r * 7) % concurrency;
                    if matches!(
                        RenderOutputCache::lookup(&opt, &sessions[idx], None, &opts),
                        RenderCacheLookup::Exact(_)
                    ) {
                        h_opt += 1;
                    }
                }
            }
            let opt_exact_ns = t1.elapsed().as_nanos() as f64 / queries as f64;
            assert_eq!(h_leg, queries);
            assert_eq!(h_opt, queries);

            // 2. Multi-turn continuation prefix lookup (shared system prompt!)
            let t2 = Instant::now();
            let mut p_leg = 0usize;
            for r in 0..rounds {
                for s in 0..concurrency {
                    let idx = (s * 17 + r * 5) % concurrency;
                    if let RenderCacheLookup::Miss { prefix_len, .. } =
                        LegacyVecRenderCache::lookup(&leg, &next_turns[idx], None, &opts)
                    {
                        p_leg += prefix_len;
                    }
                }
            }
            let leg_cont_ns = t2.elapsed().as_nanos() as f64 / queries as f64;

            let t3 = Instant::now();
            let mut p_opt = 0usize;
            for r in 0..rounds {
                for s in 0..concurrency {
                    let idx = (s * 17 + r * 5) % concurrency;
                    if let RenderCacheLookup::Miss { prefix_len, .. } =
                        RenderOutputCache::lookup(&opt, &next_turns[idx], None, &opts)
                    {
                        p_opt += prefix_len;
                    }
                }
            }
            let opt_cont_ns = t3.elapsed().as_nanos() as f64 / queries as f64;
            assert_eq!(p_leg, p_opt);

            // 3. Raw exact lookup
            let t4 = Instant::now();
            let mut re_leg = 0usize;
            for r in 0..rounds {
                for s in 0..concurrency {
                    let idx = (s * 19 + r * 3) % concurrency;
                    if LegacyVecRenderCache::lookup_raw(&leg, &raw_exact[idx], None, &opts).0 == 2 {
                        re_leg += 1;
                    }
                }
            }
            let leg_raw_exact_ns = t4.elapsed().as_nanos() as f64 / queries as f64;

            let t5 = Instant::now();
            let mut re_opt = 0usize;
            for r in 0..rounds {
                for s in 0..concurrency {
                    let idx = (s * 19 + r * 3) % concurrency;
                    if matches!(
                        raw_cache::lookup_raw(&opt, &raw_exact[idx], None, &opts, 1),
                        JinjaRawLookup::ExactRendered { .. }
                    ) {
                        re_opt += 1;
                    }
                }
            }
            let opt_raw_exact_ns = t5.elapsed().as_nanos() as f64 / queries as f64;
            assert_eq!(re_leg, queries);
            assert_eq!(re_opt, queries);

            // 4. Raw continuation prefix lookup
            let t6 = Instant::now();
            let mut rc_leg = 0usize;
            for r in 0..rounds {
                for s in 0..concurrency {
                    let idx = (s * 23 + r * 11) % concurrency;
                    rc_leg += LegacyVecRenderCache::lookup_raw(&leg, &raw_next[idx], None, &opts).1;
                }
            }
            let leg_raw_cont_ns = t6.elapsed().as_nanos() as f64 / queries as f64;

            let t7 = Instant::now();
            let mut rc_opt = 0usize;
            for r in 0..rounds {
                for s in 0..concurrency {
                    let idx = (s * 23 + r * 11) % concurrency;
                    if let JinjaRawLookup::Prefix(hit) =
                        raw_cache::lookup_raw(&opt, &raw_next[idx], None, &opts, 1)
                    {
                        rc_opt += hit.prefix_len();
                    }
                }
            }
            let opt_raw_cont_ns = t7.elapsed().as_nanos() as f64 / queries as f64;
            assert_eq!(rc_leg, rc_opt);
            black_box((h_leg, h_opt, p_leg, p_opt, re_leg, re_opt, rc_leg, rc_opt));

            eprintln!(
                "BENCH_JINJA_RENDER_CACHE C={concurrency}: \
                 exact_ns ref={leg_exact_ns:.1} opt={opt_exact_ns:.1} ({:.2}x) | \
                 cont_ns ref={leg_cont_ns:.1} opt={opt_cont_ns:.1} ({:.2}x) | \
                 raw_exact_ns ref={leg_raw_exact_ns:.1} opt={opt_raw_exact_ns:.1} ({:.2}x) | \
                 raw_cont_ns ref={leg_raw_cont_ns:.1} opt={opt_raw_cont_ns:.1} ({:.2}x)",
                leg_exact_ns / opt_exact_ns,
                leg_cont_ns / opt_cont_ns,
                leg_raw_exact_ns / opt_raw_exact_ns,
                leg_raw_cont_ns / opt_raw_cont_ns,
            );
        }

        // 5. Retention check under C512 active sessions + 15% cold churn (cap=128 vs cap=1024 SLRU).
        let active = 512usize;
        let cold_burst = 128usize;
        let leg128 = Mutex::new(LegacyVecRenderCache::new(128, 128 * 1024 * 1024));
        let slru = Mutex::new(RenderOutputCache::new());
        let mut warm: Vec<Vec<Message>> = Vec::with_capacity(active);
        for s in 0..active {
            let mut h = vec![sys.clone(), Message::user(format!("w-{s}-0"))];
            let (fp0, mfps0, ma0, mc0) = make_entry_parts(&h, None, 0);
            LegacyVecRenderCache::store(
                &leg128,
                fp0,
                mfps0,
                ma0,
                mc0,
                0,
                None,
                None,
                &opts,
                Arc::new("0".into()),
                None,
                None,
            );
            store_turn(&slru, &h, &opts, "0");
            h.push(Message::assistant(format!("a-{s}-0")));
            h.push(Message::user(format!("w-{s}-1")));
            let (fp1, mfps1, ma1, mc1) = make_entry_parts(&h, None, 0);
            LegacyVecRenderCache::store(
                &leg128,
                fp1,
                mfps1,
                ma1,
                mc1,
                0,
                None,
                None,
                &opts,
                Arc::new("1".into()),
                None,
                None,
            );
            store_turn(&slru, &h, &opts, "1");
            warm.push(h);
        }
        for c in 0..cold_burst {
            let h = vec![sys.clone(), Message::user(format!("cold-{c}"))];
            let (fp, mfps, ma, mc) = make_entry_parts(&h, None, 0);
            LegacyVecRenderCache::store(
                &leg128,
                fp,
                mfps,
                ma,
                mc,
                0,
                None,
                None,
                &opts,
                Arc::new("c".into()),
                None,
                None,
            );
            store_turn(&slru, &h, &opts, "c");
        }
        let leg_hits = warm
            .iter()
            .filter(|h| {
                matches!(
                    LegacyVecRenderCache::lookup(&leg128, h, None, &opts),
                    RenderCacheLookup::Exact(_)
                )
            })
            .count();
        let slru_hits = warm
            .iter()
            .filter(|h| {
                matches!(
                    RenderOutputCache::lookup(&slru, h, None, &opts),
                    RenderCacheLookup::Exact(_)
                )
            })
            .count();
        eprintln!(
            "BENCH_JINJA_CHURN_RETENTION C512+128cold: legacy_cap128={leg_hits}/{active} ({:.1}%) | slru_cap1024={slru_hits}/{active} ({:.1}%)",
            100.0 * leg_hits as f64 / active as f64,
            100.0 * slru_hits as f64 / active as f64,
        );
        assert_eq!(slru_hits, active);
    }
}
