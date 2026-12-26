//! Admission-time token reuse for a re-sent conversation.
//!
//! Every agent turn re-sends the whole conversation, so the rendered prompt is
//! the previous turn's render plus the bytes the turn appended. A full BPE pass
//! over it costs ~2.5 us/token on the ticket's host class (0.42-1.13 s at
//! 164k-450k tokens) and is 40-75 % of a quiet cache hit's TTFT
//! (`david/ember#360`, `docs/454-admitfast-suffix-tokenize.md`). This module
//! keeps the last few renders' ids and re-tokenizes only the bytes past a safe
//! cut.
//!
//! # Why a cut is exact
//!
//! [`ember_core::Tokenizer::encode_prompt`] encodes every segment between
//! special-token ranges on its own: the pre-tokenizer regex and the merge table
//! never see two segments at once, and each range contributes exactly one
//! added-vocabulary id. A *segment edge* — `0`, a range start or end, or the
//! end of the text — is therefore a place where the encoding concatenates.
//! Inside a plain segment the pre-tokenizer splits the text into pieces and
//! every piece is encoded on its own, so a *piece boundary* is a cut too. Both
//! kinds are [`ember_core::Tokenizer::prompt_cut_offsets`]; the ids of the
//! pieces before a cut followed by
//! [`ember_core::Tokenizer::encode_prompt_from`]'s ids are exactly the full
//! encode.
//!
//! The piece boundary matters for the shape where a turn appends a second user
//! message with no assistant reply: the DeepSeek renderer merges consecutive
//! user messages into one plain segment, so the previous turn's body no longer
//! ends at a segment edge. Cutting only at segment edges would re-encode the
//! whole conversation for a `\n\n`-separated pair of user messages; the piece
//! boundary at the old body's last word reuses it.
//!
//! Reuse additionally requires that the new render agrees with the cached one
//! up to the cut: the same bytes and the same special-range table for every
//! range that ends at or before it. A mismatch (a changed system prompt, a new
//! tool declaration, a different reasoning mode) only shortens the cut or
//! falls back to a full encode; it can never change an id. The identity tests
//! pin that over the `david/ember#412` golden prompts and over pseudo-random
//! cuts (`prompt_token_cache::tests`).
//!
//! The cache is keyed by content, not by a session id: the HTTP contract has
//! no session key, and a byte-identical prefix encodes identically whoever sent
//! it. Entries are an LRU so an interleaved fleet keeps a few live
//! conversations resident and a parked one costs no bytes. A hit *keeps* the
//! render it matched: in a fleet every render shares at least the leading BOS
//! and system markers, so a hit is often another session's render. Removing
//! the match to insert this render would evict that session's live prefix, and
//! because every following render starts with the same shared bytes the ring
//! would never hold more than one entry (`david/ember#455` follow-up,
//! `docs/477-admitfast-token-cache-retention.md`). The count and byte caps in
//! [`PromptTokenCache::store`] still bound the ring.
//!
//! The same entry also carries the session block chain once an admission has
//! built it ([`PromptTokenCache::chain_for`]), so a later turn hashes only the
//! blocks it appended instead of the whole prompt.
//!
//! A separate bounded ring keeps the **rendered** prefix of recent turns. A
//! conversation that extends a cached render continues from its bytes instead
//! of walking the covered messages through the encoder again; only the
//! appended messages are rendered, then the token cache above encodes only the
//! bytes past the proven cut. The render ring is best-effort and keyed on the
//! messages plus every render option that changes bytes: a miss renders in
//! full and can never change an id.

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;
#[cfg(test)]
use std::sync::Mutex;

#[cfg(test)]
use ember_core::dsml::RenderedPrompt;
use ember_core::dsml::BUILTIN_ASSISTANT_MARKER;
use ember_core::{Message, Tokenizer};

use crate::session_cache::BlockChain;

mod chain_seed;
mod chunked;
mod continuation;
mod plain_cache;
mod raw_match;
pub(crate) mod shared_system;
mod slru;

use chunked::ChunkedMessages;
pub(crate) use chunked::{ChunkedRanges, ChunkedText};
pub(crate) use continuation::ContinuationHint;
use continuation::{ContinuedEncode, EncodedPrompt};
pub(crate) use plain_cache::PlainProvenance;
pub(crate) use raw_match::{RenderTools, SharedRenderedPrefix, SharedRenderedPrompt, StoredRender};
use slru::{EntryIndices, RenderIndices, SlotId, SlruRing};

/// Renders kept resident across the shared process-wide cache (`RankWorld`
/// shares one `PromptTokenCache` across all TP/DP ranks). Sized to 4,096 slots
/// so C1024/C2048 fleets (up to 2,624 replicated traces) do not evict live
/// sessions or invalidate `RawRenderHandle::Dsml` weak handles. The byte caps
/// below still bound long-context host memory.
const ENTRIES: usize = 4096;

/// Approximate host bytes of ids, rendered text and the two index tables across
/// the process-wide shared token cache (2 GiB for C1024/C2048 wide fleets).
/// Each entry retains structural segment edges across the whole prompt plus
/// piece edges only for the final plain segment before its generation header.
pub(crate) const MAX_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Approximate host bytes for the process-wide shared rendered-prefix ring
/// (1 GiB for C1024/C2048 wide fleets). Identical `RenderKey` / tool-schema
/// trees are interned via `Arc<RenderKey>` so concurrent coding agents sharing
/// one tool specification charge the schema once.
pub(crate) const RENDER_BYTES: usize = 1024 * 1024 * 1024;
/// Worst-case bounded host heap of the process-wide shared token cache
/// (`MAX_BYTES` ids/structural entries + `RENDER_BYTES` rendered prefixes).
/// Charged once per world by the auto Host-NUMA VMM sizer headroom.
pub(crate) const HOST_CACHE_CEILING_BYTES: usize = MAX_BYTES + RENDER_BYTES;

/// Admission-time reuse counters, for tests and the `EMBER_TRACE_BATCH` line.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TokenReuseStats {
    /// Requests whose cut was past byte 0.
    pub hits: u64,
    /// Requests that ran a full encode.
    pub misses: u64,
    /// Ids taken from a cached prefix.
    pub reused_tokens: u64,
    /// Ids the tokenizer actually produced this process.
    pub encoded_tokens: u64,
    /// Requests whose render started from a cached rendered prefix. A prefix
    /// the encoder refuses is not counted; the caller renders in full.
    pub render_hits: u64,
    /// Rendered prefix bytes those continuations covered.
    pub render_reused_bytes: u64,
}

/// Live host-byte accounting for one shared [`PromptTokenCache`].
///
/// Exposed so `/metrics` can report the bounded host-cache ceilings alongside
/// the two-tier VMM pool gauges. `total_bytes` covers resident token/render
/// entries plus interned render keys; `limit_bytes` is the configured byte
/// budget the cache evicts against.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PromptTokenCacheBytes {
    pub(crate) total_bytes: u64,
    pub(crate) limit_bytes: u64,
}

/// The render inputs a cached prefix is reused under.
///
/// The encoder's output depends on these options in addition to the covered
/// messages, so a cached prefix is valid only when every field matches. Tools
/// are the declarations the render actually wrote (the caller filters a named
/// `tool_choice`); `None` and an empty list both write no tool block and are
/// stored as an empty vector.
#[derive(Debug, Clone)]
pub(crate) struct RenderKey<'a> {
    pub(crate) thinking: bool,
    pub(crate) drop_thinking: bool,
    pub(crate) effort: Option<String>,
    pub(crate) tool_choice_required: bool,
    pub(crate) response_format: Option<serde_json::Value>,
    pub(crate) tools: RenderTools<'a>,
}

impl RenderKey<'_> {
    fn into_stored(self) -> RenderKey<'static> {
        RenderKey {
            tools: self.tools.into_shared(),
            ..self
        }
    }
}

/// A cached render a new admission can append to.
pub(crate) struct RenderHit<'a> {
    /// Only the immutable request key compared during this lookup may label
    /// its continuation. A weak pointer doesn't prolong the cache's charge
    /// if an interleaved request evicts the parent before this store.
    request_key: &'a RenderKey<'a>,
    interned_key: std::sync::Weak<RenderKey<'static>>,
    key_hash: u64,
    pub(crate) prefix: Arc<SharedRenderedPrefix>,
    /// The positive conversation index the continuation renders from; see
    /// [`ember_core::dsml::RenderedPrefix::start`].
    pub(crate) start: usize,
    /// The number of converted messages the prefix covers. It differs from
    /// `start` when the case inserted a leading system turn.
    pub(crate) covered: usize,
    /// The role of the last message the prefix covers, for the adjacent-user
    /// merge boundary.
    pub(crate) last_role: String,
    /// Resident token-cache IDs of the parent turn when attached, enabling O(1)
    /// provenance-linked continuation lookup without full-prompt `best_cut`.
    parent_ids: Option<std::sync::Weak<Vec<u32>>>,
    shared_system_tokens: Option<Arc<shared_system::SharedSystemTokens>>,
    is_shared_system: bool,
}

impl RenderHit<'_> {
    pub(crate) fn continuation_hint(&self) -> Option<ContinuationHint> {
        if let Some(sys) = self.shared_system_tokens.as_ref() {
            return Some(ContinuationHint::SharedSystem(Arc::clone(sys)));
        }
        let parent_ids = self.parent_ids.as_ref()?;
        Some(ContinuationHint::Parent {
            parent_ids: parent_ids.clone(),
            prefix_bytes: self.prefix.text_len(),
            prefix_ranges: self.prefix.ranges_len(),
        })
    }
}

pub(crate) enum RenderStore<'a> {
    Full(RenderKey<'a>),
    Continued(&'a RenderHit<'a>),
}

/// Cached tokenization attached to a [`RenderEntry`] after the first rank
/// finishes `PromptTokenCache::encode_shared` for that exact render.
///
/// Sibling TP ranks arriving for the same turn reuse the `Arc<Vec<u32>>` and
/// replay/system token indices directly without reconstructing the full
/// rendered `String` or scanning `best_cut`.
#[derive(Clone)]
pub(crate) struct ExactTokenized {
    pub(crate) ids: Arc<Vec<u32>>,
    pub(crate) replay_tokens: usize,
    pub(crate) leading_system_tokens: Option<usize>,
    pub(crate) shared_context_tokens: Option<usize>,
    pub(crate) continues_marker: bool,
    pub(crate) max_id: u32,
}

/// Outcome of [`PromptTokenCache::render_lookup`].
pub(crate) enum RenderLookup<'a> {
    /// Exact match on messages + key + generation prompt with tokenization
    /// already attached by an earlier rank.
    ExactTokenized(ExactTokenized),
    /// Exact match on messages + key + generation prompt before tokenization
    /// has been attached: skips `render_prompt` and duplicate `store_render`.
    ExactRendered {
        rendered: SharedRenderedPrompt,
        prefix: Arc<SharedRenderedPrefix>,
    },
    /// Strict-prefix match: caller renders only the appended suffix.
    Prefix(RenderHit<'a>),
    Miss,
}

/// One converted message stored inside the render ring, paired with the exact
/// raw JSON strings of any string-encoded `tool_calls[].function.arguments`
/// and its precomputed approximate host byte charge.
pub(crate) struct CachedMessage {
    pub(crate) message: Message,
    pub(crate) raw_tool_args: Vec<Option<Box<str>>>,
    pub(crate) bytes: usize,
}

impl CachedMessage {
    fn from_message(message: Message) -> Self {
        let bytes = message_bytes(&message);
        Self {
            message,
            raw_tool_args: Vec::new(),
            bytes,
        }
    }

    fn with_raw_args(message: Message, raw_tool_args: Vec<Option<Box<str>>>) -> Self {
        let raw_bytes: usize = raw_tool_args
            .iter()
            .map(|opt| std::mem::size_of::<Option<Box<str>>>() + opt.as_deref().map_or(0, str::len))
            .sum();
        let bytes = message_bytes(&message) + raw_bytes;
        Self {
            message,
            raw_tool_args,
            bytes,
        }
    }
}

/// A cached render matched directly against raw request JSON messages before
/// full `Message` conversion.
pub(crate) struct RawRenderHit<'a> {
    pub(crate) hit: RenderHit<'a>,
    pub(crate) prefix_messages: ChunkedMessages,
    pub(crate) prefix_msg_bytes: usize,
    pub(crate) prefix_has_tool_history: bool,
    pub(crate) prefix_has_assistant: bool,
    pub(crate) prefix_leading_systems: usize,
    pub(crate) prefix_all_leading_system: bool,
    pub(crate) prefix_first_is_system: bool,
}

impl RawRenderHit<'_> {
    pub(crate) fn prefix(&self) -> &Arc<SharedRenderedPrefix> {
        &self.hit.prefix
    }

    pub(crate) fn start(&self) -> usize {
        self.hit.start
    }

    pub(crate) fn covered(&self) -> usize {
        self.hit.covered
    }

    pub(crate) fn last_role(&self) -> &str {
        &self.hit.last_role
    }
}

/// Outcome of [`PromptTokenCache::render_lookup_raw`].
pub(crate) enum RawRenderLookup<'a> {
    ExactTokenized {
        tokenized: ExactTokenized,
        shared_first_turn: bool,
        first_turn_no_assistant: bool,
    },
    ExactRendered {
        rendered: SharedRenderedPrompt,
        prefix: Arc<SharedRenderedPrefix>,
        shared_first_turn: bool,
        first_turn_no_assistant: bool,
    },
    Prefix(RawRenderHit<'a>),
    Miss,
}

/// The short generation-prompt tail immediately following `prefix.text` (from
/// `cut = replay_end - BUILTIN_ASSISTANT_MARKER.len()` to the end of
/// `rendered.text`). Storing this ~40-80 B tail alongside `prefix` lets exact
/// same-turn hits reconstruct the bit-exact [`RenderedPrompt`] without doubling
/// resident render-ring memory.
#[derive(Clone, PartialEq, Eq)]
struct RenderedTail {
    text: String,
    special_ranges: Vec<Range<usize>>,
    replay_end: usize,
    leading_system_end: Option<usize>,
    shared_context_end: Option<usize>,
    continues_marker: bool,
}

struct InternedKey {
    hash: u64,
    tool_count: usize,
    bytes: usize,
    key: std::sync::Weak<RenderKey<'static>>,
}

struct RenderEntry {
    /// The converted messages this prefix was rendered from, chunk-shared
    /// across turn continuations so storing turn N+1 appends only suffix
    /// messages without cloning earlier turns or rescanning their weights.
    messages: ChunkedMessages,
    /// Inline length of `messages` so `render_lookup` / `render_prefix` reject
    /// non-matching entries without dereferencing `messages`.
    msg_len: usize,
    /// Precomputed byte weight of `messages` for O(suffix) continuation stores.
    msg_bytes: usize,
    /// Inline byte length and 64-byte tail fingerprint of the last covered
    /// message's `content` so lookups reject diverging sessions in O(1)
    /// without heap pointer chases.
    tail_content_len: usize,
    tail_content_hash: u64,
    key: Arc<RenderKey<'static>>,
    key_hash: u64,
    /// The continuation index this prefix was stored with; see
    /// [`RenderHit::start`].
    start: usize,
    has_tool_history: bool,
    has_assistant: bool,
    leading_systems: usize,
    all_leading_system: bool,
    prefix: Arc<SharedRenderedPrefix>,
    system_prefix: Option<std::sync::Weak<SharedRenderedPrefix>>,
    tail: RenderedTail,
    tokenized: Option<ExactTokenized>,
    /// Entry-local bytes (`messages` + `prefix` + `tail`); shared `RenderKey`
    /// bytes are tracked once per unique live interned key in
    /// `PromptTokenCache`.
    bytes: usize,
    /// True once this entry was entered by a real multi-turn continuation or
    /// re-hit, protecting active sessions from continuous cold-arrival churn.
    protected: bool,
}

#[inline]
fn hash_tail64(bytes: &[u8]) -> u64 {
    let start = bytes.len().saturating_sub(64);
    xxhash_rust::xxh3::xxh3_64(&bytes[start..])
}

#[inline]
fn hash_ids_tail(ids: &[u32]) -> u64 {
    let start = ids.len().saturating_sub(16);
    let tail = &ids[start..];
    let mut buf = [0u8; 64];
    for (dst, &id) in buf.chunks_exact_mut(4).zip(tail) {
        dst.copy_from_slice(&id.to_le_bytes());
    }
    xxhash_rust::xxh3::xxh3_64(&buf[..tail.len() * 4])
}

fn render_key_bytes(key: &RenderKey<'_>) -> usize {
    key.effort.as_ref().map_or(0, String::len)
        + key.response_format.as_ref().map_or(0, json_bytes)
        + key.tools.iter().map(json_bytes).sum::<usize>()
}

// DSML writes object fields in iteration order. serde_json's equality ignores
// that order, including for objects nested inside arrays. Signed float zero
// also compares equal but has two different serialized representations.
pub(crate) fn same_json(a: &serde_json::Value, b: &serde_json::Value) -> bool {
    use serde_json::Value;
    match (a, b) {
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|((ka, va), (kb, vb))| ka == kb && same_json(va, vb))
        }
        (Value::Array(a), Value::Array(b)) => same_json_slice(a, b),
        (Value::Number(a), Value::Number(b)) if a.is_f64() && b.is_f64() => {
            a.as_f64().map(f64::to_bits) == b.as_f64().map(f64::to_bits)
        }
        _ => a == b,
    }
}

fn same_json_slice(a: &[serde_json::Value], b: &[serde_json::Value]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_json(a, b))
}

impl PartialEq for RenderKey<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.thinking == other.thinking
            && self.drop_thinking == other.drop_thinking
            && self.effort == other.effort
            && self.tool_choice_required == other.tool_choice_required
            && match (&self.response_format, &other.response_format) {
                (Some(a), Some(b)) => same_json(a, b),
                (None, None) => true,
                _ => false,
            }
            && (self.tools.ptr_eq(&other.tools)
                || same_json_slice(self.tools.as_slice(), other.tools.as_slice()))
    }
}

fn same_message(a: &Message, b: &Message) -> bool {
    a.role == b.role
        && a.content == b.content
        && a.reasoning == b.reasoning
        && a.tool_call_id == b.tool_call_id
        && a.tool_calls.len() == b.tool_calls.len()
        && a.tool_calls
            .iter()
            .zip(&b.tool_calls)
            .all(|(a, b)| a.id == b.id && a.name == b.name && same_json(&a.arguments, &b.arguments))
}

fn hash_json_value(value: &serde_json::Value, hasher: &mut impl std::hash::Hasher) {
    use std::hash::Hash as _;
    match value {
        serde_json::Value::Null => hasher.write_u8(0),
        serde_json::Value::Bool(b) => {
            hasher.write_u8(1);
            b.hash(hasher);
        }
        serde_json::Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                hasher.write_u8(2);
                hasher.write_u64(u);
            } else if let Some(i) = n.as_i64() {
                hasher.write_u8(3);
                hasher.write_i64(i);
            } else if let Some(f) = n.as_f64() {
                hasher.write_u8(4);
                hasher.write_u64(f.to_bits());
            }
        }
        serde_json::Value::String(s) => {
            hasher.write_u8(5);
            s.hash(hasher);
        }
        serde_json::Value::Array(items) => {
            hasher.write_u8(6);
            hasher.write_usize(items.len());
            for item in items {
                hash_json_value(item, hasher);
            }
        }
        serde_json::Value::Object(map) => {
            hasher.write_u8(7);
            hasher.write_usize(map.len());
            for (k, v) in map {
                k.hash(hasher);
                hash_json_value(v, hasher);
            }
        }
    }
}

fn hash_render_key(key: &RenderKey<'_>) -> u64 {
    use std::hash::{Hash as _, Hasher as _};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    key.thinking.hash(&mut hasher);
    key.drop_thinking.hash(&mut hasher);
    key.effort.hash(&mut hasher);
    key.tool_choice_required.hash(&mut hasher);
    match &key.response_format {
        Some(v) => {
            hasher.write_u8(1);
            hash_json_value(v, &mut hasher);
        }
        None => hasher.write_u8(0),
    }
    hasher.write_usize(key.tools.len());
    for tool in key.tools.iter() {
        hash_json_value(tool, &mut hasher);
    }
    hasher.finish()
}

struct RenderMeta {
    msg_bytes: usize,
    has_tool_history: bool,
    has_assistant: bool,
    leading_systems: usize,
    all_leading_system: bool,
}

impl RenderEntry {
    fn new(
        messages: ChunkedMessages,
        meta: Option<RenderMeta>,
        key: Arc<RenderKey<'static>>,
        key_hash: u64,
        start: usize,
        prefix: SharedRenderedPrefix,
        tail: RenderedTail,
    ) -> Self {
        let msg_len = messages.len();
        let (tail_content_len, tail_content_hash) = messages.last().map_or((0, 0), |last| {
            (
                last.message.content.len(),
                hash_tail64(last.message.content.as_bytes()),
            )
        });
        let meta = meta.unwrap_or_else(|| {
            let mut msg_bytes = 0usize;
            let mut has_tool_history = false;
            let mut has_assistant = false;
            let mut leading_systems = 0usize;
            let mut still_system = true;
            messages.for_each(|m| {
                msg_bytes = msg_bytes.saturating_add(m.bytes);
                let role = m.message.role.as_str();
                if still_system && role == "system" {
                    leading_systems += 1;
                } else {
                    still_system = false;
                }
                if role == "assistant" {
                    has_assistant = true;
                }
                if role == "tool" || !m.message.tool_calls.is_empty() {
                    has_tool_history = true;
                }
            });
            RenderMeta {
                msg_bytes,
                has_tool_history,
                has_assistant,
                leading_systems,
                all_leading_system: still_system,
            }
        });
        let bytes = meta.msg_bytes
            + prefix.text_len()
            + prefix.ranges_len() * std::mem::size_of::<Range<usize>>()
            + tail.text.len()
            + tail.special_ranges.len() * std::mem::size_of::<Range<usize>>();
        Self {
            has_tool_history: meta.has_tool_history,
            has_assistant: meta.has_assistant,
            leading_systems: meta.leading_systems,
            all_leading_system: meta.all_leading_system,
            messages,
            msg_len,
            msg_bytes: meta.msg_bytes,
            tail_content_len,
            tail_content_hash,
            key,
            key_hash,
            start,
            prefix: Arc::new(prefix),
            system_prefix: None,
            tail,
            tokenized: None,
            bytes,
            protected: false,
        }
    }

    #[inline]
    fn shared_first_turn(&self) -> bool {
        !self.has_assistant && self.leading_systems >= 2
    }

    #[inline]
    fn first_turn_no_assistant(&self) -> bool {
        !self.has_assistant
    }

    fn full_text_len(&self) -> usize {
        self.prefix.text_len() + self.tail.text.len()
    }

    fn reconstruct_prompt(&self) -> SharedRenderedPrompt {
        SharedRenderedPrompt {
            text: self.prefix.full_text.clone(),
            special_ranges: self.prefix.full_ranges.clone(),
            replay_end: Some(self.tail.replay_end),
            leading_system_end: self.tail.leading_system_end,
            shared_context_end: self.tail.shared_context_end,
            continues_marker: self.tail.continues_marker,
            continued_from: None,
        }
    }
}

/// Approximate host bytes of one converted message, including its heap strings
/// and tool arguments. The cap is approximate by design; this only has to be
/// close enough that a long conversation is not silently given a large ring.
fn message_bytes(message: &Message) -> usize {
    std::mem::size_of::<Message>()
        + message.role.len()
        + message.content.len()
        + message.reasoning.as_ref().map_or(0, String::len)
        + message.tool_call_id.as_ref().map_or(0, String::len)
        + message
            .tool_calls
            .iter()
            .map(|call| {
                std::mem::size_of::<ember_core::chat::ToolCallMessage>()
                    + call.id.as_ref().map_or(0, String::len)
                    + call.name.len()
                    + json_bytes(&call.arguments)
            })
            .sum::<usize>()
}

pub(crate) fn json_bytes(value: &serde_json::Value) -> usize {
    std::mem::size_of::<serde_json::Value>()
        + match value {
            serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {
                0
            }
            serde_json::Value::String(text) => text.len(),
            serde_json::Value::Array(items) => items.iter().map(json_bytes).sum(),
            serde_json::Value::Object(fields) => fields
                .iter()
                .map(|(name, value)| std::mem::size_of::<String>() + name.len() + json_bytes(value))
                .sum(),
        }
}

/// A chain and the whole-block prefix proven to match this entry's ids.
/// A divergent sibling can keep the same allocation without claiming any
/// of its hashes beyond `covered`, even if both renders have equal length.
struct ChainSeed {
    chain: Arc<BlockChain>,
    covered: usize,
}

/// A world shares one tokenization, but each rank's mapped weights can give
/// that render a different hash domain. Never use a seed across domains.
#[derive(Default)]
struct ChainSeeds {
    latest: Option<ChainSeed>,
    peers: Vec<ChainSeed>,
}

impl ChainSeeds {
    fn iter(&self) -> impl Iterator<Item = &ChainSeed> {
        self.latest.iter().chain(&self.peers)
    }

    fn matching(&self, width: usize, domain: [u8; 32]) -> Option<&ChainSeed> {
        self.iter()
            .find(|s| s.chain.block_tokens() == width && s.chain.domain() == domain)
    }

    fn attach(&mut self, seed: ChainSeed, ranks: usize, id_bytes: usize) {
        let matches = |s: &ChainSeed| {
            s.chain.block_tokens() == seed.chain.block_tokens()
                && s.chain.domain() == seed.chain.domain()
        };
        if self.latest.as_ref().is_some_and(matches) {
            self.latest = Some(seed);
            return;
        }
        if let Some(index) = self.peers.iter().position(matches) {
            self.peers.remove(index);
        }
        let Some(previous) = self.latest.replace(seed) else {
            return;
        };
        // Keep the historical single seed even on narrow pages. Additional
        // chain allocations together may cost at most the entry's ID bytes,
        // including when a fork inherits a much larger source allocation.
        // This never changes token-ring admission, charging or eviction.
        if ranks > 1 && previous.chain.metadata_bytes() <= id_bytes / (ranks - 1) {
            if self.peers.len() == ranks - 1 {
                self.peers.remove(0);
            }
            self.peers.push(previous);
        }
    }
}

struct Entry {
    text: ChunkedText,
    ranges: ChunkedRanges,
    /// Shared with the admitted request; the ring never mutates these IDs.
    ids: Arc<Vec<u32>>,
    /// `(byte offset, token index)` at every structural segment edge of `text`
    /// plus every pre-tokenizer piece boundary inside the final plain segment
    /// before the generation header.
    edges: Arc<Vec<(usize, usize)>>,
    /// Byte offset at or past which a later render reproduces this entry's
    /// entire reusable conversation body (the start of the trailing assistant
    /// header, or `text.len()` when no header was marked). A hit at or past
    /// this cut whose text is at least as long losslessly supersedes this
    /// entry so a single fast session cannot fill the ring with stale turns
    /// and evict slower peers.
    supersede_cut: usize,
    /// Inline 64-byte tail fingerprint of `text[..supersede_cut]` so `best_cut`
    /// can locate a continuing session's previous turn before scanning peers.
    supersede_tail_hash: u64,
    /// Inline tail fingerprint of `ids` so `chain_for` skips non-matching
    /// entries without dereferencing `ids`.
    ids_tail_hash: u64,
    /// Inline 64-byte tail fingerprint of the full `text`, used by
    /// `encode_plain_shared` for O(1) exact-hit matching across TP ranks.
    full_tail_hash: u64,
    /// True when populated by plain `Tokenizer::encode` caching (`ranges` are
    /// the exact added-token matches from `scan_added_ranges_from`), false for
    /// explicit-control-range (`encode_prompt`) entries.
    plain_added: bool,
    /// Start byte of this entry's final plain tail segment (`tail_start <=
    /// supersede_cut`); every edge strictly below `tail_start` is guaranteed
    /// structural.
    tail_start: usize,
    /// Largest token ID across `ids` (`0` when empty), enabling O(1) vocabulary
    /// validation on returning turns.
    max_id: u32,
    /// Token count at `supersede_cut`, and largest token ID in
    /// `ids[..supersede_tokens]`, so continuations update `max_id` in
    /// O(suffix_len) without rescanning historical prefix tokens.
    supersede_tokens: usize,
    supersede_max_id: u32,
    /// Built on admission, or inherited up to a verified restart point.
    chains: ChainSeeds,
    bytes: usize,
    /// True once this entry superseded a previous turn or received an exact
    /// cache hit, protecting returning users from continuous cold churn.
    protected: bool,
    /// Monotonic `PromptTokenCache::insertions` stamp assigned whenever this
    /// entry enters the front of either SLRU deque so `recent_entries_since`
    /// scans only entries placed at a deque front after a concurrent lookup.
    front_seq: u64,
}

impl Entry {
    #[allow(clippy::too_many_arguments)]
    fn new(
        text: ChunkedText,
        ranges: ChunkedRanges,
        ids: Vec<u32>,
        edges: Vec<(usize, usize)>,
        supersede_cut: usize,
        tail_start: usize,
        max_id: u32,
        supersede_tokens: usize,
        supersede_max_id: u32,
        chains: ChainSeeds,
    ) -> Self {
        Self::build(
            text,
            ranges,
            ids,
            edges,
            supersede_cut,
            tail_start,
            max_id,
            supersede_tokens,
            supersede_max_id,
            chains,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        text: ChunkedText,
        ranges: ChunkedRanges,
        ids: Vec<u32>,
        edges: Vec<(usize, usize)>,
        supersede_cut: usize,
        tail_start: usize,
        max_id: u32,
        supersede_tokens: usize,
        supersede_max_id: u32,
        chains: ChainSeeds,
        plain_added: bool,
    ) -> Self {
        let supersede_tail_hash = text.tail_hash64(supersede_cut);
        let full_tail_hash = text.tail_hash64(text.len());
        let ids_tail_hash = hash_ids_tail(&ids);
        let bytes = text.len()
            + ids.len() * std::mem::size_of::<u32>()
            + ranges.len() * std::mem::size_of::<Range<usize>>()
            + edges.len() * std::mem::size_of::<(usize, usize)>();
        Self {
            text,
            ranges,
            ids: Arc::new(ids),
            edges: Arc::new(edges),
            supersede_cut,
            supersede_tail_hash,
            ids_tail_hash,
            full_tail_hash,
            plain_added,
            tail_start,
            max_id,
            supersede_tokens,
            supersede_max_id,
            chains,
            bytes,
            protected: false,
            front_seq: 0,
        }
    }
}

/// Byte offset before the trailing generation header (the supersede threshold
/// and end of the tail plain segment) and the start byte of that tail plain
/// segment. Earlier turns can only diverge or be resumed at structural special
/// boundaries; only a consecutive user turn with no assistant reply cuts at a
/// piece boundary inside the final plain segment before the assistant header.
fn tail_edge_window(text: &ChunkedText, ranges: &ChunkedRanges, boundary: usize) -> (usize, usize) {
    let body_end = if boundary > 0 && text.ends_with_at(boundary, BUILTIN_ASSISTANT_MARKER) {
        boundary - BUILTIN_ASSISTANT_MARKER.len()
    } else if boundary > 0 {
        boundary.min(text.len())
    } else {
        text.len()
    };
    let tail_start = match ranges.rfind_end_le(body_end) {
        Some(range) if range.end == body_end => body_end,
        Some(range) => range.end,
        None => 0,
    };
    (body_end, tail_start)
}

/// Longest usable cut, and the byte LCP upper bound from its search.
struct Cut {
    winner: (SlotId, usize, usize),
    structural: Vec<usize>,
    longest_lcp: usize,
}

/// An owned proof for a suffix encode. Only the immutable ids and compact
/// edges need to survive eviction; resolve queries inside the prefix before
/// releasing the render and its range table.
struct PrefixHit {
    cut: Cut,
    ids: Arc<Vec<u32>>,
    edges: Arc<Vec<(usize, usize)>>,
    boundary_at: Option<usize>,
    leading_at: Option<usize>,
    insertions: u64,
    parent_supersede_tokens: usize,
    parent_supersede_max_id: u32,
    direct: Option<continuation::DirectHitInfo>,
}

#[cfg(test)]
type Tokenized<T> = (T, usize, Option<usize>);
type TokenizedMeta<T> = (T, usize, Option<usize>, u32);

/// The last few rendered prompts, organized in a 2-tier O(1) SLRU ring
/// (protected returning sessions first, probationary cold arrivals second).
pub struct PromptTokenCache {
    id: u64,
    entries: SlruRing<Entry>,
    entry_indices: EntryIndices,
    entries_bytes: usize,
    entries_protected: usize,
    entries_protected_bytes: usize,
    /// Monotonic sequence bumped whenever an entry enters the front of either
    /// SLRU tier; both tiers stay strictly decreasing in `Entry::front_seq` so
    /// `recent_entries_since` visits every entry inserted since a lookup.
    insertions: u64,
    /// For any two distinct residents, their byte LCP lies in this inclusive
    /// interval. Bounds may be loose after eviction; neither certifies range
    /// agreement. A singleton uses its length as the lower bound.
    shared_bytes: usize,
    peer_lcp_upper: usize,
    max_entries: usize,
    max_bytes: usize,
    chain_ranks: usize,
    hits: u64,
    misses: u64,
    reused_tokens: u64,
    encoded_tokens: u64,
    /// Rendered prefixes a later admission can continue, in a 2-tier O(1) SLRU ring.
    render: SlruRing<RenderEntry>,
    render_indices: RenderIndices,
    render_bytes: usize,
    render_protected: usize,
    render_protected_bytes: usize,
    render_max_entries: usize,
    render_max_bytes: usize,
    /// Deduplicated live `RenderKey` instances so identical tool schemas
    /// across concurrent sessions share one allocation and byte charge.
    interned_keys: Vec<InternedKey>,
    interned_key_bytes: usize,
    shared_systems: Vec<shared_system::SharedSystemEntry>,
    render_hits: u64,
    render_reused_bytes: u64,
}

impl Default for PromptTokenCache {
    fn default() -> Self {
        Self::new()
    }
}

impl PromptTokenCache {
    #[must_use]
    pub fn new() -> Self {
        Self::with_limits(ENTRIES, MAX_BYTES)
    }

    pub(crate) fn for_world(degree: usize) -> Self {
        Self {
            chain_ranks: degree.max(1),
            ..Self::new()
        }
    }

    fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            id: plain_cache::next_cache_id(),
            entries: SlruRing::new(),
            entry_indices: EntryIndices::default(),
            entries_bytes: 0,
            entries_protected: 0,
            entries_protected_bytes: 0,
            insertions: 0,
            shared_bytes: 0,
            peer_lcp_upper: 0,
            max_entries,
            max_bytes,
            chain_ranks: 1,
            hits: 0,
            misses: 0,
            reused_tokens: 0,
            encoded_tokens: 0,
            render: SlruRing::new(),
            render_indices: RenderIndices::default(),
            render_bytes: 0,
            render_protected: 0,
            render_protected_bytes: 0,
            render_max_entries: max_entries,
            render_max_bytes: RENDER_BYTES,
            interned_keys: Vec::new(),
            interned_key_bytes: 0,
            shared_systems: Vec::new(),
            render_hits: 0,
            render_reused_bytes: 0,
        }
    }

    #[cfg(test)]
    fn with_render_limits(render_max_entries: usize, render_max_bytes: usize) -> Self {
        let mut cache = Self::new();
        cache.render_max_entries = render_max_entries;
        cache.render_max_bytes = render_max_bytes;
        cache
    }

    fn prune_interned_keys(&mut self) {
        let mut live_bytes = 0usize;
        self.interned_keys.retain(|entry| {
            let alive = entry.key.strong_count() > 0;
            if alive {
                live_bytes = live_bytes.saturating_add(entry.bytes);
            }
            alive
        });
        self.interned_key_bytes = live_bytes;
        self.prune_shared_systems();
    }

    #[must_use]
    pub fn stats(&self) -> TokenReuseStats {
        TokenReuseStats {
            hits: self.hits,
            misses: self.misses,
            reused_tokens: self.reused_tokens,
            encoded_tokens: self.encoded_tokens,
            render_hits: self.render_hits,
            render_reused_bytes: self.render_reused_bytes,
        }
    }

    /// Current live host bytes and configured byte ceiling for this cache.
    #[must_use]
    pub(crate) fn live_bytes(&self) -> PromptTokenCacheBytes {
        let total_bytes = (self.entries_bytes as u64)
            .saturating_add(self.render_bytes as u64)
            .saturating_add(self.interned_key_bytes as u64);
        let limit_bytes = (self.max_bytes as u64).saturating_add(self.render_max_bytes as u64);
        PromptTokenCacheBytes {
            total_bytes,
            limit_bytes,
        }
    }

    /// Look up raw request JSON `messages` directly in the shared render ring.
    ///
    /// On an exact hit (sibling TP rank) or prefix hit (multi-turn continuation),
    /// callers skip cloning historical message strings and re-parsing historical
    /// `tool_calls[].function.arguments` JSON strings. Fails closed (`Miss`) on
    /// any malformed, dropped, or reformatted input so callers fall back to
    /// full message conversion.
    pub(crate) fn render_lookup_raw<'a>(
        &mut self,
        raw_messages: &[serde_json::Value],
        key: &'a RenderKey<'a>,
        allow_exact: bool,
        normalise_replies: bool,
    ) -> RawRenderLookup<'a> {
        let Some((slot, is_exact)) =
            self.render_lookup_raw_index(raw_messages, key, allow_exact, normalise_replies)
        else {
            return match self.lookup_shared_system_raw(
                raw_messages,
                key,
                allow_exact,
                normalise_replies,
            ) {
                Some(hit) => RawRenderLookup::Prefix(hit),
                None => RawRenderLookup::Miss,
            };
        };
        if is_exact {
            let promoted_slot = self.promote_render(slot);
            let entry = self.render.slot(promoted_slot);
            let reused_bytes = entry.full_text_len();
            let shared_first_turn = entry.shared_first_turn();
            let first_turn_no_assistant = entry.first_turn_no_assistant();
            self.render_hits += 1;
            self.render_reused_bytes += reused_bytes as u64;
            if let Some(tokenized) = entry.tokenized.clone() {
                self.hits += 1;
                self.reused_tokens += tokenized.ids.len() as u64;
                return RawRenderLookup::ExactTokenized {
                    tokenized,
                    shared_first_turn,
                    first_turn_no_assistant,
                };
            }
            return RawRenderLookup::ExactRendered {
                rendered: entry.reconstruct_prompt(),
                prefix: Arc::clone(&entry.prefix),
                shared_first_turn,
                first_turn_no_assistant,
            };
        }
        let entry = self.render.slot(slot);
        RawRenderLookup::Prefix(RawRenderHit {
            hit: RenderHit {
                request_key: key,
                interned_key: Arc::downgrade(&entry.key),
                key_hash: entry.key_hash,
                prefix: Arc::clone(&entry.prefix),
                start: entry.start,
                covered: entry.messages.len(),
                last_role: entry
                    .messages
                    .last()
                    .expect("non-empty render entry")
                    .message
                    .role
                    .clone(),
                parent_ids: entry.tokenized.as_ref().map(|t| Arc::downgrade(&t.ids)),
                shared_system_tokens: None,
                is_shared_system: false,
            },
            prefix_messages: entry.messages.clone(),
            prefix_msg_bytes: entry.msg_bytes,
            prefix_has_tool_history: entry.has_tool_history,
            prefix_has_assistant: entry.has_assistant,
            prefix_leading_systems: entry.leading_systems,
            prefix_all_leading_system: entry.all_leading_system,
            prefix_first_is_system: entry
                .messages
                .first()
                .is_some_and(|m| m.message.role == "system"),
        })
    }

    /// Look up `messages` under `key` in the shared render ring.
    ///
    /// When `allow_exact` is true (a chat prompt with `add_generation_prompt`),
    /// an exact match on `(messages, key)` returns immediately — avoiding the
    /// TP4 self-sabotage where rank 0's `store_render` supersedes turn `T-1`
    /// with turn `T` at index 0 and forces ranks 1–3 to full-re-render turn `T`.
    /// When tokenization for that exact entry was already attached by an
    /// earlier rank, returns [`RenderLookup::ExactTokenized`] directly with
    /// zero prompt string allocation and zero `best_cut` scan.
    pub(crate) fn render_lookup<'a>(
        &mut self,
        messages: &[Message],
        key: &'a RenderKey<'a>,
        allow_exact: bool,
    ) -> RenderLookup<'a> {
        let Some((slot, is_exact)) = self.render_lookup_index(messages, key, allow_exact) else {
            return match self.lookup_shared_system(messages, key, allow_exact) {
                Some(hit) => RenderLookup::Prefix(hit),
                None => RenderLookup::Miss,
            };
        };
        if is_exact {
            let promoted_slot = self.promote_render(slot);
            let entry = self.render.slot(promoted_slot);
            let reused_bytes = entry.full_text_len();
            self.render_hits += 1;
            self.render_reused_bytes += reused_bytes as u64;
            if let Some(tokenized) = entry.tokenized.clone() {
                self.hits += 1;
                self.reused_tokens += tokenized.ids.len() as u64;
                return RenderLookup::ExactTokenized(tokenized);
            }
            return RenderLookup::ExactRendered {
                rendered: entry.reconstruct_prompt(),
                prefix: Arc::clone(&entry.prefix),
            };
        }
        let entry = self.render.slot(slot);
        RenderLookup::Prefix(RenderHit {
            request_key: key,
            interned_key: Arc::downgrade(&entry.key),
            key_hash: entry.key_hash,
            prefix: Arc::clone(&entry.prefix),
            start: entry.start,
            covered: entry.messages.len(),
            last_role: entry
                .messages
                .last()
                .expect("non-empty render entry")
                .message
                .role
                .clone(),
            parent_ids: entry.tokenized.as_ref().map(|t| Arc::downgrade(&t.ids)),
            shared_system_tokens: None,
            is_shared_system: false,
        })
    }

    /// The longest cached render prefix that `messages` extends under `key`.
    ///
    /// The prefix is offered only when a strict extension exists (a retry of
    /// the same conversation takes the full render and the token cache's
    /// full-prefix hit) and the covered messages are byte-identical.
    /// Once covered history has tool calls or results, the suffix must start
    /// with an assistant turn and carry no `tool` message before a new
    /// assistant tool call so no result can merge into or depend on the prefix.
    #[cfg(test)]
    pub(crate) fn render_prefix<'a>(
        &self,
        messages: &[Message],
        key: &'a RenderKey<'a>,
    ) -> Option<RenderHit<'a>> {
        let (slot, is_exact) = self.render_lookup_index(messages, key, false)?;
        debug_assert!(!is_exact);
        let entry = self.render.get_slot(slot)?;
        Some(RenderHit {
            request_key: key,
            interned_key: Arc::downgrade(&entry.key),
            key_hash: entry.key_hash,
            prefix: Arc::clone(&entry.prefix),
            start: entry.start,
            covered: entry.messages.len(),
            last_role: entry
                .messages
                .last()
                .expect("non-empty render entry")
                .message
                .role
                .clone(),
            parent_ids: entry.tokenized.as_ref().map(|t| Arc::downgrade(&t.ids)),
            shared_system_tokens: None,
            is_shared_system: false,
        })
    }

    /// Attach finalized tokenization results onto the matching render-ring
    /// entry in O(1) via `render_indices.by_prefix_ptr` so sibling TP ranks
    /// hitting exact render reuse skip prompt string reconstruction and
    /// `encode_shared`'s full-text prefix scan.
    pub(crate) fn attach_render_tokens(
        &mut self,
        prefix: &Arc<SharedRenderedPrefix>,
        tokenized: ExactTokenized,
    ) {
        let mut sys_link = None;
        let ids = Arc::clone(&tokenized.ids);
        let ptr = Arc::as_ptr(prefix) as usize;
        if let Some(&slot) = self.render_indices.by_prefix_ptr.get(&ptr) {
            let entry = self.render.slot_mut(slot);
            sys_link = entry
                .system_prefix
                .as_ref()
                .and_then(std::sync::Weak::upgrade);
            entry.tokenized = Some(tokenized);
        }
        if let Some(sys_pfx) = sys_link {
            self.attach_shared_system_tokens(&sys_pfx, &ids);
        }
    }

    /// Record that a continuation reused `bytes` of a cached rendered prefix.
    ///
    /// The caller records this only after the encoder accepted the suffix, so
    /// the counters name completed continuations, not offers.
    pub(crate) fn note_render_use(&mut self, bytes: usize) {
        self.render_hits += 1;
        self.render_reused_bytes += bytes as u64;
    }

    /// Keep the rendered prefix of `messages` for a later turn to extend,
    /// deduplicating identical concurrent stores (e.g., simultaneous TP4 cold
    /// misses) so one turn occupies at most one ring slot.
    ///
    /// Only a render that published an assistant header can seed a prefix: the
    /// cut is immediately before that header, so a continuation writes the
    /// header itself. The messages, key and prefix are stored together;
    /// `start` is the positive continuation index (see
    /// [`RenderHit::start`]). A successful continuation supersedes only the
    /// exact entry it used, even if other requests updated the ring meanwhile.
    /// Returns the resident `Arc<SharedRenderedPrefix>` handle for attaching exact
    /// tokenization after `encode_shared`.
    #[cfg(test)]
    pub(crate) fn store_render(
        &mut self,
        messages: Vec<Message>,
        source: RenderStore<'_>,
        start: usize,
        rendered: &RenderedPrompt,
    ) -> Option<Arc<SharedRenderedPrefix>> {
        let cached: Vec<Arc<CachedMessage>> = messages
            .into_iter()
            .map(|msg| Arc::new(CachedMessage::from_message(msg)))
            .collect();
        let shared = SharedRenderedPrompt::from(rendered.clone());
        self.store_render_entries(
            ChunkedMessages::from_vec(cached),
            None,
            source,
            start,
            &shared,
        )
        .map(|stored| stored.prefix)
    }

    /// Variant of [`Self::store_render`] that retains the raw JSON strings of
    /// string-encoded `tool_calls[].function.arguments` so subsequent turns can
    /// match directly through [`Self::render_lookup_raw`].
    pub(crate) fn store_render_with_raw(
        &mut self,
        messages: Vec<Message>,
        raw_tool_args: Vec<Vec<Option<Box<str>>>>,
        source: RenderStore<'_>,
        start: usize,
        rendered: &SharedRenderedPrompt,
    ) -> Option<StoredRender> {
        let mut raw_iter = raw_tool_args.into_iter();
        let cached: Vec<Arc<CachedMessage>> = messages
            .into_iter()
            .map(|msg| {
                let raw = raw_iter.next().unwrap_or_default();
                if raw.is_empty() {
                    Arc::new(CachedMessage::from_message(msg))
                } else {
                    Arc::new(CachedMessage::with_raw_args(msg, raw))
                }
            })
            .collect();
        self.store_render_entries(
            ChunkedMessages::from_vec(cached),
            None,
            source,
            start,
            rendered,
        )
    }

    /// Continuation store for [`Self::render_lookup_raw`] hits: appends only
    /// the newly parsed suffix messages onto `parent.prefix_messages`'s chunk
    /// chain and folds metadata in O(suffix_len).
    pub(crate) fn store_render_continued_raw(
        &mut self,
        parent: &RawRenderHit<'_>,
        suffix_messages: Vec<Message>,
        suffix_raw_args: Vec<Vec<Option<Box<str>>>>,
        start: usize,
        rendered: &SharedRenderedPrompt,
    ) -> Option<StoredRender> {
        let mut msg_bytes = parent.prefix_msg_bytes;
        let mut has_tool_history = parent.prefix_has_tool_history;
        let mut has_assistant = parent.prefix_has_assistant;
        let mut leading_systems = parent.prefix_leading_systems;
        let mut all_leading_system = parent.prefix_all_leading_system;
        let mut suffix_cached = Vec::with_capacity(suffix_messages.len());
        let mut raw_iter = suffix_raw_args.into_iter();
        for msg in suffix_messages {
            let raw = raw_iter.next().unwrap_or_default();
            let role = msg.role.as_str();
            if all_leading_system && role == "system" {
                leading_systems += 1;
            } else {
                all_leading_system = false;
            }
            if role == "assistant" {
                has_assistant = true;
            }
            if role == "tool" || !msg.tool_calls.is_empty() {
                has_tool_history = true;
            }
            let item = if raw.is_empty() {
                CachedMessage::from_message(msg)
            } else {
                CachedMessage::with_raw_args(msg, raw)
            };
            msg_bytes = msg_bytes.saturating_add(item.bytes);
            suffix_cached.push(Arc::new(item));
        }
        let messages = parent.prefix_messages.extended(suffix_cached);
        let meta = RenderMeta {
            msg_bytes,
            has_tool_history,
            has_assistant,
            leading_systems,
            all_leading_system,
        };
        self.store_render_entries(
            messages,
            Some(meta),
            RenderStore::Continued(&parent.hit),
            start,
            rendered,
        )
    }

    fn store_render_entries(
        &mut self,
        messages: ChunkedMessages,
        meta: Option<RenderMeta>,
        source: RenderStore<'_>,
        start: usize,
        rendered: &SharedRenderedPrompt,
    ) -> Option<StoredRender> {
        let replay_end = rendered.replay_end?;
        let cut = replay_end.checked_sub(BUILTIN_ASSISTANT_MARKER.len())?;
        if start == 0
            || messages.is_empty()
            || start < messages.len()
            || !rendered.text.is_char_boundary(cut)
            || !rendered
                .text
                .slice_eq(cut..replay_end, BUILTIN_ASSISTANT_MARKER)
        {
            return None;
        }
        let start_range = match rendered.continued_from {
            Some((pfx_text_len, pfx_ranges_len)) if cut >= pfx_text_len => pfx_ranges_len,
            _ => 0,
        };
        let mut ranges_len = start_range;
        let mut tail_ranges = Vec::with_capacity(4);
        let mut marker = false;
        let mut seen_tail = false;
        let mut valid = true;
        rendered.special_ranges.for_each_from(start_range, |range| {
            if range.end <= cut {
                if seen_tail {
                    valid = false;
                    return false;
                }
                ranges_len += 1;
            } else if range.start == cut && range.end == replay_end {
                marker = true;
                seen_tail = true;
                tail_ranges.push(range.clone());
            } else if range.start >= replay_end {
                // The marker after the header and a forced-call prefix are the
                // generation prompt's business; the continuation writes them,
                // while exact same-turn reuse reconstructs them from `tail`.
                seen_tail = true;
                tail_ranges.push(range.clone());
            } else {
                // A range straddles the cut; this render is not a clean prefix.
                valid = false;
                return false;
            }
            true
        });
        if !valid || !marker {
            return None;
        }
        let prefix = SharedRenderedPrefix {
            full_text: rendered.text.clone(),
            text_len: cut,
            full_ranges: rendered.special_ranges.clone(),
            ranges_len,
            leading_system_end: rendered.leading_system_end.filter(|end| *end <= cut),
        };
        let tail = RenderedTail {
            text: rendered.text.tail_contiguous_from(cut).into_owned(),
            special_ranges: tail_ranges,
            replay_end,
            leading_system_end: rendered.leading_system_end,
            shared_context_end: rendered.shared_context_end,
            continues_marker: rendered.continues_marker,
        };
        self.prune_interned_keys();
        let (key, mut key_hash, parent) = match source {
            RenderStore::Full(key) => (Cow::Owned(key), None, None),
            RenderStore::Continued(hit) => (
                Cow::Borrowed(hit.request_key),
                Some(hit.key_hash),
                Some(hit),
            ),
        };
        let mut candidates = self
            .interned_keys
            .iter()
            .filter(|stored| stored.tool_count == key.tools.len());
        // An agent with no tools must not force other agents to rehash a
        // shared tool menu. With only one possible key, compare it exactly;
        // with alternatives, hash once rather than walking each schema.
        if key_hash.is_none() && candidates.clone().nth(1).is_some() {
            key_hash = Some(hash_render_key(&key));
        }
        let existing = candidates.find_map(|interned| {
            if key_hash.is_some_and(|hash| interned.hash != hash) {
                return None;
            }
            let shared = interned.key.upgrade()?;
            // Same allocation as the one verified during lookup? Its value
            // is immutable. If replaced, exact ordered equality still gates reuse.
            let verified = parent.is_some_and(|hit| interned.key.ptr_eq(&hit.interned_key));
            (verified || shared.as_ref() == key.as_ref()).then_some((
                shared,
                interned.hash,
                interned.bytes,
            ))
        });
        let key_was_interned = existing.is_some();
        let (arc_key, key_hash, key_bytes, extra_key_bytes) = match existing {
            Some((shared, hash, bytes)) => (shared, hash, bytes, 0),
            None => {
                let hash = key_hash.unwrap_or_else(|| hash_render_key(&key));
                let bytes = render_key_bytes(&key);
                (Arc::new(key.into_owned().into_stored()), hash, bytes, bytes)
            }
        };
        // Deduplicate concurrent identical stores (e.g., all 4 TP ranks cold-
        // rendering the same Turn 1) so one turn never consumes 4x ring slots
        // or evicts unrelated sessions, and any attached tokenization is kept.
        if key_was_interned {
            let msg_len = messages.len();
            let last = &messages.last().expect("non-empty").message;
            let tail_content_len = last.content.len();
            let tail_content_hash = hash_tail64(last.content.as_bytes());
            if let Some(dup_slot) = self
                .render_indices
                .by_tail
                .get(&(tail_content_len, tail_content_hash))
                .and_then(|bucket| {
                    bucket.as_slice().iter().copied().find(|&slot| {
                        let old = self.render.slot(slot);
                        old.msg_len == msg_len
                            && old.tail_content_len == tail_content_len
                            && old.tail_content_hash == tail_content_hash
                            && old.start == start
                            && Arc::ptr_eq(&old.key, &arc_key)
                            && old.tail == tail
                            && old
                                .messages
                                .eq_rev(&messages, |a, b| same_message(&a.message, &b.message))
                    })
                })
            {
                let dup_entry = self.render.slot(dup_slot);
                let dup_prefix = Arc::clone(&dup_entry.prefix);
                let dup_sys = dup_entry
                    .system_prefix
                    .as_ref()
                    .and_then(std::sync::Weak::upgrade)
                    .map(|p| (p, dup_entry.leading_systems));
                if parent.is_some_and(|p| !p.is_shared_system) {
                    let _ = self.promote_render(dup_slot);
                } else {
                    // Keep non-continuation duplicate renders in their current
                    // tier (`prob` stays in `prob`, `prot` stays in `prot`) so
                    // repeated cold arrivals never lift into `prot`.
                    self.render.touch_keep_tier_slot(dup_slot);
                }
                if let Some(parent) = parent {
                    if !parent.is_shared_system && !Arc::ptr_eq(&dup_prefix, &parent.prefix) {
                        self.remove_render_by_prefix(&parent.prefix);
                    }
                }
                debug_assert_eq!(
                    self.render_bytes,
                    self.render.iter().map(|e| e.bytes).sum::<usize>()
                );
                return Some(StoredRender {
                    prefix: dup_prefix,
                    tools: arc_key.tools.shared_arc().filter(|t| !t.is_empty()),
                    system_prefix: dup_sys,
                });
            }
        }
        let interned_tools = arc_key.tools.shared_arc().filter(|t| !t.is_empty());
        let mut entry = RenderEntry::new(messages, meta, arc_key, key_hash, start, prefix, tail);
        let entry_protected = parent.is_some_and(|p| !p.is_shared_system);
        entry.protected = entry_protected;
        if entry.bytes.saturating_add(key_bytes) > self.render_max_bytes
            || self.render_max_entries == 0
        {
            return None;
        }
        let stored_prefix = Arc::clone(&entry.prefix);
        if let Some(parent) = parent {
            if !parent.is_shared_system {
                self.remove_render_by_prefix(&parent.prefix);
            }
        }
        while self.render.len() >= self.render_max_entries
            || self
                .render_bytes
                .saturating_add(self.interned_key_bytes)
                .saturating_add(entry.bytes)
                .saturating_add(extra_key_bytes)
                > self.render_max_bytes
        {
            if !self.evict_one_render() {
                break;
            }
        }
        if !key_was_interned {
            self.interned_keys.push(InternedKey {
                hash: key_hash,
                tool_count: entry.key.tools.len(),
                bytes: key_bytes,
                key: Arc::downgrade(&entry.key),
            });
            self.interned_key_bytes = self.interned_key_bytes.saturating_add(key_bytes);
        }
        self.render_bytes = self.render_bytes.saturating_add(entry.bytes);
        if entry_protected {
            self.render_protected += 1;
            self.render_protected_bytes = self.render_protected_bytes.saturating_add(entry.bytes);
        }
        let system_prefix = self.attach_shared_system_for_entry(&mut entry, parent, rendered, cut);
        let _ = self.push_render_indexed(entry, entry_protected);
        if entry_protected {
            self.enforce_render_protected_cap();
        }
        debug_assert_eq!(
            self.render_bytes,
            self.render.iter().map(|e| e.bytes).sum::<usize>()
        );
        debug_assert_eq!(
            self.render_protected,
            self.render.iter().filter(|e| e.protected).count()
        );
        Some(StoredRender {
            prefix: stored_prefix,
            tools: interned_tools,
            system_prefix,
        })
    }

    /// Encode one rendered prompt, reusing the longest proven prefix from an
    /// earlier render.
    ///
    /// The result is exactly
    /// [`Tokenizer::encode_prompt_split`]`(text, ranges, boundary)`: same ids,
    /// same token index at `boundary`. On a hit the tokenizer runs only over
    /// the pieces at or after the cut; on a miss it runs over the whole
    /// prompt exactly as before.
    #[cfg(test)]
    pub fn encode(
        &mut self,
        tokenizer: &Tokenizer,
        text: String,
        special_ranges: Vec<Range<usize>>,
        boundary: usize,
    ) -> ember_core::Result<(Arc<Vec<u32>>, usize)> {
        self.encode_with_leading(tokenizer, text, special_ranges, boundary, None)
            .map(|(ids, at, _)| (ids, at))
    }

    /// [`encode`](Self::encode) (its `#[cfg(test)]` convenience wrapper) with a
    /// second optional byte offset (the end of the leading system preamble);
    /// its token index is the third element.
    /// A byte offset that is not a token edge yields `None` for that second
    /// boundary instead of failing the request, because only the session
    /// ladder's `boundary` is mandatory.
    #[cfg(test)]
    pub fn encode_with_leading(
        &mut self,
        tokenizer: &Tokenizer,
        text: String,
        special_ranges: Vec<Range<usize>>,
        boundary: usize,
        leading_system: Option<usize>,
    ) -> ember_core::Result<Tokenized<Arc<Vec<u32>>>> {
        let (ids, at, leading, _, _) = self.encode_with_leading_hint(
            tokenizer,
            ChunkedText::from_string(text),
            ChunkedRanges::from_vec(special_ranges),
            boundary,
            leading_system,
            None,
            None,
            None,
        )?;
        Ok((ids, at, leading))
    }

    fn maybe_attach_render(
        &mut self,
        attach_render: Option<(&Arc<SharedRenderedPrefix>, bool)>,
        result: &TokenizedMeta<Arc<Vec<u32>>>,
        shared_context_tokens: Option<usize>,
    ) {
        if let Some((prefix, continues_marker)) = attach_render {
            self.attach_render_tokens(
                prefix,
                ExactTokenized {
                    ids: Arc::clone(&result.0),
                    replay_tokens: result.1,
                    leading_system_tokens: result.2,
                    shared_context_tokens,
                    continues_marker,
                    max_id: result.3,
                },
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_with_leading_hint(
        &mut self,
        tokenizer: &Tokenizer,
        text: ChunkedText,
        special_ranges: ChunkedRanges,
        boundary: usize,
        leading_system: Option<usize>,
        shared_context_end: Option<usize>,
        hint: Option<&ContinuationHint>,
        attach_render: Option<(&Arc<SharedRenderedPrefix>, bool)>,
    ) -> ember_core::Result<(Arc<Vec<u32>>, usize, Option<usize>, Option<usize>, u32)> {
        let text_len = text.len();
        if let Some(ContinuationHint::SharedSystem(sys)) = hint {
            if let Some(result) = self.try_encode_shared_system_locked(
                sys,
                tokenizer,
                &text,
                &special_ranges,
                boundary,
                leading_system,
                shared_context_end,
                attach_render,
            )? {
                return Ok(result);
            }
        }
        let hit = self.prepare_with_hint(
            tokenizer,
            &text,
            &special_ranges,
            boundary,
            leading_system,
            hint,
        )?;
        if let Some(result) = self.reuse_exact(
            hit.as_ref(),
            &text,
            &special_ranges,
            boundary,
            leading_system,
        ) {
            let shared_ctx_tokens = shared_context_end.and_then(|ctx| {
                self.resolve_shared_context_tokens_locked(tokenizer, &result.0, text_len, ctx)
            });
            self.maybe_attach_render(attach_render, &result, shared_ctx_tokens);
            return Ok((result.0, result.1, result.2, shared_ctx_tokens, result.3));
        }
        let encoded = Self::tokenize(
            hit.as_ref(),
            tokenizer,
            text,
            special_ranges,
            boundary,
            leading_system,
            true,
        )?;
        let result = self.publish(hit, encoded);
        let shared_ctx_tokens = shared_context_end.and_then(|ctx| {
            self.resolve_shared_context_tokens_locked(tokenizer, &result.0, text_len, ctx)
        });
        self.maybe_attach_render(attach_render, &result, shared_ctx_tokens);
        Ok((result.0, result.1, result.2, shared_ctx_tokens, result.3))
    }

    #[cfg(test)]
    fn prepare(
        &self,
        tokenizer: &Tokenizer,
        text: &str,
        ranges: &[Range<usize>],
        boundary: usize,
        leading_system: Option<usize>,
    ) -> ember_core::Result<Option<PrefixHit>> {
        let text = ChunkedText::from_string(text.to_owned());
        let ranges = ChunkedRanges::from_vec(ranges.to_vec());
        self.prepare_with_hint(tokenizer, &text, &ranges, boundary, leading_system, None)
    }

    fn prepare_with_hint(
        &self,
        tokenizer: &Tokenizer,
        text: &ChunkedText,
        ranges: &ChunkedRanges,
        boundary: usize,
        leading_system: Option<usize>,
        hint: Option<&ContinuationHint>,
    ) -> ember_core::Result<Option<PrefixHit>> {
        if let Some(hint) = hint {
            if let Some(direct) =
                self.prepare_from_hint(tokenizer, text, ranges, boundary, leading_system, hint)?
            {
                return Ok(Some(direct));
            }
        }
        let Some(cut) = self.best_cut(tokenizer, text, ranges) else {
            return Ok(None);
        };
        let (slot, byte, _) = cut.winner;
        let source = self.entries.slot(slot);
        let query = |at| {
            if at < byte {
                compact_edge_index(tokenizer, &source.text, &source.ranges, &source.edges, at)
            } else {
                Ok(None)
            }
        };
        Ok(Some(PrefixHit {
            cut,
            ids: Arc::clone(&source.ids),
            edges: Arc::clone(&source.edges),
            boundary_at: query(boundary)?,
            leading_at: leading_system.map(query).transpose()?.flatten(),
            insertions: self.insertions,
            parent_supersede_tokens: source.supersede_tokens,
            parent_supersede_max_id: source.supersede_max_id,
            direct: None,
        }))
    }

    /// `prepare` proved the bytes, special ranges and token boundary through
    /// the cut. If both renders end there, keep the resident IDs, edges and
    /// rank chains rather than encoding an empty suffix and copying the IDs.
    /// Called under the same lock as `prepare`: its index is still current.
    fn reuse_exact(
        &mut self,
        hit: Option<&PrefixHit>,
        text: &ChunkedText,
        ranges: &ChunkedRanges,
        boundary: usize,
        leading: Option<usize>,
    ) -> Option<TokenizedMeta<Arc<Vec<u32>>>> {
        let hit = hit?;
        let (slot, cut, tokens) = hit.cut.winner;
        let source = self.entries.slot(slot);
        if cut != text.len()
            || cut != source.text.len()
            || source.supersede_cut != tail_edge_window(text, ranges, boundary).0
        {
            return None;
        }
        // Queries strictly before the cut were resolved by prepare. A bad
        // mandatory boundary still goes through the normal tokenizer error.
        let at = if boundary == cut {
            tokens
        } else {
            hit.boundary_at?
        };
        let leading_at = if leading == Some(cut) {
            Some(tokens)
        } else {
            hit.leading_at
        };
        let max_id = source.max_id;
        // Promoting an exact hit also increments `insertions` inside
        // `promote_entry` so any concurrent suffix publisher stays conservative.
        let _ = self.promote_entry(slot);
        self.hits += 1;
        self.reused_tokens += tokens as u64;
        Some((Arc::clone(&hit.ids), at, leading_at, max_id))
    }

    fn tokenize(
        hit: Option<&PrefixHit>,
        tokenizer: &Tokenizer,
        text: ChunkedText,
        special_ranges: ChunkedRanges,
        boundary: usize,
        leading_system: Option<usize>,
        defer_in_place: bool,
    ) -> ember_core::Result<EncodedPrompt> {
        let (supersede_cut, tail_start) = tail_edge_window(&text, &special_ranges, boundary);
        if let Some(hit) = hit {
            let (_, cut, prefix_tokens) = hit.cut.winner;
            let suffix_structural = hit.direct.as_ref().map(|direct| {
                let suffix_ranges = special_ranges.suffix_contiguous_from(direct.prefix_ranges);
                continuation::build_suffix_structural(
                    direct.prefix_bytes,
                    text.len(),
                    &suffix_ranges,
                )
            });
            let first_after_cut = special_ranges.partition_point_end_le(cut);
            let seg_start = if cut == text.len()
                || special_ranges
                    .get(first_after_cut)
                    .is_some_and(|r| r.start == cut)
            {
                cut
            } else {
                first_after_cut
                    .checked_sub(1)
                    .and_then(|i| special_ranges.get(i))
                    .map_or(0, |r| r.end)
            };
            // The replay boundary is structural or in the tail. Only a
            // separate interior leading-system query can need earlier pieces.
            let piece_edges_from = if leading_system.is_some_and(|at| {
                cut < at
                    && at < tail_start
                    && suffix_structural
                        .as_deref()
                        .unwrap_or(&hit.cut.structural)
                        .binary_search(&at)
                        .is_err()
            }) {
                cut
            } else {
                tail_start
            };
            let chunk = text.tail_contiguous_from(seg_start);
            let chunk_ranges = special_ranges.suffix_contiguous_from(first_after_cut);
            let suffix = tokenizer.encode_prompt_chunk_from_with_tail_edges(
                &chunk,
                seg_start,
                &chunk_ranges,
                cut,
                piece_edges_from,
            )?;
            let (suffix_ids, suffix_edges) = (suffix.ids, suffix.edges);
            let query = |at, prefix| {
                if at >= cut {
                    edge_index(&suffix_edges, at).map(|tokens| prefix_tokens + tokens)
                } else {
                    prefix
                }
            };
            let tokens_at =
                query(boundary, hit.boundary_at).ok_or_else(|| not_an_edge(boundary))?;
            let leading_at = leading_system.and_then(|at| query(at, hit.leading_at));
            let cont = ContinuedEncode {
                text,
                ranges: special_ranges,
                suffix_ids,
                suffix_edges,
                suffix_structural,
                tokens_at,
                leading_at,
                supersede_cut,
                tail_start,
            };
            return Ok(if defer_in_place {
                EncodedPrompt::Continued(cont)
            } else {
                EncodedPrompt::Ready(continuation::materialize_continued_entry(hit, cont))
            });
        }
        let flat_text = text.to_cow_flat();
        let flat_ranges = special_ranges.to_cow_flat();
        let encoding =
            tokenizer.encode_prompt_with_tail_edges(&flat_text, &flat_ranges, tail_start)?;
        let query = |at| compact_edge_index(tokenizer, &text, &special_ranges, &encoding.edges, at);
        let tokens_at = query(boundary)?.ok_or_else(|| not_an_edge(boundary))?;
        let leading_at = leading_system.map(query).transpose()?.flatten();
        let (max_id, supersede_tokens, supersede_max_id) =
            continuation::cold_max_id_meta(&encoding.ids, &encoding.edges, supersede_cut);
        let entry = Entry::new(
            text,
            special_ranges,
            encoding.ids,
            encoding.edges,
            supersede_cut,
            tail_start,
            max_id,
            supersede_tokens,
            supersede_max_id,
            ChainSeeds::default(),
        );
        Ok(EncodedPrompt::Cold((entry, tokens_at, leading_at, max_id)))
    }

    fn publish(
        &mut self,
        hit: Option<PrefixHit>,
        encoded: EncodedPrompt,
    ) -> TokenizedMeta<Arc<Vec<u32>>> {
        match encoded {
            EncodedPrompt::Cold((entry, tokens_at, leading_at, max_id)) => {
                self.misses += 1;
                self.encoded_tokens += entry.ids.len() as u64;
                (self.store(entry, None, None), tokens_at, leading_at, max_id)
            }
            EncodedPrompt::Ready(ready) => {
                self.publish_ready(hit.expect("ready continuation requires PrefixHit"), ready)
            }
            EncodedPrompt::Continued(cont) => {
                self.publish_continued(hit.expect("continued encode requires PrefixHit"), cont)
            }
        }
    }

    /// The entry, cut byte and prefix token count of the longest reusable
    /// prefix, or `None` when no entry shares a byte with the text.
    ///
    /// A cut must be a [`Tokenizer::prompt_cut_offsets`] offset of this text
    /// (a segment edge or a piece boundary) and an edge of the cached entry
    /// with the same byte and token index. A structural edge that is the whole
    /// shared prefix is returned without computing the piece boundaries: that
    /// is every ordinary agent turn, where the previous render ends on the
    /// assistant header the next render repeats, and the piece scan would be
    /// pure overhead. The scan runs only when a cached render has an edge
    /// inside `(best structural cut, longest shared prefix]` — an edge later
    /// than the structural cut is the only way the piece scan can improve it —
    /// and then only over the bytes after that cut.
    fn best_cut(
        &self,
        tokenizer: &Tokenizer,
        text: &ChunkedText,
        ranges: &ChunkedRanges,
    ) -> Option<Cut> {
        if !ranges.well_formed(text) {
            // Let the tokenizer produce its own named refusal.
            return None;
        }
        let mut structural = Vec::with_capacity(ranges.len().saturating_mul(2) + 2);
        structural.push(0);
        ranges.for_each_from(0, |range| {
            push_offset(&mut structural, range.start);
            push_offset(&mut structural, range.end);
            true
        });
        push_offset(&mut structural, text.len());
        let finish = |winner, structural, longest_lcp| Cut {
            winner,
            structural,
            longest_lcp,
        };

        // Phase 0: locate a continuing session's own previous turn by matching
        // its inline `(supersede_cut, supersede_tail_hash)` against the most
        // recent assistant-header structural boundaries of `text`. Seeding
        // `best` before the full ring scan lets all non-matching peers skip
        // on a 2-byte mismatch at `cur_cut` without scanning the shared
        // 17.8k-token system+tools preamble.
        let mut seed = None;
        let mut probes = [(0usize, 0u64); 8];
        let mut probe_count = 0usize;
        ranges.for_each_rev(|range| {
            if range.start > 0 && text.slice_eq(range.clone(), BUILTIN_ASSISTANT_MARKER) {
                probes[probe_count] = (range.start, text.tail_hash64(range.start));
                probe_count += 1;
                if probe_count == probes.len() {
                    return false;
                }
            }
            true
        });
        'seed: for &(cut_probe, tail_hash) in &probes[..probe_count] {
            let Some(bucket) = self.entry_indices.by_supersede.get(&(cut_probe, tail_hash)) else {
                continue;
            };
            for &slot in bucket.as_slice() {
                let entry = self.entries.slot(slot);
                if entry.plain_added
                    || entry.supersede_cut != cut_probe
                    || entry.supersede_tail_hash != tail_hash
                {
                    continue;
                }
                if entry.text.len() < cut_probe
                    || !text.bytes_eq_rev_range(&entry.text, 0, cut_probe)
                {
                    continue;
                }
                let agree_before = entry.ranges.agree_limit_from(0, ranges);
                let upper = cut_probe + text.common_prefix_len_from(cut_probe, &entry.text);
                let end = entry.edges.partition_point(|&(byte, _)| byte <= upper);
                for &(byte, tokens) in entry.edges[..end].iter().rev() {
                    if byte < cut_probe {
                        break;
                    }
                    if agree_before.is_some_and(|lim| byte >= lim) {
                        continue;
                    }
                    if structural.binary_search(&byte).is_err() {
                        continue;
                    }
                    let winner = (slot, byte, tokens);
                    // A peer reaching `byte` would also match this entry
                    // through `byte`, contradicting the resident-pair bound.
                    // The seed itself cannot improve inside a special token.
                    if byte == text.len()
                        || (byte > self.peer_lcp_upper
                            && (byte == upper
                                || ranges
                                    .get(ranges.partition_point_end_le(byte))
                                    .is_some_and(|r| r.start == byte && upper < r.end)))
                    {
                        return Some(finish(winner, structural, upper));
                    }
                    seed = Some((winner, upper, agree_before));
                    break 'seed;
                }
            }
        }

        let n = self.entries.len();
        let mut slots = Vec::with_capacity(n);
        let mut prefixes = vec![0usize; n];
        // `(checked_at, upper_lcp)` defers verifying the prefix through
        // `checked_at` until a piece cut could still improve the winner.
        let mut deferred = vec![(0usize, 0usize); n];
        let mut agree_limits = vec![None; n];
        let mut max_lcp = 0;
        let mut shared_checked = 0;
        let mut best = seed.map(|(winner, upper, _)| {
            max_lcp = upper;
            shared_checked = upper.min(self.shared_bytes);
            winner
        });
        for (index, (slot, entry)) in self.entries.iter_slots().enumerate() {
            slots.push(slot);
            if let Some((winner, upper, agree)) = seed {
                if winner.0 == slot {
                    prefixes[index] = upper;
                    agree_limits[index] = Some(agree);
                    continue;
                }
            }
            if entry.plain_added {
                continue;
            }
            let cur_cut = best.map_or(0, |(_, cut, _)| cut);
            if cur_cut > 0 {
                // Any entry whose true LCP <= `cur_cut` cannot improve `best`
                // (structural or piece-level). Measure the tail match past
                // `cur_cut` first in O(tail), and only verify `..cur_cut` now
                // when this entry actually reaches a structural edge > `cur_cut`.
                if cur_cut == text.len()
                    || entry.text.len() <= cur_cut
                    || entry.text.byte_at(cur_cut) != text.byte_at(cur_cut)
                    || entry.text.byte_at(cur_cut - 1) != text.byte_at(cur_cut - 1)
                {
                    continue;
                }
                let tail = text.common_prefix_len_from(cur_cut, &entry.text);
                if tail == 0 {
                    continue;
                }
                let upper = cur_cut + tail;
                let agree_before = entry.ranges.agree_limit_from(0, ranges);
                agree_limits[index] = Some(agree_before);
                let end = entry.edges.partition_point(|&(byte, _)| byte <= upper);
                let mut found: Option<(usize, usize)> = None;
                for &(byte, tokens) in entry.edges[..end].iter().rev() {
                    if byte <= cur_cut {
                        break;
                    }
                    if agree_before.is_some_and(|lim| byte >= lim) {
                        continue;
                    }
                    if structural.binary_search(&byte).is_err() {
                        continue;
                    }
                    found = Some((byte, tokens));
                    break;
                }
                if let Some((byte, tokens)) = found {
                    let start = shared_checked.min(cur_cut);
                    if text.bytes_eq_rev_range(&entry.text, start, cur_cut) {
                        prefixes[index] = upper;
                        if upper > max_lcp {
                            max_lcp = upper;
                        }
                        best = Some((slot, byte, tokens));
                        if byte == text.len() {
                            return Some(finish((slot, byte, tokens), structural, byte));
                        }
                    }
                } else {
                    deferred[index] = (cur_cut, upper);
                }
                continue;
            }
            if entry.text.is_empty() || text.is_empty() || entry.text.byte_at(0) != text.byte_at(0)
            {
                continue;
            }
            let lcp = shared_checked + text.common_prefix_len_from(shared_checked, &entry.text);
            shared_checked = lcp.min(self.shared_bytes);
            prefixes[index] = lcp;
            if lcp > max_lcp {
                max_lcp = lcp;
            }
            if lcp == 0 {
                continue;
            }
            let agree_before = entry.ranges.agree_limit_from(0, ranges);
            agree_limits[index] = Some(agree_before);
            let end = entry.edges.partition_point(|&(byte, _)| byte <= lcp);
            for &(byte, tokens) in entry.edges[..end].iter().rev() {
                if byte == 0 {
                    break;
                }
                if agree_before.is_some_and(|lim| byte >= lim) {
                    continue;
                }
                if structural.binary_search(&byte).is_err() {
                    continue;
                }
                best = Some((slot, byte, tokens));
                break;
            }
            if let Some((e, cut, t)) = best {
                if cut == text.len() {
                    return Some(finish((e, cut, t), structural, cut));
                }
            }
        }
        let from = best.map_or(0, |(_, cut, _)| cut);
        for (index, &(checked_at, upper)) in deferred.iter().enumerate() {
            if upper > from {
                let start = shared_checked.min(checked_at);
                if text.bytes_eq_rev_range(&self.entries.slot(slots[index]).text, start, checked_at)
                {
                    prefixes[index] = upper;
                    if upper > max_lcp {
                        max_lcp = upper;
                    }
                }
            }
        }
        if max_lcp == 0 {
            return None;
        }
        if let Some((e, cut, t)) = best {
            if cut == max_lcp {
                return Some(finish((e, cut, t), structural, max_lcp));
            }
        }
        // Only an entry with an edge inside `(from, entry_lcp]`, or with an
        // unstored interior plain segment starting at `from` where `ranges`
        // agree, can improve on `from`. When a special token begins at `from`
        // (e.g. `<think>`/`</think>` right after `<｜Assistant｜>` on normal
        // turns), no plain segment starts there and the piece scan is skipped.
        let text_plain_after_from = plain_segment_end(ranges, text.len(), from) > from;
        let candidate = slots.iter().enumerate().any(|(idx, &slot)| {
            let entry = self.entries.slot(slot);
            let lcp = prefixes[idx];
            if lcp <= from {
                return false;
            }
            let pos = entry.edges.partition_point(|&(byte, _)| byte <= from);
            if entry.edges.get(pos).is_some_and(|&(byte, _)| byte <= lcp) {
                return true;
            }
            let agree_before =
                agree_limits[idx].unwrap_or_else(|| entry.ranges.agree_limit_from(0, ranges));
            text_plain_after_from
                && plain_segment_end(&entry.ranges, entry.text.len(), from) > from
                && agree_before.is_none_or(|lim| from < lim)
                && edge_index(&entry.edges, from).is_some()
        });
        if !candidate {
            return best.map(|winner| finish(winner, structural, max_lcp));
        }
        let flat_text = text.to_cow_flat();
        let flat_ranges = ranges.to_cow_flat();
        let cuts = tokenizer
            .prompt_cut_offsets_from(&flat_text, &flat_ranges, from, max_lcp)
            .ok()?;
        for (index, &slot) in slots.iter().enumerate() {
            let entry = self.entries.slot(slot);
            let lcp = prefixes[index];
            if lcp <= from || best.is_some_and(|(_, cut, _)| lcp <= cut) {
                continue;
            }
            let agree_before =
                agree_limits[index].unwrap_or_else(|| entry.ranges.agree_limit_from(0, ranges));
            let end = entry.edges.partition_point(|&(byte, _)| byte <= lcp);
            let mut found_stored = false;
            for &(byte, tokens) in entry.edges[..end].iter().rev() {
                if byte <= from || best.is_some_and(|(_, cut, _)| byte <= cut) {
                    break;
                }
                if agree_before.is_some_and(|lim| byte >= lim) {
                    continue;
                }
                if cuts.binary_search(&byte).is_err() {
                    continue;
                }
                best = Some((slot, byte, tokens));
                found_stored = true;
                break;
            }
            if found_stored || !text_plain_after_from {
                continue;
            }
            // Rare fallback: `lcp` fell inside an earlier plain segment whose
            // interior piece edges were omitted to save memory. Resolve that
            // single segment's piece boundary directly so every valid cut keeps
            // exact piece-level reuse.
            let seg_end = plain_segment_end(&entry.ranges, entry.text.len(), from);
            if seg_end <= from || agree_before.is_some_and(|lim| from >= lim) {
                continue;
            }
            let Some(from_tokens) = edge_index(&entry.edges, from) else {
                continue;
            };
            let limit = lcp.min(seg_end) - from;
            let seg = entry.text.slice_to_cow(from..seg_end);
            if let Ok(Some((byte, delta_tokens))) =
                tokenizer.plain_segment_cut(&seg, from, limit, &cuts)
            {
                if best.is_none_or(|(_, cut, _)| byte > cut)
                    && agree_before.is_none_or(|lim| byte < lim)
                {
                    best = Some((slot, byte, from_tokens + delta_tokens));
                }
            }
        }
        best.map(|winner| finish(winner, structural, max_lcp))
    }

    /// Keep `entry` at the front, evicting the least recently used until the
    /// entry count and the byte cap both fit. An entry larger than the cap is
    /// not cached; the caller still gets its ids.
    ///
    /// When `supersede` names an existing entry that this render losslessly
    /// continues past its generation header, that superseded turn is removed
    /// first so a single active session keeps one resident slot rather than
    /// duplicating itself and evicting peers waiting on slow tools. Cross-session
    /// preamble hits pass `None` and keep the matched entry (`#477`).
    fn store(
        &mut self,
        entry: Entry,
        supersede: Option<SlotId>,
        matched: Option<(usize, usize)>,
    ) -> Arc<Vec<u32>> {
        if entry.bytes > self.max_bytes || self.max_entries == 0 {
            return entry.ids;
        }
        let superseded = if let Some(slot) = supersede {
            let _ = self.remove_entry_at(slot);
            true
        } else {
            false
        };
        self.store_inner(entry, superseded, matched)
    }

    fn store_inner(
        &mut self,
        mut entry: Entry,
        superseded: bool,
        matched: Option<(usize, usize)>,
    ) -> Arc<Vec<u32>> {
        // The old ring kept an exact-length Vec clone. A tokenizer miss can
        // leave spare capacity: release it before sharing that allocation,
        // so the ring's existing length-based charge and eviction stay valid.
        if entry.ids.capacity() > entry.ids.len() {
            Arc::make_mut(&mut entry.ids).shrink_to_fit();
        }
        let ids = Arc::clone(&entry.ids);
        while self.entries.len() >= self.max_entries
            || self.entries_bytes.saturating_add(entry.bytes) > self.max_bytes
        {
            if !self.evict_one_entry() {
                break;
            }
        }
        if self.entries.is_empty() {
            self.shared_bytes = entry.text.len();
            self.peer_lcp_upper = 0;
        } else {
            let (cut, longest_lcp) = matched.unwrap_or((0, entry.text.len()));
            // The winner agreed with every old resident through shared_bytes
            // and with the new render through cut.
            self.shared_bytes = self.shared_bytes.min(cut);
            // If the winner was unique through cut and has been removed, the
            // new render's LCP with any remaining peer is at most the *old*
            // upper bound. Otherwise include the query's measured upper bound.
            if !superseded || cut <= self.peer_lcp_upper {
                self.peer_lcp_upper = self.peer_lcp_upper.max(longest_lcp);
            }
        }
        entry.protected = superseded;
        self.entries_bytes = self.entries_bytes.saturating_add(entry.bytes);
        if superseded {
            self.entries_protected += 1;
            self.entries_protected_bytes = self.entries_protected_bytes.saturating_add(entry.bytes);
        }
        self.insertions = self.insertions.saturating_add(1);
        entry.front_seq = self.insertions;
        let _ = self.push_entry_indexed(entry, superseded);
        if superseded {
            self.enforce_entries_protected_cap();
        }
        debug_assert_eq!(
            self.entries_bytes,
            self.entries.iter().map(|e| e.bytes).sum::<usize>()
        );
        debug_assert_eq!(
            self.entries_protected,
            self.entries.iter().filter(|e| e.protected).count()
        );
        debug_assert_eq!(
            self.entries_protected_bytes,
            self.entries
                .iter()
                .filter(|e| e.protected)
                .map(|e| e.bytes)
                .sum::<usize>()
        );
        ids
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }
}

/// End byte of the plain segment beginning at `from`, or `from` itself when a
/// special range covers or starts at `from` (or `from >= text_len`).
fn plain_segment_end(ranges: &ChunkedRanges, text_len: usize, from: usize) -> usize {
    if from >= text_len {
        return from;
    }
    let idx = ranges.partition_point_end_le(from);
    match ranges.get(idx) {
        Some(range) if range.start <= from => from,
        Some(range) => range.start,
        None => text_len,
    }
}

/// Reverse chunked equality for `u32` token slices. Agent prompts share a long
/// identical system/tools prefix and diverge near the tail, so checking from
/// the end rejects non-matching sessions on the first tail chunk instead of
/// scanning the shared prefix first.
#[inline]
fn slices_eq_rev(a: &[u32], b: &[u32]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    const CHUNK: usize = 256;
    let mut end = a.len();
    while end > 0 {
        let start = end.saturating_sub(CHUNK);
        if a[start..end] != b[start..end] {
            return false;
        }
        end = start;
    }
    true
}

/// Reverse chunked equality for byte slices.
#[inline]
fn bytes_eq_rev(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    const CHUNK: usize = 1024;
    let mut end = a.len();
    while end > 0 {
        let start = end.saturating_sub(CHUNK);
        if a[start..end] != b[start..end] {
            return false;
        }
        end = start;
    }
    true
}

/// Byte length of the longest common prefix in a single pass using 64-byte
/// vectorizable chunks followed by 8-byte words and tail bytes.
fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    let limit = a.len().min(b.len());
    let mut i = 0;
    while i + 64 <= limit && a[i..i + 64] == b[i..i + 64] {
        i += 64;
    }
    while i + 8 <= limit && a[i..i + 8] == b[i..i + 8] {
        i += 8;
    }
    while i < limit && a[i] == b[i] {
        i += 1;
    }
    i
}

/// Keep the structural offsets from this slice. An obsolete tool-result segment
/// may have thousands of piece edges between adjacent structural offsets.
fn append_structural(
    dst: &mut Vec<(usize, usize)>,
    mut edges: &[(usize, usize)],
    structural: &[usize],
    base: usize,
) {
    let (Some(first), Some(last)) = (edges.first(), edges.last()) else {
        return;
    };
    let start = structural.partition_point(|&s| s < first.0);
    for &offset in structural[start..].iter().take_while(|&&s| s <= last.0) {
        if edges[0].0 < offset {
            edges = &edges[edges.partition_point(|e| e.0 < offset)..];
        }
        if edges[0].0 == offset {
            dst.push((offset, base + edges[0].1));
            edges = &edges[1..];
        }
    }
}

/// Record `byte` in an ascending offset list, keeping one entry per offset.
fn push_offset(offsets: &mut Vec<usize>, byte: usize) {
    if offsets.last() != Some(&byte) {
        offsets.push(byte);
    }
}

fn edge_index(edges: &[(usize, usize)], boundary: usize) -> Option<usize> {
    edges
        .binary_search_by_key(&boundary, |(byte, _)| *byte)
        .ok()
        .map(|index| edges[index].1)
}

/// A compact entry omits earlier piece edges, not their token boundaries.
/// Recover a requested one from just its enclosing plain segment.
fn compact_edge_index(
    tokenizer: &Tokenizer,
    text: &ChunkedText,
    ranges: &ChunkedRanges,
    edges: &[(usize, usize)],
    at: usize,
) -> ember_core::Result<Option<usize>> {
    if let Some(tokens) = edge_index(edges, at) {
        return Ok(Some(tokens));
    }
    if !text.is_char_boundary(at) {
        return Ok(None);
    }
    let next = ranges.partition_point_end_le(at);
    let start = next
        .checked_sub(1)
        .and_then(|i| ranges.get(i))
        .map_or(0, |range| range.end);
    let end = ranges.get(next).map_or(text.len(), |range| range.start);
    if at >= end {
        return Ok(None);
    }
    let base = edge_index(edges, start).expect("structural edges are retained");
    let seg = text.slice_to_cow(start..end);
    Ok(tokenizer
        .plain_segment_cut(&seg, start, at - start, &[at])?
        .map(|(_, tokens)| base + tokens))
}

fn not_an_edge(boundary: usize) -> ember_core::Error {
    ember_core::Error::Container(format!(
        "the replay boundary byte {boundary} is not an edge of the rendered structure"
    ))
}

#[cfg(test)]
mod tests;
