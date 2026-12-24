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
mod tests {
    use super::*;

    fn tokenizer() -> Tokenizer {
        let zst = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../fixtures/deepseek-recipe/tokenizer.json.zst"),
        )
        .expect("read tokenizer fixture");
        let json = zstd::stream::decode_all(&zst[..]).expect("decompress tokenizer fixture");
        Tokenizer::from_json(&json).expect("recipe tokenizer")
    }

    /// A render-shaped text: plain segments between added tokens.
    fn render() -> (String, Vec<Range<usize>>) {
        let mut text = String::new();
        let mut ranges = Vec::new();
        let special = |text: &mut String, ranges: &mut Vec<Range<usize>>, spelling: &str| {
            let start = text.len();
            text.push_str(spelling);
            ranges.push(start..text.len());
        };
        special(&mut text, &mut ranges, "<｜begin▁of▁sentence｜>");
        text.push_str("<｜System｜>You are a coding assistant.\n\n");
        special(&mut text, &mut ranges, "<｜User｜>");
        text.push_str("Hello, please write a function that adds two numbers.\n");
        special(&mut text, &mut ranges, "<｜Assistant｜>");
        special(&mut text, &mut ranges, "<think>");
        (text, ranges)
    }

    #[test]
    fn a_prefix_cut_reproduces_the_full_encode_at_every_edge() {
        let tokenizer = tokenizer();
        let (text, ranges) = render();
        let full = tokenizer
            .encode_prompt_with_edges(&text, &ranges)
            .expect("full encode");
        for &(edge, tokens) in &full.edges {
            let suffix = tokenizer
                .encode_prompt_from(&text, &ranges, edge)
                .expect("suffix encode");
            assert_eq!(suffix.ids, full.ids[tokens..], "suffix at byte {edge}");
            assert_eq!(suffix.edges[0], (edge, 0));
            assert_eq!(tokens + suffix.ids.len(), full.ids.len());
        }
    }

    #[test]
    fn a_cut_inside_a_segment_is_refused() {
        let tokenizer = tokenizer();
        let (text, ranges) = render();
        let inside = text.find("Hello").expect("plain text") + 2;
        let error = tokenizer
            .encode_prompt_from(&text, &ranges, inside)
            .expect_err("a byte inside a segment is not a segment edge");
        assert!(
            format!("{error}").contains("is not an edge of the rendered structure"),
            "{error}"
        );
    }

    #[test]
    fn a_render_hit_reuses_the_prefix_and_equals_the_full_encode() {
        let tokenizer = tokenizer();
        let (text, ranges) = render();
        let mut cache = PromptTokenCache::new();
        let boundary = ranges.last().expect("ranges").start;
        let (first, at) = cache
            .encode(&tokenizer, text.clone(), ranges.clone(), boundary)
            .expect("first encode");
        assert_eq!(
            at,
            first.len() - 1,
            "the boundary is the last special token"
        );
        assert_eq!(cache.stats().misses, 1);
        assert!(Arc::ptr_eq(&first, &cache.entries[0].ids));
        assert_eq!(first.capacity(), first.len());
        assert_eq!(cache.exact_ids_index(&first[..first.len() - 1]), None);

        // The next turn appends an answer, a user message and a new header.
        let mut next = text.clone();
        let mut next_ranges = ranges.clone();
        let start = next.len();
        next.push_str("Sure: `fn add(a: i64, b: i64) -> i64 { a + b }`.\n");
        let user = next.len();
        next.push_str("<｜User｜>");
        next_ranges.push(user..next.len());
        next.push_str("And the test?\n");
        let header = next.len();
        next.push_str("<｜Assistant｜>");
        next_ranges.push(header..next.len());
        let think = next.len();
        next.push_str("<think>");
        next_ranges.push(think..next.len());
        let boundary = think;

        let (reused, at_reused) = cache
            .encode(&tokenizer, next.clone(), next_ranges.clone(), boundary)
            .expect("reused encode");
        let (full, at_full) = tokenizer
            .encode_prompt_split(&next, &next_ranges, boundary)
            .expect("full encode");
        assert_eq!(*reused, full, "reused ids must equal a full encode");
        assert!(Arc::ptr_eq(&reused, &cache.entries[0].ids));
        assert_eq!(at_reused, at_full);
        assert_eq!(cache.stats().hits, 1);
        assert!(
            cache.stats().reused_tokens >= (first.len() - 2) as u64,
            "the previous render is reused: {:?}",
            cache.stats()
        );
        assert!(start > 0);
    }

    #[test]
    fn exact_retry_shares_ids_and_refreshes_lru_without_returning_a_longer_render() {
        let tokenizer = tokenizer();
        let cache = Mutex::new(PromptTokenCache {
            chain_ranks: 4,
            ..PromptTokenCache::with_limits(2, MAX_BYTES)
        });
        let encode = |text: &str, ranges: &[Range<usize>], boundary, leading| {
            PromptTokenCache::encode_shared(
                &cache,
                &tokenizer,
                text.to_owned(),
                ranges.to_vec(),
                boundary,
                leading,
            )
            .unwrap()
        };
        let (text, ranges) = render();
        let boundary = ranges.last().unwrap().start;
        let first = encode(&text, &ranges, boundary, None);
        let (other, rs) = distinct_render("another session");
        encode(&other, &rs, 0, None);
        let retry = encode(&text, &ranges, boundary, Some(text.len()));
        assert!(Arc::ptr_eq(&first.0, &retry.0));
        assert_eq!((retry.1, retry.2), (first.1, Some(first.0.len())));
        let (third, rs) = distinct_render("third session");
        encode(&third, &rs, 0, None);
        assert!(cache.lock().unwrap().exact_ids_index(&first.0).is_some());

        // A complete query can also be a *proper* prefix of a resident.
        let short = ranges[1].end;
        let result = encode(&text[..short], &ranges[..2], short, None);
        let full = tokenizer
            .encode_prompt_split(&text[..short], &ranges[..2], short)
            .unwrap();
        assert_eq!((result.0.as_slice(), result.1), (full.0.as_slice(), full.1));
    }

    #[test]
    fn shared_ids_keep_the_token_ring_byte_cap() {
        let new_entry = || {
            let mut ids = Vec::with_capacity(4096);
            ids.resize(65, 7);
            let max_id = ids.iter().copied().max().unwrap_or(0);
            Entry::new(
                ChunkedText::from_string(String::new()),
                ChunkedRanges::from_vec(vec![]),
                ids,
                vec![],
                0,
                0,
                max_id,
                0,
                0,
                ChainSeeds::default(),
            )
        };
        let mut cache = PromptTokenCache::with_limits(1, 65 * std::mem::size_of::<u32>());
        let ids = cache.store(new_entry(), None, None);
        assert!(Arc::ptr_eq(&ids, &cache.entries[0].ids));
        assert_eq!(ids.capacity(), 65);
        assert_eq!(cache.entries_bytes, 65 * std::mem::size_of::<u32>());
        // Same allocation and same last 16 IDs (tail hash), but a shorter slice.
        assert_eq!(cache.exact_ids_index(&ids[..64]), None);
        // Detached full copies still attach by value.
        let mut copy = ids.to_vec();
        assert_eq!(cache.exact_ids_index(&copy), Some(0));
        copy[0] += 1;
        assert_eq!(cache.exact_ids_index(&copy), None);

        let mut refused = PromptTokenCache::with_limits(1, cache.entries_bytes - 1);
        let uncached = refused.store(new_entry(), None, None);
        assert_eq!(uncached, ids);
        assert_eq!(Arc::strong_count(&uncached), 1);
        assert_eq!(refused.entries_bytes, 0);
        assert_eq!(refused.len(), 0);
    }

    /// Three renders that differ at byte 0, so the only shared edge is byte 0
    /// (which `best_cut` never takes) and each insert is a genuine miss.
    fn distinct_render(first: &str) -> (String, Vec<Range<usize>>) {
        let mut text = String::from(first);
        let mut ranges = Vec::new();
        let start = text.len();
        text.push_str("<｜User｜>");
        ranges.push(start..text.len());
        text.push_str("Hello, please add two numbers.");
        (text, ranges)
    }

    #[test]
    fn the_least_recently_used_render_is_evicted() {
        let tokenizer = tokenizer();
        let (a, ranges) = distinct_render("A ");
        let (b, _) = distinct_render("B ");
        let (c, _) = distinct_render("C ");
        let mut cache = PromptTokenCache::with_limits(2, MAX_BYTES);
        cache
            .encode(&tokenizer, a.clone(), ranges.clone(), 0)
            .expect("a");
        cache
            .encode(&tokenizer, b.clone(), ranges.clone(), 0)
            .expect("b");
        assert_eq!(cache.len(), 2);
        let (hit, _) = cache
            .encode(&tokenizer, a.clone(), ranges.clone(), 0)
            .expect("a hits");
        assert_eq!(*hit, tokenizer.encode_prompt(&a, &ranges).expect("full a"));
        cache
            .encode(&tokenizer, c.clone(), ranges.clone(), 0)
            .expect("c");
        assert_eq!(cache.len(), 2, "the ring keeps its two newest renders");
        // `b` was the LRU victim; it must run a full encode again.
        let (reused_b, _) = cache
            .encode(&tokenizer, b.clone(), ranges.clone(), 0)
            .expect("b encodes again");
        let full_b = tokenizer.encode_prompt(&b, &ranges).expect("full b");
        assert_eq!(*reused_b, full_b);
        assert_eq!(
            cache.stats().hits,
            1,
            "a was the only hit: {:?}",
            cache.stats()
        );
        assert_eq!(cache.stats().misses, 4, "{:?}", cache.stats());
    }

    #[test]
    fn a_render_with_no_shared_edge_runs_a_full_encode() {
        let tokenizer = tokenizer();
        let (text, ranges) = render();
        let mut cache = PromptTokenCache::new();
        cache
            .encode(&tokenizer, text.clone(), ranges.clone(), 0)
            .expect("first encode");
        // The same render behind one different leading byte shares no edge but
        // byte 0, which is never a cut.
        let mut other = String::from("X");
        other.push_str(&text);
        let other_ranges: Vec<Range<usize>> = ranges
            .iter()
            .map(|range| range.start + 1..range.end + 1)
            .collect();
        let boundary = other.len();
        let (got, at) = cache
            .encode(&tokenizer, other.clone(), other_ranges.clone(), boundary)
            .expect("the unrelated render encodes");
        let full = tokenizer
            .encode_prompt_split(&other, &other_ranges, boundary)
            .expect("full encode");
        assert_eq!((got.as_ref(), at), (&full.0, full.1));
        assert_eq!(cache.stats().hits, 0);
        assert_eq!(cache.stats().misses, 2);
    }

    #[test]
    fn a_render_larger_than_the_byte_cap_is_not_cached() {
        let tokenizer = tokenizer();
        let (text, ranges) = render();
        let mut cache = PromptTokenCache::with_limits(8, 1);
        for _ in 0..2 {
            cache
                .encode(&tokenizer, text.clone(), ranges.clone(), 0)
                .expect("the prompt still encodes");
        }
        assert_eq!(cache.stats().hits, 0);
        assert_eq!(cache.stats().misses, 2);
        assert_eq!(cache.len(), 0);
    }

    /// The cached-turn cell's shape: turn 2 appends a user message with no
    /// assistant reply in between, so the DeepSeek renderer merges the two
    /// user turns into one plain segment. The previous turn's body then ends
    /// at a pre-tokenizer piece boundary, not at a segment edge; cutting only
    /// at segment edges re-encoded the whole 12k-token body (28 tokens reused,
    /// the client's 70 ms `input_us` at 45k).
    #[test]
    fn a_user_only_next_turn_reuses_the_previous_body() {
        let front = crate::recipe_conformance::dsml_frontend();
        let tokenizer = crate::recipe_conformance::tokenizer();
        let body = "word ".repeat(12_000);
        let turn1 = serde_json::json!({
            "messages": [{"role": "user", "content": body}],
            "max_tokens": 16
        });
        let turn2 = serde_json::json!({
            "messages": [
                {"role": "user", "content": body},
                {"role": "user", "content": "And now the next question?"}
            ],
            "max_tokens": 237
        });
        let r1 = crate::recipe_conformance::ember_rendered(&front, &turn1).expect("turn 1 render");
        let r2 = crate::recipe_conformance::ember_rendered(&front, &turn2).expect("turn 2 render");
        let mut cache = PromptTokenCache::new();
        let (ids1, _) = cache
            .encode(
                &tokenizer,
                r1.text.clone(),
                r1.special_ranges.clone(),
                r1.replay_end.unwrap(),
            )
            .expect("turn 1 encode");
        let before = cache.stats();
        let (ids2, at2) = cache
            .encode(
                &tokenizer,
                r2.text.clone(),
                r2.special_ranges.clone(),
                r2.replay_end.unwrap(),
            )
            .expect("turn 2 encode");
        let full = tokenizer
            .encode_prompt_split(&r2.text, &r2.special_ranges, r2.replay_end.unwrap())
            .expect("full turn 2");
        assert_eq!(*ids2, full.0, "reuse must equal the full encode");
        assert_eq!(at2, full.1);
        let reused = cache.stats().reused_tokens - before.reused_tokens;
        assert!(
            reused * 100 >= ids1.len() as u64 * 99,
            "the first turn's body is reused: {reused} of {}",
            ids1.len()
        );
        assert!(
            cache.stats().encoded_tokens - before.encoded_tokens < 20,
            "only the appended message is encoded: {:?}",
            cache.stats()
        );
    }

    #[test]
    fn a_growing_render_extends_the_stored_chain_instead_of_rehashing_it() {
        let front = crate::recipe_conformance::dsml_frontend();
        let tokenizer = crate::recipe_conformance::tokenizer();
        let body = "word ".repeat(12_000);
        let turn1 = serde_json::json!({
            "messages": [{"role": "user", "content": body}],
            "max_tokens": 16
        });
        let turn2 = serde_json::json!({
            "messages": [
                {"role": "user", "content": body},
                {"role": "user", "content": "And now the next question?"}
            ],
            "max_tokens": 237
        });
        let r1 = crate::recipe_conformance::ember_rendered(&front, &turn1).expect("turn 1 render");
        let r2 = crate::recipe_conformance::ember_rendered(&front, &turn2).expect("turn 2 render");
        let mut cache = PromptTokenCache::for_world(4);
        let (ids1, _) = cache
            .encode(
                &tokenizer,
                r1.text.clone(),
                r1.special_ranges.clone(),
                r1.replay_end.unwrap(),
            )
            .expect("turn 1 encode");
        let domain = [7u8; 32];
        let page = 128;
        let first = cache.chain_for(&ids1, page, domain);
        assert_eq!(
            first.hashed_blocks(),
            first.blocks(),
            "a cold prompt hashes every whole block"
        );
        // A parentless store asks for a shorter span than admission hashed.
        // Verify the eight-block checkpoint as well as a later one. A change
        // inside the candidate prefix must reject that seed.
        for (blocks, changed, expected_hashes) in [
            (33, None, 1),
            (33, Some(32 * page), 1),
            (33, Some(page), 33),
            (9, Some(8 * page), 1),
        ] {
            let mut store_ids = ids1[..blocks * page + 1].to_vec();
            if let Some(i) = changed {
                store_ids[i] ^= 1;
            }
            let stored = cache.chain_for(&store_ids, page, domain);
            let fresh = BlockChain::new(page, domain, &store_ids);
            assert_eq!(stored.tokens(), store_ids.len());
            assert_eq!(stored.hashes(), fresh.hashes());
            assert_eq!(stored.hashed_blocks(), expected_hashes);
        }
        let peers = [[8; 32], [9; 32], [10; 32]];
        for peer in peers {
            let cold = cache.chain_for(&ids1, page, peer);
            assert_eq!(cold.hashed_blocks(), cold.blocks());
        }
        let first_blocks = first.blocks();
        let (ids2, _) = cache
            .encode(
                &tokenizer,
                r2.text.clone(),
                r2.special_ranges.clone(),
                r2.replay_end.unwrap(),
            )
            .expect("turn 2 encode");
        let second = cache.chain_for(&ids2, page, domain);
        let fresh = BlockChain::new(page, domain, &ids2);
        assert_eq!(
            second.hashes(),
            fresh.hashes(),
            "the extended chain is byte-identical to a fresh build"
        );
        assert!(
            second.hashed_blocks() <= 1,
            "only the appended turn is hashed: {} of {} blocks",
            second.hashed_blocks(),
            second.blocks()
        );
        assert!(second.blocks() >= first_blocks);
        for peer in peers {
            let grown = cache.chain_for(&ids2, page, peer);
            assert_eq!(grown.hashes(), BlockChain::new(page, peer, &ids2).hashes());
            assert!(grown.hashed_blocks() <= 1, "each rank keeps its own seed");
        }
        assert_eq!(cache.entries[0].chains.iter().count(), 4);
    }

    #[test]
    fn rank_chain_memo_bounds_metadata_without_changing_token_ring_capacity() {
        let ids = vec![1u32; 4096];
        let id_bytes = std::mem::size_of_val(ids.as_slice());
        for (degree, width, expected) in [(0, 128, 1), (1, 128, 1), (4, 128, 4), (4, 1, 1)] {
            let mut cache = PromptTokenCache::for_world(degree);
            cache.store(
                Entry::new(
                    ChunkedText::from_string(String::new()),
                    ChunkedRanges::from_vec(Vec::new()),
                    ids.clone(),
                    Vec::new(),
                    0,
                    0,
                    ids.iter().copied().max().unwrap_or(0),
                    0,
                    0,
                    ChainSeeds::default(),
                ),
                None,
                None,
            );
            for tag in 0..8 {
                let chain = cache.chain_for(&ids, width, [tag; 32]);
                assert_eq!(
                    chain.hashes(),
                    BlockChain::new(width, [tag; 32], &ids).hashes()
                );
            }
            let memo = &cache.entries[0].chains;
            assert_eq!(memo.iter().count(), expected);
            for tag in (8 - expected as u8)..8 {
                assert!(memo.matching(width, [tag; 32]).is_some());
            }
            let extra_bytes: usize = memo.peers.iter().map(|s| s.chain.metadata_bytes()).sum();
            assert!(extra_bytes <= id_bytes);
            assert_eq!(cache.entries_bytes, id_bytes);
        }
    }

    #[test]
    fn equal_length_siblings_inherit_only_verified_chain_blocks() {
        let tokenizer = tokenizer();
        let mut cache = PromptTokenCache::for_world(4);
        const PAGE: usize = 16;
        const SHARED: usize = 32 * PAGE + 1;
        let domain = [7; 32];

        // Each marked range is exactly one token. The first divergence is
        // inside a block, the second is past another checkpoint, and every
        // prompt ends with a partial block. Byte and token offsets differ.
        let encode = |cache: &mut PromptTokenCache, body: &str, tail: &str| {
            let mut text = String::new();
            let mut ranges = Vec::new();
            for marker in std::iter::repeat_n("<think>", SHARED)
                .chain(std::iter::repeat_n(body, SHARED + 8))
                .chain(std::iter::repeat_n(tail, 14))
            {
                let start = text.len();
                text.push_str(marker);
                ranges.push(start..text.len());
            }
            let full = tokenizer.encode_prompt(&text, &ranges).expect("cold ids");
            let boundary = ranges.last().unwrap().start;
            let leading = ranges[SHARED].start;
            let (ids, at, lead) = cache
                .encode_with_leading(&tokenizer, text, ranges, boundary, Some(leading))
                .expect("encode with boundaries");
            assert_eq!(*ids, full);
            assert_eq!(at, ids.len() - 1);
            assert_eq!(lead, Some(SHARED));
            ids
        };
        let a = encode(&mut cache, "<｜User｜>", "<｜User｜>");
        assert_eq!(
            cache.chain_for(&a, PAGE, domain).hashed_blocks(),
            a.len() / PAGE
        );
        // Exercise the exact-Arc fast path even with test-only hash accounting.
        let original = cache.chain_for(&a, PAGE, domain);
        assert_eq!(original.hashed_blocks(), 0);
        assert!(original.covered_tokens() > SHARED);
        let domains = [domain, [1; 32], [2; 32], [3; 32]];
        for &other in &domains[1..] {
            assert_eq!(
                cache.chain_for(&a, PAGE, other).hashed_blocks(),
                a.len() / PAGE
            );
        }
        let b = encode(&mut cache, "<｜Assistant｜>", "<｜User｜>");
        // Prepare C from B before either is admitted: B's longer token match
        // must not promote hashes from the unverified part of A's allocation.
        let c = encode(&mut cache, "<｜Assistant｜>", "<think>");
        assert_eq!(cache.len(), 3, "cross-session hits retain their source");
        assert_eq!(cache.entries[2].ids, a);
        let seed = cache.entries[0]
            .chains
            .matching(PAGE, domain)
            .expect("C inherited B's seed");
        assert!(Arc::ptr_eq(&seed.chain, &original));
        let saved = seed.covered;
        assert!(saved > 0 && saved <= SHARED);
        assert!(cache.exact_chain(&c, PAGE, domain).is_none());
        assert!(cache.exact_chain(&a, PAGE * 2, domain).is_none());
        assert!(cache.exact_chain(&a, PAGE, [8; 32]).is_none());
        let mut edited = a.to_vec();
        edited[0] ^= 1; // Same length and tail fingerprint do not prove equal IDs.
        assert!(cache.exact_chain(&edited, PAGE, domain).is_none());
        for ids in [&c, &b] {
            assert_eq!(ids.len(), a.len());
            for domain in domains {
                let built = cache.chain_for(ids, PAGE, domain);
                let fresh = BlockChain::new(PAGE, domain, ids);
                assert_eq!(built.hashes(), fresh.hashes());
                assert_eq!(built.tokens(), ids.len());
                assert!(built.covered_tokens() < built.tokens());
                assert_eq!(built.hashed_blocks(), fresh.blocks() - saved / PAGE);
                assert!(Arc::ptr_eq(
                    &built,
                    &cache.exact_chain(ids, PAGE, domain).unwrap()
                ));
            }
        }
        for (page, other_domain) in [(PAGE, [8; 32]), (PAGE * 2, domain)] {
            let cold = cache.chain_for(&b, page, other_domain);
            assert_eq!(cold.hashed_blocks(), cold.blocks());
            assert_eq!(
                cold.hashes(),
                BlockChain::new(page, other_domain, &b).hashes()
            );
        }
    }

    #[test]
    fn a_chain_attaches_to_its_render_not_the_front_of_the_cache() {
        let front = crate::recipe_conformance::dsml_frontend();
        let tokenizer = crate::recipe_conformance::tokenizer();
        let a = serde_json::json!({
            "messages": [{"role": "user", "content": "A ".repeat(4_000)}],
            "max_tokens": 16
        });
        let b = serde_json::json!({
            "messages": [{"role": "user", "content": "B ".repeat(4_000)}],
            "max_tokens": 16
        });
        let ra = crate::recipe_conformance::ember_rendered(&front, &a).expect("a renders");
        let rb = crate::recipe_conformance::ember_rendered(&front, &b).expect("b renders");
        let mut cache = PromptTokenCache::new();
        let (ids_a, _) = cache
            .encode(
                &tokenizer,
                ra.text,
                ra.special_ranges,
                ra.replay_end.unwrap(),
            )
            .expect("a encodes");
        let (ids_b, _) = cache
            .encode(
                &tokenizer,
                rb.text,
                rb.special_ranges,
                rb.replay_end.unwrap(),
            )
            .expect("b encodes");
        assert_eq!(
            cache.entries.first().map(|entry| entry.ids.as_slice()),
            Some(ids_b.as_slice()),
            "b is the front render"
        );
        let domain = [3u8; 32];
        let first = cache.chain_for(&ids_a, 128, domain);
        assert_eq!(first.hashed_blocks(), first.blocks());
        assert!(
            cache
                .entries
                .iter()
                .any(|entry| entry.ids == ids_a && entry.chains.matching(128, domain).is_some()),
            "a's chain is attached to a's render, not to the front"
        );
        let second = cache.chain_for(&ids_a, 128, domain);
        assert_eq!(
            second.hashed_blocks(),
            0,
            "the second call reuses a's whole covered prefix"
        );
        assert_eq!(second.hashes(), first.hashes());
    }

    #[test]
    fn the_cut_offsets_are_the_full_encodes_edges() {
        let tokenizer = tokenizer();
        let (text, ranges) = render();
        let full = tokenizer
            .encode_prompt_with_edges(&text, &ranges)
            .expect("full encode");
        let cuts = tokenizer
            .prompt_cut_offsets(&text, &ranges, text.len())
            .expect("cut offsets");
        let edges: Vec<usize> = full.edges.iter().map(|(byte, _)| *byte).collect();
        assert_eq!(cuts, edges, "every legal cut has a token index");
        assert!(
            cuts.len() > ranges.len() * 2 + 2,
            "a plain segment contributes its piece boundaries: {} cuts",
            cuts.len()
        );
    }

    #[test]
    fn a_changed_system_prompt_does_not_reuse_the_conversation() {
        let tokenizer = tokenizer();
        let (text, ranges) = render();
        let mut cache = PromptTokenCache::new();
        cache
            .encode(&tokenizer, text, ranges, 0)
            .expect("first encode");
        let (other, other_ranges) = render();
        let mut changed = other.replacen("coding", "mathss", 1);
        assert_eq!(changed.len(), other.len());
        changed.push('A');
        let boundary = changed.len();
        let (ids, at) = cache
            .encode(&tokenizer, changed.clone(), other_ranges.clone(), boundary)
            .expect("changed encode");
        let full = tokenizer
            .encode_prompt_split(&changed, &other_ranges, boundary)
            .expect("full encode");
        assert_eq!((ids.as_ref(), at), (&full.0, full.1));
        // The render diverges at "coding"/"mathss", so only the shared
        // preamble can be reused. A piece boundary may let that be the whole
        // words before the change, never the conversation after it.
        assert_eq!(cache.stats().hits, 1);
        assert!(
            cache.stats().reused_tokens * 2 < full.0.len() as u64,
            "a changed system prompt must not reuse the conversation: {:?}",
            cache.stats()
        );
        assert_eq!(cache.stats().misses, 1);
    }

    /// A render shaped like the fleet's: BOS and the system marker, the system
    /// turn, one user turn, then the generation header.
    fn fleet_render(system: &str) -> (String, Vec<Range<usize>>) {
        let mut text = String::new();
        let mut ranges = Vec::new();
        let special = |text: &mut String, ranges: &mut Vec<Range<usize>>, spelling: &str| {
            let start = text.len();
            text.push_str(spelling);
            ranges.push(start..text.len());
        };
        special(&mut text, &mut ranges, "<｜begin▁of▁sentence｜>");
        special(&mut text, &mut ranges, "<｜System｜>");
        text.push_str(system);
        special(&mut text, &mut ranges, "<｜User｜>");
        text.push_str("Run the tests and report the result.\n");
        special(&mut text, &mut ranges, "<｜Assistant｜>");
        let think = text.len();
        text.push_str("<think>");
        ranges.push(think..text.len());
        (text, ranges)
    }

    /// Two sessions interleaved, as the fleet replay sends them. Every render
    /// shares `BOS`, the system marker and any common preamble, so the first
    /// in-turn render of a session matches the *other* session's render in
    /// that preamble. That cross hit must not evict the other session's
    /// render; if it does, the next prompt matches the one remaining entry in
    /// the preamble again and the cache never holds a conversation's prefix
    /// (`david/ember#455` follow-up).
    #[test]
    fn a_cross_conversation_hit_keeps_the_render_it_matched() {
        let tokenizer = tokenizer();
        let (a, a_ranges) = fleet_render("You are a coding assistant.\n\n");
        let (b, b_ranges) = fleet_render("You are a math assistant.\n\nSecond session.\n");
        let mut cache = PromptTokenCache::new();

        let boundary = a_ranges.last().expect("ranges").start;
        let (a_ids, _) = cache
            .encode(&tokenizer, a.clone(), a_ranges.clone(), boundary)
            .expect("a's first turn");
        assert_eq!(cache.stats().misses, 1);

        let b_boundary = b_ranges.last().expect("ranges").start;
        let (b_ids, _) = cache
            .encode(&tokenizer, b.clone(), b_ranges.clone(), b_boundary)
            .expect("b's first turn");
        assert_eq!(cache.stats().hits, 1);
        let shared = cache.stats().reused_tokens;
        assert!(
            shared > 0 && shared * 2 < b_ids.len() as u64,
            "the cross-session match is the shared preamble only: {:?}",
            cache.stats()
        );
        assert_eq!(cache.len(), 2, "the matched render is still resident");

        // A's next turn appends its answer, a user message and a new header.
        let mut next = a.clone();
        let mut next_ranges = a_ranges.clone();
        next.push_str("The tests pass.\n");
        let user = next.len();
        next.push_str("<｜User｜>");
        next_ranges.push(user..next.len());
        next.push_str("And the lints?\n");
        let header = next.len();
        next.push_str("<｜Assistant｜>");
        next_ranges.push(header..next.len());
        let think = next.len();
        next.push_str("<think>");
        next_ranges.push(think..next.len());

        let boundary = think;
        let (next_ids, at) = cache
            .encode(&tokenizer, next.clone(), next_ranges.clone(), boundary)
            .expect("a's next turn");
        let full = tokenizer
            .encode_prompt_split(&next, &next_ranges, boundary)
            .expect("full encode");
        assert_eq!(
            (next_ids.as_ref(), at),
            (&full.0, full.1),
            "reuse must equal a full encode"
        );
        assert_eq!(
            cache.stats().hits,
            2,
            "a's next turn hits its own render: {:?}",
            cache.stats()
        );
        assert_eq!(
            cache.stats().reused_tokens,
            shared + a_ids.len() as u64,
            "a's whole previous prompt is reused: {:?}",
            cache.stats()
        );
        // a's cold prompt, b's suffix past the shared preamble, and a's next
        // suffix. Nothing else was encoded.
        let encoded =
            a_ids.len() + (b_ids.len() as u64 - shared) as usize + (full.0.len() - a_ids.len());
        assert_eq!(
            cache.stats().encoded_tokens,
            encoded as u64,
            "only each turn's new suffix is encoded: {:?}",
            cache.stats()
        );
    }

    fn dsml_opts() -> ember_core::RenderOptions {
        let mut opts = ember_core::RenderOptions::default();
        opts.style.format = ember_core::chat::ChatFormat::DeepSeek;
        opts.enable_thinking = Some(true);
        opts.reasoning_effort = Some("high".into());
        opts
    }

    fn dsml_key() -> RenderKey<'static> {
        RenderKey {
            thinking: true,
            drop_thinking: true,
            effort: Some("high".into()),
            tool_choice_required: false,
            response_format: None,
            tools: RenderTools::Borrowed(&[]),
        }
    }

    fn turn_one() -> Vec<Message> {
        vec![
            Message::system("You are a coding assistant."),
            Message::user("Add 2 and 3."),
        ]
    }

    fn turn_two(previous: &[Message]) -> Vec<Message> {
        let mut next = previous.to_vec();
        next.push(Message::assistant("5"));
        next.push(Message::user("Now double it."));
        next
    }

    /// The render cache's prefix plus the encoder's continuation must equal a
    /// full render of the next turn, and the reuse counters must name it.
    #[test]
    fn a_growing_render_continues_a_stored_prefix() {
        let front = crate::recipe_conformance::dsml_frontend();
        let opts = dsml_opts();
        let key = dsml_key();
        let previous = turn_one();
        let rendered = front
            .render_prompt(&previous, None, &opts)
            .expect("the previous turn renders");
        let mut cache = PromptTokenCache::new();
        cache.store_render(
            previous.clone(),
            RenderStore::Full(key.clone()),
            previous.len(),
            &rendered,
        );
        let next = turn_two(&previous);
        let hit = cache
            .render_prefix(&next, &key)
            .expect("the next turn extends the previous render");
        assert_eq!(hit.covered, previous.len());
        assert_eq!(hit.start, previous.len());
        assert_eq!(hit.last_role, "user");
        assert!(
            hit.prefix.text().ends_with("Add 2 and 3."),
            "the prefix stops before the assistant header: {:?}",
            hit.prefix.text()
        );
        assert!(hit
            .prefix
            .special_ranges()
            .iter()
            .all(|range| range.end <= hit.prefix.text().len()));
        let full = front
            .render_prompt(&next, None, &opts)
            .expect("the full next turn renders");
        let continued = front
            .render_prompt_continuing_parts(
                &next[hit.covered..],
                hit.start,
                &opts,
                &hit.prefix.text(),
                &hit.prefix.special_ranges(),
                hit.prefix.leading_system_end,
                Some(hit.last_role.as_str()),
                false,
            )
            .expect("the continuation renders");
        assert_eq!(continued, full, "the continuation is the full render");
        cache.note_render_use(hit.prefix.text().len());
        let stats = cache.stats();
        assert_eq!(stats.render_hits, 1);
        assert_eq!(stats.render_reused_bytes, hit.prefix.text().len() as u64);
    }

    /// A different option set, a list that is not a strict extension, and a
    /// list that does not start with the cached messages are all misses; the
    /// caller then renders in full.
    #[test]
    fn a_render_prefix_needs_the_same_key_and_a_strict_extension() {
        let front = crate::recipe_conformance::dsml_frontend();
        let opts = dsml_opts();
        let key = dsml_key();
        let previous = turn_one();
        let rendered = front
            .render_prompt(&previous, None, &opts)
            .expect("the previous turn renders");
        let mut cache = PromptTokenCache::new();
        cache.store_render(
            previous.clone(),
            RenderStore::Full(key.clone()),
            previous.len(),
            &rendered,
        );
        let next = turn_two(&previous);
        let mut other = key.clone();
        other.thinking = false;
        assert!(cache.render_prefix(&next, &other).is_none());
        assert!(
            cache.render_prefix(&previous, &key).is_none(),
            "an equal list is not a continuation"
        );
        assert!(
            cache.render_prefix(&previous[..1], &key).is_none(),
            "a shorter list cannot extend the cache"
        );
        let mut edited = next.clone();
        edited[0] = Message::system("A different system turn.");
        assert!(cache.render_prefix(&edited, &key).is_none());
        assert_eq!(cache.stats().render_hits, 0);
    }

    #[test]
    fn a_covered_call_requires_identical_argument_order_and_a_fresh_call_group() {
        let front = crate::recipe_conformance::dsml_frontend();
        let opts = dsml_opts();
        let key = dsml_key();
        let mut call = Message::assistant("");
        call.tool_calls.push(ember_core::chat::ToolCallMessage {
            id: Some("call".into()),
            name: "sum".into(),
            arguments: serde_json::json!({"terms": [{"a": 1, "b": 2}]}),
        });
        let mut previous = turn_one();
        previous.push(call.clone());
        let rendered = front.render_prompt(&previous, None, &opts).unwrap();
        let mut cache = PromptTokenCache::new();
        cache.store_render(
            previous.clone(),
            RenderStore::Full(key.clone()),
            previous.len(),
            &rendered,
        );
        let mut next = previous;
        next.push(Message::user("More"));
        assert!(cache.render_prefix(&next, &key).is_none());
        *next.last_mut().unwrap() = call;
        assert!(cache.render_prefix(&next, &key).is_some());

        // Ordered identity is recursive, even for an object inside an array.
        next[2].tool_calls[0].arguments = serde_json::json!({"terms": [{"b": 2, "a": 1}]});
        assert!(cache.render_prefix(&next, &key).is_none());
        let changed = front.render_prompt(&next[..3], None, &opts).unwrap();
        assert_ne!(rendered.text, changed.text);
    }

    #[test]
    fn a_render_key_compares_nested_schema_fields_in_output_order() {
        let mut a = dsml_key();
        a.tools
            .to_mut()
            .push(serde_json::json!({"fields": [{"a": 1, "b": 2}]}));
        let mut b = a.clone();
        b.tools.to_mut()[0] = serde_json::json!({"fields": [{"b": 2, "a": 1}]});
        // The representation itself is not part of the key: lookup borrows
        // the request tree while the ring stores the same declarations owned.
        let borrowed = RenderKey {
            tools: RenderTools::Borrowed(a.tools.as_ref()),
            ..dsml_key()
        };
        assert_eq!(a, borrowed);
        assert_eq!(hash_render_key(&a), hash_render_key(&borrowed));
        assert_ne!(b, borrowed);
        assert_ne!(a, b);

        b.tools.clone_from(&a.tools);
        a.response_format = Some(serde_json::json!({"a": 1, "b": 2}));
        b.response_format = Some(serde_json::json!({"b": 2, "a": 1}));
        assert_ne!(a, b);

        a.response_format = Some(serde_json::json!({"value": -0.0}));
        b.response_format = Some(serde_json::json!({"value": 0.0}));
        assert_ne!(a, b);
    }

    #[test]
    fn a_newer_history_match_with_a_different_schema_does_not_hide_the_right_key() {
        let previous = turn_one();
        let next = turn_two(&previous);
        let front = crate::recipe_conformance::dsml_frontend();
        let mut wanted = dsml_key();
        wanted
            .tools
            .to_mut()
            .push(serde_json::json!({"type": "function", "function": {
                "name": "lookup", "parameters": {"type": "object", "properties": {"a": {}, "b": {}}}
            }}));
        let mut other = wanted.clone();
        other.tools.to_mut()[0]["function"]["parameters"]["properties"] =
            serde_json::json!({"b": {}, "a": {}});
        let mut cache = PromptTokenCache::new();
        for key in [&wanted, &other] {
            let rendered = front
                .render_prompt(&previous, Some(&key.tools), &dsml_opts())
                .unwrap();
            cache.store_render(
                previous.clone(),
                RenderStore::Full(key.clone()),
                previous.len(),
                &rendered,
            );
        }
        let hit = cache.render_prefix(&next, &wanted).unwrap();
        assert!(Arc::ptr_eq(&hit.prefix, &cache.render[1].prefix));
        assert_eq!(hit.key_hash, hash_render_key(&wanted));
        // A fingerprint collision may cost a comparison but cannot authorize
        // the newest entry, even if its history and byte counts match.
        cache.render[0].key_hash = hit.key_hash;
        let hit = cache.render_prefix(&next, &wanted).unwrap();
        assert!(Arc::ptr_eq(&hit.prefix, &cache.render[1].prefix));

        // Full-render interning also needs exact equality: the first
        // candidate can collide while a later candidate owns the right key.
        cache.interned_keys[0].hash = hash_render_key(&other);
        let rendered = front
            .render_prompt(&next, Some(&other.tools), &dsml_opts())
            .unwrap();
        let start = next.len();
        cache.store_render(next, RenderStore::Full(other), start, &rendered);
        assert_eq!(cache.interned_keys.len(), 2);
        assert!(Arc::ptr_eq(&cache.render[0].key, &cache.render[1].key));
        assert_eq!(cache.render[0].key_hash, cache.interned_keys[1].hash);
    }

    #[test]
    fn storing_a_continuation_supersedes_its_parent_not_an_interleaved_peer() {
        let front = crate::recipe_conformance::dsml_frontend();
        let opts = dsml_opts();
        let key = dsml_key();
        let mut cache = PromptTokenCache::new();
        let store =
            |cache: &mut PromptTokenCache, messages: &[Message], parent: Option<&RenderHit>| {
                let rendered = front.render_prompt(messages, None, &opts).unwrap();
                cache.store_render(
                    messages.to_vec(),
                    parent.map_or_else(|| RenderStore::Full(key.clone()), RenderStore::Continued),
                    messages.len(),
                    &rendered,
                );
            };
        let first = turn_one();
        store(&mut cache, &first, None);
        let next = turn_two(&first);
        let parent = cache.render_prefix(&next, &key).unwrap();
        let peer = vec![Message::user("a different session")];
        store(&mut cache, &peer, None);
        store(&mut cache, &next, Some(&parent));
        assert_eq!(cache.render.len(), 2);
        assert!(cache.render_prefix(&turn_two(&peer), &key).is_some());
        assert!(cache.render_prefix(&turn_two(&next), &key).is_some());
    }

    /// Only a render that published the assistant header can seed a prefix;
    /// without its replay boundary there is no safe cut.
    #[test]
    fn a_render_without_a_generation_header_is_not_stored() {
        let previous = turn_one();
        let mut cache = PromptTokenCache::new();
        cache.store_render(
            previous.clone(),
            RenderStore::Full(dsml_key()),
            previous.len(),
            &RenderedPrompt {
                text: "<｜begin▁of▁sentence｜><｜User｜>Add 2 and 3.".into(),
                special_ranges: Vec::new(),
                replay_end: None,
                leading_system_end: None,
                shared_context_end: None,
                continues_marker: false,
            },
        );
        let next = turn_two(&previous);
        assert!(cache.render_prefix(&next, &dsml_key()).is_none());
    }

    /// A start that does not cover the stored messages is a caller bug and
    /// must not seed a prefix either.
    #[test]
    fn a_render_prefix_must_cover_every_stored_message() {
        let front = crate::recipe_conformance::dsml_frontend();
        let opts = dsml_opts();
        let previous = turn_one();
        let rendered = front
            .render_prompt(&previous, None, &opts)
            .expect("the previous turn renders");
        let mut cache = PromptTokenCache::new();
        cache.store_render(
            previous.clone(),
            RenderStore::Full(dsml_key()),
            previous.len() - 1,
            &rendered,
        );
        let next = turn_two(&previous);
        assert!(cache.render_prefix(&next, &dsml_key()).is_none());
    }

    /// A fast session that advances many turns supersedes its own previous
    /// render in place rather than filling the ring with stale self-copies and
    /// evicting a peer paused on a slow tool call. Its cached block chain also
    /// carries forward so `chain_for` extends incrementally instead of rehashing.
    #[test]
    fn a_fast_session_supersedes_its_previous_turn_without_evicting_a_paused_peer() {
        let front = crate::recipe_conformance::dsml_frontend();
        let tokenizer = crate::recipe_conformance::tokenizer();
        let domain = [9u8; 32];
        let page = 128;

        let mut slow_msgs = vec![
            Message::system("Shared harness instructions.\n".repeat(40)),
            Message::user("Slow session waiting on a 50s tool call. ".repeat(30)),
        ];
        let mut fast_msgs = vec![
            Message::system("Shared harness instructions.\n".repeat(40)),
            Message::user("Fast session running quick edits. ".repeat(30)),
        ];

        let mut cache = PromptTokenCache::with_limits(2, MAX_BYTES);

        let r_slow0 = front
            .render_prompt(&slow_msgs, None, &dsml_opts())
            .expect("slow turn 0");
        let (slow_ids0, _) = cache
            .encode(
                &tokenizer,
                r_slow0.text,
                r_slow0.special_ranges,
                r_slow0.replay_end.expect("slow replay_end"),
            )
            .expect("slow turn 0 encode");
        let _ = cache.chain_for(&slow_ids0, page, domain);

        let r_fast0 = front
            .render_prompt(&fast_msgs, None, &dsml_opts())
            .expect("fast turn 0");
        let (fast_ids0, _) = cache
            .encode(
                &tokenizer,
                r_fast0.text,
                r_fast0.special_ranges,
                r_fast0.replay_end.expect("fast replay_end"),
            )
            .expect("fast turn 0 encode");
        let _ = cache.chain_for(&fast_ids0, page, domain);
        assert_eq!(cache.len(), 2, "both sessions fit in the 2-slot ring");

        // Advance `fast` for 8 turns while `slow` stays parked.
        for turn in 1..=8 {
            fast_msgs.push(Message::assistant(format!("Applied edit #{turn}.")));
            fast_msgs.push(Message::user(format!("Check result #{turn}.")));
            let r_fast = front
                .render_prompt(&fast_msgs, None, &dsml_opts())
                .expect("fast next turn");
            let boundary = r_fast.replay_end.expect("fast replay_end");
            let (ids, at) = cache
                .encode(
                    &tokenizer,
                    r_fast.text.clone(),
                    r_fast.special_ranges.clone(),
                    boundary,
                )
                .expect("fast next encode");
            let full = tokenizer
                .encode_prompt_split(&r_fast.text, &r_fast.special_ranges, boundary)
                .expect("full fast");
            assert_eq!((ids.as_ref(), at), (&full.0, full.1));
            assert_eq!(
                cache.len(),
                2,
                "superseding fast's own turn keeps slow resident at turn {turn}"
            );
            let chain = cache.chain_for(&ids, page, domain);
            let fresh = BlockChain::new(page, domain, &ids);
            assert_eq!(chain.hashes(), fresh.hashes());
            assert!(
                chain.hashed_blocks() <= 1,
                "superseded fast turn carried its chain forward: hashed {} of {}",
                chain.hashed_blocks(),
                chain.blocks()
            );
        }

        // Now `slow` wakes up and sends its next turn: it must still hit its
        // full previous prompt rather than only the shared system preamble.
        slow_msgs.push(Message::assistant("Wait completed."));
        slow_msgs.push(Message::user("Continue with the verification."));
        let r_slow1 = front
            .render_prompt(&slow_msgs, None, &dsml_opts())
            .expect("slow turn 1");
        let boundary = r_slow1.replay_end.expect("slow1 replay_end");
        let before = cache.stats();
        let (slow_ids1, at1) = cache
            .encode(
                &tokenizer,
                r_slow1.text.clone(),
                r_slow1.special_ranges.clone(),
                boundary,
            )
            .expect("slow turn 1 encode");
        let full_slow1 = tokenizer
            .encode_prompt_split(&r_slow1.text, &r_slow1.special_ranges, boundary)
            .expect("full slow1");
        assert_eq!((slow_ids1.as_ref(), at1), (&full_slow1.0, full_slow1.1));
        let reused = cache.stats().reused_tokens - before.reused_tokens;
        assert!(
            reused >= (slow_ids0.len() - 2) as u64,
            "slow session was not evicted by fast's turns: reused {reused} of {}",
            slow_ids0.len()
        );
    }

    #[test]
    fn shortening_a_system_turn_preserves_the_full_encodes_boundaries() {
        let front = crate::recipe_conformance::dsml_frontend();
        let tokenizer = crate::recipe_conformance::tokenizer();
        let render = |system: &str| {
            front
                .render_prompt(
                    &[Message::system(system), Message::user("Run")],
                    None,
                    &dsml_opts(),
                )
                .unwrap()
        };
        let old = render("Shared café\n\nNotes for later.");
        for system in ["Shared", "Shared café", "Shared café\n\nNotes"] {
            let mut cache = PromptTokenCache::new();
            cache
                .encode(
                    &tokenizer,
                    old.text.clone(),
                    old.special_ranges.clone(),
                    old.replay_end.unwrap(),
                )
                .unwrap();
            let new = render(system);
            let replay = new.replay_end.unwrap();
            let leading = new.leading_system_end.unwrap();
            let full = tokenizer
                .encode_prompt_with_edges(&new.text, &new.special_ranges)
                .unwrap();
            let (ids, at, head) = cache
                .encode_with_leading(
                    &tokenizer,
                    new.text,
                    new.special_ranges,
                    replay,
                    Some(leading),
                )
                .unwrap();
            // The user marker now starts inside the old plain system segment.
            assert_eq!(cache.stats().hits, 1);
            assert_eq!(*ids, full.ids);
            assert_eq!(at, edge_index(&full.edges, replay).unwrap());
            assert_eq!(
                head,
                Some(edge_index(&full.edges, leading).unwrap()),
                "{system}"
            );
        }
    }

    #[test]
    fn sparse_suffix_edges_preserve_interior_queries_and_later_forks() {
        let tokenizer = tokenizer();
        let (text, ranges) = render();
        let cut = ranges[0].end;
        let replay = ranges.last().unwrap().start;
        let (_, tail) = tail_edge_window(
            &ChunkedText::from_string(text.clone()),
            &ChunkedRanges::from_vec(ranges.clone()),
            replay,
        );
        let full = tokenizer.encode_prompt_with_edges(&text, &ranges).unwrap();
        let sparse = tokenizer
            .encode_prompt_from_with_tail_edges(&text, &ranges, cut, tail)
            .unwrap();
        let base = edge_index(&full.edges, cut).unwrap();
        assert_eq!(sparse.ids, full.ids[base..]);
        let expected: Vec<_> = full
            .edges
            .iter()
            .copied()
            .filter(|&(b, _)| {
                b >= cut && (b >= tail || ranges.iter().any(|r| b == r.start || b == r.end))
            })
            .map(|(b, t)| (b, t - base))
            .collect();
        assert_eq!(sparse.edges, expected);

        let (inside, tokens) = full
            .edges
            .iter()
            .copied()
            .find(|&(b, _)| cut < b && b < ranges[1].start)
            .unwrap();
        assert!(edge_index(&sparse.edges, inside).is_none());
        let not_edge = (cut + 1..ranges[1].start)
            .find(|&b| text.is_char_boundary(b) && edge_index(&full.edges, b).is_none())
            .unwrap();
        for (boundary, leading) in [
            (replay, None),
            (replay, Some(inside)),
            (replay, Some(not_edge)),
            (inside, None),
            (not_edge, None),
        ] {
            let mut cache = PromptTokenCache::new();
            cache
                .encode(
                    &tokenizer,
                    text[..cut].to_owned(),
                    ranges[..1].to_vec(),
                    cut,
                )
                .unwrap();
            let result = cache.encode_with_leading(
                &tokenizer,
                text.clone(),
                ranges.clone(),
                boundary,
                leading,
            );
            let Some(at) = edge_index(&full.edges, boundary) else {
                assert!(result.unwrap_err().to_string().contains("is not an edge"));
                continue;
            };
            let (ids, got, head) = result.unwrap();
            assert_eq!(ids.as_slice(), full.ids);
            assert_eq!(
                (got, head),
                (at, leading.and_then(|b| edge_index(&full.edges, b)))
            );
            assert_eq!(cache.stats().reused_tokens, base as u64);

            // Fork at an interior piece of the now-cached suffix, even when
            // its edge was not retained. The full common prefix is reusable.
            let mut fork = text[..inside].to_owned();
            fork.push_str("<｜User｜>");
            let end = fork.len();
            let fork_ranges = vec![ranges[0].clone(), inside..end];
            let oracle = tokenizer
                .encode_prompt_split(&fork, &fork_ranges, end)
                .unwrap();
            let (ids, got) = cache.encode(&tokenizer, fork, fork_ranges, end).unwrap();
            assert_eq!((ids.as_slice(), got), (oracle.0.as_slice(), oracle.1));
            assert_eq!(cache.stats().reused_tokens, (base + tokens) as u64);
        }
    }

    /// Cached entries keep structural edges across the whole prompt and piece
    /// edges only for the final plain segment before the assistant header,
    /// avoiding 16 B/piece bloat on earlier turns.
    #[test]
    fn cached_entries_drop_piece_edges_from_earlier_turns() {
        let front = crate::recipe_conformance::dsml_frontend();
        let tokenizer = crate::recipe_conformance::tokenizer();
        let mut msgs = vec![
            Message::system("You are a coding assistant."),
            Message::user("alpha beta gamma delta ".repeat(500)),
            Message::assistant("Done with turn one."),
            Message::user("Now run the check."),
        ];
        let r = front
            .render_prompt(&msgs, None, &dsml_opts())
            .expect("render");
        let boundary = r.replay_end.expect("replay_end");
        let full = tokenizer
            .encode_prompt_with_edges(&r.text, &r.special_ranges)
            .expect("full with all piece edges");

        let mut cache = PromptTokenCache::new();
        let (ids, at) = cache
            .encode(
                &tokenizer,
                r.text.clone(),
                r.special_ranges.clone(),
                boundary,
            )
            .expect("cache encode");
        assert_eq!(*ids, full.ids);
        assert_eq!(
            at,
            edge_index(&full.edges, boundary).expect("boundary edge")
        );
        let stored_edges = cache.entries[0].edges.len();
        assert!(
            stored_edges * 10 < full.edges.len(),
            "earlier turn piece edges are omitted: stored {stored_edges} vs full {}",
            full.edges.len()
        );

        // Appending a second user message still cuts at a piece boundary inside
        // the final plain segment and matches the full encode bit-for-bit.
        msgs.push(Message::user("And print the summary."));
        let r2 = front
            .render_prompt(&msgs, None, &dsml_opts())
            .expect("render 2");
        let boundary2 = r2.replay_end.expect("replay_end 2");
        let (ids2, at2) = cache
            .encode(
                &tokenizer,
                r2.text.clone(),
                r2.special_ranges.clone(),
                boundary2,
            )
            .expect("cache encode 2");
        let full2 = tokenizer
            .encode_prompt_with_edges(&r2.text, &r2.special_ranges)
            .expect("full 2");
        assert_eq!(*ids2, full2.ids);
        assert_eq!(Some(at2), edge_index(&full2.edges, boundary2));
        let (end, start) = tail_edge_window(
            &ChunkedText::from_string(r2.text.clone()),
            &ChunkedRanges::from_vec(r2.special_ranges.clone()),
            boundary2,
        );
        let retained: Vec<_> = full2
            .edges
            .into_iter()
            .filter(|&(byte, _)| {
                (start..=end).contains(&byte)
                    || byte == 0
                    || byte == r2.text.len()
                    || r2
                        .special_ranges
                        .iter()
                        .any(|r| byte == r.start || byte == r.end)
            })
            .collect();
        assert_eq!(*cache.entries[0].edges, retained);
    }

    #[test]
    fn deferred_best_cut_and_reverse_chain_handle_prefix_divergences() {
        let front = crate::recipe_conformance::dsml_frontend();
        let tokenizer = crate::recipe_conformance::tokenizer();
        let shared = "Shared tool specification paragraph.\n".repeat(40);
        let mut cache = PromptTokenCache::new();
        let domain = [0x5au8; 32];

        // Seed 6 sessions sharing `shared` plus an adversarial entry whose tail
        // after `cur_cut` matches session 0 even though its early system text
        // diverges — verifying deferred prefix verification rejects it.
        let mut s0_msgs = Vec::new();
        for s in 0..6usize {
            let msgs = vec![
                Message::system(&shared),
                Message::user(format!("Session {s} question alpha.")),
            ];
            let r = front
                .render_prompt(&msgs, None, &dsml_opts())
                .expect("render");
            let boundary = r.replay_end.expect("replay_end");
            let (ids, at) = cache
                .encode(&tokenizer, r.text, r.special_ranges, boundary)
                .expect("seed encode");
            let chain = cache.chain_for(&ids, 16, domain);
            assert_eq!(
                chain.hashes(),
                BlockChain::new(16, domain, &ids).hashes(),
                "seed chain parity for session {s}"
            );
            if s == 0 {
                s0_msgs = msgs;
                assert!(at > 0);
            }
        }
        // Adversarial entry: different byte near start of system prompt,
        // identical suffix to session 0's turn 1.
        let mut alt_shared = shared.clone();
        alt_shared.replace_range(0..1, "X");
        let adv_msgs = vec![
            Message::system(&alt_shared),
            Message::user("Session 0 question alpha."),
            Message::assistant("Session 0 reply."),
            Message::user("Session 0 follow-up."),
        ];
        let adv_r = front
            .render_prompt(&adv_msgs, None, &dsml_opts())
            .expect("render adv");
        cache
            .encode(
                &tokenizer,
                adv_r.text,
                adv_r.special_ranges,
                adv_r.replay_end.unwrap(),
            )
            .expect("seed adv");

        // Now continue session 0: must match session 0's turn 0 (NOT the
        // adversarial entry with the longer matching tail) and match full encode.
        s0_msgs.push(Message::assistant("Session 0 reply."));
        s0_msgs.push(Message::user("Session 0 follow-up."));
        let next_r = front
            .render_prompt(&s0_msgs, None, &dsml_opts())
            .expect("render next");
        let boundary = next_r.replay_end.expect("replay_end");
        let full = tokenizer
            .encode_prompt_split(&next_r.text, &next_r.special_ranges, boundary)
            .expect("full next");
        let (ids, at) = cache
            .encode(&tokenizer, next_r.text, next_r.special_ranges, boundary)
            .expect("cached next");
        assert_eq!((ids.as_ref(), at), (&full.0, full.1));

        let chain = cache.chain_for(&ids, 16, domain);
        assert_eq!(
            chain.hashes(),
            BlockChain::new(16, domain, &ids).hashes(),
            "extended chain matches fresh BlockChain::new"
        );
        // Repeating chain_for on the exact same ids reuses the exact chain.
        let chain2 = cache.chain_for(&ids, 16, domain);
        assert_eq!(chain2.hashes(), chain.hashes());
        assert_eq!(chain2.tokens(), ids.len());

        // `ChunkedRanges::agree_limit_from` parity against element-wise prefix check.
        let old = vec![0..4, 10..15, 20..25];
        let new = vec![0..4, 10..16, 20..25];
        let lim = ChunkedRanges::from_vec(old.clone())
            .agree_limit_from(0, &ChunkedRanges::from_vec(new.clone()));
        assert_eq!(lim, Some(15));
        for cut in 0..30 {
            let expected = old.iter().filter(|r| r.end <= cut).collect::<Vec<_>>()
                == new.iter().filter(|r| r.end <= cut).collect::<Vec<_>>();
            assert_eq!(lim.is_none_or(|l| cut < l), expected, "cut={cut}");
        }
    }

    #[test]
    fn c128_round_robin_coding_agents_keep_full_token_and_render_hits_with_interned_tools() {
        const SESSIONS: usize = 128;
        let front = crate::recipe_conformance::dsml_frontend();
        let tokenizer = crate::recipe_conformance::tokenizer();
        let opts = dsml_opts();
        let shared_system = "Shared agent coding instructions and harness rules.\n".repeat(40);
        let mut shared_key = dsml_key();
        shared_key.tools.to_mut().push(serde_json::json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write file contents to the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"}
                    },
                    "required": ["path", "content"]
                }
            }
        }));
        let domain = [0x3cu8; 32];
        let mut cache = PromptTokenCache::new();
        let mut conversations: Vec<Vec<Message>> = (0..SESSIONS)
            .map(|s| {
                vec![
                    Message::system(&shared_system),
                    Message::user(format!(
                        "Session {s:03}: inspect module_{s}.rs and plan fix."
                    )),
                ]
            })
            .collect();
        let mut turn1_len = vec![0usize; SESSIONS];

        // Turn 1 across 128 sessions (past the old 64-entry cliff).
        for s in 0..SESSIONS {
            let rendered = front
                .render_prompt(&conversations[s], None, &opts)
                .expect("turn 1 render");
            cache.store_render(
                conversations[s].clone(),
                RenderStore::Full(shared_key.clone()),
                conversations[s].len(),
                &rendered,
            );
            let boundary = rendered.replay_end.expect("replay_end");
            let (ids, _) = cache
                .encode(&tokenizer, rendered.text, rendered.special_ranges, boundary)
                .expect("turn 1 encode");
            turn1_len[s] = ids.len();
            let _ = cache.chain_for(&ids, 32, domain);
        }
        assert_eq!(cache.len(), SESSIONS);
        assert_eq!(cache.render.len(), SESSIONS);
        assert_eq!(
            cache.interned_keys.len(),
            1,
            "all 128 sessions share one interned RenderKey"
        );
        for entry in cache.render.iter().skip(1) {
            assert!(Arc::ptr_eq(&entry.key, &cache.render[0].key));
        }

        // Turn 2 across all 128 sessions round-robin: every session must hit
        // both render_prefix and its own previous token entry with exact parity.
        let before = cache.stats();
        for s in 0..SESSIONS {
            conversations[s].push(Message::assistant(format!("Inspected module_{s}.rs.")));
            conversations[s].push(Message::user(format!("Now apply patch #{s}.")));
            let hit = cache
                .render_prefix(&conversations[s], &shared_key)
                .expect("render prefix must stay resident past C64");
            assert_eq!(hit.covered, 2);
            let continued = front
                .render_prompt_continuing_parts(
                    &conversations[s][hit.covered..],
                    hit.start,
                    &opts,
                    &hit.prefix.text(),
                    &hit.prefix.special_ranges(),
                    hit.prefix.leading_system_end,
                    Some(hit.last_role.as_str()),
                    false,
                )
                .expect("continued render");
            cache.note_render_use(hit.prefix.text().len());
            if s % 32 == 0 {
                let full_render = front
                    .render_prompt(&conversations[s], None, &opts)
                    .expect("full render");
                assert_eq!(continued, full_render);
            }
            cache.store_render(
                conversations[s].clone(),
                RenderStore::Continued(&hit),
                conversations[s].len(),
                &continued,
            );
            let boundary = continued.replay_end.expect("replay_end 2");
            let reused_before = cache.stats().reused_tokens;
            let (ids, at) = cache
                .encode(
                    &tokenizer,
                    continued.text.clone(),
                    continued.special_ranges.clone(),
                    boundary,
                )
                .expect("turn 2 encode");
            let reused = cache.stats().reused_tokens - reused_before;
            assert!(
                reused >= (turn1_len[s] - 2) as u64,
                "session {s} reused only {reused} of {} tokens",
                turn1_len[s]
            );
            if s % 32 == 0 {
                let full = tokenizer
                    .encode_prompt_split(&continued.text, &continued.special_ranges, boundary)
                    .expect("full encode");
                assert_eq!((ids.as_ref(), at), (&full.0, full.1));
            }
            let chain = cache.chain_for(&ids, 32, domain);
            let fresh = BlockChain::new(32, domain, &ids);
            assert_eq!(chain.hashes(), fresh.hashes());
            assert!(
                chain.hashed_blocks() <= 2,
                "session {s} rehashed {} blocks instead of extending",
                chain.hashed_blocks()
            );
        }
        let after = cache.stats();
        assert_eq!(after.render_hits - before.render_hits, SESSIONS as u64);
        assert_eq!(after.hits - before.hits, SESSIONS as u64);
        assert_eq!(after.misses, before.misses);
        assert_eq!(cache.len(), SESSIONS, "superseding kept 1 slot per session");
        assert_eq!(cache.render.len(), SESSIONS);
        assert_eq!(cache.interned_keys.len(), 1);
    }

    #[test]
    fn render_byte_cap_reclaims_interned_keys_and_refuses_oversized_single_entry() {
        let front = crate::recipe_conformance::dsml_frontend();
        let opts = dsml_opts();
        let msgs_a = vec![
            Message::system("System A"),
            Message::user("Prompt A unique body"),
        ];
        let msgs_b = vec![
            Message::system("System B"),
            Message::user("Prompt B unique body"),
        ];
        let ra = front.render_prompt(&msgs_a, None, &opts).unwrap();
        let rb = front.render_prompt(&msgs_b, None, &opts).unwrap();

        let mut big_key_a = dsml_key();
        big_key_a
            .tools
            .to_mut()
            .push(serde_json::json!({"schema": "A".repeat(4096)}));
        let mut big_key_b = dsml_key();
        big_key_b
            .tools
            .to_mut()
            .push(serde_json::json!({"schema": "B".repeat(4096)}));

        // Tiny budget refuses a single entry + its key.
        let mut tiny = PromptTokenCache::with_render_limits(8, 1024);
        tiny.store_render(
            msgs_a.clone(),
            RenderStore::Full(big_key_a.clone()),
            msgs_a.len(),
            &ra,
        );
        assert!(tiny.render.is_empty());
        assert_eq!(tiny.render_bytes, 0);
        assert_eq!(tiny.interned_key_bytes, 0);

        // Budget large enough for 1 big key + 2 entries, NOT 2 big keys.
        let mut tight = PromptTokenCache::with_render_limits(8, 7000);
        tight.store_render(
            msgs_a.clone(),
            RenderStore::Full(big_key_a.clone()),
            msgs_a.len(),
            &ra,
        );
        tight.store_render(
            msgs_b.clone(),
            RenderStore::Full(big_key_a.clone()),
            msgs_b.len(),
            &rb,
        );
        assert_eq!(
            tight.render.len(),
            2,
            "interned key lets both entries fit in 7000 B"
        );
        assert_eq!(tight.interned_keys.len(), 1);

        // Storing a distinct 4 KiB key evicts old entries and reclaims `big_key_a`.
        tight.store_render(
            msgs_b.clone(),
            RenderStore::Full(big_key_b.clone()),
            msgs_b.len(),
            &rb,
        );
        assert_eq!(tight.render.len(), 1);
        assert_eq!(tight.interned_keys.len(), 1);
        assert_eq!(tight.render[0].key.as_ref(), &big_key_b);
        assert!(tight.render_bytes + tight.interned_key_bytes <= 7000);

        // Lookup releases the lock while the caller renders the suffix.
        // Holding a hit must not keep its evicted 4 KiB schema charged against
        // the other request, nor let the continuation bypass its own charge.
        let next = turn_two(&msgs_b);
        let hit = tight.render_prefix(&next, &big_key_b).unwrap();
        tight.store_render(
            msgs_a.clone(),
            RenderStore::Full(big_key_a),
            msgs_a.len(),
            &ra,
        );
        assert_eq!(tight.render.len(), 1);
        assert!(hit.interned_key.upgrade().is_none());
        let rendered = front.render_prompt(&next, None, &opts).unwrap();
        let start = next.len();
        tight.store_render(next, RenderStore::Continued(&hit), start, &rendered);
        assert_eq!(tight.render.len(), 1);
        assert_eq!(tight.render[0].key.as_ref(), &big_key_b);
        assert_eq!(tight.interned_key_bytes, render_key_bytes(&big_key_b));
        assert!(tight.render_bytes + tight.interned_key_bytes <= 7000);
    }

    #[test]
    fn phase0_supersede_seed_matches_linear_scan_with_adversarial_tail_collisions() {
        let front = crate::recipe_conformance::dsml_frontend();
        let tokenizer = crate::recipe_conformance::tokenizer();
        let opts = dsml_opts();
        let shared_tail = "X".repeat(200);
        let mut cache = PromptTokenCache::new();

        // Entry 1 (adversarial): identical 200-byte tail right before
        // `<｜Assistant｜>` and identical supersede_cut length, but differs at
        // byte 0 of system prompt.
        let adv = vec![Message::system("ZZZZ prefix"), Message::user(&shared_tail)];
        let real = vec![Message::system("AAAA prefix"), Message::user(&shared_tail)];
        let r_real = front.render_prompt(&real, None, &opts).unwrap();
        let r_adv = front.render_prompt(&adv, None, &opts).unwrap();
        assert_eq!(r_real.replay_end, r_adv.replay_end);
        cache
            .encode(
                &tokenizer,
                r_real.text.clone(),
                r_real.special_ranges.clone(),
                r_real.replay_end.unwrap(),
            )
            .unwrap();
        cache
            .encode(
                &tokenizer,
                r_adv.text.clone(),
                r_adv.special_ranges.clone(),
                r_adv.replay_end.unwrap(),
            )
            .unwrap();
        // `adv` is at index 0 (MRU) and collides on `(supersede_cut, supersede_tail_hash)`
        // with `real` at index 1.
        assert_eq!(
            cache.entries[0].supersede_cut,
            cache.entries[1].supersede_cut
        );
        assert_eq!(
            cache.entries[0].supersede_tail_hash,
            cache.entries[1].supersede_tail_hash
        );

        let mut next = real.clone();
        next.push(Message::assistant("Done."));
        next.push(Message::user("Next step."));
        let r_next = front.render_prompt(&next, None, &opts).unwrap();
        let boundary = r_next.replay_end.unwrap();
        let full = tokenizer
            .encode_prompt_split(&r_next.text, &r_next.special_ranges, boundary)
            .unwrap();
        let before_reused = cache.stats().reused_tokens;
        let (ids, at) = cache
            .encode(&tokenizer, r_next.text, r_next.special_ranges, boundary)
            .unwrap();
        assert_eq!((ids.as_ref(), at), (&full.0, full.1));
        assert!(
            cache.stats().reused_tokens - before_reused > 20,
            "Phase 0 must skip colliding adversarial entry 0 and hit real entry 1"
        );
    }

    #[test]
    fn simultaneous_cold_ranks_encode_the_shared_history_only_once() {
        let cache = Mutex::new(PromptTokenCache::for_world(4));
        let start = std::sync::Barrier::new(4);
        let tokenizer = tokenizer();
        let (base, ranges) = fleet_render(&"Shared session history. ".repeat(256));
        let shared_tokens = tokenizer.encode_prompt(&base, &ranges).unwrap().len();
        std::thread::scope(|scope| {
            for rank in 0..4 {
                let (cache, start, tokenizer) = (&cache, &start, &tokenizer);
                let text = format!("{base}Task for rank {rank}.");
                let end = text.len();
                let ranges = ranges.clone();
                scope.spawn(move || {
                    start.wait();
                    let (ids, at, _) =
                        PromptTokenCache::encode_shared(cache, tokenizer, text, ranges, end, None)
                            .unwrap();
                    assert_eq!(ids.len(), at);
                });
            }
        });
        let stats = cache.into_inner().unwrap().stats();
        assert_eq!((stats.misses, stats.hits), (1, 3));
        assert!(stats.reused_tokens >= 3 * shared_tokens as u64);
    }

    #[test]
    fn overlapping_turns_publish_against_their_parent_not_its_old_slot() {
        let tokenizer = tokenizer();
        let (base, ranges) = render();
        let mut cache = PromptTokenCache::with_limits(3, MAX_BYTES);
        let boundary = ranges.last().unwrap().start;
        let (base_ids, _) = cache
            .encode(&tokenizer, base.clone(), ranges.clone(), boundary)
            .unwrap();
        let a = format!("{base}The new common prefix is longer than the parent. Alpha.");
        let b = format!("{base}The new common prefix is longer than the parent. Beta.");
        let leading = ranges[1].end;
        let plan = |text: &str| {
            cache
                .prepare(&tokenizer, text, &ranges, text.len(), Some(leading))
                .unwrap()
                .unwrap()
        };
        let (hit_a, hit_b) = (plan(&a), plan(&b));
        let (other, other_ranges) = distinct_render("other");
        let (other_ids, _) = cache.encode(&tokenizer, other, other_ranges, 0).unwrap();
        // Even a chain attached *after* lookup belongs to the source.
        let domain = [9; 32];
        cache.chain_for(&base_ids, 2, domain);
        for (i, (text, hit)) in [(a, hit_a), (b, hit_b)].into_iter().enumerate() {
            let boundary = text.len();
            let full = tokenizer.encode_prompt_with_edges(&text, &ranges).unwrap();
            let encoded = PromptTokenCache::tokenize(
                Some(&hit),
                &tokenizer,
                ChunkedText::from_string(text),
                ChunkedRanges::from_vec(ranges.clone()),
                boundary,
                Some(leading),
                true,
            )
            .unwrap();
            let (ids, end, at, _) = cache.publish(Some(hit), encoded);
            assert_eq!(ids.as_ref(), &full.ids);
            assert_eq!(end, ids.len());
            assert_eq!(at, edge_index(&full.edges, leading));
            assert!(cache.exact_ids_index(&other_ids).is_some());
            assert_eq!(cache.len(), i + 2);
            if i == 0 {
                assert!(cache.entries[0].chains.matching(2, domain).is_some());
            }
            assert_eq!(
                cache.chain_for(&ids, 2, domain).hashes(),
                BlockChain::new(2, domain, &ids).hashes()
            );
        }
        let siblings = cache.entries[0]
            .text
            .common_prefix_len_from(0, &cache.entries[1].text);
        assert!(siblings > base.len());
        assert!(siblings <= cache.peer_lcp_upper);
        assert_eq!(cache.stats().reused_tokens, 2 * base_ids.len() as u64);
        assert_eq!((cache.stats().hits, cache.stats().misses), (2, 2));
        let resident_tokens = cache.entries.iter().map(|e| e.ids.len()).sum::<usize>();
        assert_eq!(
            cache.stats().encoded_tokens,
            (resident_tokens - base_ids.len()) as u64
        );
    }

    #[test]
    fn intervening_insertions_can_extend_the_measured_cross_session_lcp() {
        let tokenizer = tokenizer();
        let mut cache = PromptTokenCache::new();
        let (base, rs) = fleet_render("unrelated preamble");
        cache.encode(&tokenizer, base, rs, 0).unwrap();
        let (request, ranges) = fleet_render("same longer system preamble A");
        let hit = cache
            .prepare(&tokenizer, &request, &ranges, 0, None)
            .unwrap()
            .unwrap();
        let (peer, rs) = fleet_render("same longer system preamble B");
        let lcp = common_prefix_len(request.as_bytes(), peer.as_bytes());
        assert!(lcp > hit.cut.longest_lcp);
        cache.encode(&tokenizer, peer, rs, 0).unwrap();
        let encoded = PromptTokenCache::tokenize(
            Some(&hit),
            &tokenizer,
            ChunkedText::from_string(request),
            ChunkedRanges::from_vec(ranges),
            0,
            None,
            true,
        )
        .unwrap();
        cache.publish(Some(hit), encoded);
        assert_eq!(cache.len(), 3);
        assert!((cache.shared_bytes..=cache.peer_lcp_upper).contains(&lcp));
    }

    #[test]
    fn evicted_source_does_not_certify_a_new_singletons_shared_bytes() {
        let tokenizer = tokenizer();
        let mut cache = PromptTokenCache::with_limits(2, MAX_BYTES);
        let (base, ranges) = render();
        let short = ranges[1].end;
        cache
            .encode(&tokenizer, base.clone(), ranges.clone(), 0)
            .unwrap();
        let hit = cache
            .prepare(&tokenizer, &base[..short], &ranges[..2], short, None)
            .unwrap()
            .unwrap();
        let encoded = PromptTokenCache::tokenize(
            Some(&hit),
            &tokenizer,
            ChunkedText::from_string(base[..short].to_owned()),
            ChunkedRanges::from_vec(ranges[..2].to_vec()),
            short,
            None,
            true,
        )
        .unwrap();
        let encoded_cold = PromptTokenCache::tokenize(
            None,
            &tokenizer,
            ChunkedText::from_string(base[..short].to_owned()),
            ChunkedRanges::from_vec(ranges[..2].to_vec()),
            short,
            None,
            false,
        )
        .unwrap();
        let encoded_bytes = match &encoded_cold {
            EncodedPrompt::Cold((e, ..)) => e.bytes,
            _ => unreachable!(),
        };
        let (other, rs) = distinct_render("Z");
        let other = PromptTokenCache::tokenize(
            None,
            &tokenizer,
            ChunkedText::from_string(other),
            ChunkedRanges::from_vec(rs),
            0,
            None,
            false,
        )
        .unwrap();
        let other_bytes = match &other {
            EncodedPrompt::Cold((e, ..)) => e.bytes,
            _ => unreachable!(),
        };
        // Either large entry fits alone; only the shortened request fits
        // beside the replacement. Eviction makes its length the new lower bound.
        cache.max_bytes = cache.entries_bytes.max(other_bytes + encoded_bytes);
        assert!(cache.max_bytes < cache.entries_bytes + other_bytes);
        cache.publish(None, other);
        assert_eq!(cache.len(), 1);
        assert!(cache.shared_bytes > 0);
        let (ids, at, _, _) = cache.publish(Some(hit), encoded);
        assert_eq!(
            ids.as_ref(),
            &tokenizer
                .encode_prompt(&base[..short], &ranges[..2])
                .unwrap()
        );
        assert_eq!(at, ids.len());
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.shared_bytes, 0);
        assert!(cache.entries_bytes <= cache.max_bytes);
    }

    #[test]
    fn resident_lcp_bounds_survive_prefix_siblings_superseding_and_eviction() {
        let tokenizer = tokenizer();
        let mut cache = PromptTokenCache::with_limits(2, MAX_BYTES);
        let prefix = format!("old{BUILTIN_ASSISTANT_MARKER}");
        let long = format!("{prefix}extra<think>");
        let ranges = |text: &str| {
            let mut ranges = Vec::new();
            for marker in [BUILTIN_ASSISTANT_MARKER, "<think>"] {
                ranges.extend(text.match_indices(marker).map(|(i, s)| i..i + s.len()));
            }
            ranges.sort_by_key(|r| r.start);
            ranges
        };
        let admit = |cache: &mut PromptTokenCache, text: &str, ranges: Vec<Range<usize>>| {
            let c_text = ChunkedText::from_string(text.to_owned());
            let c_ranges = ChunkedRanges::from_vec(ranges.clone());
            let cut = cache.best_cut(&tokenizer, &c_text, &c_ranges);
            // Disable both shortcuts for an independent winner/tie comparison.
            let shared = std::mem::replace(&mut cache.shared_bytes, 0);
            let upper = std::mem::replace(&mut cache.peer_lcp_upper, usize::MAX);
            let unpruned = cache.best_cut(&tokenizer, &c_text, &c_ranges);
            cache.shared_bytes = shared;
            cache.peer_lcp_upper = upper;
            let winner = cut.as_ref().map(|c| c.winner);
            let winner_logical = winner.map(|(slot, byte, tokens)| {
                let pos = cache
                    .entries
                    .iter_slots()
                    .position(|(s, _)| s == slot)
                    .expect("winner slot resident before encode");
                (pos, byte, tokens)
            });
            assert_eq!(winner, unpruned.map(|c| c.winner));
            if let Some(cut) = cut {
                assert!(cache
                    .entries
                    .iter()
                    .all(|e| { e.text.common_prefix_len_from(0, &c_text) <= cut.longest_lcp }));
            }
            let (ids, end) = tokenizer
                .encode_prompt_split(text, &ranges, text.len())
                .unwrap();
            let (cached_ids, cached_end) = cache
                .encode(&tokenizer, text.to_owned(), ranges, text.len())
                .unwrap();
            assert_eq!((cached_ids.as_ref(), cached_end), (&ids, end));
            for (i, e) in cache.entries.iter().enumerate() {
                assert!(cache.shared_bytes <= e.text.len());
                for p in cache.entries.iter().take(i) {
                    let lcp = p.text.common_prefix_len_from(0, &e.text);
                    assert!((cache.shared_bytes..=cache.peer_lcp_upper).contains(&lcp));
                }
            }
            winner_logical
        };
        admit(&mut cache, &long, ranges(&long));
        admit(&mut cache, &prefix, ranges(&prefix));
        // The MRU is a strict prefix; it seeds at the assistant header but
        // the older resident matches a later structural edge. Equality with
        // the pair bound is NOT enough to eliminate it.
        let extended = format!("{long}reply");
        let (i, byte, _) = admit(&mut cache, &extended, ranges(&extended)).unwrap();
        assert_eq!((i, byte), (1, long.len()));
        // A sibling can supersede the short prefix and draw closer to the
        // long sibling without sharing a tokenizer edge after the header.
        let sibling = format!("{prefix}extreme sibling reply");
        admit(&mut cache, &sibling, ranges(&sibling));
        // Same bytes, different range table. A byte certificate never
        // certifies this text's special-token interpretation.
        admit(&mut cache, &extended, Vec::new());
        admit(&mut cache, "unrelated", Vec::new());
        let before = (cache.shared_bytes, cache.peer_lcp_upper, cache.stats());
        let invalid = vec![0..3, 2..4];
        assert!(cache
            .encode(&tokenizer, prefix.clone(), invalid, prefix.len())
            .is_err());
        assert_eq!(
            before,
            (cache.shared_bytes, cache.peer_lcp_upper, cache.stats())
        );
    }

    #[test]
    fn tp4_render_lookup_exact_reuse_and_dedup_preserve_bit_exact_prompt_tokens_and_capacity() {
        let front = crate::recipe_conformance::dsml_frontend();
        let tokenizer = crate::recipe_conformance::tokenizer();
        let mut opts = dsml_opts();
        opts.tool_choice_required = false;
        let mut key = dsml_key();
        key.tools.to_mut().push(serde_json::json!({
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {"type": "object", "properties": {"a": {}, "b": {}}}
            }
        }));

        // 1. Concurrent cold Turn 1 across 4 TP ranks deduplicates into 1 ring slot.
        let turn1 = turn_one();
        let rendered1 = front
            .render_prompt(&turn1, Some(key.tools.as_ref()), &opts)
            .unwrap();
        let mut cache = PromptTokenCache::for_world(4);
        let mut prefixes = Vec::new();
        for _ in 0..4 {
            let p = cache
                .store_render(
                    turn1.clone(),
                    RenderStore::Full(key.clone()),
                    turn1.len(),
                    &rendered1,
                )
                .expect("turn1 render caches cleanly");
            prefixes.push(p);
        }
        assert_eq!(
            cache.render.len(),
            1,
            "4 concurrent cold TP rank stores must deduplicate to 1 slot"
        );
        for p in &prefixes[1..] {
            assert!(Arc::ptr_eq(&prefixes[0], p));
        }

        // 2. Turn 2 includes tool history (`has_tool_history == true`):
        //    Rank 0 supersedes Turn 1, Rank 1 hits `ExactRendered` before
        //    `attach_render_tokens`, and Ranks 2–3 hit `ExactTokenized` after.
        let mut turn2 = turn1.clone();
        let mut call = Message::assistant("");
        call.tool_calls.push(ember_core::chat::ToolCallMessage {
            id: Some("call_1".into()),
            name: "lookup".into(),
            arguments: serde_json::json!({"a": 1, "b": 2}),
        });
        turn2.push(call);
        turn2.push(Message {
            role: "tool".into(),
            content: "{\"ok\":true}".into(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: Some("call_1".into()),
        });
        turn2.push(Message::user("Summarize the lookup result."));

        let expected2 = front
            .render_prompt(&turn2, Some(key.tools.as_ref()), &opts)
            .unwrap();
        let (expected_ids, expected_replay, expected_leading) = cache
            .encode_with_leading(
                &tokenizer,
                expected2.text.clone(),
                expected2.special_ranges.clone(),
                expected2.replay_end.unwrap(),
                expected2.leading_system_end,
            )
            .unwrap();

        // Rank 0 extends Turn 1 via `Prefix` and supersedes it with Turn 2.
        let hit0 = match cache.render_lookup(&turn2, &key, true) {
            RenderLookup::Prefix(hit) => hit,
            _ => panic!("rank 0 should hit Turn 1 as a strict prefix"),
        };
        let continued2 = front
            .render_prompt_continuing_parts(
                &turn2[hit0.covered..],
                hit0.start,
                &opts,
                &hit0.prefix.text(),
                &hit0.prefix.special_ranges(),
                hit0.prefix.leading_system_end,
                Some(hit0.last_role.as_str()),
                true,
            )
            .unwrap();
        assert_eq!(continued2, expected2);
        let p2 = cache
            .store_render(
                turn2.clone(),
                RenderStore::Continued(&hit0),
                turn2.len(),
                &continued2,
            )
            .unwrap();
        assert_eq!(cache.render.len(), 1, "Turn 2 supersedes Turn 1 in place");

        // Rank 1 arrives before `attach_render_tokens` -> `ExactRendered` (even with tool history!).
        let before_stats = cache.stats();
        match cache.render_lookup(&turn2, &key, true) {
            RenderLookup::ExactRendered { rendered, prefix } => {
                assert_eq!(rendered, expected2);
                assert!(Arc::ptr_eq(&prefix, &p2));
            }
            _ => panic!("rank 1 must hit ExactRendered on superseded Turn 2"),
        }
        assert_eq!(cache.stats().render_hits, before_stats.render_hits + 1);
        assert_eq!(
            cache.stats().render_reused_bytes,
            before_stats.render_reused_bytes + expected2.text.len() as u64
        );

        // Rank 0 attaches finalized tokenization; Ranks 2 & 3 hit `ExactTokenized`.
        cache.attach_render_tokens(
            &p2,
            ExactTokenized {
                ids: Arc::clone(&expected_ids),
                replay_tokens: expected_replay,
                leading_system_tokens: expected_leading,
                shared_context_tokens: None,
                continues_marker: expected2.continues_marker,
                max_id: expected_ids.iter().copied().max().unwrap_or(0),
            },
        );
        for _ in 0..2 {
            let stats_before = cache.stats();
            match cache.render_lookup(&turn2, &key, true) {
                RenderLookup::ExactTokenized(tok) => {
                    assert_eq!(tok.ids.as_ref(), expected_ids.as_ref());
                    assert_eq!(tok.replay_tokens, expected_replay);
                    assert_eq!(tok.leading_system_tokens, expected_leading);
                    assert_eq!(tok.continues_marker, expected2.continues_marker);
                }
                _ => panic!("ranks 2 & 3 must hit ExactTokenized"),
            }
            let stats_after = cache.stats();
            assert_eq!(stats_after.render_hits, stats_before.render_hits + 1);
            assert_eq!(stats_after.hits, stats_before.hits + 1);
            assert_eq!(
                stats_after.reused_tokens,
                stats_before.reused_tokens + expected_ids.len() as u64
            );
        }

        // Duplicate late `store_render` preserves the already-attached tokenization.
        let late_dup = cache
            .store_render(
                turn2.clone(),
                RenderStore::Full(key.clone()),
                turn2.len(),
                &expected2,
            )
            .unwrap();
        assert!(Arc::ptr_eq(&late_dup, &p2));
        assert_eq!(cache.render.len(), 1);
        assert!(matches!(
            cache.render_lookup(&turn2, &key, true),
            RenderLookup::ExactTokenized(_)
        ));

        // 3. Fail-closed checks: `allow_exact == false`, option change, schema field order,
        //    and strict continuation after tool history without a new tool-call assistant turn.
        assert!(matches!(
            cache.render_lookup(&turn2, &key, false),
            RenderLookup::Miss
        ));
        let mut alt_key = key.clone();
        alt_key.thinking = false;
        assert!(matches!(
            cache.render_lookup(&turn2, &alt_key, true),
            RenderLookup::Miss
        ));
        let mut reordered_key = key.clone();
        reordered_key.tools.to_mut()[0]["function"]["parameters"]["properties"] =
            serde_json::json!({"b": {}, "a": {}});
        assert!(matches!(
            cache.render_lookup(&turn2, &reordered_key, true),
            RenderLookup::Miss
        ));
        let mut extended_no_call = turn2.clone();
        extended_no_call.push(Message::user("Another user message"));
        assert!(
            matches!(
                cache.render_lookup(&extended_no_call, &key, true),
                RenderLookup::Miss
            ),
            "tool-history continuation guard must still apply to strict extensions"
        );
    }
}
