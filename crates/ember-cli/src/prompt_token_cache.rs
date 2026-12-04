//! Admission-time token reuse for a re-sent conversation.
//!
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
//!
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

use std::ops::Range;
use std::sync::Arc;

use ember_core::dsml::{RenderedPrefix, RenderedPrompt, BUILTIN_ASSISTANT_MARKER};
use ember_core::{Message, Tokenizer};

use crate::session_cache::BlockChain;

/// Renders kept resident. The busiest fleet hour runs 32 sessions, so the ring
/// must hold one previous render per active lane or an interleaved wave
/// evicts every conversation before its next turn. A parked session is worth
/// no bytes; the byte cap, not this count, bounds the large-prompt case.
const ENTRIES: usize = 64;

/// Approximate host bytes of ids, rendered text and the two index tables. Each
/// entry retains structural segment edges across the whole prompt plus piece
/// edges only for the final plain segment before its generation header (so
/// consecutive user messages still cut at a piece boundary without paying 16 B
/// per piece for every earlier turn). At 170k-370k tokens one entry is
/// ~1.4-2.9 MiB (a full 32-lane wave ~45-93 MiB, fitting comfortably in 128 MiB);
/// at 450k tokens ~3.4 MiB (~37 residents). The cap, not [`ENTRIES`], is what
/// bounds a long-context boot. It is per rank (up to 512 MiB for four ranks,
/// 0.5 % of the 94 GiB host).
const MAX_BYTES: usize = 128 * 1024 * 1024;

/// Rendered-prefix entries kept resident. This ring is best-effort: a miss
/// renders the conversation in full, exactly as before, so it needs to cover
/// one conversation's recent turns and a handful of interleaved lanes, not the
/// whole fleet. The byte cap bounds the long-prompt case.
const RENDER_ENTRIES: usize = 16;

/// Host bytes of the render ring: the converted messages, the rendered prefix
/// text and its range table. At 450k tokens one entry is ~4.2 MiB, so the cap
/// holds ~15; a render miss costs one full render, never a wrong prompt. It is
/// separate from [`MAX_BYTES`] and per rank (up to 256 MiB for four ranks,
/// 0.27 % of the 94 GiB host).
const RENDER_BYTES: usize = 64 * 1024 * 1024;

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

/// The render inputs a cached prefix is reused under.
///
/// The encoder's output depends on these options in addition to the covered
/// messages, so a cached prefix is valid only when every field matches. Tools
/// are the declarations the render actually wrote (the caller filters a named
/// `tool_choice`); `None` and an empty list both write no tool block and are
/// stored as an empty vector.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RenderKey {
    pub(crate) thinking: bool,
    pub(crate) drop_thinking: bool,
    pub(crate) effort: Option<String>,
    pub(crate) tool_choice_required: bool,
    pub(crate) response_format: Option<serde_json::Value>,
    pub(crate) tools: Vec<serde_json::Value>,
}

/// A cached render a new admission can append to.
pub(crate) struct RenderHit {
    pub(crate) prefix: RenderedPrefix,
    /// The positive conversation index the continuation renders from; see
    /// [`ember_core::dsml::RenderedPrefix::start`].
    pub(crate) start: usize,
    /// The number of converted messages the prefix covers. It differs from
    /// `start` when the case inserted a leading system turn.
    pub(crate) covered: usize,
    /// The role of the last message the prefix covers, for the adjacent-user
    /// merge boundary.
    pub(crate) last_role: String,
}

struct RenderEntry {
    /// The converted messages this prefix was rendered from.
    messages: Vec<Message>,
    key: RenderKey,
    key_hash: u64,
    /// The continuation index this prefix was stored with; see
    /// [`RenderHit::start`].
    start: usize,
    last_role: String,
    prefix: RenderedPrefix,
    bytes: usize,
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
                let bits = if f == 0.0 { 0u64 } else { f.to_bits() };
                hasher.write_u64(bits);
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

fn hash_render_key(key: &RenderKey) -> u64 {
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
    for tool in &key.tools {
        hash_json_value(tool, &mut hasher);
    }
    hasher.finish()
}

impl RenderEntry {
    fn new(
        messages: Vec<Message>,
        key: RenderKey,
        start: usize,
        last_role: String,
        prefix: RenderedPrefix,
    ) -> Self {
        let key_hash = hash_render_key(&key);
        let bytes = messages.iter().map(message_bytes).sum::<usize>()
            + prefix.text.len()
            + prefix.special_ranges.len() * std::mem::size_of::<Range<usize>>();
        Self {
            messages,
            key,
            key_hash,
            start,
            last_role,
            prefix,
            bytes,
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

fn json_bytes(value: &serde_json::Value) -> usize {
    match value {
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => 16,
        serde_json::Value::String(text) => text.len(),
        serde_json::Value::Array(items) => items.iter().map(json_bytes).sum(),
        serde_json::Value::Object(fields) => fields
            .iter()
            .map(|(name, value)| name.len() + json_bytes(value))
            .sum(),
    }
}

struct Entry {
    text: String,
    ranges: Vec<Range<usize>>,
    /// Ids for the whole `text`.
    ids: Vec<u32>,
    /// `(byte offset, token index)` at every structural segment edge of `text`
    /// plus every pre-tokenizer piece boundary inside the final plain segment
    /// before the generation header.
    edges: Vec<(usize, usize)>,
    /// Byte offset at or past which a later render reproduces this entry's
    /// entire reusable conversation body (the start of the trailing assistant
    /// header, or `text.len()` when no header was marked). A hit at or past
    /// this cut whose text is at least as long losslessly supersedes this
    /// entry so a single fast session cannot fill the ring with stale turns
    /// and evict slower peers.
    supersede_cut: usize,
    /// The block-chain view of these ids, built on first admission and reused
    /// by a later render that continues this entry's whole-block prefix.
    chain: Option<Arc<BlockChain>>,
    bytes: usize,
}

impl Entry {
    fn new(
        text: String,
        ranges: Vec<Range<usize>>,
        ids: Vec<u32>,
        edges: Vec<(usize, usize)>,
        supersede_cut: usize,
        chain: Option<Arc<BlockChain>>,
    ) -> Self {
        let bytes = text.len()
            + ids.len() * std::mem::size_of::<u32>()
            + ranges.len() * std::mem::size_of::<Range<usize>>()
            + edges.len() * std::mem::size_of::<(usize, usize)>();
        Self {
            text,
            ranges,
            ids,
            edges,
            supersede_cut,
            chain,
            bytes,
        }
    }
}

/// Byte offset before the trailing generation header (the supersede threshold
/// and end of the tail plain segment) and the start byte of that tail plain
/// segment. Earlier turns can only diverge or be resumed at structural special
/// boundaries; only a consecutive user turn with no assistant reply cuts at a
/// piece boundary inside the final plain segment before the assistant header.
fn tail_edge_window(text: &str, ranges: &[Range<usize>], boundary: usize) -> (usize, usize) {
    let body_end = if boundary > 0
        && text
            .get(..boundary)
            .is_some_and(|prefix| prefix.ends_with(BUILTIN_ASSISTANT_MARKER))
    {
        boundary - BUILTIN_ASSISTANT_MARKER.len()
    } else if boundary > 0 {
        boundary.min(text.len())
    } else {
        text.len()
    };
    let tail_start = match ranges.iter().rev().find(|range| range.end <= body_end) {
        Some(range) if range.end == body_end => body_end,
        Some(range) => range.end,
        None => 0,
    };
    (body_end, tail_start)
}

/// The last few rendered prompts, most recently used first.
pub struct PromptTokenCache {
    entries: Vec<Entry>,
    max_entries: usize,
    max_bytes: usize,
    hits: u64,
    misses: u64,
    reused_tokens: u64,
    encoded_tokens: u64,
    /// Rendered prefixes a later admission can continue, newest first.
    render: Vec<RenderEntry>,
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

    fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: Vec::new(),
            max_entries,
            max_bytes,
            hits: 0,
            misses: 0,
            reused_tokens: 0,
            encoded_tokens: 0,
            render: Vec::new(),
            render_hits: 0,
            render_reused_bytes: 0,
        }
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

    /// The longest cached render prefix that `messages` extends under `key`.
    ///
    /// The prefix is offered only when a strict extension exists (a retry of
    /// the same conversation takes the full render and the token cache's
    /// full-prefix hit) and the covered messages are byte-identical. The
    /// encoder proves the suffix: a tool turn is refused, and the caller then
    /// renders in full.
    pub(crate) fn render_prefix(&self, messages: &[Message], key: &RenderKey) -> Option<RenderHit> {
        let mut best: Option<usize> = None;
        let mut best_len = 0usize;
        let mut key_hash: Option<u64> = None;
        for (index, entry) in self.render.iter().enumerate() {
            let len = entry.messages.len();
            if len == 0 || len >= messages.len() || len <= best_len {
                continue;
            }
            // Reject diverging sessions on the tail covered message in O(1)
            // before comparing a large shared system prompt or tool schema list.
            if entry.messages[len - 1] != messages[len - 1] {
                continue;
            }
            let kh = *key_hash.get_or_insert_with(|| hash_render_key(key));
            if entry.key_hash != kh || &entry.key != key {
                continue;
            }
            if entry.messages[..len - 1] != messages[..len - 1] {
                continue;
            }
            best = Some(index);
            best_len = len;
            if best_len + 1 == messages.len() {
                break;
            }
        }
        let entry = self.render.get(best?)?;
        Some(RenderHit {
            prefix: entry.prefix.clone(),
            start: entry.start,
            covered: entry.messages.len(),
            last_role: entry.last_role.clone(),
        })
    }

    /// Record that a continuation reused `bytes` of a cached rendered prefix.
    ///
    /// The caller records this only after the encoder accepted the suffix, so
    /// the counters name completed continuations, not offers.
    pub(crate) fn note_render_use(&mut self, bytes: usize) {
        self.render_hits += 1;
        self.render_reused_bytes += bytes as u64;
    }

    /// Keep the rendered prefix of `messages` for a later turn to extend.
    ///
    /// Only a render that published an assistant header can seed a prefix: the
    /// cut is immediately before that header, so a continuation writes the
    /// header itself. The messages, key and prefix are stored together;
    /// `start` is the positive continuation index (see
    /// [`RenderHit::start`]) and the caller must not store a render with a
    /// tool turn, whose transforms reorder covered messages.
    pub(crate) fn store_render(
        &mut self,
        messages: Vec<Message>,
        key: RenderKey,
        start: usize,
        last_role: Option<String>,
        rendered: &RenderedPrompt,
    ) {
        let Some(replay_end) = rendered.replay_end else {
            return;
        };
        let Some(cut) = replay_end.checked_sub(BUILTIN_ASSISTANT_MARKER.len()) else {
            return;
        };
        if start == 0
            || messages.is_empty()
            || start < messages.len()
            || !rendered.text.is_char_boundary(cut)
            || rendered.text.get(cut..replay_end) != Some(BUILTIN_ASSISTANT_MARKER)
        {
            return;
        }
        let Some(last_role) = last_role else {
            return;
        };
        let mut ranges = Vec::new();
        let mut marker = false;
        for range in &rendered.special_ranges {
            if range.end <= cut {
                ranges.push(range.clone());
            } else if range.start == cut && range.end == replay_end {
                marker = true;
            } else if range.start >= replay_end {
                // The marker after the header and a forced-call prefix are the
                // generation prompt's business; the continuation writes them.
            } else {
                // A range straddles the cut; this render is not a clean prefix.
                return;
            }
        }
        if !marker {
            return;
        }
        let prefix = RenderedPrefix {
            text: rendered.text[..cut].to_owned(),
            special_ranges: ranges,
            leading_system_end: rendered.leading_system_end.filter(|end| *end <= cut),
            start,
        };
        let entry = RenderEntry::new(messages, key, start, last_role, prefix);
        if entry.bytes > RENDER_BYTES {
            return;
        }
        while self.render.len() >= RENDER_ENTRIES
            || self.render_bytes() + entry.bytes > RENDER_BYTES
        {
            if self.render.pop().is_none() {
                break;
            }
        }
        self.render.insert(0, entry);
    }

    fn render_bytes(&self) -> usize {
        self.render.iter().map(|entry| entry.bytes).sum()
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
    ) -> ember_core::Result<(Vec<u32>, usize)> {
        self.encode_with_leading(tokenizer, text, special_ranges, boundary, None)
            .map(|(ids, at, _)| (ids, at))
    }

    /// [`encode`](Self::encode) (its `#[cfg(test)]` convenience wrapper) with a
    /// second optional byte offset (the end of the leading system preamble);
    /// its token index is the third element.
    /// A byte offset that is not a token edge yields `None` for that second
    /// boundary instead of failing the request, because only the session
    /// ladder's `boundary` is mandatory.
    pub fn encode_with_leading(
        &mut self,
        tokenizer: &Tokenizer,
        text: String,
        special_ranges: Vec<Range<usize>>,
        boundary: usize,
        leading_system: Option<usize>,
    ) -> ember_core::Result<(Vec<u32>, usize, Option<usize>)> {
        let (supersede_cut, tail_start) = tail_edge_window(&text, &special_ranges, boundary);
        if let Some((entry, cut, prefix_tokens, structural)) =
            self.best_cut(tokenizer, &text, &special_ranges)
        {
            let suffix = tokenizer.encode_prompt_from(&text, &special_ranges, cut)?;
            let (suffix_ids, suffix_edges) = (suffix.ids, suffix.edges);
            let source = &self.entries[entry];
            // The cut can be a recovered piece edge absent from `source`.
            // The suffix always knows it (at token zero), and knows every
            // subsequent piece edge before we compact it for storage.
            let query = |at| {
                if at >= cut {
                    Ok(edge_index(&suffix_edges, at).map(|tokens| prefix_tokens + tokens))
                } else {
                    compact_edge_index(tokenizer, &source.text, &source.ranges, &source.edges, at)
                }
            };
            let tokens_at = query(boundary)?.ok_or_else(|| not_an_edge(boundary))?;
            let leading_at = leading_system.map(query).transpose()?.flatten();
            let mut ids = Vec::with_capacity(prefix_tokens + suffix_ids.len());
            ids.extend_from_slice(&source.ids[..prefix_tokens]);
            ids.extend_from_slice(&suffix_ids);
            // Retain structural edges across the whole prompt plus piece edges
            // only inside this render's final plain segment (`tail_start..=supersede_cut`).
            // Previous turns' tail piece edges are dropped as soon as a new turn
            // appends past them, keeping `Entry.bytes` ~2.5x smaller while
            // keeping consecutive-user-turn piece cuts identical.
            // Both `source.edges`, `suffix_edges`, and `structural` are sorted
            // ascending, so a single pointer replaces per-edge binary search.
            let mut edges = Vec::with_capacity(structural.len() + 256);
            let mut s_idx = 0usize;
            for &(byte, tokens) in &source.edges {
                if byte >= cut {
                    break;
                }
                while s_idx < structural.len() && structural[s_idx] < byte {
                    s_idx += 1;
                }
                let is_structural = s_idx < structural.len() && structural[s_idx] == byte;
                if (byte >= tail_start && byte <= supersede_cut) || is_structural {
                    edges.push((byte, tokens));
                }
            }
            for (byte, tokens) in suffix_edges {
                while s_idx < structural.len() && structural[s_idx] < byte {
                    s_idx += 1;
                }
                let is_structural = s_idx < structural.len() && structural[s_idx] == byte;
                if (byte >= tail_start && byte <= supersede_cut) || is_structural {
                    edges.push((byte, prefix_tokens + tokens));
                }
            }
            let supersede = (source.supersede_cut > 0
                && cut >= source.supersede_cut
                && text.len() >= source.text.len())
            .then_some(entry);
            let inherited_chain = supersede.and_then(|_| {
                source.chain.as_ref().and_then(|chain| {
                    let covered = chain.covered_tokens();
                    (covered <= ids.len() && ids[..covered] == source.ids[..covered])
                        .then(|| Arc::clone(chain))
                })
            });
            self.hits += 1;
            self.reused_tokens += prefix_tokens as u64;
            self.encoded_tokens += suffix_ids.len() as u64;
            self.store(
                Entry::new(
                    text,
                    special_ranges,
                    ids.clone(),
                    edges,
                    supersede_cut,
                    inherited_chain,
                ),
                supersede,
            );
            return Ok((ids, tokens_at, leading_at));
        }
        let encoding =
            tokenizer.encode_prompt_with_tail_edges(&text, &special_ranges, tail_start)?;
        let query = |at| compact_edge_index(tokenizer, &text, &special_ranges, &encoding.edges, at);
        let tokens_at = query(boundary)?.ok_or_else(|| not_an_edge(boundary))?;
        let leading_at = leading_system.map(query).transpose()?.flatten();
        self.misses += 1;
        self.encoded_tokens += encoding.ids.len() as u64;
        let ids = encoding.ids;
        self.store(
            Entry::new(
                text,
                special_ranges,
                ids.clone(),
                encoding.edges,
                supersede_cut,
                None,
            ),
            None,
        );
        Ok((ids, tokens_at, leading_at))
    }

    /// The block-chain view of `ids` at `block_tokens` and `domain`, reusing
    /// the longest whole-block prefix a resident render already hashed.
    ///
    /// A re-sent conversation appends a message; its ids continue the previous
    /// render's ids. The previous chain covers the previous prompt's whole
    /// blocks, and a chain step is a pure function of `(domain, block index,
    /// previous digest, block tokens)`, so only the blocks past the covered
    /// prefix need hashing. A resident render whose covered prefix differs is
    /// never extended; the method falls back to [`BlockChain::new`].
    ///
    /// The new chain is attached to the cache entry whose ids are this render's,
    /// so the next turn reuses it. A render that was too large to cache still
    /// gets a correct chain; it just cannot seed a later turn.
    pub(crate) fn chain_for(
        &mut self,
        ids: &[u32],
        block_tokens: usize,
        domain: [u8; 32],
    ) -> Arc<BlockChain> {
        let block_tokens = block_tokens.max(1);
        let max_covered = (ids.len() / block_tokens) * block_tokens;
        let mut best: Option<(usize, usize)> = None;
        for (index, entry) in self.entries.iter().enumerate() {
            let Some(chain) = entry.chain.as_ref() else {
                continue;
            };
            if chain.block_tokens() != block_tokens || chain.domain() != domain {
                continue;
            }
            let covered = chain.covered_tokens();
            if covered == 0
                || covered > ids.len()
                || best.is_some_and(|(_, best)| covered <= best)
                || !slices_eq_rev(&ids[..covered], &entry.ids[..covered])
            {
                continue;
            }
            best = Some((index, covered));
            if covered == max_covered {
                break;
            }
        }
        let chain = match best {
            Some((index, _)) => {
                let source = self.entries[index]
                    .chain
                    .as_ref()
                    .expect("the candidate carries the chain it was matched by");
                let exact_reuse = source.tokens() == ids.len() && {
                    #[cfg(test)]
                    {
                        source.hashed_blocks() == 0
                    }
                    #[cfg(not(test))]
                    {
                        true
                    }
                };
                if exact_reuse {
                    Arc::clone(source)
                } else {
                    match source.extend(ids) {
                        Some(extended) => Arc::new(extended),
                        None => Arc::new(BlockChain::new(block_tokens, domain, ids)),
                    }
                }
            }
            None => Arc::new(BlockChain::new(block_tokens, domain, ids)),
        };
        // Attach the chain to this render, not to the front entry: a wave
        // prepares every candidate before it admits one, so the front is the
        // last lane's render, not the lane being admitted. Reverse chunked
        // equality rejects diverging sessions sharing a large system prefix on
        // the first tail chunk.
        let attach = self
            .entries
            .iter()
            .position(|entry| slices_eq_rev(&entry.ids, ids));
        if let Some(index) = attach {
            self.entries[index].chain = Some(Arc::clone(&chain));
        }
        chain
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
        text: &str,
        ranges: &[Range<usize>],
    ) -> Option<(usize, usize, usize, Vec<usize>)> {
        if !ranges_well_formed(text, ranges) {
            // Let the tokenizer produce its own named refusal.
            return None;
        }
        let mut structural = Vec::with_capacity(ranges.len().saturating_mul(2) + 2);
        structural.push(0);
        for range in ranges {
            push_offset(&mut structural, range.start);
            push_offset(&mut structural, range.end);
        }
        push_offset(&mut structural, text.len());
        let text_bytes = text.as_bytes();
        let mut max_lcp = 0usize;
        let mut best: Option<(usize, usize, usize)> = None;
        let mut prefixes = vec![0usize; self.entries.len()];
        // `(checked_at, upper_lcp)` for entries whose tail after `checked_at`
        // matched without yet confirming `text_bytes[..checked_at] == eb[..checked_at]`.
        let mut deferred: Vec<(usize, usize)> = vec![(0, 0); self.entries.len()];
        let mut agree_limits: Vec<Option<Option<usize>>> = vec![None; self.entries.len()];
        for (index, entry) in self.entries.iter().enumerate() {
            let cur_cut = best.map_or(0, |(_, cut, _)| cut);
            let eb = entry.text.as_bytes();
            if cur_cut > 0 {
                // Any entry whose true LCP <= `cur_cut` cannot improve `best`
                // (structural or piece-level). Measure the tail match past
                // `cur_cut` first in O(tail), and only verify `..cur_cut` now
                // when this entry actually reaches a structural edge > `cur_cut`.
                if cur_cut == text_bytes.len()
                    || eb.len() <= cur_cut
                    || eb[cur_cut] != text_bytes[cur_cut]
                    || eb[cur_cut - 1] != text_bytes[cur_cut - 1]
                {
                    continue;
                }
                let tail = common_prefix_len(&text_bytes[cur_cut..], &eb[cur_cut..]);
                if tail == 0 {
                    continue;
                }
                let upper = cur_cut + tail;
                let agree_before = ranges_agree_limit(&entry.ranges, ranges);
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
                    if bytes_eq_rev(&text_bytes[..cur_cut], &eb[..cur_cut]) {
                        prefixes[index] = upper;
                        if upper > max_lcp {
                            max_lcp = upper;
                        }
                        best = Some((index, byte, tokens));
                        if byte == text_bytes.len() {
                            return Some((index, byte, tokens, structural));
                        }
                    }
                } else {
                    deferred[index] = (cur_cut, upper);
                }
                continue;
            }
            if eb.is_empty() || text_bytes.is_empty() || eb[0] != text_bytes[0] {
                continue;
            }
            let lcp = common_prefix_len(text_bytes, eb);
            prefixes[index] = lcp;
            if lcp > max_lcp {
                max_lcp = lcp;
            }
            if lcp == 0 {
                continue;
            }
            let agree_before = ranges_agree_limit(&entry.ranges, ranges);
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
                best = Some((index, byte, tokens));
                break;
            }
            if let Some((e, cut, t)) = best {
                if cut == text_bytes.len() {
                    return Some((e, cut, t, structural));
                }
            }
        }
        let from = best.map_or(0, |(_, cut, _)| cut);
        for (index, &(checked_at, upper)) in deferred.iter().enumerate() {
            if upper > from {
                let eb = self.entries[index].text.as_bytes();
                if bytes_eq_rev(&text_bytes[..checked_at], &eb[..checked_at]) {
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
                return Some((e, cut, t, structural));
            }
        }
        // Only an entry with an edge inside `(from, entry_lcp]`, or with an
        // unstored interior plain segment starting at `from` where `ranges`
        // agree, can improve on `from`. When a special token begins at `from`
        // (e.g. `<think>`/`</think>` right after `<｜Assistant｜>` on normal
        // turns), no plain segment starts there and the piece scan is skipped.
        let text_plain_after_from = plain_segment_end(ranges, text.len(), from) > from;
        let candidate = self.entries.iter().enumerate().any(|(idx, entry)| {
            let lcp = prefixes[idx];
            if lcp <= from {
                return false;
            }
            let pos = entry.edges.partition_point(|&(byte, _)| byte <= from);
            if entry.edges.get(pos).is_some_and(|&(byte, _)| byte <= lcp) {
                return true;
            }
            let agree_before =
                agree_limits[idx].unwrap_or_else(|| ranges_agree_limit(&entry.ranges, ranges));
            text_plain_after_from
                && plain_segment_end(&entry.ranges, entry.text.len(), from) > from
                && agree_before.is_none_or(|lim| from < lim)
                && edge_index(&entry.edges, from).is_some()
        });
        if !candidate {
            return best.map(|(e, c, t)| (e, c, t, structural));
        }
        let cuts = tokenizer
            .prompt_cut_offsets_from(text, ranges, from, max_lcp)
            .ok()?;
        for (index, entry) in self.entries.iter().enumerate() {
            let lcp = prefixes[index];
            if lcp <= from || best.is_some_and(|(_, cut, _)| lcp <= cut) {
                continue;
            }
            let agree_before =
                agree_limits[index].unwrap_or_else(|| ranges_agree_limit(&entry.ranges, ranges));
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
                best = Some((index, byte, tokens));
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
            if let Ok(Some((byte, delta_tokens))) =
                tokenizer.plain_segment_cut(&entry.text[from..seg_end], from, limit, &cuts)
            {
                if best.is_none_or(|(_, cut, _)| byte > cut)
                    && agree_before.is_none_or(|lim| byte < lim)
                {
                    best = Some((index, byte, from_tokens + delta_tokens));
                }
            }
        }
        best.map(|(e, c, t)| (e, c, t, structural))
    }

    /// Keep `entry` at the front, evicting the least recently used until the
    /// entry count and the byte cap both fit. An entry larger than the cap is
    /// not cached; the caller still gets its ids.
    ///
    fn store(&mut self, entry: Entry, supersede: Option<usize>) {
        if entry.bytes > self.max_bytes {
            return;
        }
        if let Some(index) = supersede {
            self.entries.remove(index);
        }
        while self.entries.len() >= self.max_entries || self.bytes() + entry.bytes > self.max_bytes
        {
            if self.entries.pop().is_none() {
                break;
            }
        }
        self.entries.insert(0, entry);
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }

    fn bytes(&self) -> usize {
        self.entries.iter().map(|entry| entry.bytes).sum()
    }
}

/// End byte of the plain segment beginning at `from`, or `from` itself when a
/// special range covers or starts at `from` (or `from >= text_len`).
fn plain_segment_end(ranges: &[Range<usize>], text_len: usize, from: usize) -> usize {
    if from >= text_len {
        return from;
    }
    let idx = ranges.partition_point(|range| range.end <= from);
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

/// Record `byte` in an ascending offset list, keeping one entry per offset.
fn push_offset(offsets: &mut Vec<usize>, byte: usize) {
    if offsets.last() != Some(&byte) {
        offsets.push(byte);
    }
}

/// Exclusive upper bound on cuts where `old` and `new` agree on every special
/// range ending at or before the cut (`None` means they agree everywhere).
/// Equivalent to `ranges_agree(old, new, cut) == limit.is_none_or(|lim| cut < lim)`.
fn ranges_agree_limit(old: &[Range<usize>], new: &[Range<usize>]) -> Option<usize> {
    let mut i = 0;
    while i < old.len() && i < new.len() && old[i] == new[i] {
        i += 1;
    }
    match (old.get(i), new.get(i)) {
        (None, None) => None,
        (Some(o), None) => Some(o.end),
        (None, Some(n)) => Some(n.end),
        (Some(o), Some(n)) => Some(o.end.min(n.end)),
    }
}

/// The same range rules the tokenizer enforces, checked before a cut is
/// chosen from the table. A malformed table returns `false`, and the full
/// encode below reports the tokenizer's named refusal.
fn ranges_well_formed(text: &str, ranges: &[Range<usize>]) -> bool {
    let mut start = 0;
    for range in ranges {
        if range.start < start
            || range.end < range.start
            || range.end > text.len()
            || !text.is_char_boundary(range.start)
            || !text.is_char_boundary(range.end)
        {
            return false;
        }
        start = range.end;
    }
    true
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
    text: &str,
    ranges: &[Range<usize>],
    edges: &[(usize, usize)],
    at: usize,
) -> ember_core::Result<Option<usize>> {
    if let Some(tokens) = edge_index(edges, at) {
        return Ok(Some(tokens));
    }
    if !text.is_char_boundary(at) {
        return Ok(None);
    }
    let next = ranges.partition_point(|range| range.end <= at);
    let start = ranges[..next].last().map_or(0, |range| range.end);
    let end = ranges.get(next).map_or(text.len(), |range| range.start);
    if at >= end {
        return Ok(None);
    }
    let base = edge_index(edges, start).expect("structural edges are retained");
    Ok(tokenizer
        .plain_segment_cut(&text[start..end], start, at - start, &[at])?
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
                .join("../../fixtures/deepseek/recipe/tokenizer.json.zst"),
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
        assert_eq!(reused, full, "reused ids must equal a full encode");
        assert_eq!(at_reused, at_full);
        assert_eq!(cache.stats().hits, 1);
        assert!(
            cache.stats().reused_tokens >= (first.len() - 2) as u64,
            "the previous render is reused: {:?}",
            cache.stats()
        );
        assert!(start > 0);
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
        assert_eq!(hit, tokenizer.encode_prompt(&a, &ranges).expect("full a"));
        cache
            .encode(&tokenizer, c.clone(), ranges.clone(), 0)
            .expect("c");
        assert_eq!(cache.len(), 2, "the ring keeps its two newest renders");
        // `b` was the LRU victim; it must run a full encode again.
        let (reused_b, _) = cache
            .encode(&tokenizer, b.clone(), ranges.clone(), 0)
            .expect("b encodes again");
        let full_b = tokenizer.encode_prompt(&b, &ranges).expect("full b");
        assert_eq!(reused_b, full_b);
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
        assert_eq!((got, at), full);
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
        assert_eq!(ids2, full.0, "reuse must equal the full encode");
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
        let mut cache = PromptTokenCache::new();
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
        assert!(
            cache
                .entries
                .first()
                .and_then(|entry| entry.chain.as_ref())
                .is_some(),
            "the chain is attached to this render for its next turn"
        );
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
                .any(|entry| entry.ids == ids_a && entry.chain.is_some()),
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
        assert_eq!((ids, at), full);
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
        assert_eq!((next_ids, at), full, "reuse must equal a full encode");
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

    fn dsml_key() -> RenderKey {
        RenderKey {
            thinking: true,
            drop_thinking: true,
            effort: Some("high".into()),
            tool_choice_required: false,
            response_format: None,
            tools: Vec::new(),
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
            key.clone(),
            previous.len(),
            previous.last().map(|message| message.role.clone()),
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
            hit.prefix.text.ends_with("Add 2 and 3."),
            "the prefix stops before the assistant header: {:?}",
            hit.prefix.text
        );
        assert!(hit
            .prefix
            .special_ranges
            .iter()
            .all(|range| range.end <= hit.prefix.text.len()));
        let full = front
            .render_prompt(&next, None, &opts)
            .expect("the full next turn renders");
        let continued = front
            .render_prompt_continuing(
                &next[hit.covered..],
                hit.start,
                &opts,
                &hit.prefix,
                Some(hit.last_role.as_str()),
                false,
            )
            .expect("the continuation renders");
        assert_eq!(continued, full, "the continuation is the full render");
        cache.note_render_use(hit.prefix.text.len());
        let stats = cache.stats();
        assert_eq!(stats.render_hits, 1);
        assert_eq!(stats.render_reused_bytes, hit.prefix.text.len() as u64);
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
            key.clone(),
            previous.len(),
            previous.last().map(|message| message.role.clone()),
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

    /// Only a render that published the assistant header can seed a prefix;
    /// without its replay boundary there is no safe cut.
    #[test]
    fn a_render_without_a_generation_header_is_not_stored() {
        let previous = turn_one();
        let mut cache = PromptTokenCache::new();
        cache.store_render(
            previous.clone(),
            dsml_key(),
            previous.len(),
            previous.last().map(|message| message.role.clone()),
            &RenderedPrompt {
                text: "<｜begin▁of▁sentence｜><｜User｜>Add 2 and 3.".into(),
                special_ranges: Vec::new(),
                replay_end: None,
                leading_system_end: None,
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
            dsml_key(),
            previous.len() - 1,
            previous.last().map(|message| message.role.clone()),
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
            assert_eq!((ids.clone(), at), full);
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
        assert_eq!((slow_ids1, at1), full_slow1);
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
            assert_eq!(ids, full.ids);
            assert_eq!(at, edge_index(&full.edges, replay).unwrap());
            assert_eq!(
                head,
                Some(edge_index(&full.edges, leading).unwrap()),
                "{system}"
            );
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
        assert_eq!(ids, full.ids);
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
            .encode_prompt_split(&r2.text, &r2.special_ranges, boundary2)
            .expect("full 2");
        assert_eq!((ids2, at2), full2);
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
        assert_eq!((ids.clone(), at), full);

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

        // `ranges_agree_limit` parity against element-wise prefix check.
        let old = vec![0..4, 10..15, 20..25];
        let new = vec![0..4, 10..16, 20..25];
        let lim = ranges_agree_limit(&old, &new);
        assert_eq!(lim, Some(15));
        for cut in 0..30 {
            let expected = old.iter().filter(|r| r.end <= cut).collect::<Vec<_>>()
                == new.iter().filter(|r| r.end <= cut).collect::<Vec<_>>();
            assert_eq!(lim.is_none_or(|l| cut < l), expected, "cut={cut}");
        }
    }
}
