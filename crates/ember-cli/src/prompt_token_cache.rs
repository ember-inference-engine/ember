//! Admission-time token reuse for a re-sent conversation.
//!
//! Every agent turn re-sends the whole conversation, so the rendered prompt is
//! the previous turn's render plus the bytes the turn appended. A full BPE pass
//! over it costs ~2.5 us/token on the ticket's host class (0.42-1.13 s at
//! 164k-450k tokens and is 40-75 % of a quiet cache hit's TTFT
//! . This module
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
//! pin that over the golden prompts and over pseudo-random
//! cuts (`prompt_token_cache::tests`).
//!
//! The cache is keyed by content, not by a session id: the HTTP contract has
//! no session key, and a byte-identical prefix encodes identically whoever sent
//! it. Entries are an LRU so an interleaved deployment keeps a few live
//! conversations resident and a parked one costs no bytes. A hit *keeps* the
//! render it matched: in a deployment every render shares at least the leading BOS
//! and system markers, so a hit is often another session's render. Removing
//! the match to insert this render would evict that session's live prefix, and
//! because every following render starts with the same shared bytes the ring
//! would never hold more than one entry
//! . The count and byte caps in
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

use std::ops::Range;
use std::sync::Arc;

use ember_core::dsml::{RenderedPrefix, RenderedPrompt, BUILTIN_ASSISTANT_MARKER};
use ember_core::{Message, Tokenizer};

use crate::session_cache::BlockChain;

/// Renders kept resident. The busiest deployment hour runs 32 sessions, so the ring
/// must hold one previous render per active lane or an interleaved wave
/// evicts every conversation before its next turn. A parked session is worth
/// no bytes; the byte cap, not this count, bounds the large-prompt case.
const ENTRIES: usize = 64;

/// Approximate host bytes of ids, rendered text and the two index tables. At
/// 450k tokens one entry is ~4.0 MiB (a full 32-lane wave ~127 MiB, which just
/// fits); at 1 M tokens ~8 MiB, so the cap holds ~15 residents. The cap, not
/// [`ENTRIES`], is what bounds a long-context boot. It is per rank (up to
/// 512 MiB for four ranks, 0.5 % of the 94 GiB host).
const MAX_BYTES: usize = 128 * 1024 * 1024;

/// Rendered-prefix entries kept resident. This ring is best-effort: a miss
/// renders the conversation in full, exactly as before, so it needs to cover
/// one conversation's recent turns and a handful of interleaved lanes, not the
/// whole deployment. The byte cap bounds the long-prompt case.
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
    /// The continuation index this prefix was stored with; see
    /// [`RenderHit::start`].
    start: usize,
    last_role: String,
    prefix: RenderedPrefix,
    bytes: usize,
}

impl RenderEntry {
    fn new(
        messages: Vec<Message>,
        key: RenderKey,
        start: usize,
        last_role: String,
        prefix: RenderedPrefix,
    ) -> Self {
        let bytes = messages.iter().map(message_bytes).sum::<usize>()
            + prefix.text.len()
            + prefix.special_ranges.len() * std::mem::size_of::<Range<usize>>();
        Self {
            messages,
            key,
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
    /// `(byte offset, token index)` at every prompt cut of `text`: each
    /// segment edge and each pre-tokenizer piece boundary.
    edges: Vec<(usize, usize)>,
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
            chain: None,
            bytes,
        }
    }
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
        for (index, entry) in self.render.iter().enumerate() {
            if &entry.key != key || entry.messages.len() >= messages.len() {
                continue;
            }
            if entry.messages.as_slice() != &messages[..entry.messages.len()] {
                continue;
            }
            if best.is_none_or(|best| entry.messages.len() > self.render[best].messages.len()) {
                best = Some(index);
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
        if let Some((entry, cut, prefix_tokens)) = self.best_cut(tokenizer, &text, &special_ranges)
        {
            let suffix = tokenizer.encode_prompt_from(&text, &special_ranges, cut)?;
            let (suffix_ids, suffix_edges) = (suffix.ids, suffix.edges);
            let source = &self.entries[entry];
            let mut ids = Vec::with_capacity(prefix_tokens + suffix_ids.len());
            ids.extend_from_slice(&source.ids[..prefix_tokens]);
            ids.extend_from_slice(&suffix_ids);
            // The cached edges at or before `cut`, rebased suffix edges after
            // it. The old edge at `cut` and the suffix's first edge are the
            // same cut; `push_edge` keeps one.
            let mut edges: Vec<(usize, usize)> = source
                .edges
                .iter()
                .copied()
                .take_while(|(byte, _)| *byte <= cut)
                .collect();
            debug_assert_eq!(edges.last(), Some(&(cut, prefix_tokens)));
            for (index, (byte, tokens)) in suffix_edges.into_iter().enumerate() {
                if index == 0 {
                    // The suffix's first edge is the cached edge at `cut`.
                    continue;
                }
                edges.push((byte, prefix_tokens + tokens));
            }
            let tokens_at = match edge_index(&edges, boundary) {
                Some(tokens) => tokens,
                // A boundary that is not an edge is refused by the full path
                // too; keep the same error and leave the cache untouched.
                None => return Err(not_an_edge(boundary)),
            };
            let leading_at = leading_system.and_then(|at| edge_index(&edges, at));
            self.hits += 1;
            self.reused_tokens += prefix_tokens as u64;
            self.encoded_tokens += suffix_ids.len() as u64;
            // Keep the entry this render matched. It is not necessarily this
            // conversation's previous render: every render of a deployment shares
            // the leading BOS and system markers, so the longest cut can be
            // another session's render at two tokens. Dropping the match to
            // store this one would evict that session's live prefix, and the
            // next prompt — which also starts with the shared bytes — would
            // find only this one entry, match two tokens again and evict it in
            // turn: the cache would hold exactly one render and every turn
            // would re-encode the whole prompt. `store`'s caps still bound the
            // ring; old renders of the same conversation are its LRU tail.
            self.store(Entry::new(text, special_ranges, ids.clone(), edges));
            return Ok((ids, tokens_at, leading_at));
        }
        let encoding = tokenizer.encode_prompt_with_edges(&text, &special_ranges)?;
        let tokens_at = match edge_index(&encoding.edges, boundary) {
            Some(tokens) => tokens,
            None => return Err(not_an_edge(boundary)),
        };
        let leading_at = leading_system.and_then(|at| edge_index(&encoding.edges, at));
        self.misses += 1;
        self.encoded_tokens += encoding.ids.len() as u64;
        let ids = encoding.ids;
        self.store(Entry::new(
            text,
            special_ranges,
            ids.clone(),
            encoding.edges,
        ));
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
                || ids[..covered] != entry.ids[..covered]
            {
                continue;
            }
            best = Some((index, covered));
        }
        let chain = match best {
            Some((index, _)) => {
                let source = self.entries[index]
                    .chain
                    .as_ref()
                    .expect("the candidate carries the chain it was matched by");
                match source.extend(ids) {
                    Some(extended) => Arc::new(extended),
                    None => Arc::new(BlockChain::new(block_tokens, domain, ids)),
                }
            }
            None => Arc::new(BlockChain::new(block_tokens, domain, ids)),
        };
        // Attach the chain to this render, not to the front entry: a wave
        // prepares every candidate before it admits one, so the front is the
        // last lane's render, not the lane being admitted. The length check
        // keeps the scan cheap for a prompt cache of different conversations;
        // only a same-length render pays the token comparison.
        let attach = self
            .entries
            .iter()
            .position(|entry| entry.ids.len() == ids.len() && entry.ids == ids);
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
    /// inside `best structural cut, longest shared prefix]` — an edge later
    /// than the structural cut is the only way the piece scan can improve it —
    /// and then only over the bytes after that cut.
    fn best_cut(
        &self,
        tokenizer: &Tokenizer,
        text: &str,
        ranges: &[Range<usize>],
    ) -> Option<(usize, usize, usize)> {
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
        let mut max_lcp = 0;
        let mut prefixes = Vec::with_capacity(self.entries.len());
        for entry in &self.entries {
            let lcp = common_prefix_len(text.as_bytes(), entry.text.as_bytes());
            max_lcp = max_lcp.max(lcp);
            prefixes.push(lcp);
        }
        if max_lcp == 0 {
            return None;
        }
        let mut best = self.best_structural_cut(&prefixes, &structural, ranges);
        if best.is_some_and(|(_, cut, _)| cut == max_lcp) {
            return best;
        }
        let from = best.map_or(0, |(_, cut, _)| cut);
        // Only an entry edge inside `from, max_lcp]` can beat `from`, and the
        // scan is how that edge is proved to be a piece boundary. With no such
        // edge the answer is already final; the no-reasoning assistant turn
        // (the previous text ends on the header, the new one on `</think>`)
        // is the common case and must not scan the whole prompt.
        let candidate = self.entries.iter().any(|entry| {
            entry
                .edges
                .iter()
                .any(|(byte, _)| *byte > from && *byte <= max_lcp)
        });
        if !candidate {
            return best;
        }
        let cuts = tokenizer
            .prompt_cut_offsets_from(text, ranges, from, max_lcp)
            .ok()?;
        for (index, entry) in self.entries.iter().enumerate() {
            let lcp = prefixes[index];
            if lcp == 0 {
                continue;
            }
            for &(byte, tokens) in entry.edges.iter().rev() {
                if byte == 0 || byte > lcp || cuts.binary_search(&byte).is_err() {
                    continue;
                }
                if !ranges_agree(&entry.ranges, ranges, byte) {
                    continue;
                }
                if best.is_none_or(|(_, cut, _)| byte > cut) {
                    best = Some((index, byte, tokens));
                }
                break;
            }
        }
        best
    }

    /// The best cut at a segment edge of `text`, without the piece scan.
    fn best_structural_cut(
        &self,
        prefixes: &[usize],
        structural: &[usize],
        ranges: &[Range<usize>],
    ) -> Option<(usize, usize, usize)> {
        let mut best: Option<(usize, usize, usize)> = None;
        for (index, entry) in self.entries.iter().enumerate() {
            let lcp = prefixes[index];
            if lcp == 0 {
                continue;
            }
            for &(byte, tokens) in entry.edges.iter().rev() {
                if byte == 0 || byte > lcp || structural.binary_search(&byte).is_err() {
                    continue;
                }
                if !ranges_agree(&entry.ranges, ranges, byte) {
                    continue;
                }
                if best.is_none_or(|(_, cut, _)| byte > cut) {
                    best = Some((index, byte, tokens));
                }
                break;
            }
        }
        best
    }

    /// Keep `entry` at the front, evicting the least recently used until the
    /// entry count and the byte cap both fit. An entry larger than the cap is
    /// not cached; the caller still gets its ids. A render inserted by a hit is
    /// added beside the entry it matched rather than in its place: that entry
    /// can be another conversation's live render, and replacing it would leave
    /// the ring holding one entry (see the module docs).
    fn store(&mut self, entry: Entry) {
        if entry.bytes > self.max_bytes {
            return;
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

/// Byte length of the longest common prefix. The common case — the new render
/// starts with the whole cached render — is a slice comparison the compiler
/// can vectorise; the byte loop only runs when it does not.
fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    if a.len() >= b.len() && a.starts_with(b) {
        return b.len();
    }
    let limit = a.len().min(b.len());
    let mut i = 0;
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

/// Whether the two range tables agree on every range that ends at or before
/// `cut`. Ranges after the cut are the suffix's business and may differ.
fn ranges_agree(old: &[Range<usize>], new: &[Range<usize>], cut: usize) -> bool {
    let mut old_index = 0;
    let mut new_index = 0;
    loop {
        let old_next = old.get(old_index).filter(|range| range.end <= cut);
        let new_next = new.get(new_index).filter(|range| range.end <= cut);
        match (old_next, new_next) {
            (None, None) => return true,
            (Some(old_range), Some(new_range)) if old_range == new_range => {
                old_index += 1;
                new_index += 1;
            }
            _ => return false,
        }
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

    /// A render shaped like the deployment's: BOS and the system marker, the system
    /// turn, one user turn, then the generation header.
    fn deployment_render(system: &str) -> (String, Vec<Range<usize>>) {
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

    /// Two sessions interleaved, as the deployment replay sends them. Every render
    /// shares `BOS`, the system marker and any common preamble, so the first
    /// in-turn render of a session matches the *other* session's render in
    /// that preamble. That cross hit must not evict the other session's
    /// render; if it does, the next prompt matches the one remaining entry in
    /// the preamble again and the cache never holds a conversation's prefix
    /// .
    #[test]
    fn a_cross_conversation_hit_keeps_the_render_it_matched() {
        let tokenizer = tokenizer();
        let (a, a_ranges) = deployment_render("You are a coding assistant.\n\n");
        let (b, b_ranges) = deployment_render("You are a math assistant.\n\nSecond session.\n");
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
}
