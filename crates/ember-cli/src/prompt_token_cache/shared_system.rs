//! Shared leading-system preamble cache for [`super::PromptTokenCache`].
//!
//! DeepSeek V4.1 Flash coding-agent fleets dispatch many independent Turn-0
//! sessions sharing an identical leading `"system"` message preamble and DSML
//! tool menu (typically 48–66 KiB, ~17,500 tokens), differing only in the
//! final `"user"` task turn (~0.5–1.5 KiB). Without a dedicated preamble cache,
//! every sibling Turn-0 session misses the session render ring, re-renders the
//! entire leading system + tool block, and scans the token ring via `best_cut`.
//!
//! Storing the rendered leading-system prefix (`messages[0..leading_systems]`)
//! and its pre-tokenized structural prefix (`SharedSystemTokens`) in a tiny
//! bounded side table (`SHARED_SYSTEM_MAX_ENTRIES = 8`) lets sibling Turn-0
//! sessions continue DSML rendering from `leading_system_end` and run lock-free
//! suffix BPE over only the trailing user turn without altering `self.render`
//! occupancy, ring eviction, or interned `RenderKey` lifetimes.

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

/// Process-wide monotonic hit clock shared by both [`PromptTokenCache`]'s
/// `shared_systems` table and `RawBodyCache`'s per-protocol `shared_systems`
/// tables so lock-free hit recency stamps come from a single domain.
static SHARED_SYSTEM_HIT_CLOCK: AtomicU64 = AtomicU64::new(1);

/// Lock-free hit-count + recency stamp counters shared across bounded
/// `shared_systems` side tables (kept boxed inside `Option` on entries that
/// are only occasionally shared so regular entries pay zero counter overhead).
pub(crate) struct SharedSystemCounters {
    hits: AtomicU64,
    last_hit: AtomicU64,
}

impl SharedSystemCounters {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            hits: AtomicU64::new(0),
            last_hit: AtomicU64::new(0),
        }
    }

    #[inline]
    pub(crate) fn bump(&self) {
        bump_shared_system_hit(&self.hits, &self.last_hit);
    }

    #[inline]
    pub(crate) fn stats(&self) -> (u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.last_hit.load(Ordering::Relaxed),
        )
    }
}

/// Lock-free hit-count + recency stamp update shared across all bounded
/// `shared_systems` side tables.
#[inline]
pub(crate) fn bump_shared_system_hit(hits: &AtomicU64, last_hit: &AtomicU64) {
    hits.fetch_add(1, Ordering::Relaxed);
    let stamp = SHARED_SYSTEM_HIT_CLOCK.fetch_add(1, Ordering::Relaxed);
    last_hit.store(stamp, Ordering::Relaxed);
}

/// Evict one victim from a bounded `shared_systems` side table while resisting
/// continuous cold-churn scans: always retire the oldest un-reused (`hits == 0`)
/// probationary entry first, and only fall back to the least-recently-hit reused
/// entry when every slot has been hit at least once. Returns `true` when an
/// element was removed.
pub(crate) fn evict_least_reused<T>(
    list: &mut Vec<T>,
    hits_and_last: impl Fn(&T) -> (u64, u64),
) -> bool {
    let victim = list
        .iter()
        .rposition(|e| hits_and_last(e).0 == 0)
        .or_else(|| {
            list.iter()
                .enumerate()
                .min_by_key(|&(idx, e)| (hits_and_last(e).1, std::cmp::Reverse(idx)))
                .map(|(idx, _)| idx)
        });
    if let Some(idx) = victim {
        list.remove(idx);
        true
    } else {
        false
    }
}

use ember_core::{Message, Tokenizer};
use serde_json::Value;

use super::chunked::{ChunkedMessages, ChunkedRanges, ChunkedText};
use super::continuation::{build_suffix_structural, incremental_max_id};
use super::raw_match::{raw_matches_cached, raw_tail_content_str};
use super::{
    edge_index, hash_render_key, hash_tail64, not_an_edge, push_offset, same_message,
    tail_edge_window, ChainSeed, ChainSeeds, Entry, PromptTokenCache, RawRenderHit, RenderHit,
    RenderKey, SharedRenderedPrefix, SharedRenderedPrompt, TokenizedMeta,
};

/// Maximum distinct shared leading-system preambles retained side-by-side.
pub(super) const SHARED_SYSTEM_MAX_ENTRIES: usize = 8;

/// Minimum rendered leading-system byte length before creating a shared
/// preamble entry. Avoids side-table churn on short chat system prompts while
/// capturing every agent harness / DSML tool-menu preamble.
pub(super) const SHARED_SYSTEM_MIN_BYTES: usize = 512;

/// Immutable pre-tokenized leading-system prefix shared across sibling Turn-0
/// sessions so suffix BPE and [`Entry`] assembly execute lock-free outside
/// `Mutex<PromptTokenCache>`.
pub(crate) struct SharedSystemTokens {
    pub(super) ids: Arc<[u32]>,
    pub(super) edges: Arc<[(usize, usize)]>,
    pub(super) prefix_bytes: usize,
    pub(super) prefix_ranges: usize,
    pub(super) prefix_tail_hash: u64,
    pub(super) last_prefix_range: Option<Range<usize>>,
    pub(super) max_id: u32,
    /// Non-owning link to the originating resident token-cache entry so sibling
    /// Turn-0 admissions can also inherit whole-block [`super::ChainSeed`]s.
    pub(super) source_ids: Weak<Vec<u32>>,
}

/// One cached leading-system preamble (`messages[0..msg_len]`, all `"system"`).
///
/// Holds a [`Weak`] reference to its interned [`RenderKey`] so evicting all
/// regular `RenderEntry`s under that key immediately releases both the interned
/// schema and this preamble entry on the next prune pass.
pub(super) struct SharedSystemEntry {
    pub(super) messages: ChunkedMessages,
    pub(super) msg_len: usize,
    pub(super) msg_bytes: usize,
    pub(super) tail_content_len: usize,
    pub(super) tail_content_hash: u64,
    pub(super) key: Weak<RenderKey<'static>>,
    pub(super) key_hash: u64,
    pub(super) prefix: Arc<SharedRenderedPrefix>,
    pub(super) tokens: Option<Arc<SharedSystemTokens>>,
    /// Durable per-rank whole-block `BlockChain` seeds covering this leading
    /// system preamble, surviving after the originating Turn-0 `Entry` is
    /// superseded by Turn 1 or evicted from the token ring.
    pub(super) chains: ChainSeeds,
    /// Lock-free reuse count and logical hit stamp so continuous cold-churn
    /// one-shot system prompts (`hits == 0`) evict ahead of reused warm
    /// preambles (`hits > 0`) without requiring a write lock on reads.
    pub(super) hits: AtomicU64,
    pub(super) last_hit: AtomicU64,
}

impl SharedSystemEntry {
    #[inline]
    pub(super) fn note_hit(&self) {
        bump_shared_system_hit(&self.hits, &self.last_hit);
    }
}

/// Shared leading-system preamble hits target first-turn sessions (no
/// assistant or tool history yet). Multi-turn requests that missed
/// `self.render` (e.g. reformatted tool arguments, malformed calls, or
/// non-continuable tool history) fail closed so fallback paths can still find
/// full-history matches or emit exact validation errors.
#[inline]
fn suffix_is_first_turn_messages(suffix: &[Message]) -> bool {
    !suffix.is_empty()
        && suffix.iter().all(|m| {
            matches!(m.role.as_str(), "system" | "user" | "latest_reminder")
                && m.tool_calls.is_empty()
                && m.tool_call_id.is_none()
        })
}

#[inline]
fn suffix_is_first_turn_raw(suffix: &[Value]) -> bool {
    !suffix.is_empty()
        && suffix.iter().all(|raw| {
            let Some(obj) = raw.as_object() else {
                return false;
            };
            if obj.get("function_call").is_some_and(|v| !v.is_null())
                || obj.get("tool_call_id").is_some_and(|v| !v.is_null())
            {
                return false;
            }
            match obj.get("tool_calls") {
                None | Some(Value::Null) => {}
                Some(Value::Array(calls)) if calls.is_empty() => {}
                Some(_) => return false,
            }
            let role = match obj.get("role") {
                None | Some(Value::Null) => "user",
                Some(Value::String(s)) => s.as_str(),
                Some(_) => return false,
            };
            matches!(role, "system" | "user" | "latest_reminder")
        })
}

impl PromptTokenCache {
    /// Drop shared leading-system entries whose interned [`RenderKey`] no
    /// longer has any live `RenderEntry` owner.
    pub(super) fn prune_shared_systems(&mut self) {
        self.shared_systems
            .retain(|entry| entry.key.strong_count() > 0);
    }

    /// Extract or reuse a [`SharedSystemEntry`] for the leading `"system"`
    /// messages of a newly stored DSML render when `leading_system_end` lands
    /// cleanly on a structural special-token boundary strictly before `cut`.
    pub(super) fn record_shared_system(
        &mut self,
        messages: &ChunkedMessages,
        leading_systems: usize,
        key: &Arc<RenderKey<'static>>,
        key_hash: u64,
        rendered: &SharedRenderedPrompt,
        cut: usize,
    ) -> Option<(Arc<SharedRenderedPrefix>, usize)> {
        if leading_systems == 0 || leading_systems >= messages.len() {
            return None;
        }
        let sys_cut = rendered.leading_system_end?;
        if sys_cut < SHARED_SYSTEM_MIN_BYTES
            || sys_cut >= cut
            || !rendered.text.is_char_boundary(sys_cut)
        {
            return None;
        }
        // Require every special range before `sys_cut` to end at or before
        // `sys_cut` and the immediately following range (e.g. `<｜User｜>`) to
        // start exactly at `sys_cut`, guaranteeing an exact DSML render and BPE
        // tokenization boundary.
        let mut sys_ranges_len = 0usize;
        let mut found_next_at_cut = false;
        let mut valid = true;
        rendered.special_ranges.for_each_from(0, |range| {
            if range.end <= sys_cut {
                if found_next_at_cut {
                    valid = false;
                    return false;
                }
                sys_ranges_len += 1;
                true
            } else if range.start == sys_cut && range.end <= cut {
                found_next_at_cut = true;
                false
            } else {
                valid = false;
                false
            }
        });
        if !valid || !found_next_at_cut {
            return None;
        }

        let sys_messages = messages.prefix_slice(leading_systems);
        let mut msg_bytes = 0usize;
        let mut clean_systems = true;
        sys_messages.for_each(|cached| {
            let m = &cached.message;
            if m.role != "system"
                || !m.tool_calls.is_empty()
                || m.tool_call_id.is_some()
                || m.reasoning.is_some()
            {
                clean_systems = false;
                return;
            }
            msg_bytes = msg_bytes.saturating_add(cached.bytes);
        });
        if !clean_systems {
            return None;
        }
        let last = sys_messages.last()?;
        let tail_content_len = last.message.content.len();
        let tail_content_hash = hash_tail64(last.message.content.as_bytes());
        let weak_key = Arc::downgrade(key);

        if let Some(pos) = self.shared_systems.iter().position(|old| {
            old.msg_len == leading_systems
                && old.tail_content_len == tail_content_len
                && old.tail_content_hash == tail_content_hash
                && old.key.ptr_eq(&weak_key)
                && old.prefix.text_len == sys_cut
                && old.prefix.ranges_len == sys_ranges_len
                && old
                    .messages
                    .eq_rev(&sys_messages, |a, b| same_message(&a.message, &b.message))
        }) {
            self.shared_systems[pos].note_hit();
            if pos != 0 {
                self.shared_systems[..=pos].rotate_right(1);
            }
            return Some((Arc::clone(&self.shared_systems[0].prefix), leading_systems));
        }

        let prefix = Arc::new(SharedRenderedPrefix {
            full_text: rendered.text.prefix_slice(sys_cut),
            text_len: sys_cut,
            full_ranges: rendered.special_ranges.prefix_slice(sys_ranges_len),
            ranges_len: sys_ranges_len,
            leading_system_end: Some(sys_cut),
        });
        let stored_prefix = Arc::clone(&prefix);
        self.prune_shared_systems();
        while self.shared_systems.len() >= SHARED_SYSTEM_MAX_ENTRIES {
            if !evict_least_reused(&mut self.shared_systems, |e| {
                (
                    e.hits.load(Ordering::Relaxed),
                    e.last_hit.load(Ordering::Relaxed),
                )
            }) {
                break;
            }
        }
        self.shared_systems.insert(
            0,
            SharedSystemEntry {
                messages: sys_messages,
                msg_len: leading_systems,
                msg_bytes,
                tail_content_len,
                tail_content_hash,
                key: weak_key,
                key_hash,
                prefix,
                tokens: None,
                chains: ChainSeeds::default(),
                hits: AtomicU64::new(0),
                last_hit: AtomicU64::new(0),
            },
        );
        Some((stored_prefix, leading_systems))
    }

    /// Populate [`SharedSystemTokens`] on the matching [`SharedSystemEntry`]
    /// from the newly finalized token-cache entry whose `ids` match `ids`.
    pub(super) fn attach_shared_system_tokens(
        &mut self,
        sys_pfx: &Arc<SharedRenderedPrefix>,
        ids: &Arc<Vec<u32>>,
    ) {
        let Some(sys_idx) = self
            .shared_systems
            .iter()
            .position(|entry| Arc::ptr_eq(&entry.prefix, sys_pfx))
        else {
            return;
        };
        if self.shared_systems[sys_idx].tokens.is_some() {
            return;
        }
        let Some(token_slot) = self.entry_slot_by_ids_ptr(ids) else {
            return;
        };
        let token_entry = self.entries.slot(token_slot);
        if token_entry.plain_added {
            return;
        }
        let sys_cut = sys_pfx.text_len;
        let sys_ranges = sys_pfx.ranges_len;
        if sys_cut == 0
            || token_entry.text.len() <= sys_cut
            || token_entry.ranges.len() <= sys_ranges
            || token_entry
                .ranges
                .get(sys_ranges)
                .is_none_or(|r| r.start != sys_cut)
        {
            return;
        }
        let last_prefix_range = if sys_ranges > 0 {
            let expected = sys_pfx.full_ranges.get(sys_ranges - 1);
            if expected.is_none() || token_entry.ranges.get(sys_ranges - 1) != expected {
                return;
            }
            expected
        } else {
            None
        };
        let prefix_tail_hash = sys_pfx.full_text.tail_hash64(sys_cut);
        if token_entry.text.tail_hash64(sys_cut) != prefix_tail_hash {
            return;
        }
        let Some(sys_tokens) = edge_index(&token_entry.edges, sys_cut) else {
            return;
        };
        if sys_tokens == 0 || sys_tokens > token_entry.ids.len() {
            return;
        }
        let mut structural = Vec::with_capacity(sys_ranges.saturating_mul(2) + 1);
        structural.push(0);
        sys_pfx.full_ranges.for_each_from(0, |range| {
            if range.start < sys_cut {
                push_offset(&mut structural, range.start);
            }
            if range.end < sys_cut {
                push_offset(&mut structural, range.end);
            }
            true
        });
        let before_cut = token_entry
            .edges
            .partition_point(|&(byte, _)| byte < sys_cut);
        let mut edges = Vec::with_capacity(structural.len());
        for &(byte, tokens) in &token_entry.edges[..before_cut] {
            if structural.binary_search(&byte).is_ok() {
                edges.push((byte, tokens));
            }
        }
        if edges.len() != structural.len() || edges.first() != Some(&(0, 0)) {
            return;
        }
        let sys_ids: Arc<[u32]> = Arc::from(&token_entry.ids[..sys_tokens]);
        let max_id = sys_ids.iter().copied().max().unwrap_or(0);
        self.shared_systems[sys_idx].tokens = Some(Arc::new(SharedSystemTokens {
            ids: sys_ids,
            edges: Arc::from(edges),
            prefix_bytes: sys_cut,
            prefix_ranges: sys_ranges,
            prefix_tail_hash,
            last_prefix_range: last_prefix_range.cloned(),
            max_id,
            source_ids: Arc::downgrade(&token_entry.ids),
        }));
    }

    fn build_shared_system_hit<'a>(
        entry: &SharedSystemEntry,
        key: &'a RenderKey<'a>,
    ) -> RenderHit<'a> {
        entry.note_hit();
        RenderHit {
            request_key: key,
            interned_key: entry.key.clone(),
            key_hash: entry.key_hash,
            prefix: Arc::clone(&entry.prefix),
            start: entry.msg_len,
            covered: entry.msg_len,
            last_role: "system".to_owned(),
            parent_ids: None,
            shared_system_tokens: entry.tokens.as_ref().map(Arc::clone),
            is_shared_system: true,
        }
    }

    fn build_shared_system_raw_hit<'a>(
        entry: &SharedSystemEntry,
        key: &'a RenderKey<'a>,
    ) -> RawRenderHit<'a> {
        RawRenderHit {
            hit: Self::build_shared_system_hit(entry, key),
            prefix_messages: entry.messages.clone(),
            prefix_msg_bytes: entry.msg_bytes,
            prefix_has_tool_history: false,
            prefix_has_assistant: false,
            prefix_leading_systems: entry.msg_len,
            prefix_all_leading_system: true,
            prefix_first_is_system: true,
        }
    }

    /// Match a raw-byte-prematched handle against [`Self::shared_systems`] for
    /// a strict first-turn extension (`allow_exact && suffix_is_first_turn_raw`).
    pub(super) fn lookup_shared_system_prematched<'a>(
        &self,
        prefix_ptr: &Arc<SharedRenderedPrefix>,
        prefix_msg_len: usize,
        raw_suffix: &[Value],
        key: &'a RenderKey<'a>,
        allow_exact: bool,
    ) -> Option<RawRenderHit<'a>> {
        if !allow_exact || !suffix_is_first_turn_raw(raw_suffix) {
            return None;
        }
        let entry = self.shared_systems.iter().find(|entry| {
            entry.msg_len == prefix_msg_len && Arc::ptr_eq(&entry.prefix, prefix_ptr)
        })?;
        let arc_key = entry.key.upgrade()?;
        if arc_key.as_ref() != key {
            return None;
        }
        Some(Self::build_shared_system_raw_hit(entry, key))
    }

    /// Fallback lookup against [`Self::shared_systems`] when `self.render`
    /// missed for raw JSON `messages` (strict first-turn extensions only).
    pub(super) fn lookup_shared_system_raw<'a>(
        &self,
        raw_messages: &[Value],
        key: &'a RenderKey<'a>,
        allow_exact: bool,
        normalise_replies: bool,
    ) -> Option<RawRenderHit<'a>> {
        if !allow_exact {
            return None;
        }
        let mut best: Option<usize> = None;
        let mut best_len = 0usize;
        let mut key_hash: Option<u64> = None;
        let mut verified_key: Option<Arc<RenderKey<'static>>> = None;
        for (idx, entry) in self.shared_systems.iter().enumerate() {
            let len = entry.msg_len;
            if len == 0 || len >= raw_messages.len() || len <= best_len {
                continue;
            }
            if !suffix_is_first_turn_raw(&raw_messages[len..]) {
                continue;
            }
            let target_raw = &raw_messages[len - 1];
            if let Some(tail) = raw_tail_content_str(target_raw, normalise_replies) {
                if entry.tail_content_len != tail.len()
                    || entry.tail_content_hash != hash_tail64(tail.as_bytes())
                {
                    continue;
                }
            }
            let last_cached = entry.messages.last().expect("len > 0");
            if !raw_matches_cached(target_raw, last_cached, normalise_replies) {
                continue;
            }
            if key_hash.is_some_and(|hash| entry.key_hash != hash) {
                continue;
            }
            let Some(arc_key) = entry.key.upgrade() else {
                continue;
            };
            if !verified_key
                .as_ref()
                .is_some_and(|verified| Arc::ptr_eq(verified, &arc_key))
            {
                if arc_key.as_ref() != key {
                    key_hash.get_or_insert_with(|| hash_render_key(key));
                    continue;
                }
                verified_key = Some(arc_key);
                key_hash = Some(entry.key_hash);
            }
            if !entry
                .messages
                .all_prefix_match_rev(&raw_messages[..len - 1], |cached, raw| {
                    raw_matches_cached(raw, cached, normalise_replies)
                })
            {
                continue;
            }
            best = Some(idx);
            best_len = len;
        }
        best.map(|idx| Self::build_shared_system_raw_hit(&self.shared_systems[idx], key))
    }

    /// Fallback lookup against [`Self::shared_systems`] when `self.render`
    /// missed for converted [`Message`] slices (strict first-turn extensions only).
    pub(super) fn lookup_shared_system<'a>(
        &self,
        messages: &[Message],
        key: &'a RenderKey<'a>,
        allow_exact: bool,
    ) -> Option<RenderHit<'a>> {
        if !allow_exact {
            return None;
        }
        let mut best: Option<usize> = None;
        let mut best_len = 0usize;
        let mut key_hash: Option<u64> = None;
        let mut verified_key: Option<Arc<RenderKey<'static>>> = None;
        for (idx, entry) in self.shared_systems.iter().enumerate() {
            let len = entry.msg_len;
            if len == 0 || len >= messages.len() || len <= best_len {
                continue;
            }
            if !suffix_is_first_turn_messages(&messages[len..]) {
                continue;
            }
            let target_msg = &messages[len - 1];
            if entry.tail_content_len != target_msg.content.len()
                || entry.tail_content_hash != hash_tail64(target_msg.content.as_bytes())
            {
                continue;
            }
            let last_cached = entry.messages.last().expect("len > 0");
            if !same_message(&last_cached.message, target_msg) {
                continue;
            }
            if key_hash.is_some_and(|hash| entry.key_hash != hash) {
                continue;
            }
            let Some(arc_key) = entry.key.upgrade() else {
                continue;
            };
            if !verified_key
                .as_ref()
                .is_some_and(|verified| Arc::ptr_eq(verified, &arc_key))
            {
                if arc_key.as_ref() != key {
                    key_hash.get_or_insert_with(|| hash_render_key(key));
                    continue;
                }
                verified_key = Some(arc_key);
                key_hash = Some(entry.key_hash);
            }
            if !entry
                .messages
                .all_prefix_match_rev(&messages[..len - 1], |a, b| same_message(&a.message, b))
            {
                continue;
            }
            best = Some(idx);
            best_len = len;
        }
        best.map(|idx| Self::build_shared_system_hit(&self.shared_systems[idx], key))
    }

    /// Lock-free suffix BPE encode and [`Entry`] assembly for a validated
    /// [`SharedSystemTokens`] hit. Returns `Ok(None)` to fall back to normal
    /// `best_cut` if any structural precondition disagrees.
    pub(super) fn encode_from_shared_system_unlocked(
        sys: &SharedSystemTokens,
        tokenizer: &Tokenizer,
        text: &ChunkedText,
        special_ranges: &ChunkedRanges,
        boundary: usize,
        leading_system: Option<usize>,
    ) -> ember_core::Result<Option<(Entry, usize, Option<usize>, u32, usize)>> {
        let cut = sys.prefix_bytes;
        let prefix_ranges = sys.prefix_ranges;
        let prefix_tokens = sys.ids.len();
        if cut == 0
            || cut >= text.len()
            || prefix_tokens == 0
            || special_ranges.len() <= prefix_ranges
            || boundary < cut
            || leading_system.is_some_and(|at| at < cut)
        {
            return Ok(None);
        }
        if sys.prefix_tail_hash != text.tail_hash64(cut) {
            return Ok(None);
        }
        if prefix_ranges > 0
            && special_ranges.get(prefix_ranges - 1) != sys.last_prefix_range.as_ref()
        {
            return Ok(None);
        }
        let suffix_ranges_cow = special_ranges.suffix_contiguous_from(prefix_ranges);
        let suffix_ranges = suffix_ranges_cow.as_ref();
        // A special token (e.g. `<｜User｜>` or `<｜System｜>`) must begin
        // right at `cut`, guaranteeing an exact BPE segment boundary with no
        // cross-seam merges.
        if suffix_ranges.first().is_none_or(|r| r.start != cut) {
            return Ok(None);
        }
        let mut cursor = cut;
        for range in suffix_ranges {
            if range.start < cursor
                || range.end < range.start
                || range.end > text.len()
                || !text.is_char_boundary(range.start)
                || !text.is_char_boundary(range.end)
            {
                return Ok(None);
            }
            cursor = range.end;
        }
        let (supersede_cut, tail_start) = tail_edge_window(text, special_ranges, boundary);
        if tail_start < cut || supersede_cut < cut {
            return Ok(None);
        }

        let suffix_structural = build_suffix_structural(cut, text.len(), suffix_ranges);
        let piece_edges_from = if leading_system.is_some_and(|at| {
            cut < at && at < tail_start && suffix_structural.binary_search(&at).is_err()
        }) {
            cut
        } else {
            tail_start
        };
        let chunk = text.tail_contiguous_from(cut);
        let suffix = tokenizer.encode_prompt_chunk_from_with_tail_edges(
            &chunk,
            cut,
            suffix_ranges,
            cut,
            piece_edges_from,
        )?;
        let (suffix_ids, suffix_edges) = (suffix.ids, suffix.edges);
        let suffix_len = suffix_ids.len();
        let query_at = |at: usize| -> Option<usize> {
            if at == cut {
                Some(prefix_tokens)
            } else {
                edge_index(&suffix_edges, at).map(|tokens| prefix_tokens + tokens)
            }
        };
        let tokens_at = query_at(boundary).ok_or_else(|| not_an_edge(boundary))?;
        let leading_at = leading_system.and_then(query_at);

        let total_ids_len = prefix_tokens + suffix_len;
        let mut ids = Vec::with_capacity(total_ids_len);
        ids.extend_from_slice(&sys.ids);
        ids.extend_from_slice(&suffix_ids);

        let before_cut = sys.edges.partition_point(|&(byte, _)| byte < cut);
        let extra = suffix_edges
            .iter()
            .filter(|&&(byte, _)| {
                (byte >= tail_start && byte <= supersede_cut)
                    || suffix_structural.binary_search(&byte).is_ok()
            })
            .count();
        let mut edges = Vec::with_capacity(before_cut + extra);
        edges.extend_from_slice(&sys.edges[..before_cut]);
        for &(byte, tokens) in &suffix_edges {
            if (byte >= tail_start && byte <= supersede_cut)
                || suffix_structural.binary_search(&byte).is_ok()
            {
                edges.push((byte, prefix_tokens + tokens));
            }
        }

        let new_supersede_tokens = if supersede_cut == 0 {
            0
        } else {
            edge_index(&edges, supersede_cut)
                .unwrap_or(0)
                .min(ids.len())
        };
        let (max_id, supersede_max_id) = incremental_max_id(
            &sys.ids,
            prefix_tokens,
            sys.max_id,
            prefix_tokens,
            &suffix_ids,
            &ids,
            new_supersede_tokens,
        );
        let entry = Entry::new(
            text.clone(),
            special_ranges.clone(),
            ids,
            edges,
            supersede_cut,
            tail_start,
            max_id,
            new_supersede_tokens,
            supersede_max_id,
            ChainSeeds::default(),
        );
        Ok(Some((entry, tokens_at, leading_at, max_id, suffix_len)))
    }

    /// Publish an [`Entry`] built lock-free from [`SharedSystemTokens`],
    /// preserving tight `(shared_bytes, peer_lcp_upper)` bounds and inheriting
    /// any resident whole-block [`ChainSeed`] prefix without superseding peers.
    pub(super) fn publish_shared_system(
        &mut self,
        sys: &SharedSystemTokens,
        mut entry: Entry,
        tokens_at: usize,
        leading_at: Option<usize>,
        max_id: u32,
        suffix_len: usize,
    ) -> TokenizedMeta<Arc<Vec<u32>>> {
        let cut = sys.prefix_bytes;
        let prefix_tokens = sys.ids.len();
        self.hits += 1;
        self.reused_tokens += prefix_tokens as u64;
        self.encoded_tokens += suffix_len as u64;

        let mut lower = 0usize;
        let id_bytes = std::mem::size_of_val(entry.ids.as_slice());
        let mut chains = ChainSeeds::default();
        let sys_entry_idx = self.shared_systems.iter().position(|e| {
            e.tokens
                .as_ref()
                .is_some_and(|t| Arc::ptr_eq(&t.ids, &sys.ids))
        });
        if let Some(idx) = sys_entry_idx {
            for seed in self.shared_systems[idx].chains.iter() {
                let covered = seed.chain.resumable_tokens(prefix_tokens.min(seed.covered));
                if covered != 0 {
                    chains.attach(
                        ChainSeed {
                            chain: Arc::clone(&seed.chain),
                            covered,
                        },
                        self.chain_ranks,
                        id_bytes,
                    );
                }
            }
        }
        if let Some(src_ids) = sys.source_ids.upgrade() {
            if let Some(source_slot) = self.entry_slot_by_ids_ptr(&src_ids) {
                let source = self.entries.slot(source_slot);
                lower = self.shared_bytes.min(cut);
                let sys_id_bytes = std::mem::size_of_val(sys.ids.as_ref());
                for seed in source.chains.iter() {
                    let covered = seed.chain.resumable_tokens(prefix_tokens.min(seed.covered));
                    if covered != 0 {
                        if let Some(idx) = sys_entry_idx {
                            let existing = self.shared_systems[idx]
                                .chains
                                .matching(seed.chain.block_tokens(), seed.chain.domain());
                            if existing.is_none_or(|old| covered > old.covered) {
                                self.shared_systems[idx].chains.attach(
                                    ChainSeed {
                                        chain: Arc::clone(&seed.chain),
                                        covered,
                                    },
                                    self.chain_ranks,
                                    sys_id_bytes,
                                );
                            }
                        }
                        if chains
                            .matching(seed.chain.block_tokens(), seed.chain.domain())
                            .is_none_or(|old| covered > old.covered)
                        {
                            chains.attach(
                                ChainSeed {
                                    chain: Arc::clone(&seed.chain),
                                    covered,
                                },
                                self.chain_ranks,
                                id_bytes,
                            );
                        }
                    }
                }
            }
        }
        entry.chains = chains;

        // Sound upper bound on LCP(entry, peer) across all existing residents
        // without scanning `0..cut`: for any resident `peer`, if `peer.len() <=
        // upper` or `peer[upper] != entry[upper]`, `LCP(entry, peer) <= upper`;
        // otherwise `LCP(entry, peer) <= cut + common_prefix_len_from(cut)`.
        let mut upper = cut;
        let entry_len = entry.text.len();
        for peer in &self.entries {
            if upper == entry_len {
                break;
            }
            if peer.text.len() <= upper {
                continue;
            }
            if peer.text.byte_at(upper) != entry.text.byte_at(upper) {
                continue;
            }
            let cand = cut + entry.text.common_prefix_len_from(cut, &peer.text);
            if cand > upper {
                upper = cand;
            }
        }

        let ids = self.store(entry, None, Some((lower, upper)));
        (ids, tokens_at, leading_at, max_id)
    }

    /// Resolve and attach the shared leading-system preamble for a newly
    /// constructed [`RenderEntry`] before pushing it into `self.render`.
    pub(super) fn attach_shared_system_for_entry(
        &mut self,
        entry: &mut super::RenderEntry,
        parent: Option<&RenderHit<'_>>,
        rendered: &SharedRenderedPrompt,
        cut: usize,
    ) -> Option<(Arc<SharedRenderedPrefix>, usize)> {
        let system_prefix = match parent {
            Some(p) if p.is_shared_system && p.covered == entry.leading_systems => {
                Some((Arc::clone(&p.prefix), p.covered))
            }
            None
            | Some(RenderHit {
                is_shared_system: true,
                ..
            }) => self.record_shared_system(
                &entry.messages,
                entry.leading_systems,
                &entry.key,
                entry.key_hash,
                rendered,
                cut,
            ),
            Some(_) => None,
        };
        if let Some((ref sys_pfx, _)) = system_prefix {
            entry.system_prefix = Some(Arc::downgrade(sys_pfx));
        }
        system_prefix
    }

    /// Single-lock helper for [`Self::encode_with_leading_hint`] when `hint`
    /// carries [`SharedSystemTokens`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_encode_shared_system_locked(
        &mut self,
        sys: &SharedSystemTokens,
        tokenizer: &Tokenizer,
        text: &ChunkedText,
        special_ranges: &ChunkedRanges,
        boundary: usize,
        leading_system: Option<usize>,
        shared_context_end: Option<usize>,
        attach_render: Option<(&Arc<SharedRenderedPrefix>, bool)>,
    ) -> ember_core::Result<Option<(Arc<Vec<u32>>, usize, Option<usize>, Option<usize>, u32)>> {
        let Some((entry, tokens_at, leading_at, max_id, suffix_len)) =
            Self::encode_from_shared_system_unlocked(
                sys,
                tokenizer,
                text,
                special_ranges,
                boundary,
                leading_system,
            )?
        else {
            return Ok(None);
        };
        let shared_ctx_tokens = shared_context_end.and_then(|ctx| {
            super::slru::token_count_at_byte_offset_with_edges(
                tokenizer,
                &entry.ids,
                &entry.edges,
                text.len(),
                ctx,
            )
        });
        let result =
            self.publish_shared_system(sys, entry, tokens_at, leading_at, max_id, suffix_len);
        self.maybe_attach_render(attach_render, &result, shared_ctx_tokens);
        Ok(Some((
            result.0,
            result.1,
            result.2,
            shared_ctx_tokens,
            result.3,
        )))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use ember_core::chat::{Message, RenderOptions, ToolCallMessage};
    use ember_core::dsml::DsmlEncoder;
    use ember_core::Tokenizer;
    use serde_json::json;

    use super::*;
    use crate::prompt_token_cache::{
        ContinuationHint, PromptTokenCache, RawRenderLookup, RenderKey, RenderLookup, RenderStore,
        RenderTools, SharedRenderedPrompt,
    };
    use crate::serve::{parse_dsml_raw_suffix, request_messages_for_dsml_with_raw};
    use crate::session_cache::BlockChain;

    fn test_tokenizer() -> Tokenizer {
        let zst = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../fixtures/deepseek-recipe/tokenizer.json.zst"),
        )
        .expect("read tokenizer fixture");
        let json = zstd::stream::decode_all(&zst[..]).expect("decompress tokenizer fixture");
        Tokenizer::from_json(&json).expect("recipe tokenizer")
    }

    fn test_opts() -> RenderOptions {
        RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(true),
            preserve_thinking: Some(true),
            ..RenderOptions::default()
        }
    }

    fn sample_tools() -> Vec<Value> {
        vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a workspace file by path and optional line range.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"}
                    },
                    "required": ["path"]
                }
            }
        })]
    }

    fn test_key(tools: Vec<Value>) -> RenderKey<'static> {
        RenderKey {
            thinking: true,
            drop_thinking: false,
            effort: None,
            tool_choice_required: false,
            response_format: None,
            tools: RenderTools::Owned(tools),
        }
    }

    #[test]
    fn shared_system_sibling_turn0_bit_exact_render_tokens_edges_and_chain() {
        let tok = test_tokenizer();
        let enc = DsmlEncoder::from_builtin_asset();
        let opts = test_opts();
        let tools = sample_tools();
        let key = test_key(tools.clone());
        let domain = [0x5au8; 32];

        let sys0 = "Shared DSV4.1 agent system policy block.\n".repeat(20);
        let sys1 = "Workspace rules, safety constraints, and editing conventions.\n".repeat(25);
        assert!(sys0.len() + sys1.len() > SHARED_SYSTEM_MIN_BYTES);

        let cache = Mutex::new(PromptTokenCache::for_world(4));

        // 1. Cold Session A Turn 0 seeds both `render` and `shared_systems` (+ tokens & chain).
        let req_a = json!({
            "tools": tools,
            "messages": [
                {"role": "system", "content": sys0},
                {"role": "system", "content": sys1},
                {"role": "user", "content": "Inspect crates/ember-cli/src/serve/chat.rs."}
            ]
        });
        let (msgs_a, raw_a) = request_messages_for_dsml_with_raw(&req_a, "", None, true).unwrap();
        let rendered_a =
            SharedRenderedPrompt::from(enc.render_prompt(&msgs_a, Some(&tools), &opts).unwrap());
        let stored_a = cache
            .lock()
            .unwrap()
            .store_render_with_raw(
                msgs_a,
                raw_a,
                RenderStore::Full(key.clone()),
                3,
                &rendered_a,
            )
            .expect("store session A");
        assert!(stored_a.system_prefix.is_some());
        let (ids_a, replay_a, lead_a, _max_a) = PromptTokenCache::encode_shared_arc_with_hint(
            &cache,
            &tok,
            rendered_a.text.clone(),
            rendered_a.special_ranges.clone(),
            rendered_a.replay_end.unwrap(),
            rendered_a.leading_system_end,
            None,
            Some((&stored_a.prefix, rendered_a.continues_marker)),
        )
        .unwrap();
        let chain_a = cache.lock().unwrap().chain_for(&ids_a, 32, domain);
        assert_eq!(
            chain_a.hashes(),
            BlockChain::new(32, domain, &ids_a).hashes()
        );
        {
            let guard = cache.lock().unwrap();
            assert_eq!(guard.render.len(), 1);
            assert_eq!(guard.shared_systems.len(), 1);
            assert!(guard.shared_systems[0].tokens.is_some());
            assert_eq!(
                guard.shared_systems[0].tokens.as_ref().unwrap().ids.len(),
                lead_a.unwrap()
            );
        }

        // 2. Sibling Session B Turn 0 hits `shared_systems` and runs lock-free suffix BPE.
        let req_b = json!({
            "tools": tools,
            "messages": [
                {"role": "system", "content": sys0},
                {"role": "system", "content": sys1},
                {"role": "user", "content": "Optimize prompt_token_cache shared system prefix."}
            ]
        });
        let raw_list_b = req_b["messages"].as_array().unwrap();
        let hit_b = match cache
            .lock()
            .unwrap()
            .render_lookup_raw(raw_list_b, &key, true, true)
        {
            RawRenderLookup::Prefix(hit) => hit,
            _ => panic!("expected shared-system Prefix hit for sibling Session B"),
        };
        assert_eq!(hit_b.covered(), 2);
        assert!(hit_b.hit.is_shared_system);
        let hint_b = hit_b
            .hit
            .continuation_hint()
            .expect("SharedSystem ContinuationHint");
        assert!(matches!(hint_b, ContinuationHint::SharedSystem(_)));

        let (suffix_msgs_b, suffix_raw_b) =
            parse_dsml_raw_suffix(&raw_list_b[hit_b.covered()..], hit_b.covered())
                .unwrap()
                .expect("aligned suffix B");
        let suffix_rendered_b = enc
            .render_prompt_continuing_suffix(
                &suffix_msgs_b,
                hit_b.start(),
                &opts,
                hit_b.prefix().text_len(),
                hit_b.prefix().leading_system_end,
                Some(hit_b.last_role()),
                true,
            )
            .unwrap();
        let fast_b = SharedRenderedPrompt::from_continuation(hit_b.prefix(), suffix_rendered_b);
        let stored_b = cache
            .lock()
            .unwrap()
            .store_render_continued_raw(&hit_b, suffix_msgs_b, suffix_raw_b, 3, &fast_b)
            .expect("store session B");
        let (ids_b, replay_b, lead_b, max_b) = PromptTokenCache::encode_shared_arc_with_hint(
            &cache,
            &tok,
            fast_b.text.clone(),
            fast_b.special_ranges.clone(),
            fast_b.replay_end.unwrap(),
            fast_b.leading_system_end,
            Some(&hint_b),
            Some((&stored_b.prefix, fast_b.continues_marker)),
        )
        .unwrap();

        // Compare bit-for-bit against an isolated cold render + tokenize + chain.
        let (full_msgs_b, _) = request_messages_for_dsml_with_raw(&req_b, "", None, true).unwrap();
        let cold_rendered_b = enc
            .render_prompt(&full_msgs_b, Some(&tools), &opts)
            .unwrap();
        assert_eq!(fast_b, cold_rendered_b);
        let mut cold_cache = PromptTokenCache::new();
        let (cold_ids_b, cold_replay_b, cold_lead_b) = cold_cache
            .encode_with_leading(
                &tok,
                cold_rendered_b.text.clone(),
                cold_rendered_b.special_ranges.clone(),
                cold_rendered_b.replay_end.unwrap(),
                cold_rendered_b.leading_system_end,
            )
            .unwrap();
        assert_eq!(ids_b.as_ref(), cold_ids_b.as_ref());
        assert_eq!(replay_b, cold_replay_b);
        assert_eq!(lead_b, cold_lead_b);
        assert_eq!(max_b, ids_b.iter().copied().max().unwrap_or(0));
        let chain_b = cache.lock().unwrap().chain_for(&ids_b, 32, domain);
        assert_eq!(
            chain_b.hashes(),
            BlockChain::new(32, domain, &ids_b).hashes()
        );
        assert!(
            chain_b.hashed_blocks() <= 4,
            "sibling Turn 0 must inherit shared system block chain (hashed={})",
            chain_b.hashed_blocks()
        );
        {
            let guard = cache.lock().unwrap();
            assert_eq!(guard.render.len(), 2, "Session A must remain resident");
            assert_eq!(guard.shared_systems.len(), 1);
            assert_eq!(
                guard.entries[0].edges.as_ref(),
                cold_cache.entries[0].edges.as_ref(),
                "shared-system entry edges must match cold encode verbatim"
            );
        }

        // 3. Session C adds a 3rd system message before user: updates `leading_system_end`.
        let req_c = json!({
            "tools": tools,
            "messages": [
                {"role": "system", "content": sys0},
                {"role": "system", "content": sys1},
                {"role": "system", "content": "Extra task-specific system guidance."},
                {"role": "user", "content": "Run unit tests and report."}
            ]
        });
        let raw_list_c = req_c["messages"].as_array().unwrap();
        let hit_c = match cache
            .lock()
            .unwrap()
            .render_lookup_raw(raw_list_c, &key, true, true)
        {
            RawRenderLookup::Prefix(hit) => hit,
            _ => panic!("expected shared-system Prefix hit for 3-system Session C"),
        };
        assert_eq!(hit_c.covered(), 2);
        let hint_c = hit_c.hit.continuation_hint().unwrap();
        let (suffix_msgs_c, _suffix_raw_c) =
            parse_dsml_raw_suffix(&raw_list_c[2..], 2).unwrap().unwrap();
        let suffix_rendered_c = enc
            .render_prompt_continuing_suffix(
                &suffix_msgs_c,
                hit_c.start(),
                &opts,
                hit_c.prefix().text_len(),
                hit_c.prefix().leading_system_end,
                Some(hit_c.last_role()),
                true,
            )
            .unwrap();
        let fast_c = SharedRenderedPrompt::from_continuation(hit_c.prefix(), suffix_rendered_c);
        let (ids_c, replay_c, lead_c, max_c) = PromptTokenCache::encode_shared_arc_with_hint(
            &cache,
            &tok,
            fast_c.text.clone(),
            fast_c.special_ranges.clone(),
            fast_c.replay_end.unwrap(),
            fast_c.leading_system_end,
            Some(&hint_c),
            None,
        )
        .unwrap();
        let (full_msgs_c, _) = request_messages_for_dsml_with_raw(&req_c, "", None, true).unwrap();
        let cold_rendered_c = enc
            .render_prompt(&full_msgs_c, Some(&tools), &opts)
            .unwrap();
        assert_eq!(fast_c, cold_rendered_c);
        let (cold_ids_c, cold_replay_c, cold_lead_c) = PromptTokenCache::new()
            .encode_with_leading(
                &tok,
                cold_rendered_c.text,
                cold_rendered_c.special_ranges,
                cold_rendered_c.replay_end.unwrap(),
                cold_rendered_c.leading_system_end,
            )
            .unwrap();
        assert_eq!(ids_c.as_ref(), cold_ids_c.as_ref());
        assert_eq!(replay_c, cold_replay_c);
        assert_eq!(lead_c, cold_lead_c);
        assert!(lead_c.unwrap() > lead_a.unwrap());
        assert_eq!(max_c, ids_c.iter().copied().max().unwrap_or(0));

        // 4. Returning Turn 1 of Session B matches Session B's 3-msg entry (not 2-msg shared).
        let mut turn1_b = raw_list_b.clone();
        turn1_b.push(json!({
            "role": "assistant",
            "content": "Checking cache.",
            "reasoning_content": "Read shared_system.rs first.",
            "tool_calls": [{
                "id": "call_b1",
                "type": "function",
                "function": {"name": "read_file", "arguments": "{\"path\":\"shared_system.rs\"}"}
            }]
        }));
        turn1_b.push(json!({
            "role": "tool",
            "tool_call_id": "call_b1",
            "content": "ok"
        }));
        let hit_b1 = match cache
            .lock()
            .unwrap()
            .render_lookup_raw(&turn1_b, &key, true, true)
        {
            RawRenderLookup::Prefix(hit) => hit,
            _ => panic!("expected Session B Turn-0 Prefix hit on Turn 1"),
        };
        assert_eq!(hit_b1.covered(), 3);
        assert!(!hit_b1.hit.is_shared_system);
        assert!(matches!(
            hit_b1.hit.continuation_hint(),
            Some(ContinuationHint::Parent { .. })
        ));
        assert!(replay_a > 0);
    }

    #[test]
    fn shared_system_fails_closed_on_key_mismatch_non_first_turn_and_eviction() {
        let enc = DsmlEncoder::from_builtin_asset();
        let opts = test_opts();
        let tools = sample_tools();
        let key = test_key(tools.clone());
        let sys = "Long shared system prompt for fail-closed verification.\n".repeat(25);
        let msgs = vec![Message::system(sys.clone()), Message::user("Task A")];
        let rendered =
            SharedRenderedPrompt::from(enc.render_prompt(&msgs, Some(&tools), &opts).unwrap());

        let mut cache = PromptTokenCache::new();
        let stored = cache
            .store_render_with_raw(msgs, vec![], RenderStore::Full(key.clone()), 2, &rendered)
            .expect("stored");
        let (sys_pfx, sys_len) = stored.system_prefix.expect("shared system created");
        assert_eq!(sys_len, 1);

        // Exact leading system only (not a strict extension) must miss.
        let sys_only = vec![Message::system(sys.clone())];
        assert!(matches!(
            cache.render_lookup(&sys_only, &key, true),
            RenderLookup::Miss
        ));

        // `allow_exact == false` must miss.
        let sibling = vec![Message::system(sys.clone()), Message::user("Task B")];
        assert!(matches!(
            cache.render_lookup(&sibling, &key, false),
            RenderLookup::Miss
        ));
        assert!(matches!(
            cache.render_lookup(&sibling, &key, true),
            RenderLookup::Prefix(hit) if hit.is_shared_system && hit.covered == 1
        ));

        // Altered RenderKey (thinking toggle) must miss.
        let mut alt_key = key.clone();
        alt_key.thinking = false;
        assert!(matches!(
            cache.render_lookup(&sibling, &alt_key, true),
            RenderLookup::Miss
        ));

        // Multi-turn suffix carrying assistant/tool turns must fail closed.
        let multi = vec![
            Message::system(sys),
            Message::user("Other"),
            Message {
                role: "assistant".into(),
                content: "call".into(),
                reasoning: None,
                tool_calls: vec![ToolCallMessage {
                    id: Some("c1".into()),
                    name: "read_file".into(),
                    arguments: json!({"path": "a.rs"}),
                }],
                tool_call_id: None,
            },
            Message {
                role: "tool".into(),
                content: "res".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("c1".into()),
            },
        ];
        assert!(matches!(
            cache.render_lookup(&multi, &key, true),
            RenderLookup::Miss
        ));

        // Evicting the sole RenderEntry under `key` prunes both `interned_keys`
        // and `shared_systems`, dropping `sys_pfx` weak liveness cleanly.
        let weak_sys = Arc::downgrade(&sys_pfx);
        drop(sys_pfx);
        assert!(weak_sys.strong_count() > 0);
        cache.render_max_entries = 1;
        let other_msgs = vec![Message::user("Unrelated session without tools")];
        let other_key = test_key(Vec::new());
        let other_rendered =
            SharedRenderedPrompt::from(enc.render_prompt(&other_msgs, None, &opts).unwrap());
        cache.store_render_with_raw(
            other_msgs,
            vec![],
            RenderStore::Full(other_key),
            1,
            &other_rendered,
        );
        assert!(cache.shared_systems.is_empty());
        assert_eq!(weak_sys.strong_count(), 0);
    }

    #[test]
    fn shared_system_scan_resistant_under_continuous_cold_churn() {
        let enc = DsmlEncoder::from_builtin_asset();
        let opts = test_opts();
        let tools = sample_tools();
        let key = test_key(tools.clone());
        let warm_a = "Warm coding agent system prompt A with strict verification.\n".repeat(25);
        let warm_b = "Warm coding agent system prompt B with structured tools.\n".repeat(25);

        let mut cache = PromptTokenCache::new();
        // Seed two warm shared-system preambles and touch each once so both
        // transition out of the probationary (`hits == 0`) tier.
        for (sys, first_user, second_user) in [
            (&warm_a, "Warm A task 1", "Warm A task 2"),
            (&warm_b, "Warm B task 1", "Warm B task 2"),
        ] {
            let msgs = vec![Message::system(sys.clone()), Message::user(first_user)];
            let rendered =
                SharedRenderedPrompt::from(enc.render_prompt(&msgs, Some(&tools), &opts).unwrap());
            let stored = cache
                .store_render_with_raw(msgs, vec![], RenderStore::Full(key.clone()), 2, &rendered)
                .expect("stored warm preamble");
            assert!(stored.system_prefix.is_some());
            let sibling = vec![Message::system(sys.clone()), Message::user(second_user)];
            assert!(matches!(
                cache.render_lookup(&sibling, &key, true),
                RenderLookup::Prefix(hit) if hit.is_shared_system && hit.covered == 1
            ));
        }

        // Flood 4x table capacity of unique salted one-shot cold-churn Turn-0
        // system prompts (`--cold-churn-scope full` shape). Under plain `pop()`,
        // 8 cold arrivals immediately wipe out both warm preambles.
        for i in 0..(SHARED_SYSTEM_MAX_ENTRIES * 4) {
            let cold_sys = format!(
                "[cold-churn-battle208-{i:04}] {}",
                "Unique one-shot cold arrival system prompt.\n".repeat(22)
            );
            let msgs = vec![
                Message::system(cold_sys),
                Message::user(format!("Cold task {i}")),
            ];
            let rendered =
                SharedRenderedPrompt::from(enc.render_prompt(&msgs, Some(&tools), &opts).unwrap());
            let stored = cache
                .store_render_with_raw(msgs, vec![], RenderStore::Full(key.clone()), 2, &rendered)
                .expect("stored cold preamble");
            assert!(stored.system_prefix.is_some());
            assert!(cache.shared_systems.len() <= SHARED_SYSTEM_MAX_ENTRIES);
        }

        // Both reused warm preambles must survive the entire 32-session cold flood.
        for (sys, user) in [
            (&warm_a, "Warm A after flood"),
            (&warm_b, "Warm B after flood"),
        ] {
            let probe = vec![Message::system(sys.clone()), Message::user(user)];
            assert!(
                matches!(
                    cache.render_lookup(&probe, &key, true),
                    RenderLookup::Prefix(hit) if hit.is_shared_system && hit.covered == 1
                ),
                "reused warm shared system preamble must survive continuous cold-churn flood"
            );
        }

        // When every slot has been reused (`hits > 0`), inserting a new preamble
        // must still evict the least-recently-hit reused slot cleanly.
        let mut reused_prompts = Vec::new();
        for i in 0..SHARED_SYSTEM_MAX_ENTRIES {
            let sys = format!(
                "Reused warm cohort {i:02} system prompt.\n{}",
                "Cohort body line for shared system table saturation.\n".repeat(22)
            );
            let msgs = vec![Message::system(sys.clone()), Message::user("seed")];
            let rendered =
                SharedRenderedPrompt::from(enc.render_prompt(&msgs, Some(&tools), &opts).unwrap());
            cache.store_render_with_raw(msgs, vec![], RenderStore::Full(key.clone()), 2, &rendered);
            let sibling = vec![Message::system(sys.clone()), Message::user("hit")];
            assert!(matches!(
                cache.render_lookup(&sibling, &key, true),
                RenderLookup::Prefix(hit) if hit.is_shared_system
            ));
            reused_prompts.push(sys);
        }
        assert_eq!(cache.shared_systems.len(), SHARED_SYSTEM_MAX_ENTRIES);
        // Refresh cohort 0 so cohort 1 becomes the least-recently-hit entry.
        let refresh0 = vec![
            Message::system(reused_prompts[0].clone()),
            Message::user("refresh"),
        ];
        assert!(matches!(
            cache.render_lookup(&refresh0, &key, true),
            RenderLookup::Prefix(hit) if hit.is_shared_system
        ));
        let fresh_sys = format!(
            "Fresh cohort replacement system prompt.\n{}",
            "Replacement body line for LRU fallback verification.\n".repeat(22)
        );
        let fresh_msgs = vec![Message::system(fresh_sys), Message::user("seed")];
        let fresh_rendered = SharedRenderedPrompt::from(
            enc.render_prompt(&fresh_msgs, Some(&tools), &opts).unwrap(),
        );
        cache.store_render_with_raw(
            fresh_msgs,
            vec![],
            RenderStore::Full(key.clone()),
            2,
            &fresh_rendered,
        );
        assert_eq!(cache.shared_systems.len(), SHARED_SYSTEM_MAX_ENTRIES);
        // Cohort 0 (recently refreshed) survives; cohort 1 (least-recently hit) was evicted.
        assert!(matches!(
            cache.render_lookup(&refresh0, &key, true),
            RenderLookup::Prefix(hit) if hit.is_shared_system
        ));
        let probe1 = vec![
            Message::system(reused_prompts[1].clone()),
            Message::user("probe"),
        ];
        assert!(
            matches!(cache.render_lookup(&probe1, &key, true), RenderLookup::Miss),
            "least-recently-hit reused preamble must evict once all slots are reused"
        );
    }
}
