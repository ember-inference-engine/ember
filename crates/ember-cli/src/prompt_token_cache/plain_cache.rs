//! Exact prefix and exact-turn token reuse for plain [`Tokenizer::encode`]
//! prompts (Qwen 3.8, GLM 5.3, Gemma 3/4, Mistral, Llama, and any frontend
//! whose rendered prompt carries no explicit control-token range table).
//!
//! # Soundness proof
//!
//! When [`Tokenizer::supports_plain_prefix_cache`] holds (`!added_has_empty`),
//! [`Tokenizer::encode`] splits `text` greedily on non-empty added tokens and
//! encodes each plain segment independently through the pre-tokenizer and BPE
//! merge table.
//!
//! For any cached plain entry `entry` whose `text` agrees with the new `text`
//! on `[0..lcp)`:
//!
//! 1. **Exact match:** If `lcp == text.len() == entry.text.len()`, the cached
//!    `Arc<Vec<u32>>` is returned immediately with zero scanning or BPE.
//! 2. **Safe added-token prefix:** Let `max_added = tokenizer.max_added_len()`.
//!    Every added token `r` in `entry.ranges` with `r.start + max_added <= lcp`
//!    lies strictly inside `[0..lcp)` together with every possible competing
//!    added-token match starting at or before `r.start`. By induction on the
//!    greedy scanner, `text` matches the exact same added-token sequence
//!    through `r.end`.
//! 3. **Bounded forward verification:** Any subsequent `r` in `entry.ranges`
//!    with `r.end <= lcp` is verified explicitly against `text` by checking
//!    that no earlier added token starts in `[first_unchecked..r.start)` and
//!    that `match_added_len_at(text, r.start) == Some(r.len())`. This catches
//!    trailing generation markers like `<think>` or `<|assistant|>` while
//!    rejecting longer prefix-sharing matches (e.g. `<|end|>` vs `<|end|>X`).
//! 4. **Plain-segment cut:** After the last verified added token `struct_cut`,
//!    if both `entry` and `text` reach the same plain-segment end `<= lcp`,
//!    that segment end is an exact structural cut. Otherwise, inside a long
//!    shared plain segment (e.g. a tokenizer with no added tokens), piece
//!    boundaries in `entry.edges` are accepted only up to the longest common
//!    prefix of [`Tokenizer::plain_piece_boundaries`] on the new segment,
//!    preventing lookahead regexes (`\s+(?!\S)`) from ever diverging across
//!    different trailing bytes.

use std::borrow::Cow;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ember_core::Tokenizer;

use super::chunked::{ChunkedRanges, ChunkedText};
use super::continuation::{cold_max_id_meta, incremental_max_id};
use super::slru::SlotId;
use super::{
    append_structural, bytes_eq_rev, common_prefix_len, edge_index, hash_tail64, push_offset,
    ChainSeed, ChainSeeds, Entry, PromptTokenCache,
};

static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);

pub(super) fn next_cache_id() -> u64 {
    NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed)
}

/// Optional continuation provenance supplied by a caller whose prompt was
/// built directly from a cached parent render (e.g. `JinjaChatTemplate`'s
/// incremental resume).
#[derive(Default, Clone, Copy)]
pub(crate) struct PlainProvenance<'a> {
    pub(crate) parent_ids: Option<&'a Arc<Vec<u32>>>,
    /// `(parent_text, proven_bytes)` certifying that `text[..proven_bytes]` was
    /// copied verbatim from the immutable `parent_text[..proven_bytes]`.
    pub(crate) proven_prefix: Option<(&'a Arc<String>, usize)>,
}

impl Entry {
    #[allow(clippy::too_many_arguments)]
    fn new_plain(
        text: Arc<String>,
        ranges: Vec<Range<usize>>,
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
            ChunkedText::from_arc_string(text),
            ChunkedRanges::from_vec(ranges),
            ids,
            edges,
            supersede_cut,
            tail_start,
            max_id,
            supersede_tokens,
            supersede_max_id,
            chains,
            true,
        )
    }
}

/// Verified cut inside one cached plain entry.
struct PlainCut {
    /// Byte offset where the suffix encode begins.
    cut: usize,
    /// Start byte of the plain segment containing `cut` (`== cut` for every
    /// structural segment/added-token boundary).
    seg_start: usize,
    /// Number of leading entries of `parent.ranges` strictly before `seg_start`.
    prefix_ranges_len: usize,
    /// Token count emitted before `cut`.
    prefix_tokens: usize,
    /// First byte offset at or after `seg_start` where an added token can still
    /// begin in the new text.
    next_scan_from: usize,
}

/// Owned proof detached from the cache mutex while suffix BPE runs.
struct PlainPrefixHit {
    slot: SlotId,
    cut: PlainCut,
    longest_lcp: usize,
    ids: Arc<Vec<u32>>,
    edges: Arc<Vec<(usize, usize)>>,
    prefix_ranges: Vec<Range<usize>>,
    insertions: u64,
    parent_supersede_tokens: usize,
    parent_supersede_max_id: u32,
}

impl PromptTokenCache {
    /// Process-unique monotonic identifier for this cache instance, used to
    /// scope cached plain-tokenization handles on shared Jinja templates so two
    /// distinct caches or tokenizers can never alias each other's token ids.
    #[must_use]
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Record an exact-turn hit satisfied directly from a template render
    /// handle's cached plain tokenization (skipping prompt string copy and
    /// `reuse_plain_exact` scan) so reuse counters stay consistent.
    pub(crate) fn note_plain_exact_hit(&mut self, token_count: usize, rendered_bytes: usize) {
        self.render_hits += 1;
        self.render_reused_bytes += rendered_bytes as u64;
        self.hits += 1;
        self.reused_tokens += token_count as u64;
    }

    /// Encode a plain prompt (`special_ranges.is_empty()`) through the shared
    /// process-wide token cache, reusing exact matches across TP ranks and
    /// proven prefixes across multi-turn continuations.
    ///
    /// Returns the exact token vector [`Tokenizer::encode`] would return, plus
    /// registers the entry in the shared ring so [`Self::chain_for`] and
    /// [`Self::exact_chain`] inherit incremental `BlockChain` hashes too.
    #[cfg(test)]
    pub(crate) fn encode_plain_shared(
        cache: &Mutex<Self>,
        tokenizer: &Tokenizer,
        text: String,
    ) -> ember_core::Result<Arc<Vec<u32>>> {
        Self::encode_plain_shared_with_max_id(cache, tokenizer, text).map(|(ids, _)| ids)
    }

    /// Variant of [`Self::encode_plain_shared`] that also returns the cached
    /// `max_id` over `ids` (0 when empty) so callers skip a full-vector
    /// vocabulary validation scan on returning prompts.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn encode_plain_shared_with_max_id(
        cache: &Mutex<Self>,
        tokenizer: &Tokenizer,
        text: String,
    ) -> ember_core::Result<(Arc<Vec<u32>>, Option<u32>)> {
        Self::encode_plain_shared_with_hint(cache, tokenizer, Cow::Owned(text), None)
    }

    /// Variant of [`Self::encode_plain_shared_with_max_id`] accepting a borrowed
    /// or owned prompt (`Cow::Borrowed` avoids copying an `ExactRendered` prompt
    /// when `reuse_plain_exact` hits) and an optional parent token-id hint from
    /// a verified raw-JSON prefix match so `prepare_plain` probes the exact
    /// parent resident in O(1) before scanning sibling sessions.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn encode_plain_shared_with_hint(
        cache: &Mutex<Self>,
        tokenizer: &Tokenizer,
        text: Cow<'_, str>,
        parent_ids_hint: Option<&Arc<Vec<u32>>>,
    ) -> ember_core::Result<(Arc<Vec<u32>>, Option<u32>)> {
        let provenance = PlainProvenance {
            parent_ids: parent_ids_hint,
            proven_prefix: None,
        };
        if !tokenizer.supports_plain_prefix_cache() {
            return tokenizer
                .encode(text.as_ref())
                .map(|ids| (Arc::new(ids), None));
        }
        let lock = || cache.lock().unwrap_or_else(|e| e.into_inner());
        let mut guard = lock();
        if guard.chain_ranks == 1 || guard.entries.is_empty() {
            return guard
                .encode_plain_with_provenance(tokenizer, text, provenance)
                .map(|(ids, m)| (ids, Some(m)));
        }
        if let Some((ids, max_id)) = guard.reuse_plain_exact(text.as_ref()) {
            return Ok((ids, Some(max_id)));
        }
        let hit = guard.prepare_plain_with_provenance(tokenizer, text.as_ref(), provenance);
        drop(guard);
        let entry = Self::tokenize_plain(hit.as_ref(), tokenizer, Arc::new(text.into_owned()))?;
        let max_id = entry.max_id;
        Ok((lock().publish_plain(hit, entry), Some(max_id)))
    }

    /// Zero-copy `Arc<String>` variant of [`Self::encode_plain_shared_with_hint`].
    /// Shares the exact immutable rendered buffer with `JinjaChatTemplate`'s
    /// render cache (avoiding duplicate prompt storage and full-prompt copies)
    /// and accepts optional `(parent_text, proven_bytes)` provenance so Phase -1
    /// proves byte agreement on `[0..proven_bytes]` in O(1) via `Arc::ptr_eq`
    /// without running a full-prompt `bytes_eq_rev` `memcmp`.
    pub(crate) fn encode_plain_shared_arc(
        cache: &Mutex<Self>,
        tokenizer: &Tokenizer,
        text: Arc<String>,
        provenance: PlainProvenance<'_>,
    ) -> ember_core::Result<(Arc<Vec<u32>>, Option<u32>)> {
        if !tokenizer.supports_plain_prefix_cache() {
            return tokenizer
                .encode(text.as_str())
                .map(|ids| (Arc::new(ids), None));
        }
        let lock = || cache.lock().unwrap_or_else(|e| e.into_inner());
        let mut guard = lock();
        if guard.chain_ranks == 1 || guard.entries.is_empty() {
            return guard
                .encode_plain_arc_with_provenance(tokenizer, text, provenance)
                .map(|(ids, m)| (ids, Some(m)));
        }
        if let Some((ids, max_id)) = guard.reuse_plain_exact(text.as_str()) {
            return Ok((ids, Some(max_id)));
        }
        let hit = guard.prepare_plain_with_provenance(tokenizer, text.as_str(), provenance);
        drop(guard);
        let entry = Self::tokenize_plain(hit.as_ref(), tokenizer, text)?;
        let max_id = entry.max_id;
        Ok((lock().publish_plain(hit, entry), Some(max_id)))
    }

    /// Single-owner variant of [`Self::encode_plain_shared`].
    #[cfg(test)]
    pub fn encode_plain(
        &mut self,
        tokenizer: &Tokenizer,
        text: String,
    ) -> ember_core::Result<Arc<Vec<u32>>> {
        if !tokenizer.supports_plain_prefix_cache() {
            return tokenizer.encode(&text).map(Arc::new);
        }
        self.encode_plain_with_provenance(tokenizer, Cow::Owned(text), PlainProvenance::default())
            .map(|(ids, _)| ids)
    }

    fn encode_plain_with_provenance(
        &mut self,
        tokenizer: &Tokenizer,
        text: Cow<'_, str>,
        provenance: PlainProvenance<'_>,
    ) -> ember_core::Result<(Arc<Vec<u32>>, u32)> {
        if let Some(res) = self.reuse_plain_exact(text.as_ref()) {
            return Ok(res);
        }
        let hit = self.prepare_plain_with_provenance(tokenizer, text.as_ref(), provenance);
        let entry = Self::tokenize_plain(hit.as_ref(), tokenizer, Arc::new(text.into_owned()))?;
        let max_id = entry.max_id;
        Ok((self.publish_plain(hit, entry), max_id))
    }

    fn encode_plain_arc_with_provenance(
        &mut self,
        tokenizer: &Tokenizer,
        text: Arc<String>,
        provenance: PlainProvenance<'_>,
    ) -> ember_core::Result<(Arc<Vec<u32>>, u32)> {
        if let Some(res) = self.reuse_plain_exact(text.as_str()) {
            return Ok(res);
        }
        let hit = self.prepare_plain_with_provenance(tokenizer, text.as_str(), provenance);
        let entry = Self::tokenize_plain(hit.as_ref(), tokenizer, text)?;
        let max_id = entry.max_id;
        Ok((self.publish_plain(hit, entry), max_id))
    }

    fn reuse_plain_exact(&mut self, text: &str) -> Option<(Arc<Vec<u32>>, u32)> {
        let bytes = text.as_bytes();
        let tail_hash = hash_tail64(bytes);
        let slot = self
            .entry_indices
            .by_plain_tail
            .get(&(bytes.len(), tail_hash))?
            .as_slice()
            .iter()
            .copied()
            .find(|&slot| {
                let entry = self.entries.slot(slot);
                entry.plain_added
                    && entry.text.len() == bytes.len()
                    && entry.full_tail_hash == tail_hash
                    && entry
                        .text
                        .as_single_str()
                        .is_some_and(|s| bytes_eq_rev(s.as_bytes(), bytes))
            })?;
        let promoted_slot = self.promote_entry(slot);
        let entry = self.entries.slot(promoted_slot);
        let ids = Arc::clone(&entry.ids);
        let max_id = entry.max_id;
        self.hits += 1;
        self.reused_tokens += ids.len() as u64;
        Some((ids, max_id))
    }

    fn prepare_plain_with_provenance(
        &self,
        tokenizer: &Tokenizer,
        text: &str,
        provenance: PlainProvenance<'_>,
    ) -> Option<PlainPrefixHit> {
        let text_bytes = text.as_bytes();
        if text_bytes.is_empty() {
            return None;
        }
        let max_added = tokenizer.max_added_len();

        // Phase -1: direct provenance hint from a verified raw-JSON prefix
        // match or incremental Jinja render. Probes the exact parent resident
        // in O(1) via secondary pointer indices before scanning sibling sessions.
        let mut seed: Option<(SlotId, PlainCut, usize)> = None;
        let mut hinted_slot: Option<SlotId> = None;
        if provenance.parent_ids.is_some() || provenance.proven_prefix.is_some() {
            let parent_text_hint = provenance.proven_prefix.map(|(p, _)| p);
            let matched_slot = provenance
                .parent_ids
                .and_then(|hint_ids| self.entry_slot_by_ids_ptr(hint_ids))
                .filter(|&slot| self.entries.slot(slot).plain_added)
                .or_else(|| {
                    let parent_text = parent_text_hint?;
                    self.entry_indices
                        .by_plain_text_ptr
                        .get(&(Arc::as_ptr(parent_text) as usize))?
                        .as_slice()
                        .iter()
                        .copied()
                        .find(|&slot| self.entries.slot(slot).plain_added)
                });
            if let Some(slot) = matched_slot {
                hinted_slot = Some(slot);
                let entry = self.entries.slot(slot);
                let entry_text_arc = entry
                    .text
                    .as_single_arc()
                    .expect("plain_added entry stores single Arc<String>");
                let eb = entry_text_arc.as_bytes();
                let lcp = match provenance.proven_prefix {
                    Some((parent_text, proven_bytes))
                        if proven_bytes > 0
                            && Arc::ptr_eq(entry_text_arc, parent_text)
                            && proven_bytes <= text_bytes.len()
                            && proven_bytes <= eb.len() =>
                    {
                        // O(1) pointer-identity proof: `text_bytes[..proven_bytes]`
                        // was copied verbatim from the immutable
                        // `entry.text[..proven_bytes]`, so only the remaining
                        // lookahead/suffix tail needs comparison.
                        proven_bytes
                            + common_prefix_len(&text_bytes[proven_bytes..], &eb[proven_bytes..])
                    }
                    _ => {
                        let sc = entry.supersede_cut;
                        if sc > 0
                            && sc <= text_bytes.len()
                            && sc <= eb.len()
                            && entry.supersede_tail_hash == hash_tail64(&text_bytes[..sc])
                            && bytes_eq_rev(&text_bytes[..sc], &eb[..sc])
                        {
                            sc + common_prefix_len(&text_bytes[sc..], &eb[sc..])
                        } else {
                            common_prefix_len(text_bytes, eb)
                        }
                    }
                };
                if let Some(cand) =
                    best_plain_cut_for_entry(tokenizer, text, entry, lcp, max_added, 0)
                {
                    if cand.cut > self.peer_lcp_upper {
                        let entry_ranges = entry
                            .ranges
                            .as_single_slice()
                            .expect("plain_added entry stores single ranges slice");
                        return Some(PlainPrefixHit {
                            slot,
                            prefix_ranges: entry_ranges[..cand.prefix_ranges_len].to_vec(),
                            cut: cand,
                            longest_lcp: lcp,
                            ids: Arc::clone(&entry.ids),
                            edges: Arc::clone(&entry.edges),
                            insertions: self.insertions,
                            parent_supersede_tokens: entry.supersede_tokens,
                            parent_supersede_max_id: entry.supersede_max_id,
                        });
                    }
                    seed = Some((slot, cand, lcp));
                }
            }
        }

        // Phase 0: locate a continuing session's previous turn in O(1) per
        // resident via its inline `(supersede_cut, supersede_tail_hash)` before
        // comparing shared system/tools preambles against unrelated peers.
        if seed.is_none() {
            for (slot, entry) in self.entries.iter_slots() {
                if !entry.plain_added || hinted_slot == Some(slot) {
                    continue;
                }
                let sc = entry.supersede_cut;
                if sc == 0 || sc > text_bytes.len() {
                    continue;
                }
                if entry.supersede_tail_hash != hash_tail64(&text_bytes[..sc]) {
                    continue;
                }
                let eb = entry
                    .text
                    .as_single_str()
                    .expect("plain_added entry stores single str")
                    .as_bytes();
                if eb.len() < sc || !bytes_eq_rev(&text_bytes[..sc], &eb[..sc]) {
                    continue;
                }
                let lcp = sc + common_prefix_len(&text_bytes[sc..], &eb[sc..]);
                if let Some(cand) =
                    best_plain_cut_for_entry(tokenizer, text, entry, lcp, max_added, 0)
                {
                    if cand.cut >= sc && cand.cut > self.peer_lcp_upper {
                        let entry_ranges = entry
                            .ranges
                            .as_single_slice()
                            .expect("plain_added entry stores single ranges slice");
                        return Some(PlainPrefixHit {
                            slot,
                            prefix_ranges: entry_ranges[..cand.prefix_ranges_len].to_vec(),
                            cut: cand,
                            longest_lcp: lcp,
                            ids: Arc::clone(&entry.ids),
                            edges: Arc::clone(&entry.edges),
                            insertions: self.insertions,
                            parent_supersede_tokens: entry.supersede_tokens,
                            parent_supersede_max_id: entry.supersede_max_id,
                        });
                    }
                    seed = Some((slot, cand, lcp));
                    break;
                }
            }
        }

        let mut longest_lcp = seed.as_ref().map_or(0, |(_, _, lcp)| *lcp);
        let mut shared_checked = longest_lcp.min(self.shared_bytes);
        let mut best = seed;

        for (slot, entry) in self.entries.iter_slots() {
            if !entry.plain_added
                || hinted_slot == Some(slot)
                || best.as_ref().is_some_and(|(s, _, _)| *s == slot)
            {
                continue;
            }
            let cur_cut = best.as_ref().map_or(0, |(_, c, _)| c.cut);
            let eb = entry
                .text
                .as_single_str()
                .expect("plain_added entry stores single str")
                .as_bytes();
            if cur_cut > 0 {
                if cur_cut >= text_bytes.len()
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
                let start = shared_checked.min(cur_cut);
                if !bytes_eq_rev(&text_bytes[start..cur_cut], &eb[start..cur_cut]) {
                    continue;
                }
                let lcp = cur_cut + tail;
                if lcp > longest_lcp {
                    longest_lcp = lcp;
                }
                if let Some(cand) =
                    best_plain_cut_for_entry(tokenizer, text, entry, lcp, max_added, cur_cut)
                {
                    if cand.cut > cur_cut {
                        best = Some((slot, cand, lcp));
                    }
                }
            } else {
                if eb.is_empty() || eb[0] != text_bytes[0] {
                    continue;
                }
                let lcp = shared_checked
                    + common_prefix_len(&text_bytes[shared_checked..], &eb[shared_checked..]);
                shared_checked = lcp.min(self.shared_bytes);
                if lcp > longest_lcp {
                    longest_lcp = lcp;
                }
                if lcp == 0 {
                    continue;
                }
                if let Some(cand) =
                    best_plain_cut_for_entry(tokenizer, text, entry, lcp, max_added, 0)
                {
                    if cand.cut > 0 {
                        best = Some((slot, cand, lcp));
                    }
                }
            }
        }

        let (slot, cut, _) = best?;
        let source = self.entries.slot(slot);
        let source_ranges = source
            .ranges
            .as_single_slice()
            .expect("plain_added entry stores single ranges slice");
        Some(PlainPrefixHit {
            slot,
            prefix_ranges: source_ranges[..cut.prefix_ranges_len].to_vec(),
            cut,
            longest_lcp,
            ids: Arc::clone(&source.ids),
            edges: Arc::clone(&source.edges),
            insertions: self.insertions,
            parent_supersede_tokens: source.supersede_tokens,
            parent_supersede_max_id: source.supersede_max_id,
        })
    }

    fn tokenize_plain(
        hit: Option<&PlainPrefixHit>,
        tokenizer: &Tokenizer,
        text: Arc<String>,
    ) -> ember_core::Result<Entry> {
        let Some(hit) = hit else {
            let ranges = tokenizer.scan_added_ranges_from(&text, 0);
            let (supersede_cut, tail_start) = plain_supersede_window(&text, &ranges);
            let encoding = tokenizer.encode_prompt_with_tail_edges(&text, &ranges, tail_start)?;
            let (max_id, supersede_tokens, supersede_max_id) =
                cold_max_id_meta(&encoding.ids, &encoding.edges, supersede_cut);
            return Ok(Entry::new_plain(
                text,
                ranges,
                encoding.ids,
                encoding.edges,
                supersede_cut,
                tail_start,
                max_id,
                supersede_tokens,
                supersede_max_id,
                ChainSeeds::default(),
            ));
        };

        let cut = hit.cut.cut;
        let seg_start = hit.cut.seg_start;
        let prefix_tokens = hit.cut.prefix_tokens;

        let suffix_ranges_abs = tokenizer.scan_added_ranges_from(&text, hit.cut.next_scan_from);
        let mut full_ranges = Vec::with_capacity(hit.prefix_ranges.len() + suffix_ranges_abs.len());
        full_ranges.extend_from_slice(&hit.prefix_ranges);
        full_ranges.extend_from_slice(&suffix_ranges_abs);
        let (supersede_cut, tail_start) = plain_supersede_window(&text, &full_ranges);

        let rel_ranges: Vec<Range<usize>> = suffix_ranges_abs
            .iter()
            .map(|r| (r.start - seg_start)..(r.end - seg_start))
            .collect();
        let (suffix_ids, suffix_edges_rel) = if cut == seg_start {
            let enc = tokenizer.encode_prompt_with_tail_edges(
                &text[cut..],
                &rel_ranges,
                tail_start.saturating_sub(cut),
            )?;
            (enc.ids, enc.edges)
        } else {
            let enc = tokenizer.encode_prompt_from_with_tail_edges(
                &text[seg_start..],
                &rel_ranges,
                cut - seg_start,
                tail_start.saturating_sub(seg_start),
            )?;
            (enc.ids, enc.edges)
        };

        let mut ids = Vec::with_capacity(prefix_tokens + suffix_ids.len());
        ids.extend_from_slice(&hit.ids[..prefix_tokens]);
        ids.extend_from_slice(&suffix_ids);

        // Compact edges to match cold misses: keep every structural segment edge
        // across the whole prompt plus piece edges only inside `tail_start..=supersede_cut`.
        let mut structural = Vec::with_capacity(full_ranges.len().saturating_mul(2) + 2);
        structural.push(0);
        for r in &full_ranges {
            push_offset(&mut structural, r.start);
            push_offset(&mut structural, r.end);
        }
        push_offset(&mut structural, text.len());

        let before_cut = hit.edges.partition_point(|&(byte, _)| byte < cut);
        let suffix_edges_abs: Vec<(usize, usize)> = suffix_edges_rel
            .into_iter()
            .map(|(byte, tok)| (seg_start + byte, tok))
            .collect();
        let parts = [
            (&hit.edges[..before_cut], 0),
            (&suffix_edges_abs[..], prefix_tokens),
        ]
        .map(|(all, base)| {
            let (head, rest) = all.split_at(all.partition_point(|e| e.0 < tail_start));
            let (tail, end) = rest.split_at(rest.partition_point(|e| e.0 <= supersede_cut));
            (head, tail, end, base)
        });
        let tail_edges: usize = parts.iter().map(|(_, tail, _, _)| tail.len()).sum();
        let mut edges = Vec::with_capacity(structural.len() + tail_edges);
        for (head, tail, end, base) in parts {
            append_structural(&mut edges, head, &structural, base);
            edges.extend(tail.iter().map(|&(byte, tokens)| (byte, base + tokens)));
            append_structural(&mut edges, end, &structural, base);
        }

        let new_supersede_tokens = if supersede_cut == 0 {
            0
        } else {
            edge_index(&edges, supersede_cut)
                .unwrap_or(0)
                .min(ids.len())
        };
        let (max_id, supersede_max_id) = incremental_max_id(
            &hit.ids,
            hit.parent_supersede_tokens,
            hit.parent_supersede_max_id,
            prefix_tokens,
            &suffix_ids,
            &ids,
            new_supersede_tokens,
        );
        Ok(Entry::new_plain(
            text,
            full_ranges,
            ids,
            edges,
            supersede_cut,
            tail_start,
            max_id,
            new_supersede_tokens,
            supersede_max_id,
            ChainSeeds::default(),
        ))
    }

    fn publish_plain(&mut self, hit: Option<PlainPrefixHit>, mut entry: Entry) -> Arc<Vec<u32>> {
        let Some(hit) = hit else {
            self.misses += 1;
            self.encoded_tokens += entry.ids.len() as u64;
            return self.store(entry, None, None);
        };
        let cut = hit.cut.cut;
        let prefix_tokens = hit.cut.prefix_tokens;
        self.hits += 1;
        self.reused_tokens += prefix_tokens as u64;
        self.encoded_tokens += (entry.ids.len() - prefix_tokens) as u64;

        let parent = self
            .entries
            .get_slot(hit.slot)
            .is_some_and(|e| Arc::ptr_eq(&e.ids, &hit.ids))
            .then_some(hit.slot)
            .or_else(|| self.entry_slot_by_ids_ptr(&hit.ids));
        let mut supersede = None;
        if let Some(parent) = parent {
            let source = self.entries.slot(parent);
            supersede = (source.supersede_cut > 0
                && cut >= source.supersede_cut
                && entry.text.len() >= source.text.len())
            .then_some(parent);
            let ids = &entry.ids;
            let mut chains = ChainSeeds::default();
            let mut verified = prefix_tokens;
            for seed in source.chains.iter() {
                let covered = seed.covered;
                if supersede.is_some()
                    && covered > verified
                    && covered <= ids.len()
                    && ids[verified..covered] == source.ids[verified..covered]
                {
                    verified = covered;
                }
                let covered = if covered <= verified {
                    covered
                } else {
                    seed.chain.resumable_tokens(prefix_tokens)
                };
                if covered != 0 {
                    chains.attach(
                        ChainSeed {
                            chain: Arc::clone(&seed.chain),
                            covered,
                        },
                        self.chain_ranks,
                        std::mem::size_of_val(ids.as_slice()),
                    );
                }
            }
            entry.chains = chains;
        }

        let mut lower = cut;
        let mut upper = hit.longest_lcp;
        if parent.is_none() {
            lower = self.entries.first().map_or(0, |peer| {
                entry
                    .text
                    .common_prefix_len_from(0, &peer.text)
                    .min(self.shared_bytes)
            });
        }
        if parent.is_none() || cut <= self.peer_lcp_upper {
            let shared = lower.min(self.shared_bytes);
            for peer in self.recent_entries_since(hit.insertions) {
                upper = upper.max(shared + entry.text.common_prefix_len_from(shared, &peer.text));
            }
        }
        self.store(entry, supersede, Some((lower, upper)))
    }
}

/// First byte offset at or after `struct_cut` where an added token in `text` is
/// not already proven identical to `entry` by `lcp` and `max_added`.
#[inline]
fn first_unchecked_added_pos(
    struct_cut: usize,
    lcp: usize,
    max_added: usize,
    text_len: usize,
) -> usize {
    if max_added == 0 {
        text_len
    } else if lcp >= max_added {
        struct_cut.max(lcp - max_added + 1)
    } else {
        struct_cut
    }
}

/// Compute the longest provably-exact prefix cut of `text` inside `entry` given
/// their verified byte `lcp`, returning `None` if no cut can exceed `min_cut`.
fn best_plain_cut_for_entry(
    tokenizer: &Tokenizer,
    text: &str,
    entry: &Entry,
    lcp: usize,
    max_added: usize,
    min_cut: usize,
) -> Option<PlainCut> {
    if lcp == 0 || lcp <= min_cut {
        return None;
    }

    // Step 1: every added token whose start + max_added <= lcp is guaranteed
    // identical by induction on the greedy matcher.
    let entry_ranges = entry
        .ranges
        .as_single_slice()
        .expect("plain_added entry stores single ranges slice");
    let mut verified_ranges = if max_added > 0 && lcp >= max_added {
        entry_ranges.partition_point(|r| r.start <= lcp - max_added)
    } else {
        0
    };
    let mut struct_cut = if verified_ranges > 0 {
        entry_ranges[verified_ranges - 1].end
    } else {
        0
    };

    // Step 2: verify the remaining added tokens inside `..=lcp` (typically 1-2
    // trailing generation markers like `<|assistant|>` / `<think>`).
    while let Some(r) = entry_ranges.get(verified_ranges) {
        if r.end > lcp {
            break;
        }
        let first_unchecked = first_unchecked_added_pos(struct_cut, lcp, max_added, text.len());
        if first_unchecked < r.start
            && tokenizer.find_next_added_start(text, first_unchecked) != Some(r.start)
        {
            break;
        }
        if tokenizer.match_added_len_at(text, r.start) != Some(r.len()) {
            break;
        }
        struct_cut = r.end;
        verified_ranges += 1;
    }

    // Step 3: examine the plain segment starting at `struct_cut`.
    let first_unchecked = first_unchecked_added_pos(struct_cut, lcp, max_added, text.len());
    let cached_seg_end = entry
        .ranges
        .get(verified_ranges)
        .map_or(entry.text.len(), |r| r.start);
    let text_seg_end = if max_added == 0 {
        text.len()
    } else {
        tokenizer
            .find_next_added_start(text, first_unchecked)
            .unwrap_or(text.len())
    };
    let seg_agree = lcp
        .min(cached_seg_end)
        .min(text_seg_end)
        .saturating_sub(struct_cut);

    // Subcase 3a: the entire plain segment `struct_cut..cached_seg_end` is
    // identical in both texts (even if the added token at `cached_seg_end`
    // differs, e.g. `<|end|>` vs `<|end|>X`).
    if cached_seg_end == text_seg_end && cached_seg_end <= lcp && cached_seg_end > struct_cut {
        if let Some(tokens) = edge_index(&entry.edges, cached_seg_end) {
            return Some(PlainCut {
                cut: cached_seg_end,
                seg_start: cached_seg_end,
                prefix_ranges_len: verified_ranges,
                prefix_tokens: tokens,
                next_scan_from: cached_seg_end,
            });
        }
    }

    // Subcase 3b: interior piece boundary inside a shared plain segment when
    // either no added token preceded it (e.g. 0-added-token tokenizer) or a
    // substantial plain prefix (> 256 B) remains past the last added token.
    // Skip the regex pre-tokenizer when `entry.edges` has no stored piece edge
    // strictly above `min_cut` within `struct_cut..=struct_cut + seg_agree`.
    if seg_agree > 0 && (struct_cut == 0 || seg_agree > 256) {
        let edge_start = entry.edges.partition_point(|&(b, _)| b < struct_cut);
        let min_needed = struct_cut.max(min_cut);
        let next_needed = if min_needed == struct_cut {
            edge_start + 1
        } else {
            entry.edges.partition_point(|&(b, _)| b <= min_needed)
        };
        if entry
            .edges
            .get(edge_start)
            .is_some_and(|&(b, _)| b == struct_cut)
            && entry
                .edges
                .get(next_needed)
                .is_some_and(|&(b, _)| b <= struct_cut + seg_agree)
        {
            let bounds =
                tokenizer.plain_piece_boundaries(&text[struct_cut..text_seg_end], seg_agree);
            let mut piece_cut = struct_cut;
            let mut piece_tokens = entry.edges[edge_start].1;
            for (&(eb, et), &rel) in entry.edges[edge_start..].iter().zip(&bounds) {
                if eb != struct_cut + rel {
                    break;
                }
                piece_cut = eb;
                piece_tokens = et;
            }
            if piece_cut > min_needed {
                return Some(PlainCut {
                    cut: piece_cut,
                    seg_start: struct_cut,
                    prefix_ranges_len: verified_ranges,
                    prefix_tokens: piece_tokens,
                    next_scan_from: first_unchecked,
                });
            }
        }
    }

    // Subcase 3c: structural cut at the last verified added token.
    if struct_cut > min_cut {
        let tokens = edge_index(&entry.edges, struct_cut)?;
        return Some(PlainCut {
            cut: struct_cut,
            seg_start: struct_cut,
            prefix_ranges_len: verified_ranges,
            prefix_tokens: tokens,
            next_scan_from: struct_cut,
        });
    }

    None
}

/// Choose `(supersede_cut, tail_start)` for a plain prompt.
///
/// When a chat prompt ends right at a trailing generation marker (e.g.
/// `<|im_start|>assistant\n<think>\n`, `<|assistant|><think>`, or
/// `<|turn>model\n<|thought>\n`), stepping back one added token ensures that
/// turn `T+1` supersedes turn `T` regardless of whether thinking is kept or
/// dropped on past turns.
fn plain_supersede_window(text: &str, ranges: &[Range<usize>]) -> (usize, usize) {
    let body_end =
        if ranges.len() >= 2 && ranges[ranges.len() - 1].end.saturating_add(4) >= text.len() {
            ranges[ranges.len() - 2].end
        } else if let Some(last) = ranges.last() {
            last.end
        } else {
            text.len()
        };
    let tail_start = match ranges.iter().rev().find(|r| r.end <= body_end) {
        Some(r) if r.end == body_end => body_end,
        Some(r) => r.end,
        None => 0,
    };
    (body_end, tail_start)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ember_core::chat::{Message, RenderOptions, ToolCallMessage};
    use ember_core::chat_jinja::JinjaChatTemplate;
    use serde_json::json;

    fn byte_bpe_tokenizer(added: &[(&str, u32)]) -> Tokenizer {
        let mut vocab = serde_json::Map::new();
        for b in 0u8..=127 {
            let s = if b == b' ' {
                "\u{0120}".to_string()
            } else if b == b'\n' {
                "\u{010A}".to_string()
            } else if b == b'\r' {
                "\u{010D}".to_string()
            } else if b == b'\t' {
                "\u{0109}".to_string()
            } else if b < 0x20 || b == 0x7f {
                char::from_u32(256 + u32::from(b)).unwrap().to_string()
            } else {
                (b as char).to_string()
            };
            vocab.insert(s, serde_json::json!(u32::from(b)));
        }
        // Add a few multi-byte tokens and merges to exercise BPE + lookahead splits.
        vocab.insert("\u{0120}\u{0120}".into(), serde_json::json!(128));
        vocab.insert("\u{0120}\u{0120}\u{010A}".into(), serde_json::json!(129));
        let added_json: Vec<serde_json::Value> = added
            .iter()
            .map(|(content, id)| {
                serde_json::json!({
                    "id": id,
                    "content": content,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                })
            })
            .collect();
        let doc = serde_json::json!({
            "version": "1.0",
            "added_tokens": added_json,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            },
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": ["\u{0120} \u{0120}", "\u{0120}\u{0120} \u{010A}"]
            }
        });
        Tokenizer::from_json(&serde_json::to_vec(&doc).unwrap()).unwrap()
    }

    #[test]
    fn plain_cache_matches_encode_on_qwen38_and_glm53_multiturn_and_reuses_chains() {
        let tok = crate::recipe_conformance::tokenizer();
        let qwen = JinjaChatTemplate::compile(include_str!(
            "../../../ember-core/tests/chat_templates/qwen38.jinja"
        ))
        .unwrap();
        let glm = JinjaChatTemplate::compile(include_str!(
            "../../../ember-core/tests/chat_templates/glm53.jinja"
        ))
        .unwrap();
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a workspace file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"]
                }
            }
        })];
        let opts = RenderOptions::default();

        for (label, tpl) in [("qwen38", &qwen), ("glm53", &glm)] {
            let cache = Mutex::new(PromptTokenCache::for_world(4));
            let mut msgs = vec![
                Message::system("You are a Rust systems engineer."),
                Message::user("Inspect the runtime."),
            ];
            let domain = [0x42u8; 32];
            for turn in 0..8usize {
                let rendered = tpl.render(&msgs, Some(&tools), &opts).unwrap();
                let expected = tok.encode(&rendered).unwrap();
                let got =
                    PromptTokenCache::encode_plain_shared(&cache, &tok, rendered.clone()).unwrap();
                assert_eq!(*got, expected, "{label} turn {turn} first rank");

                // Sibling TP rank exact hit must reuse without encoding any tokens.
                let before = cache.lock().unwrap().stats();
                let sibling =
                    PromptTokenCache::encode_plain_shared(&cache, &tok, rendered).unwrap();
                let after = cache.lock().unwrap().stats();
                assert_eq!(*sibling, expected, "{label} turn {turn} sibling rank");
                assert!(Arc::ptr_eq(&got, &sibling), "{label} turn {turn} Arc reuse");
                assert_eq!(after.encoded_tokens, before.encoded_tokens);
                assert_eq!(after.hits, before.hits + 1);

                // BlockChain seed inheritance works on plain entries too.
                let chain = cache.lock().unwrap().chain_for(&got, 16, domain);
                let fresh = crate::session_cache::BlockChain::new(16, domain, &expected);
                assert_eq!(chain.hashes(), fresh.hashes(), "{label} turn {turn} chain");
                if turn >= 2 {
                    assert!(
                        chain.hashed_blocks() < fresh.blocks(),
                        "{label} turn {turn} expected incremental chain hashing"
                    );
                }

                let mut asst = Message::assistant(format!("Checking file {turn}."));
                asst.reasoning = Some(format!("Turn {turn} analysis of module {turn}."));
                asst.tool_calls = vec![ToolCallMessage {
                    id: Some(format!("call_{turn}")),
                    name: "read_file".into(),
                    arguments: json!({"path": format!("src/mod_{turn}.rs")}),
                }];
                msgs.push(asst);
                let mut tr =
                    Message::user(format!("contents of src/mod_{turn}.rs\nfn f_{turn}() {{}}"));
                tr.role = "tool".into();
                tr.tool_call_id = Some(format!("call_{turn}"));
                msgs.push(tr);
            }
            let stats = cache.lock().unwrap().stats();
            assert!(
                stats.reused_tokens > stats.encoded_tokens,
                "{label} stats={stats:?}"
            );
            // Single session supersedes its own turns rather than filling the ring.
            assert_eq!(cache.lock().unwrap().len(), 1, "{label} turn superseding");
        }
    }

    #[test]
    fn plain_cache_handles_prefix_sharing_added_tokens_and_lookahead_splits() {
        let tok_added = byte_bpe_tokenizer(&[
            ("<|end|>", 200),
            ("<|end|>X", 201),
            ("<|im_start|>", 202),
            ("<think>", 203),
        ]);
        let mut cache = PromptTokenCache::new();
        for text in [
            "hello <|end|>Y",
            "hello <|end|>X",
            "hello <|end|>X more text <|im_start|>assistant\n<think>\n",
            "hello <|end|>X more text <|im_start|>assistant\n<think>\nanswer",
            "hello <|end|>",
            "hello",
            "hello<|end|>",
            "hello<|end|>X",
            "<|end|>",
            "<|end|>X",
            "  \n",
            "  \nx",
            "   ",
            "   x",
        ] {
            let expected = tok_added.encode(text).unwrap();
            let got = cache.encode_plain(&tok_added, text.to_string()).unwrap();
            assert_eq!(*got, expected, "added-token text={text:?}");
        }

        // Zero-added-token tokenizer: must cut safely at piece boundaries and
        // never be fooled by `\s+(?!\S)` lookahead splitting `"  \n"` vs `"  \nx"`.
        let tok_plain = byte_bpe_tokenizer(&[]);
        let mut plain_cache = PromptTokenCache::new();
        for text in [
            "  \n",
            "  \nx",
            "hello world   \n",
            "hello world   \nx",
            "hello world foo",
            "hello world foobar",
            "hello world foo bar baz",
        ] {
            let expected = tok_plain.encode(text).unwrap();
            let got = plain_cache
                .encode_plain(&tok_plain, text.to_string())
                .unwrap();
            assert_eq!(*got, expected, "zero-added text={text:?}");
        }
        assert!(plain_cache.stats().reused_tokens > 0);
    }

    #[test]
    fn plain_cache_fleet_superseding_preserves_all_active_sessions() {
        let tok =
            byte_bpe_tokenizer(&[("<|im_start|>", 200), ("<|im_end|>", 201), ("<think>", 202)]);
        let mut cache = PromptTokenCache::with_limits(16, 4 * 1024 * 1024);
        let shared = "<|im_start|>system\nYou are a helpful coding assistant.<|im_end|>\n";
        let mut sessions: Vec<String> = (0..8)
            .map(|s| format!("{shared}<|im_start|>user\nTask {s}<|im_end|>\n<|im_start|>assistant\n<think>\n"))
            .collect();
        for turn in 0..4 {
            for (s, prompt) in sessions.iter_mut().enumerate() {
                let expected = tok.encode(prompt).unwrap();
                let got = cache.encode_plain(&tok, prompt.clone()).unwrap();
                assert_eq!(*got, expected, "session {s} turn {turn}");
                prompt.push_str(&format!(
                    "step {turn} for s{s}<|im_end|>\n<|im_start|>user\nnext {turn}<|im_end|>\n<|im_start|>assistant\n<think>\n"
                ));
            }
        }
        // 8 sessions across 4 turns = 32 prompts, superseded into exactly 8 slots.
        assert_eq!(cache.len(), 8);
    }

    #[test]
    fn plain_cache_matches_encode_on_gemma4_and_isolates_from_explicit_range_entries() {
        let tok = byte_bpe_tokenizer(&[
            ("<|turn>", 200),
            ("<turn|>", 201),
            ("<|thought>", 202),
            ("<thought|>", 203),
            ("<|DSML|>", 204),
        ]);
        let gemma4 = JinjaChatTemplate::compile(include_str!(
            "../../../../fixtures/chat-templates/gemma4-canonical-12b-26b.jinja"
        ))
        .unwrap();
        let opts = RenderOptions::default();
        let mut cache = PromptTokenCache::new();
        let mut msgs = vec![Message::user("Explain zero-copy framing in Rust.")];
        for turn in 0..4usize {
            let rendered = gemma4.render(&msgs, None, &opts).unwrap();
            let expected = tok.encode(&rendered).unwrap();
            let got = cache.encode_plain(&tok, rendered).unwrap();
            assert_eq!(*got, expected, "gemma4 turn {turn}");
            msgs.push(Message::assistant(format!(
                "Answer {turn}: borrow slices directly."
            )));
            msgs.push(Message::user(format!(
                "Follow-up {turn}: what about lifetimes?"
            )));
        }

        // Mixed explicit-range entry (literal `<|DSML|>` in user text NOT in special_ranges)
        // and plain entry (same text where `<|DSML|>` IS an added token) must never cross-alias.
        let text = "user said <|DSML|> literally".to_string();
        let (explicit_ids, _) = cache
            .encode(&tok, text.clone(), vec![], text.len())
            .unwrap();
        let plain_ids = cache.encode_plain(&tok, text.clone()).unwrap();
        assert_eq!(*explicit_ids, tok.encode_prompt(&text, &[]).unwrap());
        assert_eq!(*plain_ids, tok.encode(&text).unwrap());
        assert_ne!(*explicit_ids, *plain_ids);
        // Repeat in reverse order: explicit lookup must still not hit the plain entry.
        let (explicit_ids2, _) = cache
            .encode(&tok, text.clone(), vec![], text.len())
            .unwrap();
        assert_eq!(*explicit_ids2, *explicit_ids);
    }

    #[test]
    fn plain_cache_falls_back_cleanly_when_tokenizer_has_empty_added_token() {
        let tok = byte_bpe_tokenizer(&[("", 200), ("<|end|>", 201)]);
        assert!(!tok.supports_plain_prefix_cache());
        let mut cache = PromptTokenCache::new();
        let expected = tok.encode("").unwrap();
        let got = cache.encode_plain(&tok, String::new()).unwrap();
        assert_eq!(*got, expected);
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn plain_hint_and_64_peer_edge_prefilter_match_cold_encode() {
        let tok = byte_bpe_tokenizer(&[("<|im_start|>", 200), ("<|im_end|>", 201)]);
        let shared_preamble = "System instructions and tool schema block ".repeat(40);
        let make_prompt = |sid: usize, turn: usize| -> String {
            let mut s = format!("{shared_preamble} session={sid:03} ");
            for t in 0..=turn {
                s.push_str(&format!("turn_{t}: edit file mod_{t}.rs line={} ", t * 7));
            }
            s.push_str("<|im_start|>assistant\n");
            s
        };

        let cache = Mutex::new(PromptTokenCache::new());
        let p0_t0 = make_prompt(0, 5);
        let (ids0, max0) = PromptTokenCache::encode_plain_shared_with_hint(
            &cache,
            &tok,
            Cow::Owned(p0_t0.clone()),
            None,
        )
        .unwrap();
        assert_eq!(ids0.as_ref(), &tok.encode(&p0_t0).unwrap());
        assert_eq!(max0, Some(ids0.iter().copied().max().unwrap_or(0)));

        // Populate 63 unrelated peers sharing the same preamble so session 0 is at the back.
        for sid in 1..64 {
            let p = make_prompt(sid, 5);
            let (ids, _) = PromptTokenCache::encode_plain_shared_with_hint(
                &cache,
                &tok,
                Cow::Owned(p.clone()),
                None,
            )
            .unwrap();
            assert_eq!(ids.as_ref(), &tok.encode(&p).unwrap());
        }

        // Borrowed exact hit returns the cached Arc with zero copy.
        let (exact_ids, exact_max) = PromptTokenCache::encode_plain_shared_with_hint(
            &cache,
            &tok,
            Cow::Borrowed(&p0_t0),
            None,
        )
        .unwrap();
        assert!(Arc::ptr_eq(&exact_ids, &ids0));
        assert_eq!(exact_max, max0);

        // Hinted continuation of session 0 matches full Tokenizer::encode bit-for-bit.
        let p0_t1 = make_prompt(0, 6);
        let (ids1, max1) = PromptTokenCache::encode_plain_shared_with_hint(
            &cache,
            &tok,
            Cow::Owned(p0_t1.clone()),
            Some(&ids0),
        )
        .unwrap();
        let cold1 = tok.encode(&p0_t1).unwrap();
        assert_eq!(ids1.as_ref(), &cold1);
        assert_eq!(max1, Some(cold1.iter().copied().max().unwrap_or(0)));

        // Stale / unrelated hint fails closed cleanly to normal lookup.
        let wrong_hint = Arc::new(vec![999u32]);
        let p0_t2 = make_prompt(0, 7);
        let (ids2, max2) = PromptTokenCache::encode_plain_shared_with_hint(
            &cache,
            &tok,
            Cow::Owned(p0_t2.clone()),
            Some(&wrong_hint),
        )
        .unwrap();
        let cold2 = tok.encode(&p0_t2).unwrap();
        assert_eq!(ids2.as_ref(), &cold2);
        assert_eq!(max2, Some(cold2.iter().copied().max().unwrap_or(0)));

        // Unhinted new session sharing only the preamble exercises the `min_cut`
        // edge pre-check across all 64 peers.
        let p_new = make_prompt(99, 2);
        let (ids_new, _) = PromptTokenCache::encode_plain_shared_with_hint(
            &cache,
            &tok,
            Cow::Owned(p_new.clone()),
            None,
        )
        .unwrap();
        assert_eq!(ids_new.as_ref(), &tok.encode(&p_new).unwrap());

        // Distinct caches receive distinct monotonic IDs.
        let id_a = cache.lock().unwrap().id();
        let id_b = PromptTokenCache::new().id();
        assert_ne!(id_a, id_b);
    }

    #[test]
    fn plain_provenance_ptr_eq_shared_arc_and_fail_closed_fallback_parity() {
        let tok = crate::recipe_conformance::tokenizer();
        let qwen = JinjaChatTemplate::compile(include_str!(
            "../../../ember-core/tests/chat_templates/qwen38.jinja"
        ))
        .unwrap();
        let opts = RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(false),
            ..RenderOptions::default()
        };
        let cache = Mutex::new(PromptTokenCache::for_world(4));
        let domain = [0x5Au8; 32];

        // Turn 1: store shared Arc<String> and verify Entry.text shares the exact Arc.
        let msgs1 = vec![
            Message::system("You are a Rust systems engineer."),
            Message::user("Review src/main.rs."),
        ];
        let out1 = qwen
            .render_with_raw_args_shared(&msgs1, Some(vec![vec![], vec![]]), None, &opts)
            .unwrap();
        let (ids1, max1) = PromptTokenCache::encode_plain_shared_arc(
            &cache,
            &tok,
            Arc::clone(&out1.rendered),
            PlainProvenance::default(),
        )
        .unwrap();
        let expected1 = tok.encode(&out1.rendered).unwrap();
        assert_eq!(*ids1, expected1);
        assert_eq!(max1, Some(expected1.iter().copied().max().unwrap_or(0)));
        assert!(Arc::ptr_eq(
            cache.lock().unwrap().entries[0]
                .text
                .as_single_arc()
                .expect("single-chunk plain entry"),
            &out1.rendered
        ));
        let h1 = out1.handle.expect("turn 1 cached");
        let cid = cache.lock().unwrap().id();
        h1.attach_tokenized(cid, Arc::clone(&ids1), max1.unwrap());
        let _ = cache.lock().unwrap().chain_for(&ids1, 16, domain);

        // Turn 2: proven_prefix + parent_ids hits Phase -1 Arc::ptr_eq fast path.
        let hit2 = match h1.resolve_prematched(true, None, &opts, cid) {
            ember_core::chat_jinja::JinjaRawLookup::Prefix(hit) => hit,
            _ => panic!("expected Prefix hit on turn 2"),
        };
        let suffix2 = vec![
            Message::assistant("Reading src/main.rs."),
            Message::user("Now check crates/ember-core."),
        ];
        let out2 = qwen
            .render_with_raw_prefix_shared(&hit2, &suffix2, vec![vec![], vec![]], None, &opts)
            .unwrap();
        let (parent_arc2, proven2) = out2.proven_prefix.as_ref().expect("turn 2 proven_prefix");
        assert!(Arc::ptr_eq(parent_arc2, &out1.rendered));
        let (ids2, max2) = PromptTokenCache::encode_plain_shared_arc(
            &cache,
            &tok,
            Arc::clone(&out2.rendered),
            PlainProvenance {
                parent_ids: hit2.parent_ids_hint(),
                proven_prefix: Some((parent_arc2, *proven2)),
            },
        )
        .unwrap();
        let expected2 = tok.encode(&out2.rendered).unwrap();
        assert_eq!(*ids2, expected2);
        assert_eq!(max2, Some(expected2.iter().copied().max().unwrap_or(0)));
        assert!(Arc::ptr_eq(
            cache.lock().unwrap().entries[0]
                .text
                .as_single_arc()
                .expect("single-chunk plain entry"),
            &out2.rendered
        ));
        let chain2 = cache.lock().unwrap().chain_for(&ids2, 16, domain);
        assert_eq!(
            chain2.hashes(),
            crate::session_cache::BlockChain::new(16, domain, &expected2).hashes()
        );

        // Turn 3: parent_ids = None with proven_prefix = Some (exercises non-raw path!).
        let mut msgs3 = msgs1.clone();
        msgs3.extend(suffix2);
        msgs3.push(Message::assistant("Checked ember-core."));
        msgs3.push(Message::user("Run clippy."));
        let out3 = qwen
            .render_with_raw_args_shared(&msgs3, None, None, &opts)
            .unwrap();
        let (parent_arc3, proven3) = out3.proven_prefix.as_ref().expect("turn 3 proven_prefix");
        assert!(Arc::ptr_eq(parent_arc3, &out2.rendered));
        let (ids3, max3) = PromptTokenCache::encode_plain_shared_arc(
            &cache,
            &tok,
            Arc::clone(&out3.rendered),
            PlainProvenance {
                parent_ids: None,
                proven_prefix: Some((parent_arc3, *proven3)),
            },
        )
        .unwrap();
        let expected3 = tok.encode(&out3.rendered).unwrap();
        assert_eq!(*ids3, expected3);
        assert_eq!(max3, Some(expected3.iter().copied().max().unwrap_or(0)));

        // Fail-closed fallback cases: distinct Arc (ptr_eq false), zero proven_bytes,
        // out-of-bounds proven_bytes, and stale parent_ids must all match cold encode.
        let mut msgs4 = msgs3.clone();
        msgs4.push(Message::assistant("Clippy clean."));
        msgs4.push(Message::user("Open PR."));
        let out4 = qwen
            .render_with_raw_args_shared(&msgs4, None, None, &opts)
            .unwrap();
        let expected4 = tok.encode(&out4.rendered).unwrap();
        let fake_parent = Arc::new((*out3.rendered).clone());
        let stale_ids = Arc::new(vec![1u32, 2, 3]);
        for prov in [
            PlainProvenance {
                parent_ids: Some(&ids3),
                proven_prefix: Some((&fake_parent, 16)),
            },
            PlainProvenance {
                parent_ids: Some(&ids3),
                proven_prefix: Some((&out3.rendered, 0)),
            },
            PlainProvenance {
                parent_ids: Some(&ids3),
                proven_prefix: Some((&out3.rendered, usize::MAX)),
            },
            PlainProvenance {
                parent_ids: Some(&stale_ids),
                proven_prefix: Some((&fake_parent, 64)),
            },
        ] {
            let fresh_cache = Mutex::new(PromptTokenCache::for_world(4));
            let _ = PromptTokenCache::encode_plain_shared_arc(
                &fresh_cache,
                &tok,
                Arc::clone(&out3.rendered),
                PlainProvenance::default(),
            )
            .unwrap();
            let (got4, _) = PromptTokenCache::encode_plain_shared_arc(
                &fresh_cache,
                &tok,
                Arc::clone(&out4.rendered),
                prov,
            )
            .unwrap();
            assert_eq!(*got4, expected4);
        }
    }
}
