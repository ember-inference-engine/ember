//! Provenance-linked direct continuation and incremental `max_id` helpers for
//! [`super::PromptTokenCache`].
//!
//! When a DSML render continuation builds `rendered` directly from a cached
//! [`ember_core::dsml::RenderedPrefix`] whose parent turn is already resident
//! in `PromptTokenCache.entries`, `prepare_from_hint` locates that exact parent
//! in O(1) via `Arc::ptr_eq`, validates only the appended suffix ranges, scans
//! only the short generation-header overlap past `prefix_bytes`, and merges
//! compact structural edges with one slice copy instead of re-verifying the
//! full historical prompt through `best_cut`.

use std::ops::Range;
use std::sync::{Arc, Mutex, Weak};

use ember_core::Tokenizer;

use super::chunked::{ChunkedRanges, ChunkedText};
#[cfg(test)]
use super::Tokenized;
use super::{
    append_structural, compact_edge_index, edge_index, push_offset, tail_edge_window, ChainSeed,
    ChainSeeds, Cut, Entry, PrefixHit, PromptTokenCache, SharedRenderedPrefix, TokenizedMeta,
};

/// Provenance link from a DSML [`super::RenderHit`] to either the resident
/// token-cache entry produced from its parent turn's render or a shared
/// pre-tokenized leading-system preamble. Uses a [`Weak`] reference for turn
/// parents so holding a hint never keeps the superseded parent `ids` refcount
/// above 1 when [`PromptTokenCache::publish`] reuses that buffer in place via
/// `Arc::try_unwrap`.
#[derive(Clone)]
pub(crate) enum ContinuationHint {
    Parent {
        parent_ids: Weak<Vec<u32>>,
        prefix_bytes: usize,
        prefix_ranges: usize,
    },
    SharedSystem(Arc<super::shared_system::SharedSystemTokens>),
}

/// Minimum reused prefix token count (`32,768 * 4 B = 128 KiB`, glibc's
/// default `M_MMAP_THRESHOLD`) at which multi-rank workers defer `ids`/`edges`
/// assembly into `publish_continued` so `Arc::try_unwrap` + `reserve_exact`
/// triggers sub-microsecond `mremap` instead of multi-hundred-kilobyte copies
/// and OS minor page faults. Smaller prefixes on multi-rank worlds stay in
/// unlocked `tokenize` so concurrent workers never serialize heap copies under
/// the shared `PromptTokenCache` mutex.
pub(super) const IN_PLACE_MIN_TOKENS: usize = 32_768;

/// Result of [`PromptTokenCache::tokenize`] before [`PromptTokenCache::publish`]
/// materializes the resident [`Entry`]. Keeping large continuations as
/// suffix-only slices lets `publish` reuse the superseded parent's `ids` and
/// `edges` allocations in place via `Arc::try_unwrap` when uniquely owned.
pub(super) enum EncodedPrompt {
    Cold(TokenizedMeta<Entry>),
    Ready(TokenizedMeta<Entry>),
    Continued(ContinuedEncode),
}

pub(super) struct ContinuedEncode {
    pub(super) text: ChunkedText,
    pub(super) ranges: ChunkedRanges,
    pub(super) suffix_ids: Vec<u32>,
    pub(super) suffix_edges: Vec<(usize, usize)>,
    pub(super) suffix_structural: Option<Vec<usize>>,
    pub(super) tokens_at: usize,
    pub(super) leading_at: Option<usize>,
    pub(super) supersede_cut: usize,
    pub(super) tail_start: usize,
}

/// Metadata attached to a [`PrefixHit`] produced by [`PromptTokenCache::prepare_from_hint`]
/// so [`PromptTokenCache::tokenize`] and [`PromptTokenCache::publish`] can merge
/// compact edges in O(suffix_ranges) without rebuilding the full prompt's
/// structural edge vector.
pub(super) struct DirectHitInfo {
    pub(super) prefix_bytes: usize,
    pub(super) prefix_ranges: usize,
    pub(super) parent_tail_start: usize,
    pub(super) merged_user_tail: bool,
}

#[inline]
fn suffix_is_structural(
    byte: usize,
    prefix_bytes: usize,
    text_len: usize,
    suffix_ranges: &[Range<usize>],
) -> bool {
    if byte == prefix_bytes || byte == text_len {
        return true;
    }
    suffix_ranges
        .iter()
        .any(|r| r.start == byte || r.end == byte)
}

/// Compute `(max_id, supersede_tokens, supersede_max_id)` incrementally for a
/// continuation entry in O(suffix_len), scanning only newly appended tokens
/// when `prefix_tokens >= parent_supersede_tokens`.
#[inline]
pub(super) fn incremental_max_id(
    parent_ids: &[u32],
    parent_supersede_tokens: usize,
    parent_supersede_max_id: u32,
    prefix_tokens: usize,
    suffix_ids: &[u32],
    full_ids: &[u32],
    new_supersede_tokens: usize,
) -> (u32, u32) {
    let prefix_max = if prefix_tokens >= parent_supersede_tokens
        && parent_supersede_tokens <= parent_ids.len()
    {
        let tail_max = parent_ids[parent_supersede_tokens..prefix_tokens]
            .iter()
            .copied()
            .max()
            .unwrap_or(0);
        parent_supersede_max_id.max(tail_max)
    } else {
        parent_ids[..prefix_tokens]
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
    };
    let (new_supersede_max, new_max) = if new_supersede_tokens >= prefix_tokens {
        let split = (new_supersede_tokens - prefix_tokens).min(suffix_ids.len());
        let sup_suffix_max = suffix_ids[..split].iter().copied().max().unwrap_or(0);
        let sup_max = prefix_max.max(sup_suffix_max);
        let tail_suffix_max = suffix_ids[split..].iter().copied().max().unwrap_or(0);
        (sup_max, sup_max.max(tail_suffix_max))
    } else {
        let sup_max = full_ids[..new_supersede_tokens.min(full_ids.len())]
            .iter()
            .copied()
            .max()
            .unwrap_or(0);
        let suf_max = suffix_ids.iter().copied().max().unwrap_or(0);
        (sup_max, prefix_max.max(suf_max))
    };
    debug_assert_eq!(new_max, full_ids.iter().copied().max().unwrap_or(0));
    debug_assert_eq!(
        new_supersede_max,
        full_ids[..new_supersede_tokens.min(full_ids.len())]
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
    );
    (new_max, new_supersede_max)
}

/// Build the sorted structural boundary offsets covering the appended suffix
/// (`prefix_bytes..=text_len`).
pub(super) fn build_suffix_structural(
    prefix_bytes: usize,
    text_len: usize,
    suffix_ranges: &[Range<usize>],
) -> Vec<usize> {
    let mut out = Vec::with_capacity(suffix_ranges.len().saturating_mul(2) + 2);
    out.push(prefix_bytes);
    for range in suffix_ranges {
        push_offset(&mut out, range.start);
        push_offset(&mut out, range.end);
    }
    push_offset(&mut out, text_len);
    out
}

/// Exact output length of [`merge_direct_edges`] / [`merge_direct_edges_in_place`],
/// computed in O(suffix_edges) before mutating or copying the parent vector.
pub(super) fn merged_direct_edges_len(
    parent_edges: &[(usize, usize)],
    suffix_edges: &[(usize, usize)],
    suffix_structural: &[usize],
    direct: &DirectHitInfo,
    cut: usize,
    tail_start: usize,
    supersede_cut: usize,
) -> usize {
    let before_cut = parent_edges.partition_point(|&(byte, _)| byte < cut);
    let mut len = if direct.merged_user_tail {
        before_cut
    } else {
        let parent_prefix = &parent_edges[..before_cut];
        let pure_end = parent_prefix.partition_point(|&(byte, _)| byte < direct.parent_tail_start);
        let kept_tail = parent_prefix[pure_end..]
            .iter()
            .filter(|&&(byte, _)| {
                byte == direct.parent_tail_start
                    || (byte >= direct.prefix_bytes
                        && suffix_structural.binary_search(&byte).is_ok())
            })
            .count();
        pure_end + kept_tail
    };
    for &(byte, _) in suffix_edges {
        if (byte >= tail_start && byte <= supersede_cut)
            || suffix_structural.binary_search(&byte).is_ok()
        {
            len += 1;
        }
    }
    len
}

/// Merge parent compact edges with suffix edges in O(pure_structural) copy +
/// O(suffix_edges) filtering when `prepare_from_hint` proved exact provenance.
#[allow(clippy::too_many_arguments)]
pub(super) fn merge_direct_edges(
    parent_edges: &[(usize, usize)],
    suffix_edges: &[(usize, usize)],
    suffix_structural: &[usize],
    direct: &DirectHitInfo,
    cut: usize,
    prefix_tokens: usize,
    tail_start: usize,
    supersede_cut: usize,
) -> Vec<(usize, usize)> {
    let before_cut = parent_edges.partition_point(|&(byte, _)| byte < cut);
    let parent_prefix = &parent_edges[..before_cut];
    let mut edges = Vec::with_capacity(merged_direct_edges_len(
        parent_edges,
        suffix_edges,
        suffix_structural,
        direct,
        cut,
        tail_start,
        supersede_cut,
    ));
    if direct.merged_user_tail {
        edges.extend_from_slice(parent_prefix);
    } else {
        // Every edge strictly before `parent_tail_start` is already a pure
        // structural edge and strictly below `tail_start` (`parent_tail_start <=
        // prefix_bytes <= tail_start`). Copy them directly in one slice extend.
        let pure_end = parent_prefix.partition_point(|&(byte, _)| byte < direct.parent_tail_start);
        edges.extend_from_slice(&parent_prefix[..pure_end]);
        for &(byte, tokens) in &parent_prefix[pure_end..] {
            if byte == direct.parent_tail_start
                || (byte >= direct.prefix_bytes && suffix_structural.binary_search(&byte).is_ok())
            {
                edges.push((byte, tokens));
            }
        }
    }
    for &(byte, tokens) in suffix_edges {
        if (byte >= tail_start && byte <= supersede_cut)
            || suffix_structural.binary_search(&byte).is_ok()
        {
            edges.push((byte, prefix_tokens + tokens));
        }
    }
    edges
}

/// Zero-copy in-place variant of [`merge_direct_edges`] when superseding a
/// uniquely owned parent `Entry.edges` allocation (`Arc::try_unwrap`).
#[allow(clippy::too_many_arguments)]
pub(super) fn merge_direct_edges_in_place(
    edges: &mut Vec<(usize, usize)>,
    suffix_edges: &[(usize, usize)],
    suffix_structural: &[usize],
    direct: &DirectHitInfo,
    cut: usize,
    prefix_tokens: usize,
    tail_start: usize,
    supersede_cut: usize,
) {
    let before_cut = edges.partition_point(|&(byte, _)| byte < cut);
    if direct.merged_user_tail {
        edges.truncate(before_cut);
    } else {
        let pure_end =
            edges[..before_cut].partition_point(|&(byte, _)| byte < direct.parent_tail_start);
        let mut write = pure_end;
        for read in pure_end..before_cut {
            let (byte, tokens) = edges[read];
            if byte == direct.parent_tail_start
                || (byte >= direct.prefix_bytes && suffix_structural.binary_search(&byte).is_ok())
            {
                edges[write] = (byte, tokens);
                write += 1;
            }
        }
        edges.truncate(write);
    }
    let extra = suffix_edges
        .iter()
        .filter(|&&(byte, _)| {
            (byte >= tail_start && byte <= supersede_cut)
                || suffix_structural.binary_search(&byte).is_ok()
        })
        .count();
    edges.reserve_exact(extra);
    for &(byte, tokens) in suffix_edges {
        if (byte >= tail_start && byte <= supersede_cut)
            || suffix_structural.binary_search(&byte).is_ok()
        {
            edges.push((byte, prefix_tokens + tokens));
        }
    }
    if edges.capacity() > edges.len().saturating_mul(2).max(256) {
        edges.shrink_to_fit();
    }
}

/// Fallback compact edge merge for non-direct (`best_cut`) prefix hits.
pub(super) fn merge_non_direct_edges(
    parent_edges: &[(usize, usize)],
    suffix_edges: &[(usize, usize)],
    structural: &[usize],
    cut: usize,
    prefix_tokens: usize,
    tail_start: usize,
    supersede_cut: usize,
) -> Vec<(usize, usize)> {
    let before_cut = parent_edges.partition_point(|&(byte, _)| byte < cut);
    let parts = [
        (&parent_edges[..before_cut], 0),
        (suffix_edges, prefix_tokens),
    ]
    .map(|(all, base)| {
        let (head, rest) = all.split_at(all.partition_point(|e| e.0 < tail_start));
        let (tail, end) = rest.split_at(rest.partition_point(|e| e.0 <= supersede_cut));
        (head, tail, end, base)
    });
    let tail_edges: usize = parts.iter().map(|(_, tail, _, _)| tail.len()).sum();
    let mut edges = Vec::with_capacity(structural.len() + tail_edges);
    for (head, tail, end, base) in parts {
        append_structural(&mut edges, head, structural, base);
        edges.extend(tail.iter().map(|&(byte, tokens)| (byte, base + tokens)));
        append_structural(&mut edges, end, structural, base);
    }
    edges
}

impl PromptTokenCache {
    /// Ranks share one ring, but independent turns need not queue behind one
    /// another's suffix BPE. The single-rank path still takes just one lock.
    #[cfg(test)]
    pub(crate) fn encode_shared(
        cache: &Mutex<Self>,
        tokenizer: &Tokenizer,
        text: String,
        special_ranges: Vec<Range<usize>>,
        boundary: usize,
        leading_system: Option<usize>,
    ) -> ember_core::Result<Tokenized<Arc<Vec<u32>>>> {
        let (ids, at, leading, _) = Self::encode_shared_with_hint(
            cache,
            tokenizer,
            text,
            special_ranges,
            boundary,
            leading_system,
            None,
        )?;
        Ok((ids, at, leading))
    }

    /// Variant of [`Self::encode_shared`] accepting an optional provenance
    /// [`ContinuationHint`] from the render ring and returning the cached
    /// `max_id` over the returned token IDs.
    #[cfg(test)]
    pub(crate) fn encode_shared_with_hint(
        cache: &Mutex<Self>,
        tokenizer: &Tokenizer,
        text: String,
        special_ranges: Vec<Range<usize>>,
        boundary: usize,
        leading_system: Option<usize>,
        hint: Option<&ContinuationHint>,
    ) -> ember_core::Result<TokenizedMeta<Arc<Vec<u32>>>> {
        Self::encode_shared_arc_with_hint(
            cache,
            tokenizer,
            ChunkedText::from_string(text),
            ChunkedRanges::from_vec(special_ranges),
            boundary,
            leading_system,
            hint,
            None,
        )
    }

    /// Zero-copy chunked variant of [`Self::encode_shared_with_hint`] that
    /// reuses the rendered prompt's chunked `Arc` text and range buffers
    /// directly and attaches `ExactTokenized` onto `attach_render` under the
    /// same publish lock.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn encode_shared_arc_with_hint(
        cache: &Mutex<Self>,
        tokenizer: &Tokenizer,
        text: ChunkedText,
        special_ranges: ChunkedRanges,
        boundary: usize,
        leading_system: Option<usize>,
        hint: Option<&ContinuationHint>,
        attach_render: Option<(&Arc<SharedRenderedPrefix>, bool)>,
    ) -> ember_core::Result<TokenizedMeta<Arc<Vec<u32>>>> {
        let (ids, at, leading, _, max_id) = Self::encode_shared_arc_with_hint_and_context(
            cache,
            tokenizer,
            text,
            special_ranges,
            boundary,
            leading_system,
            None,
            hint,
            attach_render,
        )?;
        Ok((ids, at, leading, max_id))
    }

    /// Zero-copy chunked encoder that additionally resolves an optional
    /// `shared_context_end` byte boundary in O(log E) via the cached `Entry`'s
    /// verified edge table and writes `shared_context_tokens` into
    /// `attach_render` under the same publish lock (zero full-prompt token
    /// decode walk and zero second mutex acquisition).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_shared_arc_with_hint_and_context(
        cache: &Mutex<Self>,
        tokenizer: &Tokenizer,
        text: ChunkedText,
        special_ranges: ChunkedRanges,
        boundary: usize,
        leading_system: Option<usize>,
        shared_context_end: Option<usize>,
        hint: Option<&ContinuationHint>,
        attach_render: Option<(&Arc<SharedRenderedPrefix>, bool)>,
    ) -> ember_core::Result<(Arc<Vec<u32>>, usize, Option<usize>, Option<usize>, u32)> {
        let lock = || cache.lock().unwrap_or_else(|e| e.into_inner());
        let text_len = text.len();
        if let Some(ContinuationHint::SharedSystem(sys)) = hint {
            if let Some((entry, tokens_at, leading_at, max_id, suffix_len)) =
                Self::encode_from_shared_system_unlocked(
                    sys,
                    tokenizer,
                    &text,
                    &special_ranges,
                    boundary,
                    leading_system,
                )?
            {
                let shared_ctx_tokens = shared_context_end.and_then(|ctx| {
                    super::slru::token_count_at_byte_offset_with_edges(
                        tokenizer,
                        &entry.ids,
                        &entry.edges,
                        text_len,
                        ctx,
                    )
                });
                let mut guard = lock();
                let result = guard
                    .publish_shared_system(sys, entry, tokens_at, leading_at, max_id, suffix_len);
                guard.maybe_attach_render(attach_render, &result, shared_ctx_tokens);
                return Ok((result.0, result.1, result.2, shared_ctx_tokens, result.3));
            }
        }
        let mut guard = lock();
        if guard.chain_ranks == 1 || guard.entries.is_empty() {
            let result = guard.encode_with_leading_hint(
                tokenizer,
                text,
                special_ranges,
                boundary,
                leading_system,
                shared_context_end,
                hint,
                attach_render,
            )?;
            return Ok(result);
        }
        let hit = guard.prepare_with_hint(
            tokenizer,
            &text,
            &special_ranges,
            boundary,
            leading_system,
            hint,
        )?;
        if let Some(result) = guard.reuse_exact(
            hit.as_ref(),
            &text,
            &special_ranges,
            boundary,
            leading_system,
        ) {
            let shared_ctx_tokens = shared_context_end.and_then(|ctx| {
                guard.resolve_shared_context_tokens_locked(tokenizer, &result.0, text_len, ctx)
            });
            guard.maybe_attach_render(attach_render, &result, shared_ctx_tokens);
            return Ok((result.0, result.1, result.2, shared_ctx_tokens, result.3));
        }
        drop(guard);
        let defer_in_place = hit
            .as_ref()
            .is_some_and(|h| h.cut.winner.2 >= IN_PLACE_MIN_TOKENS);
        let encoded = Self::tokenize(
            hit.as_ref(),
            tokenizer,
            text,
            special_ranges,
            boundary,
            leading_system,
            defer_in_place,
        )?;
        let precomputed_ctx = shared_context_end.and_then(|ctx| match &encoded {
            EncodedPrompt::Cold((entry, _, _, _)) | EncodedPrompt::Ready((entry, _, _, _)) => {
                Some(super::slru::token_count_at_byte_offset_with_edges(
                    tokenizer,
                    &entry.ids,
                    &entry.edges,
                    text_len,
                    ctx,
                ))
            }
            EncodedPrompt::Continued(_) => None,
        });
        let mut guard = lock();
        let result = guard.publish(hit, encoded);
        let shared_ctx_tokens = match precomputed_ctx {
            Some(resolved) => resolved,
            None => shared_context_end.and_then(|ctx| {
                guard.resolve_shared_context_tokens_locked(tokenizer, &result.0, text_len, ctx)
            }),
        };
        guard.maybe_attach_render(attach_render, &result, shared_ctx_tokens);
        Ok((result.0, result.1, result.2, shared_ctx_tokens, result.3))
    }

    /// O(1) parent-hint fast path for [`Self::prepare`]: locates the parent
    /// turn's token entry via `Arc::ptr_eq`, validates only the appended suffix
    /// ranges, and resolves the exact cut (for both structural assistant turns
    /// and merged consecutive user turns) without scanning the historical
    /// prompt or peer ring. Falls back to `Ok(None)` (causing the caller to
    /// run full `best_cut`) whenever any precondition is not satisfied.
    pub(super) fn prepare_from_hint(
        &self,
        tokenizer: &Tokenizer,
        text: &ChunkedText,
        ranges: &ChunkedRanges,
        boundary: usize,
        leading_system: Option<usize>,
        hint: &ContinuationHint,
    ) -> ember_core::Result<Option<PrefixHit>> {
        let ContinuationHint::Parent {
            parent_ids,
            prefix_bytes,
            prefix_ranges,
        } = hint
        else {
            return Ok(None);
        };
        let Some(parent_ids) = parent_ids.upgrade() else {
            return Ok(None);
        };
        let Some(slot) = self.entry_slot_by_ids_ptr(&parent_ids) else {
            return Ok(None);
        };
        drop(parent_ids);
        let source = self.entries.slot(slot);
        let prefix_bytes = *prefix_bytes;
        let prefix_ranges = *prefix_ranges;
        if source.plain_added
            || prefix_bytes == 0
            || prefix_bytes >= text.len()
            || source.supersede_cut != prefix_bytes
            || source.text.len() < prefix_bytes
            || source.ranges.len() < prefix_ranges
            || ranges.len() <= prefix_ranges
        {
            return Ok(None);
        }
        let (_, new_tail_start) = tail_edge_window(text, ranges, boundary);
        let merged_user_tail =
            if new_tail_start >= prefix_bytes && source.tail_start <= prefix_bytes {
                false
            } else if new_tail_start == source.tail_start
                && new_tail_start < prefix_bytes
                && prefix_ranges > 0
            {
                true
            } else {
                return Ok(None);
            };
        // Lightweight O(1) structural integrity guard on the prefix seam.
        if source.supersede_tail_hash != text.tail_hash64(prefix_bytes) {
            return Ok(None);
        }
        if prefix_ranges > 0
            && source.ranges.get(prefix_ranges - 1) != ranges.get(prefix_ranges - 1)
        {
            return Ok(None);
        }
        // Validate ONLY the newly appended suffix ranges (typically 2-16).
        let suffix_ranges_cow = ranges.suffix_contiguous_from(prefix_ranges);
        let suffix_ranges = suffix_ranges_cow.as_ref();
        let mut cursor = prefix_bytes;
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

        let agree_before = source.ranges.agree_limit_from(prefix_ranges, ranges);
        let (cut_byte, prefix_tokens, upper) = if merged_user_tail {
            // Merged consecutive user turn: `source.text` opens `<｜Assistant｜>`
            // at `prefix_bytes`, while `text` continues plain user text (`"\n\n..."`).
            if text.byte_at(prefix_bytes) == source.text.byte_at(prefix_bytes) {
                return Ok(None);
            }
            let seg_end = suffix_ranges.first().map_or(text.len(), |r| r.start);
            if seg_end <= prefix_bytes {
                return Ok(None);
            }
            let seg = text.slice_to_cow(new_tail_start..seg_end);
            let limit = prefix_bytes - new_tail_start;
            let rel_cuts = tokenizer.prompt_cut_offsets_from(&seg, &[], 0, limit)?;
            let end = source
                .edges
                .partition_point(|&(byte, _)| byte <= prefix_bytes);
            let mut chosen: Option<(usize, usize)> = None;
            for &(byte, tokens) in source.edges[..end].iter().rev() {
                if byte < new_tail_start {
                    break;
                }
                if agree_before.is_some_and(|lim| byte >= lim) {
                    continue;
                }
                if rel_cuts.binary_search(&(byte - new_tail_start)).is_ok() {
                    chosen = Some((byte, tokens));
                    break;
                }
            }
            let Some((byte, tokens)) = chosen else {
                return Ok(None);
            };
            if byte <= self.peer_lcp_upper {
                return Ok(None);
            }
            (byte, tokens, prefix_bytes)
        } else {
            // Scan only the short post-`prefix_bytes` generation-header overlap
            // (e.g. `<｜Assistant｜><think>`) rather than the 140 KB–2.1 MB prefix.
            let upper = prefix_bytes + text.common_prefix_len_from(prefix_bytes, &source.text);
            let end = source.edges.partition_point(|&(byte, _)| byte <= upper);
            let mut chosen: Option<(usize, usize)> = None;
            for &(byte, tokens) in source.edges[..end].iter().rev() {
                if byte < prefix_bytes {
                    break;
                }
                if agree_before.is_some_and(|lim| byte >= lim) {
                    continue;
                }
                if !suffix_is_structural(byte, prefix_bytes, text.len(), suffix_ranges) {
                    continue;
                }
                if byte == text.len()
                    || (byte > self.peer_lcp_upper
                        && (byte == upper
                            || suffix_ranges
                                .get(suffix_ranges.partition_point(|r| r.end <= byte))
                                .is_some_and(|r| r.start == byte && upper < r.end)))
                {
                    chosen = Some((byte, tokens));
                    break;
                }
                return Ok(None);
            }
            let Some((byte, tokens)) = chosen else {
                return Ok(None);
            };
            (byte, tokens, upper)
        };
        let query = |at| {
            if at < cut_byte {
                compact_edge_index(tokenizer, &source.text, &source.ranges, &source.edges, at)
            } else {
                Ok(None)
            }
        };
        Ok(Some(PrefixHit {
            cut: Cut {
                winner: (slot, cut_byte, prefix_tokens),
                structural: Vec::new(),
                longest_lcp: upper,
            },
            ids: Arc::clone(&source.ids),
            edges: Arc::clone(&source.edges),
            boundary_at: query(boundary)?,
            leading_at: leading_system.map(query).transpose()?.flatten(),
            insertions: self.insertions,
            parent_supersede_tokens: source.supersede_tokens,
            parent_supersede_max_id: source.supersede_max_id,
            direct: Some(DirectHitInfo {
                prefix_bytes,
                prefix_ranges,
                parent_tail_start: source.tail_start,
                merged_user_tail,
            }),
        }))
    }

    /// Finalize a suffix-tokenized continuation under the cache lock, reusing
    /// the superseded parent entry's `ids` and `edges` buffers in place via
    /// `Arc::try_unwrap` whenever uniquely owned (eliminating multi-megabyte
    /// `Vec` allocations and minor page faults on continuing DSV41 turns).
    pub(super) fn publish_continued(
        &mut self,
        hit: PrefixHit,
        cont: ContinuedEncode,
    ) -> TokenizedMeta<Arc<Vec<u32>>> {
        let (winner_slot, cut, prefix_tokens) = hit.cut.winner;
        let total_ids_len = prefix_tokens + cont.suffix_ids.len();
        self.hits += 1;
        self.reused_tokens += prefix_tokens as u64;
        self.encoded_tokens += cont.suffix_ids.len() as u64;

        // A slot from before BPE may have been evicted and recycled. The held
        // Arc rules out allocator ABA, including for byte-identical retries.
        let parent = self
            .entries
            .get_slot(winner_slot)
            .is_some_and(|e| Arc::ptr_eq(&e.ids, &hit.ids))
            .then_some(winner_slot)
            .or_else(|| self.entry_slot_by_ids_ptr(&hit.ids));
        let mut supersede = None;
        let mut chains = ChainSeeds::default();
        if let Some(parent_slot) = parent {
            let source = self.entries.slot(parent_slot);
            supersede = (source.supersede_cut > 0
                && cut >= source.supersede_cut
                && cont.text.len() >= source.text.len())
            .then_some(parent_slot);
            let id_bytes = total_ids_len * std::mem::size_of::<u32>();
            let mut verified = prefix_tokens;
            for seed in source.chains.iter() {
                // All rank seeds describe this entry's IDs. Compare a
                // re-tokenized tail once, not once per matching rank.
                let covered = seed.covered;
                if supersede.is_some()
                    && covered > verified
                    && covered <= total_ids_len
                    && cont.suffix_ids[verified - prefix_tokens..covered - prefix_tokens]
                        == source.ids[verified..covered]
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
                        id_bytes,
                    );
                }
            }
        }

        let mut lower = cut;
        let mut upper = hit.cut.longest_lcp;
        if parent.is_none() {
            lower = self.entries.first().map_or(0, |peer| {
                cont.text
                    .common_prefix_len_from(0, &peer.text)
                    .min(self.shared_bytes)
            });
        }
        if parent.is_none() || cut <= self.peer_lcp_upper {
            let shared = lower.min(self.shared_bytes);
            for peer in self.recent_entries_since(hit.insertions) {
                upper = upper.max(shared + cont.text.common_prefix_len_from(shared, &peer.text));
            }
        }

        let non_direct_edges = if hit.direct.is_none() {
            Some(merge_non_direct_edges(
                &hit.edges,
                &cont.suffix_edges,
                &hit.cut.structural,
                cut,
                prefix_tokens,
                cont.tail_start,
                cont.supersede_cut,
            ))
        } else {
            None
        };
        let new_edges_len = match (
            hit.direct.as_ref(),
            cont.suffix_structural.as_deref(),
            non_direct_edges.as_ref(),
        ) {
            (Some(direct), Some(suf_struct), _) => merged_direct_edges_len(
                &hit.edges,
                &cont.suffix_edges,
                suf_struct,
                direct,
                cut,
                cont.tail_start,
                cont.supersede_cut,
            ),
            (_, _, Some(edges)) => edges.len(),
            _ => unreachable!("direct hit always builds suffix_structural"),
        };
        let total_bytes = cont.text.len()
            + total_ids_len * std::mem::size_of::<u32>()
            + cont.ranges.len() * std::mem::size_of::<Range<usize>>()
            + new_edges_len * std::mem::size_of::<(usize, usize)>();

        let PrefixHit {
            ids: hit_ids,
            edges: hit_edges,
            parent_supersede_tokens,
            parent_supersede_max_id,
            direct,
            ..
        } = hit;

        let (ids, edges, removed_parent) = if let (Some(parent_idx), true) = (
            supersede,
            total_bytes <= self.max_bytes && self.max_entries > 0,
        ) {
            let removed = self.remove_entry_at(parent_idx);
            drop(hit_ids);
            drop(hit_edges);
            let ids = match Arc::try_unwrap(removed.ids) {
                Ok(mut reused) => {
                    reused.truncate(prefix_tokens);
                    reused.reserve_exact(cont.suffix_ids.len());
                    reused.extend_from_slice(&cont.suffix_ids);
                    reused
                }
                Err(parent_ids) => {
                    let mut v = Vec::with_capacity(total_ids_len);
                    v.extend_from_slice(&parent_ids[..prefix_tokens]);
                    v.extend_from_slice(&cont.suffix_ids);
                    v
                }
            };
            let edges = if let Some(edges) = non_direct_edges {
                edges
            } else {
                let direct = direct.as_ref().expect("direct hit");
                let suf_struct = cont
                    .suffix_structural
                    .as_deref()
                    .expect("suffix structural");
                match Arc::try_unwrap(removed.edges) {
                    Ok(mut reused) => {
                        merge_direct_edges_in_place(
                            &mut reused,
                            &cont.suffix_edges,
                            suf_struct,
                            direct,
                            cut,
                            prefix_tokens,
                            cont.tail_start,
                            cont.supersede_cut,
                        );
                        reused
                    }
                    Err(parent_edges) => merge_direct_edges(
                        &parent_edges,
                        &cont.suffix_edges,
                        suf_struct,
                        direct,
                        cut,
                        prefix_tokens,
                        cont.tail_start,
                        cont.supersede_cut,
                    ),
                }
            };
            (ids, edges, true)
        } else {
            let mut ids = Vec::with_capacity(total_ids_len);
            ids.extend_from_slice(&hit_ids[..prefix_tokens]);
            ids.extend_from_slice(&cont.suffix_ids);
            let edges = match non_direct_edges {
                Some(edges) => edges,
                None => merge_direct_edges(
                    &hit_edges,
                    &cont.suffix_edges,
                    cont.suffix_structural
                        .as_deref()
                        .expect("suffix structural"),
                    direct.as_ref().expect("direct hit"),
                    cut,
                    prefix_tokens,
                    cont.tail_start,
                    cont.supersede_cut,
                ),
            };
            (ids, edges, false)
        };

        let new_supersede_tokens = if cont.supersede_cut == 0 {
            0
        } else {
            edge_index(&edges, cont.supersede_cut)
                .unwrap_or(0)
                .min(ids.len())
        };
        let (max_id, supersede_max_id) = incremental_max_id(
            &ids,
            parent_supersede_tokens,
            parent_supersede_max_id,
            prefix_tokens,
            &cont.suffix_ids,
            &ids,
            new_supersede_tokens,
        );
        let entry = Entry::new(
            cont.text,
            cont.ranges,
            ids,
            edges,
            cont.supersede_cut,
            cont.tail_start,
            max_id,
            new_supersede_tokens,
            supersede_max_id,
            chains,
        );
        debug_assert_eq!(entry.bytes, total_bytes);
        let ids = if removed_parent {
            self.store_inner(entry, true, Some((lower, upper)))
        } else {
            self.store(entry, supersede, Some((lower, upper)))
        };
        (ids, cont.tokens_at, cont.leading_at, max_id)
    }
}

/// Materialize a continuation [`Entry`] outside the cache lock when a
/// concurrent multi-rank worker's prefix is below [`IN_PLACE_MIN_TOKENS`].
pub(super) fn materialize_continued_entry(
    hit: &PrefixHit,
    cont: ContinuedEncode,
) -> TokenizedMeta<Entry> {
    let (_, cut, prefix_tokens) = hit.cut.winner;
    let total_ids_len = prefix_tokens + cont.suffix_ids.len();
    let mut ids = Vec::with_capacity(total_ids_len);
    ids.extend_from_slice(&hit.ids[..prefix_tokens]);
    ids.extend_from_slice(&cont.suffix_ids);
    let edges = match (hit.direct.as_ref(), cont.suffix_structural.as_deref()) {
        (Some(direct), Some(suf_struct)) => merge_direct_edges(
            &hit.edges,
            &cont.suffix_edges,
            suf_struct,
            direct,
            cut,
            prefix_tokens,
            cont.tail_start,
            cont.supersede_cut,
        ),
        _ => merge_non_direct_edges(
            &hit.edges,
            &cont.suffix_edges,
            &hit.cut.structural,
            cut,
            prefix_tokens,
            cont.tail_start,
            cont.supersede_cut,
        ),
    };
    let new_supersede_tokens = if cont.supersede_cut == 0 {
        0
    } else {
        edge_index(&edges, cont.supersede_cut)
            .unwrap_or(0)
            .min(ids.len())
    };
    let (max_id, supersede_max_id) = incremental_max_id(
        &hit.ids,
        hit.parent_supersede_tokens,
        hit.parent_supersede_max_id,
        prefix_tokens,
        &cont.suffix_ids,
        &ids,
        new_supersede_tokens,
    );
    let entry = Entry::new(
        cont.text,
        cont.ranges,
        ids,
        edges,
        cont.supersede_cut,
        cont.tail_start,
        max_id,
        new_supersede_tokens,
        supersede_max_id,
        ChainSeeds::default(),
    );
    (entry, cont.tokens_at, cont.leading_at, max_id)
}

impl PromptTokenCache {
    /// Publish an already-materialized continuation [`Entry`] produced outside
    /// the cache lock by a concurrent multi-rank worker below
    /// [`IN_PLACE_MIN_TOKENS`].
    pub(super) fn publish_ready(
        &mut self,
        hit: PrefixHit,
        ready: TokenizedMeta<Entry>,
    ) -> TokenizedMeta<Arc<Vec<u32>>> {
        let (mut entry, tokens_at, leading_at, max_id) = ready;
        let (winner_slot, cut, prefix_tokens) = hit.cut.winner;
        self.hits += 1;
        self.reused_tokens += prefix_tokens as u64;
        self.encoded_tokens += (entry.ids.len() - prefix_tokens) as u64;

        let parent = self
            .entries
            .get_slot(winner_slot)
            .is_some_and(|e| Arc::ptr_eq(&e.ids, &hit.ids))
            .then_some(winner_slot)
            .or_else(|| self.entry_slot_by_ids_ptr(&hit.ids));
        let mut supersede = None;
        if let Some(parent_slot) = parent {
            let source = self.entries.slot(parent_slot);
            supersede = (source.supersede_cut > 0
                && cut >= source.supersede_cut
                && entry.text.len() >= source.text.len())
            .then_some(parent_slot);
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
        let mut upper = hit.cut.longest_lcp;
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
        let ids = self.store(entry, supersede, Some((lower, upper)));
        (ids, tokens_at, leading_at, max_id)
    }
}

/// Whether `suffix` can safely continue a tool-bearing DSML render prefix:
/// must start with an `assistant` turn (never merging into a trailing prefix
/// `user`/`tool` run) and contain no `tool` message before an `assistant` turn
/// with non-empty `tool_calls`.
pub(super) fn suffix_continues_tool_history(suffix: &[ember_core::Message]) -> bool {
    let Some(first) = suffix.first() else {
        return false;
    };
    if first.role != "assistant" {
        return false;
    }
    if !first.tool_calls.is_empty() {
        return true;
    }
    for message in &suffix[1..] {
        if message.role == "tool" {
            return false;
        }
        if message.role == "assistant" && !message.tool_calls.is_empty() {
            return true;
        }
    }
    true
}

/// Compute `(max_id, supersede_tokens, supersede_max_id)` for a freshly
/// tokenized entry with no parent hit.
#[inline]
pub(super) fn cold_max_id_meta(
    ids: &[u32],
    edges: &[(usize, usize)],
    supersede_cut: usize,
) -> (u32, usize, u32) {
    let supersede_tokens = if supersede_cut == 0 {
        0
    } else {
        edge_index(edges, supersede_cut).unwrap_or(0).min(ids.len())
    };
    let supersede_max_id = ids[..supersede_tokens].iter().copied().max().unwrap_or(0);
    let tail_max = ids[supersede_tokens..].iter().copied().max().unwrap_or(0);
    (
        supersede_max_id.max(tail_max),
        supersede_tokens,
        supersede_max_id,
    )
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use ember_core::chat::{Message, RenderOptions, ToolCallMessage};
    use ember_core::dsml::DsmlEncoder;
    use ember_core::Tokenizer;
    use serde_json::json;

    use crate::prompt_token_cache::{
        ExactTokenized, PromptTokenCache, RawRenderLookup, RenderKey, RenderLookup, RenderStore,
    };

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

    fn test_key(tools: Vec<serde_json::Value>) -> RenderKey<'static> {
        RenderKey {
            thinking: true,
            drop_thinking: false,
            effort: None,
            tool_choice_required: false,
            response_format: None,
            tools: crate::prompt_token_cache::RenderTools::Owned(tools),
        }
    }

    #[test]
    fn direct_hint_continuation_matches_full_best_cut_edges_ids_and_max_id() {
        let tok = test_tokenizer();
        let tok = &tok;
        let enc = DsmlEncoder::from_builtin_asset();
        let opts = test_opts();
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a workspace file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
            }
        })];
        let key = test_key(tools.clone());

        let hinted_cache = Mutex::new(PromptTokenCache::new());
        let plain_cache = Mutex::new(PromptTokenCache::new());

        let mut msgs = vec![
            Message::system("You are a coding assistant."),
            Message::user("Start inspecting src/."),
        ];

        // Turn 0 (cold), Turn 1 (tool call + result), Turn 2 (prose + user),
        // Turn 3 (another prose + user), Turn 4 (another tool call + result).
        let turns: Vec<Vec<Message>> = vec![
            vec![],
            vec![
                Message {
                    role: "assistant".into(),
                    content: "Reading a.rs.".into(),
                    reasoning: Some("Check a.rs first.".into()),
                    tool_calls: vec![ToolCallMessage {
                        id: Some("call_1".into()),
                        name: "read_file".into(),
                        arguments: json!({"path": "src/a.rs"}),
                    }],
                    tool_call_id: None,
                },
                Message {
                    role: "tool".into(),
                    content: "pub fn a() -> u32 { 1 }".into(),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    tool_call_id: Some("call_1".into()),
                },
            ],
            vec![
                Message {
                    role: "assistant".into(),
                    content: "a() returns 1.".into(),
                    reasoning: Some("Confirmed.".into()),
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
                Message::user("Now explain b.rs."),
            ],
            vec![
                Message {
                    role: "assistant".into(),
                    content: "b.rs exports helpers.".into(),
                    reasoning: Some("Recalling b.rs.".into()),
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
                Message::user("Now read c.rs with the tool."),
            ],
            vec![
                Message {
                    role: "assistant".into(),
                    content: "Opening c.rs.".into(),
                    reasoning: Some("Need c.rs contents.".into()),
                    tool_calls: vec![ToolCallMessage {
                        id: Some("call_2".into()),
                        name: "read_file".into(),
                        arguments: json!({"path": "src/c.rs"}),
                    }],
                    tool_call_id: None,
                },
                Message {
                    role: "tool".into(),
                    content: "pub fn c() -> u32 { 3 }".into(),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    tool_call_id: Some("call_2".into()),
                },
            ],
        ];

        for (step, delta) in turns.into_iter().enumerate() {
            msgs.extend(delta);
            let full_rendered = enc.render_prompt(&msgs, Some(&tools), &opts).unwrap();
            let replay_end = full_rendered.replay_end.unwrap();

            // Path A: hinted continuation through render ring + `encode_shared_with_hint`.
            let (rendered_a, stored_a, hint_a) = {
                let mut g = hinted_cache.lock().unwrap();
                match g.render_lookup(&msgs, &key, true) {
                    RenderLookup::Prefix(hit) => {
                        let hint = hit.continuation_hint();
                        let cont = enc
                            .render_prompt_continuing_parts(
                                &msgs[hit.covered..],
                                hit.start,
                                &opts,
                                &hit.prefix.text(),
                                &hit.prefix.special_ranges(),
                                hit.prefix.leading_system_end,
                                Some(hit.last_role.as_str()),
                                true,
                            )
                            .expect("expected continuation hit on prose & tool turns");
                        let stored = g.store_render(
                            msgs.clone(),
                            RenderStore::Continued(&hit),
                            msgs.len(),
                            &cont,
                        );
                        (cont, stored, hint)
                    }
                    RenderLookup::Miss => {
                        assert_eq!(step, 0, "only Turn 0 may miss render ring");
                        let stored = g.store_render(
                            msgs.clone(),
                            RenderStore::Full(key.clone()),
                            msgs.len(),
                            &full_rendered,
                        );
                        (full_rendered.clone(), stored, None)
                    }
                    _ => panic!("unexpected exact hit on growing turn {step}"),
                }
            };
            assert_eq!(rendered_a, full_rendered, "step {step} rendered parity");
            if step > 0 {
                assert!(
                    hint_a.is_some(),
                    "step {step} must produce ContinuationHint"
                );
            }
            let (ids_a, replay_a, lead_a, max_a) = PromptTokenCache::encode_shared_with_hint(
                &hinted_cache,
                tok,
                rendered_a.text,
                rendered_a.special_ranges,
                replay_end,
                rendered_a.leading_system_end,
                hint_a.as_ref(),
            )
            .unwrap();
            if let Some(prefix) = stored_a {
                hinted_cache.lock().unwrap().attach_render_tokens(
                    &prefix,
                    ExactTokenized {
                        ids: Arc::clone(&ids_a),
                        replay_tokens: replay_a,
                        leading_system_tokens: lead_a,
                        shared_context_tokens: None,
                        continues_marker: rendered_a.continues_marker,
                        max_id: max_a,
                    },
                );
            }

            // Path B: unhinted full `best_cut` path.
            let (ids_b, replay_b, lead_b, max_b) = PromptTokenCache::encode_shared_with_hint(
                &plain_cache,
                tok,
                full_rendered.text.clone(),
                full_rendered.special_ranges.clone(),
                replay_end,
                full_rendered.leading_system_end,
                None,
            )
            .unwrap();

            assert_eq!(ids_a.as_ref(), ids_b.as_ref(), "step {step} ids");
            assert_eq!(replay_a, replay_b, "step {step} replay_tokens");
            assert_eq!(lead_a, lead_b, "step {step} leading_system_tokens");
            assert_eq!(max_a, max_b, "step {step} max_id");
            assert_eq!(
                max_a,
                ids_a.iter().copied().max().unwrap_or(0),
                "step {step} exact max_id"
            );

            // Element-for-element compact `edges` parity between direct-hint and full `best_cut`.
            let edges_a = Arc::clone(&hinted_cache.lock().unwrap().entries[0].edges);
            let edges_b = Arc::clone(&plain_cache.lock().unwrap().entries[0].edges);
            assert_eq!(edges_a.as_ref(), edges_b.as_ref(), "step {step} edges");
        }

        // Verify raw-JSON lookup also accepts prose follow-up after tool history
        // and rejects bare user or unscoped tool directly after tool history.
        let raw_prose_next = vec![
            json!({"role": "system", "content": "You are a coding assistant."}),
            json!({"role": "user", "content": "Start inspecting src/."}),
            json!({
                "role": "assistant",
                "content": "Reading a.rs.",
                "reasoning_content": "Check a.rs first.",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": {"path": "src/a.rs"}}
                }]
            }),
            json!({"role": "tool", "tool_call_id": "call_1", "content": "pub fn a() -> u32 { 1 }"}),
            json!({"role": "assistant", "content": "a() returns 1.", "reasoning_content": "Confirmed."}),
            json!({"role": "user", "content": "Now explain b.rs."}),
            json!({"role": "assistant", "content": "b.rs exports helpers.", "reasoning_content": "Recalling b.rs."}),
            json!({"role": "user", "content": "Now read c.rs with the tool."}),
            json!({
                "role": "assistant",
                "content": "Opening c.rs.",
                "reasoning_content": "Need c.rs contents.",
                "tool_calls": [{
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": {"path": "src/c.rs"}}
                }]
            }),
            json!({"role": "tool", "tool_call_id": "call_2", "content": "pub fn c() -> u32 { 3 }"}),
            json!({"role": "assistant", "content": "c() returns 3."}),
            json!({"role": "user", "content": "All done?"}),
        ];
        assert!(matches!(
            hinted_cache
                .lock()
                .unwrap()
                .render_lookup_raw(&raw_prose_next, &key, true, false),
            RawRenderLookup::Prefix(_)
        ));

        let mut raw_bare_user = raw_prose_next[..10].to_vec();
        raw_bare_user.push(json!({"role": "user", "content": "No assistant turn"}));
        assert!(matches!(
            hinted_cache
                .lock()
                .unwrap()
                .render_lookup_raw(&raw_bare_user, &key, true, false),
            RawRenderLookup::Miss
        ));

        let mut raw_unscoped_tool = raw_prose_next[..10].to_vec();
        raw_unscoped_tool.push(json!({"role": "assistant", "content": "prose"}));
        raw_unscoped_tool
            .push(json!({"role": "tool", "tool_call_id": "call_2", "content": "late"}));
        assert!(matches!(
            hinted_cache
                .lock()
                .unwrap()
                .render_lookup_raw(&raw_unscoped_tool, &key, true, false),
            RawRenderLookup::Miss
        ));
    }

    #[test]
    fn zero_copy_continuation_merged_user_tail_and_in_place_reuse_parity() {
        let tok = test_tokenizer();
        let enc = DsmlEncoder::from_builtin_asset();
        let opts = test_opts();
        let key = test_key(Vec::new());

        let hinted = Mutex::new(PromptTokenCache::new());
        let plain = Mutex::new(PromptTokenCache::new());

        let mut msgs = vec![
            Message::system("DSV41 zero-copy continuation parity test."),
            Message::user("Turn 0 initial prompt."),
        ];
        // Drive 36 continuing turns (crossing MAX_CHUNKS=32 flatten boundary)
        // including two merged consecutive user turns (no assistant reply).
        for step in 0..36usize {
            if step == 3 || step == 34 {
                msgs.push(Message::user(format!("Merged user addendum #{step}.")));
            } else if step > 0 {
                msgs.push(Message {
                    role: "assistant".into(),
                    content: format!("Reply #{step}."),
                    reasoning: Some(format!("Step {step} reasoning.")),
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                });
                msgs.push(Message::user(format!("Next user prompt #{step}.")));
            }

            let full = enc.render_prompt(&msgs, None, &opts).unwrap();
            let replay_end = full.replay_end.unwrap();

            let (shared_a, stored_a, hint_a) = {
                let mut g = hinted.lock().unwrap();
                match g.render_lookup(&msgs, &key, true) {
                    RenderLookup::Prefix(hit) => {
                        let hint = hit.continuation_hint();
                        let suffix = enc
                            .render_prompt_continuing_suffix(
                                &msgs[hit.covered..],
                                hit.start,
                                &opts,
                                hit.prefix.text_len(),
                                hit.prefix.leading_system_end,
                                Some(hit.last_role.as_str()),
                                false,
                            )
                            .expect("suffix continuation succeeds");
                        let shared =
                            crate::prompt_token_cache::SharedRenderedPrompt::from_continuation(
                                &hit.prefix,
                                suffix,
                            );
                        let stored = g.store_render_with_raw(
                            msgs.clone(),
                            Vec::new(),
                            RenderStore::Continued(&hit),
                            msgs.len(),
                            &shared,
                        );
                        (shared, stored.map(|s| s.prefix), hint)
                    }
                    RenderLookup::Miss => {
                        assert_eq!(step, 0);
                        let shared =
                            crate::prompt_token_cache::SharedRenderedPrompt::from(full.clone());
                        let stored = g.store_render_with_raw(
                            msgs.clone(),
                            Vec::new(),
                            RenderStore::Full(key.clone()),
                            msgs.len(),
                            &shared,
                        );
                        (shared, stored.map(|s| s.prefix), None)
                    }
                    _ => panic!("unexpected exact hit at step {step}"),
                }
            };
            assert_eq!(shared_a, full, "step {step} rendered parity");

            // Keep an external Arc clone alive on step 10 to exercise the
            // shared-ref fallback branch alongside the uniquely-owned in-place
            // `Arc::try_unwrap` path on all other steps.
            let pinned_parent = if step == 10 {
                Some(Arc::clone(&hinted.lock().unwrap().entries[0].ids))
            } else {
                None
            };

            let (ids_a, replay_a, lead_a, max_a) = PromptTokenCache::encode_shared_arc_with_hint(
                &hinted,
                &tok,
                shared_a.text,
                shared_a.special_ranges,
                replay_end,
                shared_a.leading_system_end,
                hint_a.as_ref(),
                stored_a.as_ref().map(|p| (p, shared_a.continues_marker)),
            )
            .unwrap();
            drop(pinned_parent);
            assert_eq!(ids_a.capacity(), ids_a.len(), "step {step} exact capacity");

            let (ids_b, replay_b, lead_b, max_b) = PromptTokenCache::encode_shared_with_hint(
                &plain,
                &tok,
                full.text,
                full.special_ranges,
                replay_end,
                full.leading_system_end,
                None,
            )
            .unwrap();

            assert_eq!(ids_a.as_ref(), ids_b.as_ref(), "step {step} ids");
            assert_eq!(replay_a, replay_b, "step {step} replay_tokens");
            assert_eq!(lead_a, lead_b, "step {step} leading_system_tokens");
            assert_eq!(max_a, max_b, "step {step} max_id");
            let edges_a = Arc::clone(&hinted.lock().unwrap().entries[0].edges);
            let edges_b = Arc::clone(&plain.lock().unwrap().entries[0].edges);
            assert_eq!(edges_a.as_ref(), edges_b.as_ref(), "step {step} edges");
        }

        // Verify `max_bytes` overflow refusal under `supersede.is_some()`
        // preserves the parent entry intact without dropping or mutating it.
        let parent_ids = Arc::clone(&hinted.lock().unwrap().entries[0].ids);
        let parent_entry_bytes = hinted.lock().unwrap().entries[0].bytes;
        hinted.lock().unwrap().max_bytes = parent_entry_bytes;
        let mut longer = msgs.clone();
        longer.push(Message::assistant("Overflow assistant reply."));
        longer.push(Message::user(
            "Extra bytes pushing entry over max_bytes.".repeat(8),
        ));
        let full_long = enc.render_prompt(&longer, None, &opts).unwrap();
        let (ids_over, _, _, _) = PromptTokenCache::encode_shared_with_hint(
            &hinted,
            &tok,
            full_long.text.clone(),
            full_long.special_ranges.clone(),
            full_long.replay_end.unwrap(),
            full_long.leading_system_end,
            None,
        )
        .unwrap();
        let expected_over = tok
            .encode_prompt(&full_long.text, &full_long.special_ranges)
            .unwrap();
        assert_eq!(ids_over.as_ref(), &expected_over);
        assert!(Arc::ptr_eq(
            &hinted.lock().unwrap().entries[0].ids,
            &parent_ids
        ));
    }
}
