//! Tenant-scoped cross-session fleet coding corpus suffix automaton
//! (`FleetCorpusSa`) for zero-VRAM high-concurrency speculative drafting.
//!
//! When dozens or hundreds of agents within the same tenant/salt namespace
//! edit the same repository, they repeatedly emit identical idioms, module
//! paths, diff headers, tool-call boilerplate, error strings, and code
//! templates that may not have appeared in a freshly admitted lane's own
//! prompt yet.
//!
//! `FleetCorpusSa` maintains one bounded `128k`-token sliding-window
//! [`PromptSelfSuffixAutomaton`] per active tenant scope (`0 B` GPU VRAM,
//! `~14–20 MiB` host RAM per active scope) populated strictly from completed
//! committed responses of that same tenant scope:
//! - Segments are separated by [`FLEET_CORPUS_SEPARATOR`] (`u32::MAX`, outside
//!   every real tokenizer vocabulary), preventing matches from ever bridging
//!   across unrelated completions and preventing sentinel tokens from leaking
//!   into drafted extensions.
//! - Queries run strictly as a subordinate fallback (Pass 4 after `Local`,
//!   `SharedPrefix`, and `HeadPrefix`) only when per-request context produced
//!   `< FLEET_FALLBACK_MATCH_LEN` tokens of match, requiring `>= FLEET_MIN_MATCH_LEN`
//!   exact suffix tokens with `allow_bigram = false`.
//! - Outcomes calibrate under their own isolated [`super::SaHazardRegime::FleetCorpus`]
//!   regime so cross-session guesses never bias single-session `Prose` or
//!   `DsmlValue` Censored-MLE curves.

use super::{InlineSuffixExtension, PromptSelfSuffixAutomaton};

/// Out-of-vocabulary separator inserted between ingested completions so suffix
/// matches never bridge two unrelated sessions and continuations stop cleanly
/// at segment boundaries.
pub const FLEET_CORPUS_SEPARATOR: u32 = u32::MAX;

/// Default sliding-window capacity (`128k` tokens, `~14–20 MiB` host RAM,
/// `0 B` GPU VRAM) per tenant-scoped [`FleetCorpusSa`].
pub const DEFAULT_FLEET_CORPUS_MAX_TOKENS: usize = 131_072;

/// Maximum per-request (`Local` / `SharedPrefix` / `HeadPrefix`) match length
/// below which [`FleetCorpusSa`] is probed as a strictly-longer fallback.
pub const FLEET_FALLBACK_MATCH_LEN: usize = 5;

/// Minimum exact suffix match length required for a cross-session
/// [`FleetCorpusSa`] fallback match (`allow_bigram` is always `false`).
pub const FLEET_MIN_MATCH_LEN: usize = 4;

/// Minimum completed output length (in tokens) eligible for ingestion into
/// [`FleetCorpusSa`], keeping tiny acknowledgements out of the sliding window.
pub const FLEET_MIN_INGEST_TOKENS: usize = 16;

/// Hard upper bound on tokens ingested from a single completed turn (`2,048`
/// tokens) so ingestion on the rank thread stays strictly sub-millisecond and
/// one huge completion cannot stall lockstep EP4 ranks or dominate the corpus.
pub const FLEET_MAX_SINGLE_INGEST_TOKENS: usize = 2_048;

/// Trim an [`InlineSuffixExtension`] in place at the first occurrence of
/// [`FLEET_CORPUS_SEPARATOR`] so the sentinel token can never leak into a
/// drafted sequence.
#[inline]
pub fn trim_extension_at_separator(ext: &mut InlineSuffixExtension) {
    let len = usize::from(ext.len);
    if let Some(idx) = ext.tokens[..len]
        .iter()
        .position(|&tok| tok == FLEET_CORPUS_SEPARATOR)
    {
        ext.len = idx as u8;
        if ext.agree_len != super::SUFFIX_AGREE_SINGLE {
            ext.agree_len = ext.agree_len.min(ext.len);
        }
        if ext.len == 0 {
            ext.match_len = 0;
            ext.agree_len = super::SUFFIX_AGREE_SINGLE;
            ext.recency_distance = 0;
        }
    }
}

/// Bounded sliding-window suffix automaton aggregating completed responses
/// within one isolated tenant scope (`(auth_token, cache_salt)`).
///
/// Uses double-buffered incremental rollover (`active` + `shadow`) so the
/// underlying [`PromptSelfSuffixAutomaton`] NEVER triggers a synchronous
/// multi-millisecond `compact_for` rebuild on the rank decode loop: once
/// `active` passes `max_window_tokens / 2`, bounded segments (`<= 2,048`
/// tokens) mirror incrementally into `shadow`, and rollover swaps `active` and
/// `shadow` in `O(1)`.
#[derive(Clone, Debug)]
pub struct FleetCorpusSa {
    active: PromptSelfSuffixAutomaton,
    shadow: PromptSelfSuffixAutomaton,
    max_window_tokens: usize,
    half_window_tokens: usize,
    ingested_segments: u64,
    ingested_tokens: u64,
}

impl Default for FleetCorpusSa {
    fn default() -> Self {
        Self::new(DEFAULT_FLEET_CORPUS_MAX_TOKENS)
    }
}

fn append_segment_tokens(sam: &mut PromptSelfSuffixAutomaton, tail: &[u32], has_sep: bool) {
    if !sam.is_empty() && sam.tokens().last().copied() != Some(FLEET_CORPUS_SEPARATOR) {
        sam.extend(FLEET_CORPUS_SEPARATOR);
    }
    if has_sep {
        for &tok in tail {
            if tok != FLEET_CORPUS_SEPARATOR {
                sam.extend(tok);
            }
        }
    } else {
        sam.extend_slice(tail);
    }
}

impl FleetCorpusSa {
    /// Construct an empty corpus automaton capped at `max_window_tokens`
    /// (clamped to `>= 64`).
    pub fn new(max_window_tokens: usize) -> Self {
        let cap = max_window_tokens.max(64);
        Self {
            active: PromptSelfSuffixAutomaton::new(cap),
            shadow: PromptSelfSuffixAutomaton::new(cap),
            max_window_tokens: cap,
            half_window_tokens: (cap / 2).max(32),
            ingested_segments: 0,
            ingested_tokens: 0,
        }
    }

    /// Underlying read-only suffix automaton for batched MLP queries.
    #[inline]
    pub fn sam(&self) -> &PromptSelfSuffixAutomaton {
        &self.active
    }

    /// Number of indexed tokens (including segment separators) currently
    /// retained in the active sliding window.
    #[inline]
    pub fn len(&self) -> usize {
        self.active.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.active.is_empty()
    }

    /// Configured sliding-window token capacity.
    #[inline]
    pub fn max_window_tokens(&self) -> usize {
        self.max_window_tokens
    }

    /// Live heap bytes owned by both active and shadow automaton buffers.
    #[inline]
    pub fn heap_bytes(&self) -> usize {
        self.active.heap_bytes() + self.shadow.heap_bytes()
    }

    /// Total completed segments ingested over this corpus's lifetime.
    #[inline]
    pub fn ingested_segments(&self) -> u64 {
        self.ingested_segments
    }

    /// Total content tokens ingested over this corpus's lifetime.
    #[inline]
    pub fn ingested_tokens(&self) -> u64 {
        self.ingested_tokens
    }

    /// Reset all indexed tokens and counters.
    pub fn clear(&mut self) {
        self.active.clear();
        self.shadow.clear();
        self.ingested_segments = 0;
        self.ingested_tokens = 0;
    }

    /// Ingest one completed response segment from this tenant scope in bounded
    /// `O(min(len, FLEET_MAX_SINGLE_INGEST_TOKENS))` time with `O(1)` rollover
    /// (zero synchronous `compact_for` rebuild stalls).
    ///
    /// Returns `false` if the segment has fewer than [`FLEET_MIN_INGEST_TOKENS`]
    /// valid non-separator tokens. Single segments longer than
    /// `min(max_window_tokens / 4, FLEET_MAX_SINGLE_INGEST_TOKENS)` retain only
    /// their trailing slice so one long completion neither stalls a wave nor
    /// evicts the rest of the fleet's idioms.
    pub fn ingest_segment(&mut self, tokens: &[u32]) -> bool {
        if tokens.len() < FLEET_MIN_INGEST_TOKENS {
            return false;
        }
        let max_seg = (self.max_window_tokens / 4)
            .clamp(FLEET_MIN_INGEST_TOKENS, FLEET_MAX_SINGLE_INGEST_TOKENS);
        let tail = if tokens.len() > max_seg {
            &tokens[tokens.len() - max_seg..]
        } else {
            tokens
        };
        let has_sep = tail.contains(&FLEET_CORPUS_SEPARATOR);
        let valid_count = if has_sep {
            tail.iter()
                .filter(|&&tok| tok != FLEET_CORPUS_SEPARATOR)
                .count()
        } else {
            tail.len()
        };
        if valid_count < FLEET_MIN_INGEST_TOKENS {
            return false;
        }
        let needed = valid_count
            + usize::from(
                !self.active.is_empty()
                    && self.active.tokens().last().copied() != Some(FLEET_CORPUS_SEPARATOR),
            );
        if self.active.len().saturating_add(needed) > self.max_window_tokens {
            // O(1) rollover: promote incrementally built shadow half to active
            // and reset the old active buffer without invoking `compact_for`.
            std::mem::swap(&mut self.active, &mut self.shadow);
            self.shadow.clear();
            let post_needed = valid_count
                + usize::from(
                    !self.active.is_empty()
                        && self.active.tokens().last().copied() != Some(FLEET_CORPUS_SEPARATOR),
                );
            if self.active.len().saturating_add(post_needed) > self.max_window_tokens {
                self.active.clear();
            }
        }
        append_segment_tokens(&mut self.active, tail, has_sep);
        if self.active.len() >= self.half_window_tokens {
            let shadow_needed = valid_count
                + usize::from(
                    !self.shadow.is_empty()
                        && self.shadow.tokens().last().copied() != Some(FLEET_CORPUS_SEPARATOR),
                );
            if self.shadow.len().saturating_add(shadow_needed) <= self.max_window_tokens {
                append_segment_tokens(&mut self.shadow, tail, has_sep);
            }
        }
        self.ingested_segments = self.ingested_segments.saturating_add(1);
        self.ingested_tokens = self.ingested_tokens.saturating_add(valid_count as u64);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::suffix_draft::{
        query_batch_multi_source_inline_consistent,
        query_multi_source_with_corpus_inline_consistent, BatchSaQuery, BatchSaSource,
        MatchLenHazardTable, SaHazardRegime, SUFFIX_AGREE_SINGLE,
    };

    #[test]
    fn ingest_skips_short_segments_clamps_long_ones_and_separates_boundaries() {
        let mut corpus = FleetCorpusSa::new(128);
        assert!(corpus.is_empty());
        assert!(!corpus.ingest_segment(&[1, 2, 3, 4, 5]));
        assert_eq!(corpus.ingested_segments(), 0);

        let seg1: Vec<u32> = (100..124).collect();
        assert!(corpus.ingest_segment(&seg1));
        assert_eq!(corpus.ingested_segments(), 1);
        assert_eq!(corpus.ingested_tokens(), 24);
        assert!(!corpus.sam().tokens().contains(&FLEET_CORPUS_SEPARATOR));

        let seg2: Vec<u32> = (200..224).collect();
        assert!(corpus.ingest_segment(&seg2));
        assert_eq!(corpus.ingested_segments(), 2);
        assert_eq!(corpus.ingested_tokens(), 48);
        assert_eq!(
            corpus
                .sam()
                .tokens()
                .iter()
                .filter(|&&t| t == FLEET_CORPUS_SEPARATOR)
                .count(),
            1
        );

        // Oversized segment clamps to max_window / 4 = 32 trailing tokens.
        let huge: Vec<u32> = (1000..1120).collect();
        assert!(corpus.ingest_segment(&huge));
        assert_eq!(corpus.ingested_tokens(), 48 + 32);
        assert_eq!(corpus.sam().tokens().last().copied(), Some(1119));

        // Query ending right at seg1's final 4 tokens must NEVER bridge into
        // seg2 or emit FLEET_CORPUS_SEPARATOR.
        let local = PromptSelfSuffixAutomaton::from_prompt(&[1, 2, 3, 4, 5, 6], 128);
        let (ext, src) = query_multi_source_with_corpus_inline_consistent(
            &local,
            None,
            None,
            Some(corpus.sam()),
            &[120, 121, 122, 123],
            8,
            3,
        );
        assert!(
            ext.is_empty(),
            "boundary suffix must not emit separator or bleed into seg2: got {ext:?} from {src:?}"
        );

        // Query matching strictly inside seg1 returns only tokens up to seg1's
        // end and never emits FLEET_CORPUS_SEPARATOR.
        let (ext2, src2) = query_multi_source_with_corpus_inline_consistent(
            &local,
            None,
            None,
            Some(corpus.sam()),
            &[117, 118, 119, 120],
            8,
            3,
        );
        assert_eq!(src2, BatchSaSource::FleetCorpus);
        assert_eq!(ext2.as_slice(), &[121, 122, 123]);
        assert!(!ext2.as_slice().contains(&FLEET_CORPUS_SEPARATOR));
    }

    #[test]
    fn fleet_corpus_fallback_respects_threshold_min_len_and_matches_batch_mlp_bit_for_bit() {
        let mut corpus = FleetCorpusSa::new(4_096);
        let mut fleet_code = Vec::new();
        for i in 0..48u32 {
            fleet_code.push(5_000 + i);
        }
        assert!(corpus.ingest_segment(&fleet_code));
        // Add a second segment with a shared 4-token motif + distinct continuation
        // so both single-occurrence and repeated/diverged paths are exercised.
        let mut seg2: Vec<u32> = (6_000..6_020).collect();
        seg2.extend_from_slice(&[5_010, 5_011, 5_012, 5_013, 5_014, 5_015, 9_999, 9_998]);
        assert!(corpus.ingest_segment(&seg2));

        let cold_local = PromptSelfSuffixAutomaton::from_prompt(&[10, 11, 12, 13, 14, 15], 1_024);
        // Local has a 5-token match on `[5_000..5_005]` -> must NOT be overridden by FleetCorpus.
        let strong_local = PromptSelfSuffixAutomaton::from_prompt(
            &[5_000, 5_001, 5_002, 5_003, 5_004, 7_777, 7_778],
            1_024,
        );
        // Local has only a 3-token match (`< FLEET_FALLBACK_MATCH_LEN`), while
        // FleetCorpus has a 5-token match -> FleetCorpus wins strictly longer!
        let weak_local =
            PromptSelfSuffixAutomaton::from_prompt(&[5_002, 5_003, 5_004, 8_888, 8_889], 1_024);

        let d_short3 = [5_000u32, 5_001, 5_002];
        let d_match4 = [5_000u32, 5_001, 5_002, 5_003];
        let d_match5 = [5_000u32, 5_001, 5_002, 5_003, 5_004];
        let d_rep = [5_010u32, 5_011, 5_012, 5_013];
        let mut oversized = vec![42u32; 34];
        oversized.extend_from_slice(&[5_000, 5_001, 5_002, 5_003, 5_004]);

        let queries = vec![
            // 0: cold local + 3-token draft -> rejected (< FLEET_MIN_MATCH_LEN = 4)
            BatchSaQuery {
                local: &cold_local,
                shared: None,
                head: None,
                corpus: Some(corpus.sam()),
                dspark_drafts: &d_short3,
                max_ext: 6,
                min_match_len: 3,
            },
            // 1: cold local + 4-token draft -> FleetCorpus hits!
            BatchSaQuery {
                local: &cold_local,
                shared: None,
                head: None,
                corpus: Some(corpus.sam()),
                dspark_drafts: &d_match4,
                max_ext: 6,
                min_match_len: 3,
            },
            // 2: strong local (5-token match >= FLEET_FALLBACK_MATCH_LEN) -> Local wins!
            BatchSaQuery {
                local: &strong_local,
                shared: None,
                head: None,
                corpus: Some(corpus.sam()),
                dspark_drafts: &d_match5,
                max_ext: 6,
                min_match_len: 3,
            },
            // 3: weak local (3-token match < 5) + FleetCorpus 5-token match -> FleetCorpus wins!
            BatchSaQuery {
                local: &weak_local,
                shared: None,
                head: None,
                corpus: Some(corpus.sam()),
                dspark_drafts: &d_match5,
                max_ext: 6,
                min_match_len: 3,
            },
            // 4: repeated motif with 2 unanimous tokens then divergence
            BatchSaQuery {
                local: &cold_local,
                shared: None,
                head: None,
                corpus: Some(corpus.sam()),
                dspark_drafts: &d_rep,
                max_ext: 6,
                min_match_len: 3,
            },
            // 5: oversized draft (> 32 tokens) fallback parity
            BatchSaQuery {
                local: &cold_local,
                shared: None,
                head: None,
                corpus: Some(corpus.sam()),
                dspark_drafts: &oversized,
                max_ext: 6,
                min_match_len: 3,
            },
        ];

        let mut batch_out =
            vec![(InlineSuffixExtension::default(), BatchSaSource::Local); queries.len()];
        query_batch_multi_source_inline_consistent(&queries, &mut batch_out);

        for (idx, q) in queries.iter().enumerate() {
            let single = query_multi_source_with_corpus_inline_consistent(
                q.local,
                q.shared,
                q.head,
                q.corpus,
                q.dspark_drafts,
                q.max_ext,
                q.min_match_len,
            );
            assert_eq!(
                batch_out[idx], single,
                "batch/single mismatch at lane {idx}"
            );
        }

        assert!(
            batch_out[0].0.is_empty(),
            "3-token match must not trigger FleetCorpus"
        );
        assert_eq!(batch_out[1].1, BatchSaSource::FleetCorpus);
        assert_eq!(
            batch_out[1].0.as_slice(),
            &[5_004, 5_005, 5_006, 5_007, 5_008, 5_009]
        );
        assert_eq!(batch_out[2].1, BatchSaSource::Local);
        assert_eq!(batch_out[2].0.as_slice(), &[7_777, 7_778]);
        assert_eq!(batch_out[3].1, BatchSaSource::FleetCorpus);
        assert_eq!(
            batch_out[3].0.as_slice(),
            &[5_005, 5_006, 5_007, 5_008, 5_009, 5_010]
        );
        assert_eq!(batch_out[4].1, BatchSaSource::FleetCorpus);
        assert_eq!(batch_out[4].0.agree_len, 2);
        assert_eq!(batch_out[5].1, BatchSaSource::FleetCorpus);
    }

    #[test]
    fn fleet_corpus_hazard_regime_is_conservative_and_isolated_from_prose_and_dsml() {
        let mut table = MatchLenHazardTable::default();
        for k in [3usize, 4, 5, 6, 8, 12] {
            let h_fleet = table.hazard_for_regime(SaHazardRegime::FleetCorpus, k);
            let h_prose = table.hazard_for_regime(SaHazardRegime::Prose, k);
            let h_dsml = table.hazard_for_regime(SaHazardRegime::DsmlValue, k);
            assert!(
                h_fleet < h_prose && h_prose < h_dsml,
                "expected FleetCorpus ({h_fleet}) < Prose ({h_prose}) < DsmlValue ({h_dsml}) at k={k}"
            );
        }
        let prose_before = table.hazard_for_regime(SaHazardRegime::Prose, 5);
        let dsml_before = table.hazard_for_regime(SaHazardRegime::DsmlValue, 5);
        for _ in 0..40 {
            table.observe_after_dspark_in_regime(SaHazardRegime::FleetCorpus, 5, 5, 8, 5);
        }
        assert!(table.hazard_for_regime(SaHazardRegime::FleetCorpus, 5) < 0.15);
        assert!((table.hazard_for_regime(SaHazardRegime::Prose, 5) - prose_before).abs() < 1e-12);
        assert!(
            (table.hazard_for_regime(SaHazardRegime::DsmlValue, 5) - dsml_before).abs() < 1e-12
        );

        let mut ext = InlineSuffixExtension {
            tokens: [
                10,
                20,
                FLEET_CORPUS_SEPARATOR,
                30,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
            len: 4,
            match_len: 5,
            agree_len: 4,
            recency_distance: 100,
        };
        trim_extension_at_separator(&mut ext);
        assert_eq!(ext.as_slice(), &[10, 20]);
        assert_eq!(ext.agree_len, 2);

        let mut ext_zero = InlineSuffixExtension {
            tokens: [
                FLEET_CORPUS_SEPARATOR,
                20,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
            len: 2,
            match_len: 5,
            agree_len: 1,
            recency_distance: 10,
        };
        trim_extension_at_separator(&mut ext_zero);
        assert!(ext_zero.is_empty());
        assert_eq!(ext_zero.match_len, 0);
        assert_eq!(ext_zero.agree_len, SUFFIX_AGREE_SINGLE);
    }

    #[test]
    fn double_buffered_rollover_never_triggers_synchronous_sam_compaction() {
        let mut corpus = FleetCorpusSa::new(256);
        for round in 0u32..40 {
            let seg: Vec<u32> = (0..48u32).map(|k| 10_000 + round * 100 + k).collect();
            assert!(corpus.ingest_segment(&seg));
            assert_eq!(
                corpus.sam().compactions(),
                0,
                "rollover must swap shadow in O(1) without synchronous compact_for at round {round}"
            );
            assert!(corpus.len() <= corpus.max_window_tokens());
        }
        // Most recent segment (round 39) must remain queryable immediately after rollovers.
        let local = PromptSelfSuffixAutomaton::from_prompt(&[1, 2, 3, 4], 64);
        let base = 10_000 + 39 * 100;
        let (ext, src) = query_multi_source_with_corpus_inline_consistent(
            &local,
            None,
            None,
            Some(corpus.sam()),
            &[base + 10, base + 11, base + 12, base + 13],
            4,
            3,
        );
        assert_eq!(src, BatchSaSource::FleetCorpus);
        assert_eq!(
            ext.as_slice(),
            &[base + 14, base + 15, base + 16, base + 17]
        );

        // Single-turn ingest is strictly capped at FLEET_MAX_SINGLE_INGEST_TOKENS even on 128k window.
        let mut big = FleetCorpusSa::new(DEFAULT_FLEET_CORPUS_MAX_TOKENS);
        let giant: Vec<u32> = (0..10_000u32).collect();
        assert!(big.ingest_segment(&giant));
        assert_eq!(big.ingested_tokens(), FLEET_MAX_SINGLE_INGEST_TOKENS as u64);
        assert_eq!(big.sam().compactions(), 0);
    }
}
