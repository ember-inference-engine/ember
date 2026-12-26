//! Dual-regime hybrid speculation control plane for Ember DP4-EP4 / Narrow TP4:
//!
//! 1. **High-C Zero-DraftProbs SA Tail Extension (`DSpark[1..D] + SA[D+1..D+E]`):**
//!    Maintains a strictly per-request [`PromptSelfSuffixAutomaton`] and
//!    censored-MLE [`SuffixHazardEstimator`] per active slot (`(slot, generation)`),
//!    queries strictly causal continuations after Phase-1 `packed_grammar_drafts`,
//!    applies per-lane grammar filtering, and runs exact two-regime
//!    `(h_dspark, h_sa)` packed-budget water-filling so SA tail tokens compete
//!    fairly inside the existing packed token budget `P` (`0 B` extra
//!    `DraftProbs` VRAM, `0` extra DSpark FLOPs).
//! 2. **Low-C (`C1..C16`) Narrow Branching Tree-Verify Planner:**
//!    Selects static branching verification topologies (`W_tree <= 16`) pairing
//!    DSpark chains with deterministic top-k runner-up forks and parallel
//!    `Prompt+Self SA` branches inside Narrow TP4's under-utilized Tensor Core
//!    envelope.

#![allow(dead_code)]

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};
use std::sync::Arc;

use ember_core::{
    build_tree_ancestor_masks, query_batch_multi_source_inline_consistent,
    query_multi_source_with_corpus_inline_consistent, BatchSaQuery, BatchSaSource, FleetCorpusSa,
    InlineSuffixExtension, LaneHazardResidual, MatchLenHazardTable, PromptSelfSuffixAutomaton,
    SaHazardRegime, SharedPrefixSaCache, SuffixHazardEstimator, DEFAULT_FLEET_CORPUS_MAX_TOKENS,
    DEFAULT_MAX_QUERY_CONTEXT, DEFAULT_MAX_WINDOW_TOKENS, DEFAULT_MIN_MATCH_LEN,
    DEFAULT_SHARED_HEAD_PREFIX_TOKENS, DEFAULT_SHARED_PREFIX_SA_ENTRIES,
    DEFAULT_SHARED_PREFIX_SA_MAX_TOKENS, FLEET_MIN_INGEST_TOKENS, SA_IMMEDIATE_RECENCY_TOKENS,
    SUFFIX_AGREE_SINGLE,
};
#[cfg(test)]
use ember_core::{query_dual_source_after_dspark_inline, SuffixExtension};

use super::{HAZARD_MAX, HAZARD_MIN};
use crate::prefix_cache::CacheSalt;

/// Maximum immutable shared-prefix automatons retained per rank (`0 B` GPU VRAM).
/// Sized above both the 82-trace agent ladder corpus and 225-task Aider suites
/// so C256/C512/C1024 workloads never LRU-thrash, bounded by
/// [`SHARED_PREFIX_MAX_TOTAL_TOKENS`].
const SHARED_PREFIX_CACHE_ENTRIES: usize = DEFAULT_SHARED_PREFIX_SA_ENTRIES;
/// Hard per-rank indexed-token ceiling across cached shared-prefix automatons.
const SHARED_PREFIX_MAX_TOTAL_TOKENS: usize = DEFAULT_SHARED_PREFIX_SA_MAX_TOKENS;
/// Minimum prompt length eligible for shared-prefix caching (`< 512` builds
/// directly in `< 30 us` without polluting the bounded prefix cache).
const SHARED_PREFIX_MIN_TOKENS: usize = 512;
/// Block granularity for automatic sibling & multi-turn prefix alignment.
const SHARED_PREFIX_BLOCK_TOKENS: usize = 512;
/// Minimum uncached delta threshold above which a hit checks `recent_prompts`
/// for a shared longer multi-turn / replica prefix to promote into the shared
/// cache. For longer cached prefixes (`> 16k`), [`LaneSuffixTable::promote_delta_threshold`]
/// scales this proportionally to `prefix_len / 8` (block-aligned) to bound
/// multi-turn promotion work to `O(N)` instead of `O(N^2)`.
const SHARED_PREFIX_PROMOTE_DELTA_TOKENS: usize = 4 * SHARED_PREFIX_BLOCK_TOKENS;
/// Overlap tokens copied from the tail of the attached shared prefix into each
/// lane's mutable automaton (`4 * 16 = 64`) so suffix matches spanning the
/// split seam (up to `16 + 5` query tokens plus `15` continuation tokens) and
/// the prompt->output seam match a monolithic automaton bit-for-bit.
const SHARED_PREFIX_OVERLAP_TOKENS: usize = 4 * DEFAULT_MAX_QUERY_CONTEXT;
/// Ring size of recent cold/long-delta prompt block fingerprints used to
/// auto-discover common prefixes across heterogeneous siblings and multi-turn
/// replicas (`[repo + task A]` vs `[repo + task B]`, Turn 1 -> Turn 8 replicas).
const RECENT_PROMPT_FINGERPRINTS: usize = 128;
/// Stack-backed lane budget covering 100% of Wide C1024/DP4 cohorts (`B <= 256`)
/// with zero per-round scratch `Vec` heap allocations in Phase-2 waterfill.
pub(crate) const INLINE_HYBRID_LANES: usize = 256;
/// Maximum per-slot mutable SAM backing capacity retained across slot releases
/// or small-delta reseeds (`2 MiB`). Steady Turn-2+ continuations (`<= 8k`
/// delta tokens, `< 1.5 MiB`) stay zero-malloc, while rare `100k–256k`
/// unshared-prompt spikes (`25–60 MiB`) release their slack instead of
/// ratcheting every physical slot to its all-time peak.
pub(crate) const SLOT_SAM_MAX_RETAIN_BYTES: usize = 2 * 1024 * 1024;
/// Multiplier relating a new `local_seed` length to the maximum retained
/// per-slot SAM capacity before shrinking on reseed (~2.5–3x an uncompacted
/// SAM's ~160–220 B/token footprint). Prevents a `25–60 MiB` spike from
/// sticking across subsequent `10k–30k`-token reseeds while keeping
/// zero-malloc reuse for repeated similar-size or `<= 2 MiB` turns.
const SLOT_SAM_RESEED_RETAIN_BYTES_PER_TOKEN: usize = 512;

/// Maximum distinct tenant scopes (`(auth_token, cache_salt)`) retaining a
/// live [`FleetCorpusSa`] sliding window per rank (`8 * ~16 MiB` upper bound,
/// `~16 MiB` on single-tenant boots, `0 B` GPU VRAM).
const FLEET_CORPUS_MAX_SCOPES: usize = 8;

/// Default tenant scope ID used on unauthenticated, unsalted local boots so
/// concurrent agent sessions on one host share one bounded [`FleetCorpusSa`].
pub(crate) const DEFAULT_FLEET_CORPUS_SCOPE_ID: u64 = 0;

/// Compute a collision-resistant tenant scope ID isolating [`FleetCorpusSa`]
/// strictly by `(auth_token, cache_salt)`.
///
/// Unauthenticated, unsalted requests map to [`DEFAULT_FLEET_CORPUS_SCOPE_ID`];
/// any non-empty API key token name or `CacheSalt` hashes into a distinct
/// non-zero namespace so tenants never share cross-session drafts.
#[inline]
pub(crate) fn compute_fleet_scope_id(
    auth_token: Option<&str>,
    cache_salt: Option<crate::prefix_cache::CacheSalt>,
) -> u64 {
    if auth_token.is_none() && cache_salt.is_none() {
        return DEFAULT_FLEET_CORPUS_SCOPE_ID;
    }
    let mut hasher = xxhash_rust::xxh3::Xxh3::new();
    hasher.update(b"ember-fleet-corpus-scope-v1");
    match auth_token {
        Some(tok) => {
            hasher.update(&[1u8]);
            hasher.update(&(tok.len() as u64).to_le_bytes());
            hasher.update(tok.as_bytes());
        }
        None => hasher.update(&[0u8]),
    }
    match cache_salt {
        Some(salt) => {
            hasher.update(&[1u8]);
            hasher.update(salt.as_bytes());
        }
        None => hasher.update(&[0u8]),
    }
    let h = hasher.digest();
    if h == DEFAULT_FLEET_CORPUS_SCOPE_ID {
        1
    } else {
        h
    }
}

#[cfg(test)]
mod fleet_corpus_tests;
#[cfg(test)]
mod window_tests;

#[inline]
fn hash_tokens_64(tokens: &[u32]) -> u64 {
    let mut hasher = xxhash_rust::xxh3::Xxh3::new();
    let mut buf = [0u8; 512];
    for chunk in tokens.chunks(128) {
        for (dst, &tok) in buf.chunks_exact_mut(4).zip(chunk) {
            dst.copy_from_slice(&tok.to_le_bytes());
        }
        hasher.update(&buf[..chunk.len() * 4]);
    }
    hasher.digest()
}

#[inline]
fn hash_tokens_128(tokens: &[u32]) -> [u8; 16] {
    let mut hasher = xxhash_rust::xxh3::Xxh3::new();
    let mut buf = [0u8; 512];
    for chunk in tokens.chunks(128) {
        for (dst, &tok) in buf.chunks_exact_mut(4).zip(chunk) {
            dst.copy_from_slice(&tok.to_le_bytes());
        }
        hasher.update(&buf[..chunk.len() * 4]);
    }
    hasher.digest128().to_le_bytes()
}

#[derive(Clone, Copy, Debug)]
struct PrefixIndexEntry {
    block0_hash: u64,
    prefix_len: usize,
    mid_tok: u32,
    last_tok: u32,
    digest: [u8; 16],
}

#[derive(Clone, Debug)]
struct RecentPromptBlocks {
    block0_hash: u64,
    block_hashes: Vec<u64>,
}

/// Re-exported hazard clamp bounds for live SA tail runtime consumers.
pub(crate) const SA_HAZARD_MIN: f64 = HAZARD_MIN;
pub(crate) const SA_HAZARD_MAX: f64 = HAZARD_MAX;

/// Maximum supported hybrid draft depth (`D_dspark + D_sa <= 15`, `W <= 16`),
/// matching [`super::MAX_INLINE_DRAFTS`].
pub(crate) const MAX_HYBRID_TOTAL_DRAFTS: usize = super::MAX_INLINE_DRAFTS;

/// Configuration for per-rank hybrid `DSpark + Prompt+Self SA` speculation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct HybridSpecConfig {
    /// Number of probabilistic DSpark draft positions (`5` on 1214 split exports).
    pub(crate) dspark_drafts: usize,
    /// Maximum point-mass SA tail positions appended after DSpark (`0`, `6`, or `10`/`11`).
    pub(crate) sa_tail_max_ext: usize,
    /// Minimum suffix match length (`k >= 3`).
    pub(crate) min_match_len: usize,
    /// Per-request sliding-window token cap inside [`PromptSelfSuffixAutomaton`].
    pub(crate) max_window_tokens: usize,
    /// Prior point-mass SA per-token survival probability (calibrated to `0.72`).
    pub(crate) sa_prior_hazard: f32,
}

impl Default for HybridSpecConfig {
    fn default() -> Self {
        Self {
            dspark_drafts: 5,
            sa_tail_max_ext: 10,
            min_match_len: DEFAULT_MIN_MATCH_LEN,
            max_window_tokens: DEFAULT_MAX_WINDOW_TOKENS,
            sa_prior_hazard: 0.72,
        }
    }
}

impl HybridSpecConfig {
    #[inline]
    pub(crate) fn effective_tail_ext(&self) -> usize {
        self.sa_tail_max_ext
            .min(MAX_HYBRID_TOTAL_DRAFTS.saturating_sub(self.dspark_drafts))
    }

    #[inline]
    pub(crate) fn max_total_width(&self) -> usize {
        1 + self.dspark_drafts + self.effective_tail_ext()
    }

    /// Exact H2D staging bytes required for `sa_extension_drafts: int32[B, E]`
    /// and `sa_extension_lengths: int32[B]` (`0 B` extra `DraftProbs` VRAM).
    #[inline]
    pub(crate) fn h2d_staging_bytes(&self, batch: usize) -> usize {
        let ext = self.effective_tail_ext();
        if ext == 0 {
            return 0;
        }
        batch * (ext + 1) * std::mem::size_of::<i32>()
    }
}

/// Additive package-contract summary for a hybrid `DSpark + Point-Mass SA`
/// split verifier graph (matches `up-hyperflare-recipes` `--sa-tail-extension`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HybridVerifyContract {
    /// Probabilistic DSpark drafts stored in `SplitProposalStorage.probabilities`.
    pub(crate) probabilistic_drafts: usize,
    /// Point-mass host-staged SA tail slots (`0 B` in `DraftProbs`).
    pub(crate) sa_tail_slots: usize,
}

impl HybridVerifyContract {
    #[inline]
    pub(crate) const fn total_drafts(&self) -> usize {
        self.probabilistic_drafts + self.sa_tail_slots
    }

    #[inline]
    pub(crate) const fn logical_width(&self) -> usize {
        1 + self.total_drafts()
    }

    #[inline]
    pub(crate) const fn extra_draft_probs_bytes(&self) -> usize {
        0
    }
}

/// Per-slot automaton + censored-MLE SA hazard state, keyed strictly by
/// `(slot, generation)` to prevent cross-request leakage on slot reuse.
#[derive(Clone, Debug)]
struct SlotSuffixEntry {
    generation: u64,
    /// Optional immutable shared-prefix automaton attached in `O(1)` via `Arc`
    /// after exact token-slice verification (never mutated; zero cross-request
    /// leakage).
    shared_prefix: Option<Arc<PromptSelfSuffixAutomaton>>,
    /// Optional immutable `[0..32k]` shared head-prefix automaton attached in
    /// `O(1)` via `Arc` ONLY when `prompt_tokens.len() > max_window_tokens`
    /// (`window_start > 0`), preserving early system-prompt / tool-schema
    /// motifs with zero extra per-lane RAM.
    head_prefix: Option<Arc<PromptSelfSuffixAutomaton>>,
    /// Tenant scope ID (`(auth_token, cache_salt)`) gating read/write access
    /// to [`LaneSuffixTable::fleet_corpora`], or `None` when cross-session
    /// corpus fallback is disabled for this lane (`--deterministic` or
    /// unauthenticated lane on an authenticated boot).
    fleet_scope: Option<u64>,
    /// Mutable per-lane automaton storing either the full short prompt or the
    /// `[prefix_len - 64 ..]` delta tail plus this request's committed outputs.
    sam: PromptSelfSuffixAutomaton,
    hazard: SuffixHazardEstimator,
    /// Centered observed-vs-expected per-lane multiplier relative to the
    /// rank-wide `match_len` bucket baseline (prevents noisy short-match misses
    /// from poisoning verbatim long-match hits on the same request).
    residual: LaneHazardResidual,
}

/// Per-rank table of strictly per-request [`PromptSelfSuffixAutomaton`]
/// instances indexed by physical request slot ID, backed by an immutable
/// per-rank [`SharedPrefixSaCache`] eliminating `1.7–6.6 ms` prompt SA rebuild
/// stalls on Turn-1 shared-prefix siblings and Turn-2+ continuations.
#[derive(Debug)]
pub(crate) struct LaneSuffixTable {
    entries: Vec<Option<SlotSuffixEntry>>,
    max_window_tokens: usize,
    sa_prior_hazard: f32,
    match_len_hazards: MatchLenHazardTable,
    prefix_cache: SharedPrefixSaCache,
    prefix_index: Vec<PrefixIndexEntry>,
    recent_prompts: VecDeque<RecentPromptBlocks>,
    fleet_corpus_enabled: bool,
    fleet_corpus_max_tokens: usize,
    fleet_corpora: Vec<(u64, Option<CacheSalt>, FleetCorpusSa)>,
}

impl Clone for LaneSuffixTable {
    fn clone(&self) -> Self {
        Self {
            entries: self.entries.clone(),
            max_window_tokens: self.max_window_tokens,
            sa_prior_hazard: self.sa_prior_hazard,
            match_len_hazards: self.match_len_hazards,
            prefix_cache: SharedPrefixSaCache::with_token_budget(
                SHARED_PREFIX_CACHE_ENTRIES,
                self.max_window_tokens,
                SHARED_PREFIX_MAX_TOTAL_TOKENS,
            ),
            prefix_index: Vec::new(),
            recent_prompts: VecDeque::new(),
            fleet_corpus_enabled: self.fleet_corpus_enabled,
            fleet_corpus_max_tokens: self.fleet_corpus_max_tokens,
            fleet_corpora: Vec::new(),
        }
    }
}

impl LaneSuffixTable {
    pub(crate) fn new(slot_capacity: usize, cfg: HybridSpecConfig) -> Self {
        Self {
            entries: vec![None; slot_capacity],
            max_window_tokens: cfg.max_window_tokens,
            sa_prior_hazard: cfg.sa_prior_hazard,
            match_len_hazards: MatchLenHazardTable::new(cfg.sa_prior_hazard),
            prefix_cache: SharedPrefixSaCache::with_token_budget(
                SHARED_PREFIX_CACHE_ENTRIES,
                cfg.max_window_tokens,
                SHARED_PREFIX_MAX_TOTAL_TOKENS,
            ),
            prefix_index: Vec::with_capacity(SHARED_PREFIX_CACHE_ENTRIES),
            recent_prompts: VecDeque::with_capacity(RECENT_PROMPT_FINGERPRINTS),
            fleet_corpus_enabled: true,
            fleet_corpus_max_tokens: DEFAULT_FLEET_CORPUS_MAX_TOKENS,
            fleet_corpora: Vec::new(),
        }
    }

    /// Enable or disable tenant-scoped cross-session [`FleetCorpusSa`]
    /// ingestion and fallback queries (disabled unconditionally under
    /// `--deterministic`).
    pub(crate) fn set_fleet_corpus_enabled(&mut self, enabled: bool) {
        self.fleet_corpus_enabled = enabled;
        if !enabled {
            self.fleet_corpora.clear();
        }
    }

    #[cfg(test)]
    pub(crate) fn set_fleet_corpus_max_tokens(&mut self, max_tokens: usize) {
        self.fleet_corpus_max_tokens = max_tokens.max(64);
        self.fleet_corpora.clear();
    }

    #[inline]
    fn fleet_corpus_for_scope(&self, scope: Option<u64>) -> Option<&PromptSelfSuffixAutomaton> {
        if !self.fleet_corpus_enabled {
            return None;
        }
        let scope_id = scope?;
        self.fleet_corpora
            .iter()
            .find(|(id, _, _)| *id == scope_id)
            .and_then(|(_, _, corpus)| (!corpus.is_empty()).then_some(corpus.sam()))
    }

    /// Update the tenant scope attached to an already-seeded `(slot, generation)`.
    #[inline]
    pub(crate) fn set_slot_fleet_scope(
        &mut self,
        slot: usize,
        generation: u64,
        fleet_scope: Option<u64>,
    ) {
        if let Some(Some(entry)) = self.entries.get_mut(slot) {
            if entry.generation == generation {
                entry.fleet_scope = if self.fleet_corpus_enabled {
                    fleet_scope
                } else {
                    None
                };
            }
        }
    }

    /// Ingest a completed committed completion segment into `scope`'s bounded
    /// [`FleetCorpusSa`] sliding window (zero work during active decode steps).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn ingest_fleet_corpus_segment(
        &mut self,
        scope: Option<u64>,
        tokens: &[u32],
    ) -> bool {
        self.ingest_fleet_corpus_segment_with_salt(scope, None, tokens)
    }

    /// Salt-tagged variant of [`Self::ingest_fleet_corpus_segment`] recording
    /// the owning `Option<CacheSalt>` so `DELETE /v1/sessions/{id}` immediately
    /// purges the affected tenant's cross-session corpus.
    pub(crate) fn ingest_fleet_corpus_segment_with_salt(
        &mut self,
        scope: Option<u64>,
        salt: Option<CacheSalt>,
        tokens: &[u32],
    ) -> bool {
        if !self.fleet_corpus_enabled || tokens.len() < FLEET_MIN_INGEST_TOKENS {
            return false;
        }
        let Some(scope_id) = scope else {
            return false;
        };
        if let Some(pos) = self
            .fleet_corpora
            .iter()
            .position(|(id, _, _)| *id == scope_id)
        {
            if pos + 1 < self.fleet_corpora.len() {
                let entry = self.fleet_corpora.remove(pos);
                self.fleet_corpora.push(entry);
            }
            return self
                .fleet_corpora
                .last_mut()
                .is_some_and(|(_, entry_salt, corpus)| {
                    *entry_salt = salt;
                    corpus.ingest_segment(tokens)
                });
        }
        let mut corpus = FleetCorpusSa::new(self.fleet_corpus_max_tokens);
        if !corpus.ingest_segment(tokens) {
            return false;
        }
        if self.fleet_corpora.len() >= FLEET_CORPUS_MAX_SCOPES {
            self.fleet_corpora.remove(0);
        }
        self.fleet_corpora.push((scope_id, salt, corpus));
        true
    }

    /// Purge every [`FleetCorpusSa`] window tagged with `salt` (invoked on
    /// `DELETE /v1/sessions/{id}` so deleted sessions' outputs can never linger
    /// in cross-session speculative drafting). Returns count of purged scopes.
    pub(crate) fn purge_fleet_corpus_for_salt(&mut self, salt: Option<CacheSalt>) -> usize {
        let before = self.fleet_corpora.len();
        self.fleet_corpora
            .retain(|(_, entry_salt, _)| *entry_salt != salt);
        before.saturating_sub(self.fleet_corpora.len())
    }

    /// Live host heap bytes owned by tenant-scoped [`FleetCorpusSa`] windows.
    #[inline]
    pub(crate) fn fleet_corpus_bytes(&self) -> usize {
        self.fleet_corpora
            .iter()
            .map(|(_, _, corpus)| corpus.heap_bytes())
            .sum()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn fleet_corpus_scope_count(&self) -> usize {
        self.fleet_corpora.len()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn match_len_hazard(&self, match_len: usize) -> f64 {
        self.match_len_hazards.hazard_for(match_len)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn match_len_hazard_in_regime(
        &self,
        regime: SaHazardRegime,
        match_len: usize,
    ) -> f64 {
        self.match_len_hazards.hazard_for_regime(regime, match_len)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn consistent_hazard_in_regime(
        &self,
        regime: SaHazardRegime,
        match_len: usize,
        agree_len: u8,
    ) -> f64 {
        self.match_len_hazards
            .consistent_hazard_for_regime(regime, match_len, agree_len)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn diverged_hazard_in_regime(&self, regime: SaHazardRegime) -> f64 {
        self.match_len_hazards.diverged_hazard_for_regime(regime)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn immediate_diverged_hazard_in_regime(&self, regime: SaHazardRegime) -> f64 {
        self.match_len_hazards
            .diverged_hazard_for_regime_with_agree(regime, 0)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn recency_multiplier_in_regime(
        &self,
        regime: SaHazardRegime,
        near_recency: bool,
    ) -> f64 {
        self.match_len_hazards
            .recency_multiplier(regime, near_recency)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn prefix_cache_stats(&self) -> (usize, u64, u64, u64) {
        self.prefix_cache.stats()
    }

    fn ensure_capacity(&mut self, slot: usize) {
        if slot >= self.entries.len() {
            self.entries.resize(slot + 1, None);
        }
    }

    /// Select the bounded suffix window of `prompt_tokens` to index in the
    /// suffix automaton together with its starting offset inside `prompt_tokens`.
    ///
    /// Prompts `<= max_window_tokens` are indexed in full from offset `0`.
    /// Longer prompts (`> 256k` in live multi-turn agent sessions) align the
    /// window origin upward to a fixed block-aligned stride (`max_window / 4`,
    /// e.g. `65,536` for `262,144`) so consecutive growing turns share the exact
    /// same window origin and hit [`SharedPrefixSaCache`] in O(1) instead of
    /// shifting `len - max_window` and rebuilding `256k` SAM tokens on every turn.
    #[inline]
    fn aligned_prompt_window_with_start(
        prompt_tokens: &[u32],
        max_window_tokens: usize,
    ) -> (&[u32], usize) {
        if prompt_tokens.len() <= max_window_tokens {
            return (prompt_tokens, 0);
        }
        let raw_start = prompt_tokens.len() - max_window_tokens;
        let quarter = max_window_tokens / 4;
        if quarter < SHARED_PREFIX_BLOCK_TOKENS {
            return (&prompt_tokens[raw_start..], raw_start);
        }
        let stride = (quarter / SHARED_PREFIX_BLOCK_TOKENS) * SHARED_PREFIX_BLOCK_TOKENS;
        let aligned_start = raw_start.div_ceil(stride).saturating_mul(stride);
        (&prompt_tokens[aligned_start..], aligned_start)
    }

    #[cfg(test)]
    #[inline]
    fn aligned_prompt_window(prompt_tokens: &[u32], max_window_tokens: usize) -> &[u32] {
        Self::aligned_prompt_window_with_start(prompt_tokens, max_window_tokens).0
    }

    /// Resolve or populate an immutable `[0..head_len]` head-prefix automaton
    /// (`head_len <= DEFAULT_SHARED_HEAD_PREFIX_TOKENS`, block-aligned to `512`)
    /// when a prompt exceeds `max_window_tokens` (`window_start > 0`).
    ///
    /// Reuses `self.prefix_cache` with exact byte-for-byte slice verification so
    /// sibling sessions and multi-turn continuations share a single `Arc` with
    /// zero extra per-lane RAM and zero hash-collision cross-request leakage.
    fn resolve_shared_head_prefix(
        &mut self,
        prompt_tokens: &[u32],
        window_start: usize,
    ) -> Option<Arc<PromptSelfSuffixAutomaton>> {
        if window_start < SHARED_PREFIX_MIN_TOKENS {
            return None;
        }
        // Pin head length to `min(32k, max_window / 4)` (`32,768` at default
        // `256k` window) so `head_prefix` stays invariant across every
        // subsequent stride step (`window_start = stride, 2*stride, ...`) and
        // never rebuilds as a long session grows further.
        let head_cap = DEFAULT_SHARED_HEAD_PREFIX_TOKENS.min(self.max_window_tokens / 4);
        let raw_head_len = window_start.min(head_cap);
        let head_len = (raw_head_len / SHARED_PREFIX_BLOCK_TOKENS) * SHARED_PREFIX_BLOCK_TOKENS;
        if head_len < SHARED_PREFIX_MIN_TOKENS {
            return None;
        }
        let head_slice = &prompt_tokens[..head_len];
        let digest = hash_tokens_128(head_slice);
        let shared = self.prefix_cache.get_or_build(digest, head_slice)?;
        if shared.tokens() != head_slice {
            return None;
        }
        Some(shared)
    }

    /// Block-aligned proportional promotion delta threshold for a cached prefix
    /// of length `prefix_len`: keeps `2,048` (`4 * 512`) for short prompts
    /// (`<= 16k`) and scales as `prefix_len / 8` rounded down to `512`-token
    /// blocks for `32k..128k` sessions (`4k` at `32k`, `8k` at `64k`, `16k` at
    /// `128k`), keeping amortized multi-turn promotion cost `O(N)` instead of
    /// `O(N^2)` and cutting cache churn `3-4x` on long-context sessions.
    #[inline]
    pub(super) fn promote_delta_threshold(prefix_len: usize) -> usize {
        let scaled = ((prefix_len / 8) / SHARED_PREFIX_BLOCK_TOKENS) * SHARED_PREFIX_BLOCK_TOKENS;
        SHARED_PREFIX_PROMOTE_DELTA_TOKENS.max(scaled)
    }

    #[inline]
    fn record_recent_prompt(&mut self, block0_hash: u64, blocks: Vec<u64>) {
        if self.recent_prompts.len() >= RECENT_PROMPT_FINGERPRINTS {
            self.recent_prompts.pop_front();
        }
        self.recent_prompts.push_back(RecentPromptBlocks {
            block0_hash,
            block_hashes: blocks,
        });
    }

    /// Resolve or populate an immutable shared-prefix automaton for `window`
    /// (`SHARED_PREFIX_MIN_TOKENS <= window.len() <= max_window_tokens`).
    ///
    /// Returns `(shared_arc, prefix_len)` where `shared_arc.tokens() ==
    /// &window[..prefix_len]` is verified byte-for-byte before attachment,
    /// guaranteeing zero hash-collision cross-request leakage.
    fn resolve_shared_prefix(
        &mut self,
        window: &[u32],
    ) -> Option<(Arc<PromptSelfSuffixAutomaton>, usize)> {
        if window.len() < SHARED_PREFIX_MIN_TOKENS {
            return None;
        }
        let block0_hash = hash_tokens_64(&window[..SHARED_PREFIX_BLOCK_TOKENS]);

        // 1. Check cached shared prefixes longest-first using O(1) metadata
        //    filters `(block0_hash, mid_tok, last_tok)` before hashing.
        let mut best_match: Option<(usize, Arc<PromptSelfSuffixAutomaton>, usize)> = None;
        let mut stale_indices = [0usize; SHARED_PREFIX_CACHE_ENTRIES];
        let mut stale_count = 0usize;
        let mut candidates = [0usize; SHARED_PREFIX_CACHE_ENTRIES];
        let mut cand_count = 0usize;
        for (idx, meta) in self.prefix_index.iter().enumerate() {
            if meta.block0_hash == block0_hash
                && meta.prefix_len <= window.len()
                && window[meta.prefix_len / 2] == meta.mid_tok
                && window[meta.prefix_len - 1] == meta.last_tok
                && cand_count < candidates.len()
            {
                candidates[cand_count] = idx;
                cand_count += 1;
            }
        }
        candidates[..cand_count].sort_unstable_by(|&a, &b| {
            self.prefix_index[b]
                .prefix_len
                .cmp(&self.prefix_index[a].prefix_len)
        });
        for &idx in &candidates[..cand_count] {
            let meta = self.prefix_index[idx];
            let digest = hash_tokens_128(&window[..meta.prefix_len]);
            if digest != meta.digest {
                continue;
            }
            if let Some(shared) = self.prefix_cache.get(digest) {
                if shared.tokens() == &window[..meta.prefix_len] {
                    best_match = Some((idx, shared, meta.prefix_len));
                    break;
                }
            } else if stale_count < stale_indices.len() {
                stale_indices[stale_count] = idx;
                stale_count += 1;
            }
        }
        if let Some((mut hit_idx, shared, prefix_len)) = best_match {
            if stale_count > 0 {
                stale_indices[..stale_count].sort_unstable();
                for &idx in stale_indices[..stale_count].iter().rev() {
                    let last = self.prefix_index.len() - 1;
                    self.prefix_index.swap_remove(idx);
                    if hit_idx == last {
                        hit_idx = idx;
                    }
                }
            }
            if hit_idx + 1 < self.prefix_index.len() {
                let entry = self.prefix_index.remove(hit_idx);
                self.prefix_index.push(entry);
            }
            // 2nd-hit multi-turn / replica long-delta promotion: when an entry
            // matches a shorter Turn-1 prefix but carries an uncached
            // continuation `>= promote_delta_threshold(prefix_len)`, check
            // `recent_prompts` for a shared longer prefix before promoting so
            // single-use tails never bloat the cache and `64k..128k` sessions
            // amortize `O(prefix_len)` promotions cleanly over `prefix_len / 8`
            // new tokens.
            let promote_thresh = Self::promote_delta_threshold(prefix_len);
            if window.len().saturating_sub(prefix_len) >= promote_thresh {
                let num_blocks = window.len() / SHARED_PREFIX_BLOCK_TOKENS;
                let mut window_blocks: Option<Vec<u64>> = None;
                let mut common_blocks = 0usize;
                for recent in &self.recent_prompts {
                    if recent.block0_hash != block0_hash {
                        continue;
                    }
                    let blocks = window_blocks.get_or_insert_with(|| {
                        let mut v = Vec::with_capacity(num_blocks);
                        v.push(block0_hash);
                        for b in 1..num_blocks {
                            let start = b * SHARED_PREFIX_BLOCK_TOKENS;
                            v.push(hash_tokens_64(
                                &window[start..start + SHARED_PREFIX_BLOCK_TOKENS],
                            ));
                        }
                        v
                    });
                    let mut matched = 1usize;
                    let limit = blocks.len().min(recent.block_hashes.len());
                    while matched < limit && blocks[matched] == recent.block_hashes[matched] {
                        matched += 1;
                    }
                    if matched > common_blocks {
                        common_blocks = matched;
                    }
                }
                let promoted_len = common_blocks * SHARED_PREFIX_BLOCK_TOKENS;
                if promoted_len >= prefix_len.saturating_add(promote_thresh) {
                    let prefix_slice = &window[..promoted_len];
                    let digest = hash_tokens_128(prefix_slice);
                    if let Some(longer) = self.prefix_cache.get_or_extend_from(
                        digest,
                        &shared,
                        &prefix_slice[prefix_len..],
                    ) {
                        if longer.tokens() == prefix_slice {
                            if !self.prefix_index.iter().any(|e| e.digest == digest) {
                                if self.prefix_index.len() >= SHARED_PREFIX_CACHE_ENTRIES {
                                    self.prefix_index.remove(0);
                                }
                                self.prefix_index.push(PrefixIndexEntry {
                                    block0_hash,
                                    prefix_len: promoted_len,
                                    mid_tok: prefix_slice[promoted_len / 2],
                                    last_tok: prefix_slice[promoted_len - 1],
                                    digest,
                                });
                            }
                            if window.len().saturating_sub(promoted_len)
                                >= Self::promote_delta_threshold(promoted_len)
                                && num_blocks >= 2
                            {
                                if let Some(blocks) = window_blocks {
                                    self.record_recent_prompt(block0_hash, blocks);
                                }
                            }
                            return Some((longer, promoted_len));
                        }
                    }
                } else if num_blocks >= 2 {
                    let blocks = window_blocks.unwrap_or_else(|| {
                        let mut v = Vec::with_capacity(num_blocks);
                        v.push(block0_hash);
                        for b in 1..num_blocks {
                            let start = b * SHARED_PREFIX_BLOCK_TOKENS;
                            v.push(hash_tokens_64(
                                &window[start..start + SHARED_PREFIX_BLOCK_TOKENS],
                            ));
                        }
                        v
                    });
                    self.record_recent_prompt(block0_hash, blocks);
                }
            }
            return Some((shared, prefix_len));
        }
        if stale_count > 0 {
            stale_indices[..stale_count].sort_unstable();
            for &idx in stale_indices[..stale_count].iter().rev() {
                self.prefix_index.swap_remove(idx);
            }
        }

        // 2. Cache miss: check recent cold prompt block fingerprints to
        //    auto-discover exact common block-aligned prefixes across
        //    heterogeneous siblings (`[repo + task A]` vs `[repo + task B]`).
        let num_blocks = window.len() / SHARED_PREFIX_BLOCK_TOKENS;
        let mut window_blocks: Option<Vec<u64>> = None;
        let mut common_blocks = 0usize;
        for recent in &self.recent_prompts {
            if recent.block0_hash != block0_hash {
                continue;
            }
            let blocks = window_blocks.get_or_insert_with(|| {
                let mut v = Vec::with_capacity(num_blocks);
                v.push(block0_hash);
                for b in 1..num_blocks {
                    let start = b * SHARED_PREFIX_BLOCK_TOKENS;
                    v.push(hash_tokens_64(
                        &window[start..start + SHARED_PREFIX_BLOCK_TOKENS],
                    ));
                }
                v
            });
            let mut matched = 1usize;
            let limit = blocks.len().min(recent.block_hashes.len());
            while matched < limit && blocks[matched] == recent.block_hashes[matched] {
                matched += 1;
            }
            if matched > common_blocks {
                common_blocks = matched;
            }
        }

        let cache_len = if common_blocks >= 1 {
            common_blocks * SHARED_PREFIX_BLOCK_TOKENS
        } else {
            num_blocks * SHARED_PREFIX_BLOCK_TOKENS
        };
        let prefix_slice = &window[..cache_len];
        let digest = hash_tokens_128(prefix_slice);
        let shared = self.prefix_cache.get_or_build(digest, prefix_slice)?;
        if shared.tokens() != prefix_slice {
            return None;
        }
        if !self.prefix_index.iter().any(|e| e.digest == digest) {
            if self.prefix_index.len() >= SHARED_PREFIX_CACHE_ENTRIES {
                self.prefix_index.remove(0);
            }
            self.prefix_index.push(PrefixIndexEntry {
                block0_hash,
                prefix_len: cache_len,
                mid_tok: prefix_slice[cache_len / 2],
                last_tok: prefix_slice[cache_len - 1],
                digest,
            });
        }
        if num_blocks >= 2
            && (common_blocks == 0
                || window.len().saturating_sub(cache_len)
                    >= Self::promote_delta_threshold(cache_len))
        {
            let blocks = window_blocks.unwrap_or_else(|| {
                let mut v = Vec::with_capacity(num_blocks);
                v.push(block0_hash);
                for b in 1..num_blocks {
                    let start = b * SHARED_PREFIX_BLOCK_TOKENS;
                    v.push(hash_tokens_64(
                        &window[start..start + SHARED_PREFIX_BLOCK_TOKENS],
                    ));
                }
                v
            });
            self.record_recent_prompt(block0_hash, blocks);
        }
        Some((shared, cache_len))
    }

    /// Initialize or reset `slot` for a new request `generation` with its
    /// committed prompt tokens. Long prompts (`>= 512` tokens) automatically
    /// attach an immutable shared-prefix automaton in `O(1)` on Turn-1 sibling
    /// or Turn-2+ hits and seed only the `[prefix_len - 64 ..]` delta tail;
    /// prompts exceeding `max_window_tokens` additionally retain their shared
    /// `[0..32k]` head prefix via `Arc` (`0 B` extra per-lane RAM).
    /// Unscoped entry point fails closed (`fleet_scope = None`) so callers that
    /// have not proved `(auth_token, cache_salt)` tenant isolation can never
    /// accidentally read or pollute a shared corpus scope.
    pub(crate) fn seed_prompt(&mut self, slot: usize, generation: u64, prompt_tokens: &[u32]) {
        self.seed_prompt_with_scope(slot, generation, prompt_tokens, None);
    }

    /// Initialize or reset `slot` for a new request `generation` with its
    /// committed prompt tokens and tenant-isolated [`FleetCorpusSa`] scope.
    pub(crate) fn seed_prompt_with_scope(
        &mut self,
        slot: usize,
        generation: u64,
        prompt_tokens: &[u32],
        fleet_scope: Option<u64>,
    ) {
        self.ensure_capacity(slot);
        let eff_scope = if self.fleet_corpus_enabled {
            fleet_scope
        } else {
            None
        };
        let (window, window_start) =
            Self::aligned_prompt_window_with_start(prompt_tokens, self.max_window_tokens);
        let head_prefix = if window_start > 0 {
            self.resolve_shared_head_prefix(prompt_tokens, window_start)
        } else {
            None
        };
        let (shared_prefix, local_seed) =
            if let Some((shared, prefix_len)) = self.resolve_shared_prefix(window) {
                let tail_start = prefix_len.saturating_sub(SHARED_PREFIX_OVERLAP_TOKENS);
                (Some(shared), &window[tail_start..])
            } else {
                (None, window)
            };
        match self.entries[slot] {
            Some(ref mut entry) => {
                entry.generation = generation;
                entry.shared_prefix = shared_prefix;
                entry.head_prefix = head_prefix;
                entry.fleet_scope = eff_scope;
                let retain_bytes = SLOT_SAM_MAX_RETAIN_BYTES.max(
                    local_seed
                        .len()
                        .saturating_mul(SLOT_SAM_RESEED_RETAIN_BYTES_PER_TOKEN),
                );
                entry.sam.clear_and_shrink_if_oversized(retain_bytes);
                entry.sam.extend_slice(local_seed);
                entry.hazard.reset();
                entry.residual.reset();
            }
            None => {
                self.entries[slot] = Some(SlotSuffixEntry {
                    generation,
                    shared_prefix,
                    head_prefix,
                    fleet_scope: eff_scope,
                    sam: PromptSelfSuffixAutomaton::from_prompt(local_seed, self.max_window_tokens),
                    hazard: SuffixHazardEstimator::new(0.80, 4.0, self.sa_prior_hazard),
                    residual: LaneHazardResidual::default(),
                });
            }
        }
    }

    /// Append newly committed tokens (`<think>` or content) to `slot` and update
    /// its SA hazard estimator if verification reached the SA tail.
    pub(crate) fn observe_commit(
        &mut self,
        slot: usize,
        generation: u64,
        committed_tokens: &[u32],
        dspark_offered: usize,
        sa_offered: usize,
        total_accepted: usize,
    ) {
        self.observe_commit_with_match_len(
            slot,
            generation,
            committed_tokens,
            dspark_offered,
            sa_offered,
            total_accepted,
            0,
        );
    }

    /// Append newly committed tokens to `slot` and attribute any verified SA
    /// tail outcome to both the rank-wide `Prose` `match_len` bucket
    /// Censored-MLE and this lane's centered observed-vs-expected residual.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_commit_with_match_len(
        &mut self,
        slot: usize,
        generation: u64,
        committed_tokens: &[u32],
        dspark_offered: usize,
        sa_offered: usize,
        total_accepted: usize,
        match_len: usize,
    ) {
        self.observe_commit_with_match_len_in_regime(
            slot,
            generation,
            committed_tokens,
            dspark_offered,
            sa_offered,
            total_accepted,
            match_len,
            SaHazardRegime::Prose,
        );
    }

    /// Append newly committed tokens to `slot` and attribute any verified SA
    /// tail outcome to both the rank-wide `(regime, match_len)` bucket
    /// Censored-MLE and this lane's centered observed-vs-expected residual.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_commit_with_match_len_in_regime(
        &mut self,
        slot: usize,
        generation: u64,
        committed_tokens: &[u32],
        dspark_offered: usize,
        sa_offered: usize,
        total_accepted: usize,
        match_len: usize,
        regime: SaHazardRegime,
    ) {
        self.observe_commit_with_consistency_in_regime(
            slot,
            generation,
            committed_tokens,
            dspark_offered,
            sa_offered,
            total_accepted,
            match_len,
            SUFFIX_AGREE_SINGLE,
            regime,
        );
    }

    /// Append newly committed tokens to `slot` and attribute any verified SA
    /// tail outcome with 4-class consistency Censored-MLE separation around
    /// `agree_len` without altering recency residuals.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_commit_with_consistency_in_regime(
        &mut self,
        slot: usize,
        generation: u64,
        committed_tokens: &[u32],
        dspark_offered: usize,
        sa_offered: usize,
        total_accepted: usize,
        match_len: usize,
        agree_len: u8,
        regime: SaHazardRegime,
    ) {
        self.observe_commit_with_consistency_opt_recency(
            slot,
            generation,
            committed_tokens,
            dspark_offered,
            sa_offered,
            total_accepted,
            match_len,
            agree_len,
            None,
            regime,
        );
    }

    /// Append newly committed tokens to `slot` and attribute any verified SA
    /// tail outcome with 4-class consistency Censored-MLE separation around
    /// `agree_len` and centered per-regime immediate-recency residual tracking.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_commit_with_consistency_and_recency_in_regime(
        &mut self,
        slot: usize,
        generation: u64,
        committed_tokens: &[u32],
        dspark_offered: usize,
        sa_offered: usize,
        total_accepted: usize,
        match_len: usize,
        agree_len: u8,
        near_recency: bool,
        regime: SaHazardRegime,
    ) {
        self.observe_commit_with_consistency_opt_recency(
            slot,
            generation,
            committed_tokens,
            dspark_offered,
            sa_offered,
            total_accepted,
            match_len,
            agree_len,
            Some(near_recency),
            regime,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn observe_commit_with_consistency_opt_recency(
        &mut self,
        slot: usize,
        generation: u64,
        committed_tokens: &[u32],
        dspark_offered: usize,
        sa_offered: usize,
        total_accepted: usize,
        match_len: usize,
        agree_len: u8,
        near_recency: Option<bool>,
        regime: SaHazardRegime,
    ) {
        if let Some(Some(entry)) = self.entries.get_mut(slot) {
            if entry.generation != generation {
                return;
            }
            entry.sam.extend_slice(committed_tokens);
            let rec_mult = near_recency.map_or(1.0, |near| {
                self.match_len_hazards.recency_multiplier(regime, near)
            });
            let cons_h = (self
                .match_len_hazards
                .consistent_hazard_for_regime(regime, match_len, agree_len)
                * rec_mult)
                .clamp(HAZARD_MIN, HAZARD_MAX);
            let div_h = (self
                .match_len_hazards
                .diverged_hazard_for_regime_with_agree(regime, agree_len)
                * rec_mult)
                .clamp(HAZARD_MIN, HAZARD_MAX)
                .min(cons_h);
            entry
                .hazard
                .observe_after_dspark(dspark_offered, sa_offered, total_accepted);
            entry.residual.observe_after_dspark_two_stage(
                cons_h,
                div_h,
                agree_len,
                dspark_offered,
                sa_offered,
                total_accepted,
            );
            if match_len > 0 {
                if let Some(near) = near_recency {
                    self.match_len_hazards
                        .observe_after_dspark_with_consistency_and_recency_in_regime(
                            regime,
                            match_len,
                            agree_len,
                            near,
                            dspark_offered,
                            sa_offered,
                            total_accepted,
                        );
                } else {
                    self.match_len_hazards
                        .observe_after_dspark_with_consistency_in_regime(
                            regime,
                            match_len,
                            agree_len,
                            dspark_offered,
                            sa_offered,
                            total_accepted,
                        );
                }
            }
        }
    }

    /// Clear `slot` when a request departs, releasing its shared-prefix `Arc`
    /// references immediately and shrinking oversized (`> SLOT_SAM_MAX_RETAIN_BYTES`)
    /// per-slot SAM buffers while keeping steady small-delta buffers for
    /// zero-malloc reuse.
    pub(crate) fn release_slot(&mut self, slot: usize, generation: u64) {
        if let Some(Some(entry)) = self.entries.get_mut(slot) {
            if entry.generation == generation {
                entry.generation = u64::MAX;
                entry.shared_prefix = None;
                entry.head_prefix = None;
                entry.fleet_scope = None;
                entry
                    .sam
                    .clear_and_shrink_if_oversized(SLOT_SAM_MAX_RETAIN_BYTES);
                entry.hazard.reset();
                entry.residual.reset();
            }
        }
    }

    /// Tracked host bytes owned by this rank's [`SharedPrefixSaCache`].
    #[inline]
    pub(crate) fn prefix_cache_bytes(&self) -> usize {
        self.prefix_cache.total_bytes()
    }

    /// Live heap bytes owned by mutable per-slot `SlotSuffixEntry::sam`
    /// buffers across all slots in this rank's table.
    #[inline]
    pub(crate) fn slot_table_bytes(&self) -> usize {
        self.entries
            .iter()
            .filter_map(|slot| slot.as_ref())
            .map(|entry| entry.sam.heap_bytes())
            .sum()
    }

    /// Append committed tokens to an already-seeded `(slot, generation)` entry
    /// without altering the SA hazard estimator (used when lazily catching up
    /// output tokens produced by non-SA rounds).
    pub(crate) fn extend_tokens(&mut self, slot: usize, generation: u64, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        if let Some(Some(entry)) = self.entries.get_mut(slot) {
            if entry.generation == generation {
                entry.sam.extend_slice(tokens);
            }
        }
    }

    /// Zero-allocation dual-source strictly causal SA tail query across both
    /// the lane's mutable `local_sa` and its optional immutable `shared_prefix`
    /// automaton in `SaHazardRegime::Prose`.
    #[inline]
    pub(crate) fn query_candidate_inline_for_slot(
        &self,
        slot: usize,
        generation: u64,
        dspark_drafts: &[u32],
        max_ext: usize,
        min_match_len: usize,
    ) -> Option<(InlineSuffixExtension, f64)> {
        self.query_candidate_inline_for_slot_in_regime(
            slot,
            generation,
            dspark_drafts,
            max_ext,
            min_match_len,
            SaHazardRegime::Prose,
        )
    }

    /// Zero-allocation dual-source strictly causal SA tail query across both
    /// the lane's mutable `local_sa` and its optional immutable `shared_prefix`
    /// automaton, returning `(InlineSuffixExtension, clamped_sa_hazard)` priced
    /// by the rank-wide `(regime, match_len)` bucket hazard modulated by the
    /// lane's centered observed-vs-expected residual.
    #[inline]
    pub(crate) fn query_candidate_inline_for_slot_in_regime(
        &self,
        slot: usize,
        generation: u64,
        dspark_drafts: &[u32],
        max_ext: usize,
        min_match_len: usize,
        regime: SaHazardRegime,
    ) -> Option<(InlineSuffixExtension, f64)> {
        let (ext, h_cons, _) = self.query_candidate_with_hazards_in_regime(
            slot,
            generation,
            dspark_drafts,
            max_ext,
            min_match_len,
            regime,
        )?;
        Some((ext, h_cons))
    }

    #[inline]
    fn price_extension_for_entry(
        &self,
        entry: &SlotSuffixEntry,
        mut ext: InlineSuffixExtension,
        source: BatchSaSource,
        regime: SaHazardRegime,
    ) -> (InlineSuffixExtension, f64, f64, SaHazardRegime) {
        let eff_regime = match source {
            BatchSaSource::Local => regime,
            BatchSaSource::SharedPrefix => {
                let local_extra =
                    u32::try_from(entry.sam.len().saturating_sub(SHARED_PREFIX_OVERLAP_TOKENS))
                        .unwrap_or(u32::MAX);
                ext.recency_distance = ext.recency_distance.saturating_add(local_extra);
                regime
            }
            BatchSaSource::HeadPrefix => {
                // Early `[0..32k]` prompt head sits strictly before the active
                // tail window (`window_start >= 512` / `64k`), never inside
                // immediate recency (`<= 256` tokens).
                ext.recency_distance = u32::MAX;
                regime
            }
            BatchSaSource::FleetCorpus => {
                // Cross-session corpus hits sit outside the lane's own context
                // and calibrate strictly under `SaHazardRegime::FleetCorpus`.
                ext.recency_distance = u32::MAX;
                SaHazardRegime::FleetCorpus
            }
        };
        let near_recency = ext.recency_distance <= SA_IMMEDIATE_RECENCY_TOKENS;
        let rec_mult = self
            .match_len_hazards
            .recency_multiplier(eff_regime, near_recency);
        let cons_bucket = (self.match_len_hazards.consistent_hazard_for_regime(
            eff_regime,
            usize::from(ext.match_len),
            ext.agree_len,
        ) * rec_mult)
            .clamp(HAZARD_MIN, HAZARD_MAX);
        let div_bucket = (self
            .match_len_hazards
            .diverged_hazard_for_regime_with_agree(eff_regime, ext.agree_len)
            * rec_mult)
            .clamp(HAZARD_MIN, HAZARD_MAX);
        let h_cons = entry
            .residual
            .combined_hazard(cons_bucket)
            .clamp(HAZARD_MIN, HAZARD_MAX);
        let h_div = entry
            .residual
            .combined_hazard(div_bucket)
            .clamp(HAZARD_MIN, HAZARD_MAX)
            .min(h_cons);
        (ext, h_cons, h_div, eff_regime)
    }

    /// Zero-allocation multi-source strictly causal SA tail query across
    /// `local_sa`, optional `shared_prefix`, optional `[0..32k]` `head_prefix`,
    /// and optional tenant-scoped `fleet_corpus`, returning
    /// `(InlineSuffixExtension, h_consistent, h_diverged)`.
    #[inline]
    pub(crate) fn query_candidate_with_hazards_in_regime(
        &self,
        slot: usize,
        generation: u64,
        dspark_drafts: &[u32],
        max_ext: usize,
        min_match_len: usize,
        regime: SaHazardRegime,
    ) -> Option<(InlineSuffixExtension, f64, f64)> {
        let (ext, h_cons, h_div, _) = self.query_candidate_with_hazards_and_regime_in_regime(
            slot,
            generation,
            dspark_drafts,
            max_ext,
            min_match_len,
            regime,
        )?;
        Some((ext, h_cons, h_div))
    }

    /// Variant of [`Self::query_candidate_with_hazards_in_regime`] that also
    /// returns the effective [`SaHazardRegime`] used to price the winning
    /// source (`SaHazardRegime::FleetCorpus` when the cross-session corpus won)
    /// so post-commit calibration attributes outcomes to the exact regime.
    #[inline]
    pub(crate) fn query_candidate_with_hazards_and_regime_in_regime(
        &self,
        slot: usize,
        generation: u64,
        dspark_drafts: &[u32],
        max_ext: usize,
        min_match_len: usize,
        regime: SaHazardRegime,
    ) -> Option<(InlineSuffixExtension, f64, f64, SaHazardRegime)> {
        if max_ext == 0 || dspark_drafts.is_empty() {
            return None;
        }
        let entry = self.entries.get(slot)?.as_ref()?;
        if entry.generation != generation {
            return None;
        }
        let (ext, source) = query_multi_source_with_corpus_inline_consistent(
            &entry.sam,
            entry.shared_prefix.as_deref(),
            entry.head_prefix.as_deref(),
            self.fleet_corpus_for_scope(entry.fleet_scope),
            dspark_drafts,
            max_ext,
            min_match_len,
        );
        if ext.is_empty() {
            return None;
        }
        Some(self.price_extension_for_entry(entry, ext, source, regime))
    }

    /// Batched multi-source SA tail query using dense 16-way interleaved MLP
    /// across all active lanes in a Wide or Narrow wave (`100%` bit-for-bit
    /// identical to calling [`Self::query_candidate_with_hazards_in_regime`]
    /// per lane, with zero `unsafe`, zero threads, and zero heap allocations).
    pub(crate) fn query_batch_with_hazards_in_regime(
        &self,
        lanes: &[BatchSaLaneQuery<'_>],
        out: &mut [Option<(InlineSuffixExtension, f64, f64)>],
    ) {
        let n = lanes.len();
        debug_assert!(out.len() >= n);
        if n == 0 {
            return;
        }
        if n == 1 {
            let l = lanes[0];
            out[0] = self.query_candidate_with_hazards_in_regime(
                l.slot,
                l.generation,
                l.dspark_drafts,
                l.max_ext,
                l.min_match_len,
                l.regime,
            );
            return;
        }
        const SMALL_TILE: usize = 32;
        if n <= SMALL_TILE {
            let mut full = [None; SMALL_TILE];
            self.query_batch_tile::<SMALL_TILE>(lanes, &mut full[..n]);
            for (dst, src) in out[..n].iter_mut().zip(&full[..n]) {
                *dst = src.map(|(e, c, d, _)| (e, c, d));
            }
        } else {
            let mut full = [None; INLINE_HYBRID_LANES];
            let mut offset = 0usize;
            while offset < n {
                let chunk = (n - offset).min(INLINE_HYBRID_LANES);
                self.query_batch_tile::<INLINE_HYBRID_LANES>(
                    &lanes[offset..offset + chunk],
                    &mut full[..chunk],
                );
                for (dst, src) in out[offset..offset + chunk].iter_mut().zip(&full[..chunk]) {
                    *dst = src.map(|(e, c, d, _)| (e, c, d));
                }
                offset += chunk;
            }
        }
    }

    /// Batched multi-source SA tail query returning each lane's effective
    /// [`SaHazardRegime`] alongside `(extension, h_consistent, h_diverged)`.
    pub(crate) fn query_batch_with_hazards_and_regime_in_regime(
        &self,
        lanes: &[BatchSaLaneQuery<'_>],
        out: &mut [Option<(InlineSuffixExtension, f64, f64, SaHazardRegime)>],
    ) {
        let n = lanes.len();
        debug_assert!(out.len() >= n);
        if n == 0 {
            return;
        }
        if n == 1 {
            let l = lanes[0];
            out[0] = self.query_candidate_with_hazards_and_regime_in_regime(
                l.slot,
                l.generation,
                l.dspark_drafts,
                l.max_ext,
                l.min_match_len,
                l.regime,
            );
            return;
        }
        const SMALL_TILE: usize = 32;
        if n <= SMALL_TILE {
            self.query_batch_tile::<SMALL_TILE>(lanes, &mut out[..n]);
        } else {
            let mut offset = 0usize;
            while offset < n {
                let chunk = (n - offset).min(INLINE_HYBRID_LANES);
                self.query_batch_tile::<INLINE_HYBRID_LANES>(
                    &lanes[offset..offset + chunk],
                    &mut out[offset..offset + chunk],
                );
                offset += chunk;
            }
        }
    }

    fn query_batch_tile<const CAP: usize>(
        &self,
        lanes: &[BatchSaLaneQuery<'_>],
        out: &mut [Option<(InlineSuffixExtension, f64, f64, SaHazardRegime)>],
    ) {
        let n = lanes.len();
        debug_assert!(n <= CAP);
        for slot in out.iter_mut() {
            *slot = None;
        }
        let first_sam = lanes.iter().find_map(|l| {
            if l.max_ext == 0 || l.dspark_drafts.is_empty() {
                return None;
            }
            let entry = self.entries.get(l.slot)?.as_ref()?;
            (entry.generation == l.generation).then_some(&entry.sam)
        });
        let Some(seed_sam) = first_sam else {
            return;
        };

        let mut queries = [BatchSaQuery {
            local: seed_sam,
            shared: None,
            head: None,
            corpus: None,
            dspark_drafts: &[],
            max_ext: 0,
            min_match_len: 1,
        }; CAP];
        let mut lane_indices = [0u16; CAP];
        let mut active = 0usize;
        for (i, l) in lanes.iter().enumerate() {
            if l.max_ext == 0 || l.dspark_drafts.is_empty() {
                continue;
            }
            let Some(Some(entry)) = self.entries.get(l.slot) else {
                continue;
            };
            if entry.generation != l.generation {
                continue;
            }
            queries[active] = BatchSaQuery {
                local: &entry.sam,
                shared: entry.shared_prefix.as_deref(),
                head: entry.head_prefix.as_deref(),
                corpus: self.fleet_corpus_for_scope(entry.fleet_scope),
                dspark_drafts: l.dspark_drafts,
                max_ext: l.max_ext,
                min_match_len: l.min_match_len,
            };
            lane_indices[active] = i as u16;
            active += 1;
        }
        if active == 0 {
            return;
        }
        let mut raw_out = [(InlineSuffixExtension::default(), BatchSaSource::Local); CAP];
        query_batch_multi_source_inline_consistent(&queries[..active], &mut raw_out[..active]);
        for k in 0..active {
            let (ext, source) = raw_out[k];
            if ext.is_empty() {
                continue;
            }
            let li = usize::from(lane_indices[k]);
            let l = lanes[li];
            if let Some(Some(entry)) = self.entries.get(l.slot) {
                out[li] = Some(self.price_extension_for_entry(entry, ext, source, l.regime));
            }
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn head_prefix_arc(
        &self,
        slot: usize,
        generation: u64,
    ) -> Option<&Arc<PromptSelfSuffixAutomaton>> {
        let entry = self.entries.get(slot)?.as_ref()?;
        (entry.generation == generation)
            .then_some(entry.head_prefix.as_ref())
            .flatten()
    }

    /// Query a strictly causal SA tail continuation after `dspark_drafts` and
    /// return `(extension, clamped_sa_hazard)` for `(slot, generation)`.
    #[cfg(test)]
    #[inline]
    pub(crate) fn query_candidate_for_slot(
        &self,
        slot: usize,
        generation: u64,
        dspark_drafts: &[u32],
        max_ext: usize,
        min_match_len: usize,
    ) -> Option<(SuffixExtension, f64)> {
        let (ext, h_sa) = self.query_candidate_inline_for_slot(
            slot,
            generation,
            dspark_drafts,
            max_ext,
            min_match_len,
        )?;
        Some((ext.to_owned_extension(), h_sa))
    }

    /// Compute this slot's calibrated SA hazard for a `Prose` suffix match of
    /// length `match_len`.
    #[inline]
    pub(crate) fn hazard_for_match(
        &self,
        slot: usize,
        generation: u64,
        match_len: usize,
    ) -> Option<f64> {
        self.hazard_for_match_in_regime(slot, generation, match_len, SaHazardRegime::Prose)
    }

    /// Compute this slot's calibrated SA hazard for a suffix match of length
    /// `match_len` in `regime` (rank-wide regime+bucket Censored-MLE modulated
    /// by the lane's centered observed-vs-expected residual).
    #[inline]
    pub(crate) fn hazard_for_match_in_regime(
        &self,
        slot: usize,
        generation: u64,
        match_len: usize,
        regime: SaHazardRegime,
    ) -> Option<f64> {
        let entry = self.entries.get(slot)?.as_ref()?;
        if entry.generation != generation {
            return None;
        }
        let bucket_h = self.match_len_hazards.hazard_for_regime(regime, match_len);
        Some(
            entry
                .residual
                .combined_hazard(bucket_h)
                .clamp(HAZARD_MIN, HAZARD_MAX),
        )
    }

    /// Look up `(local_sa, shared_prefix, sa_hazard)` for `(slot, generation)`.
    #[inline]
    pub(crate) fn get_dual(
        &self,
        slot: usize,
        generation: u64,
    ) -> Option<(
        &PromptSelfSuffixAutomaton,
        Option<&PromptSelfSuffixAutomaton>,
        f64,
    )> {
        let entry = self.entries.get(slot)?.as_ref()?;
        if entry.generation != generation {
            return None;
        }
        Some((
            &entry.sam,
            entry.shared_prefix.as_deref(),
            entry.hazard.hazard(),
        ))
    }

    /// Look up the automaton and current SA hazard for `(slot, generation)`.
    #[inline]
    pub(crate) fn get(
        &self,
        slot: usize,
        generation: u64,
    ) -> Option<(&PromptSelfSuffixAutomaton, f64)> {
        let (sam, _, h_sa) = self.get_dual(slot, generation)?;
        Some((sam, h_sa))
    }
}

/// One lane descriptor for [`LaneSuffixTable::query_batch_with_hazards_in_regime`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct BatchSaLaneQuery<'a> {
    pub(crate) slot: usize,
    pub(crate) generation: u64,
    pub(crate) dspark_drafts: &'a [u32],
    pub(crate) max_ext: usize,
    pub(crate) min_match_len: usize,
    pub(crate) regime: SaHazardRegime,
}

/// Per-lane Phase-1 input for Phase-2 SA tail-extension planning.
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct HybridLaneInput<'a> {
    pub(crate) slot: usize,
    pub(crate) generation: u64,
    /// Phase-1 DSpark draft tokens published in `packed_grammar_drafts[row]`.
    pub(crate) dspark_drafts: &'a [u32],
    /// Shrunk per-lane DSpark geometric hazard in `[HAZARD_MIN, HAZARD_MAX]`.
    pub(crate) dspark_hazard: f64,
    /// Legal total token ceiling (`1 + max_drafts_allowed`, e.g. remaining `max_tokens`).
    pub(crate) token_ceiling: usize,
}

/// Host-staged Phase-2 SA extension plan ready for a single `cuMemcpyHtoDAsync`.
#[derive(Clone, Debug)]
pub(crate) struct Phase2HybridPlan {
    /// Flat `[batch, ext_cap]` int32 draft token IDs (`-1` for unused slots).
    pub(crate) sa_extension_drafts: Vec<i32>,
    /// Per-row count of allocated SA tail tokens (`0..=ext_cap`).
    pub(crate) sa_extension_lengths: Vec<i32>,
    /// Per-row total verification token limit (`1 + allocated_dspark + allocated_sa`).
    pub(crate) prefix_limits: Vec<i32>,
    /// Number of lanes that found a non-empty causal SA match and received >= 1 SA slot.
    pub(crate) triggered_lanes: usize,
    /// Total SA tail tokens allocated across the cohort.
    pub(crate) total_sa_tokens: usize,
    /// Expected emitted tokens under DSpark-only water-filling at the same `packed_budget`.
    pub(crate) expected_emit_dspark_only: f64,
    /// Expected emitted tokens under two-regime `DSpark + SA` water-filling at `packed_budget`.
    pub(crate) expected_emit_hybrid: f64,
    /// Exact H2D bytes for `(sa_extension_drafts, sa_extension_lengths)`.
    pub(crate) h2d_bytes: usize,
}

#[derive(Clone, Copy, Debug)]
struct FrontierItem {
    marginal_gain: f64,
    lane_idx: usize,
    is_sa_tail: bool,
    step_idx: usize, // 0-based within DSpark or within SA tail
}

impl PartialEq for FrontierItem {
    fn eq(&self, other: &Self) -> bool {
        self.marginal_gain.to_bits() == other.marginal_gain.to_bits()
            && self.lane_idx == other.lane_idx
            && self.is_sa_tail == other.is_sa_tail
            && self.step_idx == other.step_idx
    }
}

impl Eq for FrontierItem {}

impl PartialOrd for FrontierItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for FrontierItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap by marginal_gain; deterministic tie-break: earlier depth, then lower lane index.
        self.marginal_gain
            .total_cmp(&other.marginal_gain)
            .then_with(|| other.is_sa_tail.cmp(&self.is_sa_tail))
            .then_with(|| other.step_idx.cmp(&self.step_idx))
            .then_with(|| other.lane_idx.cmp(&self.lane_idx))
    }
}

/// Plan Phase-2 `DSpark[1..D] + Point-Mass SA[D+1..D+E]` host-staged extensions
/// across a rank's active cohort within `packed_budget` total tokens.
///
/// Uses exact causal two-regime water-filling:
/// - DSpark step `k` (`1..=dspark_avail`) enters the priority frontier with
///   marginal survival `h_dspark^k`.
/// - SA tail step `j` (`1..=sa_avail`) enters the priority frontier ONLY after
///   all `dspark_avail` DSpark steps of that lane have been admitted, with
///   marginal survival `(h_dspark^{dspark_avail}) * (h_sa^j)`.
///
/// Because every SA extension is discounted by `h_dspark^D`, SA slots naturally
/// flow to high-confidence `clip@5` lanes while low-confidence lanes never waste
/// packed verify budget on unreachable tails.
/// Per-lane midpoint inputs with already-queried SA candidate tokens cached
/// during Phase-1 midpoint preview, eliminating duplicate Suffix Automaton
/// walks and unused DSpark-only heap passes in Phase-2 staging.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CachedSaLaneInput<'a> {
    /// Legal total token ceiling (`1 + max_drafts_allowed`, e.g. remaining `max_tokens`).
    pub(crate) token_ceiling: usize,
    /// Number of valid Phase-1 DSpark drafts available (`0..=cfg.dspark_drafts`).
    pub(crate) dspark_avail: usize,
    /// Shrunk per-lane DSpark geometric hazard in `[HAZARD_MIN, HAZARD_MAX]`.
    pub(crate) dspark_hazard: f64,
    /// Cached causal SA tail continuation tokens from the midpoint query.
    pub(crate) sa_tokens: &'a [u32],
    /// Historical per-step SA hazard posterior in `[HAZARD_MIN, HAZARD_MAX]`.
    pub(crate) sa_hazard: f64,
}

impl CachedSaLaneInput<'static> {
    pub(crate) const EMPTY: Self = Self {
        token_ceiling: 0,
        dspark_avail: 0,
        dspark_hazard: 0.70,
        sa_tokens: &[],
        sa_hazard: SA_HAZARD_MIN,
    };
}

/// Fast-path Phase-2 two-regime (`DSpark[1..D] + SA[D+1..D+E]`) waterfill using
/// midpoint-cached SA candidates, writing directly at physical device stride
/// `sa_ext_stride` (zero second SA queries, zero unused DSpark-only heap, zero
/// re-stride allocation, O(B) heap-free non-binding fast path, and stack-backed
/// per-lane scratch for `batch <= 256`).
pub(crate) fn plan_phase2_sa_from_cached(
    lanes: &[CachedSaLaneInput<'_>],
    packed_budget: usize,
    sa_ext_stride: usize,
    cfg: HybridSpecConfig,
) -> Phase2HybridPlan {
    let batch = lanes.len();
    let ext_cap = cfg.effective_tail_ext().min(sa_ext_stride);
    let mut sa_extension_drafts = vec![-1i32; batch * sa_ext_stride];
    let mut sa_extension_lengths = vec![0i32; batch];
    let mut prefix_limits: Vec<i32> = Vec::with_capacity(batch);
    let mut base_tokens = 0usize;
    let mut any_sa = false;
    for lane in lanes {
        if lane.token_ceiling > 0 {
            base_tokens += 1;
            prefix_limits.push(1);
        } else {
            prefix_limits.push(0);
        }
        if !lane.sa_tokens.is_empty() {
            any_sa = true;
        }
    }
    let h2d_bytes = cfg.h2d_staging_bytes(batch);

    if batch == 0 || packed_budget <= base_tokens || ext_cap == 0 || !any_sa {
        return Phase2HybridPlan {
            sa_extension_drafts,
            sa_extension_lengths,
            prefix_limits,
            triggered_lanes: 0,
            total_sa_tokens: 0,
            expected_emit_dspark_only: base_tokens as f64,
            expected_emit_hybrid: base_tokens as f64,
            h2d_bytes,
        };
    }

    let extra_budget = packed_budget - base_tokens;
    let mut stack_dspark_avails = [0u8; INLINE_HYBRID_LANES];
    let mut stack_sa_lens = [0u8; INLINE_HYBRID_LANES];
    let mut stack_dspark_hs = [0.0f64; INLINE_HYBRID_LANES];
    let mut stack_sa_hs = [0.0f64; INLINE_HYBRID_LANES];
    let mut heap_dspark_avails = Vec::new();
    let mut heap_sa_lens = Vec::new();
    let mut heap_dspark_hs = Vec::new();
    let mut heap_sa_hs = Vec::new();
    let (dspark_avails, sa_lens, dspark_hs, sa_hs): (&mut [u8], &mut [u8], &mut [f64], &mut [f64]) =
        if batch <= INLINE_HYBRID_LANES {
            (
                &mut stack_dspark_avails[..batch],
                &mut stack_sa_lens[..batch],
                &mut stack_dspark_hs[..batch],
                &mut stack_sa_hs[..batch],
            )
        } else {
            heap_dspark_avails.resize(batch, 0);
            heap_sa_lens.resize(batch, 0);
            heap_dspark_hs.resize(batch, 0.0);
            heap_sa_hs.resize(batch, 0.0);
            (
                &mut heap_dspark_avails,
                &mut heap_sa_lens,
                &mut heap_dspark_hs,
                &mut heap_sa_hs,
            )
        };

    let mut total_avail = 0usize;
    let mut non_zero_dspark = 0usize;
    for (row, lane) in lanes.iter().enumerate() {
        let h_d = lane.dspark_hazard.clamp(HAZARD_MIN, HAZARD_MAX);
        let max_drafts_for_lane = lane
            .token_ceiling
            .saturating_sub(1)
            .min(MAX_HYBRID_TOTAL_DRAFTS);
        let d_avail = lane
            .dspark_avail
            .min(cfg.dspark_drafts)
            .min(max_drafts_for_lane);
        let sa_room = max_drafts_for_lane.saturating_sub(d_avail).min(ext_cap);
        let sa_len = if sa_room > 0 && d_avail == cfg.dspark_drafts && d_avail > 0 {
            lane.sa_tokens.len().min(sa_room)
        } else {
            0
        };
        let h_sa = lane.sa_hazard.clamp(HAZARD_MIN, HAZARD_MAX);
        dspark_avails[row] = d_avail as u8;
        sa_lens[row] = sa_len as u8;
        dspark_hs[row] = h_d;
        sa_hs[row] = h_sa;
        total_avail = total_avail.saturating_add(d_avail + sa_len);
        if d_avail > 0 {
            non_zero_dspark += 1;
        }
    }

    // O(B) heap-free non-binding fast path: when every feasible DSpark + SA
    // draft fits within `extra_budget`, every lane receives its full allocation
    // with bit-identical integer staging arrays and zero `BinaryHeap` work.
    if total_avail <= extra_budget {
        let mut expected_hybrid = base_tokens as f64;
        let mut triggered_lanes = 0usize;
        let mut total_sa_tokens = 0usize;
        for row in 0..batch {
            let d_avail = usize::from(dspark_avails[row]);
            if d_avail == 0 {
                continue;
            }
            let sa_len = usize::from(sa_lens[row]);
            prefix_limits[row] += (d_avail + sa_len) as i32;
            let h_d = dspark_hs[row];
            let mut marginal = 1.0f64;
            for _ in 0..d_avail {
                marginal *= h_d;
                expected_hybrid += marginal;
            }
            if sa_len > 0 {
                triggered_lanes += 1;
                total_sa_tokens += sa_len;
                sa_extension_lengths[row] = sa_len as i32;
                let h_sa = sa_hs[row];
                let dst_base = row * sa_ext_stride;
                let src = &lanes[row].sa_tokens[..sa_len];
                for (col, &tok) in src.iter().enumerate() {
                    sa_extension_drafts[dst_base + col] = tok as i32;
                    marginal *= h_sa;
                    expected_hybrid += marginal;
                }
            }
        }
        return Phase2HybridPlan {
            sa_extension_drafts,
            sa_extension_lengths,
            prefix_limits,
            triggered_lanes,
            total_sa_tokens,
            expected_emit_dspark_only: base_tokens as f64,
            expected_emit_hybrid: expected_hybrid,
            h2d_bytes,
        };
    }

    let mut hybrid_heap = BinaryHeap::with_capacity(non_zero_dspark);
    for row in 0..batch {
        if dspark_avails[row] > 0 {
            hybrid_heap.push(FrontierItem {
                marginal_gain: dspark_hs[row],
                lane_idx: row,
                is_sa_tail: false,
                step_idx: 0,
            });
        }
    }

    let mut expected_hybrid = base_tokens as f64;
    let mut total_sa_tokens = 0usize;
    for _ in 0..extra_budget {
        let Some(top) = hybrid_heap.pop() else {
            break;
        };
        let row = top.lane_idx;
        expected_hybrid += top.marginal_gain;
        prefix_limits[row] += 1;

        if !top.is_sa_tail {
            let next_step = top.step_idx + 1;
            if next_step < usize::from(dspark_avails[row]) {
                hybrid_heap.push(FrontierItem {
                    marginal_gain: top.marginal_gain * dspark_hs[row],
                    lane_idx: row,
                    is_sa_tail: false,
                    step_idx: next_step,
                });
            } else if sa_lens[row] > 0 {
                hybrid_heap.push(FrontierItem {
                    marginal_gain: top.marginal_gain * sa_hs[row],
                    lane_idx: row,
                    is_sa_tail: true,
                    step_idx: 0,
                });
            }
        } else {
            let sa_pos = top.step_idx;
            let tok = lanes[row].sa_tokens[sa_pos];
            sa_extension_drafts[row * sa_ext_stride + sa_pos] = tok as i32;
            sa_extension_lengths[row] += 1;
            total_sa_tokens += 1;

            let next_sa = sa_pos + 1;
            if next_sa < usize::from(sa_lens[row]) {
                hybrid_heap.push(FrontierItem {
                    marginal_gain: top.marginal_gain * sa_hs[row],
                    lane_idx: row,
                    is_sa_tail: true,
                    step_idx: next_sa,
                });
            }
        }
    }

    let triggered_lanes = sa_extension_lengths.iter().filter(|&&n| n > 0).count();
    Phase2HybridPlan {
        sa_extension_drafts,
        sa_extension_lengths,
        prefix_limits,
        triggered_lanes,
        total_sa_tokens,
        expected_emit_dspark_only: base_tokens as f64,
        expected_emit_hybrid: expected_hybrid,
        h2d_bytes,
    }
}

#[cfg(test)]
pub(crate) fn plan_phase2_sa_extensions<G>(
    table: &LaneSuffixTable,
    lanes: &[HybridLaneInput<'_>],
    packed_budget: usize,
    cfg: HybridSpecConfig,
    mut grammar_accept: G,
) -> Phase2HybridPlan
where
    G: FnMut(usize, usize, u32) -> bool,
{
    let batch = lanes.len();
    let ext_cap = cfg.effective_tail_ext();
    let mut sa_extension_drafts = vec![-1i32; batch * ext_cap];
    let mut sa_extension_lengths = vec![0i32; batch];
    let mut prefix_limits: Vec<i32> = lanes
        .iter()
        .map(|lane| if lane.token_ceiling == 0 { 0 } else { 1 })
        .collect();
    let base_tokens: usize = lanes.iter().filter(|lane| lane.token_ceiling > 0).count();
    let h2d_bytes = cfg.h2d_staging_bytes(batch);

    if batch == 0 || packed_budget <= base_tokens {
        return Phase2HybridPlan {
            sa_extension_drafts,
            sa_extension_lengths,
            prefix_limits,
            triggered_lanes: 0,
            total_sa_tokens: 0,
            expected_emit_dspark_only: base_tokens as f64,
            expected_emit_hybrid: base_tokens as f64,
            h2d_bytes,
        };
    }

    let extra_budget = packed_budget - base_tokens;

    // 1. Gather per-lane causal SA continuations + survival curves.
    let mut dspark_avails = Vec::with_capacity(batch);
    let mut dspark_hs = Vec::with_capacity(batch);
    let mut sa_exts: Vec<SuffixExtension> = Vec::with_capacity(batch);
    let mut sa_hs = Vec::with_capacity(batch);

    for (row, lane) in lanes.iter().enumerate() {
        let h_d = lane.dspark_hazard.clamp(HAZARD_MIN, HAZARD_MAX);
        let max_drafts_for_lane = lane
            .token_ceiling
            .saturating_sub(1)
            .min(MAX_HYBRID_TOTAL_DRAFTS);
        let d_avail = lane
            .dspark_drafts
            .len()
            .min(cfg.dspark_drafts)
            .min(max_drafts_for_lane);
        let sa_room = max_drafts_for_lane.saturating_sub(d_avail).min(ext_cap);

        let (ext, h_sa) = if sa_room > 0 && d_avail == cfg.dspark_drafts && d_avail > 0 {
            if let Some((sam, shared, _)) = table.get_dual(lane.slot, lane.generation) {
                let (ext, _) = query_dual_source_after_dspark_inline(
                    sam,
                    shared,
                    &lane.dspark_drafts[..d_avail],
                    sa_room,
                    cfg.min_match_len,
                    |step, tok| grammar_accept(row, step, tok),
                );
                let h_sa = table
                    .hazard_for_match(lane.slot, lane.generation, usize::from(ext.match_len))
                    .unwrap_or_else(|| f64::from(cfg.sa_prior_hazard));
                (ext.to_owned_extension(), h_sa.clamp(HAZARD_MIN, HAZARD_MAX))
            } else {
                (SuffixExtension::default(), f64::from(cfg.sa_prior_hazard))
            }
        } else {
            (SuffixExtension::default(), f64::from(cfg.sa_prior_hazard))
        };

        dspark_avails.push(d_avail);
        dspark_hs.push(h_d);
        sa_exts.push(ext);
        sa_hs.push(h_sa);
    }

    // 2. Reference DSpark-only waterfill expected emit at identical `extra_budget`.
    let mut dspark_only_heap = BinaryHeap::with_capacity(batch);
    for row in 0..batch {
        if dspark_avails[row] > 0 {
            dspark_only_heap.push(FrontierItem {
                marginal_gain: dspark_hs[row],
                lane_idx: row,
                is_sa_tail: false,
                step_idx: 0,
            });
        }
    }
    let mut expected_dspark_only = base_tokens as f64;
    for _ in 0..extra_budget {
        let Some(top) = dspark_only_heap.pop() else {
            break;
        };
        expected_dspark_only += top.marginal_gain;
        let next_step = top.step_idx + 1;
        if next_step < dspark_avails[top.lane_idx] {
            dspark_only_heap.push(FrontierItem {
                marginal_gain: top.marginal_gain * dspark_hs[top.lane_idx],
                lane_idx: top.lane_idx,
                is_sa_tail: false,
                step_idx: next_step,
            });
        }
    }

    // 3. Exact two-regime DSpark + SA causal frontier water-filling.
    let mut hybrid_heap = BinaryHeap::with_capacity(batch);
    for row in 0..batch {
        if dspark_avails[row] > 0 {
            hybrid_heap.push(FrontierItem {
                marginal_gain: dspark_hs[row],
                lane_idx: row,
                is_sa_tail: false,
                step_idx: 0,
            });
        }
    }

    let mut expected_hybrid = base_tokens as f64;
    let mut total_sa_tokens = 0usize;
    for _ in 0..extra_budget {
        let Some(top) = hybrid_heap.pop() else {
            break;
        };
        let row = top.lane_idx;
        expected_hybrid += top.marginal_gain;
        prefix_limits[row] += 1;

        if !top.is_sa_tail {
            let next_step = top.step_idx + 1;
            if next_step < dspark_avails[row] {
                hybrid_heap.push(FrontierItem {
                    marginal_gain: top.marginal_gain * dspark_hs[row],
                    lane_idx: row,
                    is_sa_tail: false,
                    step_idx: next_step,
                });
            } else if !sa_exts[row].is_empty() {
                // DSpark chain fully admitted for this lane; push first SA tail
                // token discounted by survival through the DSpark chain.
                hybrid_heap.push(FrontierItem {
                    marginal_gain: top.marginal_gain * sa_hs[row],
                    lane_idx: row,
                    is_sa_tail: true,
                    step_idx: 0,
                });
            }
        } else {
            let sa_pos = top.step_idx;
            let tok = sa_exts[row].tokens[sa_pos];
            sa_extension_drafts[row * ext_cap + sa_pos] = tok as i32;
            sa_extension_lengths[row] += 1;
            total_sa_tokens += 1;

            let next_sa = sa_pos + 1;
            if next_sa < sa_exts[row].len() {
                hybrid_heap.push(FrontierItem {
                    marginal_gain: top.marginal_gain * sa_hs[row],
                    lane_idx: row,
                    is_sa_tail: true,
                    step_idx: next_sa,
                });
            }
        }
    }

    let triggered_lanes = sa_extension_lengths.iter().filter(|&&n| n > 0).count();

    Phase2HybridPlan {
        sa_extension_drafts,
        sa_extension_lengths,
        prefix_limits,
        triggered_lanes,
        total_sa_tokens,
        expected_emit_dspark_only: expected_dspark_only,
        expected_emit_hybrid: expected_hybrid,
        h2d_bytes,
    }
}

// ---------------------------------------------------------------------------
// Low-C (C1..C16) Narrow Adaptive Branching Tree-Verify Planner
// ---------------------------------------------------------------------------

/// High-level Narrow verification tree regime selected from `(h_dspark, h_sa)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NarrowTreeRegime {
    /// High-confidence chain (`h_dspark >= 0.85`): deep `DSpark[1..5] + SA` tail
    /// plus a single depth-1 runner-up fork and optional root SA branch.
    DeepHybridChain,
    /// Mid-confidence balanced tree: primary DSpark chain + depth-1/depth-2
    /// runner-up forks + 3-token parallel root SA branch.
    BalancedForkAndSa,
    /// Hard Effort-100 straggler regime (`acc/off ~ 50%`): wide root fan-out
    /// (top-3 DSpark forks at depth 1, depth-2 forks on top-2, plus 4-token
    /// parallel `Prompt+Self SA` root branch).
    WideRootStragglerTree,
}

/// Source of one node inside a planned Narrow verification tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlannedTreeNode {
    Root,
    /// Primary probabilistic DSpark draft at depth `depth` (`1..=5`).
    DsparkPrimary {
        depth: u8,
    },
    /// Deterministic DSpark top-k runner-up fork (`rank >= 2`, zero `DraftProbs`).
    DsparkRunnerUp {
        depth: u8,
        rank: u8,
    },
    /// Deterministic `Prompt+Self SA` tail extension after DSpark primary chain.
    SaTail {
        step: u8,
    },
    /// Deterministic `Prompt+Self SA` parallel branch directly off root.
    SaRootBranch {
        step: u8,
    },
}

/// Complete static Narrow verification tree plan matching
/// `up-hyperflare-recipes` `components/tree_speculation.py`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct NarrowTreePlan {
    pub(crate) regime: NarrowTreeRegime,
    /// Topological parent index for each node (`-1` for root `0`).
    pub(crate) parents: Vec<i32>,
    /// Depth from root (`0` for root).
    pub(crate) depths: Vec<u8>,
    /// Per-node causal ancestor bitmask (`u32`, `nodes <= 32`).
    pub(crate) ancestor_masks: Vec<u32>,
    /// Proposal source metadata for every node.
    pub(crate) nodes: Vec<PlannedTreeNode>,
    /// Analytical expected tokens emitted per Narrow verify step (`>= 1.0`).
    pub(crate) expected_emit: f64,
    /// Analytical baseline expected emit of a plain linear `D=5` DSpark chain.
    pub(crate) linear_d5_expected_emit: f64,
}

impl NarrowTreePlan {
    #[inline]
    pub(crate) fn width(&self) -> usize {
        self.parents.len()
    }
}

/// Select the highest-yield Narrow verification tree (`width <= max_tree_width`)
/// for a low-concurrency lane with DSpark hazard `h_dspark`, runner-up recovery
/// probability `p_runner_up` (probability target picks DSpark's #2/#3 token
/// conditioned on #1 rejecting), and root/tail SA match availability.
pub(crate) fn plan_narrow_tree(
    h_dspark: f64,
    p_runner_up: f64,
    h_sa: f64,
    has_root_sa_match: bool,
    has_tail_sa_match: bool,
    max_tree_width: usize,
) -> NarrowTreePlan {
    let hd = h_dspark.clamp(HAZARD_MIN, HAZARD_MAX);
    let pr = p_runner_up.clamp(0.0, 0.80);
    let hsa = h_sa.clamp(HAZARD_MIN, HAZARD_MAX);
    let cap = max_tree_width.clamp(6, 16);

    let linear_d5 = 1.0 + hd + hd.powi(2) + hd.powi(3) + hd.powi(4) + hd.powi(5);

    let candidates = [
        build_tree_candidate(
            NarrowTreeRegime::DeepHybridChain,
            hd,
            pr,
            hsa,
            has_root_sa_match,
            has_tail_sa_match,
            cap,
            linear_d5,
        ),
        build_tree_candidate(
            NarrowTreeRegime::BalancedForkAndSa,
            hd,
            pr,
            hsa,
            has_root_sa_match,
            has_tail_sa_match,
            cap,
            linear_d5,
        ),
        build_tree_candidate(
            NarrowTreeRegime::WideRootStragglerTree,
            hd,
            pr,
            hsa,
            has_root_sa_match,
            has_tail_sa_match,
            cap,
            linear_d5,
        ),
    ];

    candidates
        .into_iter()
        .max_by(|a, b| a.expected_emit.total_cmp(&b.expected_emit))
        .expect("non-empty candidate set")
}

#[allow(clippy::too_many_arguments)]
fn build_tree_candidate(
    regime: NarrowTreeRegime,
    hd: f64,
    pr: f64,
    hsa: f64,
    has_root_sa: bool,
    has_tail_sa: bool,
    cap: usize,
    linear_d5: f64,
) -> NarrowTreePlan {
    let mut parents = vec![-1i32];
    let mut depths = vec![0u8];
    let mut nodes = vec![PlannedTreeNode::Root];

    let push_node = |parents: &mut Vec<i32>,
                     depths: &mut Vec<u8>,
                     nodes: &mut Vec<PlannedTreeNode>,
                     parent: usize,
                     kind: PlannedTreeNode|
     -> Option<usize> {
        if parents.len() >= cap {
            return None;
        }
        let idx = parents.len();
        parents.push(parent as i32);
        depths.push(depths[parent] + 1);
        nodes.push(kind);
        Some(idx)
    };

    // Build primary DSpark chain (depth 1..=5) for all regimes.
    let mut primary_chain = [0usize; 6];
    let primary_depth = match regime {
        NarrowTreeRegime::DeepHybridChain => 5,
        NarrowTreeRegime::BalancedForkAndSa => 5,
        NarrowTreeRegime::WideRootStragglerTree => 4,
    };
    for d in 1..=primary_depth {
        if let Some(idx) = push_node(
            &mut parents,
            &mut depths,
            &mut nodes,
            primary_chain[d - 1],
            PlannedTreeNode::DsparkPrimary { depth: d as u8 },
        ) {
            primary_chain[d] = idx;
        }
    }

    // Add regime-specific branches up to `cap`.
    match regime {
        NarrowTreeRegime::DeepHybridChain => {
            // Attach SA tail after DSpark[5] first (highest ROI at high `hd`).
            let mut tail_parent = primary_chain[primary_depth];
            if has_tail_sa && tail_parent != 0 {
                for step in 0..7u8 {
                    if let Some(idx) = push_node(
                        &mut parents,
                        &mut depths,
                        &mut nodes,
                        tail_parent,
                        PlannedTreeNode::SaTail { step },
                    ) {
                        tail_parent = idx;
                    }
                }
            }
            // Add one depth-1 runner-up fork + 2-token root SA branch if space remains.
            let _ = push_node(
                &mut parents,
                &mut depths,
                &mut nodes,
                0,
                PlannedTreeNode::DsparkRunnerUp { depth: 1, rank: 2 },
            );
            if has_root_sa {
                let mut sa_p = 0usize;
                for step in 0..2u8 {
                    if let Some(idx) = push_node(
                        &mut parents,
                        &mut depths,
                        &mut nodes,
                        sa_p,
                        PlannedTreeNode::SaRootBranch { step },
                    ) {
                        sa_p = idx;
                    }
                }
            }
        }
        NarrowTreeRegime::BalancedForkAndSa => {
            // Depth-1 runner-up (#2) with a depth-2 continuation.
            if let Some(r2) = push_node(
                &mut parents,
                &mut depths,
                &mut nodes,
                0,
                PlannedTreeNode::DsparkRunnerUp { depth: 1, rank: 2 },
            ) {
                let _ = push_node(
                    &mut parents,
                    &mut depths,
                    &mut nodes,
                    r2,
                    PlannedTreeNode::DsparkPrimary { depth: 2 },
                );
            }
            // Depth-2 runner-up off primary[1].
            if primary_chain[1] != 0 {
                let _ = push_node(
                    &mut parents,
                    &mut depths,
                    &mut nodes,
                    primary_chain[1],
                    PlannedTreeNode::DsparkRunnerUp { depth: 2, rank: 2 },
                );
            }
            // Parallel 3-token root SA branch.
            if has_root_sa {
                let mut sa_p = 0usize;
                for step in 0..3u8 {
                    if let Some(idx) = push_node(
                        &mut parents,
                        &mut depths,
                        &mut nodes,
                        sa_p,
                        PlannedTreeNode::SaRootBranch { step },
                    ) {
                        sa_p = idx;
                    }
                }
            }
            // Remaining slots go to SA tail after primary[5].
            let mut tail_parent = primary_chain[primary_depth];
            if has_tail_sa && tail_parent != 0 {
                for step in 0..4u8 {
                    if let Some(idx) = push_node(
                        &mut parents,
                        &mut depths,
                        &mut nodes,
                        tail_parent,
                        PlannedTreeNode::SaTail { step },
                    ) {
                        tail_parent = idx;
                    }
                }
            }
        }
        NarrowTreeRegime::WideRootStragglerTree => {
            // Wide root fan-out for ~50% stragglers: rank-2 + rank-3 forks at
            // depth 1 with continuations, depth-2 fork off primary[1], and a
            // 4-token parallel Prompt+Self SA root branch.
            if let Some(r2) = push_node(
                &mut parents,
                &mut depths,
                &mut nodes,
                0,
                PlannedTreeNode::DsparkRunnerUp { depth: 1, rank: 2 },
            ) {
                if let Some(r2_c1) = push_node(
                    &mut parents,
                    &mut depths,
                    &mut nodes,
                    r2,
                    PlannedTreeNode::DsparkPrimary { depth: 2 },
                ) {
                    let _ = push_node(
                        &mut parents,
                        &mut depths,
                        &mut nodes,
                        r2_c1,
                        PlannedTreeNode::DsparkPrimary { depth: 3 },
                    );
                }
            }
            if let Some(r3) = push_node(
                &mut parents,
                &mut depths,
                &mut nodes,
                0,
                PlannedTreeNode::DsparkRunnerUp { depth: 1, rank: 3 },
            ) {
                let _ = push_node(
                    &mut parents,
                    &mut depths,
                    &mut nodes,
                    r3,
                    PlannedTreeNode::DsparkPrimary { depth: 2 },
                );
            }
            if primary_chain[1] != 0 {
                if let Some(p1_r2) = push_node(
                    &mut parents,
                    &mut depths,
                    &mut nodes,
                    primary_chain[1],
                    PlannedTreeNode::DsparkRunnerUp { depth: 2, rank: 2 },
                ) {
                    let _ = push_node(
                        &mut parents,
                        &mut depths,
                        &mut nodes,
                        p1_r2,
                        PlannedTreeNode::DsparkPrimary { depth: 3 },
                    );
                }
            }
            if has_root_sa {
                let mut sa_p = 0usize;
                for step in 0..4u8 {
                    if let Some(idx) = push_node(
                        &mut parents,
                        &mut depths,
                        &mut nodes,
                        sa_p,
                        PlannedTreeNode::SaRootBranch { step },
                    ) {
                        sa_p = idx;
                    }
                }
            }
        }
    }

    let expected_emit = analytical_expected_tree_emit(&parents, &nodes, hd, pr, hsa);
    let ancestor_masks = build_tree_ancestor_masks(&parents);

    NarrowTreePlan {
        regime,
        parents,
        depths,
        ancestor_masks,
        nodes,
        expected_emit,
        linear_d5_expected_emit: linear_d5,
    }
}

/// Analytical expected tokens emitted per verify step for a static tree using
/// sequential-residual acceptance probabilities along every root-to-leaf path.
fn analytical_expected_tree_emit(
    parents: &[i32],
    nodes: &[PlannedTreeNode],
    hd: f64,
    pr: f64,
    hsa: f64,
) -> f64 {
    let n = parents.len();
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (idx, &p) in parents.iter().enumerate().skip(1) {
        children[p as usize].push(idx);
    }

    // Bottom-up DP: `dp[u]` = expected additional accepted tokens starting at node `u`.
    let mut dp = vec![0.0f64; n];
    for u in (0..n).rev() {
        let mut rem_prob = 1.0f64;
        let mut gain = 0.0f64;
        for &c in &children[u] {
            let cond_acc = match nodes[c] {
                PlannedTreeNode::Root => 0.0,
                PlannedTreeNode::DsparkPrimary { .. } => hd,
                PlannedTreeNode::DsparkRunnerUp { rank, .. } => {
                    // Geometric attenuation across rank-2 vs rank-3 runner-ups.
                    let decay = if rank <= 2 { 1.0 } else { 0.55 };
                    (pr * decay).clamp(0.0, 0.90)
                }
                PlannedTreeNode::SaTail { .. } => hsa,
                PlannedTreeNode::SaRootBranch { step } => {
                    // First step off root competes on residual mass; subsequent
                    // tokens along a matched SA branch survive at `hsa`.
                    if step == 0 {
                        (hsa * 0.65).clamp(0.0, 0.90)
                    } else {
                        hsa
                    }
                }
            };
            let accept_prob = rem_prob * cond_acc;
            gain += accept_prob * (1.0 + dp[c]);
            rem_prob *= 1.0 - cond_acc;
        }
        dp[u] = gain;
    }
    1.0 + dp[0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase2_two_regime_waterfill_prioritizes_high_confidence_clip5_lanes() {
        let cfg = HybridSpecConfig {
            dspark_drafts: 5,
            sa_tail_max_ext: 6,
            min_match_len: 3,
            max_window_tokens: 4096,
            sa_prior_hazard: 0.78,
        };
        let mut table = LaneSuffixTable::new(4, cfg);
        // Seed both lanes with identical repeatable code history.
        let mut prompt = Vec::new();
        for _ in 0..3u32 {
            for t in 100..130u32 {
                prompt.push(t);
            }
        }
        table.seed_prompt(0, 1, &prompt);
        table.seed_prompt(1, 1, &prompt);

        let dspark = [105u32, 106, 107, 108, 109];
        let lanes = [
            HybridLaneInput {
                slot: 0,
                generation: 1,
                dspark_drafts: &dspark,
                dspark_hazard: 0.94, // High-C clip@5 lane: h^5 = 0.734 -> h^5 * 0.78 = 0.572!
                token_ceiling: 16,
            },
            HybridLaneInput {
                slot: 1,
                generation: 1,
                dspark_drafts: &dspark,
                dspark_hazard: 0.45, // Hard lane: h^1 = 0.45 < lane 0 SA step 1 (0.572)!
                token_ceiling: 16,
            },
        ];

        // Budget = 2 base + 8 extra = 10 packed tokens.
        // Optimal allocation gives lane 0 its 5 DSpark drafts PLUS SA tail slots
        // before giving lane 1 weak deep DSpark slots!
        let plan = plan_phase2_sa_extensions(&table, &lanes, 10, cfg, |_, _, _| true);
        assert!(
            plan.sa_extension_lengths[0] >= 2,
            "expected high-confidence lane 0 to receive SA tail slots, got {:?}",
            plan.sa_extension_lengths
        );
        assert_eq!(plan.sa_extension_lengths[1], 0);
        assert_eq!(plan.sa_extension_drafts[0], 110);
        assert_eq!(plan.sa_extension_drafts[1], 111);
        assert!(
            plan.expected_emit_hybrid > plan.expected_emit_dspark_only,
            "hybrid {} must beat DSpark-only {} at identical packed budget",
            plan.expected_emit_hybrid,
            plan.expected_emit_dspark_only
        );
        assert_eq!(
            plan.prefix_limits
                .iter()
                .map(|&x| x as usize)
                .sum::<usize>(),
            10
        );
    }

    #[test]
    fn phase2_generation_bump_and_grammar_filter_prevent_leakage_and_illegal_tokens() {
        let cfg = HybridSpecConfig::default();
        let mut table = LaneSuffixTable::new(2, cfg);
        let prompt: Vec<u32> = (10..50).collect();
        table.seed_prompt(0, 42, &prompt);

        // Stale generation (41 != 42) must receive zero SA tokens.
        let stale_lanes = [HybridLaneInput {
            slot: 0,
            generation: 41,
            dspark_drafts: &[15, 16, 17, 18, 19],
            dspark_hazard: 0.95,
            token_ceiling: 16,
        }];
        let stale_plan = plan_phase2_sa_extensions(&table, &stale_lanes, 16, cfg, |_, _, _| true);
        assert_eq!(stale_plan.total_sa_tokens, 0);

        // Matching generation with grammar blocking token 22 (step 2) must stop cleanly at [20, 21].
        let live_lanes = [HybridLaneInput {
            slot: 0,
            generation: 42,
            dspark_drafts: &[15, 16, 17, 18, 19],
            dspark_hazard: 0.95,
            token_ceiling: 16,
        }];
        let gated_plan =
            plan_phase2_sa_extensions(&table, &live_lanes, 16, cfg, |_row, _step, tok| tok != 22);
        assert_eq!(gated_plan.sa_extension_lengths[0], 2);
        assert_eq!(&gated_plan.sa_extension_drafts[0..2], &[20, 21]);
        assert_eq!(gated_plan.prefix_limits[0], 8); // 1 + 5 + 2
    }

    #[test]
    fn phase2_respects_zero_token_ceiling_lanes() {
        let cfg = HybridSpecConfig::default();
        let table = LaneSuffixTable::new(2, cfg);
        let lanes = [
            HybridLaneInput {
                slot: 0,
                generation: 1,
                dspark_drafts: &[1, 2, 3, 4, 5],
                dspark_hazard: 0.9,
                token_ceiling: 0,
            },
            HybridLaneInput {
                slot: 1,
                generation: 1,
                dspark_drafts: &[1, 2, 3, 4, 5],
                dspark_hazard: 0.9,
                token_ceiling: 4,
            },
        ];
        // Tight budget <= base_tokens (1): zero-ceiling lane must stay 0.
        let tight = plan_phase2_sa_extensions(&table, &lanes, 1, cfg, |_, _, _| true);
        assert_eq!(tight.prefix_limits, vec![0, 1]);
        assert_eq!(tight.expected_emit_hybrid, 1.0);
        // Normal budget: zero-ceiling lane still stays 0; lane 1 gets full ceiling 4.
        let normal = plan_phase2_sa_extensions(&table, &lanes, 8, cfg, |_, _, _| true);
        assert_eq!(normal.prefix_limits, vec![0, 4]);
    }

    #[test]
    fn narrow_tree_planner_adapts_across_straggler_and_high_confidence_regimes() {
        // Hard Effort-100 straggler (`h_dspark = 0.50`, `p_runner_up = 0.32`, root SA match):
        let straggler = plan_narrow_tree(0.50, 0.32, 0.72, true, true, 16);
        assert_eq!(straggler.regime, NarrowTreeRegime::WideRootStragglerTree);
        assert!(straggler.width() <= 16);
        assert!(
            straggler.expected_emit > straggler.linear_d5_expected_emit * 1.25,
            "expected >=1.25x lift on 50% straggler: tree={} linear_d5={}",
            straggler.expected_emit,
            straggler.linear_d5_expected_emit
        );

        // High-confidence boilerplate / code copy (`h_dspark = 0.93`, tail SA match):
        let fast_lane = plan_narrow_tree(0.93, 0.25, 0.80, true, true, 16);
        assert_eq!(fast_lane.regime, NarrowTreeRegime::DeepHybridChain);
        assert!(
            fast_lane.expected_emit > fast_lane.linear_d5_expected_emit * 1.20,
            "expected >=1.20x lift on 93% lane: tree={} linear_d5={}",
            fast_lane.expected_emit,
            fast_lane.linear_d5_expected_emit
        );
    }

    #[test]
    #[ignore = "CPU release microbenchmark; run with --release -- --ignored --nocapture"]
    fn bench_hybrid_sa_phase2_256_lanes_ab() {
        let cfg = HybridSpecConfig {
            dspark_drafts: 5,
            sa_tail_max_ext: 10,
            min_match_len: 3,
            max_window_tokens: 16_384,
            sa_prior_hazard: 0.75,
        };
        let batch = 256usize;
        let mut table = LaneSuffixTable::new(batch, cfg);
        let mut dspark_bufs = Vec::with_capacity(batch);
        let mut rng = 0xd1b5_4a32_d192_ed03u64;
        let mut next_u32 = || -> u32 {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            (rng.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32
        };

        // Seed 256 realistic 4k-token coding lanes (shared boilerplate + per-lane self-history loops).
        for slot in 0..batch {
            let mut prompt = Vec::with_capacity(4096);
            for i in 0..4096u32 {
                let tok = if i % 64 < 24 {
                    1000 + (i % 24) + ((slot as u32 & 7) * 32)
                } else {
                    (next_u32() % 4096) + 2000
                };
                prompt.push(tok);
            }
            table.seed_prompt(slot, 1, &prompt);
            // Half of lanes hit a causal match off their own prompt/self history.
            if slot % 2 == 0 {
                let base = 1000 + ((slot as u32 & 7) * 32);
                dspark_bufs.push([base + 3, base + 4, base + 5, base + 6, base + 7]);
            } else {
                dspark_bufs.push([90001, 90002, 90003, 90004, 90005]);
            }
        }

        let lanes: Vec<HybridLaneInput<'_>> = (0..batch)
            .map(|slot| HybridLaneInput {
                slot,
                generation: 1,
                dspark_drafts: &dspark_bufs[slot],
                dspark_hazard: if slot % 2 == 0 { 0.93 } else { 0.70 },
                token_ceiling: 16,
            })
            .collect();

        let packed_budget = 1536usize; // 1214 C1024 Wide cap=1536!
        let iters = 200usize;
        let t0 = std::time::Instant::now();
        let mut last_plan = None;
        for _ in 0..iters {
            let p = plan_phase2_sa_extensions(&table, &lanes, packed_budget, cfg, |_, _, _| true);
            last_plan = Some(std::hint::black_box(p));
        }
        let us = t0.elapsed().as_micros() as f64 / iters as f64;
        let p = last_plan.unwrap();
        eprintln!(
            "Ember Hybrid DSpark[5]+SA[10] Phase-2 (B={batch}, P={packed_budget}): {:.1} us/wave ({:.2} us/lane), triggered={}/{batch}, sa_tokens={}, expected_emit: {:.1} -> {:.1} (+{:.1}%), h2d={} B (0 B DraftProbs)",
            us,
            us / batch as f64,
            p.triggered_lanes,
            p.total_sa_tokens,
            p.expected_emit_dspark_only,
            p.expected_emit_hybrid,
            (p.expected_emit_hybrid / p.expected_emit_dspark_only - 1.0) * 100.0,
            p.h2d_bytes
        );
    }

    #[test]
    fn shared_prefix_sa_cache_hits_siblings_multiturn_hetero_and_enforces_isolation() {
        let cfg = HybridSpecConfig {
            dspark_drafts: 5,
            sa_tail_max_ext: 10,
            min_match_len: 3,
            max_window_tokens: 16_384,
            sa_prior_hazard: 0.75,
        };
        let mut table = LaneSuffixTable::new(8, cfg);

        // 1. Build a 4,096-token repo/system prefix with a distinctive snippet
        //    near position 1,200 and another spanning the 4,096 split boundary.
        let mut repo_prefix: Vec<u32> = (0..4096u32).map(|i| 10_000 + i).collect();
        for k in 0..16u32 {
            repo_prefix[1200 + k as usize] = 50_000 + k;
        }
        // Turn 1 (slot 0, gen 1): exact 4,096 prefix + 200-token task A.
        let mut req_a = repo_prefix.clone();
        for k in 0..200u32 {
            req_a.push(70_000 + k);
        }
        table.seed_prompt(0, 1, &req_a);
        let (entries1, hits1, misses1, _) = table.prefix_cache_stats();
        assert_eq!(entries1, 1);
        assert_eq!(hits1, 0);
        assert_eq!(misses1, 1);

        // 2. Sibling Turn-1 (slot 1, gen 2): same 4,096 prefix + different 300-token task B.
        let mut req_b = repo_prefix.clone();
        for k in 0..300u32 {
            req_b.push(80_000 + k);
        }
        table.seed_prompt(1, 2, &req_b);
        let (_, hits2, misses2, _) = table.prefix_cache_stats();
        assert_eq!(hits2, 1, "sibling with same 4096 prefix must hit cache");
        assert_eq!(misses2, 1);

        // Both lanes match the shared repo snippet via `shared_prefix` with
        // zero heap allocations (`InlineSuffixExtension`).
        let drafts_shared = [50_000, 50_001, 50_002, 50_003, 50_004];
        let (ext_a, _) = table
            .query_candidate_inline_for_slot(0, 1, &drafts_shared, 10, 3)
            .expect("slot 0 must match inside shared prefix");
        let (ext_b, _) = table
            .query_candidate_inline_for_slot(1, 2, &drafts_shared, 10, 3)
            .expect("slot 1 must match inside shared prefix");
        assert_eq!(ext_a.as_slice(), &(50_005..50_015).collect::<Vec<_>>()[..]);
        assert_eq!(ext_b.as_slice(), ext_a.as_slice());

        // Strict isolation: slot 1's private task B tokens must NOT leak into slot 0.
        let drafts_b = [80_010, 80_011, 80_012, 80_013, 80_014];
        assert!(table
            .query_candidate_inline_for_slot(0, 1, &drafts_b, 10, 3)
            .is_none());
        let (ext_priv_b, _) = table
            .query_candidate_inline_for_slot(1, 2, &drafts_b, 10, 3)
            .expect("slot 1 must match its own task B delta");
        assert_eq!(
            ext_priv_b.as_slice(),
            &(80_015..80_025).collect::<Vec<_>>()[..]
        );

        // Seam coverage across the 4,096 split boundary: query ending at 4,095
        // must predict `req_a[4096..4106]` (`70_000..70_010`).
        let seam_drafts = [14_091, 14_092, 14_093, 14_094, 14_095];
        let (ext_seam, _) = table
            .query_candidate_inline_for_slot(0, 1, &seam_drafts, 10, 3)
            .expect("split boundary seam must stay intact via 64-token overlap");
        assert_eq!(
            ext_seam.as_slice(),
            &(70_000..70_010).collect::<Vec<_>>()[..]
        );

        // 3. Turn 2 of req_a (`4,096 + 200 + 600` tokens): hits `4,096` cache in O(1).
        let mut turn2 = req_a.clone();
        for k in 0..600u32 {
            turn2.push(90_000 + k);
        }
        table.seed_prompt(2, 3, &turn2);
        let (_, hits3, misses3, _) = table.prefix_cache_stats();
        assert_eq!(hits3, 2, "Turn-2 continuation must hit cached 4096 prefix");
        assert_eq!(misses3, 1);
        let (ext_t2_delta, _) = table
            .query_candidate_inline_for_slot(2, 3, &[90_050, 90_051, 90_052, 90_053, 90_054], 6, 3)
            .expect("Turn-2 delta tokens must match locally");
        assert_eq!(
            ext_t2_delta.as_slice(),
            &[90_055, 90_056, 90_057, 90_058, 90_059, 90_060]
        );

        // 4. Single-token mutation inside the 4,096 prefix MUST miss (zero false sharing).
        let mut mutated = repo_prefix.clone();
        mutated[2048] = 999_999;
        for k in 0..100u32 {
            mutated.push(71_000 + k);
        }
        table.seed_prompt(3, 4, &mutated);
        let (_, hits4, misses4, _) = table.prefix_cache_stats();
        assert_eq!(
            hits4, 2,
            "1-token prefix mutation must never hit cached prefix"
        );
        assert_eq!(misses4, 2);

        // 5. Heterogeneous sibling auto-discovery:
        //    Req X = `[2,048 shared + 1,024 task X]`, Req Y = `[2,048 shared + 600 task Y]`,
        //    Req Z = `[2,048 shared + 800 task Z]` -> Req Y discovers `2,048`, Req Z hits!
        let hetero_base: Vec<u32> = (0..2048u32).map(|i| 300_000 + i).collect();
        let mut hx = hetero_base.clone();
        hx.extend((0..1024u32).map(|i| 400_000 + i));
        let mut hy = hetero_base.clone();
        hy.extend((0..600u32).map(|i| 500_000 + i));
        let mut hz = hetero_base.clone();
        hz.extend((0..800u32).map(|i| 600_000 + i));
        table.seed_prompt(4, 5, &hx);
        table.seed_prompt(5, 6, &hy);
        let (_, hits_before_z, _, _) = table.prefix_cache_stats();
        table.seed_prompt(6, 7, &hz);
        let (_, hits_after_z, _, _) = table.prefix_cache_stats();
        assert_eq!(
            hits_after_z,
            hits_before_z + 1,
            "heterogeneous third sibling must hit auto-discovered 2,048 common prefix"
        );

        // 6. Release clears shared_prefix and prevents stale generation queries.
        table.release_slot(0, 1);
        assert!(table
            .query_candidate_inline_for_slot(0, 1, &drafts_shared, 10, 3)
            .is_none());
    }

    #[test]
    fn plan_phase2_sa_from_cached_non_binding_and_binding_match_reference_across_batches() {
        let cfg = HybridSpecConfig {
            dspark_drafts: 5,
            sa_tail_max_ext: 10,
            min_match_len: 3,
            max_window_tokens: 4096,
            sa_prior_hazard: 0.72,
        };
        // Cover small (B=4), C256 inline boundary (B=256), and heap fallback (B=270).
        for batch in [4usize, 32, 256, 270] {
            let mut table = LaneSuffixTable::new(batch, cfg);
            let mut drafts_store = Vec::with_capacity(batch);
            let mut sa_store: Vec<Vec<u32>> = Vec::with_capacity(batch);
            for row in 0..batch {
                let base = 10_000 + (row as u32) * 64;
                let prompt: Vec<u32> = (0..32u32).map(|k| base + k).collect();
                table.seed_prompt(row, 1, &prompt);
                let d = [base + 4, base + 5, base + 6, base + 7, base + 8];
                drafts_store.push(d);
                if row % 3 != 0 {
                    sa_store.push((base + 9..base + 19).collect());
                } else {
                    sa_store.push(Vec::new());
                }
            }
            let cached: Vec<CachedSaLaneInput<'_>> = (0..batch)
                .map(|row| CachedSaLaneInput {
                    token_ceiling: if row % 7 == 0 { 6 } else { 16 },
                    dspark_avail: 5,
                    dspark_hazard: 0.60 + 0.35 * ((row % 11) as f64 / 10.0),
                    sa_tokens: &sa_store[row],
                    sa_hazard: table.match_len_hazard(5),
                })
                .collect();
            let ref_inputs: Vec<HybridLaneInput<'_>> = (0..batch)
                .map(|row| HybridLaneInput {
                    slot: row,
                    generation: 1,
                    dspark_drafts: &drafts_store[row],
                    dspark_hazard: cached[row].dspark_hazard,
                    token_ceiling: cached[row].token_ceiling,
                })
                .collect();
            // Test both tightly binding (`batch * 8`) and completely non-binding (`batch * 16`).
            for packed_budget in [batch * 8, batch * 16] {
                let got = plan_phase2_sa_from_cached(&cached, packed_budget, 10, cfg);
                let want = plan_phase2_sa_extensions(
                    &table,
                    &ref_inputs,
                    packed_budget,
                    cfg,
                    |row, _, _| row % 3 != 0,
                );
                assert_eq!(
                    got.sa_extension_lengths, want.sa_extension_lengths,
                    "batch={batch} budget={packed_budget}"
                );
                assert_eq!(
                    got.prefix_limits, want.prefix_limits,
                    "batch={batch} budget={packed_budget}"
                );
                assert_eq!(
                    got.sa_extension_drafts, want.sa_extension_drafts,
                    "batch={batch} budget={packed_budget}"
                );
                assert_eq!(got.triggered_lanes, want.triggered_lanes);
                assert_eq!(got.total_sa_tokens, want.total_sa_tokens);
                assert!(
                    (got.expected_emit_hybrid - want.expected_emit_hybrid).abs() < 1e-8,
                    "expected_emit_hybrid drift: got={} want={} (batch={batch}, budget={packed_budget})",
                    got.expected_emit_hybrid,
                    want.expected_emit_hybrid
                );
            }
        }
    }

    #[test]
    #[ignore = "CPU release microbenchmark; run with --release -- --ignored --nocapture"]
    fn bench_shared_prefix_sa_cache_and_waterfill_ab() {
        let cfg = HybridSpecConfig {
            dspark_drafts: 5,
            sa_tail_max_ext: 10,
            min_match_len: 3,
            max_window_tokens: 32_768,
            sa_prior_hazard: 0.75,
        };
        let prompt_len = 16_384usize;
        let mut repo_prompt = Vec::with_capacity(prompt_len);
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        for i in 0..prompt_len {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let tok = if i % 128 < 24 {
                40_000 + (i % 24) as u32
            } else {
                ((rng.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32 % 50_000) + 100
            };
            repo_prompt.push(tok);
        }
        let mut turn2_prompt = repo_prompt.clone();
        for k in 0..512u32 {
            turn2_prompt.push(90_000 + k);
        }

        // A. Baseline: monolithic 16k prompt SA rebuild (no shared prefix).
        let mut baseline_sam = PromptSelfSuffixAutomaton::new(cfg.max_window_tokens);
        let trials = 20usize;
        let t0 = std::time::Instant::now();
        for _ in 0..trials {
            baseline_sam.clear();
            baseline_sam.extend_slice(&repo_prompt);
            std::hint::black_box(baseline_sam.tokens().len());
        }
        let mono_us = t0.elapsed().as_secs_f64() * 1e6 / trials as f64;

        // B. New: `LaneSuffixTable` with `SharedPrefixSaCache` (Turn-1 sibling & Turn-2+).
        let mut table = LaneSuffixTable::new(4, cfg);
        table.seed_prompt(0, 1, &repo_prompt); // warm cache once
        let t1 = std::time::Instant::now();
        for i in 0..trials {
            table.seed_prompt(1, 100 + i as u64, &repo_prompt);
        }
        let sibling_us = t1.elapsed().as_secs_f64() * 1e6 / trials as f64;

        let t2 = std::time::Instant::now();
        for i in 0..trials {
            table.seed_prompt(2, 200 + i as u64, &turn2_prompt);
        }
        let turn2_us = t2.elapsed().as_secs_f64() * 1e6 / trials as f64;

        // C. Non-binding vs binding C=256 `plan_phase2_sa_from_cached` latency.
        let batch = 256usize;
        let sa_toks = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let cached: Vec<CachedSaLaneInput<'_>> = (0..batch)
            .map(|row| CachedSaLaneInput {
                token_ceiling: 16,
                dspark_avail: 5,
                dspark_hazard: 0.70 + 0.25 * ((row % 8) as f64 / 7.0),
                sa_tokens: if row % 2 == 0 { &sa_toks } else { &[] },
                sa_hazard: 0.75,
            })
            .collect();
        let w_iters = 2000usize;
        let t3 = std::time::Instant::now();
        for _ in 0..w_iters {
            std::hint::black_box(plan_phase2_sa_from_cached(&cached, batch * 16, 10, cfg));
        }
        let non_bind_us = t3.elapsed().as_secs_f64() * 1e6 / w_iters as f64;
        let t4 = std::time::Instant::now();
        for _ in 0..w_iters {
            std::hint::black_box(plan_phase2_sa_from_cached(&cached, 1536, 10, cfg));
        }
        let bind_us = t4.elapsed().as_secs_f64() * 1e6 / w_iters as f64;

        eprintln!(
            "PR2 A/B (16k prompt SA seed): monolithic={mono_us:.1} us | shared_sibling={sibling_us:.1} us ({:.1}x) | shared_turn2_delta512={turn2_us:.1} us ({:.1}x) | C256 waterfill: non_binding={non_bind_us:.2} us, binding_P1536={bind_us:.2} us",
            mono_us / sibling_us.max(1e-6),
            mono_us / turn2_us.max(1e-6),
        );
    }

    #[test]
    fn shared_prefix_cache_holds_100_traces_without_thrashing_and_promotes_second_hit_long_deltas()
    {
        let cfg = HybridSpecConfig {
            dspark_drafts: 5,
            sa_tail_max_ext: 10,
            min_match_len: 3,
            max_window_tokens: 16_384,
            sa_prior_hazard: 0.72,
        };
        let mut table = LaneSuffixTable::new(128, cfg);
        // 1. Seed 100 distinct 1,024-token traces (exceeding old 64-entry cap):
        //    all 100 must remain resident with zero evictions, so a second pass
        //    over all 100 achieves 100% cache hits.
        let mut prompts: Vec<Vec<u32>> = Vec::with_capacity(100);
        for t in 0..100u32 {
            let p: Vec<u32> = (0..1024u32).map(|i| 100_000 + t * 4096 + i).collect();
            table.seed_prompt(t as usize, 1, &p);
            prompts.push(p);
        }
        let (entries, hits_after_pass1, misses_after_pass1, evictions1) =
            table.prefix_cache_stats();
        assert_eq!(entries, 100);
        assert_eq!(hits_after_pass1, 0);
        assert_eq!(misses_after_pass1, 100);
        assert_eq!(evictions1, 0);

        for (t, p) in prompts.iter().enumerate() {
            table.seed_prompt(t, 2, p);
        }
        let (_, hits_after_pass2, misses_after_pass2, evictions2) = table.prefix_cache_stats();
        assert_eq!(
            hits_after_pass2, 100,
            "all 100 traces must hit without LRU thrashing"
        );
        assert_eq!(misses_after_pass2, 100);
        assert_eq!(evictions2, 0);

        // 2. 2nd-hit long-delta promotion: Turn 1 (2,048 tok) cached; Turn 8
        //    Replica 1 (+3,072 tok = 5,120 tok) hits 2,048 without building
        //    a one-off 5,120 cache entry; Replica 2 discovers the shared 5,120
        //    prefix and promotes it; Replica 3 hits the full 5,120 entry in O(1)
        //    leaving only the 16-token seam overlap in `local_sa`.
        let base: Vec<u32> = (0..2048u32).map(|i| 800_000 + i).collect();
        table.seed_prompt(0, 10, &base);
        let mut long_turn = base.clone();
        long_turn.extend((0..3072u32).map(|i| 900_000 + i));
        let (entries_before_r1, _, _, _) = table.prefix_cache_stats();
        table.seed_prompt(1, 11, &long_turn); // Replica 1: records fingerprint only
        let (entries_after_r1, _, _, _) = table.prefix_cache_stats();
        assert_eq!(
            entries_after_r1, entries_before_r1,
            "first long-delta turn must not cache speculative one-off tail"
        );
        table.seed_prompt(2, 12, &long_turn); // Replica 2: promotes 5,120 shared prefix
        let (entries_after_r2, hits_before_r3, _, _) = table.prefix_cache_stats();
        assert_eq!(entries_after_r2, entries_before_r1 + 1);
        table.seed_prompt(3, 13, &long_turn); // Replica 3: hits 5,120 directly
        let (_, hits_after_r3, _, _) = table.prefix_cache_stats();
        assert_eq!(hits_after_r3, hits_before_r3 + 1);
        let (sam3, shared3, _) = table.get_dual(3, 13).expect("slot 3 seeded");
        assert_eq!(shared3.expect("promoted shared prefix").len(), 5120);
        assert_eq!(sam3.len(), SHARED_PREFIX_OVERLAP_TOKENS);
    }

    #[test]
    fn match_len_bucketed_hazard_prices_verbatim_above_short_and_persists_across_turns() {
        let cfg = HybridSpecConfig {
            dspark_drafts: 5,
            sa_tail_max_ext: 10,
            min_match_len: 3,
            max_window_tokens: 4096,
            sa_prior_hazard: 0.72,
        };
        let mut table = LaneSuffixTable::new(4, cfg);
        // Prompt with a 3-token match (`[100,101,102] -> 103..`) and a 12-token
        // verbatim match (`[200..212] -> 212..222`).
        let mut prompt = vec![1, 2, 3, 100, 101, 102, 103, 104, 105, 106, 9, 8];
        prompt.extend(200..225u32);
        prompt.extend(300..312u32);
        table.seed_prompt(0, 1, &prompt);

        let (ext3, h3_init) = table
            .query_candidate_inline_for_slot(0, 1, &[901, 902, 100, 101, 102], 6, 3)
            .expect("3-token match");
        assert_eq!(ext3.match_len, 3);
        let (ext12, h12_init) = table
            .query_candidate_inline_for_slot(
                0,
                1,
                &[200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211],
                6,
                3,
            )
            .expect("12-token match");
        assert_eq!(ext12.match_len, 12);
        assert!(
            h12_init > h3_init + 0.30,
            "verbatim match_len=12 ({h12_init:.3}) must start well above noisy k=3 ({h3_init:.3})"
        );

        // Observe repeated k=3 misses and k=12 full accepts on slot 0.
        for _ in 0..15 {
            table.observe_commit_with_match_len(0, 1, &[], 5, 6, 5, 3);
            table.observe_commit_with_match_len(0, 1, &[], 5, 6, 11, 12);
        }
        assert!(table.match_len_hazard(3) < 0.25);
        assert!(table.match_len_hazard(12) > 0.94);

        // New request on slot 1 immediately inherits the rank-wide online bucket
        // calibration without resetting back to a flat 0.72 scalar!
        table.seed_prompt(1, 2, &prompt);
        let (_, h3_next) = table
            .query_candidate_inline_for_slot(1, 2, &[901, 902, 100, 101, 102], 6, 3)
            .expect("3-token match on fresh request");
        let (_, h12_next) = table
            .query_candidate_inline_for_slot(
                1,
                2,
                &[200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211],
                6,
                3,
            )
            .expect("12-token match on fresh request");
        assert!(h3_next < 0.25);
        assert!(h12_next > 0.94);
    }

    #[test]
    fn aligned_prompt_window_hits_shared_prefix_across_growing_long_context_turns() {
        // 1. Verify production 65,536-token stride geometry (`stride = 16,384`):
        //    growing turns 68k -> 81.9k share the exact origin 16,384, then step
        //    once to 32,768 for 82k -> 98.3k, keeping window in [49,153..=65,536].
        let big: Vec<u32> = (0..131_072u32).collect();
        for &(len, exp_start) in &[
            (65_536usize, 0usize),
            (66_000, 16_384),
            (72_000, 16_384),
            (81_920, 16_384),
            (81_921, 32_768),
            (98_304, 32_768),
            (100_000, 49_152),
            (131_072, 65_536),
        ] {
            let win = LaneSuffixTable::aligned_prompt_window(&big[..len], 65_536);
            assert_eq!(win.len(), len - exp_start, "len={len}");
            assert_eq!(win[0], exp_start as u32, "len={len} aligned origin");
            assert!(win.len() <= 65_536);
            assert!(win.len() >= 49_152 || len < 49_152);
        }

        // 2. End-to-end cache hit verification across growing >max_window turns
        //    (`max_window_tokens = 8,192`, `stride = 2,048`):
        //    Turns at 8,500 -> 9,000 -> 9,500 -> 10,000 all anchor at 2,048 and
        //    hit `SharedPrefixSaCache` in O(1) instead of missing on every turn.
        let cfg = HybridSpecConfig {
            max_window_tokens: 8_192,
            ..HybridSpecConfig::default()
        };
        let mut table = LaneSuffixTable::new(4, cfg);
        let session: Vec<u32> = (0..14_000u32).map(|i| 10_000 + i).collect();

        // Turn 1 (8,500): anchors at 2,048 -> caches head `[0..2048]` (miss #1)
        // and aligned tail prefix `[2048..8192]` (miss #2).
        table.seed_prompt(0, 1, &session[..8_500]);
        let (_, hits1, misses1, _) = table.prefix_cache_stats();
        assert_eq!((hits1, misses1), (0, 2));

        // Turns 2..4 (9,000, 9,500, 10,000): all anchor at 2,048 -> 3/3 O(1)
        // hits on BOTH head_prefix and shared_prefix (`+6` hits, `0` misses)!
        for (idx, &len) in [9_000usize, 9_500, 10_000].iter().enumerate() {
            table.seed_prompt(0, 2 + idx as u64, &session[..len]);
        }
        let (_, hits4, misses4, _) = table.prefix_cache_stats();
        assert_eq!(
            hits4, 6,
            "growing >max_window turns within stride must hit both head and tail caches"
        );
        assert_eq!(misses4, 2, "zero extra full SAM builds within stride");
        let (local_sam, shared_sam, _) = table.get_dual(0, 4).expect("slot 0 gen 4");
        assert!(shared_sam.is_some());
        assert!(table.head_prefix_arc(0, 4).is_some());
        assert!(
            local_sam.tokens().len() < 2_500,
            "local SAM should hold only delta tail, got {} tokens",
            local_sam.tokens().len()
        );
        // Causal query finds verbatim tokens in early head prefix, aligned
        // shared prefix, AND new delta tail.
        let (ext_head, _) = table
            .query_candidate_inline_for_slot(0, 4, &[10_100, 10_101, 10_102, 10_103, 10_104], 6, 3)
            .expect("match in pinned [0..2048] head prefix");
        assert_eq!(ext_head.as_slice()[0], 10_105);
        let (ext_shared, _) = table
            .query_candidate_inline_for_slot(0, 4, &[13_000, 13_001, 13_002, 13_003, 13_004], 6, 3)
            .expect("match in aligned shared prefix");
        assert_eq!(ext_shared.as_slice()[0], 13_005);
        let (ext_tail, _) = table
            .query_candidate_inline_for_slot(0, 4, &[19_800, 19_801, 19_802, 19_803, 19_804], 6, 3)
            .expect("match in recent delta tail");
        assert_eq!(ext_tail.as_slice()[0], 19_805);

        // Turn 5 (10,500): crosses 10,240 -> head `[0..2048]` STILL HITS (+1 hit),
        // aligned tail steps cleanly once to anchor 4,096 (+1 miss); then
        // Turn 6 (11,500) hits BOTH head and 4,096 tail immediately (+2 hits)!
        table.seed_prompt(0, 5, &session[..10_500]);
        table.seed_prompt(0, 6, &session[..11_500]);
        let (_, hits6, misses6, _) = table.prefix_cache_stats();
        assert_eq!((hits6, misses6), (9, 3));
    }

    #[test]
    fn consecutive_growing_multiturn_and_sibling_sessions_promote_without_skipping_turns() {
        let cfg = HybridSpecConfig {
            max_window_tokens: 32_768,
            ..HybridSpecConfig::default()
        };
        let mut table = LaneSuffixTable::new(4, cfg);
        let session: Vec<u32> = (0..20_000u32).map(|i| 50_000 + i).collect();

        // Turn 1 (2,048): caches 2,048.
        table.seed_prompt(0, 1, &session[..2_048]);
        // Turn 2 (5,120, +3,072 delta): hits 2,048, records 5,120 fingerprint.
        table.seed_prompt(0, 2, &session[..5_120]);
        // Turn 3 (8,192, +3,072 delta): promotes 5,120 AND records 8,192 fingerprint!
        table.seed_prompt(0, 3, &session[..8_192]);
        let (_, shared3, _) = table.get_dual(0, 3).expect("turn 3");
        assert_eq!(shared3.expect("shared3").tokens().len(), 5_120);

        // Turn 4 (11,264, +3,072 delta): must immediately promote 8,192 (NOT stall at 5,120)!
        table.seed_prompt(0, 4, &session[..11_264]);
        let (local4, shared4, _) = table.get_dual(0, 4).expect("turn 4");
        assert_eq!(
            shared4.expect("shared4").tokens().len(),
            8_192,
            "Turn 4 must promote Turn 3's 8,192 prefix without skipping a turn"
        );
        assert_eq!(local4.tokens().len(), 3_072 + SHARED_PREFIX_OVERLAP_TOKENS);

        // Turn 5 (14,336, +3,072 delta): promotes 11,264 on every consecutive turn!
        table.seed_prompt(0, 5, &session[..14_336]);
        let (local5, shared5, _) = table.get_dual(0, 5).expect("turn 5");
        assert_eq!(shared5.expect("shared5").tokens().len(), 11_264);
        assert_eq!(local5.tokens().len(), 3_072 + SHARED_PREFIX_OVERLAP_TOKENS);

        // Heterogeneous siblings sharing a 2,048 repo prefix with a 3,072 unique task:
        // Sibling B's Turn 1 discovers 2,048 shared prefix AND records its own 5,120
        // fingerprint so Sibling B's Turn 2 immediately promotes 5,120!
        let repo: Vec<u32> = (0..2_048u32).map(|i| 300_000 + i).collect();
        let mut sib_a = repo.clone();
        sib_a.extend((0..3_072u32).map(|i| 400_000 + i));
        let mut sib_b_t1 = repo.clone();
        sib_b_t1.extend((0..3_072u32).map(|i| 500_000 + i));
        let mut sib_b_t2 = sib_b_t1.clone();
        sib_b_t2.extend((0..3_072u32).map(|i| 600_000 + i));

        table.seed_prompt(1, 10, &sib_a);
        table.seed_prompt(2, 11, &sib_b_t1); // discovers 2,048 common prefix, records 5,120
        let (_, shared_b1, _) = table.get_dual(2, 11).expect("sib_b t1");
        assert_eq!(shared_b1.expect("shared_b1").tokens().len(), 2_048);

        table.seed_prompt(2, 12, &sib_b_t2); // Turn 2 promotes full 5,120 immediately!
        let (local_b2, shared_b2, _) = table.get_dual(2, 12).expect("sib_b t2");
        assert_eq!(
            shared_b2.expect("shared_b2").tokens().len(),
            5_120,
            "sibling Turn 2 must promote Turn 1's 5,120 prefix immediately"
        );
        assert_eq!(
            local_b2.tokens().len(),
            3_072 + SHARED_PREFIX_OVERLAP_TOKENS
        );
    }

    #[test]
    fn lane_suffix_table_regime_separated_hazards_lift_dsml_value_without_prose_contamination() {
        let cfg = HybridSpecConfig {
            dspark_drafts: 5,
            sa_tail_max_ext: 10,
            min_match_len: 3,
            max_window_tokens: 4096,
            sa_prior_hazard: 0.72,
        };
        let mut table = LaneSuffixTable::new(4, cfg);
        let mut prompt: Vec<u32> = (100..120u32).collect();
        prompt.extend(200..220u32);
        table.seed_prompt(0, 1, &prompt);

        let k5_drafts = [100, 101, 102, 103, 104];
        let (ext_p, h_prose_0) = table
            .query_candidate_inline_for_slot_in_regime(
                0,
                1,
                &k5_drafts,
                6,
                3,
                SaHazardRegime::Prose,
            )
            .expect("k=5 prose match");
        let (ext_d, h_dsml_0) = table
            .query_candidate_inline_for_slot_in_regime(
                0,
                1,
                &k5_drafts,
                6,
                3,
                SaHazardRegime::DsmlValue,
            )
            .expect("k=5 dsml match");
        assert_eq!(ext_p.match_len, 5);
        assert_eq!(ext_d.match_len, 5);
        assert!(
            h_dsml_0 > h_prose_0 + 0.15,
            "DsmlValue k=5 prior ({h_dsml_0:.3}) must start well above Prose ({h_prose_0:.3})"
        );

        // Simulate heavy <think> reasoning k=5 misses on slot 0.
        for _ in 0..25 {
            table.observe_commit_with_match_len_in_regime(
                0,
                1,
                &[],
                5,
                6,
                5,
                5,
                SaHazardRegime::Prose,
            );
        }
        assert!(table.match_len_hazard_in_regime(SaHazardRegime::Prose, 5) < 0.20);
        assert!(
            (table.match_len_hazard_in_regime(SaHazardRegime::DsmlValue, 5) - h_dsml_0).abs()
                < 1e-12,
            "Prose misses must leave DsmlValue k=5 bucket untouched"
        );

        // Same request transitioning from <think> to Mode::DsmlValue gets an immediate
        // large hazard lift on token #0, and a fresh slot inherits full DsmlValue prior.
        let (_, h_slot0_prose) = table
            .query_candidate_inline_for_slot_in_regime(
                0,
                1,
                &k5_drafts,
                6,
                3,
                SaHazardRegime::Prose,
            )
            .unwrap();
        let (_, h_slot0_dsml) = table
            .query_candidate_inline_for_slot_in_regime(
                0,
                1,
                &k5_drafts,
                6,
                3,
                SaHazardRegime::DsmlValue,
            )
            .unwrap();
        assert!(
            h_slot0_dsml > h_slot0_prose + 0.25,
            "transitioning same request to DsmlValue ({h_slot0_dsml:.3}) must lift well above Prose ({h_slot0_prose:.3})"
        );

        table.seed_prompt(1, 2, &prompt);
        let (_, h_slot1_dsml) = table
            .query_candidate_inline_for_slot_in_regime(
                1,
                2,
                &k5_drafts,
                6,
                3,
                SaHazardRegime::DsmlValue,
            )
            .unwrap();
        assert!((h_slot1_dsml - h_dsml_0).abs() < 1e-12);

        // Verbatim DsmlValue hits push DsmlValue up without inflating Prose.
        let prose_before = table.match_len_hazard_in_regime(SaHazardRegime::Prose, 5);
        for _ in 0..25 {
            table.observe_commit_with_match_len_in_regime(
                1,
                2,
                &[],
                5,
                6,
                11,
                5,
                SaHazardRegime::DsmlValue,
            );
        }
        assert!(table.match_len_hazard_in_regime(SaHazardRegime::DsmlValue, 5) > 0.94);
        assert!(
            (table.match_len_hazard_in_regime(SaHazardRegime::Prose, 5) - prose_before).abs()
                < 1e-12
        );
    }

    #[test]
    fn lane_suffix_table_shrinks_oversized_slot_on_release_and_small_reseed_and_tracks_bytes() {
        let mut table = LaneSuffixTable::new(4, HybridSpecConfig::default());
        assert_eq!(table.prefix_cache_bytes(), 0);
        assert_eq!(table.slot_table_bytes(), 0);

        // Seed a shared 2,048-token prefix in slot 0 so `prefix_cache` holds it,
        // then simulate a long unshared tail (`24k` unique tokens) on slot 1 that
        // hits only the 2,048-token prefix -> slot 1's mutable `entry.sam` spikes
        // well past `SLOT_SAM_MAX_RETAIN_BYTES` (2 MiB).
        let base: Vec<u32> = (0..2_048u32).map(|i| i + 100).collect();
        table.seed_prompt(0, 1, &base);
        let cache_bytes_after_base = table.prefix_cache_bytes();
        assert!(cache_bytes_after_base > 0);

        let mut spike_prompt = base.clone();
        spike_prompt.extend((0..32_000u32).map(|i| (i.wrapping_mul(2654435761) >> 18) + 50_000));
        table.seed_prompt(1, 2, &spike_prompt);
        let slot1_peak = table.entries[1]
            .as_ref()
            .expect("slot 1 populated")
            .sam
            .heap_bytes();
        assert!(
            slot1_peak > SLOT_SAM_MAX_RETAIN_BYTES,
            "expected slot 1 SAM spike > 2 MiB, got {slot1_peak}"
        );
        assert!(table.slot_table_bytes() >= slot1_peak);

        // 1. Small-delta reseed on slot 1 (hits shared `base` with tiny delta)
        //    shrinks the oversized slot SAM immediately.
        let mut small_follow = base.clone();
        small_follow.extend_from_slice(&[7, 8, 9, 10]);
        table.seed_prompt(1, 3, &small_follow);
        let slot1_after_reseed = table.entries[1]
            .as_ref()
            .expect("slot 1 populated")
            .sam
            .heap_bytes();
        assert!(
            slot1_after_reseed < 256 * 1024,
            "small-delta reseed must shrink oversized slot SAM, got {slot1_after_reseed}"
        );

        // 2. Medium-delta reseed (`10k` tokens > old `8k` cliff) after a huge
        //    `100k`-token spike must still shrink proportionally instead of
        //    ratcheting the slot to its prior spike capacity (re `rv11483`).
        let mut huge_spike = base.clone();
        huge_spike.extend((0..100_000u32).map(|i| (i.wrapping_mul(2654435761) >> 16) + 90_000));
        table.seed_prompt(1, 4, &huge_spike);
        let huge_peak = table.entries[1].as_ref().unwrap().sam.heap_bytes();
        assert!(
            huge_peak > 6 * 1024 * 1024,
            "expected 100k-token spike > 6 MiB, got {huge_peak}"
        );
        let mut medium_follow = base.clone();
        medium_follow.extend((0..10_000u32).map(|i| (i.wrapping_mul(1103515245) >> 18) + 70_000));
        table.seed_prompt(1, 5, &medium_follow);
        let medium_after = table.entries[1].as_ref().unwrap().sam.heap_bytes();
        assert!(
            medium_after < huge_peak / 2,
            "10k-token reseed must shrink prior 100k spike (before={huge_peak}, after={medium_after})"
        );

        // 3. Re-spike slot 1 with a distinct unshared tail, then release_slot:
        //    drops shared Arcs AND shrinks the oversized slot SAM back down.
        let mut spike_prompt_2 = base.clone();
        spike_prompt_2.extend((0..32_000u32).map(|i| (i.wrapping_mul(1664525) >> 18) + 110_000));
        table.seed_prompt(1, 6, &spike_prompt_2);
        assert!(table.entries[1].as_ref().unwrap().sam.heap_bytes() > SLOT_SAM_MAX_RETAIN_BYTES);
        assert!(table.entries[1].as_ref().unwrap().shared_prefix.is_some());

        // Mismatched generation must be ignored.
        table.release_slot(1, 999);
        assert!(table.entries[1].as_ref().unwrap().shared_prefix.is_some());

        // Matching generation releases Arcs and shrinks oversized buffer.
        table.release_slot(1, 6);
        let slot1 = table.entries[1].as_ref().expect("slot 1 entry retained");
        assert!(slot1.shared_prefix.is_none());
        assert!(slot1.head_prefix.is_none());
        assert!(
            slot1.sam.heap_bytes() < 4_096,
            "release_slot must shrink oversized SAM, got {}",
            slot1.sam.heap_bytes()
        );
    }
}
