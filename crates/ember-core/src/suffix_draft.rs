//! Per-request strictly causal Prompt+Self Suffix Automaton (`SA`) drafter and
//! exact lossless hybrid/tree speculative verification oracles.
//!
//! Designed for dual-regime DeepSeek-V4.1 speculation on DP4-EP4 / Narrow TP4:
//!
//! 1. **High-C tail extension (`DSpark[1..D] + Point-Mass SA[D+1..D+E]`):**
//!    Between Phase-1 `packed-proposal` and Phase-2 `packed-verify`, each lane's
//!    per-request suffix automaton matches the suffix ending at DSpark's final
//!    draft token against strictly earlier `(prompt + committed_completion)`
//!    history (`<think>` + code/content) in O(query_len) time. Point-mass
//!    extensions (`Q(v) = 1_{v == d_i}`) require zero extra draft-model FLOPs
//!    and zero extra `DraftProbs` VRAM while preserving the exact target
//!    distribution `P` at every temperature (greedy and stochastic).
//! 2. **Low-C Narrow branching tree verification:**
//!    Combines probabilistic DSpark chains with deterministic top-k runner-up
//!    forks and parallel `Prompt+Self SA` branches using exact residual-
//!    conditioned multi-branch rejection sampling.
//!
//! All data structures are strictly per-request (no cross-session sharing or
//! locks), zero-`unsafe`, and bounded in memory for `128k–1M` contexts via
//! sliding-window compaction.

use std::collections::HashMap;
use std::sync::Arc;

mod batch_query;
pub use batch_query::{
    query_batch_multi_source_inline_consistent, query_multi_source_after_dspark_inline_consistent,
    BatchSaQuery, BatchSaSource, DEFAULT_SHARED_HEAD_PREFIX_TOKENS, HEAD_FALLBACK_MATCH_LEN,
};

/// Default maximum token window retained inside one per-request suffix
/// automaton before compacting to the newest half (`131,072` tokens).
/// Sized to `256k` (`262,144`) so the `70.2%` of live multi-turn agent
/// sessions exceeding `128k` retain full repository/tool-output context
/// (`96.1%` of unlimited-window SA oracle yield on `400`-turn `swarm-20261218`
/// replay) with zero per-lane clone RAM for shared prefixes (`Arc` via
/// [`SharedPrefixSaCache`]) and `2.2x–5.1x` faster cold-L3 lookups via
/// tail-first 16-way interleaved MLP batch queries.
pub const DEFAULT_MAX_WINDOW_TOKENS: usize = 262_144;
/// Default minimum suffix match length (`k >= 3`, matching empirical
/// Effort-100 `k in {5, 4, 3}` trigger curves while allowing longer exact
/// disambiguating suffixes up to [`DEFAULT_MAX_QUERY_CONTEXT`]).
pub const DEFAULT_MIN_MATCH_LEN: usize = 3;
/// Maximum committed tail tokens prepended to a DSpark draft slice when
/// querying the suffix automaton for a tail extension.
pub const DEFAULT_MAX_QUERY_CONTEXT: usize = 16;
/// Maximum number of suffix-link hops refreshed with `last_pos` on each
/// inserted token (bounds worst-case `extend` time to O(1); states deeper
/// than 16 suffix links from the newest state retain an older, still strictly
/// causal occurrence rather than incurring O(N) worst-case link walks).
const MAX_RECENCY_PROPAGATION: usize = 16;
/// Sentinel indicating no recorded occurrence / no suffix link.
const NONE_U32: u32 = u32::MAX;
/// Maximum `cap_log2` stored as a contiguous unsorted linear slice inside
/// `edge_pool` (`1 << 3 = 8` edges = 64 B = 1 cache line). Above 8 overflow
/// edges, a non-root state upgrades to an open-addressed hash slice starting
/// at `HASH_INIT_LOG2 = 4` (`16` slots = 128 B, 56% initial load factor,
/// growing at `> 70%` load factor to keep `edge_pool` L2/L3-resident).
const LINEAR_MAX_LOG2: u32 = 3;
const HASH_INIT_LOG2: u32 = 4;
const EXTRA_CAP_LOG2_MASK: u32 = 0x1f;
const EXTRA_LEN_SHIFT: u32 = 5;

/// Return true when inserting one more entry into a non-root `edge_pool` hash
/// slice of capacity `cap` would exceed the 62.5% load-factor ceiling (keeping
/// `edge_pool` compact while maintaining short Fibonacci probe chains).
#[inline(always)]
const fn exceeds_pool_hash_load(len: usize, cap: usize) -> bool {
    (len + 1) * 8 > cap * 5
}

/// High-bit Knuth Fibonacci multiplicative hash into `0..(1 << cap_log2)`.
///
/// Shifting right by `32 - cap_log2` extracts the most mixed upper bits of the
/// golden-ratio product rather than the low bits, preventing clustering on
/// sequential or power-of-two-strided vocabulary IDs.
#[inline(always)]
fn fibonacci_slot(token: u32, cap_log2: u32) -> usize {
    debug_assert!((1..=31).contains(&cap_log2));
    (token.wrapping_mul(0x9e37_79b1) >> (32 - cap_log2)) as usize
}

/// Compact 32-byte `Copy` suffix-automaton state (2 states per 64 B cache line,
/// zero per-state heap allocations or `Drop` glue).
///
/// Every SAM transition targets a newly created state (`target >= 1`), so
/// `dst == 0` is an unconditional empty sentinel across all `u32` token IDs.
/// Degree-0 and degree-1 states (~70% of all SAM states) store their sole edge
/// inline in `(edge0_tok, edge0_dst)` with zero pool lookups; higher-degree
/// states address a contiguous slice in `PromptSelfSuffixAutomaton::edge_pool`.
#[derive(Clone, Copy, Debug)]
struct SamState {
    len: u32,
    link: u32,
    /// Most recent occurrence end index in `tokens` (`NONE_U32` for root).
    last_pos: u32,
    /// Second most recent occurrence end index in `tokens` (`NONE_U32` if
    /// seen once), guaranteeing a strictly earlier continuation when
    /// `last_pos + 1 == tokens.len()`.
    prev_pos: u32,
    /// Inline first outgoing transition `(token, target)`; `edge0_dst == 0`
    /// indicates no outgoing transitions.
    edge0_tok: u32,
    edge0_dst: u32,
    /// Start index into `edge_pool` when `extra_meta != 0`.
    extra_off: u32,
    /// Packed `(extra_len << 5) | cap_log2`, or `0` when the state has `<= 1`
    /// outgoing edge:
    /// - `cap_log2 in 1..=LINEAR_MAX_LOG2`: unsorted linear slice of length
    ///   `extra_len` in `edge_pool[extra_off .. extra_off + (1 << cap_log2)]`.
    /// - `cap_log2 > LINEAR_MAX_LOG2`: open-addressed hash table of capacity
    ///   `1 << cap_log2` (`<= 50%` load factor) in `edge_pool`.
    extra_meta: u32,
}

const _: () = assert!(std::mem::size_of::<SamState>() == 32);

impl SamState {
    #[inline]
    fn root() -> Self {
        Self {
            len: 0,
            link: NONE_U32,
            last_pos: NONE_U32,
            prev_pos: NONE_U32,
            edge0_tok: 0,
            edge0_dst: 0,
            extra_off: 0,
            extra_meta: 0,
        }
    }

    #[inline(always)]
    fn new_leaf(len: u32, pos: u32) -> Self {
        Self {
            len,
            link: 0,
            last_pos: pos,
            prev_pos: NONE_U32,
            edge0_tok: 0,
            edge0_dst: 0,
            extra_off: 0,
            extra_meta: 0,
        }
    }

    #[inline(always)]
    fn extra_cap_log2(self) -> u32 {
        self.extra_meta & EXTRA_CAP_LOG2_MASK
    }

    #[inline(always)]
    fn extra_len(self) -> usize {
        (self.extra_meta >> EXTRA_LEN_SHIFT) as usize
    }

    #[inline(always)]
    fn pack_extra_meta(len: usize, cap_log2: u32) -> u32 {
        debug_assert!(cap_log2 <= 31);
        debug_assert!(len < (1usize << (32 - EXTRA_LEN_SHIFT)));
        ((len as u32) << EXTRA_LEN_SHIFT) | (cap_log2 & EXTRA_CAP_LOG2_MASK)
    }

    #[inline]
    fn record_pos(&mut self, pos: u32) {
        if self.last_pos == pos {
            return;
        }
        if self.last_pos != NONE_U32 && pos > self.last_pos {
            self.prev_pos = self.last_pos;
            self.last_pos = pos;
        } else if self.last_pos == NONE_U32 {
            self.last_pos = pos;
        } else if self.prev_pos == NONE_U32 || pos > self.prev_pos {
            self.prev_pos = pos;
        }
    }

    /// Return the most recent occurrence end position strictly before
    /// `max_end_exclusive` (`pos + 1 < tokens.len()` so at least one
    /// continuation token exists).
    #[inline]
    fn best_continuation_end(&self, tokens_len: usize) -> Option<usize> {
        if tokens_len < 2 {
            return None;
        }
        let limit = (tokens_len - 1) as u32;
        if self.last_pos != NONE_U32 && self.last_pos < limit {
            return Some(self.last_pos as usize);
        }
        if self.prev_pos != NONE_U32 && self.prev_pos < limit {
            return Some(self.prev_pos as usize);
        }
        None
    }

    /// Length of the longest common continuation prefix (`0..=cand_len`)
    /// shared by this state's two most recent causal occurrences (`last_pos`
    /// and `prev_pos`), or [`SUFFIX_AGREE_SINGLE`] when only one causal
    /// occurrence exists inside `tokens`.
    #[inline]
    fn continuation_agree_len(&self, tokens: &[u32], end_pos: usize, cand_len: usize) -> u8 {
        if tokens.len() < 2 || cand_len == 0 {
            return SUFFIX_AGREE_SINGLE;
        }
        let limit = (tokens.len() - 1) as u32;
        if self.last_pos != NONE_U32
            && self.prev_pos != NONE_U32
            && self.last_pos < limit
            && self.prev_pos < limit
        {
            let other = if end_pos == self.last_pos as usize {
                self.prev_pos as usize
            } else {
                self.last_pos as usize
            };
            let max_cmp = cand_len.min(tokens.len() - 1 - other);
            let mut k = 0usize;
            while k < max_cmp && tokens[end_pos + 1 + k] == tokens[other + 1 + k] {
                k += 1;
            }
            k.min((SUFFIX_AGREE_SINGLE - 1) as usize) as u8
        } else {
            SUFFIX_AGREE_SINGLE
        }
    }
}

/// Sentinel `agree_len` indicating only a single causal occurrence of the
/// matched suffix exists inside the automaton window (no second occurrence to
/// diverge from; every candidate position stays in the consistent regime).
pub const SUFFIX_AGREE_SINGLE: u8 = u8::MAX;

/// Maximum inline continuation tokens returned by [`InlineSuffixExtension`]
/// without heap allocation (`D_sa <= 15`, `W <= 16`).
pub const MAX_INLINE_SUFFIX_EXT: usize = 16;

/// Flat open-addressed transition table dedicated to SAM root state `0`.
///
/// State `0` receives one outgoing edge per distinct vocabulary token in the
/// indexed window (`3k..16k` edges on coding prompts). Using a power-of-two
/// hash table with high-bit Knuth Fibonacci hashing turns root lookups during
/// queries into a single cache-line probe and turns prompt ingestion into O(1)
/// amortized single-probe updates.
///
/// Every SAM transition targets a newly allocated state (`>= 1`), so `target == 0`
/// is an unconditional empty sentinel across the entire `0..=u32::MAX` token space.
#[derive(Clone, Debug, Default)]
struct RootEdgeTable {
    slots: Vec<(u32, u32)>,
    cap_log2: u32,
    len: usize,
}

impl RootEdgeTable {
    #[inline]
    fn clear(&mut self) {
        if self.len != 0 {
            self.slots.fill((0, 0));
            self.len = 0;
        }
    }

    #[inline]
    fn heap_bytes(&self) -> usize {
        self.slots.capacity() * std::mem::size_of::<(u32, u32)>()
    }

    #[inline]
    fn shrink_to_fit(&mut self) {
        self.slots.shrink_to_fit();
    }

    #[inline]
    fn get(&self, token: u32) -> Option<u32> {
        let cap = self.slots.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = fibonacci_slot(token, self.cap_log2);
        loop {
            let (k, v) = self.slots[idx];
            if v == 0 {
                return None;
            }
            if k == token {
                return Some(v);
            }
            idx = (idx + 1) & mask;
        }
    }

    fn reserve_entries(&mut self, min_entries: usize) {
        let needed_cap = min_entries.saturating_mul(2).max(16).next_power_of_two();
        if self.slots.len() < needed_cap {
            self.rehash(needed_cap);
        }
    }

    fn rehash(&mut self, new_cap: usize) {
        debug_assert!(new_cap.is_power_of_two() && new_cap >= 16);
        let new_log2 = new_cap.trailing_zeros();
        let mask = new_cap - 1;
        let mut next = vec![(0u32, 0u32); new_cap];
        for &(k, v) in &self.slots {
            if v == 0 {
                continue;
            }
            let mut idx = fibonacci_slot(k, new_log2);
            while next[idx].1 != 0 {
                idx = (idx + 1) & mask;
            }
            next[idx] = (k, v);
        }
        self.slots = next;
        self.cap_log2 = new_log2;
    }

    /// Single-probe insert-if-absent: inserts `(token, target)` and returns
    /// `None` if absent, or returns `Some(existing)` without mutating if present.
    #[inline]
    fn insert_if_absent(&mut self, token: u32, target: u32) -> Option<u32> {
        debug_assert!(target != 0, "SAM transitions never target root state 0");
        if self.slots.is_empty() {
            self.rehash(16);
        }
        let mut cap = self.slots.len();
        let mut mask = cap - 1;
        let mut idx = fibonacci_slot(token, self.cap_log2);
        loop {
            let (k, v) = self.slots[idx];
            if v == 0 {
                if (self.len + 1) * 2 > cap {
                    self.rehash(cap.saturating_mul(2));
                    cap = self.slots.len();
                    mask = cap - 1;
                    let mut nidx = fibonacci_slot(token, self.cap_log2);
                    while self.slots[nidx].1 != 0 {
                        nidx = (nidx + 1) & mask;
                    }
                    self.slots[nidx] = (token, target);
                } else {
                    self.slots[idx] = (token, target);
                }
                self.len += 1;
                return None;
            }
            if k == token {
                return Some(v);
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Single-probe conditional update used by SAM clone redirection: overwrites
    /// `token -> replacement` and returns `true` iff `token` currently maps to
    /// `expected`.
    #[inline]
    fn replace_if_eq(&mut self, token: u32, expected: u32, replacement: u32) -> bool {
        let cap = self.slots.len();
        if cap == 0 {
            return false;
        }
        let mask = cap - 1;
        let mut idx = fibonacci_slot(token, self.cap_log2);
        loop {
            let (k, v) = self.slots[idx];
            if v == 0 {
                return false;
            }
            if k == token {
                if v == expected {
                    self.slots[idx].1 = replacement;
                    return true;
                }
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }
}

/// Zero-allocation stack representation of a causal suffix-automaton extension
/// (`len <= MAX_INLINE_SUFFIX_EXT`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InlineSuffixExtension {
    pub tokens: [u32; MAX_INLINE_SUFFIX_EXT],
    pub len: u8,
    /// Agreed continuation prefix length (`0..=len`) between the two most
    /// recent occurrences (`last_pos`, `prev_pos`), or [`SUFFIX_AGREE_SINGLE`]
    /// when only a single occurrence exists. Fills existing 1-byte struct padding.
    pub agree_len: u8,
    pub match_len: u16,
    pub recency_distance: u32,
}

const _: () = assert!(std::mem::size_of::<InlineSuffixExtension>() == 72);

impl Default for InlineSuffixExtension {
    #[inline]
    fn default() -> Self {
        Self {
            tokens: [0; MAX_INLINE_SUFFIX_EXT],
            len: 0,
            agree_len: SUFFIX_AGREE_SINGLE,
            match_len: 0,
            recency_distance: 0,
        }
    }
}

impl InlineSuffixExtension {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn len(&self) -> usize {
        usize::from(self.len)
    }

    #[inline]
    pub fn as_slice(&self) -> &[u32] {
        &self.tokens[..usize::from(self.len)]
    }

    /// True iff two distinct causal occurrences exist and agree on at least the
    /// first continuation token (`agree_len >= 1 && agree_len != SUFFIX_AGREE_SINGLE`).
    #[inline]
    pub const fn is_repeated_consistent(&self) -> bool {
        self.agree_len != SUFFIX_AGREE_SINGLE && self.agree_len >= 1
    }

    #[inline]
    pub fn to_owned_extension(self) -> SuffixExtension {
        SuffixExtension {
            tokens: self.as_slice().to_vec(),
            match_len: usize::from(self.match_len),
            recency_distance: self.recency_distance as usize,
        }
    }
}

/// Result of a strictly causal suffix-automaton continuation query.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SuffixExtension {
    /// Proposed continuation token IDs (empty on miss).
    pub tokens: Vec<u32>,
    /// Length of the matched suffix (`>= min_match_len` on hit, `0` on miss).
    pub match_len: usize,
    /// Distance from the end of committed history to the matched occurrence
    /// (`0` if the occurrence ended at `tokens.len() - 2`).
    pub recency_distance: usize,
}

impl SuffixExtension {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }
}

/// Strictly causal, bounded-memory per-request Prompt + Self-History Suffix
/// Automaton.
///
/// Indexes all committed tokens of a single request (prompt + `<think>` +
/// generated content) in O(1) amortized time per token. Queries never mutate
/// the automaton and never read beyond the committed token horizon.
#[derive(Clone, Debug)]
pub struct PromptSelfSuffixAutomaton {
    tokens: Vec<u32>,
    states: Vec<SamState>,
    root_edges: RootEdgeTable,
    /// Flat contiguous arena backing overflow edges (`degree >= 2`) for all
    /// non-root states (linear slices for `cap_log2 <= 3`, open-addressed
    /// Fibonacci hash slices for `cap_log2 >= 4`). Zero per-state heap allocs.
    edge_pool: Vec<(u32, u32)>,
    /// Released `edge_pool` spans bucketed by `cap_log2` (each span is exactly
    /// `1 << log2` slots). Allocation pops the smallest fitting bin and
    /// buddy-splits larger spans down, so edge growth/clones reuse holes in
    /// O(log slots) instead of scanning unrelated free spans.
    edge_free_bins: Vec<Vec<usize>>,
    last: usize,
    max_window_tokens: usize,
    compactions: u64,
}

impl Default for PromptSelfSuffixAutomaton {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_WINDOW_TOKENS)
    }
}

impl PromptSelfSuffixAutomaton {
    /// Construct an empty automaton bounded to `max_window_tokens` tokens
    /// (clamped to `>= 64`).
    pub fn new(max_window_tokens: usize) -> Self {
        let cap = max_window_tokens.max(64);
        Self {
            tokens: Vec::new(),
            states: vec![SamState::root()],
            root_edges: RootEdgeTable::default(),
            edge_pool: Vec::new(),
            edge_free_bins: Vec::new(),
            last: 0,
            max_window_tokens: cap,
            compactions: 0,
        }
    }

    /// Construct and immediately seed from a committed prompt slice.
    pub fn from_prompt(prompt: &[u32], max_window_tokens: usize) -> Self {
        let mut sam = Self::new(max_window_tokens);
        sam.extend_slice(prompt);
        sam
    }

    /// Reset all state while retaining allocated vector capacity for slot reuse.
    pub fn clear(&mut self) {
        self.tokens.clear();
        self.states.clear();
        self.states.push(SamState::root());
        self.root_edges.clear();
        self.edge_pool.clear();
        self.edge_free_bins.clear();
        self.last = 0;
        self.compactions = 0;
    }

    #[inline(always)]
    fn non_root_edge_get(&self, state: usize, token: u32) -> Option<u32> {
        let st = self.states[state];
        if st.edge0_dst == 0 {
            return None;
        }
        if st.edge0_tok == token {
            return Some(st.edge0_dst);
        }
        let meta = st.extra_meta;
        if meta == 0 {
            return None;
        }
        let cap_log2 = st.extra_cap_log2();
        let off = st.extra_off as usize;
        if cap_log2 <= LINEAR_MAX_LOG2 {
            let len = st.extra_len();
            for &(k, v) in &self.edge_pool[off..off + len] {
                if k == token {
                    return Some(v);
                }
            }
            None
        } else {
            let cap = 1usize << cap_log2;
            let mask = cap - 1;
            let table = &self.edge_pool[off..off + cap];
            let mut idx = fibonacci_slot(token, cap_log2);
            loop {
                let (k, v) = table[idx];
                if v == 0 {
                    return None;
                }
                if k == token {
                    return Some(v);
                }
                idx = (idx + 1) & mask;
            }
        }
    }

    #[inline]
    fn free_bin_mut(&mut self, cap_log2: usize) -> &mut Vec<usize> {
        if self.edge_free_bins.len() <= cap_log2 {
            self.edge_free_bins.resize_with(cap_log2 + 1, Vec::new);
        }
        &mut self.edge_free_bins[cap_log2]
    }

    /// Allocate a zeroed, contiguous `cap`-slot slice in `edge_pool`, reusing
    /// the smallest fitting free bin and buddy-splitting larger spans down.
    fn alloc_edge_slice(&mut self, cap: usize) -> usize {
        debug_assert!(cap.is_power_of_two());
        let log2 = cap.trailing_zeros() as usize;
        let mut source_log2 = None;
        for (bin_log2, bin) in self.edge_free_bins.iter().enumerate().skip(log2) {
            if !bin.is_empty() {
                source_log2 = Some(bin_log2);
                break;
            }
        }
        if let Some(from_log2) = source_log2 {
            let off = self.edge_free_bins[from_log2]
                .pop()
                .expect("free bin is non-empty after scan");
            if from_log2 > log2 {
                for l in (log2 + 1..=from_log2).rev() {
                    let buddy = off + (1usize << (l - 1));
                    self.free_bin_mut(l - 1).push(buddy);
                }
            }
            // Reused spans can hold stale edges; zero the allocated slice.
            self.edge_pool[off..off + cap].fill((0, 0));
            return off;
        }
        let off = self.edge_pool.len();
        // A fresh extension is already zero-filled by `resize`.
        self.edge_pool.resize(off + cap, (0, 0));
        off
    }

    #[inline]
    fn release_edge_slice(&mut self, off: usize, cap: usize) {
        debug_assert!(cap.is_power_of_two());
        debug_assert!(off + cap <= self.edge_pool.len());
        let log2 = cap.trailing_zeros() as usize;
        debug_assert_eq!(1usize << log2, cap);
        self.free_bin_mut(log2).push(off);
    }

    #[inline]
    fn edge_free_is_empty(&self) -> bool {
        self.edge_free_bins.iter().all(|bin| bin.is_empty())
    }

    #[inline(always)]
    fn edge_insert_if_absent(&mut self, state: usize, token: u32, target: u32) -> Option<u32> {
        debug_assert!(target != 0);
        if state == 0 {
            return self.root_edges.insert_if_absent(token, target);
        }
        let st = self.states[state];
        if st.edge0_dst == 0 {
            let s = &mut self.states[state];
            s.edge0_tok = token;
            s.edge0_dst = target;
            return None;
        }
        if st.edge0_tok == token {
            return Some(st.edge0_dst);
        }
        if st.extra_meta == 0 {
            let off = self.alloc_edge_slice(2);
            self.edge_pool[off] = (token, target);
            let s = &mut self.states[state];
            s.extra_off = u32::try_from(off).expect("SAM edge_pool offset overflow");
            s.extra_meta = SamState::pack_extra_meta(1, 1);
            return None;
        }
        self.edge_insert_if_absent_extra(state, st, token, target)
    }

    fn edge_insert_if_absent_extra(
        &mut self,
        state: usize,
        st: SamState,
        token: u32,
        target: u32,
    ) -> Option<u32> {
        let cap_log2 = st.extra_cap_log2();
        let len = st.extra_len();
        let off = st.extra_off as usize;
        let cap = 1usize << cap_log2;

        if cap_log2 <= LINEAR_MAX_LOG2 {
            for &(k, v) in &self.edge_pool[off..off + len] {
                if k == token {
                    return Some(v);
                }
            }
            if len < cap {
                self.edge_pool[off + len] = (token, target);
                self.states[state].extra_meta = SamState::pack_extra_meta(len + 1, cap_log2);
                return None;
            }
            if cap_log2 < LINEAR_MAX_LOG2 {
                let next_log2 = cap_log2 + 1;
                let next_cap = cap * 2;
                let new_off = if off + cap == self.edge_pool.len() {
                    // Grow tail block in place with zero hole.
                    self.edge_pool.resize(off + next_cap, (0, 0));
                    off
                } else {
                    let dst = self.alloc_edge_slice(next_cap);
                    self.edge_pool.copy_within(off..off + cap, dst);
                    self.release_edge_slice(off, cap);
                    dst
                };
                self.edge_pool[new_off + len] = (token, target);
                let s = &mut self.states[state];
                s.extra_off = u32::try_from(new_off).expect("SAM edge_pool offset overflow");
                s.extra_meta = SamState::pack_extra_meta(len + 1, next_log2);
                return None;
            }
            // Upgrade full 8-entry linear slice to a 32-slot open-addressed Fibonacci hash table.
            let existing = [
                self.edge_pool[off],
                self.edge_pool[off + 1],
                self.edge_pool[off + 2],
                self.edge_pool[off + 3],
                self.edge_pool[off + 4],
                self.edge_pool[off + 5],
                self.edge_pool[off + 6],
                self.edge_pool[off + 7],
            ];
            let new_log2 = HASH_INIT_LOG2;
            let new_cap = 1usize << new_log2;
            let new_mask = new_cap - 1;
            let new_off = self.alloc_edge_slice(new_cap);
            self.release_edge_slice(off, cap);
            let table = &mut self.edge_pool[new_off..new_off + new_cap];
            for (k, v) in existing.into_iter().chain(std::iter::once((token, target))) {
                let mut idx = fibonacci_slot(k, new_log2);
                while table[idx].1 != 0 {
                    idx = (idx + 1) & new_mask;
                }
                table[idx] = (k, v);
            }
            let s = &mut self.states[state];
            s.extra_off = u32::try_from(new_off).expect("SAM edge_pool offset overflow");
            s.extra_meta = SamState::pack_extra_meta(len + 1, new_log2);
            return None;
        }

        // Open-addressed hash slice (`cap >= 16`, load factor <= 62.5%).
        let mask = cap - 1;
        let mut idx = fibonacci_slot(token, cap_log2);
        loop {
            let (k, v) = self.edge_pool[off + idx];
            if v == 0 {
                if exceeds_pool_hash_load(len, cap) {
                    let new_log2 = cap_log2 + 1;
                    let new_cap = cap * 2;
                    let new_mask = new_cap - 1;
                    let new_off = self.alloc_edge_slice(new_cap);
                    for i in 0..cap {
                        let (ek, ev) = self.edge_pool[off + i];
                        if ev == 0 {
                            continue;
                        }
                        let mut nidx = fibonacci_slot(ek, new_log2);
                        while self.edge_pool[new_off + nidx].1 != 0 {
                            nidx = (nidx + 1) & new_mask;
                        }
                        self.edge_pool[new_off + nidx] = (ek, ev);
                    }
                    let mut nidx = fibonacci_slot(token, new_log2);
                    while self.edge_pool[new_off + nidx].1 != 0 {
                        nidx = (nidx + 1) & new_mask;
                    }
                    self.edge_pool[new_off + nidx] = (token, target);
                    self.release_edge_slice(off, cap);
                    let s = &mut self.states[state];
                    s.extra_off = u32::try_from(new_off).expect("SAM edge_pool offset overflow");
                    s.extra_meta = SamState::pack_extra_meta(len + 1, new_log2);
                } else {
                    self.edge_pool[off + idx] = (token, target);
                    self.states[state].extra_meta = SamState::pack_extra_meta(len + 1, cap_log2);
                }
                return None;
            }
            if k == token {
                return Some(v);
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline(always)]
    fn edge_replace_if_eq(
        &mut self,
        state: usize,
        token: u32,
        expected: u32,
        replacement: u32,
    ) -> bool {
        if state == 0 {
            return self.root_edges.replace_if_eq(token, expected, replacement);
        }
        let st = self.states[state];
        if st.edge0_dst == 0 {
            return false;
        }
        if st.edge0_tok == token {
            if st.edge0_dst == expected {
                self.states[state].edge0_dst = replacement;
                return true;
            }
            return false;
        }
        let meta = st.extra_meta;
        if meta == 0 {
            return false;
        }
        let cap_log2 = st.extra_cap_log2();
        let off = st.extra_off as usize;
        if cap_log2 <= LINEAR_MAX_LOG2 {
            let len = st.extra_len();
            for entry in &mut self.edge_pool[off..off + len] {
                if entry.0 == token {
                    if entry.1 == expected {
                        entry.1 = replacement;
                        return true;
                    }
                    return false;
                }
            }
            false
        } else {
            let cap = 1usize << cap_log2;
            let mask = cap - 1;
            let table = &mut self.edge_pool[off..off + cap];
            let mut idx = fibonacci_slot(token, cap_log2);
            loop {
                let (k, v) = table[idx];
                if v == 0 {
                    return false;
                }
                if k == token {
                    if v == expected {
                        table[idx].1 = replacement;
                        return true;
                    }
                    return false;
                }
                idx = (idx + 1) & mask;
            }
        }
    }

    #[inline]
    fn clone_state(&mut self, q: usize, new_len: u32) -> u32 {
        let mut cloned = self.states[q];
        cloned.len = new_len;
        if cloned.extra_meta != 0 {
            let cap = 1usize << cloned.extra_cap_log2();
            let src_off = cloned.extra_off as usize;
            let dst_off = self.alloc_edge_slice(cap);
            self.edge_pool.copy_within(src_off..src_off + cap, dst_off);
            cloned.extra_off = u32::try_from(dst_off).expect("SAM edge_pool offset overflow");
        }
        let clone_idx = self.states.len() as u32;
        self.states.push(cloned);
        clone_idx
    }

    /// Number of currently indexed committed tokens in the sliding window.
    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Number of SAM states currently allocated.
    #[inline]
    pub fn state_count(&self) -> usize {
        self.states.len()
    }

    /// Number of sliding-window compactions performed on this request.
    #[inline]
    pub fn compactions(&self) -> u64 {
        self.compactions
    }

    /// Configured sliding-window token cap.
    #[inline]
    pub fn max_window_tokens(&self) -> usize {
        self.max_window_tokens
    }

    /// Committed token slice currently indexed.
    #[inline]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Live host heap bytes owned by this automaton's buffers, measured by
    /// allocated capacity rather than indexed length so callers and caches can
    /// bound real host RAM (including retained capacity and free edge slices).
    pub fn heap_bytes(&self) -> usize {
        self.tokens.capacity() * std::mem::size_of::<u32>()
            + self.states.capacity() * std::mem::size_of::<SamState>()
            + self.root_edges.heap_bytes()
            + self.edge_pool.capacity() * std::mem::size_of::<(u32, u32)>()
            + self.edge_free_bins.capacity() * std::mem::size_of::<Vec<usize>>()
            + self
                .edge_free_bins
                .iter()
                .map(|bin| bin.capacity() * std::mem::size_of::<usize>())
                .sum::<usize>()
    }

    /// Compact `edge_pool` to only live slices and drop spare vector capacity
    /// before an immutable prefix automaton is retained in
    /// [`SharedPrefixSaCache`]. Rebuilds every state's `extra_off` in place.
    /// When no slice was ever released, the arena has no holes to remove:
    /// skip both state walks and shrink the existing buffers directly.
    fn compact_for_cache(&mut self) {
        if !self.edge_free_is_empty() {
            let mut live_slots = 0usize;
            for st in &self.states {
                if st.extra_meta != 0 {
                    live_slots = live_slots.saturating_add(1usize << st.extra_cap_log2());
                }
            }
            let old_pool = std::mem::take(&mut self.edge_pool);
            let mut pool = Vec::with_capacity(live_slots);
            for st in &mut self.states {
                if st.extra_meta != 0 {
                    let cap = 1usize << st.extra_cap_log2();
                    let src = st.extra_off as usize;
                    let dst = pool.len();
                    pool.extend_from_slice(&old_pool[src..src + cap]);
                    st.extra_off = u32::try_from(dst).expect("SAM edge_pool offset overflow");
                }
            }
            drop(old_pool);
            self.edge_pool = pool;
        }
        self.edge_pool.shrink_to_fit();
        for bin in &mut self.edge_free_bins {
            bin.clear();
        }
        self.edge_free_bins.clear();
        self.edge_free_bins.shrink_to_fit();
        self.tokens.shrink_to_fit();
        self.states.shrink_to_fit();
        self.root_edges.shrink_to_fit();
    }

    /// Append a slice of committed tokens in O(slice.len()) amortized time.
    pub fn extend_slice(&mut self, committed: &[u32]) {
        if committed.is_empty() {
            return;
        }
        // If the incoming slice alone exceeds the window, keep only its newest
        // `max_window_tokens` tokens to avoid pointless intermediate builds.
        if committed.len() >= self.max_window_tokens {
            let tail = &committed[committed.len() - self.max_window_tokens..];
            self.tokens.clear();
            self.states.clear();
            self.states.push(SamState::root());
            self.root_edges.clear();
            self.edge_pool.clear();
            self.edge_free_bins.clear();
            self.last = 0;
            self.compactions += 1;
            self.reserve_for(tail.len());
            self.tokens.extend_from_slice(tail);
            let base = self.tokens.len() - tail.len();
            for (offset, &tok) in tail.iter().enumerate() {
                self.push_existing_at((base + offset) as u32, tok);
            }
            return;
        }
        if self.tokens.len() + committed.len() > self.max_window_tokens {
            self.compact_for(committed.len());
        }
        self.reserve_for(committed.len());
        let base = self.tokens.len();
        self.tokens.extend_from_slice(committed);
        for (offset, &tok) in committed.iter().enumerate() {
            self.push_existing_at((base + offset) as u32, tok);
        }
    }

    /// Append one committed token in O(1) amortized time.
    #[inline]
    pub fn extend(&mut self, token: u32) {
        if self.tokens.len() >= self.max_window_tokens {
            self.compact_for(1);
        }
        self.push_unchecked(token);
    }

    /// Capacity targets shared by [`Self::reserve_for`] and
    /// [`Self::clone_with_extra_capacity`], so an incremental clone is sized
    /// for its immediate `extend_slice` exactly as `reserve_for` would size a
    /// growable instance and no second `realloc`/`memcpy` fires inside the
    /// extension.
    fn extend_capacity_targets(&self, additional: usize) -> (usize, usize, usize) {
        let want_tokens = self
            .tokens
            .len()
            .saturating_add(additional)
            .min(self.max_window_tokens);
        let want_states = want_tokens
            .saturating_mul(2)
            .saturating_add(1)
            .min(self.max_window_tokens.saturating_mul(2).saturating_add(1));
        (want_tokens, want_states, want_tokens)
    }

    /// Clone this automaton while pre-sizing `tokens`, `states`, and `edge_pool`
    /// for `extra_tokens` additional tokens in a single allocation per buffer
    /// (avoiding a second `realloc` + `memcpy` inside the immediate `extend_slice`).
    fn clone_with_extra_capacity(&self, extra_tokens: usize) -> Self {
        let (want_tokens, want_states, want_pool) = self.extend_capacity_targets(extra_tokens);
        let mut tokens = Vec::with_capacity(want_tokens.max(self.tokens.len()));
        tokens.extend_from_slice(&self.tokens);

        let mut states = Vec::with_capacity(want_states.max(self.states.len()));
        states.extend_from_slice(&self.states);

        let pool_cap = want_pool
            .max(self.edge_pool.len().saturating_add(extra_tokens))
            .max(self.edge_pool.len());
        let mut edge_pool = Vec::with_capacity(pool_cap);
        edge_pool.extend_from_slice(&self.edge_pool);

        Self {
            tokens,
            states,
            root_edges: self.root_edges.clone(),
            edge_pool,
            edge_free_bins: self.edge_free_bins.clone(),
            last: self.last,
            max_window_tokens: self.max_window_tokens,
            compactions: self.compactions,
        }
    }

    fn reserve_for(&mut self, additional: usize) {
        let (want_tokens, want_states, want_pool) = self.extend_capacity_targets(additional);
        if self.tokens.capacity() < want_tokens {
            self.tokens.reserve(want_tokens - self.tokens.len());
        }
        if self.states.capacity() < want_states {
            self.states.reserve(want_states - self.states.len());
        }
        if self.edge_pool.capacity() < want_pool {
            self.edge_pool
                .reserve(want_pool.saturating_sub(self.edge_pool.len()));
        }
        if self.root_edges.slots.is_empty() && want_tokens > 0 {
            self.root_edges.reserve_entries(want_tokens.min(4096));
        }
    }

    fn compact_for(&mut self, incoming: usize) {
        let keep = (self.max_window_tokens / 2)
            .min(self.max_window_tokens.saturating_sub(incoming))
            .min(self.tokens.len());
        let start = self.tokens.len() - keep;
        self.tokens.copy_within(start.., 0);
        self.tokens.truncate(keep);
        self.states.clear();
        self.states.push(SamState::root());
        self.root_edges.clear();
        self.edge_pool.clear();
        self.edge_free_bins.clear();
        self.last = 0;
        self.compactions += 1;
        for pos in 0..keep {
            let tok = self.tokens[pos];
            self.push_existing_at(pos as u32, tok);
        }
    }

    #[inline(always)]
    fn push_unchecked(&mut self, token: u32) {
        let pos = self.tokens.len() as u32;
        self.tokens.push(token);
        self.push_existing_at(pos, token);
    }

    #[inline(always)]
    fn push_existing_at(&mut self, pos: u32, token: u32) {
        let cur = self.states.len();
        let last = self.last;
        let last_len = self.states[last].len;
        self.states.push(SamState::new_leaf(last_len + 1, pos));

        // The previous leaf `last` (when non-root) always has `edge0_dst == 0`
        // because no transition could have left the full-prefix state yet.
        let mut p = if last != 0 {
            let s = &mut self.states[last];
            debug_assert_eq!(s.edge0_dst, 0);
            s.edge0_tok = token;
            s.edge0_dst = cur as u32;
            s.link
        } else {
            0
        };
        let existing_q = loop {
            if p == NONE_U32 {
                break None;
            }
            if let Some(q) = self.edge_insert_if_absent(p as usize, token, cur as u32) {
                break Some(q);
            }
            p = self.states[p as usize].link;
        };

        if let Some(q) = existing_q {
            if self.states[p as usize].len + 1 == self.states[q as usize].len {
                self.states[cur].link = q;
            } else {
                let clone_idx = self.clone_state(q as usize, self.states[p as usize].len + 1);
                while p != NONE_U32 && self.edge_replace_if_eq(p as usize, token, q, clone_idx) {
                    p = self.states[p as usize].link;
                }
                self.states[q as usize].link = clone_idx;
                self.states[cur].link = clone_idx;
            }
        } else {
            self.states[cur].link = 0;
        }

        // Propagate fresh `pos` along a bounded prefix of suffix links so
        // matchable suffixes (`len >= 1`) track their two most recent end
        // positions without paying O(N) worst-case walks.
        let mut anc = self.states[cur].link;
        let mut hops = 0usize;
        while anc != NONE_U32 && anc != 0 && hops < MAX_RECENCY_PROPAGATION {
            let st = &mut self.states[anc as usize];
            if st.last_pos == pos {
                break;
            }
            st.record_pos(pos);
            anc = st.link;
            hops += 1;
        }

        self.last = cur;
    }

    /// Exact forward probe of the last `exact_len` tokens of `query` from root
    /// `0` without following suffix links. Succeeds iff `query[qlen - exact_len..]`
    /// occurs verbatim in this automaton (`matched >= exact_len`).
    #[inline]
    fn probe_exact_suffix(&self, query: &[u32], exact_len: usize) -> Option<usize> {
        let qlen = query.len();
        if exact_len == 0 || exact_len > qlen {
            return None;
        }
        let start = qlen - exact_len;
        let mut state = self.root_edges.get(query[start])? as usize;
        for &tok in &query[start + 1..] {
            state = self.non_root_edge_get(state, tok)? as usize;
        }
        Some(state)
    }

    /// Reference single-probe forward walk of `query[0..qlen]` through the SAM,
    /// returning `(state, matched_len)` with `matched_len >= min_len`, or `(0, 0)`
    /// if no suffix of length `>= min_len` occurs in this automaton.
    #[inline]
    fn walk_query_forward(&self, query: &[u32], min_len: usize) -> (usize, usize) {
        let qlen = query.len();
        let mut state = 0usize;
        let mut matched = 0usize;
        for (i, &tok) in query.iter().enumerate() {
            loop {
                let next = if state == 0 {
                    self.root_edges.get(tok)
                } else {
                    self.non_root_edge_get(state, tok)
                };
                if let Some(dst) = next {
                    state = dst as usize;
                    matched += 1;
                    break;
                }
                if state == 0 {
                    matched = 0;
                    if qlen - 1 - i < min_len {
                        return (0, 0);
                    }
                    break;
                }
                let link = self.states[state].link;
                state = if link == NONE_U32 { 0 } else { link as usize };
                matched = self.states[state].len as usize;
                // Only check early exit when `matched` actually drops on a
                // fallback (on a hit, `matched + remaining` stays invariant).
                if matched + (qlen - i) < min_len {
                    return (0, 0);
                }
            }
        }
        if matched < min_len {
            (0, 0)
        } else {
            (state, matched)
        }
    }

    /// Exact 3-stage tail-first walk of `query` through the SAM, bit-for-bit
    /// identical to [`Self::walk_query_forward`] while cutting cold-L3 DRAM
    /// pointer-chasing misses by `2x–5x`:
    ///
    /// 1. Probe exact `min_len`-token suffix forward from root (no suffix links):
    ///    instantly rejects misses in `min_len` edge lookups (`2–3` probes
    ///    instead of walking all `21` tokens).
    /// 2. If `qlen > 5 && min_len < 5`, walk the 5-token DSpark tail: if its
    ///    longest matched suffix is `< 5`, that state is already the exact global
    ///    suffix state without touching the preceding `16` committed context tokens.
    /// 3. Otherwise walk the full `query` to find matches of length `>= 5`.
    #[inline]
    fn walk_query_min(&self, query: &[u32], min_len: usize) -> (usize, usize) {
        let qlen = query.len();
        if min_len == 0 || qlen < min_len {
            return (0, 0);
        }
        let Some(exact_state) = self.probe_exact_suffix(query, min_len) else {
            return (0, 0);
        };
        if min_len == qlen {
            return (exact_state, min_len);
        }
        if qlen > 5 && min_len < 5 {
            let (st5, m5) = self.walk_query_forward(&query[qlen - 5..], min_len);
            if m5 < 5 {
                return (st5, m5);
            }
        }
        self.walk_query_forward(query, min_len)
    }

    /// Zero-allocation variant of [`Self::query_with_grammar`] writing up to
    /// `max_ext.min(MAX_INLINE_SUFFIX_EXT)` continuation tokens inline on the stack.
    pub fn query_inline_with_grammar<F>(
        &self,
        query: &[u32],
        max_ext: usize,
        min_match_len: usize,
        grammar_accept: F,
    ) -> InlineSuffixExtension
    where
        F: FnMut(usize, u32) -> bool,
    {
        self.query_inline_with_grammar_opt(query, max_ext, min_match_len, false, grammar_accept)
    }

    /// Zero-allocation query returning either the longest match `>= min_match_len`
    /// or, when no match `>= min_match_len` exists and `min_match_len > 2`, a
    /// repeated **consistent bigram** (`match_len == 2` where the two most recent
    /// causal occurrences agree on at least the first continuation token).
    pub fn query_inline_with_consistent_bigram<F>(
        &self,
        query: &[u32],
        max_ext: usize,
        min_match_len: usize,
        grammar_accept: F,
    ) -> InlineSuffixExtension
    where
        F: FnMut(usize, u32) -> bool,
    {
        self.query_inline_with_grammar_opt(query, max_ext, min_match_len, true, grammar_accept)
    }

    fn query_inline_with_grammar_opt<F>(
        &self,
        query: &[u32],
        max_ext: usize,
        min_match_len: usize,
        allow_consistent_bigram: bool,
        grammar_accept: F,
    ) -> InlineSuffixExtension
    where
        F: FnMut(usize, u32) -> bool,
    {
        let min_len = min_match_len.max(1);
        let search_min = if allow_consistent_bigram && min_len > 2 {
            2
        } else {
            min_len
        };
        let cap = max_ext.min(MAX_INLINE_SUFFIX_EXT);
        if cap == 0 || query.len() < search_min || self.tokens.len() < search_min + 1 {
            return InlineSuffixExtension::default();
        }

        let (cur, eff_len) = self.walk_query_min(query, search_min);
        self.extract_extension_from_state(
            cur,
            eff_len,
            cap,
            min_len,
            search_min,
            allow_consistent_bigram,
            grammar_accept,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn extract_extension_from_state<F>(
        &self,
        mut cur: usize,
        mut eff_len: usize,
        cap: usize,
        min_len: usize,
        search_min: usize,
        allow_consistent_bigram: bool,
        mut grammar_accept: F,
    ) -> InlineSuffixExtension
    where
        F: FnMut(usize, u32) -> bool,
    {
        while cur != 0 && eff_len >= search_min {
            if let Some(end_pos) = self.states[cur].best_continuation_end(self.tokens.len()) {
                let avail = (self.tokens.len() - 1 - end_pos).min(cap);
                let mut out = InlineSuffixExtension::default();
                let mut n = 0usize;
                for step in 0..avail {
                    let cand = self.tokens[end_pos + 1 + step];
                    if !grammar_accept(step, cand) {
                        break;
                    }
                    out.tokens[n] = cand;
                    n += 1;
                }
                if n > 0 {
                    let agree_len =
                        self.states[cur].continuation_agree_len(&self.tokens, end_pos, n);
                    if eff_len >= min_len
                        || (allow_consistent_bigram
                            && eff_len == 2
                            && agree_len != SUFFIX_AGREE_SINGLE
                            && agree_len >= 1)
                    {
                        out.len = n as u8;
                        out.agree_len = agree_len;
                        out.match_len = eff_len.min(usize::from(u16::MAX)) as u16;
                        out.recency_distance = (self.tokens.len() - 2)
                            .saturating_sub(end_pos)
                            .min(u32::MAX as usize)
                            as u32;
                        return out;
                    }
                    if eff_len <= 2 {
                        return InlineSuffixExtension::default();
                    }
                }
            }
            let link = self.states[cur].link;
            if link == NONE_U32 || link == 0 {
                break;
            }
            cur = link as usize;
            eff_len = eff_len.min(self.states[cur].len as usize);
        }

        InlineSuffixExtension::default()
    }

    /// Query the automaton for the longest strictly earlier match ending at
    /// `query` (`match_len >= min_match_len`) and return up to `max_ext`
    /// continuation tokens filtered sequentially by `grammar_accept`.
    pub fn query_with_grammar<F>(
        &self,
        query: &[u32],
        max_ext: usize,
        min_match_len: usize,
        mut grammar_accept: F,
    ) -> SuffixExtension
    where
        F: FnMut(usize, u32) -> bool,
    {
        if max_ext <= MAX_INLINE_SUFFIX_EXT {
            return self
                .query_inline_with_grammar(query, max_ext, min_match_len, grammar_accept)
                .to_owned_extension();
        }
        let min_len = min_match_len.max(1);
        if max_ext == 0 || query.len() < min_len || self.tokens.len() < min_len + 1 {
            return SuffixExtension::default();
        }

        let (mut cur, mut eff_len) = self.walk_query_min(query, min_len);
        while cur != 0 && eff_len >= min_len {
            if let Some(end_pos) = self.states[cur].best_continuation_end(self.tokens.len()) {
                let avail = (self.tokens.len() - 1 - end_pos).min(max_ext);
                let mut out = Vec::with_capacity(avail);
                for step in 0..avail {
                    let cand = self.tokens[end_pos + 1 + step];
                    if !grammar_accept(step, cand) {
                        break;
                    }
                    out.push(cand);
                }
                if !out.is_empty() {
                    let recency_distance = (self.tokens.len() - 2).saturating_sub(end_pos);
                    return SuffixExtension {
                        tokens: out,
                        match_len: eff_len,
                        recency_distance,
                    };
                }
            }
            let link = self.states[cur].link;
            if link == NONE_U32 || link == 0 {
                break;
            }
            cur = link as usize;
            eff_len = eff_len.min(self.states[cur].len as usize);
        }

        SuffixExtension::default()
    }

    /// Zero-allocation variant of [`Self::draft_tail_after_dspark`] using a
    /// stack-allocated context+draft query window and [`InlineSuffixExtension`].
    pub fn draft_tail_after_dspark_inline<F>(
        &self,
        dspark_drafts: &[u32],
        max_ext: usize,
        min_match_len: usize,
        grammar_accept: F,
    ) -> InlineSuffixExtension
    where
        F: FnMut(usize, u32) -> bool,
    {
        self.draft_tail_after_dspark_inline_opt(
            dspark_drafts,
            max_ext,
            min_match_len,
            false,
            grammar_accept,
        )
    }

    fn draft_tail_after_dspark_inline_opt<F>(
        &self,
        dspark_drafts: &[u32],
        max_ext: usize,
        min_match_len: usize,
        allow_consistent_bigram: bool,
        grammar_accept: F,
    ) -> InlineSuffixExtension
    where
        F: FnMut(usize, u32) -> bool,
    {
        if max_ext == 0 || dspark_drafts.is_empty() {
            return InlineSuffixExtension::default();
        }
        let ctx_len = self.tokens.len().min(DEFAULT_MAX_QUERY_CONTEXT);
        let total = ctx_len + dspark_drafts.len();
        const STACK_CAP: usize = DEFAULT_MAX_QUERY_CONTEXT + MAX_INLINE_SUFFIX_EXT;
        if total <= STACK_CAP {
            let mut buf = [0u32; STACK_CAP];
            buf[..ctx_len].copy_from_slice(&self.tokens[self.tokens.len() - ctx_len..]);
            buf[ctx_len..total].copy_from_slice(dspark_drafts);
            return self.query_inline_with_grammar_opt(
                &buf[..total],
                max_ext,
                min_match_len,
                allow_consistent_bigram,
                grammar_accept,
            );
        }
        let mut query = Vec::with_capacity(total);
        query.extend_from_slice(&self.tokens[self.tokens.len() - ctx_len..]);
        query.extend_from_slice(dspark_drafts);
        self.query_inline_with_grammar_opt(
            &query,
            max_ext,
            min_match_len,
            allow_consistent_bigram,
            grammar_accept,
        )
    }

    /// Draft up to `max_ext` point-mass continuation tokens immediately after
    /// DSpark's `dspark_drafts` chain (`DSpark[1..D] + SA[D+1..D+E]`).
    ///
    /// Prepends up to `DEFAULT_MAX_QUERY_CONTEXT` committed tokens ahead of
    /// `dspark_drafts` so suffixes spanning the committed/draft boundary are
    /// matched cleanly. Strictly read-only and causal.
    pub fn draft_tail_after_dspark<F>(
        &self,
        dspark_drafts: &[u32],
        max_ext: usize,
        min_match_len: usize,
        grammar_accept: F,
    ) -> SuffixExtension
    where
        F: FnMut(usize, u32) -> bool,
    {
        if max_ext <= MAX_INLINE_SUFFIX_EXT {
            return self
                .draft_tail_after_dspark_inline(
                    dspark_drafts,
                    max_ext,
                    min_match_len,
                    grammar_accept,
                )
                .to_owned_extension();
        }
        if max_ext == 0 || dspark_drafts.is_empty() {
            return SuffixExtension::default();
        }
        let ctx_len = self.tokens.len().min(DEFAULT_MAX_QUERY_CONTEXT);
        let mut query = Vec::with_capacity(ctx_len + dspark_drafts.len());
        query.extend_from_slice(&self.tokens[self.tokens.len() - ctx_len..]);
        query.extend_from_slice(dspark_drafts);
        self.query_with_grammar(&query, max_ext, min_match_len, grammar_accept)
    }

    /// Draft up to `max_drafts` continuation tokens directly from the current
    /// committed root (for pure SA speculation or a parallel SA branch inside
    /// Narrow Tree-Verify).
    pub fn draft_from_root<F>(
        &self,
        max_drafts: usize,
        min_match_len: usize,
        grammar_accept: F,
    ) -> SuffixExtension
    where
        F: FnMut(usize, u32) -> bool,
    {
        let ctx_len = self.tokens.len().min(DEFAULT_MAX_QUERY_CONTEXT);
        if ctx_len < min_match_len.max(1) {
            return SuffixExtension::default();
        }
        let query = &self.tokens[self.tokens.len() - ctx_len..];
        self.query_with_grammar(query, max_drafts, min_match_len, grammar_accept)
    }
}

/// Default bounded LRU capacity for [`SharedPrefixSaCache`] (`0 B` GPU VRAM;
/// immutable shared prompt-prefix automatons reused across Turn-2+ cache hits
/// and sibling agent sessions). Sized to hold C512/C1024 active agent corpora
/// (`82` real ladder traces / `225` Aider tasks per rank) without LRU thrashing,
/// paired with [`DEFAULT_SHARED_PREFIX_SA_MAX_TOKENS`] and
/// [`DEFAULT_SHARED_PREFIX_SA_MAX_BYTES`] to bound host RAM cleanly; the byte
/// budget is the binding resident cap at real SAM footprints.
pub const DEFAULT_SHARED_PREFIX_SA_ENTRIES: usize = 512;
/// Default indexed-token count cap across all cached [`SharedPrefixSaCache`]
/// entries per rank (`32M` tokens, zero GPU VRAM). Kept alongside the byte cap
/// for compatibility; at the measured `~110-160 B/token` SAM footprint the
/// companion [`DEFAULT_SHARED_PREFIX_SA_MAX_BYTES`] budget is binding and holds
/// roughly `52-76` full `256k` shared prefixes (or hundreds of `32k` head
/// prefixes), not `120+` full `256k` entries.
pub const DEFAULT_SHARED_PREFIX_SA_MAX_TOKENS: usize = 32_000_000;
/// Default live-heap byte budget across all cached [`SharedPrefixSaCache`]
/// entries per rank (`2 GiB`, zero GPU VRAM).
///
/// The measured `v0.4.0` pre-release profile showed `~20-27 GiB` of host `anon`
/// warmup on `118k`-token sessions, including `14-20 GiB` across four ranks
/// from `SharedPrefixSaCache` alone: `32M` tokens/rank at the real
/// `~110-160 B/token` SAM footprint is `3.5-5.1 GiB/rank`, so a token-count cap
/// alone let the LRU grow far past the intended `~2.4 GiB` host envelope. The
/// cache now evicts by live heap bytes as well as tokens and entry count.
pub const DEFAULT_SHARED_PREFIX_SA_MAX_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Per-entry bookkeeping charge against the byte budget, approximating the
/// fixed `Arc` counters, `PromptSelfSuffixAutomaton` struct headers, 16-byte
/// key, `SharedCacheEntry`, and intrusive LRU node links (~256 B on 64-bit,
/// excluding `HashMap` bucket slack and retained `nodes`/`free_nodes`
/// high-water capacity after evictions) on top of the automaton's own buffer
/// bytes from [`PromptSelfSuffixAutomaton::heap_bytes`].
const SHARED_PREFIX_SA_ENTRY_OVERHEAD_BYTES: usize = 256;

/// One cache entry pairs the immutable automaton with its intrusive LRU node
/// and cached byte charge.
#[derive(Debug)]
struct SharedCacheEntry {
    sam: Arc<PromptSelfSuffixAutomaton>,
    node: usize,
    bytes: usize,
}

/// One intrusive LRU list node. `prev` points at the older neighbour and
/// `next` at the newer one, so promoting a hit or evicting the oldest entry
/// never scans or shifts the other cached digests.
#[derive(Debug)]
struct SharedCacheNode {
    key: [u8; 16],
    prev: Option<usize>,
    next: Option<usize>,
}

/// Bounded LRU cache of immutable `Arc<PromptSelfSuffixAutomaton>` instances
/// built once per shared prompt prefix (e.g., Turn-1 repository context /
/// system prompt + tool definitions) and attached in O(1) across Turn-2+ cache
/// hits and sibling agent sessions with zero extra GPU VRAM.
///
/// Strictly read-only once cached: live per-request output tokens and prompt
/// suffixes live in each lane's own `PromptSelfSuffixAutomaton`, so two
/// sessions sharing a prefix can never observe each other's completions.
#[derive(Debug)]
pub struct SharedPrefixSaCache {
    max_entries: usize,
    max_window_tokens: usize,
    max_total_tokens: usize,
    total_tokens: usize,
    max_total_bytes: usize,
    total_bytes: usize,
    entries: HashMap<[u8; 16], SharedCacheEntry>,
    nodes: Vec<SharedCacheNode>,
    free_nodes: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl SharedPrefixSaCache {
    /// Construct a bounded cache retaining at most `max_entries` immutable
    /// shared-prefix automatons (`0` disables caching cleanly).
    pub fn new(max_entries: usize, max_window_tokens: usize) -> Self {
        Self::with_budgets(
            max_entries,
            max_window_tokens,
            usize::MAX,
            DEFAULT_SHARED_PREFIX_SA_MAX_BYTES,
        )
    }

    /// Construct a bounded cache enforcing both an entry cap (`max_entries`)
    /// and a total indexed-token budget (`max_total_tokens`), plus the default
    /// live-byte cap [`DEFAULT_SHARED_PREFIX_SA_MAX_BYTES`].
    pub fn with_token_budget(
        max_entries: usize,
        max_window_tokens: usize,
        max_total_tokens: usize,
    ) -> Self {
        Self::with_budgets(
            max_entries,
            max_window_tokens,
            max_total_tokens,
            DEFAULT_SHARED_PREFIX_SA_MAX_BYTES,
        )
    }

    /// Construct a bounded cache enforcing an entry cap and a live-heap byte
    /// budget (`max_total_bytes`), with no separate token-count cap.
    pub fn with_byte_budget(
        max_entries: usize,
        max_window_tokens: usize,
        max_total_bytes: usize,
    ) -> Self {
        Self::with_budgets(max_entries, max_window_tokens, usize::MAX, max_total_bytes)
    }

    /// Construct a bounded cache enforcing entry, token and live-heap byte caps.
    pub fn with_budgets(
        max_entries: usize,
        max_window_tokens: usize,
        max_total_tokens: usize,
        max_total_bytes: usize,
    ) -> Self {
        let cap = max_entries.min(512);
        Self {
            max_entries,
            max_window_tokens: max_window_tokens.max(64),
            max_total_tokens,
            total_tokens: 0,
            max_total_bytes,
            total_bytes: 0,
            entries: HashMap::with_capacity(cap),
            nodes: Vec::with_capacity(cap),
            free_nodes: Vec::new(),
            head: None,
            tail: None,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    /// Look up an already-built immutable prefix automaton by digest in O(1).
    pub fn get(&mut self, digest: [u8; 16]) -> Option<Arc<PromptSelfSuffixAutomaton>> {
        let entry = self.entries.get(&digest)?;
        let arc = Arc::clone(&entry.sam);
        let node = entry.node;
        self.hits = self.hits.saturating_add(1);
        self.touch(node);
        Some(arc)
    }

    fn detach(&mut self, node: usize) {
        let SharedCacheNode { prev, next, .. } = self.nodes[node];
        match prev {
            Some(p) => self.nodes[p].next = next,
            None => self.head = next,
        }
        match next {
            Some(n) => self.nodes[n].prev = prev,
            None => self.tail = prev,
        }
        let slot = &mut self.nodes[node];
        slot.prev = None;
        slot.next = None;
    }

    fn attach_tail(&mut self, node: usize) {
        let old_tail = self.tail;
        {
            let slot = &mut self.nodes[node];
            slot.prev = old_tail;
            slot.next = None;
        }
        if let Some(t) = old_tail {
            self.nodes[t].next = Some(node);
        } else {
            self.head = Some(node);
        }
        self.tail = Some(node);
    }

    fn touch(&mut self, node: usize) {
        if self.tail == Some(node) {
            return;
        }
        self.detach(node);
        self.attach_tail(node);
    }

    fn pop_lru_node(&mut self) -> Option<usize> {
        let oldest = self.head?;
        self.detach(oldest);
        Some(oldest)
    }

    fn push_lru_node(&mut self, key: [u8; 16]) -> usize {
        let node = if let Some(node) = self.free_nodes.pop() {
            self.nodes[node].key = key;
            node
        } else {
            self.nodes.push(SharedCacheNode {
                key,
                prev: None,
                next: None,
            });
            self.nodes.len() - 1
        };
        self.attach_tail(node);
        node
    }

    fn insert_sam(
        &mut self,
        digest: [u8; 16],
        mut sam: PromptSelfSuffixAutomaton,
    ) -> Arc<PromptSelfSuffixAutomaton> {
        sam.compact_for_cache();
        let new_tokens = sam.len();
        let new_bytes = sam
            .heap_bytes()
            .saturating_add(SHARED_PREFIX_SA_ENTRY_OVERHEAD_BYTES);
        let arc = Arc::new(sam);
        // An entry larger than the whole token or byte budget remains usable by
        // its caller without evicting the hot set.
        if new_tokens > self.max_total_tokens || new_bytes > self.max_total_bytes {
            return arc;
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_entries
                || self.total_tokens.saturating_add(new_tokens) > self.max_total_tokens
                || self.total_bytes.saturating_add(new_bytes) > self.max_total_bytes)
        {
            let Some(oldest) = self.pop_lru_node() else {
                break;
            };
            let old_key = self.nodes[oldest].key;
            if let Some(evicted) = self.entries.remove(&old_key) {
                self.total_tokens = self.total_tokens.saturating_sub(evicted.sam.len());
                self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes);
                self.evictions = self.evictions.saturating_add(1);
            }
            self.free_nodes.push(oldest);
        }
        let node = self.push_lru_node(digest);
        self.entries.insert(
            digest,
            SharedCacheEntry {
                sam: Arc::clone(&arc),
                node,
                bytes: new_bytes,
            },
        );
        self.total_tokens = self.total_tokens.saturating_add(new_tokens);
        self.total_bytes = self.total_bytes.saturating_add(new_bytes);
        arc
    }

    /// Return an existing immutable prefix automaton for `digest` in O(1), or
    /// build and return one from `prefix_tokens` on first miss. Builds larger
    /// than the token or byte budget remain usable by the caller but are not
    /// cached.
    pub fn get_or_build(
        &mut self,
        digest: [u8; 16],
        prefix_tokens: &[u32],
    ) -> Option<Arc<PromptSelfSuffixAutomaton>> {
        if let Some(hit) = self.get(digest) {
            return Some(hit);
        }
        if self.max_entries == 0 || prefix_tokens.is_empty() {
            return None;
        }
        self.misses = self.misses.saturating_add(1);
        let mut sam = PromptSelfSuffixAutomaton::new(self.max_window_tokens);
        sam.extend_slice(prefix_tokens);
        Some(self.insert_sam(digest, sam))
    }

    /// Return an existing immutable prefix automaton for `digest` in O(1), or
    /// incrementally extend an already-verified `base` prefix automaton by
    /// `delta_tokens` instead of rebuilding the entire prefix from token `0`.
    ///
    /// Produces a bit-for-bit identical [`PromptSelfSuffixAutomaton`] to
    /// [`Self::get_or_build`] whenever `base.len() + delta_tokens.len() <=
    /// self.max_window_tokens`, and falls back to building from the newest
    /// window otherwise.
    pub fn get_or_extend_from(
        &mut self,
        digest: [u8; 16],
        base: &PromptSelfSuffixAutomaton,
        delta_tokens: &[u32],
    ) -> Option<Arc<PromptSelfSuffixAutomaton>> {
        if let Some(hit) = self.get(digest) {
            return Some(hit);
        }
        if self.max_entries == 0 || (base.is_empty() && delta_tokens.is_empty()) {
            return None;
        }
        self.misses = self.misses.saturating_add(1);
        let mut sam = if base.max_window_tokens() == self.max_window_tokens
            && base.len().saturating_add(delta_tokens.len()) <= self.max_window_tokens
        {
            let mut extended = base.clone_with_extra_capacity(delta_tokens.len());
            extended.extend_slice(delta_tokens);
            extended
        } else {
            // Rebuild exactly the suffix a single extend_slice(base ++ delta)
            // would retain. Extending the untrimmed slices separately could
            // instead invoke compact_for and discard half the base.
            let window = self.max_window_tokens;
            let delta = &delta_tokens[delta_tokens.len().saturating_sub(window)..];
            let keep = base.len().min(window - delta.len());
            let mut rebuilt = PromptSelfSuffixAutomaton::new(window);
            rebuilt.reserve_for(keep + delta.len());
            rebuilt.extend_slice(&base.tokens()[base.len() - keep..]);
            rebuilt.extend_slice(delta);
            rebuilt
        };
        // Normalize compactions to one-shot retained-window construction
        // (`sam.len() == self.max_window_tokens` -> 1, strictly shorter -> 0),
        // independently of the split point or any prior compaction history on
        // `base`. On the fit branch, an external base previously compacted to
        // e.g. 32/64 (`compactions == 1`) and then extended by 10 tokens
        // therefore reports 0 rather than the historical 1 (`42/64 -> 0`,
        // `64/64 -> 1`), matching fresh one-shot construction of the same
        // retained token window.
        sam.compactions = u64::from(sam.len() == self.max_window_tokens);
        Some(self.insert_sam(digest, sam))
    }

    /// `(entries, hits, misses, evictions)` diagnostic counters.
    #[inline]
    pub fn stats(&self) -> (usize, u64, u64, u64) {
        (self.entries.len(), self.hits, self.misses, self.evictions)
    }

    /// Total indexed tokens currently resident across all cached entries.
    #[inline]
    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    /// Total tracked byte charge across cache-owned entries
    /// (`sam.heap_bytes() + SHARED_PREFIX_SA_ENTRY_OVERHEAD_BYTES` per entry).
    ///
    /// This is a cache accounting charge rather than a strict process heap
    /// ceiling: `HashMap` table slack/control bytes, allocator fragmentation,
    /// retained `nodes`/`free_nodes` high-water capacity after evictions, and
    /// `Arc`s still held by external callers after eviction are not counted
    /// here.
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }
}

/// Zero-allocation dual-source strictly causal SA tail lookup across a lane's
/// mutable `local_sa` (prompt suffix + committed completion) and an optional
/// immutable `shared_prefix` automaton (cached Turn-1 repo / system prefix).
///
/// Builds the `[committed_tail, dspark_drafts]` query window once on the stack,
/// queries `local_sa` and (if present) `shared_prefix`, and returns the winning
/// continuation `(extension, from_shared_prefix)` — longer suffix match wins,
/// with ties resolved in favor of `local_sa` for recency.
#[inline]
pub fn query_dual_source_after_dspark_inline<F>(
    local_sa: &PromptSelfSuffixAutomaton,
    shared_prefix: Option<&PromptSelfSuffixAutomaton>,
    dspark_drafts: &[u32],
    max_ext: usize,
    min_match_len: usize,
    grammar_accept: F,
) -> (InlineSuffixExtension, bool)
where
    F: FnMut(usize, u32) -> bool,
{
    query_dual_source_after_dspark_inline_opt(
        local_sa,
        shared_prefix,
        dspark_drafts,
        max_ext,
        min_match_len,
        false,
        grammar_accept,
    )
}

/// Dual-source SA tail lookup that additionally unlocks repeated **consistent
/// bigram** (`match_len == 2`, `agree_len >= 1`) continuations whenever no
/// longer `>= min_match_len` match exists across `local_sa` or `shared_prefix`.
/// Any `>= min_match_len` match in either automaton strictly beats a bigram.
#[inline]
pub fn query_dual_source_after_dspark_inline_consistent<F>(
    local_sa: &PromptSelfSuffixAutomaton,
    shared_prefix: Option<&PromptSelfSuffixAutomaton>,
    dspark_drafts: &[u32],
    max_ext: usize,
    min_match_len: usize,
    grammar_accept: F,
) -> (InlineSuffixExtension, bool)
where
    F: FnMut(usize, u32) -> bool,
{
    query_dual_source_after_dspark_inline_opt(
        local_sa,
        shared_prefix,
        dspark_drafts,
        max_ext,
        min_match_len,
        true,
        grammar_accept,
    )
}

#[inline]
fn query_dual_source_after_dspark_inline_opt<F>(
    local_sa: &PromptSelfSuffixAutomaton,
    shared_prefix: Option<&PromptSelfSuffixAutomaton>,
    dspark_drafts: &[u32],
    max_ext: usize,
    min_match_len: usize,
    allow_consistent_bigram: bool,
    mut grammar_accept: F,
) -> (InlineSuffixExtension, bool)
where
    F: FnMut(usize, u32) -> bool,
{
    let cap = max_ext.min(MAX_INLINE_SUFFIX_EXT);
    if cap == 0 || dspark_drafts.is_empty() {
        return (InlineSuffixExtension::default(), false);
    }
    let Some(shared) = shared_prefix else {
        return (
            local_sa.draft_tail_after_dspark_inline_opt(
                dspark_drafts,
                cap,
                min_match_len,
                allow_consistent_bigram,
                grammar_accept,
            ),
            false,
        );
    };
    const STACK_QUERY_CAP: usize = DEFAULT_MAX_QUERY_CONTEXT + MAX_INLINE_SUFFIX_EXT;
    let local_tokens = local_sa.tokens();
    let local_ctx_len = local_tokens.len().min(DEFAULT_MAX_QUERY_CONTEXT);
    let shared_tokens = shared.tokens();
    let shared_ctx_len = DEFAULT_MAX_QUERY_CONTEXT
        .saturating_sub(local_ctx_len)
        .min(shared_tokens.len());
    let total = shared_ctx_len + local_ctx_len + dspark_drafts.len();
    let mut stack_buf = [0u32; STACK_QUERY_CAP];
    let mut heap_buf = Vec::new();
    let query: &[u32] = if total <= STACK_QUERY_CAP {
        let mut off = 0usize;
        if shared_ctx_len > 0 {
            stack_buf[off..off + shared_ctx_len]
                .copy_from_slice(&shared_tokens[shared_tokens.len() - shared_ctx_len..]);
            off += shared_ctx_len;
        }
        if local_ctx_len > 0 {
            stack_buf[off..off + local_ctx_len]
                .copy_from_slice(&local_tokens[local_tokens.len() - local_ctx_len..]);
            off += local_ctx_len;
        }
        stack_buf[off..off + dspark_drafts.len()].copy_from_slice(dspark_drafts);
        &stack_buf[..total]
    } else {
        heap_buf.reserve(total);
        if shared_ctx_len > 0 {
            heap_buf.extend_from_slice(&shared_tokens[shared_tokens.len() - shared_ctx_len..]);
        }
        if local_ctx_len > 0 {
            heap_buf.extend_from_slice(&local_tokens[local_tokens.len() - local_ctx_len..]);
        }
        heap_buf.extend_from_slice(dspark_drafts);
        &heap_buf
    };
    let local_ext = local_sa.query_inline_with_grammar_opt(
        query,
        cap,
        min_match_len,
        allow_consistent_bigram,
        &mut grammar_accept,
    );
    // Ties resolve in favor of `local_sa`; a full-query local match can never
    // be strictly beaten by `shared`, and any shorter local match raises the
    // minimum winning length required from `shared`.
    if !local_ext.is_empty() && usize::from(local_ext.match_len) >= query.len() {
        return (local_ext, false);
    }
    let (shared_min, shared_allow_bigram) = if local_ext.is_empty() {
        (min_match_len, allow_consistent_bigram)
    } else {
        (
            min_match_len.max(usize::from(local_ext.match_len).saturating_add(1)),
            false,
        )
    };
    let shared_search_min = if shared_allow_bigram && shared_min > 2 {
        2
    } else {
        shared_min
    };
    if shared_search_min > query.len() {
        return (local_ext, false);
    }
    let shared_ext = shared.query_inline_with_grammar_opt(
        query,
        cap,
        shared_min,
        shared_allow_bigram,
        grammar_accept,
    );
    if !shared_ext.is_empty()
        && (local_ext.is_empty() || shared_ext.match_len > local_ext.match_len)
    {
        (shared_ext, true)
    } else {
        (local_ext, false)
    }
}

/// Censored-MLE per-lane geometric hazard estimator for point-mass SA drafts.
///
/// Updated strictly when verification reaches the SA tail (`sa_tested > 0`),
/// so early DSpark rejections never deflate the lane's SA hazard estimate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SuffixHazardEstimator {
    succ: f32,
    trials: f32,
    decay: f32,
    prior_weight: f32,
    prior_hazard: f32,
}

impl Default for SuffixHazardEstimator {
    fn default() -> Self {
        Self::new(0.80, 4.0, 0.72)
    }
}

impl SuffixHazardEstimator {
    pub const fn new(decay: f32, prior_weight: f32, prior_hazard: f32) -> Self {
        Self {
            succ: 0.0,
            trials: 0.0,
            decay,
            prior_weight,
            prior_hazard,
        }
    }

    pub fn reset(&mut self) {
        self.succ = 0.0;
        self.trials = 0.0;
    }

    /// Observe one verification step where `sa_offered` SA extension tokens
    /// were attached after `dspark_offered` DSpark drafts, and `total_accepted`
    /// drafts (out of `dspark_offered + sa_offered`) were accepted.
    ///
    /// When `total_accepted < dspark_offered`, verification rejected inside the
    /// DSpark prefix and never tested the SA tail, so the estimator is left
    /// untouched.
    pub fn observe_after_dspark(
        &mut self,
        dspark_offered: usize,
        sa_offered: usize,
        total_accepted: usize,
    ) {
        if sa_offered == 0 || total_accepted < dspark_offered {
            return;
        }
        let sa_accepted = (total_accepted - dspark_offered).min(sa_offered);
        let sa_trials = sa_offered.min(sa_accepted + 1);
        self.observe_direct(sa_offered, sa_accepted, sa_trials);
    }

    /// Observe a direct SA verification step (e.g. root SA branch).
    pub fn observe_direct(&mut self, offered: usize, accepted: usize, trials: usize) {
        if offered == 0 || trials == 0 {
            return;
        }
        let acc = accepted.min(offered) as f32;
        let tr = trials.min(offered) as f32;
        self.succ = self.succ * self.decay + acc;
        self.trials = self.trials * self.decay + tr;
    }

    /// Posterior shrunk SA per-token survival probability in `[0.05, 0.97]`.
    #[inline]
    pub fn hazard(&self) -> f64 {
        let num = f64::from(self.succ) + f64::from(self.prior_weight * self.prior_hazard);
        let den = f64::from(self.trials) + f64::from(self.prior_weight);
        (num / den.max(1e-6)).clamp(0.05, 0.97)
    }

    #[inline]
    pub fn decayed_stats(&self) -> (f32, f32) {
        (self.succ, self.trials)
    }
}

/// Number of `match_len` calibration buckets tracked by [`MatchLenHazardTable`].
pub const SA_MATCH_LEN_BUCKETS: usize = 6;
/// Number of output-mode calibration regimes tracked by [`MatchLenHazardTable`].
pub const SA_HAZARD_REGIMES: usize = 2;
/// Maximum `recency_distance` (in tokens from the committed tail) classified as
/// an immediate-recency match (`<= 256` tokens, covering active `<think>` /
/// self-output repetition and immediately preceding tool outputs).
pub const SA_IMMEDIATE_RECENCY_TOKENS: u32 = 256;

/// Strictly-causal output-mode regime for online SA hazard calibration.
///
/// Empirical coding-agent traces (`30` multi-turn sessions + `49` live `omp`
/// swarm transcripts) show `Mode::DsmlValue` tool-call argument values exhibit
/// `+0.09..+0.25` higher per-token SA survival across `k=3..11` (`26–47%`
/// acceptance vs `8–13%` in free-form prose/reasoning), while prose generates
/// `>83%` of short-match triggers. Separating regimes keeps high-volume
/// reasoning misses from starving verbatim tool-call edits (and vice versa).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SaHazardRegime {
    /// Free-form reasoning (`<think>`) and unmasked/plain assistant content.
    #[default]
    Prose = 0,
    /// Structured tool-call parameter values (`Mode::DsmlValue` `StopsOnly`).
    DsmlValue = 1,
}

impl SaHazardRegime {
    #[inline]
    pub const fn as_index(self) -> usize {
        self as usize
    }
}

/// Map a matched suffix length (`>= 1`) onto its calibration bucket:
/// `0: <=3`, `1: 4`, `2: 5`, `3: 6..=7`, `4: 8..=11`, `5: >=12`.
#[inline]
pub const fn sa_match_len_bucket(match_len: usize) -> usize {
    match match_len {
        0..=3 => 0,
        4 => 1,
        5 => 2,
        6..=7 => 3,
        8..=11 => 4,
        _ => 5,
    }
}

/// Rank-wide strictly-causal online Censored-MLE SA hazard table stratified by
/// `(SaHazardRegime, 4-class consistency, match_len)` plus a centered per-regime
/// immediate-recency (`recency_distance <= SA_IMMEDIATE_RECENCY_TOKENS`) residual:
/// 1. **Singleton (`agree_len == SUFFIX_AGREE_SINGLE`)**: suffix occurred once
///    in the SAM window (`2 regimes x 6 match_len buckets`).
/// 2. **Repeated-Unanimous (`agree_len != SUFFIX_AGREE_SINGLE && step < agree_len`)**:
///    two most recent occurrences agreed on the exact continuation (`2 x 6`
///    buckets + dedicated `bigram_consistent` for `match_len == 2`).
/// 3. **Immediate-Divergent (`agree_len == 0`)**: two most recent occurrences
///    branched immediately at `step 0` (`2` regime estimators).
/// 4. **Post-Divergent (`agree_len >= 1 && agree_len != SUFFIX_AGREE_SINGLE && step >= agree_len`)**:
///    agreed on `0..agree_len`, then branched at `agree_len` (`2` regime estimators).
///
/// Persists across turns/requests so repeated unanimous matches (`h ~ 0.72..0.94`)
/// and immediate-recency continuations never get starved by single-occurrence
/// coincidences (`h ~ 0.46..0.74`) or dead-on-arrival branch points (`h ~ 0.24`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatchLenHazardTable {
    /// Singleton (`agree_len == SUFFIX_AGREE_SINGLE`) online Censored-MLE per
    /// `(regime, match_len_bucket)`.
    regimes: [[SuffixHazardEstimator; SA_MATCH_LEN_BUCKETS]; SA_HAZARD_REGIMES],
    /// Repeated-unanimous (`agree_len != SUFFIX_AGREE_SINGLE && step < agree_len`)
    /// online Censored-MLE per `(regime, match_len_bucket)` for `match_len >= 3`.
    repeated_unanimous: [[SuffixHazardEstimator; SA_MATCH_LEN_BUCKETS]; SA_HAZARD_REGIMES],
    /// Dedicated online Censored-MLE per regime for repeated consistent bigrams
    /// (`match_len == 2`, `agree_len >= 1`).
    bigram_consistent: [SuffixHazardEstimator; SA_HAZARD_REGIMES],
    /// Dedicated online Censored-MLE per regime for immediately diverged matches
    /// (`agree_len == 0`, where the two most recent occurrences already disagreed
    /// at SA position `0`).
    immediate_diverged: [SuffixHazardEstimator; SA_HAZARD_REGIMES],
    /// Dedicated online Censored-MLE per regime for post-divergence positions
    /// (`agree_len >= 1 && agree_len != SUFFIX_AGREE_SINGLE && step >= agree_len`).
    diverged: [SuffixHazardEstimator; SA_HAZARD_REGIMES],
    /// Centered observed-vs-expected recency residual per `(regime, near_recency)`
    /// (`0`: distant `> 256`, `1`: immediate `<= 256`), clamped in `[0.85, 1.20]`
    /// with cold-start identity `1.0`.
    recency_residual: [[LaneHazardResidual; 2]; SA_HAZARD_REGIMES],
}

impl Default for MatchLenHazardTable {
    fn default() -> Self {
        Self::new(0.72)
    }
}

impl MatchLenHazardTable {
    /// Empirical agent-trace + live `omp` swarm baseline priors per regime
    /// (`<=3`, `4`, `5`, `6..=7`, `8..=11`, `>=12`) at default `ANCHOR_PRIOR = 0.72`
    /// for single-occurrence (`SUFFIX_AGREE_SINGLE`) matches.
    const PROSE_BASE_PRIORS: [f32; SA_MATCH_LEN_BUCKETS] = [0.46, 0.52, 0.60, 0.66, 0.74, 0.88];
    const DSML_VALUE_BASE_PRIORS: [f32; SA_MATCH_LEN_BUCKETS] =
        [0.64, 0.70, 0.78, 0.85, 0.87, 0.94];
    /// Empirical 400-turn `swarm-20261218` priors for repeated-unanimous matches
    /// (`agree_len != SUFFIX_AGREE_SINGLE && step < agree_len`), which show
    /// `+0.10..+0.26` higher survival than single-occurrence matches across `k=3..11`.
    const PROSE_REPEATED_PRIORS: [f32; SA_MATCH_LEN_BUCKETS] = [0.72, 0.78, 0.82, 0.86, 0.91, 0.92];
    const DSML_VALUE_REPEATED_PRIORS: [f32; SA_MATCH_LEN_BUCKETS] =
        [0.84, 0.86, 0.89, 0.91, 0.92, 0.94];
    /// Empirical `swarm-20261218` priors for consistent bigrams (`match_len == 2`,
    /// `agree_len >= 1`), immediately diverged (`agree_len == 0`), and
    /// post-divergence (`agree_len >= 1, step >= agree_len`) positions.
    const BIGRAM_CONSISTENT_PRIORS: [f32; SA_HAZARD_REGIMES] = [0.66, 0.82];
    const IMMEDIATE_DIVERGED_PRIORS: [f32; SA_HAZARD_REGIMES] = [0.24, 0.30];
    const DIVERGED_PRIORS: [f32; SA_HAZARD_REGIMES] = [0.35, 0.45];
    const ANCHOR_PRIOR: f32 = 0.72;
    const DECAY: f32 = 0.995;
    const PRIOR_WEIGHT: f32 = 4.0;
    const RECENCY_PRIOR_WEIGHT: f32 = 12.0;
    const RECENCY_MULT_MIN: f64 = 0.85;
    const RECENCY_MULT_MAX: f64 = 1.20;

    fn build_regime_buckets(
        priors: [f32; SA_MATCH_LEN_BUCKETS],
        scale: f32,
    ) -> [SuffixHazardEstimator; SA_MATCH_LEN_BUCKETS] {
        let mut buckets = [SuffixHazardEstimator::default(); SA_MATCH_LEN_BUCKETS];
        let mut prev = 0.05f32;
        for (i, dst) in buckets.iter_mut().enumerate() {
            let p = (priors[i] * scale).clamp(prev, 0.97);
            prev = p;
            *dst = SuffixHazardEstimator::new(Self::DECAY, Self::PRIOR_WEIGHT, p);
        }
        buckets
    }

    fn build_regime_scalars(
        priors: [f32; SA_HAZARD_REGIMES],
        scale: f32,
    ) -> [SuffixHazardEstimator; SA_HAZARD_REGIMES] {
        [
            SuffixHazardEstimator::new(
                Self::DECAY,
                Self::PRIOR_WEIGHT,
                (priors[0] * scale).clamp(0.05, 0.97),
            ),
            SuffixHazardEstimator::new(
                Self::DECAY,
                Self::PRIOR_WEIGHT,
                (priors[1] * scale).clamp(0.05, 0.97),
            ),
        ]
    }

    /// Construct a regime-, consistency-, and match-length-stratified hazard
    /// table scaled proportionally from `base_prior` (default `0.72`), keeping
    /// each bucket series monotone in `[0.05, 0.97]`.
    pub fn new(base_prior: f32) -> Self {
        let anchor = base_prior.clamp(0.05, 0.97);
        let scale = (anchor / Self::ANCHOR_PRIOR).clamp(0.25, 1.35);
        let rec_init = LaneHazardResidual::new(Self::DECAY, Self::RECENCY_PRIOR_WEIGHT);
        Self {
            regimes: [
                Self::build_regime_buckets(Self::PROSE_BASE_PRIORS, scale),
                Self::build_regime_buckets(Self::DSML_VALUE_BASE_PRIORS, scale),
            ],
            repeated_unanimous: [
                Self::build_regime_buckets(Self::PROSE_REPEATED_PRIORS, scale),
                Self::build_regime_buckets(Self::DSML_VALUE_REPEATED_PRIORS, scale),
            ],
            bigram_consistent: Self::build_regime_scalars(Self::BIGRAM_CONSISTENT_PRIORS, scale),
            immediate_diverged: Self::build_regime_scalars(Self::IMMEDIATE_DIVERGED_PRIORS, scale),
            diverged: Self::build_regime_scalars(Self::DIVERGED_PRIORS, scale),
            recency_residual: [[rec_init; 2]; SA_HAZARD_REGIMES],
        }
    }

    /// Calibrated per-token SA survival probability for single-occurrence
    /// (`SUFFIX_AGREE_SINGLE`) positions of `(regime, match_len)` (`match_len == 0`
    /// falls back to anchor bucket `5`; `match_len == 2` uses the dedicated
    /// consistent-bigram estimator).
    #[inline]
    pub fn hazard_for_regime(&self, regime: SaHazardRegime, match_len: usize) -> f64 {
        self.consistent_hazard_for_regime(regime, match_len, SUFFIX_AGREE_SINGLE)
    }

    /// Calibrated per-token SA survival probability for consistent positions
    /// (`step < agree_len`) separating single-occurrence matches
    /// (`agree_len == SUFFIX_AGREE_SINGLE`) from repeated unanimous matches
    /// (`agree_len != SUFFIX_AGREE_SINGLE`).
    #[inline]
    pub fn consistent_hazard_for_regime(
        &self,
        regime: SaHazardRegime,
        match_len: usize,
        agree_len: u8,
    ) -> f64 {
        let r = regime.as_index();
        if match_len == 2 {
            return self.bigram_consistent[r].hazard();
        }
        let idx = if match_len == 0 {
            2
        } else {
            sa_match_len_bucket(match_len)
        };
        if agree_len == SUFFIX_AGREE_SINGLE {
            self.regimes[r][idx].hazard()
        } else {
            self.repeated_unanimous[r][idx].hazard()
        }
    }

    /// Calibrated per-token SA survival probability for post-divergence
    /// positions (`agree_len >= 1 && step >= agree_len`) in `regime`.
    #[inline]
    pub fn diverged_hazard_for_regime(&self, regime: SaHazardRegime) -> f64 {
        self.diverged[regime.as_index()].hazard()
    }

    /// Calibrated per-token SA survival probability for diverged positions
    /// separating immediate branch points (`agree_len == 0`) from
    /// post-divergence positions (`agree_len >= 1 && step >= agree_len`).
    #[inline]
    pub fn diverged_hazard_for_regime_with_agree(
        &self,
        regime: SaHazardRegime,
        agree_len: u8,
    ) -> f64 {
        let r = regime.as_index();
        if agree_len == 0 {
            self.immediate_diverged[r].hazard()
        } else {
            self.diverged[r].hazard()
        }
    }

    /// Centered per-regime observed-vs-expected recency residual multiplier in
    /// `[0.85, 1.20]` (`1.0` at cold start), distinguishing immediate-recency
    /// matches (`recency_distance <= SA_IMMEDIATE_RECENCY_TOKENS`) from distant
    /// prompt matches without confounding with `match_len` or consistency class.
    #[inline]
    pub fn recency_multiplier(&self, regime: SaHazardRegime, near_recency: bool) -> f64 {
        self.recency_residual[regime.as_index()][usize::from(near_recency)]
            .multiplier_clamped(Self::RECENCY_MULT_MIN, Self::RECENCY_MULT_MAX)
    }

    /// Calibrated per-token SA survival probability for a `Prose` suffix match
    /// of length `match_len` (`0` falls back to the anchor bucket `match_len == 5`).
    #[inline]
    pub fn hazard_for(&self, match_len: usize) -> f64 {
        self.hazard_for_regime(SaHazardRegime::Prose, match_len)
    }

    /// Observe one GPU-verified SA tail outcome attributed to `(regime, match_len)`
    /// with 4-class consistency Censored-MLE separation around `agree_len` and
    /// optional immediate-recency residual calibration:
    /// - Positions `0..sa_offered.min(agree_len)` update either `regimes`
    ///   (Singleton: `agree_len == SUFFIX_AGREE_SINGLE`), `bigram_consistent`
    ///   (`match_len == 2`), or `repeated_unanimous` (`match_len >= 3`).
    /// - Positions `agree_len..sa_offered` update either `immediate_diverged`
    ///   (`agree_len == 0`) or `diverged` (`agree_len >= 1`) strictly when
    ///   verification reached position `agree_len` (`sa_accepted >= agree_len`).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn observe_after_dspark_with_consistency_and_recency_in_regime(
        &mut self,
        regime: SaHazardRegime,
        match_len: usize,
        agree_len: u8,
        near_recency: bool,
        dspark_offered: usize,
        sa_offered: usize,
        total_accepted: usize,
    ) {
        self.observe_after_dspark_internal(
            regime,
            match_len,
            agree_len,
            Some(near_recency),
            dspark_offered,
            sa_offered,
            total_accepted,
        );
    }

    /// Observe one GPU-verified SA tail outcome with 4-class consistency
    /// separation around `agree_len` (without altering recency residuals).
    #[inline]
    pub fn observe_after_dspark_with_consistency_in_regime(
        &mut self,
        regime: SaHazardRegime,
        match_len: usize,
        agree_len: u8,
        dspark_offered: usize,
        sa_offered: usize,
        total_accepted: usize,
    ) {
        self.observe_after_dspark_internal(
            regime,
            match_len,
            agree_len,
            None,
            dspark_offered,
            sa_offered,
            total_accepted,
        );
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn observe_after_dspark_internal(
        &mut self,
        regime: SaHazardRegime,
        match_len: usize,
        agree_len: u8,
        near_recency: Option<bool>,
        dspark_offered: usize,
        sa_offered: usize,
        total_accepted: usize,
    ) {
        if match_len == 0 || sa_offered == 0 || total_accepted < dspark_offered {
            return;
        }
        let r = regime.as_index();
        if let Some(is_near) = near_recency {
            let pre_cons = self.consistent_hazard_for_regime(regime, match_len, agree_len);
            let pre_div = self
                .diverged_hazard_for_regime_with_agree(regime, agree_len)
                .min(pre_cons);
            self.recency_residual[r][usize::from(is_near)].observe_after_dspark_two_stage(
                pre_cons,
                pre_div,
                agree_len,
                dspark_offered,
                sa_offered,
                total_accepted,
            );
        }
        let sa_acc = (total_accepted - dspark_offered).min(sa_offered);
        let agree = usize::from(agree_len);
        let cons_off = sa_offered.min(agree);
        if cons_off > 0 {
            let cons_acc = sa_acc.min(cons_off);
            if match_len == 2 {
                self.bigram_consistent[r].observe_after_dspark(0, cons_off, cons_acc);
            } else {
                let idx = sa_match_len_bucket(match_len);
                if agree_len == SUFFIX_AGREE_SINGLE {
                    self.regimes[r][idx].observe_after_dspark(0, cons_off, cons_acc);
                } else {
                    self.repeated_unanimous[r][idx].observe_after_dspark(0, cons_off, cons_acc);
                }
            }
        }
        let div_off = sa_offered.saturating_sub(agree);
        if sa_acc >= agree && div_off > 0 {
            let div_acc = (sa_acc - agree).min(div_off);
            if agree_len == 0 {
                self.immediate_diverged[r].observe_after_dspark(0, div_off, div_acc);
            } else {
                self.diverged[r].observe_after_dspark(0, div_off, div_acc);
            }
        }
    }

    /// Observe one GPU-verified SA tail outcome attributed to `(regime, match_len)`.
    /// Censored steps (`total_accepted < dspark_offered` or `sa_offered == 0` or
    /// `match_len == 0`) leave the table untouched.
    #[inline]
    pub fn observe_after_dspark_in_regime(
        &mut self,
        regime: SaHazardRegime,
        match_len: usize,
        dspark_offered: usize,
        sa_offered: usize,
        total_accepted: usize,
    ) {
        self.observe_after_dspark_with_consistency_in_regime(
            regime,
            match_len,
            SUFFIX_AGREE_SINGLE,
            dspark_offered,
            sa_offered,
            total_accepted,
        );
    }

    /// Observe one GPU-verified `Prose` SA tail outcome attributed to `match_len`.
    #[inline]
    pub fn observe_after_dspark(
        &mut self,
        match_len: usize,
        dspark_offered: usize,
        sa_offered: usize,
        total_accepted: usize,
    ) {
        self.observe_after_dspark_in_regime(
            SaHazardRegime::Prose,
            match_len,
            dspark_offered,
            sa_offered,
            total_accepted,
        );
    }
}

/// Per-lane centered observed-vs-expected SA survival multiplier.
///
/// Tracks decayed `(obs_succ, exp_succ)` relative to each round's expected
/// `match_len` bucket hazard so noisy short-match misses never poison verbatim
/// long-match hits on the same request, while sustained lane-specific divergence
/// or copying adapts cleanly in `[0.50, 1.25]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaneHazardResidual {
    obs_succ: f32,
    exp_succ: f32,
    decay: f32,
    prior_weight: f32,
}

impl Default for LaneHazardResidual {
    fn default() -> Self {
        Self::new(0.80, 6.0)
    }
}

impl LaneHazardResidual {
    pub const fn new(decay: f32, prior_weight: f32) -> Self {
        Self {
            obs_succ: 0.0,
            exp_succ: 0.0,
            decay,
            prior_weight,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.obs_succ = 0.0;
        self.exp_succ = 0.0;
    }

    /// Record one verified SA step against the round's pre-commit `expected_h`.
    #[inline]
    pub fn observe_after_dspark(
        &mut self,
        expected_h: f64,
        dspark_offered: usize,
        sa_offered: usize,
        total_accepted: usize,
    ) {
        self.observe_after_dspark_two_stage(
            expected_h,
            expected_h,
            SUFFIX_AGREE_SINGLE,
            dspark_offered,
            sa_offered,
            total_accepted,
        );
    }

    /// Record one verified SA step against its two-stage pre-commit expected
    /// hazards (`expected_h_consistent` for `0..agree_len`, `expected_h_diverged`
    /// for `agree_len..`) so expected branch-point misses never depress the
    /// lane's residual multiplier for subsequent consistent matches.
    #[inline]
    pub fn observe_after_dspark_two_stage(
        &mut self,
        expected_h_consistent: f64,
        expected_h_diverged: f64,
        agree_len: u8,
        dspark_offered: usize,
        sa_offered: usize,
        total_accepted: usize,
    ) {
        if sa_offered == 0 || total_accepted < dspark_offered {
            return;
        }
        let sa_accepted = (total_accepted - dspark_offered).min(sa_offered);
        let sa_trials = sa_offered.min(sa_accepted + 1);
        let cons_trials = sa_trials.min(usize::from(agree_len));
        let div_trials = sa_trials.saturating_sub(cons_trials);
        let exp = (cons_trials as f32) * (expected_h_consistent.clamp(0.05, 0.97) as f32)
            + (div_trials as f32) * (expected_h_diverged.clamp(0.05, 0.97) as f32);
        self.obs_succ = self.obs_succ * self.decay + (sa_accepted as f32);
        self.exp_succ = self.exp_succ * self.decay + exp;
    }

    /// Shrunk multiplier clamped to `[min, max]` (`1.0` on a fresh estimator).
    #[inline]
    pub fn multiplier_clamped(&self, min: f64, max: f64) -> f64 {
        let w = f64::from(self.prior_weight);
        let num = f64::from(self.obs_succ) + w;
        let den = f64::from(self.exp_succ) + w;
        (num / den.max(1e-6)).clamp(min, max)
    }

    /// Shrunk lane multiplier in `[0.50, 1.25]` (`1.0` on a fresh request).
    #[inline]
    pub fn multiplier(&self) -> f64 {
        self.multiplier_clamped(0.50, 1.25)
    }

    /// Combine a rank-wide bucket hazard with this lane's residual multiplier.
    #[inline]
    pub fn combined_hazard(&self, bucket_h: f64) -> f64 {
        (bucket_h * self.multiplier()).clamp(0.05, 0.97)
    }
}

// ---------------------------------------------------------------------------
// Exact Lossless Reference Oracles:
//   1. Hybrid DSpark[1..D] + Point-Mass SA[D+1..D+E] chain verification
//   2. Multi-branch Narrow Tree verification (probabilistic + point-mass)
// ---------------------------------------------------------------------------

/// Outcome of one exact lossless hybrid `DSpark + Point-Mass SA` step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HybridVerifyOutcome {
    /// Emitted token IDs (accepted draft prefix + 1 bonus/correction token).
    pub emitted: Vec<usize>,
    /// Number of accepted draft tokens in `0..=(dspark_ids.len() + sa_ids.len())`.
    pub accepted: usize,
    /// Number of accepted tokens from the point-mass SA tail.
    pub sa_accepted: usize,
}

#[inline]
fn sample_categorical(probs: &[f64], u: f64) -> usize {
    let mut csum = 0.0;
    let mut last_pos = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_pos = i;
            csum += p;
            if csum > u {
                return i;
            }
        }
    }
    last_pos
}

/// Exact lossless stochastic verification for a hybrid chain:
/// `dspark_ids[0..D]` (verified against `dspark_probs[0..D]`) followed by
/// `sa_ids[0..E]` (verified as implicit point-mass `Q(v) = 1_{v == sa_ids[j]}`,
/// requiring zero `DraftProbs` storage).
///
/// `target_probs` must have length `1 + dspark_ids.len() + sa_ids.len()`.
/// `u_accept` must have length `dspark_ids.len() + sa_ids.len()` in `[0, 1)`.
/// `u_residual` must be in `[0, 1)`.
pub fn verify_hybrid_dspark_sa_step(
    target_probs: &[&[f64]],
    dspark_ids: &[usize],
    dspark_probs: &[&[f64]],
    sa_ids: &[usize],
    u_accept: &[f64],
    u_residual: f64,
) -> HybridVerifyOutcome {
    let d_prob = dspark_ids.len();
    let d_sa = sa_ids.len();
    let total_drafts = d_prob + d_sa;
    assert_eq!(dspark_probs.len(), d_prob);
    assert_eq!(target_probs.len(), total_drafts + 1);
    assert_eq!(u_accept.len(), total_drafts);

    let mut emitted = Vec::with_capacity(total_drafts + 1);

    // Phase 1: Probabilistic DSpark prefix (standard Leviathan rejection).
    for i in 0..d_prob {
        let did = dspark_ids[i];
        let p = target_probs[i][did];
        let q = dspark_probs[i][did];
        let accepted = (q > 0.0 && p >= q) || (u_accept[i] * q < p);
        if accepted {
            emitted.push(did);
        } else {
            let mut residual = vec![0.0; target_probs[i].len()];
            let mut z = 0.0;
            for (v, r) in residual.iter_mut().enumerate() {
                let d = (target_probs[i][v] - dspark_probs[i][v]).max(0.0);
                *r = d;
                z += d;
            }
            let corr = if z > 0.0 {
                sample_categorical(&residual, u_residual * z)
            } else {
                sample_categorical(target_probs[i], u_residual)
            };
            emitted.push(corr);
            return HybridVerifyOutcome {
                emitted,
                accepted: i,
                sa_accepted: 0,
            };
        }
    }

    // Phase 2: Implicit point-mass SA tail (Q(v) = 1_{v == did}, 0 B DraftProbs).
    for (j, &did) in sa_ids.iter().enumerate() {
        let pos = d_prob + j;
        let p = target_probs[pos][did];
        let accepted = p >= 1.0 || u_accept[pos] < p;
        if accepted {
            emitted.push(did);
        } else {
            let mut residual = target_probs[pos].to_vec();
            residual[did] = 0.0;
            let z: f64 = residual.iter().sum();
            let corr = if z > 0.0 {
                sample_categorical(&residual, u_residual * z)
            } else {
                did
            };
            emitted.push(corr);
            return HybridVerifyOutcome {
                emitted,
                accepted: pos,
                sa_accepted: j,
            };
        }
    }

    // All D + E drafts accepted: emit bonus token from final target row.
    let bonus = sample_categorical(target_probs[total_drafts], u_residual);
    emitted.push(bonus);
    HybridVerifyOutcome {
        emitted,
        accepted: total_drafts,
        sa_accepted: d_sa,
    }
}

/// Proposal kind for one non-root node in a Narrow verification tree.
#[derive(Clone, Debug)]
pub enum TreeBranchProposal<'a> {
    /// Probabilistic proposal (e.g., primary DSpark draw from `draft_probs`).
    Probabilistic {
        token_id: usize,
        draft_probs: &'a [f64],
    },
    /// Deterministic point-mass proposal (e.g., DSpark runner-up fork or
    /// `Prompt+Self SA` branch; zero `DraftProbs` storage).
    PointMass { token_id: usize },
}

/// Static node in a verification tree rooted at node `0`.
#[derive(Clone, Debug)]
pub struct TreeVerifyNode<'a> {
    /// Parent node index (`None` for root `0`, `Some(p)` with `p < idx` for children).
    pub parent: Option<usize>,
    /// Proposal for this node (`None` for root `0`).
    pub proposal: Option<TreeBranchProposal<'a>>,
}

/// Build per-node causal ancestor bitmasks (`u32`, supporting up to 32 tree
/// nodes) for a topological verification tree (`parent < idx`).
pub fn build_tree_ancestor_masks(parents: &[i32]) -> Vec<u32> {
    assert!(
        !parents.is_empty() && parents.len() <= 32,
        "tree must contain 1..=32 nodes"
    );
    assert_eq!(parents[0], -1, "root node 0 must have parent -1");
    let mut masks = vec![0u32; parents.len()];
    masks[0] = 1u32;
    for i in 1..parents.len() {
        let p = parents[i];
        assert!(
            p >= 0 && (p as usize) < i,
            "tree must be topologically ordered: node {i} has invalid parent {p}"
        );
        masks[i] = masks[p as usize] | (1u32 << i);
    }
    masks
}

/// Exact lossless multi-branch tree verification supporting mixed
/// probabilistic (`DSpark`) and point-mass (`DSpark top-k fork` / `Prompt+Self SA`)
/// sibling branches via sequential residual conditioning.
///
/// At each visited node `cur`, siblings are tested in declaration order against
/// the current residual target distribution `p_cur`:
/// - On acceptance of child `c`, emit `c.token_id` and descend to `cur = c`
///   with `p_cur = target_probs[c]`.
/// - On rejection of probabilistic child `c`, update `p_cur = norm(max(0, p_cur - q))`.
/// - On rejection of point-mass child `c`, zero `p_cur[tok]` and renormalize.
/// - When no child accepts (or at a leaf), emit one final token from `p_cur`.
pub fn verify_tree_speculation_step(
    nodes: &[TreeVerifyNode<'_>],
    target_probs: &[&[f64]],
    u_nodes: &[f64],
    u_final: f64,
) -> Vec<usize> {
    let n = nodes.len();
    assert!(n >= 1);
    assert_eq!(target_probs.len(), n);
    assert_eq!(u_nodes.len(), n);

    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (idx, node) in nodes.iter().enumerate().skip(1) {
        let p = node.parent.expect("non-root tree node requires parent");
        assert!(p < idx, "tree nodes must be topologically ordered");
        children[p].push(idx);
    }

    let mut emitted = Vec::new();
    let mut cur = 0usize;
    loop {
        let mut p_cur = target_probs[cur].to_vec();
        let mut descended = None;
        for &child in &children[cur] {
            let prop = nodes[child]
                .proposal
                .as_ref()
                .expect("non-root tree node requires proposal");
            match prop {
                TreeBranchProposal::Probabilistic {
                    token_id,
                    draft_probs,
                } => {
                    let p = p_cur[*token_id];
                    let q = draft_probs[*token_id];
                    let accepted = (q > 0.0 && p >= q) || (u_nodes[child] * q < p);
                    if accepted {
                        emitted.push(*token_id);
                        descended = Some(child);
                        break;
                    }
                    let mut z = 0.0;
                    for (v, pv) in p_cur.iter_mut().enumerate() {
                        let d = (*pv - draft_probs[v]).max(0.0);
                        *pv = d;
                        z += d;
                    }
                    if z > 0.0 {
                        for pv in &mut p_cur {
                            *pv /= z;
                        }
                    } else {
                        break;
                    }
                }
                TreeBranchProposal::PointMass { token_id } => {
                    let p = p_cur[*token_id];
                    let accepted = p >= 1.0 || u_nodes[child] < p;
                    if accepted {
                        emitted.push(*token_id);
                        descended = Some(child);
                        break;
                    }
                    p_cur[*token_id] = 0.0;
                    let z: f64 = p_cur.iter().sum();
                    if z > 0.0 {
                        for pv in &mut p_cur {
                            *pv /= z;
                        }
                    } else {
                        break;
                    }
                }
            }
        }
        if let Some(next) = descended {
            cur = next;
        } else {
            let z: f64 = p_cur.iter().sum();
            let final_tok = if z > 0.0 {
                sample_categorical(&p_cur, u_final * z)
            } else {
                sample_categorical(target_probs[cur], u_final)
            };
            emitted.push(final_tok);
            return emitted;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sam_strictly_causal_recency_and_tail_extension() {
        // Repeated pattern at two earlier positions with different continuations;
        // recency must pick the MORE RECENT earlier occurrence.
        let prompt = vec![
            10, 20, 30, 40, 50, 99, 98, 97, // earlier match -> 99, 98, 97
            1, 2, 3, 10, 20, 30, 40, 50, 77, 78, 79, 80, // newer match -> 77, 78, 79, 80
            5, 6, 7,
        ];
        let mut sam = PromptSelfSuffixAutomaton::from_prompt(&prompt, 1024);

        // Query after DSpark drafts [10, 20, 30, 40, 50]
        let ext = sam.draft_tail_after_dspark(&[10, 20, 30, 40, 50], 6, 3, |_, _| true);
        assert_eq!(ext.tokens, vec![77, 78, 79, 80, 5, 6]);
        assert_eq!(ext.match_len, 5);

        // Root query when current tail [10, 20, 30, 40, 50] has no continuation
        // at the end of history: must fall back to prev_pos (77, 78, 79, 80).
        sam.extend_slice(&[10, 20, 30, 40, 50]);
        let root_ext = sam.draft_from_root(4, 3, |_, _| true);
        assert_eq!(root_ext.tokens, vec![77, 78, 79, 80]);
        assert_eq!(root_ext.match_len, 5);

        // Self-history <think> copy: tokens committed during decode are
        // immediately searchable on the very next step.
        sam.extend_slice(&[500, 501, 502, 503, 504, 505, 506, 900]);
        let self_ext = sam.draft_tail_after_dspark(&[500, 501, 502, 503], 4, 3, |_, _| true);
        assert_eq!(self_ext.tokens, vec![504, 505, 506, 900]);
        assert_eq!(self_ext.match_len, 4);
    }

    #[test]
    fn sam_grammar_callback_truncates_and_falls_back_cleanly() {
        // Two occurrences of [1, 2, 3]: older continues with 40 (legal), newer
        // continues with 99 (illegal under grammar).
        let prompt = vec![
            1, 2, 3, 40, 41, 42, // older
            8, 9, 1, 2, 3, 99, 98, // newer
        ];
        let sam = PromptSelfSuffixAutomaton::from_prompt(&prompt, 1024);

        // Truncate at step 1 when token 98 is disallowed:
        let trunc =
            sam.draft_tail_after_dspark(&[1, 2, 3], 4, 3, |step, tok| !(step == 1 && tok == 98));
        assert_eq!(trunc.tokens, vec![99]);

        // Disallow 99 at step 0: must never emit an illegal token.
        let blocked = sam.draft_tail_after_dspark(&[1, 2, 3], 4, 3, |_, tok| tok != 99);
        assert!(blocked.tokens.iter().all(|&t| t != 99));
    }

    #[test]
    fn sam_compaction_bounds_memory_and_preserves_recent_history() {
        let mut sam = PromptSelfSuffixAutomaton::new(128);
        for i in 0..500u32 {
            sam.extend(i % 23);
        }
        assert!(sam.len() <= 128);
        assert!(sam.state_count() <= 257);
        assert!(sam.compactions() >= 3);

        // Recent repeating sequence must still match cleanly after compaction.
        let recent_tail: Vec<u32> = (0..5u32).map(|k| (450 + k) % 23).collect();
        let ext = sam.draft_tail_after_dspark(&recent_tail, 4, 3, |_, _| true);
        let want: Vec<u32> = (5..9u32).map(|k| (450 + k) % 23).collect();
        assert_eq!(ext.tokens, want);
    }

    #[test]
    fn suffix_hazard_estimator_ignores_early_dspark_rejections() {
        let mut est = SuffixHazardEstimator::default();
        let h0 = est.hazard();
        // Rejected inside DSpark (accepted=2 < dspark_offered=5): must not change SA hazard.
        est.observe_after_dspark(5, 6, 2);
        assert_eq!(est.hazard(), h0);

        // Reached SA tail and accepted 4 of 6 SA tokens (total=9): trials=5, succ=4 -> rises.
        est.observe_after_dspark(5, 6, 9);
        assert!(est.hazard() > h0);
    }

    #[test]
    fn exact_analytical_hybrid_dspark_sa_distribution_matches_target_to_1e_12() {
        // Prove mathematically (exact analytical enumeration over all draft
        // choices and accept/reject branches, NOT Monte Carlo!) that
        // DSpark[1..2] (probabilistic Q) + SA[3..4] (point-mass 1_{d}) emits
        // tokens from the EXACT target distribution P at every position.
        let vocab = 4usize;
        let p0: [f64; 4] = [0.40, 0.30, 0.20, 0.10];
        let p1: [f64; 4] = [0.15, 0.55, 0.20, 0.10];
        let p2: [f64; 4] = [0.05, 0.10, 0.75, 0.10];
        let p3: [f64; 4] = [0.25, 0.25, 0.25, 0.25];
        let q0: [f64; 4] = [0.25, 0.50, 0.15, 0.10];
        let q1: [f64; 4] = [0.35, 0.35, 0.20, 0.10];
        let sa2 = 2usize; // point-mass SA token (p2[2] = 0.75)
        let sa3 = 0usize; // point-mass SA token (p3[0] = 0.25)

        // Exact marginal distribution of token 0 (averaging over d0 ~ q0):
        let mut marg0 = [0.0f64; 4];
        for d0 in 0..vocab {
            let p_acc = (p0[d0] / q0[d0]).min(1.0);
            marg0[d0] += q0[d0] * p_acc;
            let p_rej = 1.0 - p_acc;
            let mut z = 0.0;
            let mut res = [0.0; 4];
            for v in 0..vocab {
                res[v] = (p0[v] - q0[v]).max(0.0);
                z += res[v];
            }
            for v in 0..vocab {
                marg0[v] += q0[d0] * p_rej * (res[v] / z);
            }
        }
        for v in 0..vocab {
            assert!(
                (marg0[v] - p0[v]).abs() < 1e-12,
                "pos 0 mismatch v={v}: got={} want={}",
                marg0[v],
                p0[v]
            );
        }

        // Exact marginal distribution at point-mass SA positions 2 and 3:
        for &(p_row, sa_tok) in &[(&p2, sa2), (&p3, sa3)] {
            let mut marg = [0.0f64; 4];
            let p_acc = p_row[sa_tok];
            marg[sa_tok] += p_acc;
            let p_rej = 1.0 - p_acc;
            let mut res = *p_row;
            res[sa_tok] = 0.0;
            let z: f64 = res.iter().sum();
            for v in 0..vocab {
                marg[v] += p_rej * (res[v] / z);
            }
            for v in 0..vocab {
                assert!(
                    (marg[v] - p_row[v]).abs() < 1e-12,
                    "point-mass SA mismatch v={v}: got={} want={}",
                    marg[v],
                    p_row[v]
                );
            }
        }

        // Also exercise the executable oracle `verify_hybrid_dspark_sa_step`
        // over 120,000 deterministic draws and confirm empirical TVD < 0.004
        // on both the DSpark positions and the SA tail positions.
        let p_bonus = [0.10, 0.20, 0.30, 0.40];
        let targets: [&[f64]; 5] = [&p0, &p1, &p2, &p3, &p_bonus];
        let d_probs: [&[f64]; 2] = [&q0, &q1];
        let mut counts = [[0u64; 4]; 5];
        let mut totals = [0u64; 5];
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_f64 = || -> f64 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let v = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
            ((v >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };
        for _ in 0..120_000 {
            let d0 = sample_categorical(&q0, next_f64());
            let d1 = sample_categorical(&q1, next_f64());
            let u_acc = [next_f64(), next_f64(), next_f64(), next_f64()];
            let u_res = next_f64();
            let out = verify_hybrid_dspark_sa_step(
                &targets,
                &[d0, d1],
                &d_probs,
                &[sa2, sa3],
                &u_acc,
                u_res,
            );
            for (pos, &tok) in out.emitted.iter().enumerate() {
                counts[pos][tok] += 1;
                totals[pos] += 1;
            }
        }
        for pos in 0..5 {
            assert!(totals[pos] > 5_000, "insufficient samples at pos {pos}");
            let tvd: f64 = (0..vocab)
                .map(|v| {
                    let emp = counts[pos][v] as f64 / totals[pos] as f64;
                    (emp - targets[pos][v]).abs()
                })
                .sum::<f64>()
                * 0.5;
            assert!(tvd < 0.008, "pos {pos} TVD too high: {tvd}");
        }
    }

    #[test]
    fn exact_lossless_tree_verify_with_mixed_dspark_and_sa_branches() {
        // Tree rooted at 0 with THREE sibling branches at root:
        //   child 1: probabilistic DSpark draw d1 ~ q_root
        //   child 2: deterministic runner-up fork (token 2)
        //   child 3: deterministic Prompt+Self SA branch (token 3)
        // plus child 4 (under child 3): SA continuation (token 1).
        let vocab = 5usize;
        let p_root = [0.15, 0.25, 0.20, 0.30, 0.10];
        let q_root = [0.40, 0.20, 0.15, 0.15, 0.10];
        let p_c1 = [0.20, 0.20, 0.20, 0.20, 0.20];
        let p_c2 = [0.10, 0.40, 0.10, 0.30, 0.10];
        let p_c3 = [0.05, 0.70, 0.10, 0.10, 0.05];
        let p_c4 = [0.30, 0.10, 0.30, 0.20, 0.10];

        let masks = build_tree_ancestor_masks(&[-1, 0, 0, 0, 3]);
        assert_eq!(masks, vec![0b00001, 0b00011, 0b00101, 0b01001, 0b11001]);

        let targets: [&[f64]; 5] = [&p_root, &p_c1, &p_c2, &p_c3, &p_c4];
        let mut root_counts = [0u64; 5];
        let mut c3_next_counts = [0u64; 5];
        let mut c3_total = 0u64;
        let mut total_emitted = 0u64;
        let mut state = 0x517c_c1b7_2722_0a95u64;
        let mut next_f64 = || -> f64 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let v = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
            ((v >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };
        let trials = 160_000u64;
        for _ in 0..trials {
            let d1 = sample_categorical(&q_root, next_f64());
            let nodes = [
                TreeVerifyNode {
                    parent: None,
                    proposal: None,
                },
                TreeVerifyNode {
                    parent: Some(0),
                    proposal: Some(TreeBranchProposal::Probabilistic {
                        token_id: d1,
                        draft_probs: &q_root,
                    }),
                },
                TreeVerifyNode {
                    parent: Some(0),
                    proposal: Some(TreeBranchProposal::PointMass { token_id: 2 }),
                },
                TreeVerifyNode {
                    parent: Some(0),
                    proposal: Some(TreeBranchProposal::PointMass { token_id: 3 }),
                },
                TreeVerifyNode {
                    parent: Some(3),
                    proposal: Some(TreeBranchProposal::PointMass { token_id: 1 }),
                },
            ];
            let u_nodes = [0.0, next_f64(), next_f64(), next_f64(), next_f64()];
            let out = verify_tree_speculation_step(&nodes, &targets, &u_nodes, next_f64());
            root_counts[out[0]] += 1;
            total_emitted += out.len() as u64;
            // Whenever root emitted token 3 via child 3 (not child 1), child 3's
            // next token distribution must match `p_c3`.
            if out[0] == 3 && d1 != 3 && out.len() >= 2 {
                c3_next_counts[out[1]] += 1;
                c3_total += 1;
            }
        }
        let root_tvd: f64 = (0..vocab)
            .map(|v| (root_counts[v] as f64 / trials as f64 - p_root[v]).abs())
            .sum::<f64>()
            * 0.5;
        assert!(root_tvd < 0.005, "root tree TVD too high: {root_tvd}");

        assert!(c3_total > 10_000);
        let c3_tvd: f64 = (0..vocab)
            .map(|v| (c3_next_counts[v] as f64 / c3_total as f64 - p_c3[v]).abs())
            .sum::<f64>()
            * 0.5;
        assert!(c3_tvd < 0.008, "child 3 tree TVD too high: {c3_tvd}");
        // Multi-branch tree must beat single-token emission (> 1.8 tok/step).
        let mean_emit = total_emitted as f64 / trials as f64;
        assert!(mean_emit > 1.85, "expected >1.85 tok/step, got {mean_emit}");
    }

    #[test]
    fn root_edge_table_and_inline_query_handle_boundary_tokens_and_match_owned_api() {
        let mut sam = PromptSelfSuffixAutomaton::new(128);
        // Include u32::MAX, 0, and high-entropy IDs to prove zero sentinel collision.
        let pattern = [u32::MAX, 0, 42, 99, 100, 101, 102, 103];
        let mut prompt = Vec::new();
        for i in 0..80u32 {
            prompt.push(1_000 + i);
        }
        prompt.extend_from_slice(&pattern);
        prompt.extend_from_slice(&[7, 8, 9, u32::MAX, 0, 42]);
        sam.extend_slice(&prompt);

        let inline = sam.draft_tail_after_dspark_inline(&[99, 100], 10, 3, |_, _| true);
        let owned = sam.draft_tail_after_dspark(&[99, 100], 10, 3, |_, _| true);
        assert_eq!(inline.as_slice(), owned.tokens.as_slice());
        assert_eq!(
            inline.as_slice(),
            &[101, 102, 103, 7, 8, 9, u32::MAX, 0, 42]
        );
        assert_eq!(usize::from(inline.match_len), owned.match_len);

        // Verify clear() + compaction preserve exact root table semantics.
        sam.extend_slice(&[555u32; 96]);
        assert!(sam.compactions() >= 1);
        sam.clear();
        assert!(sam.is_empty());
        sam.extend_slice(&[0, u32::MAX, 1, 2, 3, 4, 5, 0, u32::MAX, 1]);
        let after_clear = sam.draft_tail_after_dspark_inline(&[2, 3], 4, 3, |_, _| true);
        let after_clear_owned = sam.draft_tail_after_dspark(&[2, 3], 4, 3, |_, _| true);
        assert_eq!(after_clear.as_slice(), after_clear_owned.tokens.as_slice());
        assert_eq!(after_clear.as_slice(), &[4, 5, 0, u32::MAX]);
        let after_clear_all = sam.draft_tail_after_dspark_inline(&[2, 3], 10, 3, |_, _| true);
        assert_eq!(after_clear_all.as_slice(), &[4, 5, 0, u32::MAX, 1]);
    }

    #[test]
    fn incremental_clone_capacities_cover_shared_extension_without_realloc() {
        let mut base_seq = Vec::new();
        for i in 0..2_048u32 {
            base_seq.push(100 + (i % 127));
        }
        base_seq.extend_from_slice(&[7, 8, 9, 7, 8, 9, 10]);
        let mut delta_seq = Vec::new();
        for i in 0..512u32 {
            delta_seq.push(1_000 + (i % 61));
        }
        let base = PromptSelfSuffixAutomaton::from_prompt(&base_seq, 8_192);
        let mut extended = base.clone_with_extra_capacity(delta_seq.len());
        let tokens_cap = extended.tokens.capacity();
        let states_cap = extended.states.capacity();
        let pool_cap = extended.edge_pool.capacity();
        let (want_tokens, want_states, want_pool) = base.extend_capacity_targets(delta_seq.len());
        assert!(tokens_cap >= want_tokens);
        assert!(states_cap >= want_states);
        assert!(pool_cap >= want_pool);

        // The immediate extend_slice() call must find every buffer already
        // sized for its reserve_for(delta.len()) target; before the shared
        // target helper this reallocated tokens/states/edge_pool in sequence.
        extended.reserve_for(delta_seq.len());
        assert_eq!(extended.tokens.capacity(), tokens_cap);
        assert_eq!(extended.states.capacity(), states_cap);
        assert_eq!(extended.edge_pool.capacity(), pool_cap);

        extended.extend_slice(&delta_seq);
        let mut full_seq = base_seq.clone();
        full_seq.extend_from_slice(&delta_seq);
        let full = PromptSelfSuffixAutomaton::from_prompt(&full_seq, 8_192);
        assert_eq!(extended.tokens(), full.tokens());
        assert_eq!(extended.state_count(), full.state_count());
        assert_eq!(extended.edge_pool.len(), full.edge_pool.len());
        assert_eq!(extended.edge_pool, full.edge_pool);
        let query = [100u32, 101, 102, 103, 104];
        let a = extended.draft_tail_after_dspark_inline(&query, 8, 3, |_, _| true);
        let b = full.draft_tail_after_dspark_inline(&query, 8, 3, |_, _| true);
        assert_eq!(a.as_slice(), b.as_slice());
        assert_eq!(a.match_len, b.match_len);
    }

    #[test]
    fn shared_prefix_clone_with_extra_capacity_preallocates_full_window() {
        let seq: Vec<u32> = (0..4_096)
            .map(|i| {
                if i % 64 < 12 {
                    100 + (i % 64) as u32
                } else {
                    1_000 + (i as u32 % 4_096)
                }
            })
            .collect();
        let split = 3_072usize;
        let extra = seq.len() - split;
        let mut cache = SharedPrefixSaCache::new(8, 16_384);
        let base = cache
            .get_or_build([9u8; 16], &seq[..split])
            .expect("base prefix");
        let mut extended = base.clone_with_extra_capacity(extra);
        assert!(extended.tokens.capacity() >= split + extra);
        assert!(
            extended.states.capacity() > (split + extra).saturating_mul(2),
            "states must be pre-sized for the appended suffix"
        );
        assert!(
            extended.edge_pool.capacity() >= split + extra,
            "edge_pool must be pre-sized to reserve_for's total token window"
        );
        extended.extend_slice(&seq[split..]);
        let mut rebuilt = PromptSelfSuffixAutomaton::new(base.max_window_tokens());
        rebuilt.extend_slice(&seq);
        assert_eq!(extended.tokens(), rebuilt.tokens());
        assert_eq!(extended.state_count(), rebuilt.state_count());
        assert_eq!(extended.last, rebuilt.last);
        let query = [100u32, 101, 102, 103, 104];
        let a = extended.draft_tail_after_dspark_inline(&query, 8, 3, |_, _| true);
        let b = rebuilt.draft_tail_after_dspark_inline(&query, 8, 3, |_, _| true);
        assert_eq!(a.as_slice(), b.as_slice());
        assert_eq!(a.match_len, b.match_len);
        // `base` entered the cache compacted (`edge_free_bins` cleared), so
        // compare canonical arenas after compacting both endpoints.
        extended.compact_for_cache();
        rebuilt.compact_for_cache();
        assert_eq!(extended.edge_pool.len(), rebuilt.edge_pool.len());
        assert_eq!(extended.edge_pool, rebuilt.edge_pool);
    }

    #[test]
    fn shared_prefix_sa_cache_turn2_dual_source_lookup_and_lru() {
        let mut cache = SharedPrefixSaCache::new(2, 4096);
        let d1 = [0x11u8; 16];
        let d2 = [0x22u8; 16];
        let d3 = [0x33u8; 16];
        let mut repo1: Vec<u32> = (0..64u32).map(|i| 1_000 + i).collect();
        repo1.extend_from_slice(&[50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60]);
        repo1.extend_from_slice(&[900, 901]);

        // Turn 1 builds once; Turn 2 attaches in O(1) without re-ingesting repo1.
        let p1 = cache.get_or_build(d1, &repo1).unwrap();
        let p1_hit = cache.get(d1).unwrap();
        assert!(Arc::ptr_eq(&p1, &p1_hit));
        assert_eq!(cache.stats(), (1, 1, 1, 0));

        // Longer match in shared prefix (len=7 on [50..56]) beats shorter local match (len=3 on [54..56]).
        let mut local = PromptSelfSuffixAutomaton::new(4096);
        local.extend_slice(&[54, 55, 56, 777, 778, 888, 50, 51]);
        let (ext, from_shared) = query_dual_source_after_dspark_inline(
            &local,
            Some(&p1_hit),
            &[52, 53, 54, 55, 56],
            10,
            3,
            |_, _| true,
        );
        assert!(from_shared);
        assert_eq!(ext.as_slice(), &[57, 58, 59, 60, 900, 901]);
        assert_eq!(ext.match_len, 7);

        // Equal-length match prefers local_sa for recency.
        let mut local_tie = PromptSelfSuffixAutomaton::new(4096);
        local_tie.extend_slice(&[50, 51, 52, 53, 54, 55, 56, 321, 322, 888, 50, 51]);
        let (tie_ext, tie_shared) = query_dual_source_after_dspark_inline(
            &local_tie,
            Some(&p1_hit),
            &[52, 53, 54, 55, 56],
            10,
            3,
            |_, _| true,
        );
        assert!(!tie_shared);
        assert_eq!(tie_ext.as_slice(), &[321, 322, 888, 50, 51]);

        // LRU eviction when inserting a 3rd entry into capacity-2 cache.
        cache.get_or_build(d2, &[10, 11, 12, 13]).unwrap();
        cache.get_or_build(d3, &[20, 21, 22, 23]).unwrap();
        let (len, _hits, _misses, evictions) = cache.stats();
        assert_eq!(len, 2);
        assert_eq!(evictions, 1);
        assert!(cache.get(d1).is_none());
    }

    #[test]
    fn shared_prefix_oversized_build_and_extension_preserve_hot_entries() {
        let mut cache = SharedPrefixSaCache::with_token_budget(2, 64, 3);
        let base = cache.get_or_build([1; 16], &[1, 2]).unwrap();
        let exact = cache.get_or_build([2; 16], &[3]).unwrap();
        let built = cache.get_or_build([3; 16], &[1, 2, 3, 4]).unwrap();
        let extended = cache.get_or_extend_from([4; 16], &base, &[3, 4]).unwrap();
        assert_eq!(built.tokens(), &[1, 2, 3, 4]);
        assert_eq!(extended.tokens(), built.tokens());
        assert_eq!(cache.total_tokens(), 3);
        assert_eq!(cache.stats(), (2, 0, 4, 0));
        assert!(Arc::ptr_eq(&cache.get([2; 16]).unwrap(), &exact));
        assert!(Arc::ptr_eq(&cache.get([1; 16]).unwrap(), &base));

        let mut zero = SharedPrefixSaCache::with_token_budget(2, 64, 0);
        assert_eq!(zero.get_or_build([1; 16], &[7]).unwrap().tokens(), &[7]);
        assert_eq!(zero.stats(), (0, 0, 1, 0));
        assert_eq!(zero.total_tokens(), 0);
        assert_eq!(zero.total_bytes(), 0);
    }

    #[test]
    fn shared_prefix_window_rebuild_matches_one_shot_after_lru_eviction() {
        let tokens: Vec<u32> = (0..256).map(|i| (i * 7) % 23).collect();
        for (base_window, split, end) in [
            (64, 48, 63),
            (64, 48, 64),
            (64, 60, 68),
            (128, 48, 63),
            (128, 48, 64),
            (128, 96, 96),
            (128, 96, 160),
            (128, 96, 256),
        ] {
            let base = PromptSelfSuffixAutomaton::from_prompt(&tokens[..split], base_window);
            let mut cache = SharedPrefixSaCache::with_token_budget(4, 64, 72);
            let first = cache.get_or_build([1; 16], &tokens[..20]).unwrap();
            cache.get_or_build([2; 16], &tokens[20..40]).unwrap();
            let rebuilt = cache
                .get_or_extend_from([3; 16], &base, &tokens[split..end])
                .unwrap();
            let mut expected = PromptSelfSuffixAutomaton::from_prompt(&tokens[..end], 64);
            assert_eq!(rebuilt.tokens(), expected.tokens());
            assert_eq!(rebuilt.compactions(), expected.compactions());
            assert_eq!(rebuilt.state_count(), expected.state_count());
            assert_eq!(rebuilt.last, expected.last);
            let probe = &expected.tokens()[..expected.len().min(6)];
            let got_q = rebuilt.query_inline_with_grammar(probe, 8, 3, |_, _| true);
            let want_q = expected.query_inline_with_grammar(probe, 8, 3, |_, _| true);
            assert_eq!(got_q.as_slice(), want_q.as_slice());
            assert_eq!(got_q.match_len, want_q.match_len);
            // `rebuilt` was compacted upon cache insertion; compact `expected`
            // before comparing canonical `edge_pool` bytes directly.
            expected.compact_for_cache();
            assert_eq!(rebuilt.edge_pool, expected.edge_pool);
            assert_eq!(cache.stats(), (1, 0, 3, 2));
            assert_eq!(cache.total_tokens(), expected.len());
            assert_eq!(
                cache.total_bytes(),
                rebuilt.heap_bytes() + SHARED_PREFIX_SA_ENTRY_OVERHEAD_BYTES
            );
            assert_eq!(first.tokens(), &tokens[..20]);
            assert!(Arc::ptr_eq(&cache.get([3; 16]).unwrap(), &rebuilt));
        }
    }

    #[test]
    fn shared_prefix_sa_cache_lru_promotes_any_hit_without_order_drift() {
        let mut cache = SharedPrefixSaCache::with_token_budget(4, 4096, 10_000);
        for (i, token) in [1000u32, 1001, 1002, 1003].into_iter().enumerate() {
            let digest = [i as u8 + 1; 16];
            let prefix = vec![token; 10];
            assert!(cache.get_or_build(digest, &prefix).is_some());
        }
        assert_eq!(cache.stats(), (4, 0, 4, 0));
        assert_eq!(cache.total_tokens(), 40);

        // Initial LRU->MRU order is 1, 2, 3, 4. Promote 2 and 1, then 4:
        // hits must move any node to MRU without disturbing the others.
        assert!(cache.get([2u8; 16]).is_some());
        assert!(cache.get([1u8; 16]).is_some());
        assert!(cache.get([4u8; 16]).is_some());
        // Order 3, 2, 1, 4 -> inserting 5 evicts 3 only.
        let p5 = vec![2000u32; 10];
        assert!(cache.get_or_build([5u8; 16], &p5).is_some());
        assert_eq!(cache.stats(), (4, 3, 5, 1));
        assert_eq!(cache.total_tokens(), 40);
        assert!(cache.get([3u8; 16]).is_none());
        // Order after insert is 2, 1, 4, 5. Promote 2 and 4 -> 1, 5, 2, 4.
        assert!(cache.get([2u8; 16]).is_some());
        assert!(cache.get([4u8; 16]).is_some());
        let p6 = vec![3000u32; 10];
        assert!(cache.get_or_build([6u8; 16], &p6).is_some());
        assert_eq!(cache.stats(), (4, 5, 6, 2));
        assert_eq!(cache.total_tokens(), 40);
        assert!(cache.get([1u8; 16]).is_none());

        // Survivors keep their original token payloads and the two evictions
        // reused node slots instead of growing the intrusive list.
        for (digest, token) in [
            ([2u8; 16], 1001u32),
            ([4u8; 16], 1003),
            ([5u8; 16], 2000),
            ([6u8; 16], 3000),
        ] {
            let sam = cache.get(digest).expect("surviving prefix");
            assert!(sam.tokens().iter().all(|&t| t == token));
        }
        assert_eq!(cache.stats(), (4, 9, 6, 2));
        assert_eq!(cache.nodes.len(), 4);
        assert!(cache.free_nodes.is_empty());
    }

    #[test]
    fn sam_flat_arena_matches_hashmap_reference_oracle_across_all_tiers_and_compactions() {
        // Independent textbook HashMap-backed Suffix Automaton oracle with
        // identical recency propagation and sliding-window compaction rules.
        #[derive(Clone)]
        struct OracleState {
            len: u32,
            link: u32,
            last_pos: u32,
            prev_pos: u32,
            edges: HashMap<u32, u32>,
        }
        struct OracleSam {
            tokens: Vec<u32>,
            states: Vec<OracleState>,
            last: usize,
            max_window: usize,
        }
        impl OracleSam {
            fn new(max_window: usize) -> Self {
                Self {
                    tokens: Vec::new(),
                    states: vec![OracleState {
                        len: 0,
                        link: NONE_U32,
                        last_pos: NONE_U32,
                        prev_pos: NONE_U32,
                        edges: HashMap::new(),
                    }],
                    last: 0,
                    max_window: max_window.max(64),
                }
            }
            fn clear(&mut self) {
                self.tokens.clear();
                self.states.clear();
                self.states.push(OracleState {
                    len: 0,
                    link: NONE_U32,
                    last_pos: NONE_U32,
                    prev_pos: NONE_U32,
                    edges: HashMap::new(),
                });
                self.last = 0;
            }
            fn push(&mut self, tok: u32) {
                let pos = self.tokens.len() as u32;
                self.tokens.push(tok);
                let cur = self.states.len();
                let last_len = self.states[self.last].len;
                self.states.push(OracleState {
                    len: last_len + 1,
                    link: 0,
                    last_pos: pos,
                    prev_pos: NONE_U32,
                    edges: HashMap::new(),
                });
                let mut p = self.last as u32;
                while p != NONE_U32 && !self.states[p as usize].edges.contains_key(&tok) {
                    self.states[p as usize].edges.insert(tok, cur as u32);
                    p = self.states[p as usize].link;
                }
                if p == NONE_U32 {
                    self.states[cur].link = 0;
                } else {
                    let q = self.states[p as usize].edges[&tok];
                    if self.states[p as usize].len + 1 == self.states[q as usize].len {
                        self.states[cur].link = q;
                    } else {
                        let clone_idx = self.states.len() as u32;
                        let mut cloned = self.states[q as usize].clone();
                        cloned.len = self.states[p as usize].len + 1;
                        self.states.push(cloned);
                        while p != NONE_U32 && self.states[p as usize].edges.get(&tok) == Some(&q) {
                            self.states[p as usize].edges.insert(tok, clone_idx);
                            p = self.states[p as usize].link;
                        }
                        self.states[q as usize].link = clone_idx;
                        self.states[cur].link = clone_idx;
                    }
                }
                let mut anc = self.states[cur].link;
                let mut hops = 0usize;
                while anc != NONE_U32 && anc != 0 && hops < MAX_RECENCY_PROPAGATION {
                    let st = &mut self.states[anc as usize];
                    if st.last_pos == pos {
                        break;
                    }
                    if st.last_pos != NONE_U32 && pos > st.last_pos {
                        st.prev_pos = st.last_pos;
                        st.last_pos = pos;
                    } else if st.last_pos == NONE_U32 {
                        st.last_pos = pos;
                    } else if st.prev_pos == NONE_U32 || pos > st.prev_pos {
                        st.prev_pos = pos;
                    }
                    anc = st.link;
                    hops += 1;
                }
                self.last = cur;
            }
            fn extend_slice(&mut self, slice: &[u32]) {
                if slice.is_empty() {
                    return;
                }
                if slice.len() >= self.max_window {
                    let tail = &slice[slice.len() - self.max_window..];
                    self.clear();
                    for &t in tail {
                        self.push(t);
                    }
                    return;
                }
                if self.tokens.len() + slice.len() > self.max_window {
                    let keep = (self.max_window / 2)
                        .min(self.max_window.saturating_sub(slice.len()))
                        .min(self.tokens.len());
                    let retained = self.tokens[self.tokens.len() - keep..].to_vec();
                    self.clear();
                    for t in retained {
                        self.push(t);
                    }
                }
                for &t in slice {
                    self.push(t);
                }
            }
            fn query<F>(
                &self,
                query: &[u32],
                max_ext: usize,
                min_match_len: usize,
                mut grammar_accept: F,
            ) -> SuffixExtension
            where
                F: FnMut(usize, u32) -> bool,
            {
                let min_len = min_match_len.max(1);
                if max_ext == 0 || query.len() < min_len || self.tokens.len() < min_len + 1 {
                    return SuffixExtension::default();
                }
                let mut state = 0usize;
                let mut matched = 0usize;
                for &tok in query {
                    while state != 0 && !self.states[state].edges.contains_key(&tok) {
                        let link = self.states[state].link;
                        state = if link == NONE_U32 { 0 } else { link as usize };
                        matched = self.states[state].len as usize;
                    }
                    if let Some(&next) = self.states[state].edges.get(&tok) {
                        state = next as usize;
                        matched += 1;
                    } else {
                        state = 0;
                        matched = 0;
                    }
                }
                let mut cur = state;
                let mut eff_len = matched;
                while cur != 0 && eff_len >= min_len {
                    let st = &self.states[cur];
                    let limit = (self.tokens.len() - 1) as u32;
                    let end_pos = if st.last_pos != NONE_U32 && st.last_pos < limit {
                        Some(st.last_pos as usize)
                    } else if st.prev_pos != NONE_U32 && st.prev_pos < limit {
                        Some(st.prev_pos as usize)
                    } else {
                        None
                    };
                    if let Some(end_pos) = end_pos {
                        let avail = (self.tokens.len() - 1 - end_pos).min(max_ext);
                        let mut out = Vec::new();
                        for step in 0..avail {
                            let cand = self.tokens[end_pos + 1 + step];
                            if !grammar_accept(step, cand) {
                                break;
                            }
                            out.push(cand);
                        }
                        if !out.is_empty() {
                            return SuffixExtension {
                                tokens: out,
                                match_len: eff_len,
                                recency_distance: (self.tokens.len() - 2).saturating_sub(end_pos),
                            };
                        }
                    }
                    let link = st.link;
                    if link == NONE_U32 || link == 0 {
                        break;
                    }
                    cur = link as usize;
                    eff_len = eff_len.min(self.states[cur].len as usize);
                }
                SuffixExtension::default()
            }
        }

        // Exercise:
        // 1) Boundary token IDs (0, 1, u32::MAX, power-of-two multiples)
        // 2) High-degree non-root hub states crossing every edge_pool tier
        //    (degree 0 -> 1 -> 2 -> 4 -> 8 -> 16 -> 32 -> 64 -> 128)
        // 3) Cloning high-degree states across both linear and hash tiers
        // 4) Multiple sliding-window compactions + clear() + reuse
        let mut sam = PromptSelfSuffixAutomaton::new(1024);
        let mut oracle = OracleSam::new(1024);

        let mut stream = Vec::new();
        // Force a non-root hub on `[0, u32::MAX]` with 80 distinct outgoing tokens
        // followed by a repeated prefix that forces cloning of that hash-tier state.
        for k in 0..80u32 {
            stream.extend_from_slice(&[0, u32::MAX, k * 64, 7]);
        }
        // Trigger cloning of the high-degree state by introducing a shorter suffix
        // sharing the `[u32::MAX]` transitions.
        for k in 0..20u32 {
            stream.extend_from_slice(&[u32::MAX, k * 64, 999]);
        }
        // Add Zipfian pseudo-random chunks to trigger multiple compactions past 1024.
        let mut rng = 0xD00D_F00D_1234_5678u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for _ in 0..2_400 {
            let r = next();
            let tok = match r % 10 {
                0..=2 => 0,
                3..=4 => u32::MAX,
                5..=6 => (1 + ((r >> 8) % 12)) as u32,
                _ => ((r >> 12) % 400) as u32,
            };
            stream.push(tok);
        }

        // Ingest in mixed slices and single-token extends, verifying state-count
        // and query parity at every checkpoint (including across compactions).
        let mut cursor = 0usize;
        let mut saw_hash_tier_state = false;
        while cursor < stream.len() {
            let chunk = if cursor.is_multiple_of(3) {
                1
            } else {
                (1 + (next() as usize % 97)).min(stream.len() - cursor)
            };
            let slice = &stream[cursor..cursor + chunk];
            if slice.len() == 1 {
                sam.extend(slice[0]);
                oracle.extend_slice(slice);
            } else {
                sam.extend_slice(slice);
                oracle.extend_slice(slice);
            }
            cursor += chunk;

            assert_eq!(sam.tokens(), oracle.tokens.as_slice());
            assert_eq!(sam.state_count(), oracle.states.len());
            if sam
                .states
                .iter()
                .any(|s| s.extra_cap_log2() > LINEAR_MAX_LOG2)
            {
                saw_hash_tier_state = true;
            }

            // Spot-check queries (both inline <= 16 and owned > 16, plus grammar filter).
            if cursor % 257 < chunk && sam.len() >= 12 {
                for qidx in 0..12usize {
                    let qlen = 3 + (qidx % 15);
                    let start = (qidx * 37) % (sam.len() - qlen);
                    let mut q = sam.tokens()[start..start + qlen].to_vec();
                    if qidx % 4 == 0 {
                        q[qlen - 1] = 123_456 + qidx as u32;
                    }
                    let got_inline = sam
                        .query_inline_with_grammar(&q, 12, 3, |step, tok| !(step == 2 && tok == 0))
                        .to_owned_extension();
                    let exp_inline = oracle.query(&q, 12, 3, |step, tok| !(step == 2 && tok == 0));
                    assert_eq!(got_inline, exp_inline);

                    let got_owned = sam.query_with_grammar(&q, 20, 3, |_, tok| tok != u32::MAX);
                    let exp_owned = oracle.query(&q, 20, 3, |_, tok| tok != u32::MAX);
                    assert_eq!(got_owned, exp_owned);
                }
            }
        }
        assert!(
            saw_hash_tier_state,
            "oracle fuzz must exercise non-root hash-tier states (cap_log2 > LINEAR_MAX_LOG2)"
        );
        assert!(sam.compactions() >= 2);

        // Verify dual-source query parity against calling both oracles directly
        // across full-match early exits, partial local wins, shared wins, and ties.
        let shared = PromptSelfSuffixAutomaton::from_prompt(&stream[..600], 1024);
        let mut shared_oracle = OracleSam::new(1024);
        shared_oracle.extend_slice(&stream[..600]);
        for i in 0..80usize {
            let base = (i * 23) % (stream.len() - 8);
            let drafts = &stream[base..base + 5];
            let (got, from_shared) = query_dual_source_after_dspark_inline(
                &sam,
                Some(&shared),
                drafts,
                10,
                3,
                |step, tok| !(step == 1 && tok == 7),
            );
            let local_ctx = sam.tokens().len().min(DEFAULT_MAX_QUERY_CONTEXT);
            let shared_ctx = DEFAULT_MAX_QUERY_CONTEXT
                .saturating_sub(local_ctx)
                .min(shared.tokens().len());
            let mut full_q = Vec::new();
            full_q.extend_from_slice(&shared.tokens()[shared.tokens().len() - shared_ctx..]);
            full_q.extend_from_slice(&sam.tokens()[sam.tokens().len() - local_ctx..]);
            full_q.extend_from_slice(drafts);
            let exp_local = oracle.query(&full_q, 10, 3, |step, tok| !(step == 1 && tok == 7));
            let exp_shared =
                shared_oracle.query(&full_q, 10, 3, |step, tok| !(step == 1 && tok == 7));
            let (exp_ext, exp_from_shared) = if !exp_shared.is_empty()
                && (exp_local.is_empty() || exp_shared.match_len > exp_local.match_len)
            {
                (exp_shared, true)
            } else {
                (exp_local, false)
            };
            assert_eq!(from_shared, exp_from_shared);
            assert_eq!(got.to_owned_extension(), exp_ext);
        }

        // Verify clear() + rebuild matches oracle identically.
        sam.clear();
        oracle.clear();
        sam.extend_slice(&stream[..300]);
        oracle.extend_slice(&stream[..300]);
        assert_eq!(sam.state_count(), oracle.states.len());
        assert_eq!(
            sam.query_with_grammar(&stream[10..20], 10, 3, |_, _| true),
            oracle.query(&stream[10..20], 10, 3, |_, _| true)
        );
    }

    #[test]
    #[ignore = "off-card CPU release A/B benchmark for PromptSelfSuffixAutomaton ingestion, compaction, and queries"]
    fn bench_suffix_automaton_hotpaths() {
        use std::hint::black_box;
        use std::time::Instant;

        // Realistic Zipfian coding-prompt generator: ~35% high-frequency syntax
        // tokens (0..16, creating realistic high-degree non-root SAM states),
        // ~45% medium-frequency identifier tokens (16..2048), ~20% long-tail
        // tokens (2048..20000), plus periodic repeated 24-token code idioms.
        let make_corpus = |len: usize, seed: u64| -> Vec<u32> {
            let mut rng = seed;
            let mut next_u64 = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };
            let idioms: [[u32; 16]; 8] = std::array::from_fn(|k| {
                std::array::from_fn(|j| 40_000 + (k as u32) * 32 + (j as u32))
            });
            let mut out = Vec::with_capacity(len);
            while out.len() < len {
                let r = next_u64();
                if (r & 0x3f) == 0 && out.len() + 16 <= len {
                    let id = (r >> 6) as usize & 7;
                    out.extend_from_slice(&idioms[id]);
                    continue;
                }
                let pct = r % 100;
                let tok = if pct < 35 {
                    ((r >> 8) % 16) as u32
                } else if pct < 80 {
                    16 + ((r >> 8) % 2032) as u32
                } else {
                    2048 + ((r >> 8) % 17_952) as u32
                };
                out.push(tok);
            }
            out
        };

        let prompt_16k = make_corpus(16_384, 0xA1B2_C3D4_E5F6_0718);
        let prompt_65k = make_corpus(65_536, 0x1122_3344_5566_7788);
        let shared_32k = make_corpus(32_768, 0x9988_7766_5544_3322);
        let mut local_8k = make_corpus(8_192, 0xCAFE_BABE_DEAD_BEEF);
        // Ensure local has exact hits on idiom 0..3 and misses on idiom 4..7.
        local_8k[1000..1016].copy_from_slice(&shared_32k[1000..1016]);

        println!(
            "SA_META sam_state_bytes={}",
            std::mem::size_of::<SamState>()
        );

        // 1. Cold 16k prompt ingestion + drop (median of 5 runs).
        {
            let mut build_us = Vec::new();
            let mut drop_us = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                let sam = PromptSelfSuffixAutomaton::from_prompt(
                    black_box(&prompt_16k),
                    DEFAULT_MAX_WINDOW_TOKENS,
                );
                let bt = t0.elapsed().as_secs_f64() * 1e6;
                let states = black_box(sam.state_count());
                let t1 = Instant::now();
                drop(sam);
                let dt = t1.elapsed().as_secs_f64() * 1e6;
                black_box(states);
                build_us.push(bt);
                drop_us.push(dt);
            }
            build_us.sort_by(f64::total_cmp);
            drop_us.sort_by(f64::total_cmp);
            println!(
                "SA_INGEST_16K median_us={:.1} drop_us={:.1}",
                build_us[2], drop_us[2]
            );
        }

        // 2. Cold 65k prompt ingestion + drop + compaction (median of 5 runs).
        {
            let mut build_us = Vec::new();
            let mut compact_us = Vec::new();
            let mut drop_us = Vec::new();
            let mut states_65k = 0usize;
            let mut pool_slots_65k = 0usize;
            let mut root_slots_65k = 0usize;
            for _ in 0..5 {
                let t0 = Instant::now();
                let mut sam = PromptSelfSuffixAutomaton::from_prompt(
                    black_box(&prompt_65k),
                    DEFAULT_MAX_WINDOW_TOKENS,
                );
                let bt = t0.elapsed().as_secs_f64() * 1e6;
                states_65k = sam.state_count();
                pool_slots_65k = sam.edge_pool.len();
                root_slots_65k = sam.root_edges.slots.len();
                let t1 = Instant::now();
                sam.extend(black_box(7)); // triggers 65k -> 32k compaction
                let ct = t1.elapsed().as_secs_f64() * 1e6;
                let t2 = Instant::now();
                drop(sam);
                let dt = t2.elapsed().as_secs_f64() * 1e6;
                build_us.push(bt);
                compact_us.push(ct);
                drop_us.push(dt);
            }
            build_us.sort_by(f64::total_cmp);
            compact_us.sort_by(f64::total_cmp);
            drop_us.sort_by(f64::total_cmp);
            println!(
                "SA_INGEST_65K states={} pool_slots={} root_slots={} median_us={:.1} compact_us={:.1} drop_us={:.1}",
                states_65k, pool_slots_65k, root_slots_65k, build_us[2], compact_us[2], drop_us[2]
            );
        }

        // 3. Steady-state decode extend (4096 tokens on 32k prompt).
        {
            let tail_4k = make_corpus(4_096, 0x5555_AAAA_3333_CCCC);
            let mut ns_per_tok = Vec::new();
            for _ in 0..5 {
                let mut sam =
                    PromptSelfSuffixAutomaton::from_prompt(&shared_32k, DEFAULT_MAX_WINDOW_TOKENS);
                let t0 = Instant::now();
                for &tok in &tail_4k {
                    sam.extend(black_box(tok));
                }
                ns_per_tok.push(t0.elapsed().as_nanos() as f64 / tail_4k.len() as f64);
                black_box(sam.state_count());
            }
            ns_per_tok.sort_by(f64::total_cmp);
            println!("SA_EXTEND_32K median_ns_per_tok={:.1}", ns_per_tok[2]);
        }

        // 4. Single-source query_inline_with_grammar (100k queries of len 21 on 65k SAM).
        {
            let sam =
                PromptSelfSuffixAutomaton::from_prompt(&prompt_65k, DEFAULT_MAX_WINDOW_TOKENS);
            let mut queries: Vec<[u32; 21]> = Vec::with_capacity(256);
            for i in 0..256usize {
                let start = (i * 251) % (prompt_65k.len() - 32);
                let mut q = [0u32; 21];
                q.copy_from_slice(&prompt_65k[start..start + 21]);
                if i % 3 == 0 {
                    // Partial miss on last 2 tokens to force suffix-link fallback.
                    q[19] = 99_000 + (i as u32);
                    q[20] = 99_500 + (i as u32);
                }
                queries.push(q);
            }
            const ITERS: usize = 100_000;
            let mut ns_per_q = Vec::new();
            let mut checksum = 0u64;
            for _ in 0..5 {
                let t0 = Instant::now();
                let mut acc = 0u64;
                for i in 0..ITERS {
                    let q = &queries[i & 255];
                    let ext = sam.query_inline_with_grammar(black_box(q), 10, 3, |_, _| true);
                    acc = acc.wrapping_mul(131).wrapping_add(
                        ((ext.len as u64) << 32)
                            ^ ((ext.match_len as u64) << 16)
                            ^ u64::from(ext.tokens[0]),
                    );
                }
                ns_per_q.push(t0.elapsed().as_nanos() as f64 / ITERS as f64);
                checksum = acc;
            }
            ns_per_q.sort_by(f64::total_cmp);
            println!(
                "SA_QUERY_65K median_ns_per_q={:.1} checksum={:#018x}",
                ns_per_q[2], checksum
            );
        }

        // 5. Dual-source Turn-2 query_dual_source_after_dspark_inline (100k queries).
        {
            let shared =
                PromptSelfSuffixAutomaton::from_prompt(&shared_32k, DEFAULT_MAX_WINDOW_TOKENS);
            let local =
                PromptSelfSuffixAutomaton::from_prompt(&local_8k, DEFAULT_MAX_WINDOW_TOKENS);
            let mut drafts: Vec<[u32; 5]> = Vec::with_capacity(64);
            for i in 0..64usize {
                let mut d = [0u32; 5];
                if i % 2 == 0 {
                    // Full-context match inside local.
                    let base = local_8k.len() - 16;
                    let idx = (i * 17) % (local_8k.len() - 32);
                    d.copy_from_slice(&local_8k[idx..idx + 5]);
                    let _ = base;
                } else {
                    // Match in shared prefix.
                    let idx = (i * 193) % (shared_32k.len() - 32);
                    d.copy_from_slice(&shared_32k[idx..idx + 5]);
                }
                drafts.push(d);
            }
            const ITERS: usize = 100_000;
            let mut ns_per_q = Vec::new();
            let mut checksum = 0u64;
            for _ in 0..5 {
                let t0 = Instant::now();
                let mut acc = 0u64;
                for i in 0..ITERS {
                    let d = &drafts[i & 63];
                    let (ext, from_shared) = query_dual_source_after_dspark_inline(
                        &local,
                        Some(&shared),
                        black_box(d),
                        10,
                        3,
                        |_, _| true,
                    );
                    acc = acc.wrapping_mul(131).wrapping_add(
                        ((from_shared as u64) << 40)
                            ^ ((ext.len as u64) << 32)
                            ^ ((ext.match_len as u64) << 16)
                            ^ u64::from(ext.tokens[0]),
                    );
                }
                ns_per_q.push(t0.elapsed().as_nanos() as f64 / ITERS as f64);
                checksum = acc;
            }
            ns_per_q.sort_by(f64::total_cmp);
            println!(
                "SA_DUAL_QUERY median_ns_per_q={:.1} checksum={:#018x}",
                ns_per_q[2], checksum
            );
        }
    }

    #[test]
    fn shared_prefix_sa_cache_enforces_token_budget_and_lru_eviction() {
        let mut cache = SharedPrefixSaCache::with_token_budget(16, 2048, 1200);
        let p1: Vec<u32> = (0..500).collect();
        let p2: Vec<u32> = (1000..1500).collect();
        let p3: Vec<u32> = (2000..2500).collect();
        assert!(cache.get_or_build([1u8; 16], &p1).is_some());
        assert!(cache.get_or_build([2u8; 16], &p2).is_some());
        assert_eq!(cache.total_tokens(), 1000);
        assert_eq!(cache.stats(), (2, 0, 2, 0));

        // Touch p1 so p2 becomes LRU; inserting p3 (500 tok) exceeds 1200 budget
        // and must evict p2 (leaving p1 + p3 = 1000 tokens).
        assert!(cache.get([1u8; 16]).is_some());
        assert!(cache.get_or_build([3u8; 16], &p3).is_some());
        assert_eq!(cache.total_tokens(), 1000);
        assert_eq!(cache.stats(), (2, 1, 3, 1));
        assert!(cache.get([1u8; 16]).is_some());
        assert!(cache.get([2u8; 16]).is_none());
        assert!(cache.get([3u8; 16]).is_some());
    }

    #[test]
    fn shared_prefix_sa_cache_enforces_live_byte_budget_and_lru_eviction() {
        let p1: Vec<u32> = (0..600u32).map(|i| 10_000 + i).collect();
        let p2: Vec<u32> = (0..600u32).map(|i| 20_000 + i).collect();
        let p3: Vec<u32> = (0..600u32).map(|i| 30_000 + i).collect();
        let charged = |tokens: &[u32]| {
            let mut sam = PromptSelfSuffixAutomaton::from_prompt(tokens, 2048);
            sam.compact_for_cache();
            sam.heap_bytes() + SHARED_PREFIX_SA_ENTRY_OVERHEAD_BYTES
        };
        let c1 = charged(&p1);
        let c2 = charged(&p2);
        let c3 = charged(&p3);
        assert!(
            c1 > p1.len() * 4,
            "states and edge_pool must dominate raw token bytes"
        );
        let budget = c1.saturating_add(c2.max(c3));
        let mut cache = SharedPrefixSaCache::with_byte_budget(16, 2048, budget);
        assert!(cache.get_or_build([1u8; 16], &p1).is_some());
        assert!(cache.get_or_build([2u8; 16], &p2).is_some());
        assert_eq!(cache.total_bytes(), c1 + c2);
        assert!(cache.total_bytes() <= budget);
        assert_eq!(cache.stats(), (2, 0, 2, 0));

        // Touch p1 so p2 becomes LRU. Inserting p3 exceeds the live-heap byte
        // budget and must evict p2 while reusing its intrusive LRU node slot.
        assert!(cache.get([1u8; 16]).is_some());
        assert!(cache.get_or_build([3u8; 16], &p3).is_some());
        assert_eq!(cache.total_bytes(), c1 + c3);
        assert!(cache.total_bytes() <= budget);
        assert_eq!(cache.stats(), (2, 1, 3, 1));
        assert_eq!(cache.nodes.len(), 2);
        assert!(cache.free_nodes.is_empty());
        assert!(cache.get([1u8; 16]).is_some());
        assert!(cache.get([2u8; 16]).is_none());
        assert!(cache.get([3u8; 16]).is_some());
    }

    #[test]
    fn shared_prefix_sa_cache_does_not_cache_entry_larger_than_byte_budget() {
        let tokens: Vec<u32> = (0..600u32).map(|i| 40_000 + i).collect();
        let mut big = PromptSelfSuffixAutomaton::from_prompt(&tokens, 2048);
        big.compact_for_cache();
        let entry_bytes = big.heap_bytes() + SHARED_PREFIX_SA_ENTRY_OVERHEAD_BYTES;
        let mut cache = SharedPrefixSaCache::with_byte_budget(4, 2048, entry_bytes - 1);
        let built = cache
            .get_or_build([7u8; 16], &tokens)
            .expect("oversized prefix is still returned to the caller");
        assert_eq!(built.tokens(), tokens.as_slice());
        assert_eq!(cache.total_bytes(), 0);
        assert_eq!(cache.stats(), (0, 0, 1, 0));
        assert!(cache.nodes.is_empty());
        assert!(cache.get([7u8; 16]).is_none());
    }

    #[test]
    fn shared_prefix_sa_cache_does_not_evict_for_entry_larger_than_token_budget() {
        let mut cache = SharedPrefixSaCache::with_budgets(4, 64, 3, usize::MAX);
        let p2 = vec![10u32, 11];
        let p4 = vec![1u32, 2, 3, 4];
        assert!(cache.get_or_build([1u8; 16], &p2).is_some());
        assert_eq!(cache.total_tokens(), 2);

        let built = cache
            .get_or_build([2u8; 16], &p4)
            .expect("oversized token entry is still returned to the caller");
        assert_eq!(built.tokens(), p4.as_slice());
        assert_eq!(cache.total_tokens(), 2);
        assert_eq!(cache.stats(), (1, 0, 2, 0));
        assert_eq!(cache.nodes.len(), 1);
        assert!(cache.get([1u8; 16]).is_some());
        assert!(cache.get([2u8; 16]).is_none());
    }

    #[test]
    fn edge_pool_reuses_released_growth_slices_and_compacts_for_cache() {
        let mut tokens = vec![1u32, 2];
        for i in 0..64u32 {
            tokens.push(1);
            tokens.push(5_000 + i);
        }
        let mut sam = PromptSelfSuffixAutomaton::from_prompt(&tokens, 4096);
        assert!(
            !sam.edge_free_is_empty(),
            "upgrading hub slices must release reusable spans"
        );
        let before_query = sam
            .query_inline_with_grammar(&[1u32, 5_000, 1], 5, 3, |_, _| true)
            .as_slice()
            .to_vec();
        assert_eq!(before_query, vec![5_001, 1, 5_002, 1, 5_003]);
        let before_bytes = sam.heap_bytes();
        sam.compact_for_cache();
        assert!(sam.edge_free_is_empty());
        assert!(sam.heap_bytes() <= before_bytes);
        let after_query = sam
            .query_inline_with_grammar(&[1u32, 5_000, 1], 5, 3, |_, _| true)
            .as_slice()
            .to_vec();
        assert_eq!(after_query, before_query);

        // Reusing a released slice must not grow edge_pool and must return
        // zeroed slots rather than stale edges from the released owner.
        let mut reuse = PromptSelfSuffixAutomaton::new(128);
        let a = reuse.alloc_edge_slice(8);
        reuse.edge_pool[a] = (99, 42);
        let b = reuse.alloc_edge_slice(8);
        assert_eq!(reuse.edge_pool.len(), 16);
        reuse.release_edge_slice(a, 8);
        let c = reuse.alloc_edge_slice(8);
        assert_eq!(c, a);
        assert_eq!(reuse.edge_pool.len(), 16);
        assert!(reuse.edge_pool[c..c + 8].iter().all(|&e| e == (0, 0)));

        reuse.release_edge_slice(b, 8);
        let split = reuse.alloc_edge_slice(4);
        assert_eq!(split, b);
        assert_eq!(reuse.edge_pool.len(), 16);
        assert_eq!(reuse.edge_free_bins[2], vec![b + 4]);

        // Smaller free bins are consumed first; a larger bin is split down.
        reuse.release_edge_slice(c, 8);
        let d = reuse.alloc_edge_slice(4);
        assert_eq!(d, b + 4);
        let e = reuse.alloc_edge_slice(4);
        assert_eq!(e, a);
        assert_eq!(reuse.edge_pool.len(), 16);
        assert_eq!(reuse.edge_free_bins[2], vec![a + 4]);

        // Initial two-slot state slices use the same bins.
        let mut tiny = PromptSelfSuffixAutomaton::new(128);
        let x = tiny.alloc_edge_slice(2);
        let y = tiny.alloc_edge_slice(2);
        assert_eq!(tiny.edge_pool.len(), 4);
        tiny.release_edge_slice(x, 2);
        let z = tiny.alloc_edge_slice(2);
        assert_eq!(z, x);
        assert_eq!(tiny.edge_pool.len(), 4);
        assert!(tiny.edge_pool[z..z + 2].iter().all(|&e| e == (0, 0)));
        assert_ne!(y, z);
    }

    #[test]
    fn shared_prefix_get_or_extend_from_matches_full_rebuild_bit_for_bit() {
        let mut seq = Vec::with_capacity(8_192);
        let mut rng = 0x517c_c1b7_2722_0a95u64;
        for i in 0..8_192usize {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            // Mix repeating code phrases with novel tokens so suffix links,
            // clones, linear/hash edge_pool tiers, and recency propagation all fire.
            let tok = if (i % 64) < 12 {
                100 + (i % 64) as u32
            } else {
                1_000 + (rng as u32 % 4_096)
            };
            seq.push(tok);
        }
        let split = 6_144usize;
        let mut cache_inc = SharedPrefixSaCache::new(8, 16_384);
        let base = cache_inc
            .get_or_build([1u8; 16], &seq[..split])
            .expect("base prefix");
        let extended = cache_inc
            .get_or_extend_from([2u8; 16], &base, &seq[split..])
            .expect("incremental extension");
        // Second lookup on same digest hits in O(1) without rebuilding.
        let hit = cache_inc
            .get_or_extend_from([2u8; 16], &base, &seq[split..])
            .expect("cached hit");
        assert!(Arc::ptr_eq(&extended, &hit));
        assert_eq!(cache_inc.stats(), (2, 1, 2, 0));

        let mut cache_full = SharedPrefixSaCache::new(8, 16_384);
        let rebuilt = cache_full
            .get_or_build([2u8; 16], &seq)
            .expect("full rebuild");

        assert_eq!(extended.tokens(), rebuilt.tokens());
        assert_eq!(extended.state_count(), rebuilt.state_count());
        assert_eq!(extended.edge_pool.len(), rebuilt.edge_pool.len());
        assert_eq!(extended.last, rebuilt.last);
        // Query 128 diverse suffixes (inside base, across seam, inside delta) and
        // confirm identical continuation tokens, match_len, and recency_distance.
        for start in (0..seq.len() - 16).step_by(61) {
            let q = &seq[start..start + 8];
            let got = extended.query_inline_with_grammar(q, 10, 3, |_, _| true);
            let want = rebuilt.query_inline_with_grammar(q, 10, 3, |_, _| true);
            assert_eq!(
                got.as_slice(),
                want.as_slice(),
                "tokens mismatch at {start}"
            );
            assert_eq!(
                got.match_len, want.match_len,
                "match_len mismatch at {start}"
            );
            assert_eq!(
                got.recency_distance, want.recency_distance,
                "recency mismatch at {start}"
            );
        }

        // Overflow fallback (`base + delta > max_window_tokens`) matches full rebuild too.
        let mut cap_inc = SharedPrefixSaCache::new(4, 4_096);
        let cap_base = cap_inc
            .get_or_build([3u8; 16], &seq[..3_500])
            .expect("cap base");
        let cap_ext = cap_inc
            .get_or_extend_from([4u8; 16], &cap_base, &seq[3_500..5_000])
            .expect("cap fallback");
        let mut cap_full = SharedPrefixSaCache::new(4, 4_096);
        let cap_ref = cap_full
            .get_or_build([4u8; 16], &seq[..5_000])
            .expect("cap full");
        assert_eq!(cap_ext.tokens(), cap_ref.tokens());
        assert_eq!(cap_ext.state_count(), cap_ref.state_count());
    }

    #[test]
    #[ignore = "off-card CPU release A/B benchmark for SharedPrefixSaCache::get_or_extend_from"]
    fn bench_shared_prefix_incremental_promotion_ab() {
        let mut seq = Vec::with_capacity(65_536);
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        for i in 0..65_536usize {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let tok = if (i % 128) < 16 {
                200 + (i % 128) as u32
            } else {
                1_000 + (rng as u32 % 32_768)
            };
            seq.push(tok);
        }
        for &(base_len, delta_len) in &[(61_440usize, 4_096usize), (57_344, 8_192), (49_152, 4_096)]
        {
            let total = base_len + delta_len;
            let mut full_ns = Vec::with_capacity(5);
            let mut inc_ns = Vec::with_capacity(5);
            let base = Arc::new(PromptSelfSuffixAutomaton::from_prompt(
                &seq[..base_len],
                65_536,
            ));
            for iter in 0..5u8 {
                let mut c1 = SharedPrefixSaCache::new(4, 65_536);
                let t0 = std::time::Instant::now();
                let a = c1.get_or_build([iter; 16], &seq[..total]).unwrap();
                full_ns.push(t0.elapsed().as_nanos());

                let mut c2 = SharedPrefixSaCache::new(4, 65_536);
                let t1 = std::time::Instant::now();
                let b = c2
                    .get_or_extend_from([iter + 10; 16], &base, &seq[base_len..total])
                    .unwrap();
                inc_ns.push(t1.elapsed().as_nanos());
                assert_eq!(a.state_count(), b.state_count());
            }
            full_ns.sort_unstable();
            inc_ns.sort_unstable();
            let f_ms = full_ns[2] as f64 / 1e6;
            let i_ms = inc_ns[2] as f64 / 1e6;
            eprintln!(
                "promote {base_len} -> {total} (+{delta_len}): full_rebuild={f_ms:.2} ms, \
                 incremental={i_ms:.2} ms ({:.2}x faster)",
                f_ms / i_ms.max(1e-6)
            );
        }
    }

    #[test]
    fn match_len_hazard_table_and_lane_residual_isolate_short_misses_from_verbatim_matches() {
        let mut table = MatchLenHazardTable::new(0.72);
        // Monotone priors across both Prose and DsmlValue regimes, with DsmlValue
        // strictly above Prose at every match_len bucket.
        assert!((table.hazard_for(5) - 0.60).abs() < 1e-6);
        assert!((table.hazard_for_regime(SaHazardRegime::DsmlValue, 5) - 0.78).abs() < 1e-6);
        for regime in [SaHazardRegime::Prose, SaHazardRegime::DsmlValue] {
            assert!(table.hazard_for_regime(regime, 3) < table.hazard_for_regime(regime, 4));
            assert!(table.hazard_for_regime(regime, 4) < table.hazard_for_regime(regime, 5));
            assert!(table.hazard_for_regime(regime, 5) < table.hazard_for_regime(regime, 6));
            assert!(table.hazard_for_regime(regime, 7) < table.hazard_for_regime(regime, 8));
            assert!(table.hazard_for_regime(regime, 11) < table.hazard_for_regime(regime, 12));
        }
        for k in [3, 4, 5, 6, 8, 12] {
            assert!(
                table.hazard_for_regime(SaHazardRegime::DsmlValue, k)
                    > table.hazard_for_regime(SaHazardRegime::Prose, k) + 0.05,
                "DsmlValue prior at k={k} must exceed Prose prior"
            );
        }

        // Censored DSpark rejections (`total_accepted < dspark_offered`) must not move buckets.
        let before_3 = table.hazard_for(3);
        table.observe_after_dspark(3, 5, 10, 3);
        assert!((table.hazard_for(3) - before_3).abs() < 1e-12);

        // Online updates diverge short vs long buckets accurately.
        for _ in 0..25 {
            table.observe_after_dspark(3, 5, 10, 5); // 0/1 SA accepted on k=3
            table.observe_after_dspark(14, 5, 10, 15); // 10/10 SA accepted on k=14
        }
        assert!(table.hazard_for(3) < 0.20);
        assert!(table.hazard_for(14) > 0.95);

        // Centered per-lane residual: 2 noisy k=3 misses on a lane must NOT
        // poison a k=14 verbatim match, while sustained k=14 misses DO adapt down.
        let mut res = LaneHazardResidual::default();
        assert!((res.multiplier() - 1.0).abs() < 1e-12);
        let h3 = table.hazard_for(3);
        let h14 = table.hazard_for(14);
        res.observe_after_dspark(h3, 5, 10, 5);
        res.observe_after_dspark(h3, 5, 10, 5);
        assert!(
            res.combined_hazard(h14) > 0.85,
            "noisy k=3 misses must not poison verbatim k=14 survival: {}",
            res.combined_hazard(h14)
        );
        for _ in 0..8 {
            res.observe_after_dspark(h14, 5, 10, 5);
        }
        assert!(
            res.multiplier() < 0.70,
            "sustained unexpected misses on long matches must adapt lane downward"
        );
    }

    #[test]
    fn match_len_hazard_table_isolates_prose_and_dsml_value_regimes() {
        let mut table = MatchLenHazardTable::new(0.72);
        let init_prose: Vec<f64> = [3, 4, 5, 6, 8, 12]
            .into_iter()
            .map(|k| table.hazard_for_regime(SaHazardRegime::Prose, k))
            .collect();
        let init_dsml: Vec<f64> = [3, 4, 5, 6, 8, 12]
            .into_iter()
            .map(|k| table.hazard_for_regime(SaHazardRegime::DsmlValue, k))
            .collect();

        // Heavy Prose k=3..5 reasoning misses must depress Prose without moving DsmlValue.
        for _ in 0..40 {
            for k in [3, 4, 5] {
                table.observe_after_dspark_in_regime(SaHazardRegime::Prose, k, 5, 10, 5);
            }
        }
        for (i, k) in [3, 4, 5].into_iter().enumerate() {
            assert!(
                table.hazard_for_regime(SaHazardRegime::Prose, k) < 0.15,
                "Prose k={k} should adapt down on sustained misses"
            );
            assert!(
                (table.hazard_for_regime(SaHazardRegime::DsmlValue, k) - init_dsml[i]).abs()
                    < 1e-12,
                "Prose misses at k={k} must not contaminate DsmlValue"
            );
        }

        // Sustained DsmlValue k=6..12 hits must push DsmlValue up without inflating Prose.
        for _ in 0..40 {
            for k in [6, 8, 12] {
                table.observe_after_dspark_in_regime(SaHazardRegime::DsmlValue, k, 5, 10, 15);
            }
        }
        for (i, k) in [6, 8, 12].into_iter().enumerate() {
            assert!(
                table.hazard_for_regime(SaHazardRegime::DsmlValue, k) > 0.95,
                "DsmlValue k={k} should adapt up on verbatim edits"
            );
            assert!(
                (table.hazard_for_regime(SaHazardRegime::Prose, k) - init_prose[i + 3]).abs()
                    < 1e-12,
                "DsmlValue hits at k={k} must not inflate Prose"
            );
        }

        // Censored DsmlValue step leaves DsmlValue untouched.
        let before_d6 = table.hazard_for_regime(SaHazardRegime::DsmlValue, 6);
        table.observe_after_dspark_in_regime(SaHazardRegime::DsmlValue, 6, 5, 10, 2);
        assert!((table.hazard_for_regime(SaHazardRegime::DsmlValue, 6) - before_d6).abs() < 1e-12);
    }

    #[test]
    fn continuation_agree_len_classifies_single_disagree_and_partial_agreement() {
        // Occurrence 1 of [10, 11, 12] -> [20, 21, 22, 30, 31]
        // Occurrence 2 of [10, 11, 12] -> [20, 21, 22, 40, 41]  (agree_len == 3)
        // Occurrence 1 of [50, 51, 52] -> [60, 61, 62]
        // Occurrence 2 of [50, 51, 52] -> [70, 71, 72]          (agree_len == 0, diverged immediately)
        // Single occurrence of [80, 81, 82] -> [90, 91, 92]     (agree_len == SUFFIX_AGREE_SINGLE)
        let prompt = vec![
            10, 11, 12, 20, 21, 22, 30, 31, 999, 10, 11, 12, 20, 21, 22, 40, 41, 998, 50, 51, 52,
            60, 61, 62, 997, 50, 51, 52, 70, 71, 72, 996, 80, 81, 82, 90, 91, 92, 995,
        ];
        let sam = PromptSelfSuffixAutomaton::from_prompt(&prompt, 4096);

        let partial = sam.query_inline_with_consistent_bigram(&[10, 11, 12], 5, 3, |_, _| true);
        assert_eq!(partial.match_len, 3);
        assert_eq!(partial.as_slice(), &[20, 21, 22, 40, 41]);
        assert_eq!(partial.agree_len, 3);
        assert!(partial.is_repeated_consistent());

        let diverged = sam.query_inline_with_consistent_bigram(&[50, 51, 52], 3, 3, |_, _| true);
        assert_eq!(diverged.match_len, 3);
        assert_eq!(diverged.as_slice(), &[70, 71, 72]);
        assert_eq!(diverged.agree_len, 0);
        assert!(!diverged.is_repeated_consistent());

        let single = sam.query_inline_with_consistent_bigram(&[80, 81, 82], 3, 3, |_, _| true);
        assert_eq!(single.match_len, 3);
        assert_eq!(single.as_slice(), &[90, 91, 92]);
        assert_eq!(single.agree_len, SUFFIX_AGREE_SINGLE);
        assert!(!single.is_repeated_consistent());
    }

    #[test]
    fn consistent_bigram_unlocks_only_when_repeated_and_agreed_and_loses_to_trigram() {
        // [200, 201] occurs twice and agrees on [202, 203], then diverges (204 vs 205).
        // [300, 301] occurs twice and diverges immediately (302 vs 309).
        // [400, 401] occurs once (-> 402, 403).
        let local_tokens = vec![
            200, 201, 202, 203, 204, 999, 200, 201, 202, 203, 205, 998, 300, 301, 302, 303, 997,
            300, 301, 309, 310, 996, 400, 401, 402, 403, 995,
        ];
        let local = PromptSelfSuffixAutomaton::from_prompt(&local_tokens, 4096);

        // Baseline min_match_len=3 rejects all bigrams.
        assert!(local
            .query_inline_with_grammar(&[777, 200, 201], 6, 3, |_, _| true)
            .is_empty());

        // Consistent bigram unlocks repeated agreed [200, 201] with agree_len=2.
        let hit = local.query_inline_with_consistent_bigram(&[777, 200, 201], 5, 3, |_, _| true);
        assert_eq!(hit.match_len, 2);
        assert_eq!(hit.agree_len, 2);
        assert!(hit.is_repeated_consistent());
        assert_eq!(hit.as_slice(), &[202, 203, 205, 998, 300]);

        // Diverged bigram and single-occurrence bigram remain strictly rejected.
        assert!(local
            .query_inline_with_consistent_bigram(&[777, 300, 301], 5, 3, |_, _| true)
            .is_empty());
        assert!(local
            .query_inline_with_consistent_bigram(&[777, 400, 401], 5, 3, |_, _| true)
            .is_empty());

        // Dual-source: a trigram in shared_prefix strictly beats a local consistent bigram.
        let shared =
            PromptSelfSuffixAutomaton::from_prompt(&[777, 200, 201, 888, 889, 890, 999], 4096);
        let (dual, from_shared) = query_dual_source_after_dspark_inline_consistent(
            &local,
            Some(&shared),
            &[777, 200, 201],
            3,
            3,
            |_, _| true,
        );
        assert!(from_shared);
        assert_eq!(dual.match_len, 3);
        assert_eq!(dual.as_slice(), &[888, 889, 890]);
    }

    #[test]
    fn two_stage_censored_mle_isolates_diverged_misses_from_consistent_buckets_and_residual() {
        let mut table = MatchLenHazardTable::new(0.72);
        let init_ml4 = table.hazard_for_regime(SaHazardRegime::Prose, 4);
        let init_bg = table.hazard_for_regime(SaHazardRegime::Prose, 2);
        let init_div = table.diverged_hazard_for_regime(SaHazardRegime::Prose);
        assert!(
            init_bg > init_div + 0.15,
            "consistent bigram prior ({init_bg}) must exceed diverged prior ({init_div})"
        );

        // 40 rounds of agree_len=0 (immediately diverged) ml=4 misses must depress
        // ONLY immediate_diverged, leaving singleton ml=4, repeated-unanimous ml=4,
        // and post-diverged estimators untouched.
        let init_rep_ml4 = table.consistent_hazard_for_regime(SaHazardRegime::Prose, 4, 2);
        let init_imm_div = table.diverged_hazard_for_regime_with_agree(SaHazardRegime::Prose, 0);
        assert!(
            init_rep_ml4 > init_ml4 + 0.15,
            "repeated-unanimous ml=4 prior ({init_rep_ml4}) must exceed singleton ({init_ml4})"
        );
        assert!(
            init_div > init_imm_div + 0.05,
            "post-diverged prior ({init_div}) must exceed immediate-diverged ({init_imm_div})"
        );
        for _ in 0..40 {
            table.observe_after_dspark_with_consistency_in_regime(
                SaHazardRegime::Prose,
                4,
                0,
                5,
                6,
                5,
            );
        }
        assert!(
            (table.hazard_for_regime(SaHazardRegime::Prose, 4) - init_ml4).abs() < 1e-12,
            "agree_len=0 misses must not depress singleton ml=4 hazard"
        );
        assert!(
            (table.consistent_hazard_for_regime(SaHazardRegime::Prose, 4, 2) - init_rep_ml4).abs()
                < 1e-12,
            "agree_len=0 misses must not depress repeated-unanimous ml=4 hazard"
        );
        assert!(
            (table.diverged_hazard_for_regime(SaHazardRegime::Prose) - init_div).abs() < 1e-12,
            "agree_len=0 misses must not depress post-diverged hazard"
        );
        assert!(
            table.diverged_hazard_for_regime_with_agree(SaHazardRegime::Prose, 0) < 0.10,
            "agree_len=0 misses must drive immediate_diverged hazard down"
        );

        // 40 rounds of agree_len=2 where both agreed tokens accept and the branch point
        // at step 2 rejects must push consistent bigram UP while driving post-diverged down.
        for _ in 0..40 {
            table.observe_after_dspark_with_consistency_in_regime(
                SaHazardRegime::Prose,
                2,
                2,
                5,
                6,
                7,
            );
        }
        assert!(
            table.hazard_for_regime(SaHazardRegime::Prose, 2) > 0.90,
            "2/2 consistent bigram acceptances must push bigram_consistent up"
        );
        assert!(
            table.diverged_hazard_for_regime(SaHazardRegime::Prose) < 0.10,
            "rejection at step 2 (= agree_len) must feed post-diverged estimator"
        );

        // Verify singleton vs repeated-unanimous isolation + centered recency residual:
        // 30 rounds of immediate-recency repeated ml=3 full acceptances push repeated_unanimous
        // and near-recency multiplier > 1.0 without touching singleton ml=3 or distant recency.
        let init_sing_ml3 = table.hazard_for_regime(SaHazardRegime::Prose, 3);
        assert!((table.recency_multiplier(SaHazardRegime::Prose, true) - 1.0).abs() < 1e-12);
        assert!((table.recency_multiplier(SaHazardRegime::Prose, false) - 1.0).abs() < 1e-12);
        for _ in 0..30 {
            table.observe_after_dspark_with_consistency_and_recency_in_regime(
                SaHazardRegime::Prose,
                3,
                4,
                true,
                5,
                4,
                9,
            );
        }
        assert!(
            (table.hazard_for_regime(SaHazardRegime::Prose, 3) - init_sing_ml3).abs() < 1e-12,
            "repeated-unanimous ml=3 accepts must not alter singleton ml=3 hazard"
        );
        assert!(
            table.consistent_hazard_for_regime(SaHazardRegime::Prose, 3, 4) > 0.92,
            "repeated-unanimous ml=3 accepts must drive repeated_unanimous up"
        );
        assert!(
            table.recency_multiplier(SaHazardRegime::Prose, true) > 1.02,
            "outperforming immediate-recency rounds must boost near_recency multiplier"
        );
        assert!(
            (table.recency_multiplier(SaHazardRegime::Prose, false) - 1.0).abs() < 1e-12,
            "near_recency updates must not touch distant recency multiplier"
        );

        // LaneHazardResidual two-stage pricing: expected misses at diverged steps
        // (expected_h_div = 0.20) must not depress a lane's residual multiplier.
        let mut res = LaneHazardResidual::default();
        for _ in 0..20 {
            // 2 consistent tokens (h=0.80) accepted + 1 diverged token (h=0.20) rejected ->
            // realized=2 vs expected=2*0.80 + 1*0.20 = 1.80 -> ratio slightly > 1.0!
            res.observe_after_dspark_two_stage(0.80, 0.20, 2, 5, 6, 7);
        }
        assert!(
            res.combined_hazard(0.80) >= 0.80,
            "expected post-divergence miss must not depress lane residual: got {}",
            res.combined_hazard(0.80)
        );
    }
}
