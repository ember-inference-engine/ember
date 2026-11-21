//! Session-resident prefix index: a hash chain over fixed token blocks.
//!
//! This is the CPU-testable core of the resident-session cache. It owns no
//! KV pages and no device state; it answers one question: *which parked
//! session continues this prompt, and how many of its tokens may be reused?*
//! The serving path owns the pages, state rows and snapshot rows; this module
//! owns the match rule and its accounting.
//!
//! # The key
//!
//! A prompt is cut into blocks of `block_tokens` ids (128 on the ticket's
//! package, but supplied by the caller because the package declares its page
//! width). For each full block the chain stores
//!
//! ```text
//! h_0 = H(tag || domain || 0 || zeros || block_0)
//! h_i = H(tag || domain || i || h_{i-1} || block_i)
//! ```
//!
//! `domain` is the digest of everything except the token ids that changes the
//! KV bytes: package content, weights, tokenizer, namespace, context/page
//! geometry, adapter stack, render identity and image identity. Two chains may
//! only be compared when their `block_tokens` and `domain` agree. The common
//! prefix of the hash vectors is the shared block count; a single differing
//! block stops the chain, so an entry cannot match through a divergence.
//!
//! # Partial blocks
//!
//! Only whole blocks are stored. A prompt's final partial block is never
//! advertised as reusable: its KV exists, but the next request's final block
//! is not guaranteed to be the same length, and matching it would require a
//! byte-level comparison that the index deliberately does not do. The full
//! token count is still recorded so the caller can see how much suffix is
//! being prefilled.
//!
//! # The exactness cap
//!
//! A match must leave at least one token after the hit, exactly like
//! `ember_core::stage::hit_is_whole`. When the prompt length is an exact
//! multiple of the block width the last whole block is therefore dropped from
//! the maximum hit: `max_hit_blocks = live_blocks - 1`. Otherwise the final
//! partial block is already outside the hit, and `max_hit_blocks = live_blocks`.
//!
//! For the ticket's 128-token pages this is the L-134 analogue derived for
//! Ember: the hit is at most `prompt_len - 128` when the prompt is a whole
//! number of pages, or at most `floor(prompt_len / 128) * 128` otherwise. The
//! reference runtime's 134 is its 128-token block plus six tokens of
//! sliding-window state that it may have to replay. Ember's snapshot row holds
//! the model state at the hit boundary itself (see the audit doc), so the
//! exact path needs no approximate replay; the extra six are not part of this
//! cache's contract. A caller that cannot prove the state is exact passes a
//! larger `min_suffix_tokens` to [`SessionIndex::match_longest`].
//!
//! # Eviction and budget
//!
//! Entry cost is the full token count of the stored span, charged when the
//! entry is inserted. A configured token budget evicts least-recently-used
//! unpinned entries until the new entry fits. Pinned entries (a restore is
//! reading them) are never victims; if every candidate is pinned the insert is
//! refused rather than over-committing. An entry larger than the whole budget
//! is refused before any victim is considered.

use std::collections::BTreeMap;
use std::sync::Arc;

use sha2::{Digest, Sha256};

/// Bytes of a chain step. Sixteen bytes keep the index small; the step is
/// compared for equality only, never used as a security boundary.
pub type BlockDigest = [u8; 16];

/// The prefix every chain step is domain-separated under.
const CHAIN_TAG: &[u8] = b"ember-session-prefix-v1";

/// A hash chain over the whole blocks of one token sequence.
///
/// The chain is immutable after construction: serving builds one when it
/// parks an entry and one per live prompt, then compares the two. Clone shares
/// nothing (the hash vector is small); callers that keep many entries should
/// hold the chain behind [`Arc`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockChain {
    block_tokens: usize,
    domain: [u8; 32],
    /// Cumulative chain step per whole block, in prompt order.
    hashes: Vec<BlockDigest>,
    /// The full token count, including a final partial block.
    tokens: usize,
    /// The untruncated digest of the last whole block, so an extension can
    /// continue the chain without re-hashing the prefix. Zeros when the chain
    /// has no whole block.
    last_digest: [u8; 32],
    /// Blocks hashed while building this value, not counting a prefix reused
    /// by [`Self::extend`]. Test-only: it is the witness that a growing prompt
    /// does not re-hash its resident prefix.
    #[cfg(test)]
    hashed_blocks: usize,
}

impl BlockChain {
    /// Build the chain for `tokens`. `block_tokens == 0` is treated as one so
    /// a caller that forgot the package geometry cannot divide by zero; the
    /// serving boot refuses a zero page width before it reaches here.
    #[must_use]
    pub fn new(block_tokens: usize, domain: [u8; 32], tokens: &[u32]) -> Self {
        let block_tokens = block_tokens.max(1);
        let blocks = tokens.len() / block_tokens;
        let mut hashes = Vec::with_capacity(blocks);
        let mut previous = [0u8; 32];
        for (index, block) in tokens.chunks_exact(block_tokens).enumerate() {
            let mut hasher = Sha256::new();
            hasher.update(CHAIN_TAG);
            hasher.update(domain);
            hasher.update((index as u64).to_le_bytes());
            hasher.update(previous);
            for token in block {
                hasher.update(token.to_le_bytes());
            }
            let digest: [u8; 32] = hasher.finalize().into();
            let mut step = [0u8; 16];
            step.copy_from_slice(&digest[..16]);
            hashes.push(step);
            previous = digest;
        }
        Self {
            block_tokens,
            domain,
            hashes,
            tokens: tokens.len(),
            last_digest: previous,
            #[cfg(test)]
            hashed_blocks: blocks,
        }
    }

    /// Extend this chain over `tokens`, which must continue the token prefix
    /// this chain covers (`tokens.len() >= covered_tokens()` and the first
    /// `covered_tokens()` ids equal the ids this chain was built from).
    ///
    /// Only whole blocks past the covered prefix are hashed; the existing
    /// steps and the last full digest are reused. The result is byte-identical
    /// to [`BlockChain::new`] over `tokens` for the same width and domain,
    /// because every step is a pure function of the domain, block index,
    /// previous digest and block tokens. `None` when `tokens` is shorter than
    /// the covered prefix.
    #[must_use]
    pub(crate) fn extend(&self, tokens: &[u32]) -> Option<Self> {
        let block_tokens = self.block_tokens;
        let covered = self.covered_tokens();
        if tokens.len() < covered {
            return None;
        }
        let blocks = tokens.len() / block_tokens;
        let mut hashes = self.hashes.clone();
        let mut previous = self.last_digest;
        for index in hashes.len()..blocks {
            let block = &tokens[index * block_tokens..(index + 1) * block_tokens];
            let mut hasher = Sha256::new();
            hasher.update(CHAIN_TAG);
            hasher.update(self.domain);
            hasher.update((index as u64).to_le_bytes());
            hasher.update(previous);
            for token in block {
                hasher.update(token.to_le_bytes());
            }
            let digest: [u8; 32] = hasher.finalize().into();
            let mut step = [0u8; 16];
            step.copy_from_slice(&digest[..16]);
            hashes.push(step);
            previous = digest;
        }
        Some(Self {
            block_tokens,
            domain: self.domain,
            hashes,
            tokens: tokens.len(),
            last_digest: previous,
            #[cfg(test)]
            hashed_blocks: blocks - self.hashes.len(),
        })
    }

    /// Tokens per block.
    #[must_use]
    pub fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    /// The KV-identity domain this chain was built under.
    #[must_use]
    #[allow(dead_code)] // Pure-module surface for the next slice and its CPU tests.
    pub fn domain(&self) -> [u8; 32] {
        self.domain
    }

    /// The full token count, including a final partial block.
    #[must_use]
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Whole blocks in this chain.
    #[must_use]
    pub fn blocks(&self) -> usize {
        self.hashes.len()
    }

    /// Tokens covered by whole blocks only. Always `blocks() * block_tokens`.
    #[must_use]
    #[allow(dead_code)] // Pure-module surface for the next slice and its CPU tests.
    pub fn covered_tokens(&self) -> usize {
        self.hashes.len() * self.block_tokens
    }

    /// The cumulative hash steps, one per whole block.
    #[must_use]
    #[allow(dead_code)] // Pure-module surface for the next slice and its CPU tests.
    pub fn hashes(&self) -> &[BlockDigest] {
        &self.hashes
    }

    /// Blocks hashed while building this value. A chain extended from a stored
    /// prefix reports only the blocks past that prefix.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn hashed_blocks(&self) -> usize {
        self.hashed_blocks
    }

    /// Number of leading whole blocks shared with `other`. The chain stops at
    /// the first differing step, so a divergence before the end can never be
    /// followed by an accidental match.
    #[must_use]
    pub fn common_blocks(&self, other: &Self) -> usize {
        if self.block_tokens != other.block_tokens || self.domain != other.domain {
            return 0;
        }
        self.hashes
            .iter()
            .zip(other.hashes.iter())
            .take_while(|(left, right)| left == right)
            .count()
    }

    /// The largest whole-block hit allowed for this live chain: one token must
    /// remain for the suffix, exactly as `hit_is_whole` requires. A prompt that
    /// is an exact number of blocks loses its last whole block from the
    /// maximum; a prompt with a partial tail keeps every whole block.
    #[must_use]
    pub fn max_hit_blocks(&self) -> usize {
        let blocks = self.hashes.len();
        if self.tokens == blocks * self.block_tokens {
            blocks.saturating_sub(1)
        } else {
            blocks
        }
    }
}

/// The serving switch: `--session-cache off|on`.
///
/// On is the default since the earlier replay
/// . It enables the resident prefix cache the
/// same page/state machinery as `--prefix-cache`) and uses this module's
/// block-chain match to choose the longest entry. Off is the explicit control
/// arm and leaves the legacy full-prefill path byte-identical.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum Switch {
    /// No session cache: full prefill for every request.
    Off,
    /// Resident session cache with block-chain matching.
    #[default]
    On,
}

impl Switch {
    /// Whether the cache is enabled.
    #[must_use]
    pub fn is_on(self) -> bool {
        matches!(self, Self::On)
    }
}

/// Why an entry could not be inserted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexError {
    /// The chain was built at another block width; its blocks are not
    /// comparable with this index.
    BlockMismatch { wanted: usize, got: usize },
    /// A sequence with no whole block has nothing that can be reused at a
    /// block boundary.
    EmptyChain,
    /// One entry costs more than the whole configured budget, so evicting
    /// every resident entry could not make it fit.
    EntryTooLarge { tokens: usize, budget_tokens: usize },
    /// The budget is full and every resident entry is pinned.
    AllPinned,
}

impl IndexError {
    /// A stable label for a metric or a log line.
    #[must_use]
    #[allow(dead_code)] // Stable refusal labels are part of the module contract.
    pub fn code(self) -> &'static str {
        match self {
            Self::BlockMismatch { .. } => "block_mismatch",
            Self::EmptyChain => "empty_chain",
            Self::EntryTooLarge { .. } => "entry_too_large",
            Self::AllPinned => "all_pinned",
        }
    }
}

/// What one insert changed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Inserted {
    /// Entry ids evicted to make room, in eviction order.
    pub evicted: Vec<u64>,
    /// Token cost charged for the new entry.
    pub tokens: usize,
}

/// One granted longest-prefix match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hit {
    /// The resident entry the caller should restore from.
    pub id: u64,
    /// Whole blocks shared with the live prompt.
    pub blocks: usize,
    /// Tokens covered by those blocks; the maximum reusable prefix.
    pub tokens: usize,
    /// Whole KV pages the entry holds, as the caller recorded them.
    pub pages: u32,
    /// The entry's full stored span, including its own partial tail. A hit
    /// never exceeds the entry's whole blocks, so this is an upper bound the
    /// caller can assert against.
    pub entry_tokens: usize,
}

/// A snapshot of the index accounting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IndexStats {
    pub entries: usize,
    /// Tokens charged across resident entries.
    pub tokens_used: usize,
    /// Configured token budget, `None` when unbounded.
    pub budget_tokens: Option<usize>,
    pub inserts: u64,
    pub insert_refusals: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    /// Tokens of every granted hit, summed.
    pub hit_tokens: u64,
}

struct Entry {
    chain: Arc<BlockChain>,
    tokens: usize,
    pages: u32,
    last_used: u64,
    seq: u64,
    pins: u32,
    /// The checkpoint this entry was stored under (its parent in the
    /// conversation's chain), when the caller reports one.
    parent: Option<u64>,
}

/// The block-chain prefix index over resident session entries.
///
/// The index is a pure value: it does not allocate pages and does not talk to
/// the device. The serving path may rebuild it from its authoritative entry
/// store at any moment, so a dropped or stale index is never a correctness
/// problem; it only costs a miss.
pub struct SessionIndex {
    block_tokens: usize,
    budget_tokens: Option<usize>,
    entries: BTreeMap<u64, Entry>,
    used_tokens: usize,
    clock: u64,
    next_seq: u64,
    stats: IndexStats,
}

// The index is a pure module: serving rebuilds it from the authoritative
// entry store each admission and uses `new`/`insert_resident`/`match_longest`.
// The rest of the surface (`insert`, LRU, pins, accounting) is exercised by
// the CPU tests and is the next slice's admission API; exporting it here keeps
// the model and its tests in one place.
#[allow(dead_code)]
impl SessionIndex {
    /// A new index at `block_tokens` and an optional token budget.
    #[must_use]
    pub fn new(block_tokens: usize, budget_tokens: Option<usize>) -> Self {
        Self {
            block_tokens: block_tokens.max(1),
            budget_tokens,
            entries: BTreeMap::new(),
            used_tokens: 0,
            clock: 0,
            next_seq: 0,
            stats: IndexStats::default(),
        }
    }

    /// Tokens per block the index accepts.
    #[must_use]
    pub fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    /// Resident entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Tokens charged across resident entries.
    #[must_use]
    pub fn tokens_used(&self) -> usize {
        self.used_tokens
    }

    /// The configured token budget.
    #[must_use]
    pub fn budget_tokens(&self) -> Option<usize> {
        self.budget_tokens
    }

    /// Insert or replace one entry, evicting LRU unpinned entries to fit the
    /// budget. A refused insert changes nothing.
    ///
    /// # Errors
    /// [`IndexError`] when the chain width disagrees, the chain has no whole
    /// block, the entry is larger than the whole budget, or every candidate
    /// victim is pinned.
    pub fn insert(
        &mut self,
        id: u64,
        chain: Arc<BlockChain>,
        pages: u32,
        pinned: bool,
    ) -> Result<Inserted, IndexError> {
        self.insert_inner(id, None, chain, pages, pinned, None, true)
    }

    /// Insert an entry that already exists in the caller's own table, keeping
    /// its recorded last-use clock. Used when rebuilding the index: the
    /// caller's table owns eviction, so the index's token budget is not
    /// enforced here.
    ///
    /// # Contract
    /// The index must be built with `SessionIndex::new(_, None)`: a resident
    /// insert does not evict and can push `tokens_used` past a configured
    /// budget. A single entry larger than the budget is still refused.
    ///
    /// # Errors
    /// [`IndexError::BlockMismatch`], [`IndexError::EmptyChain`] or
    /// [`IndexError::EntryTooLarge`] when a budget is configured and the entry
    /// alone exceeds it.
    pub fn insert_resident(
        &mut self,
        id: u64,
        chain: Arc<BlockChain>,
        pages: u32,
        pinned: bool,
        last_used: u64,
    ) -> Result<Inserted, IndexError> {
        self.insert_inner(id, None, chain, pages, pinned, Some(last_used), false)
    }

    /// [`insert_resident`](Self::insert_resident) for a checkpoint the serving
    /// cache stored under a parent.
    ///
    /// The parent is recorded for chain introspection ([`Self::parent`],
    /// [`Self::children`]); matching needs only the tokens. The index's own
    /// token-budget eviction is LRU and does not consult the link — the serving
    /// cache's entry deque is what retires leaves before ancestors.
    pub fn insert_resident_child(
        &mut self,
        id: u64,
        parent: u64,
        chain: Arc<BlockChain>,
        pages: u32,
        pinned: bool,
        last_used: u64,
    ) -> Result<Inserted, IndexError> {
        self.insert_inner(
            id,
            Some(parent),
            chain,
            pages,
            pinned,
            Some(last_used),
            false,
        )
    }

    fn insert_inner(
        &mut self,
        id: u64,
        parent: Option<u64>,
        chain: Arc<BlockChain>,
        pages: u32,
        pinned: bool,
        last_used: Option<u64>,
        enforce_budget: bool,
    ) -> Result<Inserted, IndexError> {
        self.stats.inserts += 1;
        if chain.block_tokens() != self.block_tokens {
            self.stats.insert_refusals += 1;
            return Err(IndexError::BlockMismatch {
                wanted: self.block_tokens,
                got: chain.block_tokens(),
            });
        }
        if chain.blocks() == 0 {
            self.stats.insert_refusals += 1;
            return Err(IndexError::EmptyChain);
        }
        let tokens = chain.tokens();
        let old = self.entries.get(&id).map_or(0, |entry| entry.tokens);
        let mut evicted = Vec::new();
        if let Some(budget) = self.budget_tokens {
            if tokens > budget {
                self.stats.insert_refusals += 1;
                return Err(IndexError::EntryTooLarge {
                    tokens,
                    budget_tokens: budget,
                });
            }
            if enforce_budget {
                let mut projected = self.used_tokens.saturating_sub(old).saturating_add(tokens);
                let mut candidates: Vec<(u64, usize, u64, u64)> = self
                    .entries
                    .iter()
                    .filter(|(candidate, entry)| **candidate != id && entry.pins == 0)
                    .map(|(candidate, entry)| {
                        (*candidate, entry.tokens, entry.last_used, entry.seq)
                    })
                    .collect();
                candidates.sort_by_key(|(_, _, last_used, seq)| (*last_used, *seq));
                for (candidate, charge, _, _) in candidates {
                    if projected <= budget {
                        break;
                    }
                    projected = projected.saturating_sub(charge);
                    evicted.push(candidate);
                }
                if projected > budget {
                    self.stats.insert_refusals += 1;
                    return Err(IndexError::AllPinned);
                }
                for victim in &evicted {
                    if let Some(removed) = self.entries.remove(victim) {
                        self.used_tokens = self.used_tokens.saturating_sub(removed.tokens);
                        self.stats.evictions += 1;
                    }
                }
            }
        }
        if let Some(previous) = self.entries.remove(&id) {
            self.used_tokens = self.used_tokens.saturating_sub(previous.tokens);
        }
        self.clock = self.clock.saturating_add(1).max(last_used.unwrap_or(0));
        self.next_seq = self.next_seq.saturating_add(1);
        let seq = self.next_seq;
        self.entries.insert(
            id,
            Entry {
                chain,
                tokens,
                pages,
                last_used: last_used.unwrap_or(self.clock),
                seq,
                pins: u32::from(pinned),
                parent,
            },
        );
        self.used_tokens = self.used_tokens.saturating_add(tokens);
        debug_assert_eq!(
            self.used_tokens,
            self.entries
                .values()
                .map(|entry| entry.tokens)
                .sum::<usize>()
        );
        Ok(Inserted { evicted, tokens })
    }

    /// Longest whole-block prefix of `live` that continues a resident entry.
    ///
    /// `min_suffix_tokens` is an extra exactness margin: the returned hit must
    /// leave at least that many live tokens after it, on top of the one-token
    /// rule in [`BlockChain::max_hit_blocks`]. Passing `0` keeps the base
    /// rule; passing a full block is the DeepSeek L-134-style conservative
    /// arm. A hit changes the entry's LRU clock.
    pub fn match_longest(&mut self, live: &BlockChain, min_suffix_tokens: usize) -> Option<Hit> {
        self.stats.misses += 1;
        if live.block_tokens() != self.block_tokens || live.blocks() == 0 {
            return None;
        }
        let margin_blocks = min_suffix_tokens.div_ceil(self.block_tokens);
        let cap = live.max_hit_blocks().saturating_sub(margin_blocks);
        if cap == 0 {
            return None;
        }
        let mut best: Option<(u64, usize, u64, u64, u32, usize)> = None;
        for (id, entry) in &self.entries {
            let matched = entry.chain.common_blocks(live).min(cap);
            if matched == 0 {
                continue;
            }
            let candidate = (
                *id,
                matched,
                entry.last_used,
                entry.seq,
                entry.pages,
                entry.tokens,
            );
            let replace = best.is_none_or(|current| {
                (candidate.1, candidate.2, candidate.3) > (current.1, current.2, current.3)
            });
            if replace {
                best = Some(candidate);
            }
        }
        let (id, blocks, _, _, pages, entry_tokens) = best?;
        self.clock = self.clock.saturating_add(1);
        let clock = self.clock;
        if let Some(entry) = self.entries.get_mut(&id) {
            entry.last_used = clock;
        }
        self.stats.misses = self.stats.misses.saturating_sub(1);
        self.stats.hits += 1;
        self.stats.hit_tokens += (blocks * self.block_tokens) as u64;
        Some(Hit {
            id,
            blocks,
            tokens: blocks * self.block_tokens,
            pages,
            entry_tokens,
        })
    }

    /// Advance one entry's LRU clock without a match.
    pub fn touch(&mut self, id: u64) -> bool {
        self.clock = self.clock.saturating_add(1);
        let clock = self.clock;
        if let Some(entry) = self.entries.get_mut(&id) {
            entry.last_used = clock;
            true
        } else {
            false
        }
    }

    /// Pin an entry so capacity eviction cannot take it.
    pub fn pin(&mut self, id: u64) -> bool {
        if let Some(entry) = self.entries.get_mut(&id) {
            entry.pins = entry.pins.saturating_add(1);
            true
        } else {
            false
        }
    }

    /// Release one pin. Returns whether the entry exists.
    pub fn unpin(&mut self, id: u64) -> bool {
        if let Some(entry) = self.entries.get_mut(&id) {
            entry.pins = entry.pins.saturating_sub(1);
            true
        } else {
            false
        }
    }

    /// Remove one entry. Returns the token charge that was released.
    pub fn remove(&mut self, id: u64) -> Option<usize> {
        let removed = self.entries.remove(&id)?;
        self.used_tokens = self.used_tokens.saturating_sub(removed.tokens);
        Some(removed.tokens)
    }

    /// Remove every entry and return their ids.
    pub fn clear(&mut self) -> Vec<u64> {
        let ids = self.entries.keys().copied().collect();
        self.entries.clear();
        self.used_tokens = 0;
        ids
    }

    /// The entry's recorded whole KV pages, if resident.
    #[must_use]
    pub fn pages(&self, id: u64) -> Option<u32> {
        self.entries.get(&id).map(|entry| entry.pages)
    }

    /// The entry's stored token span, if resident.
    #[must_use]
    pub fn entry_tokens(&self, id: u64) -> Option<usize> {
        self.entries.get(&id).map(|entry| entry.tokens)
    }

    /// The checkpoint this entry was stored under, if the caller reported one.
    #[must_use]
    pub fn parent(&self, id: u64) -> Option<u64> {
        self.entries.get(&id).and_then(|entry| entry.parent)
    }

    /// Resident checkpoints that name `id` as their parent.
    #[must_use]
    pub fn children(&self, id: u64) -> usize {
        self.entries
            .values()
            .filter(|entry| entry.parent == Some(id))
            .count()
    }

    /// The entry's LRU clock, if resident.
    #[must_use]
    pub fn last_used(&self, id: u64) -> Option<u64> {
        self.entries.get(&id).map(|entry| entry.last_used)
    }

    /// A coherent accounting snapshot.
    #[must_use]
    pub fn stats(&self) -> IndexStats {
        IndexStats {
            entries: self.entries.len(),
            tokens_used: self.used_tokens,
            budget_tokens: self.budget_tokens,
            ..self.stats
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLOCK: usize = 4;

    fn domain(byte: u8) -> [u8; 32] {
        [byte; 32]
    }

    fn chain(tokens: &[u32], domain_byte: u8) -> Arc<BlockChain> {
        Arc::new(BlockChain::new(BLOCK, domain(domain_byte), tokens))
    }

    fn index(budget: Option<usize>) -> SessionIndex {
        SessionIndex::new(BLOCK, budget)
    }

    fn ids(range: std::ops::Range<u32>) -> Vec<u32> {
        range.collect()
    }

    #[test]
    fn an_extended_chain_hashes_only_the_new_blocks_and_equals_a_fresh_build() {
        let d = domain(9);
        let prefix = ids(0..100);
        let full = ids(0..137);
        let base = BlockChain::new(BLOCK, d, &prefix);
        assert_eq!(base.blocks(), 25);
        let extended = base
            .extend(&full)
            .expect("the full prompt continues the prefix");
        let fresh = BlockChain::new(BLOCK, d, &full);
        assert_eq!(extended.hashes(), fresh.hashes(), "same chain steps");
        assert_eq!(extended.tokens(), full.len());
        assert_eq!(extended.blocks(), full.len() / BLOCK);
        assert_eq!(
            extended.hashed_blocks(),
            extended.blocks() - base.blocks(),
            "only the new whole blocks were hashed"
        );
        assert_eq!(extended.hashed_blocks(), 9);

        // An empty chain is the block-zero case: extension still matches new().
        let empty = BlockChain::new(BLOCK, d, &[]);
        let from_empty = empty
            .extend(&full)
            .expect("an empty chain extends from block zero");
        assert_eq!(from_empty.hashes(), fresh.hashes());
        assert_eq!(from_empty.hashed_blocks(), fresh.blocks());
    }

    #[test]
    fn a_full_block_prefix_matches_at_the_block_boundary() {
        let mut index = index(None);
        index
            .insert(7, chain(&ids(0..8), 1), 2, false)
            .expect("two-block entry");
        let live = BlockChain::new(BLOCK, domain(1), &ids(0..12));
        let hit = index.match_longest(&live, 0).expect("two shared blocks");
        assert_eq!(hit.id, 7);
        assert_eq!(hit.blocks, 2);
        assert_eq!(hit.tokens, 8);
        assert_eq!(hit.pages, 2);
        assert_eq!(hit.entry_tokens, 8);
    }

    #[test]
    fn a_partial_tail_is_never_advertised() {
        let mut index = index(None);
        // Five tokens = one whole block plus a partial block.
        index
            .insert(1, chain(&ids(0..5), 1), 1, false)
            .expect("one whole block");
        let live = BlockChain::new(BLOCK, domain(1), &ids(0..5));
        let hit = index.match_longest(&live, 0).expect("one shared block");
        assert_eq!(hit.blocks, 1);
        assert_eq!(hit.tokens, 4);
        assert_eq!(hit.entry_tokens, 5);
    }

    #[test]
    fn a_prompt_shorter_than_one_block_is_a_miss() {
        let mut index = index(None);
        index.insert(1, chain(&ids(0..4), 1), 1, false).unwrap();
        let live = BlockChain::new(BLOCK, domain(1), &[0, 1, 2]);
        assert_eq!(index.match_longest(&live, 0), None);
        assert_eq!(index.stats().misses, 1);
    }

    #[test]
    fn a_divergence_inside_a_block_is_a_miss_even_when_the_next_block_matches() {
        let mut index = index(None);
        index
            .insert(1, chain(&[0, 1, 2, 3, 4, 5, 6, 7], 1), 2, false)
            .unwrap();
        let live = BlockChain::new(BLOCK, domain(1), &[0, 1, 2, 9, 4, 5, 6, 7]);
        assert_eq!(index.match_longest(&live, 0), None);
    }

    #[test]
    fn the_longest_of_several_shared_prefixes_wins() {
        let mut index = index(None);
        index.insert(1, chain(&ids(0..4), 1), 1, false).unwrap();
        index.insert(2, chain(&ids(0..8), 1), 2, false).unwrap();
        index.insert(3, chain(&ids(0..12), 1), 3, false).unwrap();
        let live = BlockChain::new(BLOCK, domain(1), &ids(0..16));
        let hit = index.match_longest(&live, 0).expect("three blocks");
        assert_eq!(hit.id, 3);
        assert_eq!(hit.blocks, 3);
        assert_eq!(hit.tokens, 12);
    }

    #[test]
    fn an_exact_multiple_prompt_drops_the_last_whole_block() {
        let mut index = index(None);
        index.insert(1, chain(&ids(0..8), 1), 2, false).unwrap();
        let live = BlockChain::new(BLOCK, domain(1), &ids(0..8));
        let hit = index.match_longest(&live, 0).expect("one block remains");
        assert_eq!(hit.blocks, 1);
        assert_eq!(hit.tokens, 4);
    }

    #[test]
    fn a_minimum_suffix_margin_removes_one_more_block() {
        let mut index = index(None);
        index.insert(1, chain(&ids(0..12), 1), 3, false).unwrap();
        let live = BlockChain::new(BLOCK, domain(1), &ids(0..20));
        assert_eq!(index.match_longest(&live, 4).unwrap().blocks, 3);
        assert_eq!(index.match_longest(&live, 12).unwrap().blocks, 1);
        assert_eq!(index.match_longest(&live, 16), None);
    }

    #[test]
    fn a_different_domain_never_matches() {
        let mut index = index(None);
        index.insert(1, chain(&ids(0..8), 1), 2, false).unwrap();
        let live = BlockChain::new(BLOCK, domain(2), &ids(0..12));
        assert_eq!(index.match_longest(&live, 0), None);
    }

    #[test]
    fn a_different_block_width_is_refused_and_never_matches() {
        let mut index = index(None);
        let eight = Arc::new(BlockChain::new(8, domain(1), &ids(0..16)));
        assert_eq!(
            index.insert(1, eight.clone(), 2, false),
            Err(IndexError::BlockMismatch { wanted: 4, got: 8 })
        );
        assert_eq!(index.len(), 0);
        // A live chain at another width is a miss, not a mismatched compare.
        assert_eq!(index.match_longest(&eight, 0), None);
    }

    #[test]
    fn an_empty_chain_is_refused() {
        let mut index = index(None);
        assert_eq!(
            index.insert(1, chain(&[1, 2, 3], 1), 1, false),
            Err(IndexError::EmptyChain)
        );
        assert_eq!(index.stats().insert_refusals, 1);
    }

    #[test]
    fn lru_eviction_order_is_deterministic_and_touch_moves_the_victim() {
        let mut index = index(Some(8));
        index.insert(1, chain(&ids(0..4), 1), 1, false).unwrap();
        index.insert(2, chain(&ids(10..14), 1), 1, false).unwrap();
        assert_eq!(index.tokens_used(), 8);
        // Touch 1, so 2 is the least recently used.
        assert!(index.touch(1));
        let inserted = index.insert(3, chain(&ids(20..24), 1), 1, false).unwrap();
        assert_eq!(inserted.evicted, vec![2]);
        assert_eq!(index.len(), 2);
        assert!(index.remove(1).is_some(), "1 was touched and survived");
        assert!(index.remove(2).is_none(), "2 was the victim");
        assert_eq!(index.stats().entries, 1);
        assert!(index.last_used(3).is_some());
    }

    #[test]
    fn a_full_budget_evicts_least_recently_used_unpinned() {
        let mut index = index(Some(8));
        index.insert(1, chain(&ids(0..4), 1), 1, false).unwrap();
        index.insert(2, chain(&ids(10..14), 1), 1, false).unwrap();
        assert!(index.pin(2));
        // 1 is the only unpinned victim; 2 is protected.
        let inserted = index.insert(3, chain(&ids(20..24), 1), 1, false).unwrap();
        assert_eq!(inserted.evicted, vec![1]);
        assert_eq!(index.len(), 2);
        assert!(index.remove(2).is_some(), "the pinned entry survived");
    }

    #[test]
    fn pinned_entries_are_never_evicted_and_all_pinned_refuses() {
        let mut index = index(Some(4));
        index.insert(1, chain(&ids(0..4), 1), 1, true).unwrap();
        assert_eq!(
            index.insert(2, chain(&ids(10..14), 1), 1, false),
            Err(IndexError::AllPinned)
        );
        assert_eq!(index.len(), 1);
        assert_eq!(index.tokens_used(), 4);
        assert!(index.unpin(1));
        let inserted = index.insert(2, chain(&ids(10..14), 1), 1, false).unwrap();
        assert_eq!(inserted.evicted, vec![1]);
        assert_eq!(index.len(), 1, "the unpinned entry made room");
    }

    #[test]
    fn an_entry_larger_than_the_whole_budget_is_refused_without_eviction() {
        let mut index = index(Some(4));
        index.insert(1, chain(&ids(0..4), 1), 1, false).unwrap();
        assert_eq!(
            index.insert(2, chain(&ids(10..18), 1), 2, false),
            Err(IndexError::EntryTooLarge {
                tokens: 8,
                budget_tokens: 4
            })
        );
        assert_eq!(index.len(), 1);
        assert_eq!(index.tokens_used(), 4);
    }

    #[test]
    fn replacing_an_entry_does_not_double_charge_the_budget() {
        let mut index = index(Some(8));
        index.insert(1, chain(&ids(0..4), 1), 1, false).unwrap();
        index.insert(2, chain(&ids(10..14), 1), 1, false).unwrap();
        for _ in 0..1_000 {
            index.insert(1, chain(&ids(0..4), 1), 1, false).unwrap();
        }
        assert_eq!(index.stats().entries, 2);
        assert_eq!(index.tokens_used(), 8);
        assert_eq!(index.stats().tokens_used, 8);
    }

    #[test]
    fn a_thousand_insert_remove_cycles_keep_the_accounting_exact() {
        let mut index = index(Some(32));
        for step in 0..1_000u32 {
            let entry = 100 + (step % 7) as u64;
            index
                .insert(entry, chain(&ids(0..8), 1), 2, false)
                .expect("insert under budget");
            let stats = index.stats();
            assert_eq!(
                stats.tokens_used,
                index
                    .entries
                    .values()
                    .map(|entry| entry.tokens)
                    .sum::<usize>()
            );
            assert!(stats.tokens_used <= 32);
            if step % 3 == 0 {
                index.remove(entry);
            }
        }
        assert_eq!(index.stats().tokens_used, index.tokens_used());
    }

    #[test]
    fn remove_returns_the_charge_and_a_second_remove_is_none() {
        let mut index = index(None);
        index.insert(1, chain(&ids(0..8), 1), 2, false).unwrap();
        assert_eq!(index.remove(1), Some(8));
        assert_eq!(index.remove(1), None);
        assert_eq!(index.len(), 0);
        assert_eq!(index.tokens_used(), 0);
    }

    #[test]
    fn a_tie_is_broken_by_the_most_recently_used_entry() {
        let mut index = index(None);
        index.insert(1, chain(&ids(0..4), 1), 1, false).unwrap();
        index.insert(2, chain(&ids(0..4), 1), 1, false).unwrap();
        let live = BlockChain::new(BLOCK, domain(1), &ids(0..8));
        assert_eq!(index.match_longest(&live, 0).unwrap().id, 2);
        assert!(index.touch(1));
        assert_eq!(index.match_longest(&live, 0).unwrap().id, 1);
    }

    #[test]
    fn shared_prefix_across_three_sessions_returns_the_deepest() {
        let mut index = index(None);
        index.insert(1, chain(&ids(0..8), 1), 2, false).unwrap();
        index.insert(2, chain(&ids(0..12), 1), 3, false).unwrap();
        index.insert(3, chain(&ids(0..4), 1), 1, false).unwrap();
        let live = BlockChain::new(BLOCK, domain(1), &ids(0..20));
        let hit = index.match_longest(&live, 0).unwrap();
        assert_eq!((hit.id, hit.blocks, hit.tokens), (2, 3, 12));
    }

    #[test]
    fn stats_count_inserts_hits_misses_and_evictions() {
        let mut index = index(Some(8));
        index.insert(1, chain(&ids(0..4), 1), 1, false).unwrap();
        index.insert(2, chain(&ids(10..14), 1), 1, false).unwrap();
        let live = BlockChain::new(BLOCK, domain(1), &ids(0..8));
        assert!(index.match_longest(&live, 0).is_some());
        assert!(index.match_longest(&live, 0).is_some());
        let other = BlockChain::new(BLOCK, domain(9), &ids(0..8));
        assert_eq!(index.match_longest(&other, 0), None);
        let stats = index.stats();
        assert_eq!(stats.inserts, 2);
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.hit_tokens, 8);
        assert_eq!(stats.entries, 2);
        assert_eq!(stats.budget_tokens, Some(8));
    }

    #[test]
    fn a_resident_child_records_its_parent() {
        let mut index = index(None);
        index
            .insert_resident(1, chain(&ids(0..4), 1), 1, false, 0)
            .unwrap();
        index
            .insert_resident_child(2, 1, chain(&ids(0..8), 1), 2, false, 1)
            .unwrap();
        assert_eq!(index.parent(1), None);
        assert_eq!(index.parent(2), Some(1));
        assert_eq!(index.children(1), 1);
        assert_eq!(index.children(2), 0);
    }

    #[test]
    fn a_resident_insert_keeps_the_callers_lru_clock() {
        let mut index = index(None);
        index
            .insert_resident(1, chain(&ids(0..4), 1), 1, false, 99)
            .unwrap();
        assert_eq!(index.last_used(1), Some(99));
        assert_eq!(index.stats().entries, 1);
    }

    #[test]
    fn resident_inserts_may_exceed_a_configured_budget() {
        // The contract: resident inserts never evict, so the authoritative
        // store can exceed `tokens_used` past the index budget. The per-entry
        // `EntryTooLarge` refusal still applies.
        let mut index = index(Some(4));
        index
            .insert_resident(1, chain(&ids(0..4), 1), 1, false, 0)
            .unwrap();
        index
            .insert_resident(2, chain(&ids(4..8), 1), 1, false, 0)
            .unwrap();
        assert_eq!(index.len(), 2);
        assert_eq!(index.tokens_used(), 8);
        assert_eq!(
            index
                .insert_resident(3, chain(&ids(0..8), 2), 2, false, 0)
                .unwrap_err(),
            IndexError::EntryTooLarge {
                tokens: 8,
                budget_tokens: 4,
            }
        );
    }

    #[test]
    fn the_chain_is_stable_and_domain_separated() {
        let a = BlockChain::new(BLOCK, domain(1), &ids(0..12));
        let b = BlockChain::new(BLOCK, domain(1), &ids(0..12));
        let c = BlockChain::new(BLOCK, domain(2), &ids(0..12));
        assert_eq!(a, b);
        assert_eq!(a.common_blocks(&b), 3);
        assert_eq!(a.common_blocks(&c), 0);
        assert_eq!(a.hashes().len(), 3);
        assert_eq!(a.covered_tokens(), 12);
    }

    #[test]
    fn the_switch_defaults_on_and_parses_off_on() {
        use clap::ValueEnum;
        assert_eq!(Switch::default(), Switch::On);
        assert!(Switch::On.is_on());
        assert!(!Switch::Off.is_on());
        assert_eq!(Switch::from_str("off", true).unwrap(), Switch::Off);
        assert_eq!(Switch::from_str("on", true).unwrap(), Switch::On);
        assert!(Switch::from_str("maybe", true).is_err());
    }

    #[test]
    fn the_128_token_geometry_matches_the_ticket_l_134_analogue() {
        let mut index = SessionIndex::new(128, None);
        let entry = Arc::new(BlockChain::new(128, domain(1), &vec![5; 256]));
        index.insert(1, entry, 2, false).unwrap();
        let exact = BlockChain::new(128, domain(1), &vec![5; 256]);
        assert_eq!(index.match_longest(&exact, 0).unwrap().tokens, 128);
        let longer = BlockChain::new(128, domain(1), &vec![5; 300]);
        assert_eq!(index.match_longest(&longer, 0).unwrap().tokens, 256);
        let one_page = BlockChain::new(128, domain(1), &vec![5; 200]);
        assert_eq!(index.match_longest(&one_page, 0).unwrap().tokens, 128);
    }
}
