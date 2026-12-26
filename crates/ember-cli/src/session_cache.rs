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
//! leaf_i = SHA256(leaf_tag || block_i)
//! h_0    = SHA256(chain_tag || domain || 0 || zeros[..24]  || leaf_0[..23])
//! h_i    = SHA256(chain_tag || domain || i || h_{i-1}[..24] || leaf_i[..23])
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

use std::collections::{BTreeSet, HashMap};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

pub(crate) mod composable_blocks;
mod sha256_simd;

/// Bytes of a chain step. Sixteen bytes keep the index small; the step is
/// compared for equality only, never used as a security boundary.
pub type BlockDigest = [u8; 16];

/// Spend 16 bytes per eight blocks to rehash at most seven verified whole
/// blocks when a sibling prompt diverges between checkpoints.
const CHECKPOINT_BLOCKS: usize = 8;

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
    /// Second digest halves for blocks ending at each checkpoint. The first
    /// halves are already in `hashes` at indices 7, 15, ...
    checkpoint_halves: Vec<BlockDigest>,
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

/// Reverse chunked equality over equal-length `u32` slices: catches diverging
/// conversation tails before touching long shared system prompts.
#[inline]
fn slices_eq_rev_u32(a: &[u32], b: &[u32]) -> bool {
    debug_assert_eq!(a.len(), b.len());
    let mut end = a.len();
    while end >= 64 {
        let start = end - 64;
        if a[start..end] != b[start..end] {
            return false;
        }
        end = start;
    }
    a[..end] == b[..end]
}

/// Chunked exact longest-common-prefix length over `u32` token slices.
#[inline]
fn common_prefix_u32(left: &[u32], right: &[u32]) -> usize {
    let limit = left.len().min(right.len());
    let mut offset = 0usize;
    while offset + 32 <= limit {
        if left[offset..offset + 32] != right[offset..offset + 32] {
            break;
        }
        offset += 32;
    }
    while offset < limit && left[offset] == right[offset] {
        offset += 1;
    }
    offset
}

impl BlockChain {
    /// Build the chain for `tokens`. `block_tokens == 0` is treated as one so
    /// a caller that forgot the package geometry cannot divide by zero; the
    /// serving boot refuses a zero page width before it reaches here.
    #[must_use]
    pub fn new(block_tokens: usize, domain: [u8; 32], tokens: &[u32]) -> Self {
        Self::build(block_tokens.max(1), domain, tokens, None)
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
        self.extend_from_prefix(tokens, self.covered_tokens())
    }

    /// Token count at the last saved whole-block digest within a verified
    /// prefix. A short chain may have no checkpoint except its final digest.
    #[must_use]
    pub(crate) fn resumable_tokens(&self, matched_tokens: usize) -> usize {
        self.resumable_blocks(matched_tokens) * self.block_tokens
    }

    fn resumable_blocks(&self, matched_tokens: usize) -> usize {
        if matched_tokens >= self.covered_tokens() {
            self.blocks()
        } else {
            (matched_tokens / self.block_tokens / CHECKPOINT_BLOCKS) * CHECKPOINT_BLOCKS
        }
    }

    /// Reuse saved steps up to `matched_tokens`, which the caller verified
    /// agree with this chain. A zero resumable prefix builds from scratch.
    /// Returns `None` if the supplied match exceeds the destination length.
    #[must_use]
    pub(crate) fn extend_from_prefix(&self, tokens: &[u32], matched_tokens: usize) -> Option<Self> {
        if matched_tokens > tokens.len() {
            return None;
        }
        Some(Self::build(
            self.block_tokens,
            self.domain,
            tokens,
            Some((self, self.resumable_blocks(matched_tokens))),
        ))
    }

    /// Find the longest resumable token prefix `cp <= max_tokens` (`cp > floor`)
    /// of `self` where `ids[..cp] == source_ids[..cp]`.
    ///
    /// Probes the full resumable span first (matching exact continuations in
    /// one reverse pass), then falls back to saved `CHECKPOINT_BLOCKS`-aligned
    /// checkpoints so sibling prompts that share a large leading preamble (e.g.
    /// an 18k-token system/tool prompt or a forked multi-turn conversation)
    /// reuse saved SHA-256 digests instead of rehashing from block 0.
    ///
    /// Soundness: every returned `cp` is proved by exact full-slice equality on
    /// `0..cp` and satisfies `self.resumable_tokens(cp) == cp`, so
    /// `self.extend_from_prefix(ids, cp)` is guaranteed byte-identical to
    /// [`BlockChain::new`].
    #[must_use]
    pub(crate) fn longest_matching_resumable_prefix(
        &self,
        ids: &[u32],
        source_ids: &[u32],
        max_tokens: usize,
        floor: usize,
    ) -> Option<usize> {
        let max_common = ids
            .len()
            .min(source_ids.len())
            .min(max_tokens)
            .min(self.covered_tokens());
        let max_res = self.resumable_tokens(max_common);
        if max_res <= floor {
            return None;
        }
        if ids[0] != source_ids[0] {
            return None;
        }
        if ids[max_res - 1] == source_ids[max_res - 1]
            && slices_eq_rev_u32(&ids[..max_res], &source_ids[..max_res])
        {
            return Some(max_res);
        }
        let stride = self.block_tokens.saturating_mul(CHECKPOINT_BLOCKS);
        if stride == 0 {
            return None;
        }
        let min_cp = (floor / stride).saturating_add(1);
        let max_cp = (max_common / stride).min(self.checkpoint_halves.len());
        if min_cp > max_cp {
            return None;
        }
        let min_tokens = min_cp * stride;
        if min_tokens == max_res {
            return None;
        }
        if ids[min_tokens - 1] != source_ids[min_tokens - 1]
            || !slices_eq_rev_u32(&ids[..min_tokens], &source_ids[..min_tokens])
        {
            return None;
        }
        let scan_end = max_cp * stride;
        let extra = common_prefix_u32(
            &ids[min_tokens..scan_end],
            &source_ids[min_tokens..scan_end],
        );
        let matched = min_tokens + extra;
        let cp = (matched / stride) * stride;
        debug_assert!(cp > floor && cp <= max_common);
        debug_assert_eq!(self.resumable_tokens(cp), cp);
        Some(cp)
    }

    fn build(
        block_tokens: usize,
        domain: [u8; 32],
        tokens: &[u32],
        prefix: Option<(&Self, usize)>,
    ) -> Self {
        let blocks = tokens.len() / block_tokens;
        let mut hashes = Vec::with_capacity(blocks);
        let mut checkpoint_halves = Vec::with_capacity(blocks / CHECKPOINT_BLOCKS);
        let mut previous = [0u8; 32];
        if let Some((chain, reused)) = prefix {
            let checkpoints = reused / CHECKPOINT_BLOCKS;
            hashes.extend_from_slice(&chain.hashes[..reused]);
            checkpoint_halves.extend_from_slice(&chain.checkpoint_halves[..checkpoints]);
            if reused == chain.blocks() {
                previous = chain.last_digest;
            } else if reused != 0 {
                previous[..16].copy_from_slice(&chain.hashes[reused - 1]);
                previous[16..].copy_from_slice(&chain.checkpoint_halves[checkpoints - 1]);
            }
        }
        let covered = hashes.len() * block_tokens;
        let new_blocks = blocks - hashes.len();
        #[cfg(test)]
        let hashed_blocks = new_blocks;
        if new_blocks > 0 {
            let chain_state = sha256_simd::ChainDomainState::new(domain);
            previous = chain_state.append_contiguous(
                block_tokens,
                &tokens[covered..blocks * block_tokens],
                previous,
                &mut hashes,
                &mut checkpoint_halves,
            );
        }
        Self {
            block_tokens,
            domain,
            hashes,
            checkpoint_halves,
            tokens: tokens.len(),
            last_digest: previous,
            #[cfg(test)]
            hashed_blocks,
        }
    }

    /// Incrementally append whole blocks from the logical concatenation
    /// `first ++ second` up to `max_blocks` (clamped to
    /// `(first.len() + second.len()) / self.block_tokens`) without allocating
    /// a combined token buffer.
    ///
    /// Existing blocks `0..self.hashes.len()` are assumed unchanged and are not
    /// re-hashed; only blocks `self.hashes.len()..target_blocks` are hashed.
    /// Every resulting step and checkpoint is byte-identical to building a
    /// fresh [`BlockChain::new`] over `&[first, second].concat()`.
    pub(crate) fn append_whole_blocks_from_pair(
        &mut self,
        first: &[u32],
        second: &[u32],
        max_blocks: usize,
    ) {
        let total_tokens = first.len().saturating_add(second.len());
        let avail_blocks = total_tokens / self.block_tokens;
        let target_blocks = avail_blocks.min(max_blocks);
        if target_blocks <= self.hashes.len() {
            if total_tokens > self.tokens {
                self.tokens = total_tokens;
            }
            return;
        }
        let add_blocks = target_blocks - self.hashes.len();
        self.hashes.reserve(add_blocks);
        let new_checkpoints = target_blocks / CHECKPOINT_BLOCKS;
        if new_checkpoints > self.checkpoint_halves.len() {
            self.checkpoint_halves
                .reserve(new_checkpoints - self.checkpoint_halves.len());
        }
        let mut previous = self.last_digest;
        let chain_state = sha256_simd::ChainDomainState::new(self.domain);
        let start_block = self.hashes.len();
        let block_tokens = self.block_tokens;

        // Partition `[start_block..target_blocks)` into up to 3 regions:
        // 1. Whole blocks strictly inside `first`,
        // 2. At most one block straddling `first.len()`,
        // 3. Whole blocks strictly inside `second`.
        let first_whole_end = (first.len() / block_tokens).min(target_blocks);
        if start_block < first_whole_end {
            let tok_start = start_block * block_tokens;
            let tok_end = first_whole_end * block_tokens;
            previous = chain_state.append_contiguous(
                block_tokens,
                &first[tok_start..tok_end],
                previous,
                &mut self.hashes,
                &mut self.checkpoint_halves,
            );
        }
        let mut cur_block = start_block.max(first_whole_end);
        if cur_block < target_blocks && cur_block * block_tokens < first.len() {
            let block_start = cur_block * block_tokens;
            let rem = (block_start + block_tokens) - first.len();
            previous = chain_state.append_split_block(
                &first[block_start..],
                &second[..rem],
                previous,
                &mut self.hashes,
                &mut self.checkpoint_halves,
            );
            cur_block += 1;
        }
        if cur_block < target_blocks {
            let s0 = cur_block * block_tokens - first.len();
            let s1 = target_blocks * block_tokens - first.len();
            previous = chain_state.append_contiguous(
                block_tokens,
                &second[s0..s1],
                previous,
                &mut self.hashes,
                &mut self.checkpoint_halves,
            );
        }
        self.last_digest = previous;
        self.tokens = total_tokens;
        #[cfg(test)]
        {
            self.hashed_blocks = self.hashed_blocks.saturating_add(add_blocks);
        }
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

    /// Inline chain metadata plus the allocated storage for steps and checkpoints.
    #[must_use]
    pub(crate) fn metadata_bytes(&self) -> usize {
        let capacity = self
            .hashes
            .capacity()
            .saturating_add(self.checkpoint_halves.capacity());
        std::mem::size_of::<Self>()
            .saturating_add(capacity.saturating_mul(std::mem::size_of::<BlockDigest>()))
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
    #[allow(dead_code)] // Pure-module surface for the next slice and its CPU tests.
    pub fn common_blocks(&self, other: &Self) -> usize {
        if self.block_tokens != other.block_tokens || self.domain != other.domain {
            return 0;
        }
        let limit = self.hashes.len().min(other.hashes.len());
        if limit == 0 {
            return 0;
        }
        if limit <= 8 {
            return self.hashes[..limit]
                .iter()
                .zip(&other.hashes[..limit])
                .take_while(|(left, right)| left == right)
                .count();
        }
        if self.hashes[limit - 1] == other.hashes[limit - 1] {
            return limit;
        }
        // Cumulative SHA-256 chain steps: binary-search the first differing
        // block in O(log B).
        let mut lo = 0usize;
        let mut hi = limit - 1;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            if self.hashes[mid] == other.hashes[mid] {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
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

/// Zero-`unsafe` SplitMix64 hasher for internal `u64` session IDs.
#[derive(Default)]
struct FastU64Hasher(u64);

impl Hasher for FastU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        let mut z = self.0.wrapping_add(i).wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.0 = z ^ (z >> 31);
    }
}

type FastU64Map<V> = HashMap<u64, V, BuildHasherDefault<FastU64Hasher>>;

/// Identity-64 hasher for SHA-256-derived [`BlockDigest`] and `[u8; 32]` keys.
///
/// The leading 8 bytes of a SHA-256 digest are already cryptographically
/// uniform, avoiding SipHash-1-3 overhead on every radix-tree branch lookup.
#[derive(Default)]
struct DigestPrefixHasher(u64);

impl Hasher for DigestPrefixHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        if bytes.len() >= 8 {
            let word = u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            self.0 = self.0.rotate_left(7) ^ word;
        } else {
            for &b in bytes {
                self.0 = self.0.rotate_left(8) ^ u64::from(b);
            }
        }
    }
}

type ChildMap = HashMap<BlockDigest, u32, BuildHasherDefault<DigestPrefixHasher>>;
type DomainRootMap = HashMap<[u8; 32], u32, BuildHasherDefault<DigestPrefixHasher>>;

/// Sentinel node index in [`SessionIndex`]'s radix slab.
const NO_NODE: u32 = u32::MAX;

/// Unique recency rank `(last_used, seq, id)` for tie-breaking among entries
/// sharing the same longest matched prefix.
type EntryRank = (u64, u64, u64);

/// Compact child representation for a radix-tree node: inline for 0 or 1 child
/// (common on unbranched conversation chains), spilling to a `Box<ChildMap>`
/// only at true branching points.
#[derive(Default)]
enum RadixChildren {
    #[default]
    Empty,
    One(BlockDigest, u32),
    Many(Box<ChildMap>),
}

impl RadixChildren {
    #[inline]
    fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::One(_, _) => 1,
            Self::Many(map) => map.len(),
        }
    }

    #[inline]
    fn get(&self, key: &BlockDigest) -> Option<u32> {
        match self {
            Self::Empty => None,
            Self::One(k, child) => (k == key).then_some(*child),
            Self::Many(map) => map.get(key).copied(),
        }
    }

    #[inline]
    fn insert(&mut self, key: BlockDigest, child: u32) {
        match self {
            Self::Empty => *self = Self::One(key, child),
            Self::One(existing_k, existing_c) => {
                if *existing_k == key {
                    *existing_c = child;
                } else {
                    let mut map = ChildMap::with_capacity_and_hasher(4, Default::default());
                    map.insert(*existing_k, *existing_c);
                    map.insert(key, child);
                    *self = Self::Many(Box::new(map));
                }
            }
            Self::Many(map) => {
                map.insert(key, child);
            }
        }
    }

    #[inline]
    fn replace(&mut self, key: &BlockDigest, new_child: u32) {
        match self {
            Self::One(k, child) if k == key => *child = new_child,
            Self::Many(map) => {
                if let Some(slot) = map.get_mut(key) {
                    *slot = new_child;
                }
            }
            _ => debug_assert!(false, "replace called for missing radix child"),
        }
    }

    #[inline]
    fn remove(&mut self, key: &BlockDigest) {
        match self {
            Self::Empty => {}
            Self::One(k, _) => {
                if k == key {
                    *self = Self::Empty;
                }
            }
            Self::Many(map) => {
                map.remove(key);
                if map.len() == 1 {
                    let (&only_k, &only_c) = map.iter().next().expect("len == 1");
                    *self = Self::One(only_k, only_c);
                } else if map.is_empty() {
                    *self = Self::Empty;
                }
            }
        }
    }

    #[inline]
    fn take_only_child(&mut self) -> Option<u32> {
        match std::mem::take(self) {
            Self::One(_, child) => Some(child),
            other => {
                *self = other;
                None
            }
        }
    }

    #[inline]
    fn for_each_child(&self, mut f: impl FnMut(u32)) {
        match self {
            Self::Empty => {}
            Self::One(_, child) => f(*child),
            Self::Many(map) => {
                for &child in map.values() {
                    f(child);
                }
            }
        }
    }
}

/// Entry IDs terminating exactly at a radix-tree node (inline for 0 or 1).
#[derive(Default)]
enum TerminalIds {
    #[default]
    Empty,
    One(u64),
    Many(Vec<u64>),
}

impl TerminalIds {
    #[inline]
    fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    #[inline]
    fn push(&mut self, id: u64) {
        match self {
            Self::Empty => *self = Self::One(id),
            Self::One(existing) => *self = Self::Many(vec![*existing, id]),
            Self::Many(ids) => ids.push(id),
        }
    }

    #[inline]
    fn remove(&mut self, id: u64) {
        match self {
            Self::Empty => {}
            Self::One(existing) => {
                if *existing == id {
                    *self = Self::Empty;
                }
            }
            Self::Many(ids) => {
                if let Some(pos) = ids.iter().position(|&cid| cid == id) {
                    ids.swap_remove(pos);
                }
                if ids.len() == 1 {
                    *self = Self::One(ids[0]);
                } else if ids.is_empty() {
                    *self = Self::Empty;
                }
            }
        }
    }

    #[inline]
    fn for_each(&self, mut f: impl FnMut(u64)) {
        match self {
            Self::Empty => {}
            Self::One(id) => f(*id),
            Self::Many(ids) => {
                for &id in ids {
                    f(id);
                }
            }
        }
    }
}

/// One node in [`SessionIndex`]'s compressed block-digest radix tree.
///
/// Every live non-root node represents the contiguous edge
/// `start_block..end_block` shared identically by every resident entry in its
/// subtree. Because `best` is guaranteed to name a live resident entry inside
/// this subtree, edge digests are borrowed directly from
/// `entries[&best.2].chain.hashes()[start_block..end_block]` with zero extra
/// hash-vector copies or `Arc` clones.
struct RadixNode {
    parent: u32,
    start_block: u32,
    end_block: u32,
    first_digest: BlockDigest,
    best: Option<EntryRank>,
    terminals: TerminalIds,
    children: RadixChildren,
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
    /// Terminal node in [`SessionIndex::radix_nodes`].
    node: u32,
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
    entries: FastU64Map<Entry>,
    /// Unpinned LRU eviction index `(last_used, seq, id)` maintained only when
    /// `budget_tokens.is_some()` so budgetless rebuilds pay zero tree overhead.
    lru_unpinned: BTreeSet<(u64, u64, u64)>,
    /// Per-domain root node in `radix_nodes` for O(branch_depth) longest-prefix
    /// matching even when thousands of sessions share one system prompt.
    roots: DomainRootMap,
    radix_nodes: Vec<RadixNode>,
    free_nodes: Vec<u32>,
    /// Resident child counts keyed by parent id so `children(id)` is O(1).
    child_counts: FastU64Map<usize>,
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
            entries: FastU64Map::default(),
            lru_unpinned: BTreeSet::new(),
            roots: DomainRootMap::default(),
            radix_nodes: Vec::new(),
            free_nodes: Vec::new(),
            child_counts: FastU64Map::default(),
            used_tokens: 0,
            clock: 0,
            next_seq: 0,
            stats: IndexStats::default(),
        }
    }

    #[inline]
    fn alloc_node(&mut self, node: RadixNode) -> u32 {
        if let Some(slot) = self.free_nodes.pop() {
            self.radix_nodes[slot as usize] = node;
            slot
        } else {
            let slot = u32::try_from(self.radix_nodes.len()).expect("radix node slab fits u32");
            self.radix_nodes.push(node);
            slot
        }
    }

    #[inline]
    fn free_node(&mut self, idx: u32) {
        let node = &mut self.radix_nodes[idx as usize];
        node.parent = NO_NODE;
        node.best = None;
        node.terminals = TerminalIds::Empty;
        node.children = RadixChildren::Empty;
        self.free_nodes.push(idx);
    }

    /// Propagate a new or improved `rank` upward from `start` through ancestors,
    /// stopping as soon as an ancestor already holds a strictly higher rank.
    #[inline]
    fn radix_propagate_up(&mut self, mut cur: u32, rank: EntryRank) {
        while cur != NO_NODE {
            let node = &mut self.radix_nodes[cur as usize];
            if node.best.is_some_and(|existing| existing >= rank) {
                break;
            }
            node.best = Some(rank);
            cur = node.parent;
        }
    }

    /// Recompute `node_idx`'s subtree `best` rank from its surviving terminals
    /// and children.
    fn recompute_node_best(&self, node_idx: u32) -> Option<EntryRank> {
        let node = &self.radix_nodes[node_idx as usize];
        let mut best: Option<EntryRank> = None;
        node.terminals.for_each(|tid| {
            let entry = &self.entries[&tid];
            let rank = (entry.last_used, entry.seq, tid);
            if best.is_none_or(|cur| rank > cur) {
                best = Some(rank);
            }
        });
        node.children.for_each_child(|child_idx| {
            if let Some(rank) = self.radix_nodes[child_idx as usize].best {
                if best.is_none_or(|cur| rank > cur) {
                    best = Some(rank);
                }
            }
        });
        best
    }

    /// Insert `id` (with `rank` and `chain`) into the domain's compressed radix
    /// tree and return its terminal node index.
    fn radix_insert(&mut self, id: u64, rank: EntryRank, chain: &BlockChain) -> u32 {
        let domain = chain.domain();
        let hashes = chain.hashes();
        let len = hashes.len();
        debug_assert!(len > 0);
        let root_idx = if let Some(&existing) = self.roots.get(&domain) {
            existing
        } else {
            let idx = self.alloc_node(RadixNode {
                parent: NO_NODE,
                start_block: 0,
                end_block: 0,
                first_digest: [0u8; 16],
                best: None,
                terminals: TerminalIds::Empty,
                children: RadixChildren::Empty,
            });
            self.roots.insert(domain, idx);
            idx
        };

        let mut cur = root_idx;
        let mut depth = 0usize;
        loop {
            if depth == len {
                self.radix_nodes[cur as usize].terminals.push(id);
                self.radix_propagate_up(cur, rank);
                return cur;
            }
            let key = hashes[depth];
            let Some(child_idx) = self.radix_nodes[cur as usize].children.get(&key) else {
                let leaf_idx = self.alloc_node(RadixNode {
                    parent: cur,
                    start_block: depth as u32,
                    end_block: len as u32,
                    first_digest: key,
                    best: Some(rank),
                    terminals: TerminalIds::One(id),
                    children: RadixChildren::Empty,
                });
                self.radix_nodes[cur as usize]
                    .children
                    .insert(key, leaf_idx);
                self.radix_propagate_up(cur, rank);
                return leaf_idx;
            };

            let child_end = self.radix_nodes[child_idx as usize].end_block as usize;
            let child_best = self.radix_nodes[child_idx as usize]
                .best
                .expect("live radix child has best rank");
            let limit = len.min(child_end);
            let (lcp, child_split_digest) = {
                let child_hashes = self.entries[&child_best.2].chain.hashes();
                debug_assert_eq!(child_hashes[depth], hashes[depth]);
                let matched = if child_hashes[limit - 1] == hashes[limit - 1] {
                    limit
                } else {
                    let mut lo = depth + 1;
                    let mut hi = limit - 1;
                    while lo < hi {
                        let mid = lo + ((hi - lo) >> 1);
                        if child_hashes[mid] == hashes[mid] {
                            lo = mid + 1;
                        } else {
                            hi = mid;
                        }
                    }
                    lo
                };
                let split_digest = if matched < child_end {
                    child_hashes[matched]
                } else {
                    [0u8; 16]
                };
                (matched, split_digest)
            };

            if lcp == child_end {
                cur = child_idx;
                depth = child_end;
                continue;
            }

            // Divergence (or termination) strictly inside `child_idx`'s edge
            // at block `lcp`: split `child_idx` under a new intermediate node.
            let mid_best = child_best.max(rank);
            let mid_idx = self.alloc_node(RadixNode {
                parent: cur,
                start_block: depth as u32,
                end_block: lcp as u32,
                first_digest: key,
                best: Some(mid_best),
                terminals: if lcp == len {
                    TerminalIds::One(id)
                } else {
                    TerminalIds::Empty
                },
                children: RadixChildren::One(child_split_digest, child_idx),
            });
            {
                let child = &mut self.radix_nodes[child_idx as usize];
                child.parent = mid_idx;
                child.start_block = lcp as u32;
                child.first_digest = child_split_digest;
            }
            self.radix_nodes[cur as usize]
                .children
                .replace(&key, mid_idx);

            let terminal = if lcp == len {
                mid_idx
            } else {
                let new_key = hashes[lcp];
                let leaf_idx = self.alloc_node(RadixNode {
                    parent: mid_idx,
                    start_block: lcp as u32,
                    end_block: len as u32,
                    first_digest: new_key,
                    best: Some(rank),
                    terminals: TerminalIds::One(id),
                    children: RadixChildren::Empty,
                });
                self.radix_nodes[mid_idx as usize]
                    .children
                    .insert(new_key, leaf_idx);
                leaf_idx
            };
            self.radix_propagate_up(cur, mid_best);
            return terminal;
        }
    }

    /// Detach `id` from `node_idx` (after removing `id` from `self.entries`),
    /// pruning empty nodes, compressing any unary internal node, and refreshing
    /// affected ancestor `best` ranks.
    fn radix_remove(&mut self, node_idx: u32, id: u64, domain: [u8; 32]) {
        self.radix_nodes[node_idx as usize].terminals.remove(id);
        let mut cur = node_idx;

        while cur != NO_NODE && self.radix_nodes[cur as usize].parent != NO_NODE {
            let empty_terms = self.radix_nodes[cur as usize].terminals.is_empty();
            let child_len = self.radix_nodes[cur as usize].children.len();
            if empty_terms && child_len == 0 {
                let parent = self.radix_nodes[cur as usize].parent;
                let key = self.radix_nodes[cur as usize].first_digest;
                self.radix_nodes[parent as usize].children.remove(&key);
                self.free_node(cur);
                cur = parent;
                continue;
            }
            if empty_terms && child_len == 1 {
                let parent = self.radix_nodes[cur as usize].parent;
                let cur_start = self.radix_nodes[cur as usize].start_block;
                let cur_key = self.radix_nodes[cur as usize].first_digest;
                let only_child = self.radix_nodes[cur as usize]
                    .children
                    .take_only_child()
                    .expect("unary radix node has one child");
                {
                    let child = &mut self.radix_nodes[only_child as usize];
                    child.parent = parent;
                    child.start_block = cur_start;
                    child.first_digest = cur_key;
                }
                self.radix_nodes[parent as usize]
                    .children
                    .replace(&cur_key, only_child);
                self.free_node(cur);
                cur = parent;
                break;
            }
            break;
        }

        if cur != NO_NODE
            && self.radix_nodes[cur as usize].parent == NO_NODE
            && self.radix_nodes[cur as usize].children.is_empty()
        {
            self.roots.remove(&domain);
            self.free_node(cur);
            return;
        }

        while cur != NO_NODE {
            if self.radix_nodes[cur as usize]
                .best
                .is_some_and(|best| best.2 == id)
            {
                let recomputed = self.recompute_node_best(cur);
                self.radix_nodes[cur as usize].best = recomputed;
                cur = self.radix_nodes[cur as usize].parent;
            } else {
                break;
            }
        }
    }

    /// Remove `id` from `entries` and every secondary index in lockstep.
    fn remove_entry_indexed(&mut self, id: u64) -> Option<Entry> {
        let removed = self.entries.remove(&id)?;
        self.used_tokens = self.used_tokens.saturating_sub(removed.tokens);
        if self.budget_tokens.is_some() && removed.pins == 0 {
            self.lru_unpinned
                .remove(&(removed.last_used, removed.seq, id));
        }
        self.radix_remove(removed.node, id, removed.chain.domain());
        if let Some(parent) = removed.parent {
            if let Some(count) = self.child_counts.get_mut(&parent) {
                if *count <= 1 {
                    self.child_counts.remove(&parent);
                } else {
                    *count -= 1;
                }
            }
        }
        Some(removed)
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
                if projected > budget {
                    for &(_, _, candidate) in &self.lru_unpinned {
                        if projected <= budget {
                            break;
                        }
                        if candidate == id {
                            continue;
                        }
                        let charge = self.entries[&candidate].tokens;
                        projected = projected.saturating_sub(charge);
                        evicted.push(candidate);
                    }
                    if projected > budget {
                        self.stats.insert_refusals += 1;
                        return Err(IndexError::AllPinned);
                    }
                    for &victim in &evicted {
                        if self.remove_entry_indexed(victim).is_some() {
                            self.stats.evictions += 1;
                        }
                    }
                }
            }
        }
        let _ = self.remove_entry_indexed(id);
        self.clock = self.clock.saturating_add(1).max(last_used.unwrap_or(0));
        self.next_seq = self.next_seq.saturating_add(1);
        let seq = self.next_seq;
        let entry_last_used = last_used.unwrap_or(self.clock);
        let node = self.radix_insert(id, (entry_last_used, seq, id), &chain);
        if let Some(parent_id) = parent {
            *self.child_counts.entry(parent_id).or_insert(0) += 1;
        }
        if self.budget_tokens.is_some() && !pinned {
            self.lru_unpinned.insert((entry_last_used, seq, id));
        }
        self.entries.insert(
            id,
            Entry {
                chain,
                tokens,
                pages,
                last_used: entry_last_used,
                seq,
                pins: u32::from(pinned),
                parent,
                node,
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
    /// leave at least `1 + min_suffix_tokens` live tokens after it (`1` from
    /// the one-token rule in [`BlockChain::max_hit_blocks`]). Passing `0` keeps
    /// the base rule; passing a full block is the DeepSeek L-134-style
    /// conservative arm. Because hits are whole blocks, the maximum reusable
    /// block count is `(live.tokens() - 1 - min_suffix_tokens) / block_tokens`
    /// (saturating at zero and bounded by `live.max_hit_blocks()`). A hit
    /// changes the entry's LRU clock.
    pub fn match_longest(&mut self, live: &BlockChain, min_suffix_tokens: usize) -> Option<Hit> {
        self.stats.misses += 1;
        if live.block_tokens() != self.block_tokens || live.blocks() == 0 {
            return None;
        }
        let cap = (live
            .tokens()
            .saturating_sub(1)
            .saturating_sub(min_suffix_tokens)
            / self.block_tokens)
            .min(live.max_hit_blocks());
        if cap == 0 {
            return None;
        }
        let domain = live.domain();
        let live_hashes = live.hashes();
        let root_idx = *self.roots.get(&domain)?;
        let mut cur = root_idx;
        let mut depth = 0usize;
        let mut matched_node: Option<(u32, usize)> = None;
        while depth < cap {
            let Some(child_idx) = self.radix_nodes[cur as usize]
                .children
                .get(&live_hashes[depth])
            else {
                break;
            };
            let child = &self.radix_nodes[child_idx as usize];
            let child_end = child.end_block as usize;
            let max_edge_end = child_end.min(cap);
            let rep_id = child.best.expect("live radix child has best rank").2;
            let edge_hashes = self.entries[&rep_id].chain.hashes();
            if edge_hashes[max_edge_end - 1] == live_hashes[max_edge_end - 1] {
                matched_node = Some((child_idx, max_edge_end));
                if max_edge_end == cap {
                    break;
                }
                cur = child_idx;
                depth = child_end;
            } else {
                let mut lo = depth + 1;
                let mut hi = max_edge_end - 1;
                while lo < hi {
                    let mid = lo + ((hi - lo) >> 1);
                    if edge_hashes[mid] == live_hashes[mid] {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                matched_node = Some((child_idx, lo));
                break;
            }
        }
        let (win_node, blocks) = matched_node?;
        let id = self.radix_nodes[win_node as usize].best?.2;
        self.clock = self.clock.saturating_add(1);
        let clock = self.clock;
        let (pages, entry_tokens, entry_node, entry_seq) = {
            let entry = self
                .entries
                .get_mut(&id)
                .expect("radix best id is resident");
            let old_used = entry.last_used;
            entry.last_used = clock;
            if self.budget_tokens.is_some() && entry.pins == 0 {
                self.lru_unpinned.remove(&(old_used, entry.seq, id));
                self.lru_unpinned.insert((clock, entry.seq, id));
            }
            (entry.pages, entry.tokens, entry.node, entry.seq)
        };
        self.radix_propagate_up(entry_node, (clock, entry_seq, id));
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
        let updated = if let Some(entry) = self.entries.get_mut(&id) {
            let old_used = entry.last_used;
            entry.last_used = clock;
            if self.budget_tokens.is_some() && entry.pins == 0 {
                self.lru_unpinned.remove(&(old_used, entry.seq, id));
                self.lru_unpinned.insert((clock, entry.seq, id));
            }
            Some((entry.node, entry.seq))
        } else {
            None
        };
        if let Some((node, seq)) = updated {
            self.radix_propagate_up(node, (clock, seq, id));
            true
        } else {
            false
        }
    }

    /// Pin an entry so capacity eviction cannot take it.
    pub fn pin(&mut self, id: u64) -> bool {
        if let Some(entry) = self.entries.get_mut(&id) {
            if entry.pins == 0 && self.budget_tokens.is_some() {
                self.lru_unpinned.remove(&(entry.last_used, entry.seq, id));
            }
            entry.pins = entry.pins.saturating_add(1);
            true
        } else {
            false
        }
    }

    /// Release one pin. Returns whether the entry exists.
    pub fn unpin(&mut self, id: u64) -> bool {
        if let Some(entry) = self.entries.get_mut(&id) {
            if entry.pins > 0 {
                entry.pins -= 1;
                if entry.pins == 0 && self.budget_tokens.is_some() {
                    self.lru_unpinned.insert((entry.last_used, entry.seq, id));
                }
            }
            true
        } else {
            false
        }
    }

    /// Remove one entry. Returns the token charge that was released.
    pub fn remove(&mut self, id: u64) -> Option<usize> {
        let removed = self.remove_entry_indexed(id)?;
        Some(removed.tokens)
    }

    /// Remove every entry and return their ids in ascending order.
    pub fn clear(&mut self) -> Vec<u64> {
        let mut ids: Vec<u64> = self.entries.keys().copied().collect();
        ids.sort_unstable();
        self.entries.clear();
        self.lru_unpinned.clear();
        self.roots.clear();
        self.radix_nodes.clear();
        self.free_nodes.clear();
        self.child_counts.clear();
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
        self.child_counts.get(&id).copied().unwrap_or(0)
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

    fn assert_fresh(chain: &BlockChain, tokens: &[u32], hashed: usize) {
        let mut fresh = BlockChain::new(BLOCK, domain(9), tokens);
        assert_eq!(fresh.hashed_blocks(), tokens.len() / BLOCK);
        fresh.hashed_blocks = hashed;
        assert_eq!(chain, &fresh);
    }

    #[test]
    fn extend_from_prefix_uses_only_saved_full_digests() {
        let stride = CHECKPOINT_BLOCKS * BLOCK;
        let tokens = ids(0..(2 * stride + 3 * BLOCK + 1) as u32);
        let base = BlockChain::new(BLOCK, domain(9), &tokens);
        assert_eq!(base.checkpoint_halves.len(), 2);
        assert_eq!(std::mem::size_of_val(&base.checkpoint_halves[..]), 2 * 16);
        for (matched, covered) in [
            (0, 0),
            (BLOCK - 1, 0),
            (stride - 1, 0),
            (stride, stride),
            (2 * stride - 1, stride),
            (2 * stride, 2 * stride),
            (base.covered_tokens() - 1, 2 * stride),
            (base.covered_tokens(), base.covered_tokens()),
            (base.tokens(), base.covered_tokens()),
        ] {
            assert_eq!(base.resumable_tokens(matched), covered);
            let shorter = &tokens[..matched];
            let fork = base.extend_from_prefix(shorter, matched).unwrap();
            assert_fresh(&fork, shorter, (matched - covered) / BLOCK);
        }
        assert_eq!(base.resumable_tokens(usize::MAX), base.covered_tokens());
        assert!(base.extend_from_prefix(&tokens, usize::MAX).is_none());

        let short = BlockChain::new(BLOCK, domain(9), &tokens[..2 * BLOCK + 1]);
        assert_eq!(short.resumable_tokens(2 * BLOCK - 1), 0);
        assert_eq!(short.resumable_tokens(2 * BLOCK), 2 * BLOCK);
        let partial = BlockChain::new(BLOCK, domain(9), &tokens[..BLOCK - 1]);
        assert_eq!(partial.resumable_tokens(usize::MAX), 0);
    }

    #[test]
    fn extend_from_prefix_can_fork_again_across_divergences() {
        let stride = CHECKPOINT_BLOCKS * BLOCK;
        let mut tokens = ids(0..(4 * stride + BLOCK + 1) as u32);
        let mut chain = BlockChain::new(BLOCK, domain(9), &tokens[..3 * stride + 1]);
        // Cross a newly appended checkpoint; then fork *before* that one,
        // using a checkpoint inherited through the preceding fork.
        for (mismatch, restart) in [
            (stride + BLOCK - 1, stride),
            (3 * stride + 1, 3 * stride),
            (2 * stride + BLOCK, 2 * stride),
        ] {
            tokens[mismatch] ^= 0x8000_0000;
            assert_eq!(chain.resumable_tokens(mismatch), restart);
            chain = chain.extend_from_prefix(&tokens, mismatch).unwrap();
            assert_fresh(&chain, &tokens, (tokens.len() - restart) / BLOCK);
        }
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
    fn a_non_block_aligned_suffix_margin_keeps_the_longest_legal_hit() {
        // Exact multiple: 20 tokens = 5 blocks, base max hit leaves one block
        // (4 tokens). Margins 1..=3 still fit in that suffix, so the hit stays
        // at 4 blocks; margin 4 needs 5 tokens and drops one block.
        let mut exact = index(None);
        exact.insert(1, chain(&ids(0..20), 1), 5, false).unwrap();
        let exact_live = BlockChain::new(BLOCK, domain(1), &ids(0..20));
        for margin in 0..=3 {
            assert_eq!(
                exact.match_longest(&exact_live, margin).unwrap().blocks,
                4,
                "exact multiple margin {margin}"
            );
        }
        assert_eq!(exact.match_longest(&exact_live, 4).unwrap().blocks, 3);

        // Partial tail: 34 tokens = 8 whole blocks + 2 tail tokens. The base
        // hit leaves those 2 tokens; a margin of 1 still fits, while margin 2
        // needs at least 3 suffix tokens and drops to 7 blocks (6 tokens).
        let mut partial = index(None);
        partial.insert(1, chain(&ids(0..34), 1), 8, false).unwrap();
        let partial_live = BlockChain::new(BLOCK, domain(1), &ids(0..34));
        assert_eq!(partial.match_longest(&partial_live, 0).unwrap().blocks, 8);
        assert_eq!(partial.match_longest(&partial_live, 1).unwrap().blocks, 8);
        assert_eq!(partial.match_longest(&partial_live, 2).unwrap().blocks, 7);

        // Truncated chain (`hashes.len() < tokens / block_tokens`) stays bounded
        // by `live.max_hit_blocks()` and never panics out-of-bounds.
        let mut truncated = BlockChain::new(BLOCK, domain(1), &[]);
        truncated.append_whole_blocks_from_pair(&ids(0..20), &ids(20..34), 3);
        assert_eq!(truncated.blocks(), 3);
        assert_eq!(truncated.tokens(), 34);
        assert_eq!(partial.match_longest(&truncated, 1).unwrap().blocks, 3);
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

    #[test]
    fn match_longest_cumulative_probe_matches_naive_oracle_across_tie_breaks() {
        let block = 4usize;
        let dom_a = domain(0xaa);
        let dom_b = domain(0xbb);
        let base: Vec<u32> = (0..32 * block as u32).collect();

        // Build 36 chains across two domains with varied divergence depths and
        // intentional exact duplicates to stress `(matched, last_used, seq)` ties.
        let mut entries: Vec<(u64, Arc<BlockChain>, u32, u64)> = Vec::new();
        for i in 0..36u64 {
            let mut toks = base.clone();
            let div_block = ((i as usize) * 5) % 32;
            toks[div_block * block] = 0x1000 + (i as u32 / 3);
            let dom = if i % 9 == 0 { dom_b } else { dom_a };
            let len_blocks = 4 + ((i as usize) * 7) % 29;
            toks.truncate(len_blocks * block);
            let chain = Arc::new(BlockChain::new(block, dom, &toks));
            entries.push((100 + i, chain, len_blocks as u32, (i * 13) % 11));
        }

        let mut index = SessionIndex::new(block, Some(100_000));
        for (id, chain, pages, used) in &entries {
            index
                .insert_resident(*id, Arc::clone(chain), *pages, false, *used)
                .unwrap();
        }

        // Verify binary-search `common_blocks` against linear scan on all pairs.
        for (_, a, _, _) in &entries {
            for (_, b, _, _) in &entries {
                let linear = if a.block_tokens() != b.block_tokens() || a.domain() != b.domain() {
                    0
                } else {
                    a.hashes()
                        .iter()
                        .zip(b.hashes())
                        .take_while(|(l, r)| l == r)
                        .count()
                };
                assert_eq!(a.common_blocks(b), linear);
            }
        }

        // Query across varied divergence depths and suffix margins.
        for q in 0..40usize {
            let mut toks = base.clone();
            let div = (q * 3) % 32;
            toks[div * block] = 0x1000 + (q as u32 % 12);
            if q % 2 == 1 {
                toks.push(999_999);
            }
            let live = BlockChain::new(block, dom_a, &toks);
            let margin = q % 9;
            let cap = (live.tokens().saturating_sub(1).saturating_sub(margin) / block)
                .min(live.max_hit_blocks());

            // Compute naive oracle using current index clocks/seqs before mutation.
            let mut oracle: Option<(u64, usize, u64, u64, u32, usize)> = None;
            for (id, entry) in &index.entries {
                let matched = if entry.chain.domain() != live.domain() {
                    0
                } else {
                    entry
                        .chain
                        .hashes()
                        .iter()
                        .zip(live.hashes())
                        .take_while(|(l, r)| l == r)
                        .count()
                        .min(cap)
                };
                if matched == 0 {
                    continue;
                }
                let cand = (
                    *id,
                    matched,
                    entry.last_used,
                    entry.seq,
                    entry.pages,
                    entry.tokens,
                );
                if oracle.is_none_or(|cur| (cand.1, cand.2, cand.3) > (cur.1, cur.2, cur.3)) {
                    oracle = Some(cand);
                }
            }
            let got = index.match_longest(&live, margin);
            match (got, oracle) {
                (Some(h), Some((id, blocks, _, _, pages, entry_tokens))) => {
                    assert_eq!(
                        (h.id, h.blocks, h.tokens, h.pages, h.entry_tokens),
                        (id, blocks, blocks * block, pages, entry_tokens),
                        "query {q} margin {margin}"
                    );
                }
                (None, None) => {}
                (g, o) => panic!("query {q} mismatch: got={g:?}, oracle={o:?}"),
            }
        }
    }

    #[test]
    fn indexed_session_index_preserves_lru_pins_replace_and_child_counts() {
        let dom = [0x22u8; 32];
        let chain = |seed: u32, len: usize| {
            let toks: Vec<u32> = (0..len as u32).map(|k| seed * 1000 + k).collect();
            Arc::new(BlockChain::new(128, dom, &toks))
        };
        let mut idx = SessionIndex::new(128, Some(3 * 128));
        assert!(idx
            .insert(1, chain(1, 128), 2, false)
            .unwrap()
            .evicted
            .is_empty());
        assert!(idx
            .insert(2, chain(2, 128), 2, false)
            .unwrap()
            .evicted
            .is_empty());
        assert!(idx
            .insert(3, chain(3, 128), 2, false)
            .unwrap()
            .evicted
            .is_empty());

        // Pin id 1, touch id 2 -> id 3 becomes LRU unpinned victim.
        assert!(idx.pin(1));
        assert!(idx.touch(2));
        let ins4 = idx.insert(4, chain(4, 128), 2, false).unwrap();
        assert_eq!(ins4.evicted, vec![3]);
        assert!(idx.entry_tokens(3).is_none());

        // Pin 2 and 4 too -> AllPinned must leave index untouched.
        assert!(idx.pin(2));
        assert!(idx.pin(4));
        assert_eq!(
            idx.insert(5, chain(5, 128), 2, false),
            Err(IndexError::AllPinned)
        );
        assert_eq!(idx.len(), 3);
        assert_eq!(idx.tokens_used(), 3 * 128);

        // Replacing pinned id 1 with same-size chain succeeds without evicting 1.
        let rep = idx.insert(1, chain(10, 128), 2, true).unwrap();
        assert!(rep.evicted.is_empty());
        // Old first block for seed 1 must no longer match; seed 10 must match.
        let q_old = BlockChain::new(128, dom, &(0..130u32).map(|k| 1000 + k).collect::<Vec<_>>());
        let q_new = BlockChain::new(
            128,
            dom,
            &(0..130u32).map(|k| 10_000 + k).collect::<Vec<_>>(),
        );
        assert!(idx.match_longest(&q_old, 0).is_none());
        assert_eq!(idx.match_longest(&q_new, 0).unwrap().id, 1);

        // Unpin id 1 -> becomes evictable again.
        assert!(idx.unpin(1));
        let ins5 = idx.insert(5, chain(5, 128), 2, false).unwrap();
        assert_eq!(ins5.evicted, vec![1]);

        // Parent/children accounting via insert_resident_child, remove, and clear.
        let mut tree = SessionIndex::new(128, None);
        tree.insert_resident(10, chain(10, 128), 2, false, 1)
            .unwrap();
        tree.insert_resident_child(11, 10, chain(11, 128), 2, false, 2)
            .unwrap();
        tree.insert_resident_child(12, 10, chain(12, 128), 2, false, 3)
            .unwrap();
        assert_eq!(tree.children(10), 2);
        assert_eq!(tree.remove(11), Some(128));
        assert_eq!(tree.children(10), 1);
        let cleared = tree.clear();
        assert_eq!(cleared, vec![10, 12]);
        assert_eq!(tree.children(10), 0);
    }

    #[test]
    fn append_whole_blocks_from_pair_matches_concat_across_split_boundaries() {
        let dom = [0u8; 32];
        for block_tokens in [1usize, 16, 128] {
            for split in [0usize, 1, block_tokens - 1, block_tokens, block_tokens + 7] {
                let total = block_tokens * 10 + 11;
                let all: Vec<u32> = (0..total as u32)
                    .map(|i| i.wrapping_mul(2654435761) ^ 0x5a5a_1234)
                    .collect();
                let split = split.min(all.len());
                let first = &all[..split];
                let second_full = &all[split..];

                let mut inc = BlockChain::new(block_tokens, dom, &[]);
                // Grow `second` step-by-step, checking zero hashing between block boundaries
                // and exact 1-block hashing on crossing, plus `max_blocks` capping.
                for second_len in 0..=second_full.len() {
                    let second = &second_full[..second_len];
                    let before_blocks = inc.blocks();
                    let before_hashed = inc.hashed_blocks();
                    let target_blocks = (first.len() + second.len()) / block_tokens;
                    inc.append_whole_blocks_from_pair(first, second, usize::MAX);
                    assert_eq!(inc.blocks(), target_blocks);
                    assert_eq!(
                        inc.hashed_blocks() - before_hashed,
                        target_blocks - before_blocks
                    );
                }
                let expected = BlockChain::new(block_tokens, dom, &all);
                assert_eq!(inc.hashes(), expected.hashes());
                assert_eq!(inc.checkpoint_halves, expected.checkpoint_halves);
                assert_eq!(inc.last_digest, expected.last_digest);
                assert_eq!(inc.tokens(), expected.tokens());

                // Also verify `max_blocks` caps incremental hashing cleanly and resumes later.
                let mut capped = BlockChain::new(block_tokens, dom, &[]);
                capped.append_whole_blocks_from_pair(first, second_full, 3);
                assert_eq!(capped.blocks(), 3);
                assert_eq!(capped.hashed_blocks(), 3);
                assert_eq!(capped.hashes(), &expected.hashes()[..3]);
                capped.append_whole_blocks_from_pair(first, second_full, usize::MAX);
                assert_eq!(capped.hashes(), expected.hashes());
                assert_eq!(capped.hashed_blocks(), expected.blocks());
            }
        }
    }

    #[test]
    fn longest_matching_resumable_prefix_proves_exact_matches_and_rejects_interior_mutations() {
        const PAGE: usize = 128;
        let dom = [0x42u8; 32];
        // 40 blocks (5,120 tokens) -> checkpoints at 8, 16, 24, 32, 40 blocks.
        let source: Vec<u32> = (0..(40 * PAGE + 17) as u32)
            .map(|i| i.wrapping_mul(31) ^ 0x1234_5678)
            .collect();
        let chain = BlockChain::new(PAGE, dom, &source);

        // 1. Exact full continuation matches all 40 blocks (5,120 tokens).
        let mut ext = source.clone();
        ext.extend(0..500u32);
        assert_eq!(
            chain.longest_matching_resumable_prefix(&ext, &source, ext.len(), 0),
            Some(40 * PAGE)
        );

        // 2. Sibling diverging at block 27 (between checkpoints 24 and 32)
        //    reuses checkpoint 24 (3,072 tokens) and produces byte-exact chain.
        let mut sibling = source.clone();
        sibling[27 * PAGE + 5] ^= 1;
        let cp = chain
            .longest_matching_resumable_prefix(&sibling, &source, sibling.len(), 0)
            .expect("checkpoint 24 must match");
        assert_eq!(cp, 24 * PAGE);
        let extended = chain.extend_from_prefix(&sibling, cp).unwrap();
        let oracle = BlockChain::new(PAGE, dom, &sibling);
        assert_eq!(extended.hashes(), oracle.hashes());
        assert_eq!(extended.hashed_blocks(), 40 - 24);

        // 3. Floor >= 24*PAGE rejects sibling whose longest checkpoint is 24*PAGE.
        assert_eq!(
            chain.longest_matching_resumable_prefix(&sibling, &source, sibling.len(), 24 * PAGE),
            None
        );

        // 4. Interior single-token mutation inside first checkpoint (block 3)
        //    with identical first & checkpoint-boundary tokens MUST return None.
        let mut mut_early = source.clone();
        mut_early[3 * PAGE + 9] ^= 0x8000;
        assert_eq!(
            chain.longest_matching_resumable_prefix(&mut_early, &source, mut_early.len(), 0),
            None
        );

        // 5. Interior single-token mutation inside block 11 (between cp 8 and cp 16)
        //    with matching tail MUST stop at cp 8 (1,024 tokens), never claim cp 16+.
        let mut mut_mid = source.clone();
        mut_mid[11 * PAGE + 13] ^= 0x8000;
        let cp_mid = chain
            .longest_matching_resumable_prefix(&mut_mid, &source, mut_mid.len(), 0)
            .expect("checkpoint 8 must match");
        assert_eq!(cp_mid, 8 * PAGE);
        let extended_mid = chain.extend_from_prefix(&mut_mid, cp_mid).unwrap();
        assert_eq!(
            extended_mid.hashes(),
            BlockChain::new(PAGE, dom, &mut_mid).hashes()
        );
    }

    #[test]
    #[ignore = "CPU microbenchmark for SessionIndex shared-prefix scaling and BlockChain hashing"]
    fn session_index_and_blockchain_bench() {
        use std::time::Instant;

        const PAGE: usize = 128;
        const SYS_BLOCKS: usize = 16;
        const TURNS_PER_CONV: usize = 16;
        const QUERIES: usize = 512;
        let dom = [0x33u8; 32];

        // 1. BlockChain::new throughput over 128-block (16,384-token) prompts.
        let bench_tokens: Vec<u32> = (0..(128 * PAGE) as u32)
            .map(|i| i.wrapping_mul(2_654_435_761) ^ 0x5a5a_1234)
            .collect();
        let mut hash_sink = 0u8;
        let t_hash = Instant::now();
        for rep in 0..200usize {
            let mut toks = bench_tokens.clone();
            toks[0] = rep as u32;
            let bc = BlockChain::new(PAGE, dom, &toks);
            hash_sink ^= bc.hashes().last().unwrap()[0];
        }
        let hash_ns_per_block = t_hash.elapsed().as_nanos() as f64 / (200.0 * 128.0);
        println!(
            "BLOCKCHAIN_BENCH blocks_per_prompt=128 ns_per_block={hash_ns_per_block:.2} sink={hash_sink}"
        );

        // 2. SessionIndex scaling under a shared 16-block system prompt across
        //    `N = 100, 1_000, 5_000, 20_000` checkpoints.
        let sys_tokens: Vec<u32> = (0..(SYS_BLOCKS * PAGE) as u32)
            .map(|i| i.wrapping_mul(31) ^ 0x1111_2222)
            .collect();
        let sys_chain = BlockChain::new(PAGE, dom, &sys_tokens);

        for &n in &[100usize, 1_000, 5_000, 20_000] {
            let mut chains: Vec<(u64, Arc<BlockChain>, u32, u64)> = Vec::with_capacity(n);
            let convs = n.div_ceil(TURNS_PER_CONV);
            let mut id = 1u64;
            'outer: for conv in 0..convs {
                let mut toks = sys_tokens.clone();
                let mut cur = sys_chain.clone();
                for turn in 0..TURNS_PER_CONV {
                    for k in 0..PAGE {
                        toks.push(
                            0x8000_0000 | ((conv as u32) << 12) | ((turn as u32) << 8) | (k as u32),
                        );
                    }
                    cur = cur.extend(&toks).expect("extend conversation chain");
                    let blocks = cur.blocks() as u32;
                    chains.push((id, Arc::new(cur.clone()), blocks, id));
                    id += 1;
                    if chains.len() == n {
                        break 'outer;
                    }
                }
            }

            let t_build = Instant::now();
            let mut idx = SessionIndex::new(PAGE, None);
            for (cid, chain, pages, used) in &chains {
                idx.insert_resident(*cid, Arc::clone(chain), *pages, false, *used)
                    .unwrap();
            }
            let build_us = t_build.elapsed().as_secs_f64() * 1e6;

            // Prepare deep-hit queries (continuing existing leaf checkpoints) and
            // shared-system-only queries (diverging right after `SYS_BLOCKS`).
            let mut hit_queries = Vec::with_capacity(QUERIES);
            let mut sys_queries = Vec::with_capacity(QUERIES);
            for q in 0..QUERIES {
                let (_, ref base_chain, _, _) = chains[(q * 97) % chains.len()];
                let mut h_toks = sys_tokens.clone();
                let conv = ((q * 97) % chains.len()) / TURNS_PER_CONV;
                let turn_cnt = ((q * 97) % chains.len()) % TURNS_PER_CONV + 1;
                for turn in 0..turn_cnt {
                    for k in 0..PAGE {
                        h_toks.push(
                            0x8000_0000 | ((conv as u32) << 12) | ((turn as u32) << 8) | (k as u32),
                        );
                    }
                }
                h_toks.push(0xdead_beef);
                let live_hit = base_chain.extend(&h_toks).expect("extend hit query");
                hit_queries.push(live_hit);

                let mut s_toks = sys_tokens.clone();
                for k in 0..(PAGE + 1) {
                    s_toks.push(0x4000_0000 | ((q as u32) << 10) | (k as u32));
                }
                let live_sys = sys_chain.extend(&s_toks).expect("extend sys query");
                sys_queries.push(live_sys);
            }

            let mut hit_blocks = 0usize;
            let t_hit = Instant::now();
            for q in &hit_queries {
                hit_blocks += idx.match_longest(q, 0).expect("deep hit").blocks;
            }
            let hit_ns = t_hit.elapsed().as_nanos() as f64 / QUERIES as f64;

            let mut sys_blocks = 0usize;
            let t_sys = Instant::now();
            for q in &sys_queries {
                sys_blocks += idx.match_longest(q, 0).expect("system hit").blocks;
            }
            let sys_ns = t_sys.elapsed().as_nanos() as f64 / QUERIES as f64;

            println!(
                "SESSION_INDEX_BENCH n={n} build_us={build_us:.1} deep_hit_ns={hit_ns:.1} sys_prefix_ns={sys_ns:.1} checksum=({hit_blocks},{sys_blocks})"
            );
        }
    }

    #[test]
    fn session_index_radix_tree_matches_reference_oracle() {
        use std::collections::BTreeMap;

        const BLK: usize = 4;
        const OPS: usize = 10_000;
        const BUDGET: usize = 240;

        #[derive(Clone)]
        struct OracleEntry {
            chain: Arc<BlockChain>,
            pages: u32,
            last_used: u64,
            seq: u64,
            pins: u32,
            parent: Option<u64>,
        }

        // Pre-generate a pool of 48 chains across 2 domains with shared system
        // prefixes, mid-edge divergences, strict prefix/extension pairs, and
        // exact duplicates to exercise every radix-tree split and merge path.
        let domains = [domain(0x11), domain(0x22)];
        let mut pool: Vec<Arc<BlockChain>> = Vec::with_capacity(48);
        for i in 0..48usize {
            let dom = domains[i % 2];
            let branch_a = (i / 2) % 3;
            let branch_b = (i / 6) % 4;
            let blocks = 1 + (i % 10);
            let mut toks = Vec::with_capacity(blocks * BLK + (i % 2));
            for b in 0..blocks {
                let tag = if b < 2 {
                    100
                } else if b < 5 {
                    200 + branch_a as u32
                } else if b < 8 {
                    300 + branch_b as u32
                } else {
                    400 + (i as u32 / 2)
                };
                for k in 0..BLK {
                    toks.push(tag * 100 + (b * BLK + k) as u32);
                }
            }
            if i % 3 == 1 {
                toks.push(999_999);
            }
            pool.push(Arc::new(BlockChain::new(BLK, dom, &toks)));
        }

        let mut idx = SessionIndex::new(BLK, Some(BUDGET));
        let mut oracle: BTreeMap<u64, OracleEntry> = BTreeMap::new();
        let mut clock = 0u64;
        let mut next_seq = 0u64;
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next_u64 = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };

        for step in 0..OPS {
            let op = next_u64() % 100;
            if op < 30 {
                // insert (budget-enforcing) or insert_resident(_child)
                let id = 1 + (next_u64() % 24);
                let chain = Arc::clone(&pool[(next_u64() as usize) % pool.len()]);
                let pages = chain.blocks() as u32;
                let pinned = next_u64() % 5 == 0;
                let tokens = chain.tokens();
                if op < 20 {
                    let got = idx.insert(id, Arc::clone(&chain), pages, pinned);
                    let used: usize = oracle.values().map(|e| e.chain.tokens()).sum();
                    let old = oracle.get(&id).map_or(0, |e| e.chain.tokens());
                    let mut projected = used.saturating_sub(old).saturating_add(tokens);
                    let mut victims = Vec::new();
                    if projected > BUDGET {
                        let mut cands: Vec<(u64, u64, u64)> = oracle
                            .iter()
                            .filter(|(&cid, e)| cid != id && e.pins == 0)
                            .map(|(&cid, e)| (e.last_used, e.seq, cid))
                            .collect();
                        cands.sort_unstable();
                        for (_, _, cid) in cands {
                            if projected <= BUDGET {
                                break;
                            }
                            projected = projected.saturating_sub(oracle[&cid].chain.tokens());
                            victims.push(cid);
                        }
                    }
                    if projected > BUDGET {
                        assert_eq!(got, Err(IndexError::AllPinned), "step {step}");
                    } else {
                        for &v in &victims {
                            oracle.remove(&v);
                        }
                        oracle.remove(&id);
                        clock += 1;
                        next_seq += 1;
                        oracle.insert(
                            id,
                            OracleEntry {
                                chain,
                                pages,
                                last_used: clock,
                                seq: next_seq,
                                pins: u32::from(pinned),
                                parent: None,
                            },
                        );
                        assert_eq!(
                            got,
                            Ok(Inserted {
                                evicted: victims,
                                tokens,
                            }),
                            "step {step}"
                        );
                    }
                } else {
                    let custom_clock = next_u64() % (clock + 5);
                    let parent = (next_u64() % 2 == 0).then_some(1 + (next_u64() % 24));
                    let got = match parent {
                        Some(p) => idx.insert_resident_child(
                            id,
                            p,
                            Arc::clone(&chain),
                            pages,
                            pinned,
                            custom_clock,
                        ),
                        None => {
                            idx.insert_resident(id, Arc::clone(&chain), pages, pinned, custom_clock)
                        }
                    };
                    oracle.remove(&id);
                    clock = clock.saturating_add(1).max(custom_clock);
                    next_seq += 1;
                    oracle.insert(
                        id,
                        OracleEntry {
                            chain,
                            pages,
                            last_used: custom_clock,
                            seq: next_seq,
                            pins: u32::from(pinned),
                            parent,
                        },
                    );
                    assert_eq!(
                        got,
                        Ok(Inserted {
                            evicted: Vec::new(),
                            tokens,
                        }),
                        "step {step}"
                    );
                }
            } else if op < 65 {
                let query = &pool[(next_u64() as usize) % pool.len()];
                let margin = (next_u64() as usize) % (4 * BLK);
                let cap = (query.tokens().saturating_sub(1).saturating_sub(margin) / BLK)
                    .min(query.max_hit_blocks());
                let mut best: Option<(u64, usize, u64, u64, u32, usize)> = None;
                if cap > 0 {
                    for (&cid, entry) in &oracle {
                        let matched = entry.chain.common_blocks(query).min(cap);
                        if matched == 0 {
                            continue;
                        }
                        let cand = (
                            cid,
                            matched,
                            entry.last_used,
                            entry.seq,
                            entry.pages,
                            entry.chain.tokens(),
                        );
                        if best.is_none_or(|cur| (cand.1, cand.2, cand.3) > (cur.1, cur.2, cur.3)) {
                            best = Some(cand);
                        }
                    }
                }
                let got = idx.match_longest(query, margin);
                match (got, best) {
                    (Some(h), Some((cid, blocks, _, _, pages, entry_tokens))) => {
                        clock += 1;
                        oracle.get_mut(&cid).unwrap().last_used = clock;
                        assert_eq!(
                            h,
                            Hit {
                                id: cid,
                                blocks,
                                tokens: blocks * BLK,
                                pages,
                                entry_tokens,
                            },
                            "step {step} margin {margin}"
                        );
                    }
                    (None, None) => {}
                    (g, o) => panic!("step {step} match mismatch: got={g:?}, oracle={o:?}"),
                }
            } else if op < 75 {
                let id = 1 + (next_u64() % 24);
                let got = idx.touch(id);
                clock += 1;
                let want = if let Some(entry) = oracle.get_mut(&id) {
                    entry.last_used = clock;
                    true
                } else {
                    false
                };
                assert_eq!(got, want, "step {step} touch {id}");
            } else if op < 83 {
                let id = 1 + (next_u64() % 24);
                let got = idx.pin(id);
                let want = if let Some(entry) = oracle.get_mut(&id) {
                    entry.pins = entry.pins.saturating_add(1);
                    true
                } else {
                    false
                };
                assert_eq!(got, want, "step {step} pin {id}");
            } else if op < 91 {
                let id = 1 + (next_u64() % 24);
                let got = idx.unpin(id);
                let want = if let Some(entry) = oracle.get_mut(&id) {
                    entry.pins = entry.pins.saturating_sub(1);
                    true
                } else {
                    false
                };
                assert_eq!(got, want, "step {step} unpin {id}");
            } else if op < 98 {
                let id = 1 + (next_u64() % 24);
                let got = idx.remove(id);
                let want = oracle.remove(&id).map(|e| e.chain.tokens());
                assert_eq!(got, want, "step {step} remove {id}");
            } else {
                let got = idx.clear();
                let want: Vec<u64> = oracle.keys().copied().collect();
                oracle.clear();
                assert_eq!(got, want, "step {step} clear");
                assert!(idx.roots.is_empty(), "step {step} clear leaves empty roots");
            }

            assert_eq!(idx.len(), oracle.len(), "step {step} len");
            let oracle_tokens: usize = oracle.values().map(|e| e.chain.tokens()).sum();
            assert_eq!(idx.tokens_used(), oracle_tokens, "step {step} tokens_used");
            if step % 250 == 0 {
                for id in 1..=24u64 {
                    let want_children = oracle.values().filter(|e| e.parent == Some(id)).count();
                    assert_eq!(
                        idx.children(id),
                        want_children,
                        "step {step} children({id})"
                    );
                }
            }
        }
    }
}
