//! Incremental block-digest cache for live dual-mode serving (`david/ember#998`).
//!
//! Every dual-mode step boundary (`build_dual_mode_report`) reports each rank's
//! resident `cached_blocks` set and every live lane's whole-block `block_digests`
//! under the dual-mode zero domain (`[0u8; 32]`), and `sync_parked_checkpoints`
//! publishes resident checkpoints to `DualModeWorldState`. Re-hashing all
//! cached prefixes and all live lanes from token 0 on every decode round costs
//! tens of milliseconds of host CPU per round at long context (`C16..C64` ×
//! `8k..32k` tokens).
//!
//! [`DualModeDigestCache`] preserves byte-identical `[0u8; 32]` block digests,
//! first-entry-wins `lookup_cached_block_page` resolution, and parked-checkpoint
//! registration while reducing steady decode rounds to:
//! * **0 SHA-256 hashes, 0 token copies, and 0 `BTreeSet` clones** when
//!   `self.cached` and a lane's whole-block count have not advanced;
//! * **O(1) incremental hashing** (only the newly crossed block, streaming
//!   directly across `(lane.ids, lane.out)` with zero heap concatenation) on a
//!   block-boundary crossing; and
//! * **O(1) hash lookup** for `lookup_cached_block_page` during Phase-1 P2P
//!   mirroring and burst-and-return checkpoint hydration.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

use crate::dual_mode::p2p_transfer::PeerStateRowSource;
use crate::dual_mode::peer_block_cache::DualModePeerBlockCache;
use crate::dual_mode::runtime::DualModeWorldState;
use crate::prefix_cache::StateArm;
use crate::serve::CachedPrefix;
use crate::session_cache::{BlockChain, BlockDigest};

/// Publication disposition for one resident `CachedPrefix` entry's snapshot slot
/// when syncing into `ParkedCheckpointStore`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum SnapshotPublishDisposition {
    /// Omit from `ParkedCheckpointStore` (e.g. unsettled or unbacked virtual slot).
    Skip,
    /// Publish without a snapshot row (whole-block-only legacy/test entry).
    NonSnapshot,
    /// Publish with its unique per-rank `entry.slot` key and backing row source.
    Snapshot(PeerStateRowSource),
}

/// Fast zero-`unsafe` hasher specialized for 16-byte [`BlockDigest`] keys.
///
/// Live dual-mode block digests are already 128-bit SHA-256 prefixes, while
/// synthetic fallback digests vary in bytes `8..16`. Folding both 64-bit halves
/// into `self.0` with one 64-bit multiply-xorshift distributes both uniformly in
/// ~2 cycles instead of running SipHash-1-3 on every map probe, while preserving
/// any prior state hashed before a 16-byte slice (e.g. slice length prefixes or
/// composite keys).
///
/// Contract: internal non-cryptographic hasher for trusted SHA-256 / synthetic
/// block digests only (not DoS-resistant against attacker-chosen hash collisions).
#[derive(Default)]
struct BlockDigestHasher(u64);

impl BlockDigestHasher {
    const K1: u64 = 0x517c_c1b7_2722_0a95;
    const K2: u64 = 0x9e37_79b9_7f4a_7c15;

    #[inline]
    fn mix64(mut x: u64) -> u64 {
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }
}

impl Hasher for BlockDigestHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        if bytes.len() == 16 {
            let lo = u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            let hi = u64::from_le_bytes([
                bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14],
                bytes[15],
            ]);
            let h = (self.0 ^ lo).wrapping_mul(Self::K1);
            let h = (h ^ (h >> 30)).wrapping_mul(Self::K2);
            self.0 = (h ^ hi).wrapping_mul(Self::K1);
            return;
        }
        let mut h = self.0;
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            h = (h ^ word).wrapping_mul(Self::K1);
            h = (h ^ (h >> 30)).wrapping_mul(Self::K2);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            let tagged = u64::from_le_bytes(tail) ^ (rem.len() as u64).wrapping_mul(Self::K2);
            h = (h ^ tagged).wrapping_mul(Self::K1);
            h = (h ^ (h >> 30)).wrapping_mul(Self::K2);
        }
        self.0 = h;
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0 ^ (i as u64)).wrapping_mul(Self::K1);
    }

    #[inline]
    fn finish(&self) -> u64 {
        Self::mix64(self.0)
    }
}

/// Fast zero-`unsafe` non-cryptographic 64-bit FxHash for internal `u64` and
/// [`CachedEntrySig`] lookup tables (not exposed to untrusted external keys).
#[derive(Default)]
struct FxFastHasher(u64);

impl FxFastHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FxFastHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            self.mix(u64::from_ne_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]));
        }
        for &b in chunks.remainder() {
            self.mix(u64::from(b));
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

/// Internal non-cryptographic single-`BlockDigest` lookup map (never use for
/// untrusted external keys or multi-field composite keys; see [`BlockDigestHasher`]).
type DigestMap<V> = HashMap<BlockDigest, V, BuildHasherDefault<BlockDigestHasher>>;
/// Internal non-cryptographic single-`BlockDigest` set (same contract as [`DigestMap`]).
type DigestSet = HashSet<BlockDigest, BuildHasherDefault<BlockDigestHasher>>;
type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FxFastHasher>>;
type SyncKey = (CachedEntrySig, Option<PeerStateRowSource>);

/// Domain used by dual-mode block digests across all ranks and tests.
const DUAL_MODE_DIGEST_DOMAIN: [u8; 32] = [0u8; 32];

/// Token-only digests cannot distinguish image features behind identical
/// placeholder tokens. Apply the same filter before assigning or consuming
/// compact entry indices, including the Wide-only lookup fallback.
#[inline]
fn digest_eligible(entry: &CachedPrefix) -> bool {
    !entry.poisoned && !entry.row_reuse_inflight && entry.key.prefix.images.is_empty()
}

/// Compact inline fingerprint of one digest-eligible [`CachedPrefix`] entry.
///
/// Load-bearing invariant for the prefix-scan and zero-allocation exact-match
/// fast paths in [`DualModeDigestCache::refresh_entries`]: once published into
/// `serve/cache`, an entry's interior tokens and interior page IDs are never
/// mutated in place without changing at least one sampled field (`slot`, `seq`,
/// `tokens_len`, `tokens_ptr`, `first_token`, `last_token`, `page_base`,
/// `stored_pages`, `pages_len`, `first_page`, or `last_page`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CachedEntrySig {
    slot: i64,
    seq: u64,
    tokens_len: usize,
    tokens_ptr: usize,
    first_token: u32,
    last_token: u32,
    page_base: i64,
    stored_pages: usize,
    pages_len: usize,
    first_page: i32,
    last_page: i32,
    cache_salt: Option<crate::prefix_cache::CacheSalt>,
}

impl CachedEntrySig {
    fn of(entry: &CachedPrefix) -> Self {
        let tokens = &entry.key.prefix.tokens;
        Self {
            slot: entry.slot,
            seq: entry.seq,
            tokens_len: tokens.len(),
            tokens_ptr: tokens.as_ptr() as usize,
            first_token: tokens.first().copied().unwrap_or(0),
            last_token: tokens.last().copied().unwrap_or(0),
            page_base: entry.page_base,
            stored_pages: entry.stored_pages,
            pages_len: entry.pages.len(),
            first_page: entry.pages.first().copied().unwrap_or(0),
            last_page: entry.pages.last().copied().unwrap_or(0),
            cache_salt: entry.key.cache_salt(),
        }
    }

    /// True when two signatures name the exact same slot, sequence, token
    /// prefix, and page count, differing only in physical page IDs
    /// (`page_base`, `first_page`, `last_page`) after an in-place VMM tier
    /// migration.
    #[inline]
    fn same_token_identity(&self, other: &Self) -> bool {
        self.slot == other.slot
            && self.seq == other.seq
            && self.tokens_len == other.tokens_len
            && self.tokens_ptr == other.tokens_ptr
            && self.first_token == other.first_token
            && self.last_token == other.last_token
            && self.stored_pages == other.stored_pages
            && self.pages_len == other.pages_len
            && self.cache_salt == other.cache_salt
    }
}

/// Maximum number of unindexed `refresh_entries` deltas to buffer before
/// falling back to a single full index rebuild when `refresh_cached` is next
/// requested (`1` matches the single-mutation live Narrow cadence while keeping
/// Wide-mode memory strictly O(1) across hundreds of cache mutations).
const MAX_PENDING_INDEX_DELTAS: usize = 1;

/// Bound coalesced Wide appends to 32 KiB of entry indices on 64-bit hosts.
const MAX_COALESCED_TAIL_ENTRIES: usize = 4_096;

/// Maximum per-rank `cached_blocks` transition deltas buffered between
/// `refresh_cached_with_peer` calls before falling back to a single full merge.
const MAX_COMBINED_CACHED_DELTAS: usize = 4_096;

/// Resolve the live parent checkpoint `(tokens, chain)` for `parent_slot` when
/// its current signature still matches an already-hashed entry in `entries`.
fn find_parent_chain_in_entries<'a, 'b>(
    cached: &'a VecDeque<CachedPrefix>,
    parent_slot: i64,
    entries: &'b VecDeque<CachedEntryState>,
) -> Option<(&'a [u32], &'b BlockChain)> {
    let mut np_idx = 0usize;
    let mut found = None;
    for entry in cached {
        if !digest_eligible(entry) {
            continue;
        }
        if entry.slot == parent_slot {
            found = Some((np_idx, entry));
            break;
        }
        np_idx += 1;
    }
    let (idx, parent_entry) = found?;
    let parent_sig = CachedEntrySig::of(parent_entry);
    let chain = entries
        .get(idx)
        .filter(|s| s.sig == parent_sig)
        .or_else(|| entries.iter().find(|s| s.sig == parent_sig))
        .map(|s| &s.chain)?;
    Some((parent_entry.key.prefix.tokens.as_slice(), chain))
}

/// Lazily initialized `parent_slot -> (non_poisoned_idx, &CachedPrefix)` lookup
/// for multi-entry append batches in fast paths 1 and 3: stays zero-allocation
/// through the first two linked lookups (`K <= 2`, where two linear scans avoid
/// the map build+free overhead), and builds one O(N) first-match-wins map on
/// the 3rd linked lookup (`K >= 3`) so larger batches run in `O(N + K)` instead
/// of `O(K * N)`.
struct LazyParentSlotLookup<'a> {
    lookups: usize,
    by_slot: Option<FastMap<i64, (usize, &'a CachedPrefix)>>,
}

impl<'a> LazyParentSlotLookup<'a> {
    fn new() -> Self {
        Self {
            lookups: 0,
            by_slot: None,
        }
    }

    fn resolve<'b>(
        &mut self,
        cached: &'a VecDeque<CachedPrefix>,
        parent_slot: i64,
        entries: &'b VecDeque<CachedEntryState>,
    ) -> Option<(&'a [u32], &'b BlockChain)> {
        self.lookups += 1;
        if self.lookups <= 2 {
            return find_parent_chain_in_entries(cached, parent_slot, entries);
        }
        let by_slot = self.by_slot.get_or_insert_with(|| {
            let mut map: FastMap<i64, (usize, &'a CachedPrefix)> =
                FastMap::with_capacity_and_hasher(cached.len(), BuildHasherDefault::default());
            let mut np_idx = 0usize;
            for entry in cached {
                if !digest_eligible(entry) {
                    continue;
                }
                map.entry(entry.slot).or_insert((np_idx, entry));
                np_idx += 1;
            }
            map
        });
        let &(idx, parent_entry) = by_slot.get(&parent_slot)?;
        let parent_sig = CachedEntrySig::of(parent_entry);
        let chain = entries
            .get(idx)
            .filter(|s| s.sig == parent_sig)
            .or_else(|| entries.iter().find(|s| s.sig == parent_sig))
            .map(|s| &s.chain)?;
        Some((parent_entry.key.prefix.tokens.as_slice(), chain))
    }
}

/// Tight upper bound on distinct block digests across `entries` computed in
/// `O(N log B)` via cumulative-hash `common_blocks` against the first and
/// previous entries. Always `>= actual_unique`, so `rebuild_full_index` incurs
/// zero rehashes whenever `estimate_unique_blocks <= 131_072` (the pre-sizing
/// cap), while avoiding ~9× over-reservation on fresh shared-system workloads.
/// Every rebuild also keeps a floor of `self.digest_counts.len().min(131_072)`
/// to prevent repeated rehash churn when the working set refills, bounding the
/// retained map pair to at most `131_072` entries (~16.5 MiB across both
/// 262,144-bucket hashbrown tables: ~6.25 MiB for `digest_counts` plus ~10.25
/// MiB for `digest_to_page` with 24-byte `DigestPageEntry`) per epoch state.
fn estimate_unique_blocks(entries: &VecDeque<CachedEntryState>) -> usize {
    let mut iter = entries.iter().filter(|e| !e.chain.hashes().is_empty());
    let Some(first) = iter.next() else {
        return 0;
    };
    let first_chain = &first.chain;
    let mut est = first_chain.hashes().len();
    let mut prev_chain = first_chain;
    for entry in iter {
        let chain = &entry.chain;
        let len = chain.hashes().len();
        let shared_first = first_chain.common_blocks(chain);
        let shared_prev = if std::ptr::eq(prev_chain, first_chain) {
            shared_first
        } else {
            prev_chain.common_blocks(chain)
        };
        est = est.saturating_add(len.saturating_sub(shared_first.max(shared_prev)));
        prev_chain = chain;
    }
    est
}

/// Resolve the live parent checkpoint `(tokens, chain)` for `parent_slot` when
/// its current signature still matches an already-hashed entry in `prev_by_seq`,
/// `prev_zero_seq`, or `next_entries`.
fn find_parent_chain<'a>(
    cached: &'a VecDeque<CachedPrefix>,
    parent_slot: i64,
    prev_by_seq: &'a FastMap<u64, (usize, CachedEntryState)>,
    prev_zero_seq: &'a [(usize, CachedEntryState)],
    next_entries: &'a VecDeque<CachedEntryState>,
) -> Option<(&'a [u32], &'a BlockChain)> {
    let mut np_idx = 0usize;
    let mut found = None;
    for entry in cached {
        if !digest_eligible(entry) {
            continue;
        }
        if entry.slot == parent_slot {
            found = Some((np_idx, entry));
            break;
        }
        np_idx += 1;
    }
    let (idx, parent_entry) = found?;
    let parent_sig = CachedEntrySig::of(parent_entry);
    let chain = if let Some(s) = next_entries.get(idx).filter(|s| s.sig == parent_sig) {
        Some(&s.chain)
    } else if parent_sig.seq != 0 {
        prev_by_seq
            .get(&parent_sig.seq)
            .filter(|(_, s)| s.sig == parent_sig)
            .map(|(_, s)| &s.chain)
            .or_else(|| {
                prev_zero_seq
                    .iter()
                    .find(|(_, s)| s.sig == parent_sig)
                    .map(|(_, s)| &s.chain)
            })
            .or_else(|| {
                next_entries
                    .iter()
                    .find(|s| s.sig == parent_sig)
                    .map(|s| &s.chain)
            })
    } else {
        prev_zero_seq
            .iter()
            .find(|(_, s)| s.sig == parent_sig)
            .map(|(_, s)| &s.chain)
            .or_else(|| {
                next_entries
                    .iter()
                    .find(|s| s.sig == parent_sig)
                    .map(|s| &s.chain)
            })
    }?;
    Some((parent_entry.key.prefix.tokens.as_slice(), chain))
}

/// Only whole prompt blocks can be reused. Stop pulling candidates as soon
/// as the last one is proved, even when the prompt has a partial tail.
fn extend_best_seed<'a>(
    page_tokens: usize,
    domain: [u8; 32],
    tokens: &[u32],
    candidates: impl Iterator<Item = (&'a [u32], &'a BlockChain)>,
) -> Option<BlockChain> {
    let covered = tokens.len() / page_tokens * page_tokens;
    if covered == 0 {
        return None;
    }
    let mut best = None;
    let mut floor = 0;
    for (source, chain) in candidates {
        if chain.block_tokens() != page_tokens
            || chain.covered_tokens() <= floor
            || chain.domain() != domain
        {
            continue;
        }
        if let Some(res) = chain.longest_matching_resumable_prefix(tokens, source, covered, floor) {
            best = Some(chain);
            floor = res;
            if res == covered {
                break;
            }
        }
    }
    best?.extend_from_prefix(tokens, floor)
}

/// Build a [`BlockChain`] over `tokens` under `domain` (`[0u8; 32]` when
/// unsalted, or [`CacheSalt::dual_mode_domain`] when salted), reusing the
/// longest exact-token-verified prefix checkpoint from either the entry's
/// `parent_slot` chain or an active/retiring lane's `ids` chain with a
/// matching domain. Always byte-identical to [`BlockChain::new`].
fn build_chain_reusing_prefix(
    page_tokens: usize,
    domain: [u8; 32],
    tokens: &[u32],
    parent_candidate: Option<(&[u32], &BlockChain)>,
    lanes: &FastMap<u64, LiveLaneDigestState>,
) -> BlockChain {
    let candidates = parent_candidate
        .into_iter()
        .chain(lanes.values().map(LiveLaneDigestState::prompt_seed));
    extend_best_seed(page_tokens, domain, tokens, candidates)
        .unwrap_or_else(|| BlockChain::new(page_tokens, domain, tokens))
}

/// Resolve `(pos, digest)` in `entry` to the exact `digest_to_page` value
/// matching the linear scan (`Some(Some((pid, slot)))` -> resident page and
/// owning `CachedPrefix.slot`, `Some(None)` -> negative page id, `None` -> out
/// of `stored_pages` bounds).
#[inline]
fn resolve_entry_page(entry: &CachedPrefix, pos: usize) -> Option<Option<(u32, i64)>> {
    if let Some(&pid) = entry.pages.get(pos) {
        Some(u32::try_from(pid).ok().map(|p| (p, entry.slot)))
    } else if entry.pages.is_empty() && pos < entry.stored_pages {
        Some(
            u32::try_from(entry.page_base + pos as i64)
                .ok()
                .map(|p| (p, entry.slot)),
        )
    } else {
        None
    }
}

/// Resolve `(pos, digest)` for `digest_to_page` indexing, skipping Host-VMM
/// pages (`pid >= vram_page_limit`) so they never shadow a later VRAM-resident
/// duplicate of the same block digest.
#[inline]
fn resolve_vram_indexed_page(
    entry: &CachedPrefix,
    pos: usize,
    vram_page_limit: Option<u32>,
) -> Option<Option<(u32, i64)>> {
    let val = resolve_entry_page(entry, pos)?;
    match (val, vram_page_limit) {
        (Some((pid, _slot)), Some(limit)) if pid >= limit => None,
        _ => Some(val),
    }
}

/// Compact per-block eligibility mask for the VRAM-only index under
/// `vram_page_limit`. Bit `pos` is set iff `resolve_vram_indexed_page` would
/// keep that block (`Some(Some(_))` VRAM page or `Some(None)` negative/sentinel
/// page, excluding Host-VMM `pid >= limit` and out-of-bounds positions).
fn vram_indexed_mask(
    entry: &CachedPrefix,
    blocks: usize,
    vram_page_limit: Option<u32>,
) -> Option<Box<[u64]>> {
    let limit = vram_page_limit?;
    let mut words = vec![0u64; blocks.div_ceil(64)].into_boxed_slice();
    for pos in 0..blocks {
        if resolve_vram_indexed_page(entry, pos, Some(limit)).is_some() {
            words[pos / 64] |= 1u64 << (pos % 64);
        }
    }
    Some(words)
}

#[inline]
fn vram_mask_includes(mask: &Option<Box<[u64]>>, pos: usize) -> bool {
    mask.as_ref().is_none_or(|words| {
        words
            .get(pos / 64)
            .is_some_and(|word| (word >> (pos % 64)) & 1 != 0)
    })
}

/// Sentinel `DigestPageEntry::pos` representing `page == None` (the
/// first-entry-wins cached entry held a negative page ID, matching the linear
/// scan's early `None` return).
const DIGEST_PAGE_POS_NONE: u32 = u32::MAX;
/// Sentinel `DigestPageEntry::pos` representing a resident `(pid, slot)` whose
/// block index exceeded `u32::MAX - 2` (callers fall back to `owns_page`).
const DIGEST_PAGE_POS_UNKNOWN: u32 = u32::MAX - 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DigestPageEntry {
    /// `CachedPrefix::seq` of the first-entry-wins owner that supplied `page`,
    /// or `0` when the owner has `seq == 0` (forces conservative stale rescan).
    owner_seq: u64,
    /// Owning `CachedPrefix::slot` (`0` when `pos == DIGEST_PAGE_POS_NONE`).
    slot: i64,
    /// Resident physical KV page ID (`0` when `pos == DIGEST_PAGE_POS_NONE`).
    pid: u32,
    /// Exact block offset `pos` inside the owning [`CachedPrefix`], or
    /// `DIGEST_PAGE_POS_NONE` when `page == None`, or `DIGEST_PAGE_POS_UNKNOWN`
    /// if `pos >= DIGEST_PAGE_POS_UNKNOWN`.
    pos: u32,
}

const _: () = assert!(std::mem::size_of::<DigestPageEntry>() == 24);

impl DigestPageEntry {
    #[inline]
    fn from_resolved(owner_seq: u64, page: Option<(u32, i64)>, pos: usize) -> Self {
        match page {
            Some((pid, slot)) => Self {
                owner_seq,
                slot,
                pid,
                pos: u32::try_from(pos)
                    .ok()
                    .filter(|&p| p < DIGEST_PAGE_POS_UNKNOWN)
                    .unwrap_or(DIGEST_PAGE_POS_UNKNOWN),
            },
            None => Self {
                owner_seq,
                slot: 0,
                pid: 0,
                pos: DIGEST_PAGE_POS_NONE,
            },
        }
    }

    #[inline]
    fn page(self) -> Option<(u32, i64)> {
        (self.pos != DIGEST_PAGE_POS_NONE).then_some((self.pid, self.slot))
    }

    #[inline]
    fn page_slot_pos(self) -> Option<(u32, i64, Option<usize>)> {
        if self.pos == DIGEST_PAGE_POS_NONE {
            None
        } else {
            let hint = (self.pos < DIGEST_PAGE_POS_UNKNOWN).then_some(self.pos as usize);
            Some((self.pid, self.slot, hint))
        }
    }
}

struct CachedEntryState {
    sig: CachedEntrySig,
    chain: BlockChain,
    /// Per-block VRAM-index eligibility at the last index sync (`None` on
    /// pure-VRAM boots where every block is indexed).
    vram_indexed: Option<Box<[u64]>>,
}

impl CachedEntryState {
    fn new(
        entry: &CachedPrefix,
        sig: CachedEntrySig,
        chain: BlockChain,
        vram_page_limit: Option<u32>,
    ) -> Self {
        let vram_indexed = vram_indexed_mask(entry, chain.hashes().len(), vram_page_limit);
        Self {
            sig,
            chain,
            vram_indexed,
        }
    }
}

struct PendingIndexDelta {
    /// Evicted/replaced `(seq, chain, vram_indexed)` triples moved directly from
    /// `cached_entries` without copying digest vectors, letting incremental
    /// index updates skip stale rescans whenever an evicted entry was not a
    /// digest's owner and skip host-filtered blocks that were never counted.
    removed_chains: Vec<(u64, BlockChain, Option<Box<[u64]>>)>,
    added_or_moved_entries: Vec<usize>,
    pure_tail_append: bool,
}

struct LiveLaneDigestState {
    ids: Arc<Vec<u32>>,
    ids_len: usize,
    out_len: usize,
    hashed_out_tokens: usize,
    hashed_out_last: Option<u32>,
    page_tokens: usize,
    chain: BlockChain,
    cached_whole_blocks: usize,
    cached_real_blocks: usize,
    cached_slice: Arc<[BlockDigest]>,
}

impl LiveLaneDigestState {
    fn prompt_seed(&self) -> (&[u32], &BlockChain) {
        (&self.ids[..self.ids_len.min(self.ids.len())], &self.chain)
    }
}

/// Per-rank incremental block-digest cache owned by `DualModeEpochState` during
/// an active epoch and persisted on `Serving` across idle-to-active epochs.
pub(crate) struct DualModeDigestCache {
    cached_page_tokens: usize,
    cached_entries: VecDeque<CachedEntryState>,
    cached_blocks: Arc<BTreeSet<BlockDigest>>,
    empty_blocks: Arc<BTreeSet<BlockDigest>>,
    /// Exact multiplicity of each block digest across all eligible text
    /// entries currently indexed in `cached_blocks`, enabling O(changed_blocks)
    /// updates on cache insert/evict/extend instead of rebuilding the entire
    /// BTreeSet.
    digest_counts: DigestMap<usize>,
    combined_blocks: Arc<BTreeSet<BlockDigest>>,
    combined_epochs: Option<(u64, u64)>,
    combined_peer_id: Option<u64>,
    /// Exact `(digest, added)` transitions of `cached_blocks` (`digest_counts`
    /// crossing `0 <-> 1`) since `combined_epochs` was last synchronized.
    combined_cached_deltas: Vec<(BlockDigest, bool)>,
    combined_delta_valid: bool,
    /// First-entry-wins page lookup (`page = Some((pid, cache_slot))` ->
    /// resident page and owning `CachedPrefix.slot`, `page = None` -> matched
    /// entry had negative page id, matching the linear scan's early `None`
    /// return) tagged with `owner_seq` so non-owner evictions skip stale rescans.
    digest_to_page: DigestMap<DigestPageEntry>,
    cached_epoch: u64,
    /// Last `(CachedRing::ring_id(), CachedRing::epoch())` verified by a
    /// versioned refresh, enabling O(1) steady-step skips without touching
    /// `self.cached` or chasing cold `tokens`/`pages` heap pointers.
    cached_ring_key: Option<(u64, u64)>,
    index_epoch: u64,
    index_page_tokens: usize,
    index_needs_full_rebuild: bool,
    pending_deltas: Vec<PendingIndexDelta>,
    synced_epoch: u64,
    synced_overflow_epoch: u64,
    synced_target: Option<(usize, usize)>,
    synced_ids: FastMap<SyncKey, u64>,
    /// One head per slot. Aliases link backwards in a shared allocation;
    /// removing a head detaches the entire chain until the next sync.
    synced_slots: FastMap<i64, usize>,
    synced_links: Vec<(SyncKey, Option<usize>)>,
    /// Live winner -> superseded IDs with identical checkpoint history.
    /// Empty until the store reports an actual deduplication.
    superseded: FastMap<u64, Vec<u64>>,
    /// Raw deque start and compact digest start of a proven pure append.
    tail_append: Option<(usize, usize)>,
    /// Publication inputs not represented by the token/page signature.
    synced_policy: Option<(bool, usize, Option<u32>)>,
    /// Optional exclusive upper bound on GDDR7 VRAM physical page IDs when a
    /// Two-Tier Host-NUMA VMM KV pool is active (`None` on pure-VRAM boots).
    /// Pages `>= limit` live in local Host-NUMA VMM and are excluded from
    /// VRAM-only BAR1 P2P advertisements and local D2D dedup lookups.
    vram_page_limit: Option<u32>,
    /// Monotonic VMM tier migration counter observed at the last cache refresh.
    vmm_migration_epoch: u64,
    /// Forces parked-checkpoint pruning on the next sync after a VMM tier swap.
    force_prune_parked: bool,
    lanes: FastMap<u64, LiveLaneDigestState>,
    #[cfg(test)]
    cached_rebuilds: usize,
    #[cfg(test)]
    full_index_rebuilds: usize,
    #[cfg(test)]
    incremental_index_updates: usize,
    #[cfg(test)]
    stale_digest_rescans: usize,
    #[cfg(test)]
    full_combined_rebuilds: usize,
    #[cfg(test)]
    incremental_combined_updates: usize,
    #[cfg(test)]
    parked_sync_calls: usize,
}

impl Default for DualModeDigestCache {
    fn default() -> Self {
        Self {
            cached_page_tokens: 0,
            cached_entries: VecDeque::new(),
            cached_blocks: Arc::new(BTreeSet::new()),
            empty_blocks: Arc::new(BTreeSet::new()),
            digest_counts: DigestMap::default(),
            combined_blocks: Arc::new(BTreeSet::new()),
            combined_epochs: None,
            combined_peer_id: None,
            combined_cached_deltas: Vec::new(),
            combined_delta_valid: false,
            digest_to_page: DigestMap::default(),
            cached_epoch: 0,
            cached_ring_key: None,
            index_epoch: 0,
            index_page_tokens: 0,
            index_needs_full_rebuild: true,
            pending_deltas: Vec::new(),
            synced_epoch: 0,
            synced_overflow_epoch: 0,
            synced_target: None,
            synced_ids: FastMap::default(),
            synced_slots: FastMap::default(),
            synced_links: Vec::new(),
            superseded: FastMap::default(),
            tail_append: None,
            synced_policy: None,
            vram_page_limit: None,
            vmm_migration_epoch: 0,
            force_prune_parked: false,
            lanes: FastMap::default(),
            #[cfg(test)]
            cached_rebuilds: 0,
            #[cfg(test)]
            full_index_rebuilds: 0,
            #[cfg(test)]
            incremental_index_updates: 0,
            #[cfg(test)]
            stale_digest_rescans: 0,
            #[cfg(test)]
            full_combined_rebuilds: 0,
            #[cfg(test)]
            incremental_combined_updates: 0,
            #[cfg(test)]
            parked_sync_calls: 0,
        }
    }
}

impl DualModeDigestCache {
    /// Synchronize Two-Tier VMM residency state so pages residing in local
    /// Host-NUMA VMM (`pid >= vram_page_limit`) are excluded from VRAM-only
    /// BAR1 P2P and local D2D dedup lookups, and any in-place VMM page swap
    /// invalidates cached page mappings cleanly.
    ///
    /// Fast path on single-tier pure-VRAM boots (`(None, 0)`): two integer
    /// comparisons, zero heap allocations.
    pub(crate) fn sync_vmm_tier_state(
        &mut self,
        vram_page_limit: Option<u32>,
        vmm_migration_epoch: u64,
    ) {
        if self.vram_page_limit == vram_page_limit
            && self.vmm_migration_epoch == vmm_migration_epoch
        {
            return;
        }
        let limit_changed = self.vram_page_limit != vram_page_limit;
        self.vram_page_limit = vram_page_limit;
        self.vmm_migration_epoch = vmm_migration_epoch;
        if limit_changed {
            // Changing `vram_page_limit` (e.g. boot enablement) can change the
            // VRAM eligibility of every resident checkpoint at once; drop all
            // cached chains and parked sync IDs to rebuild and prune from scratch.
            self.cached_entries.clear();
            self.clear_synced_ids();
            self.force_prune_parked = true;
        }
        // When only `vmm_migration_epoch` advances, token digests (`cached_entries`)
        // never change and untouched slots' `synced_ids` stay valid (migrated or
        // retired-then-aborted slots are evicted incrementally via
        // `invalidate_synced_slots`, and any entry whose page IDs moved into
        // Host-VMM triggers `any_removed` during parked sync). Leaving
        // `force_prune_parked` false avoids allocating a full `live_ids` HashSet
        // and taking the global `DualModeWorldState` write lock on settled
        // promotions where zero entries were removed. Still clear
        // `digest_to_page`/`cached_blocks` and reset `index_epoch`/`synced_epoch`
        // so lookups never return displaced page IDs (`#2385 rev 9373 NOTE 2`)
        // and newly settled promotions publish promptly.
        self.pending_deltas.clear();
        self.digest_counts.clear();
        self.digest_to_page.clear();
        self.cached_blocks = Arc::clone(&self.empty_blocks);
        self.combined_blocks = Arc::clone(&self.empty_blocks);
        self.cached_ring_key = None;
        self.index_epoch = 0;
        self.index_needs_full_rebuild = true;
        self.synced_epoch = 0;
        self.synced_overflow_epoch = 0;
        self.combined_delta_valid = false;
        self.combined_epochs = None;
    }

    /// Evict cached parked-checkpoint sync IDs for `slots` after an in-place VMM
    /// page swap or a retired-then-aborted subtree rollback so only those slots
    /// re-register on the next parked sync while every untouched entry's
    /// `BlockChain` and `synced_ids` stay hot.
    pub(crate) fn invalidate_synced_slots(&mut self, slots: &[i64]) {
        if slots.is_empty() || self.synced_ids.is_empty() {
            return;
        }
        let before = self.synced_ids.len();
        self.remove_synced_slots(slots, |_| {});
        self.synced_epoch = 0;
        if self.synced_ids.len() < before {
            self.force_prune_parked = true;
        }
    }

    /// Incrementally retire `synced_ids` for `slots` after a pure cold VMM
    /// demotion wave (where snapshot checkpoints were already retired via
    /// `by_rank_slot` and demoted entries are ineligible for VRAM-only BAR1
    /// P2P), returning any removed non-snapshot `checkpoint_id`s so the caller
    /// can prune them from `ParkedCheckpointStore` in `O(k)` without setting
    /// `force_prune_parked` or rebuilding the entire `~3k`-entry rank cache.
    pub(crate) fn retire_synced_demoted_slots(
        &mut self,
        sorted_slots: &[i64],
        vram_page_limit: Option<u32>,
        epoch_before: u64,
        epoch_after: u64,
    ) -> Vec<u64> {
        debug_assert!(
            sorted_slots.windows(2).all(|w| w[0] <= w[1]),
            "retire_synced_demoted_slots requires sorted_slots"
        );
        let mut removed_non_snapshot_ids = Vec::new();
        self.remove_synced_slots(sorted_slots, |id| removed_non_snapshot_ids.push(id));
        if self.vram_page_limit == vram_page_limit && self.vmm_migration_epoch == epoch_before {
            self.vmm_migration_epoch = epoch_after;
        }
        // Uphold the `sync_vmm_tier_state` invariant (`#2385 rev 9373 NOTE 2`):
        // never retain displaced VRAM page IDs in `digest_to_page` /
        // `cached_blocks` or stale `CachedEntrySig`s behind `cached_ring_key`.
        // On `wide_parked_sync` these index maps are empty, so clearing is O(1)
        // while `cached_entries` chains and untouched `synced_ids` stay hot.
        self.pending_deltas.clear();
        self.digest_counts.clear();
        self.digest_to_page.clear();
        self.cached_blocks = Arc::clone(&self.empty_blocks);
        self.combined_blocks = Arc::clone(&self.empty_blocks);
        self.cached_ring_key = None;
        self.index_epoch = 0;
        self.index_needs_full_rebuild = true;
        self.combined_delta_valid = false;
        self.combined_epochs = None;
        removed_non_snapshot_ids
    }

    /// Current synchronized Two-Tier VMM `(vram_page_limit, vmm_migration_epoch)` pair.
    #[inline]
    #[must_use]
    pub(crate) fn vmm_tier_state(&self) -> (Option<u32>, u64) {
        (self.vram_page_limit, self.vmm_migration_epoch)
    }

    #[inline]
    fn filter_vram_page(&self, page: Option<(u32, i64)>) -> Option<(u32, i64)> {
        match (page, self.vram_page_limit) {
            (Some((pid, _slot)), Some(limit)) if pid >= limit => None,
            (other, _) => other,
        }
    }

    /// Return a shared empty block-digest set with zero heap allocation for
    /// Wide steady-state reports that do not consult `cached_blocks`.
    #[must_use]
    pub(crate) fn empty_blocks(&self) -> Arc<BTreeSet<BlockDigest>> {
        Arc::clone(&self.empty_blocks)
    }

    /// Refresh only `cached_entries` (and `cached_epoch`) without rebuilding
    /// `cached_blocks` or `digest_to_page`. Returns `true` if `cached` changed.
    pub(crate) fn refresh_entries(
        &mut self,
        cached: &VecDeque<CachedPrefix>,
        page_tokens: usize,
    ) -> bool {
        // Unversioned callers may mutate `&VecDeque<CachedPrefix>` directly,
        // so clear any previously latched `CachedRing` key.
        self.cached_ring_key = None;
        self.refresh_entries_inner(cached, page_tokens)
    }

    /// Like [`Self::refresh_entries`], skipping the O(N) `CachedPrefix` scan
    /// and cold `tokens`/`pages` pointer dereferences in O(1) whenever the
    /// caller's `CachedRing` `(ring_id, epoch)` and `page_tokens` are unchanged.
    pub(crate) fn refresh_entries_versioned(
        &mut self,
        cached: &VecDeque<CachedPrefix>,
        ring_key: (u64, u64),
        page_tokens: usize,
    ) -> bool {
        let page_tokens = page_tokens.max(1);
        if self.cached_ring_key == Some(ring_key) && self.cached_page_tokens == page_tokens {
            return false;
        }
        let changed = self.refresh_entries_inner(cached, page_tokens);
        self.cached_ring_key = Some(ring_key);
        changed
    }

    fn refresh_entries_inner(
        &mut self,
        cached: &VecDeque<CachedPrefix>,
        page_tokens: usize,
    ) -> bool {
        let page_tokens = page_tokens.max(1);
        let page_tokens_changed = self.cached_page_tokens != page_tokens;
        self.tail_append = None;

        let track_delta = !page_tokens_changed
            && !self.index_needs_full_rebuild
            && self.index_epoch > 0
            && self.pending_deltas.len() < MAX_PENDING_INDEX_DELTAS;
        let vram_page_limit = self.vram_page_limit;

        let mut prefix_len = 0usize;
        let mut first_mismatch: Option<&CachedPrefix> = None;
        let mut in_place_sig_updated = false;
        let mut iter = cached.iter();

        if !page_tokens_changed {
            for entry in iter.by_ref() {
                if !digest_eligible(entry) {
                    continue;
                }
                if let Some(prev) = self.cached_entries.get_mut(prefix_len) {
                    let sig = CachedEntrySig::of(entry);
                    if prev.sig == sig {
                        prefix_len += 1;
                        continue;
                    }
                    // In-place VMM tier migration moved physical page IDs while
                    // leaving token identity and `BlockChain` intact: update the
                    // cached signature in place with zero `FastMap`/`VecDeque`
                    // allocation when incremental index deltas are not tracked.
                    if !track_delta && prev.sig.same_token_identity(&sig) {
                        prev.sig = sig;
                        in_place_sig_updated = true;
                        prefix_len += 1;
                        continue;
                    }
                }
                first_mismatch = Some(entry);
                break;
            }

            let old_len = self.cached_entries.len();

            // Fast path 0: exact match across all live entries (0 allocations),
            // or pure in-place VMM page-ID updates with unchanged token chains
            // (0 allocations, 0 SHA-256 work).
            if first_mismatch.is_none() && prefix_len == old_len {
                if in_place_sig_updated {
                    self.pending_deltas.clear();
                    self.index_needs_full_rebuild = true;
                    self.cached_epoch = self.cached_epoch.saturating_add(1);
                    #[cfg(test)]
                    {
                        self.cached_rebuilds = self.cached_rebuilds.saturating_add(1);
                    }
                    return true;
                }
                return false;
            }

            // Fast path 1: pure tail append — all surviving entries stay in place
            // with zero HashMap/Vec rebuild.
            if let Some(first_new) = first_mismatch {
                if prefix_len == old_len {
                    // `iter` has consumed first_new but not the rest of the raw
                    // suffix. A moved prefix still needs a full publication.
                    if !in_place_sig_updated {
                        self.tail_append = Some((cached.len() - iter.len() - 1, old_len));
                    }
                    let mut added_or_moved_entries = Vec::new();
                    let mut parent_lookup = LazyParentSlotLookup::new();
                    for entry in
                        std::iter::once(first_new).chain(iter.filter(|e| digest_eligible(e)))
                    {
                        let new_idx = self.cached_entries.len();
                        let sig = CachedEntrySig::of(entry);
                        let domain =
                            crate::prefix_cache::CacheSalt::dual_mode_domain(sig.cache_salt);
                        let tokens = &entry.key.prefix.tokens;
                        let parent_cand = entry.parent_slot().and_then(|parent_slot| {
                            parent_lookup.resolve(cached, parent_slot, &self.cached_entries)
                        });
                        let chain = build_chain_reusing_prefix(
                            page_tokens,
                            domain,
                            tokens,
                            parent_cand,
                            &self.lanes,
                        );
                        self.cached_entries.push_back(CachedEntryState::new(
                            entry,
                            sig,
                            chain,
                            vram_page_limit,
                        ));
                        if track_delta {
                            added_or_moved_entries.push(new_idx);
                        }
                    }
                    if track_delta {
                        self.pending_deltas.push(PendingIndexDelta {
                            removed_chains: Vec::new(),
                            added_or_moved_entries,
                            pure_tail_append: true,
                        });
                    } else if let Some(delta) = self.pending_deltas.last_mut().filter(|delta| {
                        !self.index_needs_full_rebuild
                            && !in_place_sig_updated
                            && delta.pure_tail_append
                            && delta.removed_chains.is_empty()
                            && delta.added_or_moved_entries.len()
                                + (self.cached_entries.len() - old_len)
                                <= MAX_COALESCED_TAIL_ENTRIES
                    }) {
                        // Every prior live index still names the same entry. Fold
                        // consecutive Wide appends into one ordered Narrow delta.
                        delta
                            .added_or_moved_entries
                            .extend(old_len..self.cached_entries.len());
                    } else {
                        self.pending_deltas.clear();
                        self.index_needs_full_rebuild = true;
                    }
                    self.cached_epoch = self.cached_epoch.saturating_add(1);
                    #[cfg(test)]
                    {
                        self.cached_rebuilds = self.cached_rebuilds.saturating_add(1);
                    }
                    return true;
                }
            }

            // Fast path 2: pure tail truncation — evict suffix directly without HashMap.
            if first_mismatch.is_none() && prefix_len < old_len {
                let mut removed_chains = Vec::new();
                while self.cached_entries.len() > prefix_len {
                    if let Some(prev) = self.cached_entries.pop_back() {
                        if track_delta {
                            removed_chains.push((prev.sig.seq, prev.chain, prev.vram_indexed));
                        }
                    }
                }
                if track_delta {
                    self.pending_deltas.push(PendingIndexDelta {
                        removed_chains,
                        added_or_moved_entries: Vec::new(),
                        pure_tail_append: true,
                    });
                } else {
                    self.pending_deltas.clear();
                    self.index_needs_full_rebuild = true;
                }
                self.cached_epoch = self.cached_epoch.saturating_add(1);
                #[cfg(test)]
                {
                    self.cached_rebuilds = self.cached_rebuilds.saturating_add(1);
                }
                return true;
            }

            // Fast path 3: single front-evict + optional tail append (FIFO/LRU
            // `pop_front` + `push_back` cadence) in O(1) pops/pushes with zero
            // `prev_by_seq` HashMap allocation.
            if prefix_len == 0 && old_len >= 2 {
                if let Some(first_new) = first_mismatch {
                    if CachedEntrySig::of(first_new) == self.cached_entries[1].sig {
                        let mut probe = iter.clone();
                        let mut matched_idx = 2usize;
                        let mut shifted_match = true;
                        while matched_idx < old_len {
                            let Some(next_live) = probe.find(|e| digest_eligible(e)) else {
                                shifted_match = false;
                                break;
                            };
                            if CachedEntrySig::of(next_live) != self.cached_entries[matched_idx].sig
                            {
                                shifted_match = false;
                                break;
                            }
                            matched_idx += 1;
                        }
                        if shifted_match {
                            let evicted = self.cached_entries.pop_front().expect("old_len >= 2");
                            let mut removed_chains = Vec::new();
                            if track_delta {
                                removed_chains.push((
                                    evicted.sig.seq,
                                    evicted.chain,
                                    evicted.vram_indexed,
                                ));
                            }
                            let mut added_or_moved_entries = Vec::new();
                            let mut parent_lookup = LazyParentSlotLookup::new();
                            for entry in probe.filter(|e| digest_eligible(e)) {
                                let new_idx = self.cached_entries.len();
                                let sig = CachedEntrySig::of(entry);
                                let domain = crate::prefix_cache::CacheSalt::dual_mode_domain(
                                    sig.cache_salt,
                                );
                                let tokens = &entry.key.prefix.tokens;
                                let parent_cand = entry.parent_slot().and_then(|parent_slot| {
                                    parent_lookup.resolve(cached, parent_slot, &self.cached_entries)
                                });
                                let chain = build_chain_reusing_prefix(
                                    page_tokens,
                                    domain,
                                    tokens,
                                    parent_cand,
                                    &self.lanes,
                                );
                                self.cached_entries.push_back(CachedEntryState::new(
                                    entry,
                                    sig,
                                    chain,
                                    vram_page_limit,
                                ));
                                if track_delta {
                                    added_or_moved_entries.push(new_idx);
                                }
                            }
                            if track_delta {
                                self.pending_deltas.push(PendingIndexDelta {
                                    removed_chains,
                                    added_or_moved_entries,
                                    pure_tail_append: true,
                                });
                            } else {
                                self.pending_deltas.clear();
                                self.index_needs_full_rebuild = true;
                            }
                            self.cached_epoch = self.cached_epoch.saturating_add(1);
                            #[cfg(test)]
                            {
                                self.cached_rebuilds = self.cached_rebuilds.saturating_add(1);
                            }
                            return true;
                        }
                    }
                }
            }

            // Fast path 4: single promote-to-front (`CachedRing::promote_hit_to_front`),
            // moving `cached_entries[k]` (`1 <= k < old_len`) to index `0` with no
            // entries added or removed. The digest set and counts are unchanged;
            // only `digest_to_page` first-entry-wins ownership for blocks in the
            // promoted entry can advance.
            if prefix_len == 0 && old_len >= 2 {
                if let Some(first_new) = first_mismatch {
                    let sig0 = CachedEntrySig::of(first_new);
                    if let Some(promoted_k) = self
                        .cached_entries
                        .iter()
                        .enumerate()
                        .skip(1)
                        .find_map(|(i, s)| (s.sig == sig0).then_some(i))
                    {
                        let mut probe = iter.clone();
                        let mut matched = true;
                        for idx in (0..promoted_k).chain((promoted_k + 1)..old_len) {
                            let Some(next_live) = probe.find(|e| digest_eligible(e)) else {
                                matched = false;
                                break;
                            };
                            if CachedEntrySig::of(next_live) != self.cached_entries[idx].sig {
                                matched = false;
                                break;
                            }
                        }
                        if matched && probe.any(digest_eligible) {
                            matched = false;
                        }
                        if matched {
                            let moved = self
                                .cached_entries
                                .remove(promoted_k)
                                .expect("promoted_k < old_len");
                            if !self.index_needs_full_rebuild
                                && self.index_page_tokens == page_tokens
                                && self.index_epoch == self.cached_epoch
                                && self.pending_deltas.is_empty()
                            {
                                let owner_seq = first_new.seq;
                                let vram_page_limit = self.vram_page_limit;
                                for (pos, &digest) in moved.chain.hashes().iter().enumerate().rev()
                                {
                                    if let Some(val) =
                                        resolve_vram_indexed_page(first_new, pos, vram_page_limit)
                                    {
                                        self.digest_to_page.insert(
                                            digest,
                                            DigestPageEntry::from_resolved(owner_seq, val, pos),
                                        );
                                    }
                                }
                                self.cached_entries.push_front(moved);
                                #[cfg(test)]
                                {
                                    self.incremental_index_updates =
                                        self.incremental_index_updates.saturating_add(1);
                                }
                                return true;
                            }
                            self.cached_entries.push_front(moved);
                            if !self.index_needs_full_rebuild {
                                self.pending_deltas.clear();
                                self.index_needs_full_rebuild = true;
                                self.cached_epoch = self.cached_epoch.saturating_add(1);
                                #[cfg(test)]
                                {
                                    self.cached_rebuilds = self.cached_rebuilds.saturating_add(1);
                                }
                            }
                            return true;
                        }
                    }
                }
            }
        }

        // General path: keep the already-matched `0..prefix_len` prefix in place
        // and index only the remaining suffix `prefix_len..` into `prev_by_seq`.
        let mut next_entries: VecDeque<CachedEntryState> = if !page_tokens_changed {
            std::mem::take(&mut self.cached_entries)
        } else {
            self.cached_entries.clear();
            VecDeque::with_capacity(cached.len())
        };
        let suffix_len = next_entries.len().saturating_sub(prefix_len);
        let mut prev_by_seq: FastMap<u64, (usize, CachedEntryState)> =
            FastMap::with_capacity_and_hasher(suffix_len, BuildHasherDefault::default());
        let mut prev_zero_seq: Vec<(usize, CachedEntryState)> = Vec::new();
        let mut duplicate_nonzero_seq = false;
        if !page_tokens_changed {
            for (offset, prev) in next_entries.drain(prefix_len..).enumerate() {
                let old_idx = prefix_len + offset;
                if prev.sig.seq != 0 {
                    if let Some(dup) = prev_by_seq.insert(prev.sig.seq, (old_idx, prev)) {
                        duplicate_nonzero_seq = true;
                        prev_zero_seq.push(dup);
                    }
                } else {
                    prev_zero_seq.push((old_idx, prev));
                }
            }
        }

        let mut removed_chains: Vec<(u64, BlockChain, Option<Box<[u64]>>)> = Vec::new();
        let mut added_or_moved_entries: Vec<usize> = Vec::new();
        let mut surviving_in_order = !duplicate_nonzero_seq;
        let mut last_surviving_old_idx: Option<usize> = prefix_len.checked_sub(1);
        let mut saw_added_before_surviving = false;
        let mut saw_any_added = false;

        let remaining = if page_tokens_changed {
            first_mismatch.into_iter().chain(cached.iter())
        } else {
            first_mismatch.into_iter().chain(iter)
        };

        for entry in remaining {
            if !digest_eligible(entry) {
                continue;
            }
            let new_idx = next_entries.len();
            let sig = CachedEntrySig::of(entry);
            let domain = crate::prefix_cache::CacheSalt::dual_mode_domain(sig.cache_salt);
            let tokens = &entry.key.prefix.tokens;
            let (chain, unchanged_old_idx, vram_indexed) = if sig.seq != 0 {
                match prev_by_seq.remove(&sig.seq) {
                    Some((old_idx, prev)) if prev.sig == sig => {
                        (prev.chain, Some(old_idx), prev.vram_indexed)
                    }
                    Some((_, prev)) => {
                        let same_tokens = prev.sig.cache_salt == sig.cache_salt
                            && tokens.len() == prev.sig.tokens_len
                            && prev.sig.tokens_ptr == sig.tokens_ptr
                            && (prev.sig.tokens_len == 0
                                || (tokens[0] == prev.sig.first_token
                                    && tokens[prev.sig.tokens_len - 1] == prev.sig.last_token));
                        if same_tokens && !track_delta {
                            // Token identity is unchanged (only physical page IDs
                            // moved during VMM tier migration): move `prev.chain`
                            // directly in O(1) with zero SHA-256 re-hashing.
                            let mask = vram_indexed_mask(
                                entry,
                                prev.chain.hashes().len(),
                                vram_page_limit,
                            );
                            (prev.chain, None, mask)
                        } else {
                            let chain = if same_tokens {
                                prev.chain.clone()
                            } else if prev.sig.cache_salt == sig.cache_salt
                                && tokens.len() >= prev.sig.tokens_len
                                && (prev.sig.tokens_len == 0
                                    || (tokens[0] == prev.sig.first_token
                                        && tokens[prev.sig.tokens_len - 1] == prev.sig.last_token))
                            {
                                prev.chain
                                    .extend(tokens)
                                    .unwrap_or_else(|| BlockChain::new(page_tokens, domain, tokens))
                            } else {
                                BlockChain::new(page_tokens, domain, tokens)
                            };
                            if track_delta {
                                removed_chains.push((prev.sig.seq, prev.chain, prev.vram_indexed));
                            }
                            let mask =
                                vram_indexed_mask(entry, chain.hashes().len(), vram_page_limit);
                            (chain, None, mask)
                        }
                    }
                    None => {
                        let parent_cand = entry.parent_slot().and_then(|parent_slot| {
                            find_parent_chain(
                                cached,
                                parent_slot,
                                &prev_by_seq,
                                &prev_zero_seq,
                                &next_entries,
                            )
                        });
                        let chain = build_chain_reusing_prefix(
                            page_tokens,
                            domain,
                            tokens,
                            parent_cand,
                            &self.lanes,
                        );
                        let mask = vram_indexed_mask(entry, chain.hashes().len(), vram_page_limit);
                        (chain, None, mask)
                    }
                }
            } else if let Some(pos) = prev_zero_seq.iter().position(|(_, p)| p.sig == sig) {
                let (old_idx, prev) = prev_zero_seq.swap_remove(pos);
                (prev.chain, Some(old_idx), prev.vram_indexed)
            } else {
                let parent_cand = entry.parent_slot().and_then(|parent_slot| {
                    find_parent_chain(
                        cached,
                        parent_slot,
                        &prev_by_seq,
                        &prev_zero_seq,
                        &next_entries,
                    )
                });
                let chain = build_chain_reusing_prefix(
                    page_tokens,
                    domain,
                    tokens,
                    parent_cand,
                    &self.lanes,
                );
                let mask = vram_indexed_mask(entry, chain.hashes().len(), vram_page_limit);
                (chain, None, mask)
            };

            if track_delta {
                if let Some(old_idx) = unchanged_old_idx {
                    if saw_any_added {
                        saw_added_before_surviving = true;
                    }
                    if let Some(prev_old) = last_surviving_old_idx {
                        if old_idx <= prev_old {
                            surviving_in_order = false;
                        }
                    }
                    last_surviving_old_idx = Some(old_idx);
                } else {
                    saw_any_added = true;
                    added_or_moved_entries.push(new_idx);
                }
            }

            next_entries.push_back(CachedEntryState {
                sig,
                chain,
                vram_indexed,
            });
        }

        if track_delta && surviving_in_order {
            for (_, prev) in prev_by_seq.into_values() {
                removed_chains.push((prev.sig.seq, prev.chain, prev.vram_indexed));
            }
            for (_, prev) in prev_zero_seq {
                removed_chains.push((prev.sig.seq, prev.chain, prev.vram_indexed));
            }
            let pure_tail_append = !saw_added_before_surviving;
            self.pending_deltas.push(PendingIndexDelta {
                removed_chains,
                added_or_moved_entries,
                pure_tail_append,
            });
        } else {
            self.pending_deltas.clear();
            self.index_needs_full_rebuild = true;
        }

        self.cached_page_tokens = page_tokens;
        self.cached_entries = next_entries;
        self.cached_epoch = self.cached_epoch.saturating_add(1);
        #[cfg(test)]
        {
            self.cached_rebuilds = self.cached_rebuilds.saturating_add(1);
        }
        true
    }

    /// Return the current set of resident whole-block digests across all
    /// eligible text entries in `cached`, reusing cached chains and `Arc` when
    /// `cached` has not changed since the previous round, and applying
    /// O(changed_blocks) incremental updates on cache mutations.
    pub(crate) fn refresh_cached(
        &mut self,
        cached: &VecDeque<CachedPrefix>,
        page_tokens: usize,
    ) -> Arc<BTreeSet<BlockDigest>> {
        let page_tokens = page_tokens.max(1);
        let _ = self.refresh_entries(cached, page_tokens);
        self.materialize_cached_index(cached, page_tokens)
    }

    /// Like [`Self::refresh_cached`], using `(ring_id, epoch)` to skip the O(N)
    /// `CachedPrefix` scan in O(1) when the caller's `CachedRing` is unchanged.
    pub(crate) fn refresh_cached_versioned(
        &mut self,
        cached: &VecDeque<CachedPrefix>,
        ring_key: (u64, u64),
        page_tokens: usize,
    ) -> Arc<BTreeSet<BlockDigest>> {
        let page_tokens = page_tokens.max(1);
        let _ = self.refresh_entries_versioned(cached, ring_key, page_tokens);
        self.materialize_cached_index(cached, page_tokens)
    }

    fn materialize_cached_index(
        &mut self,
        cached: &VecDeque<CachedPrefix>,
        page_tokens: usize,
    ) -> Arc<BTreeSet<BlockDigest>> {
        if !self.index_needs_full_rebuild
            && self.index_page_tokens == page_tokens
            && self.index_epoch == self.cached_epoch
        {
            return Arc::clone(&self.cached_blocks);
        }

        // Only apply incremental deltas when `pending_deltas` holds a single
        // clean step against the live `cached` view (multi-step accumulated
        // deltas from Wide mode rebuild once cleanly from `cached_entries`).
        if !self.index_needs_full_rebuild
            && self.index_page_tokens == page_tokens
            && self.pending_deltas.len() == 1
        {
            let delta = self.pending_deltas.pop().expect("len == 1");
            self.apply_incremental_index_delta(cached, delta);
            self.index_epoch = self.cached_epoch;
            #[cfg(test)]
            {
                self.incremental_index_updates = self.incremental_index_updates.saturating_add(1);
            }
            return Arc::clone(&self.cached_blocks);
        }

        self.pending_deltas.clear();
        self.rebuild_full_index(cached, page_tokens);
        Arc::clone(&self.cached_blocks)
    }

    fn apply_incremental_index_delta(
        &mut self,
        cached: &VecDeque<CachedPrefix>,
        delta: PendingIndexDelta,
    ) {
        let vram_page_limit = self.vram_page_limit;
        let blocks = Arc::make_mut(&mut self.cached_blocks);
        let mut stale_digests: DigestSet = DigestSet::default();

        for (rem_seq, rem_chain, rem_vram_indexed) in delta.removed_chains {
            for (pos, &digest) in rem_chain.hashes().iter().enumerate() {
                if !vram_mask_includes(&rem_vram_indexed, pos) {
                    continue;
                }
                if let Some(count) = self.digest_counts.get_mut(&digest) {
                    *count = count.saturating_sub(1);
                    if *count == 0 {
                        self.digest_counts.remove(&digest);
                        blocks.remove(&digest);
                        self.digest_to_page.remove(&digest);
                        if self.combined_delta_valid {
                            if self.combined_cached_deltas.len() >= MAX_COMBINED_CACHED_DELTAS {
                                self.combined_delta_valid = false;
                                self.combined_cached_deltas.clear();
                            } else {
                                self.combined_cached_deltas.push((digest, false));
                            }
                        }
                    } else if let Some(&existing) = self.digest_to_page.get(&digest) {
                        // Only invalidate and rescan when the removed entry owned
                        // (or could have owned, for `seq == 0`) the first-entry-wins
                        // page mapping for `digest`.
                        if rem_seq == 0 || existing.owner_seq == 0 || existing.owner_seq == rem_seq
                        {
                            self.digest_to_page.remove(&digest);
                            stale_digests.insert(digest);
                        }
                    }
                }
            }
        }

        if !delta.added_or_moved_entries.is_empty() {
            // Most rings have no filtered rows: resolve only the changed
            // indices. Refresh emits strictly increasing live positions, so
            // filtered rings need only one forward pass and no pointer array.
            let direct = cached.len() == self.cached_entries.len();
            let mut live = cached.iter().filter(|e| digest_eligible(e));
            let mut next_live = 0;
            for entry_idx in delta.added_or_moved_entries {
                let entry = if direct {
                    &cached[entry_idx]
                } else {
                    let skip = entry_idx - next_live;
                    next_live = entry_idx + 1;
                    live.nth(skip).expect("delta index in live cached entries")
                };
                let owner_seq = entry.seq;
                let hashes = self.cached_entries[entry_idx].chain.hashes();
                for (pos, &digest) in hashes.iter().enumerate() {
                    let resolved = resolve_vram_indexed_page(entry, pos, vram_page_limit);
                    if vram_page_limit.is_some() && resolved.is_none() {
                        continue;
                    }
                    let count = self.digest_counts.entry(digest).or_insert(0);
                    *count += 1;
                    if *count == 1 {
                        blocks.insert(digest);
                        if self.combined_delta_valid {
                            if self.combined_cached_deltas.len() >= MAX_COMBINED_CACHED_DELTAS {
                                self.combined_delta_valid = false;
                                self.combined_cached_deltas.clear();
                            } else {
                                self.combined_cached_deltas.push((digest, true));
                            }
                        }
                        if let Some(val) = resolved {
                            self.digest_to_page.insert(
                                digest,
                                DigestPageEntry::from_resolved(owner_seq, val, pos),
                            );
                        }
                    } else if delta.pure_tail_append {
                        // Entry is strictly after all surviving entries:
                        // existing first-entry-wins mapping stays valid unless
                        // `digest` is awaiting stale recomputation or no earlier
                        // entry had a resolved VRAM page for `digest`.
                        if !stale_digests.contains(&digest)
                            && !self.digest_to_page.contains_key(&digest)
                        {
                            if let Some(val) = resolved {
                                self.digest_to_page.insert(
                                    digest,
                                    DigestPageEntry::from_resolved(owner_seq, val, pos),
                                );
                            }
                        }
                    } else {
                        self.digest_to_page.remove(&digest);
                        stale_digests.insert(digest);
                    }
                }
            }
        }

        if !stale_digests.is_empty() {
            #[cfg(test)]
            {
                self.stale_digest_rescans = self.stale_digest_rescans.saturating_add(1);
            }
            // Recompute exact first-entry-wins page mapping for only the small
            // set of surviving duplicate digests whose owner was evicted/edited.
            // Terminates immediately as soon as every stale digest is resolved.
            let mut idx = 0usize;
            for entry in cached {
                if !digest_eligible(entry) {
                    continue;
                }
                let owner_seq = entry.seq;
                let hashes = self.cached_entries[idx].chain.hashes();
                idx += 1;
                for (pos, &digest) in hashes.iter().enumerate() {
                    if !stale_digests.contains(&digest) {
                        continue;
                    }
                    if let Some(val) = resolve_vram_indexed_page(entry, pos, vram_page_limit) {
                        self.digest_to_page
                            .insert(digest, DigestPageEntry::from_resolved(owner_seq, val, pos));
                        stale_digests.remove(&digest);
                        if stale_digests.is_empty() {
                            return;
                        }
                    }
                }
            }
        }
    }

    fn rebuild_full_index(&mut self, cached: &VecDeque<CachedPrefix>, page_tokens: usize) {
        const MAX_PREALLOC_CAP: usize = 131_072;
        let vram_page_limit = self.vram_page_limit;
        let est = estimate_unique_blocks(&self.cached_entries);
        // Preserve a floor of the previous map size (up to `MAX_PREALLOC_CAP`) so a
        // rebuild after mass eviction or `page_tokens` switch does not force an
        // immediate rehash on subsequent regrowth.
        let initial_cap = est.max(self.digest_counts.len()).min(MAX_PREALLOC_CAP);
        let mut blocks = BTreeSet::new();
        let mut digest_counts: DigestMap<usize> =
            DigestMap::with_capacity_and_hasher(initial_cap, BuildHasherDefault::default());
        let mut digest_to_page: DigestMap<DigestPageEntry> =
            DigestMap::with_capacity_and_hasher(initial_cap, BuildHasherDefault::default());
        #[cfg(debug_assertions)]
        let (initial_counts_cap, initial_page_cap) =
            (digest_counts.capacity(), digest_to_page.capacity());

        let mut idx = 0usize;
        for entry in cached {
            if !digest_eligible(entry) {
                continue;
            }
            let owner_seq = entry.seq;
            let block_count = self.cached_entries[idx].chain.hashes().len();
            self.cached_entries[idx].vram_indexed =
                vram_indexed_mask(entry, block_count, vram_page_limit);
            let hashes = self.cached_entries[idx].chain.hashes();
            idx += 1;
            for (pos, &digest) in hashes.iter().enumerate() {
                let resolved = resolve_vram_indexed_page(entry, pos, vram_page_limit);
                if vram_page_limit.is_some() && resolved.is_none() {
                    continue;
                }
                let count = digest_counts.entry(digest).or_insert(0);
                *count += 1;
                if *count == 1 {
                    blocks.insert(digest);
                }
                if let Some(val) = resolved {
                    digest_to_page
                        .entry(digest)
                        .or_insert_with(|| DigestPageEntry::from_resolved(owner_seq, val, pos));
                }
            }
        }

        #[cfg(debug_assertions)]
        debug_assert!(
            est > MAX_PREALLOC_CAP
                || (digest_counts.capacity() == initial_counts_cap
                    && digest_to_page.capacity() == initial_page_cap
                    && initial_counts_cap >= digest_counts.len()),
            "rebuild_full_index rehashed below {MAX_PREALLOC_CAP} cap: est={est} unique={} counts_cap={initial_counts_cap}->{} page_cap={initial_page_cap}->{}",
            digest_counts.len(),
            digest_counts.capacity(),
            digest_to_page.capacity(),
        );

        self.cached_blocks = Arc::new(blocks);
        self.digest_counts = digest_counts;
        self.digest_to_page = digest_to_page;
        self.index_page_tokens = page_tokens;
        self.index_epoch = self.cached_epoch;
        self.index_needs_full_rebuild = false;
        self.combined_epochs = None;
        self.combined_peer_id = None;
        self.combined_delta_valid = false;
        self.combined_cached_deltas.clear();
        #[cfg(test)]
        {
            self.full_index_rebuilds = self.full_index_rebuilds.saturating_add(1);
        }
    }

    /// Return the combined set of resident whole-block digests across both
    /// `cached` (`SessionCache`) and `peer` (`DualModePeerBlockCache`), reusing
    /// the cached merged [`Arc`] in O(1) whenever neither epoch changed, and
    /// applying O(changed_blocks) in-place incremental updates when both sides'
    /// bounded delta logs remain valid.
    pub(crate) fn refresh_cached_with_peer(
        &mut self,
        cached: &VecDeque<CachedPrefix>,
        peer: &DualModePeerBlockCache,
        page_tokens: usize,
    ) -> Arc<BTreeSet<BlockDigest>> {
        let session_blocks = self.refresh_cached(cached, page_tokens);
        self.merge_cached_with_peer(session_blocks, peer)
    }

    /// Like [`Self::refresh_cached_with_peer`], using `(ring_id, epoch)` to
    /// skip the O(N) `CachedPrefix` scan in O(1) when the caller's `CachedRing`
    /// is unchanged.
    pub(crate) fn refresh_cached_with_peer_versioned(
        &mut self,
        cached: &VecDeque<CachedPrefix>,
        ring_key: (u64, u64),
        peer: &DualModePeerBlockCache,
        page_tokens: usize,
    ) -> Arc<BTreeSet<BlockDigest>> {
        let session_blocks = self.refresh_cached_versioned(cached, ring_key, page_tokens);
        self.merge_cached_with_peer(session_blocks, peer)
    }

    fn merge_cached_with_peer(
        &mut self,
        session_blocks: Arc<BTreeSet<BlockDigest>>,
        peer: &DualModePeerBlockCache,
    ) -> Arc<BTreeSet<BlockDigest>> {
        if peer.is_empty() {
            self.combined_epochs = None;
            self.combined_peer_id = None;
            self.combined_delta_valid = false;
            self.combined_cached_deltas.clear();
            return session_blocks;
        }
        let pair = (self.cached_epoch, peer.epoch());
        let peer_id = peer.cache_id();
        if self.combined_epochs == Some(pair) && self.combined_peer_id == Some(peer_id) {
            return Arc::clone(&self.combined_blocks);
        }
        if self.combined_delta_valid && self.combined_peer_id == Some(peer_id) {
            if let Some((prev_cached_ep, prev_peer_ep)) = self.combined_epochs {
                if let Some(peer_deltas) = peer.deltas_since(prev_peer_ep) {
                    let merged = Arc::make_mut(&mut self.combined_blocks);
                    if prev_cached_ep != self.cached_epoch {
                        for (digest, added) in self.combined_cached_deltas.drain(..) {
                            if added {
                                merged.insert(digest);
                            } else if !self.digest_counts.contains_key(&digest)
                                && peer.lookup_page(digest).is_none()
                            {
                                merged.remove(&digest);
                            }
                        }
                    } else {
                        self.combined_cached_deltas.clear();
                    }
                    for &(_, digest, added) in peer_deltas {
                        if added {
                            merged.insert(digest);
                        } else if !self.digest_counts.contains_key(&digest)
                            && peer.lookup_page(digest).is_none()
                        {
                            merged.remove(&digest);
                        }
                    }
                    self.combined_epochs = Some(pair);
                    #[cfg(test)]
                    {
                        self.incremental_combined_updates =
                            self.incremental_combined_updates.saturating_add(1);
                    }
                    return Arc::clone(&self.combined_blocks);
                }
            }
        }
        let mut merged = (*self.cached_blocks).clone();
        merged.extend(peer.digests());
        let arc = Arc::new(merged);
        self.combined_blocks = Arc::clone(&arc);
        self.combined_epochs = Some(pair);
        self.combined_peer_id = Some(peer_id);
        self.combined_delta_valid = true;
        self.combined_cached_deltas.clear();
        #[cfg(test)]
        {
            self.full_combined_rebuilds = self.full_combined_rebuilds.saturating_add(1);
        }
        arc
    }

    /// O(1) lookup of the resident physical KV page ID backing `digest` from
    /// the last [`Self::refresh_cached`] snapshot.
    #[must_use]
    pub(crate) fn lookup_cached_block_page(&self, digest: BlockDigest) -> Option<u32> {
        if self.index_needs_full_rebuild {
            return None;
        }
        self.filter_vram_page(self.digest_to_page.get(&digest).and_then(|e| e.page()))
            .map(|(pid, _)| pid)
    }

    /// O(1) lookup of `(phys_page_id, cache_entry_slot)` backing `digest` from
    /// the last [`Self::refresh_cached`] snapshot so callers can pin the owning
    /// `CachedPrefix` entry (`claim_reader`) before binding its physical page.
    #[must_use]
    pub(crate) fn lookup_cached_block_page_and_slot(
        &self,
        digest: BlockDigest,
    ) -> Option<(u32, i64)> {
        if self.index_needs_full_rebuild {
            return None;
        }
        self.filter_vram_page(self.digest_to_page.get(&digest).and_then(|e| e.page()))
    }

    /// Resolve `(phys_page_id, cache_entry_slot)` backing `digest`, hitting the
    /// O(1) `digest_to_page` index when materialized and falling back to the
    /// live `cached_entries` chains when only [`Self::sync_parked_checkpoints`]
    /// has run without building the full block index.
    #[must_use]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn lookup_cached_block_page_and_slot_with(
        &self,
        cached: &VecDeque<CachedPrefix>,
        digest: BlockDigest,
    ) -> Option<(u32, i64)> {
        self.lookup_cached_block_page_slot_pos_with(cached, digest)
            .map(|(pid, slot, _)| (pid, slot))
    }

    /// Like [`Self::lookup_cached_block_page_and_slot_with`], also returning
    /// the owning block offset `pos_hint` within the matched [`CachedPrefix`]
    /// so [`Serving::pin_cached_block`] verifies `entry.pages[pos]` in O(1)
    /// instead of linearly scanning `entry.pages`.
    #[must_use]
    pub(crate) fn lookup_cached_block_page_slot_pos_with(
        &self,
        cached: &VecDeque<CachedPrefix>,
        digest: BlockDigest,
    ) -> Option<(u32, i64, Option<usize>)> {
        if !self.index_needs_full_rebuild && self.index_epoch == self.cached_epoch {
            let (pid, slot, pos_hint) = self.digest_to_page.get(&digest)?.page_slot_pos()?;
            if self.vram_page_limit.is_some_and(|limit| pid >= limit) {
                return None;
            }
            return Some((pid, slot, pos_hint));
        }
        let mut idx = 0usize;
        for entry in cached {
            if !digest_eligible(entry) {
                continue;
            }
            let Some(state) = self.cached_entries.get(idx) else {
                break;
            };
            idx += 1;
            if let Some(pos) = state.chain.hashes().iter().position(|&d| d == digest) {
                if let Some(val) = resolve_vram_indexed_page(entry, pos, self.vram_page_limit) {
                    return val.map(|(pid, slot)| (pid, slot, Some(pos)));
                }
            }
        }
        None
    }

    /// Incrementally publish any newly added or modified non-poisoned
    /// checkpoints in `cached` (both whole-page and non-page-aligned
    /// `--exact-continue` / `--reply-continue` checkpoints with a resident
    /// snapshot row) into `dm`, and prune any checkpoints that were evicted,
    /// poisoned, or demoted since the previous sync. On unchanged rounds this
    /// does zero SHA-256 hashing and acquires zero mutexes; on changed rounds
    /// it updates only `cached_entries` without rebuilding `cached_blocks` or
    /// `digest_to_page`.
    #[cfg(test)]
    pub(crate) fn sync_parked_checkpoints(
        &mut self,
        rank: usize,
        cached: &VecDeque<CachedPrefix>,
        page_tokens: usize,
        dm: &DualModeWorldState,
    ) {
        self.sync_parked_checkpoints_filtered(rank, cached, page_tokens, dm, false, |_| false);
    }

    /// Force the next [`Self::sync_parked_checkpoints_filtered`] call to
    /// re-register all surviving checkpoints and prune stale IDs, even when
    /// the local `cached` queue did not change (e.g. after retiring a slot
    /// from `DualModeWorldState` prior to an aborted mutation).
    pub(crate) fn force_resync_parked(&mut self) {
        self.clear_synced_ids();
        self.synced_epoch = 0;
        self.synced_overflow_epoch = 0;
        self.synced_target = None;
        self.force_prune_parked = true;
    }

    /// Drop all parked-checkpoint sync IDs and their slot index together.
    #[inline]
    fn clear_synced_ids(&mut self) {
        self.synced_ids.clear();
        self.superseded.clear();
        self.synced_slots.clear();
        self.synced_links.clear();
    }

    pub(super) fn needs_parked_prune(&self) -> bool {
        self.force_prune_parked
    }

    fn remove_synced_slots(&mut self, slots: &[i64], mut non_snapshot: impl FnMut(u64)) {
        for slot in slots {
            let mut head = self.synced_slots.remove(slot);
            while let Some(index) = head {
                let (key, next) = &self.synced_links[index];
                let id = self
                    .synced_ids
                    .remove(key)
                    .expect("indexed parked checkpoint");
                if self.superseded.contains_key(&id) {
                    self.force_prune_parked = true;
                }
                if key.1.is_none() {
                    non_snapshot(id);
                }
                head = *next;
            }
        }
    }

    /// Filtered variant of parked-checkpoint sync used by tests and physical-only
    /// callers so virtual rows flagged by `is_virtual_slot` and mismatched
    /// dense-arm checkpoints on MTP boots are never advertised.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn sync_parked_checkpoints_filtered(
        &mut self,
        rank: usize,
        cached: &VecDeque<CachedPrefix>,
        page_tokens: usize,
        dm: &DualModeWorldState,
        require_speculative_arm: bool,
        is_virtual_slot: impl Fn(i64) -> bool,
    ) {
        self.sync_parked_checkpoints_with_sources_inner(
            rank,
            cached,
            None,
            page_tokens,
            dm,
            require_speculative_arm,
            0,
            |slot| {
                if is_virtual_slot(slot) {
                    SnapshotPublishDisposition::NonSnapshot
                } else if let Ok(row) = usize::try_from(slot) {
                    SnapshotPublishDisposition::Snapshot(PeerStateRowSource::StatePoolRow(row))
                } else {
                    SnapshotPublishDisposition::NonSnapshot
                }
            },
        );
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sync_parked_checkpoints_filtered_versioned(
        &mut self,
        rank: usize,
        cached: &VecDeque<CachedPrefix>,
        ring_key: (u64, u64),
        page_tokens: usize,
        dm: &DualModeWorldState,
        require_speculative_arm: bool,
        is_virtual_slot: impl Fn(i64) -> bool,
    ) {
        self.sync_parked_checkpoints_with_sources_versioned(
            rank,
            cached,
            ring_key,
            page_tokens,
            dm,
            require_speculative_arm,
            0,
            |slot| {
                if is_virtual_slot(slot) {
                    SnapshotPublishDisposition::NonSnapshot
                } else if let Ok(row) = usize::try_from(slot) {
                    SnapshotPublishDisposition::Snapshot(PeerStateRowSource::StatePoolRow(row))
                } else {
                    SnapshotPublishDisposition::NonSnapshot
                }
            },
        );
    }

    /// Like [`Self::sync_parked_checkpoints_filtered`], using `CachedRing`
    /// `(ring_id, epoch)` plus `overflow_settled_epoch` to skip the O(N) scan
    /// in O(1) when steady, while publishing settled virtual host/device
    /// overflow checkpoints with their backing [`PeerStateRowSource`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sync_parked_checkpoints_with_sources_versioned(
        &mut self,
        rank: usize,
        cached: &VecDeque<CachedPrefix>,
        ring_key: (u64, u64),
        page_tokens: usize,
        dm: &DualModeWorldState,
        require_speculative_arm: bool,
        overflow_settled_epoch: u64,
        resolve_snapshot_source: impl Fn(i64) -> SnapshotPublishDisposition,
    ) {
        self.sync_parked_checkpoints_with_sources_inner(
            rank,
            cached,
            Some(ring_key),
            page_tokens,
            dm,
            require_speculative_arm,
            overflow_settled_epoch,
            resolve_snapshot_source,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn sync_parked_checkpoints_with_sources_inner(
        &mut self,
        rank: usize,
        cached: &VecDeque<CachedPrefix>,
        ring_key: Option<(u64, u64)>,
        page_tokens: usize,
        dm: &DualModeWorldState,
        require_speculative_arm: bool,
        overflow_settled_epoch: u64,
        resolve_snapshot_source: impl Fn(i64) -> SnapshotPublishDisposition,
    ) {
        let page_tokens = page_tokens.max(1);
        let predecessor = self.cached_epoch;
        let refreshed = match ring_key {
            Some(key) => self.refresh_entries_versioned(cached, key, page_tokens),
            None => self.refresh_entries(cached, page_tokens),
        };
        let target = (rank, std::ptr::from_ref(dm) as usize);
        let target_changed = self.synced_target != Some(target);
        let policy = (require_speculative_arm, page_tokens, self.vram_page_limit);
        let reusable = !target_changed
            && !self.force_prune_parked
            && self.synced_policy == Some(policy)
            && self.synced_overflow_epoch == overflow_settled_epoch
            && self.synced_epoch != 0;
        if reusable && self.synced_epoch == self.cached_epoch {
            return;
        }
        if target_changed {
            self.clear_synced_ids();
            self.synced_target = Some(target);
        }

        // Only this refresh may certify an append. An intervening unpublished
        // refresh, even a same-length rotation, invalidates the old baseline.
        let tail = self
            .tail_append
            .filter(|_| refreshed && reusable && self.synced_epoch == predecessor);
        let (raw_start, mut idx) = tail.unwrap_or_default();
        let mut replacement = tail.is_none().then(|| {
            self.synced_slots.clear();
            self.synced_links.clear();
            FastMap::with_capacity_and_hasher(
                self.cached_entries.len(),
                BuildHasherDefault::default(),
            )
        });
        let mut record = |ids: &mut FastMap<SyncKey, u64>, key: SyncKey, id: u64| {
            if ids.insert(key, id).is_none() {
                let previous = self
                    .synced_slots
                    .insert(key.0.slot, self.synced_links.len());
                self.synced_links.push((key, previous));
            }
        };
        let mut newly_registered = 0usize;
        for entry in cached.range(raw_start..) {
            if !digest_eligible(entry) {
                continue;
            }
            let state = &self.cached_entries[idx];
            idx += 1;
            let sig = state.sig;
            let (snapshot_row, snapshot_source) = match resolve_snapshot_source(entry.slot) {
                SnapshotPublishDisposition::Skip => continue,
                SnapshotPublishDisposition::NonSnapshot => (None, None),
                SnapshotPublishDisposition::Snapshot(source) => {
                    let Some(row) = usize::try_from(entry.slot).ok() else {
                        continue;
                    };
                    (Some(row), Some(source))
                }
            };
            if require_speculative_arm && entry.arm != StateArm::Speculative {
                continue;
            }
            let span = entry.key.span();
            if span == 0 {
                continue;
            }
            let whole_blocks = span / page_tokens;
            let tail_len = span % page_tokens;
            let hashes = state.chain.hashes();
            if hashes.len() != whole_blocks {
                continue;
            }
            // Non-page-aligned `--exact-continue` / `--reply-continue`
            // checkpoints pack their partial tail KV inside `snapshot_row`;
            // without a backed snapshot row they cannot hydrate cross-rank.
            if tail_len > 0 && snapshot_row.is_none() {
                continue;
            }
            if whole_blocks == 0 && tail_len == 0 {
                continue;
            }
            let sync_key = (sig, snapshot_source);
            if let Some(&checkpoint_id) = self.synced_ids.get(&sync_key) {
                if let Some(ids) = replacement.as_mut() {
                    record(ids, sync_key, checkpoint_id);
                }
                continue;
            }
            // Validate page-ID bounds and `vram_page_limit` BEFORE allocating
            // `tail_tokens` / `page_ids` so `HostVmm`-resident L2 entries
            // (~2,000+ entries at warm Host-VMM) skip in zero allocations.
            let pages_valid = if !entry.pages.is_empty() {
                entry.pages.len() >= hashes.len()
                    && entry.pages[..hashes.len()].iter().all(|&p| {
                        u32::try_from(p)
                            .ok()
                            .is_some_and(|pid| self.vram_page_limit.is_none_or(|lim| pid < lim))
                    })
            } else if hashes.is_empty() {
                true
            } else {
                entry.page_base >= 0
                    && entry
                        .page_base
                        .checked_add((hashes.len() - 1) as i64)
                        .and_then(|last| u32::try_from(last).ok())
                        .is_some_and(|last_pid| {
                            self.vram_page_limit.is_none_or(|lim| last_pid < lim)
                        })
            };
            if !pages_valid {
                continue;
            }
            let tail_tokens: Vec<u32> = if tail_len > 0 {
                let tail_start = whole_blocks.saturating_mul(page_tokens);
                let Some(slice) = entry.key.prefix.tokens.get(tail_start..span) else {
                    continue;
                };
                slice.to_vec()
            } else {
                Vec::new()
            };
            let page_ids: Vec<u32> = if !entry.pages.is_empty() {
                entry.pages[..hashes.len()]
                    .iter()
                    .map(|&p| p as u32)
                    .collect()
            } else {
                (0..hashes.len())
                    .map(|i| (entry.page_base + i as i64) as u32)
                    .collect()
            };
            let (checkpoint_id, replaced) = dm.register_parked_checkpoint_with_source(
                rank,
                span,
                hashes.to_vec(),
                tail_tokens,
                page_ids,
                snapshot_row,
                snapshot_source,
            );
            if let Some(old) = replaced {
                let mut aliases = self.superseded.remove(&old).unwrap_or_default();
                aliases.push(old);
                self.superseded.insert(checkpoint_id, aliases);
            }
            record(
                replacement.as_mut().unwrap_or(&mut self.synced_ids),
                sync_key,
                checkpoint_id,
            );
            newly_registered += 1;
            #[cfg(test)]
            {
                self.parked_sync_calls = self.parked_sync_calls.saturating_add(1);
            }
        }
        debug_assert_eq!(idx, self.cached_entries.len());
        if let Some(next_synced) = replacement {
            // A pure append never removes an ID. Full passes also prune
            // relocated entries and explicitly invalidated slots.
            let any_removed =
                self.synced_ids.len().saturating_add(newly_registered) != next_synced.len();
            if any_removed || self.force_prune_parked || (target_changed && !cached.is_empty()) {
                let live_ids: HashSet<u64> = next_synced.values().copied().collect();
                dm.retain_rank_parked_checkpoint_ids(rank, &live_ids);
                // If the winner disappeared, its surviving aliases refer to
                // retired IDs. Recover them in ring order with any arrivals
                // from this pass, so an older alias cannot displace a newly
                // published equal-history source after external retirement.
                let mut stale = HashSet::new();
                self.superseded.retain(|winner, aliases| {
                    aliases.retain(|id| live_ids.contains(id));
                    if !live_ids.contains(winner) {
                        stale.extend(aliases.iter().copied());
                        return false;
                    }
                    !aliases.is_empty()
                });
                if !stale.is_empty() {
                    self.synced_ids
                        .retain(|key, id| !stale.contains(id) && next_synced.contains_key(key));
                    self.force_prune_parked = true;
                    return self.sync_parked_checkpoints_with_sources_inner(
                        rank,
                        cached,
                        ring_key,
                        page_tokens,
                        dm,
                        require_speculative_arm,
                        overflow_settled_epoch,
                        resolve_snapshot_source,
                    );
                }
            }
            self.force_prune_parked = false;
            self.synced_ids = next_synced;
        }
        self.synced_policy = Some(policy);
        self.synced_epoch = self.cached_epoch;
        self.synced_overflow_epoch = overflow_settled_epoch;
    }

    /// Return `whole_blocks` cumulative block digests for one live lane
    /// (`ids ++ out`), padding with deterministic `(lane_id, idx)` fallbacks if
    /// `whole_blocks` exceeds the available token blocks (exact parity with
    /// `build_dual_mode_report`).
    ///
    /// Steady rounds with unchanged `whole_blocks` and token prefix return a
    /// refcounted [`Arc`] clone with zero hashing and zero heap allocation.
    pub(crate) fn lane_block_digests(
        &mut self,
        lane_id: u64,
        ids: &Arc<Vec<u32>>,
        out: &[u32],
        whole_blocks: usize,
        page_tokens: usize,
    ) -> Arc<[BlockDigest]> {
        self.lane_block_digests_inner(
            lane_id,
            ids,
            out,
            whole_blocks,
            page_tokens,
            None,
            DUAL_MODE_DIGEST_DOMAIN,
        )
    }

    /// Like [`Self::lane_block_digests`], seeding a cold/invalidated lane's
    /// [`BlockChain`] from an exact-token-verified prefix of `cached`'s
    /// `prefix_slot` entry so returning multi-turn joins (and cold joins
    /// sharing a cached system+tools head) hash only the newly appended suffix
    /// blocks. Byte-identical to [`Self::lane_block_digests`].
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn lane_block_digests_seeded(
        &mut self,
        lane_id: u64,
        ids: &Arc<Vec<u32>>,
        out: &[u32],
        whole_blocks: usize,
        page_tokens: usize,
        cached: &VecDeque<CachedPrefix>,
        prefix_slot: i64,
    ) -> Arc<[BlockDigest]> {
        self.lane_block_digests_seeded_with_salt(
            lane_id,
            ids,
            out,
            whole_blocks,
            page_tokens,
            cached,
            prefix_slot,
            None,
        )
    }

    /// Like [`Self::lane_block_digests_seeded`], scoping block digests to
    /// [`crate::prefix_cache::CacheSalt::dual_mode_domain`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lane_block_digests_seeded_with_salt(
        &mut self,
        lane_id: u64,
        ids: &Arc<Vec<u32>>,
        out: &[u32],
        whole_blocks: usize,
        page_tokens: usize,
        cached: &VecDeque<CachedPrefix>,
        prefix_slot: i64,
        cache_salt: Option<crate::prefix_cache::CacheSalt>,
    ) -> Arc<[BlockDigest]> {
        let hint = (prefix_slot >= 0).then_some((cached, prefix_slot));
        let domain = crate::prefix_cache::CacheSalt::dual_mode_domain(cache_salt);
        self.lane_block_digests_inner(lane_id, ids, out, whole_blocks, page_tokens, hint, domain)
    }

    #[allow(clippy::too_many_arguments)]
    fn lane_block_digests_inner(
        &mut self,
        lane_id: u64,
        ids: &Arc<Vec<u32>>,
        out: &[u32],
        whole_blocks: usize,
        page_tokens: usize,
        prefix_hint: Option<(&VecDeque<CachedPrefix>, i64)>,
        domain: [u8; 32],
    ) -> Arc<[BlockDigest]> {
        let page_tokens = page_tokens.max(1);
        let avail_blocks = ids.len().saturating_add(out.len()) / page_tokens;
        let target_real = avail_blocks.min(whole_blocks);

        let entry = self.ensure_lane_chain_with_hint(
            lane_id,
            ids,
            out,
            target_real,
            page_tokens,
            prefix_hint,
            domain,
        );
        if entry.cached_whole_blocks == whole_blocks && entry.cached_real_blocks == target_real {
            return Arc::clone(&entry.cached_slice);
        }

        let mut digests = Vec::with_capacity(whole_blocks);
        digests.extend_from_slice(&entry.chain.hashes()[..target_real]);
        while digests.len() < whole_blocks {
            let mut fallback = [0u8; 16];
            let idx = digests.len() as u64;
            fallback[..8].copy_from_slice(&lane_id.to_le_bytes());
            fallback[8..].copy_from_slice(&idx.to_le_bytes());
            digests.push(fallback);
        }
        let slice: Arc<[BlockDigest]> = Arc::from(digests.into_boxed_slice());
        entry.cached_whole_blocks = whole_blocks;
        entry.cached_real_blocks = target_real;
        entry.cached_slice = Arc::clone(&slice);
        slice
    }

    /// Return only the newly completed whole-block digests in
    /// `before_blocks..after_blocks` after a narrow speculative decode step,
    /// advancing the cached lane chain incrementally so the very next
    /// `build_dual_mode_report` hits warm state with zero re-hashing.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn newly_completed_lane_blocks(
        &mut self,
        lane_id: u64,
        ids: &Arc<Vec<u32>>,
        out: &[u32],
        before_blocks: usize,
        after_blocks: usize,
        page_tokens: usize,
    ) -> Vec<BlockDigest> {
        self.newly_completed_lane_blocks_with_salt(
            lane_id,
            ids,
            out,
            before_blocks,
            after_blocks,
            page_tokens,
            None,
        )
    }

    /// Like [`Self::newly_completed_lane_blocks`], scoping block digests to
    /// [`crate::prefix_cache::CacheSalt::dual_mode_domain`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn newly_completed_lane_blocks_with_salt(
        &mut self,
        lane_id: u64,
        ids: &Arc<Vec<u32>>,
        out: &[u32],
        before_blocks: usize,
        after_blocks: usize,
        page_tokens: usize,
        cache_salt: Option<crate::prefix_cache::CacheSalt>,
    ) -> Vec<BlockDigest> {
        if after_blocks <= before_blocks || page_tokens == 0 {
            return Vec::new();
        }
        let avail_blocks = ids.len().saturating_add(out.len()) / page_tokens;
        let target_real = avail_blocks.min(after_blocks);
        let domain = crate::prefix_cache::CacheSalt::dual_mode_domain(cache_salt);
        let entry = self.ensure_lane_chain_with_hint(
            lane_id,
            ids,
            out,
            target_real,
            page_tokens,
            None,
            domain,
        );
        entry
            .chain
            .hashes()
            .get(before_blocks..target_real)
            .unwrap_or(&[])
            .to_vec()
    }

    fn seed_lane_chain_from_cached(
        &self,
        ids: &[u32],
        target_real: usize,
        page_tokens: usize,
        cached: &VecDeque<CachedPrefix>,
        prefix_slot: i64,
        domain: [u8; 32],
    ) -> Option<BlockChain> {
        if prefix_slot < 0 || self.cached_page_tokens != page_tokens || target_real == 0 {
            return None;
        }
        let ids_whole = (ids.len() / page_tokens).min(target_real);
        if ids_whole == 0 {
            return None;
        }
        let ids_cap = ids_whole.saturating_mul(page_tokens);
        let mut np_idx = 0usize;
        let mut found = None;
        for entry in cached {
            if !digest_eligible(entry) {
                continue;
            }
            if entry.slot == prefix_slot {
                found = Some((np_idx, entry));
                break;
            }
            np_idx += 1;
        }
        let (idx, parent_entry) = found?;
        let parent_sig = CachedEntrySig::of(parent_entry);
        let state = self
            .cached_entries
            .get(idx)
            .filter(|s| s.sig == parent_sig)
            .or_else(|| self.cached_entries.iter().find(|s| s.sig == parent_sig))?;
        if state.chain.domain() != domain {
            return None;
        }
        let parent_tokens = parent_entry.key.prefix.tokens.as_slice();
        let res = state
            .chain
            .longest_matching_resumable_prefix(ids, parent_tokens, ids_cap, 0)?;
        state.chain.extend_from_prefix(&ids[..ids_cap], res)
    }

    fn seed_lane_chain_from_peers(
        &self,
        lane_id: u64,
        ids: &[u32],
        target_real: usize,
        page_tokens: usize,
        domain: [u8; 32],
    ) -> Option<BlockChain> {
        let ids_cap = ids.len().min(target_real.saturating_mul(page_tokens));
        let peers = self
            .lanes
            .iter()
            .filter(|&(&id, _)| id != lane_id)
            .map(|(_, lane)| lane.prompt_seed());
        extend_best_seed(page_tokens, domain, &ids[..ids_cap], peers)
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_lane_chain_with_hint(
        &mut self,
        lane_id: u64,
        ids: &Arc<Vec<u32>>,
        out: &[u32],
        target_real: usize,
        page_tokens: usize,
        prefix_hint: Option<(&VecDeque<CachedPrefix>, i64)>,
        domain: [u8; 32],
    ) -> &mut LiveLaneDigestState {
        let already_valid = self.lanes.get(&lane_id).is_some_and(|entry| {
            Arc::ptr_eq(&entry.ids, ids)
                && entry.ids_len == ids.len()
                && entry.page_tokens == page_tokens
                && entry.chain.domain() == domain
                && out.len() >= entry.out_len
                && (entry.hashed_out_tokens == 0
                    || out.get(entry.hashed_out_tokens - 1).copied() == entry.hashed_out_last)
        });

        let seeded_chain = if !already_valid {
            prefix_hint
                .and_then(|(cached, prefix_slot)| {
                    self.seed_lane_chain_from_cached(
                        ids,
                        target_real,
                        page_tokens,
                        cached,
                        prefix_slot,
                        domain,
                    )
                })
                .or_else(|| {
                    self.seed_lane_chain_from_peers(lane_id, ids, target_real, page_tokens, domain)
                })
        } else {
            None
        };

        let entry = self
            .lanes
            .entry(lane_id)
            .or_insert_with(|| LiveLaneDigestState {
                ids: Arc::clone(ids),
                ids_len: ids.len(),
                out_len: 0,
                hashed_out_tokens: 0,
                hashed_out_last: None,
                page_tokens,
                chain: BlockChain::new(page_tokens, domain, &[]),
                cached_whole_blocks: usize::MAX,
                cached_real_blocks: usize::MAX,
                cached_slice: Arc::from([]),
            });

        if !already_valid {
            entry.ids = Arc::clone(ids);
            entry.ids_len = ids.len();
            entry.out_len = 0;
            entry.hashed_out_tokens = 0;
            entry.hashed_out_last = None;
            entry.page_tokens = page_tokens;
            entry.chain = seeded_chain.unwrap_or_else(|| BlockChain::new(page_tokens, domain, &[]));
            entry.cached_whole_blocks = usize::MAX;
            entry.cached_real_blocks = usize::MAX;
            entry.cached_slice = Arc::from([]);
        }

        if target_real > entry.chain.blocks() {
            entry
                .chain
                .append_whole_blocks_from_pair(ids, out, target_real);
            entry.hashed_out_tokens = entry.chain.covered_tokens().saturating_sub(ids.len());
            entry.hashed_out_last = entry
                .hashed_out_tokens
                .checked_sub(1)
                .and_then(|i| out.get(i).copied());
        }
        entry.out_len = out.len();
        entry
    }

    /// True when any per-lane digest state is currently cached.
    #[must_use]
    pub(crate) fn has_lanes(&self) -> bool {
        !self.lanes.is_empty()
    }

    /// Number of per-lane digest entries currently cached.
    #[must_use]
    #[cfg(test)]
    pub(crate) fn lane_count(&self) -> usize {
        self.lanes.len()
    }

    /// Prune retired lanes so per-lane digest state stays bounded by live concurrency.
    pub(crate) fn retain_lanes(&mut self, active_ids: &BTreeSet<u64>) {
        self.lanes.retain(|id, _| active_ids.contains(id));
    }

    /// Prune retired lanes against a slice of live `lane_id`s without allocating
    /// a `BTreeSet` for typical rank batches (`<= 64` lanes).
    pub(crate) fn retain_live_slice(&mut self, active_ids: &[u64]) -> usize {
        if self.lanes.is_empty() {
            return 0;
        }
        let before = self.lanes.len();
        if active_ids.is_empty() {
            self.lanes.clear();
            return before;
        }
        if active_ids.len() <= 64 {
            self.lanes.retain(|id, _| active_ids.contains(id));
        } else {
            let active_set: BTreeSet<u64> = active_ids.iter().copied().collect();
            self.lanes.retain(|id, _| active_set.contains(id));
        }
        before - self.lanes.len()
    }

    /// Clear all per-lane digest state when retiring a `DualModeEpochState` so
    /// prompt token buffers are released and lane IDs never collide across epochs,
    /// while preserving cached-prefix chains and block indices.
    pub(crate) fn clear_lanes(&mut self) {
        self.lanes.clear();
    }

    #[cfg(test)]
    pub(crate) fn cached_rebuilds(&self) -> usize {
        self.cached_rebuilds
    }

    #[cfg(test)]
    pub(crate) fn full_index_rebuilds(&self) -> usize {
        self.full_index_rebuilds
    }

    #[cfg(test)]
    pub(crate) fn incremental_index_updates(&self) -> usize {
        self.incremental_index_updates
    }

    #[cfg(test)]
    pub(crate) fn stale_digest_rescans(&self) -> usize {
        self.stale_digest_rescans
    }

    #[cfg(test)]
    pub(crate) fn full_combined_rebuilds(&self) -> usize {
        self.full_combined_rebuilds
    }

    #[cfg(test)]
    pub(crate) fn incremental_combined_updates(&self) -> usize {
        self.incremental_combined_updates
    }

    #[cfg(test)]
    pub(crate) fn cached_entry_hashed_blocks(&self, slot: i64) -> Option<usize> {
        self.cached_entries
            .iter()
            .find(|s| s.sig.slot == slot)
            .map(|s| s.chain.hashed_blocks())
    }

    #[cfg(test)]
    pub(crate) fn parked_sync_calls(&self) -> usize {
        self.parked_sync_calls
    }

    #[cfg(test)]
    pub(crate) fn lane_hashed_blocks(&self, lane_id: u64) -> usize {
        self.lanes
            .get(&lane_id)
            .map_or(0, |s| s.chain.hashed_blocks())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual_mode::DualModePolicy;
    use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};

    fn make_identity(tokens: Vec<u32>) -> PackageIdentity {
        PackageIdentity::new(PrefixIdentity {
            tokens: tokens.into(),
            render: RenderIdentity {
                style: 0,
                thinking: false,
            },
            images: Vec::new(),
            page_tokens: 16,
        })
    }

    pub(super) fn make_cached(
        slot: i64,
        seq: u64,
        tokens: Vec<u32>,
        pages: Vec<i32>,
        page_base: i64,
        stored_pages: usize,
        poisoned: bool,
    ) -> CachedPrefix {
        CachedPrefix {
            key: make_identity(tokens),
            slot,
            page_base,
            pages,
            lease: None,
            stored_pages,
            page_count: stored_pages,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned,
            host_origin: None,
            writer: None,
            seq,
            last_used: seq,
            last_active_ms: 0,
            arm: StateArm::Speculative,
            chain: None,
            link: None,
        }
    }

    pub(super) fn oracle_digests(tokens: &[u32], page_tokens: usize) -> Vec<BlockDigest> {
        if page_tokens == 0 || tokens.len() < page_tokens {
            return Vec::new();
        }
        BlockChain::new(page_tokens, [0u8; 32], tokens)
            .hashes()
            .to_vec()
    }

    #[test]
    fn cached_refresh_lookup_and_parked_sync_match_oracle_with_zero_steady_work() {
        let page_tokens = 16usize;
        let t1: Vec<u32> = (0..32u32).map(|i| 100 + i).collect(); // 2 whole blocks (exact page multiple)
        let t2: Vec<u32> = (0..32u32).map(|i| 100 + i).collect(); // duplicate prefix, later pages
        let t3: Vec<u32> = (0..48u32).map(|i| 500 + i).collect(); // 3 whole blocks, legacy page_base
        let t_exact_continue: Vec<u32> = (0..40u32).map(|i| 700 + i).collect(); // non-page-aligned (--exact-continue)

        let mut cached = VecDeque::new();
        cached.push_back(make_cached(10, 1, t1.clone(), vec![7, 8], 0, 2, false));
        cached.push_back(make_cached(11, 2, t2.clone(), vec![70, 80], 0, 2, false));
        cached.push_back(make_cached(12, 3, t3.clone(), vec![], 200, 3, false));
        cached.push_back(make_cached(
            13,
            4,
            (0..32u32).map(|i| 900 + i).collect(),
            vec![99, 100],
            0,
            2,
            true, // poisoned: must be ignored
        ));
        cached.push_back(make_cached(
            15,
            5,
            t_exact_continue.clone(),
            vec![301, 302, 303],
            0,
            3,
            false,
        ));

        let mut cache = DualModeDigestCache::default();
        let dm = DualModeWorldState::new(DualModePolicy::for_narrow_lanes(4, 24));

        let blocks1 = cache.refresh_cached(&cached, page_tokens);
        assert_eq!(cache.cached_rebuilds(), 1);

        let mut expected_set = BTreeSet::new();
        let d1 = oracle_digests(&t1, page_tokens);
        let d3 = oracle_digests(&t3, page_tokens);
        let d_ec = oracle_digests(&t_exact_continue, page_tokens);
        for d in d1.iter().chain(d3.iter()).chain(d_ec.iter()) {
            expected_set.insert(*d);
        }
        assert_eq!(*blocks1, expected_set);

        // First-entry-wins page + cache-slot resolution (t1 beats t2; t3 uses legacy page_base + pos).
        assert_eq!(cache.lookup_cached_block_page(d1[0]), Some(7));
        assert_eq!(
            cache.lookup_cached_block_page_and_slot(d1[0]),
            Some((7, 10))
        );
        assert_eq!(cache.lookup_cached_block_page(d1[1]), Some(8));
        assert_eq!(cache.lookup_cached_block_page(d3[0]), Some(200));
        assert_eq!(
            cache.lookup_cached_block_page_and_slot(d3[2]),
            Some((202, 12))
        );
        assert_eq!(cache.lookup_cached_block_page([0xee; 16]), None);

        // Steady round: 0 rebuilds, identical Arc pointer!
        let blocks2 = cache.refresh_cached(&cached, page_tokens);
        assert_eq!(cache.cached_rebuilds(), 1);
        assert!(Arc::ptr_eq(&blocks1, &blocks2));

        // Sync parked checkpoints: registers all 4 non-poisoned entries (the 3
        // whole-block entries plus non-page-aligned `--exact-continue` entry 5),
        // then 0 mutex registrations on steady rounds.
        cache.sync_parked_checkpoints(0, &cached, page_tokens, &dm);
        assert_eq!(cache.parked_sync_calls(), 4);
        let count_after_first = dm.parked_checkpoint_count();
        assert_eq!(count_after_first, 3); // t1 and t2 deduplicate; t3 + t_exact_continue remain
        for _ in 0..10 {
            cache.sync_parked_checkpoints(0, &cached, page_tokens, &dm);
        }
        assert_eq!(cache.parked_sync_calls(), 4);

        // Lookup hydration succeeds cleanly alongside non-page-aligned `--exact-continue` entries!
        let mut prompt_blocks = d3.clone();
        prompt_blocks.push([0x55; 16]);
        let empty_cached = vec![BTreeSet::new(); 4];
        let hyd = dm
            .lookup_parked_hydration(
                &prompt_blocks,
                48 + 8,
                None,
                4,
                &empty_cached,
                &[128; 4],
                crate::dual_mode::TransferGeometry {
                    page_tokens,
                    ..Default::default()
                },
                false,
            )
            .expect("lookup_parked_hydration must not fail with InconsistentLanePages")
            .expect("whole-block t3 checkpoint must hydrate");
        assert_eq!(hyd.0.hit_tokens, 48);
        assert_eq!(hyd.1, Some(12));

        // Exact-continue non-page-aligned entry 5 (`40` tokens) hydrates when
        // `prompt_token_ids` matches its 8-token tail!
        let mut prompt_ec = t_exact_continue.clone();
        prompt_ec.extend(800..806u32);
        let hyd_ec = dm
            .lookup_parked_hydration(
                &d_ec,
                prompt_ec.len(),
                Some(&prompt_ec),
                4,
                &empty_cached,
                &[128; 4],
                crate::dual_mode::TransferGeometry {
                    page_tokens,
                    ..Default::default()
                },
                false,
            )
            .expect("exact-continue lookup must succeed")
            .expect("exact-continue entry 5 must hydrate");
        assert_eq!(hyd_ec.0.hit_blocks, 2);
        assert_eq!(hyd_ec.0.hit_tokens, 40);
        assert_eq!(hyd_ec.1, Some(15));

        // In-place extension of entry 1 (seq=1) by 1 whole block (48 tokens): hashes ONLY 1 new block!
        let mut t1_ext = t1.clone();
        t1_ext.extend(132..148u32); // 48 tokens -> 3 whole blocks
        cached[0].key = make_identity(t1_ext.clone());
        cached[0].pages.push(9);
        cached[0].stored_pages = 3;
        cached[0].slot = 14;

        let blocks3 = cache.refresh_cached(&cached, page_tokens);
        assert_eq!(cache.cached_rebuilds(), 2);
        let d1_ext = oracle_digests(&t1_ext, page_tokens);
        assert_eq!(d1_ext.len(), 3);
        assert!(blocks3.contains(&d1_ext[2]));
        assert_eq!(cache.lookup_cached_block_page(d1_ext[2]), Some(9));
        // Only the 1 extended entry re-registers on next parked sync!
        cache.sync_parked_checkpoints(0, &cached, page_tokens, &dm);
        assert_eq!(cache.parked_sync_calls(), 5);

        // Poisoning entry 1 removes its unique block, hands d1[0..2] to entry 2 (pages 70, 80),
        // and prunes the stale extended checkpoint from `dm.parked_checkpoints`.
        cached[0].poisoned = true;
        let blocks4 = cache.refresh_cached(&cached, page_tokens);
        assert!(!blocks4.contains(&d1_ext[2]));
        assert_eq!(cache.lookup_cached_block_page(d1[0]), Some(70));
        assert_eq!(cache.lookup_cached_block_page(d1[1]), Some(80));
        cache.sync_parked_checkpoints(0, &cached, page_tokens, &dm);
        assert_eq!(dm.parked_checkpoint_count(), 3); // t2 + t3 + t_exact_continue remain
                                                     // Evicting t3 removes it immediately from `dm.parked_checkpoints`.
        cached.remove(2);
        cache.sync_parked_checkpoints(0, &cached, page_tokens, &dm);
        assert_eq!(dm.parked_checkpoint_count(), 2);

        // `refresh_cached_with_peer` merges follower `DualModePeerBlockCache` digests
        // and reuses the merged Arc pointer in O(1) while both epochs are unchanged.
        let mut peer_cache = DualModePeerBlockCache::default();
        let peer_digest = [0x42; 16];
        peer_cache.insert(peer_digest, 501, None);
        let merged1 = cache.refresh_cached_with_peer(&cached, &peer_cache, page_tokens);
        assert!(merged1.contains(&peer_digest));
        assert!(merged1.contains(&d1[0]));
        let merged2 = cache.refresh_cached_with_peer(&cached, &peer_cache, page_tokens);
        assert!(Arc::ptr_eq(&merged1, &merged2));
    }

    #[test]
    fn lane_block_digests_and_newly_completed_blocks_match_oracle_with_zero_steady_hashing() {
        let page_tokens = 16usize;
        let lane_id = 0x0001_0000_0000_002a_u64;
        let ids = Arc::new((0..37u32).map(|i| 1000 + i).collect::<Vec<_>>()); // 2 whole + 5 tail
        let mut out = Vec::new();
        let mut cache = DualModeDigestCache::default();

        // First call during prefill (consumed < prompt_len -> only 1 block hashed).
        let d_prefill = cache.lane_block_digests(lane_id, &ids, &out, 1, page_tokens);
        assert_eq!(d_prefill.as_ref(), &oracle_digests(&ids, page_tokens)[..1]);
        assert_eq!(cache.lane_hashed_blocks(lane_id), 1);

        // Full prompt consumed (2 blocks) + steady decode before crossing 48 tokens (block 3).
        let d_two = cache.lane_block_digests(lane_id, &ids, &out, 2, page_tokens);
        assert_eq!(cache.lane_hashed_blocks(lane_id), 2);
        for tok in 0..10u32 {
            out.push(2000 + tok); // total 38..=47 tokens (still 2 whole blocks)
            let again = cache.lane_block_digests(lane_id, &ids, &out, 2, page_tokens);
            assert!(Arc::ptr_eq(&d_two, &again));
            assert_eq!(cache.lane_hashed_blocks(lane_id), 2);
        }

        // Cross block 3 (token #48) via `newly_completed_lane_blocks`, then report round!
        out.push(2010); // total 48 tokens -> 3 whole blocks
        let newly = cache.newly_completed_lane_blocks(lane_id, &ids, &out, 2, 3, page_tokens);
        assert_eq!(cache.lane_hashed_blocks(lane_id), 3);
        let mut all = (*ids).clone();
        all.extend_from_slice(&out);
        let expected = oracle_digests(&all, page_tokens);
        assert_eq!(newly, vec![expected[2]]);

        let d_three = cache.lane_block_digests(lane_id, &ids, &out, 3, page_tokens);
        assert_eq!(d_three.as_ref(), expected.as_slice());
        assert_eq!(cache.lane_hashed_blocks(lane_id), 3); // 0 extra hashes!

        // Deterministic fallback padding when consumed whole_blocks exceeds ids+out blocks.
        let d_padded = cache.lane_block_digests(lane_id, &ids, &out, 5, page_tokens);
        assert_eq!(d_padded.len(), 5);
        assert_eq!(&d_padded[..3], expected.as_slice());
        for idx in 3..5u64 {
            let mut fb = [0u8; 16];
            fb[..8].copy_from_slice(&lane_id.to_le_bytes());
            fb[8..].copy_from_slice(&idx.to_le_bytes());
            assert_eq!(d_padded[idx as usize], fb);
        }

        // Retaining active lanes prunes retired lane state.
        cache.retain_lanes(&BTreeSet::new());
        assert_eq!(cache.lane_hashed_blocks(lane_id), 0);
    }

    fn oracle_cached_index(
        cached: &VecDeque<CachedPrefix>,
        page_tokens: usize,
    ) -> (
        BTreeSet<BlockDigest>,
        HashMap<BlockDigest, Option<(u32, i64)>>,
    ) {
        let mut blocks = BTreeSet::new();
        let mut pages = HashMap::new();
        for entry in cached {
            if entry.poisoned || entry.row_reuse_inflight || !entry.key.prefix.images.is_empty() {
                continue;
            }
            let hashes = oracle_digests(&entry.key.prefix.tokens, page_tokens);
            for (pos, &digest) in hashes.iter().enumerate() {
                blocks.insert(digest);
                if let Some(val) = resolve_entry_page(entry, pos) {
                    pages.entry(digest).or_insert(val);
                }
            }
        }
        (blocks, pages)
    }

    #[test]
    fn sync_parked_checkpoints_skips_full_index_rebuild_in_wide_mode() {
        let page_tokens = 16usize;
        let shared_prefix: Vec<u32> = (0..160u32).collect(); // 10 shared blocks
        let mut cached = VecDeque::new();
        for i in 0..32u64 {
            let mut toks = shared_prefix.clone();
            toks.extend((0..96u32).map(|k| 10_000 + (i as u32) * 200 + k)); // +6 unique blocks
            let pages: Vec<i32> = (0..16i32).map(|p| (i as i32) * 32 + p).collect();
            cached.push_back(make_cached(i as i64, i + 1, toks, pages, 0, 16, false));
        }
        let mut cache = DualModeDigestCache::default();
        let dm = DualModeWorldState::new(DualModePolicy::for_narrow_lanes(4, 24));

        // Simulate 40 Wide-mode request completions rotating the prefix cache:
        // `sync_parked_checkpoints` must publish checkpoints without ever
        // constructing `cached_blocks` or `digest_to_page`.
        for step in 0..40u64 {
            cache.sync_parked_checkpoints(0, &cached, page_tokens, &dm);
            cached.pop_front();
            let seq = 100 + step;
            let mut toks = shared_prefix.clone();
            toks.extend((0..96u32).map(|k| 50_000 + (step as u32) * 200 + k));
            let pages: Vec<i32> = (0..16i32)
                .map(|p| 10_000 + (step as i32) * 32 + p)
                .collect();
            cached.push_back(make_cached(seq as i64, seq, toks, pages, 0, 16, false));
        }
        cache.sync_parked_checkpoints(0, &cached, page_tokens, &dm);

        assert_eq!(cache.full_index_rebuilds(), 0);
        assert_eq!(cache.incremental_index_updates(), 0);
        assert!(cache.parked_sync_calls() >= 72);
        assert!(cache.empty_blocks().is_empty());

        // When a transition boundary finally requests `refresh_cached`, it builds
        // the exact oracle index on demand.
        let blocks = cache.refresh_cached(&cached, page_tokens);
        let (exp_blocks, exp_pages) = oracle_cached_index(&cached, page_tokens);
        assert_eq!(*blocks, exp_blocks);
        assert_eq!(cache.full_index_rebuilds(), 1);
        for (&d, &exp) in &exp_pages {
            assert_eq!(cache.lookup_cached_block_page_and_slot(d), exp);
        }
    }

    #[test]
    fn incremental_refresh_cached_matches_oracle_across_rotations_shared_prefixes_and_edge_cases() {
        let page_tokens = 16usize;
        let shared_prefix: Vec<u32> = (0..96u32).collect(); // 6 shared blocks
        let mut cached = VecDeque::new();
        for i in 0..16u64 {
            let mut toks = shared_prefix.clone();
            toks.extend((0..64u32).map(|k| 1_000 + (i as u32) * 100 + k)); // +4 unique blocks
            let pages: Vec<i32> = (0..10i32).map(|p| (i as i32) * 20 + p).collect();
            cached.push_back(make_cached(i as i64, i + 1, toks, pages, 0, 10, false));
        }
        // Add an entry with a negative page id at pos 0 (must win as `Some(None)` when first)
        // and an entry with `stored_pages < blocks` (`resolved == None` on trailing blocks).
        let neg_toks: Vec<u32> = (0..32u32).map(|k| 90_000 + k).collect();
        cached.push_back(make_cached(
            50,
            50,
            neg_toks.clone(),
            vec![-1, 501],
            0,
            2,
            false,
        ));
        cached.push_back(make_cached(51, 51, neg_toks, vec![600, 601], 0, 2, false));
        let partial_toks: Vec<u32> = (0..48u32).map(|k| 95_000 + k).collect();
        cached.push_back(make_cached(
            52,
            52,
            partial_toks.clone(),
            vec![],
            700,
            1,
            false,
        ));
        cached.push_back(make_cached(53, 53, partial_toks, vec![], 800, 3, false));

        let mut cache = DualModeDigestCache::default();
        let assert_parity =
            |cache: &mut DualModeDigestCache, cached: &VecDeque<CachedPrefix>, pt: usize| {
                let got_blocks = cache.refresh_cached(cached, pt);
                let (exp_blocks, exp_pages) = oracle_cached_index(cached, pt);
                assert_eq!(*got_blocks, exp_blocks);
                for &d in &exp_blocks {
                    let exp = exp_pages.get(&d).copied().flatten();
                    assert_eq!(
                        cache.lookup_cached_block_page_and_slot(d),
                        exp,
                        "digest {d:?}"
                    );
                }
                assert_eq!(cache.lookup_cached_block_page([0xdd; 16]), None);
            };

        // Initial build = 1 full index build.
        assert_parity(&mut cache, &cached, page_tokens);
        assert_eq!(cache.full_index_rebuilds(), 1);
        assert_eq!(cache.incremental_index_updates(), 0);

        // 1. Steady front-evict + tail-push rotations (shared prefix hands over cleanly
        //    to the new front entry, unique blocks drop/insert in O(changed_blocks)).
        for step in 0..10u64 {
            cached.pop_front();
            let seq = 200 + step;
            let mut toks = shared_prefix.clone();
            toks.extend((0..64u32).map(|k| 30_000 + (step as u32) * 100 + k));
            let pages: Vec<i32> = (0..10i32)
                .map(|p| 20_000 + (step as i32) * 20 + p)
                .collect();
            cached.push_back(make_cached(seq as i64, seq, toks, pages, 0, 10, false));
            assert_parity(&mut cache, &cached, page_tokens);
        }
        assert_eq!(
            cache.full_index_rebuilds(),
            1,
            "single-step cache rotations must update incrementally without full BTreeSet rebuild"
        );
        assert_eq!(cache.incremental_index_updates(), 10);

        // 2. Poisoning the negative-page winner hands pos 0 to entry seq=51 (page 600).
        let neg_idx = cached.iter().position(|e| e.seq == 50).unwrap();
        cached[neg_idx].poisoned = true;
        assert_parity(&mut cache, &cached, page_tokens);
        assert_eq!(cache.full_index_rebuilds(), 1);

        // 3. In-place extension of an interior entry (non-tail edit).
        let mid_idx = 2usize;
        let mut ext_toks = cached[mid_idx].key.prefix.tokens.to_vec();
        ext_toks.extend(77_000..77_032u32);
        cached[mid_idx].key = make_identity(ext_toks);
        cached[mid_idx].pages.extend([9_001, 9_002]);
        cached[mid_idx].stored_pages += 2;
        assert_parity(&mut cache, &cached, page_tokens);
        assert_eq!(cache.full_index_rebuilds(), 1);

        // 4a. Promoting an entry to front (`promote_hit_to_front`, `k -> 0`)
        //     updates `digest_to_page` in O(entry_blocks) without rebuilding
        //     `cached_blocks` or `digest_counts`, preserving exact first-entry-wins order.
        cached.swap(0, 1);
        assert_parity(&mut cache, &cached, page_tokens);
        assert_eq!(cache.full_index_rebuilds(), 1);

        // 4b. Arbitrary non-front reordering falls back cleanly to a full rebuild
        //     and preserves exact first-entry-wins order.
        cached.swap(1, 2);
        assert_parity(&mut cache, &cached, page_tokens);
        assert_eq!(cache.full_index_rebuilds(), 2);

        // 5. Changing `page_tokens` triggers a clean full rebuild.
        assert_parity(&mut cache, &cached, 8);
        assert_eq!(cache.full_index_rebuilds(), 3);
    }

    #[test]
    fn parked_sync_retains_2048_c512_checkpoints_and_prunes_evicted_by_id() {
        use crate::dual_mode::runtime::DualModeWorldState;
        use crate::dual_mode::{DualModePolicy, TransferGeometry};

        let dm = DualModeWorldState::new(DualModePolicy::for_narrow_lanes(4, 32));
        let page_tokens = 4usize;
        let mut caches: Vec<DualModeDigestCache> =
            (0..4).map(|_| DualModeDigestCache::default()).collect();
        let mut deques: Vec<VecDeque<CachedPrefix>> = (0..4).map(|_| VecDeque::new()).collect();

        // Populate 4 ranks × 512 = 2,048 resident checkpoints (C512 DP4-EP4).
        for rank in 0..4usize {
            for i in 0..512usize {
                let base = (rank as u32) * 100_000 + (i as u32) * 16 + 1;
                let toks: Vec<u32> = (base..base + 12).collect();
                let pages = vec![(i * 3) as i32, (i * 3 + 1) as i32, (i * 3 + 2) as i32];
                deques[rank].push_back(make_cached(
                    (129 + i) as i64,
                    (i + 1) as u64,
                    toks,
                    pages,
                    0,
                    3,
                    false,
                ));
            }
            caches[rank].sync_parked_checkpoints(rank, &deques[rank], page_tokens, &dm);
            assert_eq!(caches[rank].parked_sync_calls(), 512);
        }

        // Rank 0's earliest checkpoint must still be present (not FIFO-evicted at 1024).
        let first_r0_toks: Vec<u32> = (1..13u32).collect();
        let first_r0_digests = oracle_digests(&first_r0_toks, page_tokens);
        let peer_blocks: Vec<BTreeSet<BlockDigest>> = vec![BTreeSet::new(); 4];
        let free_pages = vec![1024usize; 4];
        let geometry = TransferGeometry {
            page_tokens,
            ..TransferGeometry::default()
        };
        let hit = dm
            .lookup_parked_hydration(
                &first_r0_digests,
                first_r0_toks.len(),
                Some(&first_r0_toks),
                4,
                &peer_blocks,
                &free_pages,
                geometry,
                true,
            )
            .expect("lookup");
        assert!(
            hit.is_some(),
            "earliest rank-0 checkpoint must survive 4 × 512 parked registrations"
        );

        // Appending one new checkpoint on rank 0 registers only that 1 entry.
        let extra_toks: Vec<u32> = (900_000..900_012u32).collect();
        deques[0].push_back(make_cached(
            641,
            999,
            extra_toks,
            vec![9000, 9001, 9002],
            0,
            3,
            false,
        ));
        caches[0].sync_parked_checkpoints(0, &deques[0], page_tokens, &dm);
        assert_eq!(caches[0].parked_sync_calls(), 513);

        // Evicting rank 0's first entry prunes it cleanly by compact checkpoint_id.
        deques[0].pop_front();
        caches[0].sync_parked_checkpoints(0, &deques[0], page_tokens, &dm);
        let after_evict = dm
            .lookup_parked_hydration(
                &first_r0_digests,
                first_r0_toks.len(),
                Some(&first_r0_toks),
                4,
                &peer_blocks,
                &free_pages,
                geometry,
                true,
            )
            .expect("lookup after evict");
        assert!(
            after_evict.is_none(),
            "evicted rank-0 checkpoint must be pruned from parked table"
        );
    }

    #[test]
    fn refresh_cached_with_peer_applies_incremental_deltas_and_handles_overlap_and_overflow() {
        use ember_core::{KvHygiene, PagePool};

        let page_tokens = 16usize;
        let t_shared: Vec<u32> = (0..32u32).map(|i| 10 + i).collect();
        let t_extra: Vec<u32> = (0..32u32).map(|i| 200 + i).collect();
        let shared_hashes = oracle_digests(&t_shared, page_tokens);
        let extra_hashes = oracle_digests(&t_extra, page_tokens);

        let mut cached = VecDeque::new();
        cached.push_back(make_cached(0, 1, t_shared.clone(), vec![1, 2], 0, 2, false));

        let pool = PagePool::with_hygiene(64, KvHygiene::Strict);
        let mut peer = DualModePeerBlockCache::default();
        let d_peer_only = [0xAA; 16];
        let l1 = pool.lease(1).unwrap();
        peer.insert(shared_hashes[0], l1.pages()[0] as u32, Some(l1));
        let l2 = pool.lease(1).unwrap();
        peer.insert(d_peer_only, l2.pages()[0] as u32, Some(l2));

        let mut dc = DualModeDigestCache::default();
        let oracle_union = |c: &VecDeque<CachedPrefix>, p: &DualModePeerBlockCache| {
            let mut s = BTreeSet::new();
            for e in c {
                if !e.poisoned && !e.row_reuse_inflight && e.key.prefix.images.is_empty() {
                    s.extend(oracle_digests(&e.key.prefix.tokens, page_tokens));
                }
            }
            s.extend(p.digests());
            s
        };

        // Initial combined merge performs 1 full build.
        let m0 = dc.refresh_cached_with_peer(&cached, &peer, page_tokens);
        assert_eq!(*m0, oracle_union(&cached, &peer));
        assert_eq!(dc.full_combined_rebuilds(), 1);
        assert_eq!(dc.incremental_combined_updates(), 0);
        drop(m0);

        // Follower mirror retirement adds 1 new block -> incremental update, 0 full rebuilds.
        let d_new = [0xBB; 16];
        let l3 = pool.lease(1).unwrap();
        peer.insert(d_new, l3.pages()[0] as u32, Some(l3));
        let m1 = dc.refresh_cached_with_peer(&cached, &peer, page_tokens);
        assert_eq!(*m1, oracle_union(&cached, &peer));
        assert_eq!(dc.full_combined_rebuilds(), 1);
        assert_eq!(dc.incremental_combined_updates(), 1);
        drop(m1);

        // Owner adds a new cached prefix -> incremental update.
        cached.push_back(make_cached(1, 2, t_extra.clone(), vec![3, 4], 0, 2, false));
        let m2 = dc.refresh_cached_with_peer(&cached, &peer, page_tokens);
        assert_eq!(*m2, oracle_union(&cached, &peer));
        assert!(m2.contains(&extra_hashes[0]));
        assert_eq!(dc.full_combined_rebuilds(), 1);
        assert_eq!(dc.incremental_combined_updates(), 2);
        drop(m2);

        // Remove `t_shared` from `cached`: `shared_hashes[0]` MUST stay (still in `peer`),
        // while `shared_hashes[1]` MUST disappear.
        cached.pop_front();
        let m3 = dc.refresh_cached_with_peer(&cached, &peer, page_tokens);
        assert_eq!(*m3, oracle_union(&cached, &peer));
        assert!(m3.contains(&shared_hashes[0]));
        assert!(!m3.contains(&shared_hashes[1]));
        assert_eq!(dc.full_combined_rebuilds(), 1);
        assert_eq!(dc.incremental_combined_updates(), 3);
        drop(m3);

        // Evict `shared_hashes[0]` (oldest LRU) from `peer` -> now absent from both!
        assert_eq!(peer.evict_unpinned(1), 1);
        let m4 = dc.refresh_cached_with_peer(&cached, &peer, page_tokens);
        assert_eq!(*m4, oracle_union(&cached, &peer));
        assert!(!m4.contains(&shared_hashes[0]));
        assert_eq!(dc.full_combined_rebuilds(), 1);
        assert_eq!(dc.incremental_combined_updates(), 4);
        drop(m4);

        // Switching to a distinct `DualModePeerBlockCache` with the same `epoch()` must rebuild.
        let mut peer_alt = DualModePeerBlockCache::default();
        for i in 0..peer.epoch() {
            let mut d = [0u8; 16];
            d[0] = 0x50 + i as u8;
            peer_alt.insert(d, i as u32, None);
        }
        assert_eq!(peer_alt.epoch(), peer.epoch());
        let m_alt = dc.refresh_cached_with_peer(&cached, &peer_alt, page_tokens);
        assert_eq!(*m_alt, oracle_union(&cached, &peer_alt));
        assert_eq!(dc.full_combined_rebuilds(), 2);
        drop(m_alt);

        // Overflowing `peer`'s delta log triggers 1 clean full rebuild with exact parity.
        let _ = dc.refresh_cached_with_peer(&cached, &peer, page_tokens);
        let rebuilds_before = dc.full_combined_rebuilds();
        for i in 0..4_200u64 {
            let mut d = [0u8; 16];
            d[..8].copy_from_slice(&(i + 10_000).to_le_bytes());
            peer.insert(d, i as u32, None);
        }
        let m_ov = dc.refresh_cached_with_peer(&cached, &peer, page_tokens);
        assert_eq!(*m_ov, oracle_union(&cached, &peer));
        assert_eq!(dc.full_combined_rebuilds(), rebuilds_before + 1);
    }

    #[test]
    fn lane_block_digests_seeded_and_retiring_lane_reuse_match_oracle_exactly() {
        let page_tokens = 16usize;
        // 24-block parent (multiple of checkpoint stride 8) + 4-block suffix.
        let parent: Vec<u32> = (0..24 * page_tokens).map(|i| 100 + i as u32).collect();
        let mut child = parent.clone();
        for i in 0..(4 * page_tokens + 5) {
            child.push(50_000 + i as u32);
        }
        let mut cached = VecDeque::new();
        cached.push_back(make_cached(7, 1, parent.clone(), vec![1; 24], 0, 24, false));

        let mut dc = DualModeDigestCache::default();
        let _ = dc.refresh_cached(&cached, page_tokens);

        // Returning turn join hashes only the 4 new suffix blocks.
        let child_arc = Arc::new(child.clone());
        let got = dc.lane_block_digests_seeded(42, &child_arc, &[], 28, page_tokens, &cached, 7);
        assert_eq!(&*got, oracle_digests(&child, page_tokens).as_slice());
        assert_eq!(dc.lane_hashed_blocks(42), 4);

        // Exact prompt match hashes 0 blocks.
        let exact_arc = Arc::new(parent.clone());
        let got_exact =
            dc.lane_block_digests_seeded(43, &exact_arc, &[], 24, page_tokens, &cached, 7);
        assert_eq!(&*got_exact, oracle_digests(&parent, page_tokens).as_slice());
        assert_eq!(dc.lane_hashed_blocks(43), 0);

        // Spanning `ids ++ out` block past seeded parent matches concatenated oracle.
        let out_tail: Vec<u32> = (0..27u32).map(|i| 90_000 + i).collect();
        let mut concat = child.clone();
        concat.extend_from_slice(&out_tail);
        let got_span =
            dc.lane_block_digests_seeded(44, &child_arc, &out_tail, 30, page_tokens, &cached, 7);
        assert_eq!(&*got_span, oracle_digests(&concat, page_tokens).as_slice());

        // Interior single-token mutation with identical first & last tokens MUST NOT reuse prefix.
        let mut mutated = child.clone();
        mutated[page_tokens * 5 + 3] ^= 0xFFFF;
        let mutated_arc = Arc::new(mutated.clone());
        let got_mut =
            dc.lane_block_digests_seeded(45, &mutated_arc, &[], 28, page_tokens, &cached, 7);
        assert_eq!(&*got_mut, oracle_digests(&mutated, page_tokens).as_slice());
        assert_eq!(dc.lane_hashed_blocks(45), 28);

        // New `CachedPrefix` created from live/retiring lane 42 (`parent_slot = None`)
        // reuses lane 42's verified `ids` chain (28 blocks -> 0 hashed blocks on exact prompt!).
        cached.push_back(make_cached(8, 2, child.clone(), vec![2; 29], 0, 29, false));
        let _ = dc.refresh_cached(&cached, page_tokens);
        assert_eq!(dc.cached_entry_hashed_blocks(8), Some(0));
    }

    #[test]
    fn dual_mode_digest_cache_reuses_shared_system_prefix_across_turn0_siblings() {
        let page_tokens = 128usize;
        // 140-block (~18k-token) shared system prompt + distinct 16-block user tasks.
        let system: Vec<u32> = (0..(140 * page_tokens) as u32)
            .map(|i| i.wrapping_mul(17) ^ 0x1357_2468)
            .collect();
        let make_turn0 = |salt: u32| {
            let mut ids = system.clone();
            ids.extend((0..(16 * page_tokens + 9) as u32).map(|i| 0x4000_0000 + salt * 4096 + i));
            ids
        };

        let mut dc = DualModeDigestCache::default();
        let a_ids = Arc::new(make_turn0(1));
        let b_ids = Arc::new(make_turn0(2));
        let c_ids = make_turn0(3);

        // Cold Turn-0 lane 1 hashes all 156 blocks.
        let got_a = dc.lane_block_digests(1, &a_ids, &[], 156, page_tokens);
        assert_eq!(&*got_a, oracle_digests(&a_ids, page_tokens).as_slice());
        assert_eq!(dc.lane_hashed_blocks(1), 156);

        // Sibling Turn-0 lane 2 (no parent_slot hint) reuses checkpoint 136
        // (`136 * 128 = 17,408` tokens) from peer lane 1, hashing only 20 blocks.
        let got_b = dc.lane_block_digests(2, &b_ids, &[], 156, page_tokens);
        assert_eq!(&*got_b, oracle_digests(&b_ids, page_tokens).as_slice());
        assert_eq!(dc.lane_hashed_blocks(2), 20);

        // Parked sibling checkpoint (no parent_slot) also reuses 136 blocks via
        // `build_chain_reusing_prefix`, hashing only 20 blocks.
        let mut cached = VecDeque::new();
        cached.push_back(make_cached(
            10,
            1,
            c_ids.clone(),
            vec![1; 156],
            0,
            156,
            false,
        ));
        let _ = dc.refresh_cached(&cached, page_tokens);
        assert_eq!(dc.cached_entry_hashed_blocks(10), Some(20));
    }

    #[test]
    fn non_owner_eviction_skips_stale_digest_rescan_while_owner_eviction_hands_over() {
        let page_tokens = 16usize;
        let shared: Vec<u32> = (0..128u32).collect(); // 8 shared system blocks
        let mut cached = VecDeque::new();
        for i in 0..8u64 {
            let mut toks = shared.clone();
            toks.extend((0..32u32).map(|k| 10_000 + (i as u32) * 100 + k));
            let pages: Vec<i32> = (0..10i32).map(|p| (i as i32) * 100 + p).collect();
            cached.push_back(make_cached(i as i64, i + 1, toks, pages, 0, 10, false));
        }

        let mut dc = DualModeDigestCache::default();
        let _ = dc.refresh_cached(&cached, page_tokens);
        assert_eq!(dc.full_index_rebuilds(), 1);
        assert_eq!(dc.stale_digest_rescans(), 0);
        let shared_digests = oracle_digests(&shared, page_tokens);
        assert_eq!(
            dc.lookup_cached_block_page_and_slot(shared_digests[0]),
            Some((0, 0))
        );

        // 1. Evict non-owner tail entry (seq=8): zero stale rescans, owner stays seq=1 (slot 0).
        cached.pop_back();
        let got = dc.refresh_cached(&cached, page_tokens);
        let (exp_blocks, exp_pages) = oracle_cached_index(&cached, page_tokens);
        assert_eq!(*got, exp_blocks);
        assert_eq!(dc.stale_digest_rescans(), 0);
        assert_eq!(dc.full_index_rebuilds(), 1);
        for (&d, &exp) in &exp_pages {
            assert_eq!(dc.lookup_cached_block_page_and_slot(d), exp);
        }

        // 2. Evict non-owner interior entry (seq=4): still zero stale rescans!
        cached.remove(3);
        let got = dc.refresh_cached(&cached, page_tokens);
        let (exp_blocks, exp_pages) = oracle_cached_index(&cached, page_tokens);
        assert_eq!(*got, exp_blocks);
        assert_eq!(dc.stale_digest_rescans(), 0);
        assert_eq!(dc.full_index_rebuilds(), 1);
        for (&d, &exp) in &exp_pages {
            assert_eq!(dc.lookup_cached_block_page_and_slot(d), exp);
        }

        // 3. Evict head owner (seq=1): triggers 1 stale rescan and hands ownership to seq=2 (slot 1).
        cached.pop_front();
        let got = dc.refresh_cached(&cached, page_tokens);
        let (exp_blocks, exp_pages) = oracle_cached_index(&cached, page_tokens);
        assert_eq!(*got, exp_blocks);
        assert_eq!(dc.stale_digest_rescans(), 1);
        assert_eq!(dc.full_index_rebuilds(), 1);
        assert_eq!(
            dc.lookup_cached_block_page_and_slot(shared_digests[0]),
            Some((100, 1))
        );
        for (&d, &exp) in &exp_pages {
            assert_eq!(dc.lookup_cached_block_page_and_slot(d), exp);
        }

        // 4. Poisoning another non-owner (seq=6) after handover still triggers 0 rescans!
        let pos_6 = cached.iter().position(|e| e.seq == 6).unwrap();
        cached[pos_6].poisoned = true;
        let got = dc.refresh_cached(&cached, page_tokens);
        let (exp_blocks, exp_pages) = oracle_cached_index(&cached, page_tokens);
        assert_eq!(*got, exp_blocks);
        assert_eq!(dc.stale_digest_rescans(), 1);
        assert_eq!(dc.full_index_rebuilds(), 1);
        for (&d, &exp) in &exp_pages {
            assert_eq!(dc.lookup_cached_block_page_and_slot(d), exp);
        }
    }

    #[test]
    fn randomized_incremental_digest_cache_matches_oracle_across_all_mutations() {
        let mut rng: u64 = 0x5eed_cafe_1234_9876;
        let mut next_u64 = || -> u64 {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            rng
        };

        let mut page_tokens = 8usize;
        let shared_a: Vec<u32> = (0..32u32).map(|i| 10 + i).collect(); // 4 blocks at pt=8
        let shared_b: Vec<u32> = (0..24u32).map(|i| 500 + i).collect(); // 3 blocks at pt=8
        let mut cached: VecDeque<CachedPrefix> = VecDeque::new();
        let mut dc = DualModeDigestCache::default();
        let mut next_seq = 1u64;
        let mut next_slot = 1i64;
        let mut all_seen_digests: BTreeSet<BlockDigest> = BTreeSet::new();

        let make_random_entry = |rng_fn: &mut dyn FnMut() -> u64,
                                 seq_gen: &mut u64,
                                 slot_gen: &mut i64|
         -> CachedPrefix {
            let mode = rng_fn() % 5;
            let mut toks = match mode {
                0 | 1 => shared_a.clone(),
                2 => shared_b.clone(),
                _ => Vec::new(),
            };
            let extra_blocks = (rng_fn() % 4) as usize;
            let salt = (rng_fn() % 12) as u32;
            for k in 0..(extra_blocks * 8 + (rng_fn() % 5) as usize) {
                toks.push(20_000 + salt * 64 + k as u32);
            }
            let n_blocks = toks.len() / 8;
            let use_legacy = rng_fn().is_multiple_of(4);
            let (pages, page_base, stored_pages) = if use_legacy {
                let stored = if n_blocks > 0 && rng_fn().is_multiple_of(3) {
                    (rng_fn() as usize) % (n_blocks + 1)
                } else {
                    n_blocks
                };
                let base = if rng_fn().is_multiple_of(5) {
                    -2
                } else {
                    100 + (rng_fn() % 500) as i64
                };
                (Vec::new(), base, stored)
            } else {
                let len = if n_blocks > 0 && rng_fn().is_multiple_of(3) {
                    (rng_fn() as usize) % (n_blocks + 1)
                } else {
                    n_blocks
                };
                let mut ps = Vec::with_capacity(len);
                for _ in 0..len {
                    if rng_fn().is_multiple_of(6) {
                        ps.push(-1);
                    } else {
                        ps.push((rng_fn() % 10_000) as i32);
                    }
                }
                (ps, 0, len)
            };
            let seq = match rng_fn() % 10 {
                0 => 0,                                     // zero seq
                1 if *seq_gen > 2 => (*seq_gen - 1).max(1), // duplicate nonzero seq
                _ => {
                    let s = *seq_gen;
                    *seq_gen += 1;
                    s
                }
            };
            let slot = *slot_gen;
            *slot_gen += 1;
            let poisoned = rng_fn().is_multiple_of(10);
            let mut e = make_cached(slot, seq, toks, pages, page_base, stored_pages, poisoned);
            if rng_fn().is_multiple_of(12) {
                e.row_reuse_inflight = true;
            }
            e
        };

        for step in 0..250usize {
            let op = next_u64() % 12;
            match op {
                0..=2 => {
                    // Pure tail append (1 or 2 entries).
                    let count = 1 + (next_u64() % 2) as usize;
                    for _ in 0..count {
                        if cached.len() < 16 {
                            cached.push_back(make_random_entry(
                                &mut next_u64,
                                &mut next_seq,
                                &mut next_slot,
                            ));
                        }
                    }
                }
                3 => {
                    // FIFO pop_front + push_back rotation.
                    if !cached.is_empty() {
                        cached.pop_front();
                    }
                    cached.push_back(make_random_entry(
                        &mut next_u64,
                        &mut next_seq,
                        &mut next_slot,
                    ));
                }
                4 => {
                    // Pure tail truncate.
                    if !cached.is_empty() {
                        cached.pop_back();
                    }
                }
                5 => {
                    // Interior/head eviction.
                    if !cached.is_empty() {
                        let idx = (next_u64() as usize) % cached.len();
                        cached.remove(idx);
                    }
                }
                6 => {
                    // In-place extension or page mutation.
                    if !cached.is_empty() {
                        let idx = (next_u64() as usize) % cached.len();
                        let mut toks = cached[idx].key.prefix.tokens.to_vec();
                        let salt = (next_u64() % 200) as u32;
                        toks.extend((0..16u32).map(|k| 80_000 + salt * 32 + k));
                        cached[idx].key = make_identity(toks);
                        if !cached[idx].pages.is_empty() {
                            cached[idx].pages.push((next_u64() % 9000) as i32);
                            cached[idx].pages.push(-1);
                        }
                        cached[idx].stored_pages += 2;
                    }
                }
                7 => {
                    // Toggle poisoned or row_reuse_inflight.
                    if !cached.is_empty() {
                        let idx = (next_u64() as usize) % cached.len();
                        if next_u64().is_multiple_of(2) {
                            cached[idx].poisoned = !cached[idx].poisoned;
                        } else {
                            cached[idx].row_reuse_inflight = !cached[idx].row_reuse_inflight;
                        }
                    }
                }
                8 => {
                    // Cyclic rotation `[A, B, C] -> [B, C, A]`.
                    if cached.len() >= 2 {
                        if let Some(front) = cached.pop_front() {
                            cached.push_back(front);
                        }
                    }
                }
                9 => {
                    // Arbitrary swap.
                    if cached.len() >= 2 {
                        let a = (next_u64() as usize) % cached.len();
                        let b = (next_u64() as usize) % cached.len();
                        cached.swap(a, b);
                    }
                }
                10 => {
                    // No-op steady round (verify Arc ptr_eq).
                }
                _ => {
                    // Occasional page_tokens switch.
                    if next_u64().is_multiple_of(6) {
                        page_tokens = if page_tokens == 8 { 16 } else { 8 };
                    } else if cached.len() >= 2 {
                        // Insert at front (non-tail add).
                        cached.push_front(make_random_entry(
                            &mut next_u64,
                            &mut next_seq,
                            &mut next_slot,
                        ));
                    }
                }
            }

            let got_blocks = dc.refresh_cached(&cached, page_tokens);
            let (exp_blocks, exp_pages) = oracle_cached_index(&cached, page_tokens);
            assert_eq!(
                *got_blocks, exp_blocks,
                "step={step} op={op} blocks mismatch"
            );
            all_seen_digests.extend(exp_blocks.iter().copied());
            for &d in &all_seen_digests {
                let exp = exp_pages.get(&d).copied().flatten();
                assert_eq!(
                    dc.lookup_cached_block_page_and_slot(d),
                    exp,
                    "step={step} op={op} digest={d:?} page mismatch"
                );
                assert_eq!(
                    dc.lookup_cached_block_page_and_slot_with(&cached, d),
                    exp,
                    "step={step} op={op} digest={d:?} lookup_with mismatch"
                );
            }
            // Immediate second refresh with unchanged `cached` must reuse exact Arc.
            let steady_blocks = dc.refresh_cached(&cached, page_tokens);
            assert!(
                Arc::ptr_eq(&got_blocks, &steady_blocks),
                "step={step} steady refresh must reuse Arc"
            );
        }
        // Pin exact deterministic incremental/rebuild counts for this fixed-seed
        // 250-step sequence so any regression that shifts work into full rebuilds
        // fails immediately.
        assert_eq!(
            dc.incremental_index_updates(),
            138,
            "deterministic fixed-seed incremental index update count drifted"
        );
        assert_eq!(
            dc.full_index_rebuilds(),
            25,
            "deterministic fixed-seed full index rebuild count drifted"
        );
    }

    #[test]
    fn batch_linked_append_and_shared_prefix_rebuild_capacity_parity() {
        let page_tokens = 16usize;
        let shared_sys: Vec<u32> = (0..(128 * page_tokens) as u32).collect();
        let mut cached = VecDeque::new();
        for i in 0..64i64 {
            let mut toks = shared_sys.clone();
            for k in 0..(4 * page_tokens) as u32 {
                toks.push(500_000 + (i as u32) * 1024 + k);
            }
            let pages: Vec<i32> = (0..132).map(|p| (i as i32) * 200 + p).collect();
            cached.push_back(make_cached(
                i + 1,
                (i + 1) as u64,
                toks,
                pages,
                0,
                132,
                false,
            ));
        }

        let mut dc = DualModeDigestCache::default();
        let blocks = dc.refresh_cached(&cached, page_tokens);
        let expected_unique = 128 + 64 * 4;
        assert_eq!(blocks.len(), expected_unique);
        assert_eq!(dc.full_index_rebuilds(), 1);
        assert_eq!(dc.incremental_index_updates(), 0);
        // On a fresh cache (`digest_counts.len() == 0`), shared-system pre-sizing must
        // stay near unique count (`384`), not `total_blocks` (`8,448`). (On every rebuild,
        // `rebuild_full_index` deliberately retains `self.digest_counts.len().min(MAX_PREALLOC_CAP)`
        // to avoid rehash churn on refill.)
        assert!(
            dc.digest_counts.capacity() <= expected_unique * 4,
            "digest_counts over-reserved: cap={} for unique={} (total_blocks={})",
            dc.digest_counts.capacity(),
            expected_unique,
            64 * 132
        );
        assert!(
            dc.digest_to_page.capacity() <= expected_unique * 4,
            "digest_to_page over-reserved: cap={} for unique={}",
            dc.digest_to_page.capacity(),
            expected_unique
        );

        // Batch tail append of 4 linked children (K = 4 > 1 exercises LazyParentSlotLookup
        // in Fast Path 1, including a grandchild chained off a newly appended sibling).
        let mut prev_slot = 64i64;
        let mut prev_toks = cached.back().unwrap().key.prefix.tokens.to_vec();
        for step in 0..4i64 {
            let mut child_toks = prev_toks.clone();
            for k in 0..(2 * page_tokens) as u32 {
                child_toks.push(900_000 + (step as u32) * 256 + k);
            }
            let n_blocks = child_toks.len() / page_tokens;
            let pages: Vec<i32> = (0..n_blocks as i32)
                .map(|p| 30_000 + (step as i32) * 500 + p)
                .collect();
            let mut child = make_cached(
                100 + step,
                100 + step as u64,
                child_toks.clone(),
                pages,
                0,
                n_blocks,
                false,
            );
            child.link = Some(crate::serve::ChainLink {
                parent: Some(prev_slot),
                reply: false,
                stored_alloc: 0,
                stored_turns: 0,
                had_child: false,
                shared_or_forked: false,
                reused: false,
            });
            cached.push_back(child);
            prev_slot = 100 + step;
            prev_toks = child_toks;
        }
        let got_after_batch = dc.refresh_cached(&cached, page_tokens);
        let (exp_blocks, exp_pages) = oracle_cached_index(&cached, page_tokens);
        assert_eq!(*got_after_batch, exp_blocks);
        assert_eq!(
            dc.full_index_rebuilds(),
            1,
            "batch tail append must stay incremental"
        );
        assert_eq!(dc.incremental_index_updates(), 1);
        for (&d, &exp) in &exp_pages {
            assert_eq!(dc.lookup_cached_block_page_and_slot(d), exp);
        }

        // Fast Path 3 (single pop_front + batch linked push_back with K = 3 linked entries).
        cached.pop_front();
        for step in 0..3i64 {
            let mut child_toks = prev_toks.clone();
            for k in 0..(2 * page_tokens) as u32 {
                child_toks.push(950_000 + (step as u32) * 256 + k);
            }
            let n_blocks = child_toks.len() / page_tokens;
            let pages: Vec<i32> = (0..n_blocks as i32)
                .map(|p| 40_000 + (step as i32) * 500 + p)
                .collect();
            let mut child = make_cached(
                200 + step,
                200 + step as u64,
                child_toks.clone(),
                pages,
                0,
                n_blocks,
                false,
            );
            child.link = Some(crate::serve::ChainLink {
                parent: Some(prev_slot),
                reply: false,
                stored_alloc: 0,
                stored_turns: 0,
                had_child: false,
                shared_or_forked: false,
                reused: false,
            });
            cached.push_back(child);
            prev_slot = 200 + step;
            prev_toks = child_toks;
        }
        let got_after_rotate = dc.refresh_cached(&cached, page_tokens);
        let (exp_blocks2, exp_pages2) = oracle_cached_index(&cached, page_tokens);
        assert_eq!(*got_after_rotate, exp_blocks2);
        assert_eq!(
            dc.full_index_rebuilds(),
            1,
            "FIFO rotate + batch linked append must stay incremental"
        );
        assert_eq!(dc.incremental_index_updates(), 2);
        for (&d, &exp) in &exp_pages2 {
            assert_eq!(dc.lookup_cached_block_page_and_slot(d), exp);
        }
    }

    #[test]
    fn block_digest_hasher_preserves_prior_state_for_composite_keys() {
        use std::hash::Hash as _;
        let digest: BlockDigest = [0x42; 16];
        let mut h1 = BlockDigestHasher::default();
        (1u64, digest).hash(&mut h1);
        let mut h2 = BlockDigestHasher::default();
        (2u64, digest).hash(&mut h2);
        assert_ne!(
            h1.finish(),
            h2.finish(),
            "16-byte fast path must fold into prior state rather than discarding earlier fields"
        );

        // Hash-distribution + map-level regression check: 64 distinct prefixes sharing
        // the same 16-byte digest must produce 64 distinct `finish()` hash values (not
        // collapse into one bucket masked by `HashMap`'s `Eq` fallback) and must store,
        // overwrite, and remove cleanly in a `HashMap` using `BlockDigestHasher`.
        let mut distinct_hashes = std::collections::BTreeSet::new();
        for prefix in 0..64usize {
            let mut h = BlockDigestHasher::default();
            (prefix, digest).hash(&mut h);
            distinct_hashes.insert(h.finish());
        }
        assert_eq!(
            distinct_hashes.len(),
            64,
            "64 distinct prefixes sharing a 16-byte digest must yield 64 distinct hash values"
        );
        let mut composite: HashMap<
            (usize, BlockDigest),
            usize,
            BuildHasherDefault<BlockDigestHasher>,
        > = HashMap::with_hasher(BuildHasherDefault::default());
        for prefix in 0..64usize {
            assert_eq!(composite.insert((prefix, digest), prefix * 10), None);
        }
        assert_eq!(composite.len(), 64);
        for prefix in 0..64usize {
            assert_eq!(composite.get(&(prefix, digest)), Some(&(prefix * 10)));
        }
        assert_eq!(composite.insert((7, digest), 777), Some(70));
        assert_eq!(composite.get(&(7, digest)), Some(&777));
        assert_eq!(composite.remove(&(7, digest)), Some(777));
        assert_eq!(composite.get(&(7, digest)), None);
        assert_eq!(composite.len(), 63);
    }

    #[test]
    fn lazy_parent_slot_lookup_stays_zero_alloc_through_two_lookups_and_indexes_on_third() {
        let page_tokens = 16usize;
        let mut cached = VecDeque::new();
        let mut entries = VecDeque::new();
        // Use non-identity slot ids (`100 + i * 7`) and an offset leading dummy
        // entry in `entries` so neither slot id nor `cached` deque index coincides
        // with the `entries` position, exercising real `np_idx` / chain resolution.
        let dummy = make_cached(9999, 9999, vec![], vec![], 0, 0, false);
        entries.push_back(CachedEntryState {
            sig: CachedEntrySig::of(&dummy),
            chain: BlockChain::new(page_tokens, [0u8; 32], &[]),
            vram_indexed: None,
        });
        for i in 0..8i64 {
            let slot = 100 + i * 7;
            let toks: Vec<u32> = (0..(2 * page_tokens) as u32)
                .map(|t| (i as u32) * 100 + t)
                .collect();
            let entry = make_cached(slot, (i + 1) as u64, toks.clone(), vec![0, 1], 0, 2, false);
            entries.push_back(CachedEntryState {
                sig: CachedEntrySig::of(&entry),
                chain: BlockChain::new(page_tokens, [0u8; 32], &toks),
                vram_indexed: None,
            });
            cached.push_back(entry);
        }

        let mut lookup = LazyParentSlotLookup::new();
        assert!(lookup.by_slot.is_none());

        let slot_for = |i: i64| 100 + i * 7;
        let expected_toks = |i: i64| -> Vec<u32> {
            (0..(2 * page_tokens) as u32)
                .map(|t| (i as u32) * 100 + t)
                .collect()
        };
        let expected_hashes = |i: i64| -> Vec<BlockDigest> {
            let toks = expected_toks(i);
            BlockChain::new(page_tokens, [0u8; 32], &toks)
                .hashes()
                .to_vec()
        };

        // 1st lookup: linear scan, zero allocation; pin concrete expected tokens & digests
        // independently of `find_parent_chain_in_entries`.
        let slot1 = slot_for(1);
        let r1 = lookup.resolve(&cached, slot1, &entries).unwrap();
        assert_eq!(r1.0, expected_toks(1).as_slice());
        assert_eq!(r1.1.hashes(), expected_hashes(1).as_slice());
        assert!(lookup.by_slot.is_none(), "K=1 must stay zero-alloc");

        // 2nd lookup: still linear scan, zero allocation (avoids build+free for K=2).
        let slot2 = slot_for(4);
        let r2 = lookup.resolve(&cached, slot2, &entries).unwrap();
        assert_eq!(r2.0, expected_toks(4).as_slice());
        assert_eq!(r2.1.hashes(), expected_hashes(4).as_slice());
        assert!(lookup.by_slot.is_none(), "K=2 must stay zero-alloc");

        // 3rd lookup: builds the O(N) slot map for K >= 3 batches and matches both concrete
        // expectations and the linear scan (exercising the misaligned fallback scan).
        let slot3 = slot_for(7);
        let r3 = lookup.resolve(&cached, slot3, &entries).unwrap();
        let expected3 = find_parent_chain_in_entries(&cached, slot3, &entries).unwrap();
        assert_eq!(r3.0, expected_toks(7).as_slice());
        assert_eq!(r3.1.hashes(), expected_hashes(7).as_slice());
        assert_eq!(r3.0, expected3.0);
        assert_eq!(r3.1.hashes(), expected3.1.hashes());
        assert!(lookup.by_slot.is_some(), "K=3 must build the slot index");
        // Verify a 4th lookup hitting the built index also resolves the exact chain.
        let slot4 = slot_for(2);
        let r4 = lookup.resolve(&cached, slot4, &entries).unwrap();
        let expected4 = find_parent_chain_in_entries(&cached, slot4, &entries).unwrap();
        assert_eq!(r4.0, expected_toks(2).as_slice());
        assert_eq!(r4.1.hashes(), expected_hashes(2).as_slice());
        assert_eq!(r4.0, expected4.0);
        assert_eq!(r4.1.hashes(), expected4.1.hashes());
        assert!(lookup.resolve(&cached, 999, &entries).is_none());

        // Aligned-index variant: `entries` holds non-poisoned entries at their exact
        // `np_idx` positions (with a poisoned entry interleaved in `cached` to exercise
        // `np_idx` skipping) so the O(1) `entries.get(idx).filter(|s| s.sig == parent_sig)`
        // fast path matches directly.
        let mut aligned_cached = VecDeque::new();
        let mut aligned_entries = VecDeque::new();
        for i in 0..6i64 {
            if i == 2 {
                // Poisoned slot in `cached` has no counterpart in `aligned_entries`.
                aligned_cached.push_back(make_cached(
                    500,
                    99,
                    vec![7; page_tokens],
                    vec![0],
                    0,
                    1,
                    true,
                ));
            }
            let slot = slot_for(i);
            let toks = expected_toks(i);
            let entry = make_cached(slot, (i + 1) as u64, toks.clone(), vec![0, 1], 0, 2, false);
            aligned_entries.push_back(CachedEntryState {
                sig: CachedEntrySig::of(&entry),
                chain: BlockChain::new(page_tokens, [0u8; 32], &toks),
                vram_indexed: None,
            });
            aligned_cached.push_back(entry);
        }
        let mut aligned_lookup = LazyParentSlotLookup::new();
        for (step, target_i) in [0i64, 3, 5, 1, 4].into_iter().enumerate() {
            let slot = slot_for(target_i);
            let got = aligned_lookup
                .resolve(&aligned_cached, slot, &aligned_entries)
                .unwrap();
            assert_eq!(got.0, expected_toks(target_i).as_slice());
            assert_eq!(got.1.hashes(), expected_hashes(target_i).as_slice());
            if step >= 2 {
                let &(np_idx, parent_entry) =
                    aligned_lookup.by_slot.as_ref().unwrap().get(&slot).unwrap();
                assert_eq!(
                    aligned_entries.get(np_idx).map(|s| s.sig),
                    Some(CachedEntrySig::of(parent_entry)),
                    "aligned lookup must hit O(1) entries[np_idx] fast path for i={target_i}"
                );
            }
        }
        assert!(aligned_lookup
            .resolve(&aligned_cached, 500, &aligned_entries)
            .is_none());
    }

    /// Reference pre-optimization model (default SipHash maps, unconditional
    /// `prev_by_seq` HashMap rebuild, unconditional stale-digest invalidation,
    /// and zero-capacity full rebuild) for exact release A/B benchmarking.
    #[derive(Default)]
    struct LegacyDigestCacheRef {
        cached_page_tokens: usize,
        cached_entries: Vec<CachedEntryState>,
        cached_blocks: Arc<BTreeSet<BlockDigest>>,
        digest_counts: HashMap<BlockDigest, usize>,
        digest_to_page: HashMap<BlockDigest, Option<(u32, i64)>>,
        index_needs_full_rebuild: bool,
    }

    impl LegacyDigestCacheRef {
        fn rebuild_full(&mut self, cached: &VecDeque<CachedPrefix>, page_tokens: usize) {
            let mut blocks = BTreeSet::new();
            let mut digest_counts: HashMap<BlockDigest, usize> = HashMap::new();
            let mut digest_to_page: HashMap<BlockDigest, Option<(u32, i64)>> = HashMap::new();
            let mut idx = 0usize;
            for entry in cached {
                if !digest_eligible(entry) {
                    continue;
                }
                let hashes = self.cached_entries[idx].chain.hashes();
                idx += 1;
                for (pos, &digest) in hashes.iter().enumerate() {
                    let count = digest_counts.entry(digest).or_insert(0);
                    *count += 1;
                    if *count == 1 {
                        blocks.insert(digest);
                    }
                    if let Some(val) = resolve_entry_page(entry, pos) {
                        digest_to_page.entry(digest).or_insert(val);
                    }
                }
            }
            self.cached_blocks = Arc::new(blocks);
            self.digest_counts = digest_counts;
            self.digest_to_page = digest_to_page;
            self.cached_page_tokens = page_tokens;
            self.index_needs_full_rebuild = false;
        }

        fn refresh_cached(
            &mut self,
            cached: &VecDeque<CachedPrefix>,
            page_tokens: usize,
        ) -> Arc<BTreeSet<BlockDigest>> {
            let page_tokens_changed = self.cached_page_tokens != page_tokens;
            let prev_entries = if !page_tokens_changed {
                std::mem::take(&mut self.cached_entries)
            } else {
                self.cached_entries.clear();
                Vec::new()
            };
            let mut prev_by_seq: HashMap<u64, (usize, CachedEntryState)> =
                HashMap::with_capacity(prev_entries.len());
            for (old_idx, prev) in prev_entries.into_iter().enumerate() {
                prev_by_seq.insert(prev.sig.seq, (old_idx, prev));
            }
            let track_delta = !page_tokens_changed
                && !self.index_needs_full_rebuild
                && !self.digest_counts.is_empty();
            let mut removed_digests: Vec<BlockDigest> = Vec::new();
            let mut added_entries: Vec<usize> = Vec::new();
            let mut surviving_in_order = true;
            let mut last_old: Option<usize> = None;
            let mut saw_added = false;
            let mut saw_added_before_surv = false;
            let mut next_entries = Vec::with_capacity(cached.len());

            for entry in cached {
                if !digest_eligible(entry) {
                    continue;
                }
                let new_idx = next_entries.len();
                let sig = CachedEntrySig::of(entry);
                let (chain, unchanged_old) = match prev_by_seq.remove(&sig.seq) {
                    Some((old_idx, prev)) if prev.sig == sig => (prev.chain, Some(old_idx)),
                    _ => (
                        BlockChain::new(
                            page_tokens,
                            DUAL_MODE_DIGEST_DOMAIN,
                            &entry.key.prefix.tokens,
                        ),
                        None,
                    ),
                };
                if track_delta {
                    if let Some(old_idx) = unchanged_old {
                        if saw_added {
                            saw_added_before_surv = true;
                        }
                        if last_old.is_some_and(|p| old_idx <= p) {
                            surviving_in_order = false;
                        }
                        last_old = Some(old_idx);
                    } else {
                        saw_added = true;
                        added_entries.push(new_idx);
                    }
                }
                next_entries.push(CachedEntryState {
                    sig,
                    chain,
                    vram_indexed: None,
                });
            }
            self.cached_entries = next_entries;
            if track_delta && surviving_in_order {
                for (_, prev) in prev_by_seq.into_values() {
                    removed_digests.extend_from_slice(prev.chain.hashes());
                }
                let pure_tail_append = !saw_added_before_surv;
                let blocks = Arc::make_mut(&mut self.cached_blocks);
                let mut stale: HashSet<BlockDigest> = HashSet::new();
                for digest in removed_digests {
                    if let Some(count) = self.digest_counts.get_mut(&digest) {
                        *count = count.saturating_sub(1);
                        if *count == 0 {
                            self.digest_counts.remove(&digest);
                            blocks.remove(&digest);
                            self.digest_to_page.remove(&digest);
                        } else {
                            self.digest_to_page.remove(&digest);
                            stale.insert(digest);
                        }
                    }
                }
                if !added_entries.is_empty() {
                    let non_poisoned: Vec<&CachedPrefix> =
                        cached.iter().filter(|e| digest_eligible(e)).collect();
                    for entry_idx in added_entries {
                        let entry = non_poisoned[entry_idx];
                        for (pos, &digest) in self.cached_entries[entry_idx]
                            .chain
                            .hashes()
                            .iter()
                            .enumerate()
                        {
                            let count = self.digest_counts.entry(digest).or_insert(0);
                            *count += 1;
                            if *count == 1 {
                                blocks.insert(digest);
                                if let Some(val) = resolve_entry_page(entry, pos) {
                                    self.digest_to_page.insert(digest, val);
                                }
                            } else if pure_tail_append {
                                if !stale.contains(&digest)
                                    && !self.digest_to_page.contains_key(&digest)
                                {
                                    if let Some(val) = resolve_entry_page(entry, pos) {
                                        self.digest_to_page.insert(digest, val);
                                    }
                                }
                            } else {
                                self.digest_to_page.remove(&digest);
                                stale.insert(digest);
                            }
                        }
                    }
                }
                if !stale.is_empty() {
                    let mut idx = 0usize;
                    for entry in cached {
                        if !digest_eligible(entry) {
                            continue;
                        }
                        let hashes = self.cached_entries[idx].chain.hashes();
                        idx += 1;
                        for (pos, &digest) in hashes.iter().enumerate() {
                            if !stale.contains(&digest) {
                                continue;
                            }
                            if let Some(val) = resolve_entry_page(entry, pos) {
                                self.digest_to_page.insert(digest, val);
                                stale.remove(&digest);
                                if stale.is_empty() {
                                    break;
                                }
                            }
                        }
                        if stale.is_empty() {
                            break;
                        }
                    }
                }
                Arc::clone(&self.cached_blocks)
            } else {
                self.rebuild_full(cached, page_tokens);
                Arc::clone(&self.cached_blocks)
            }
        }

        fn lookup(&self, digest: BlockDigest) -> Option<(u32, i64)> {
            self.digest_to_page.get(&digest).copied().flatten()
        }
    }

    #[test]
    #[ignore = "release microbenchmark; run with --release --ignored --nocapture --test-threads=1"]
    fn bench_digest_cache_hot_paths_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        // C512 shared-system workload: 512 cached entries, 128 shared system blocks
        // + 16 unique user blocks (144 blocks/entry, 73,728 total / 8,320 unique blocks).
        // Use small page_tokens=4 so SHA-256 of the 1 new entry doesn't drown out
        // the indexing & HashMap delta overhead we are optimizing.
        let page_tokens = 4usize;
        let shared_blocks = 128usize;
        let unique_blocks = 16usize;
        let total_blocks = shared_blocks + unique_blocks;
        let shared: Vec<u32> = (0..(shared_blocks * page_tokens) as u32)
            .map(|i| i.wrapping_mul(17) ^ 0x1357_2468)
            .collect();
        let make_entry = |id: u64| -> CachedPrefix {
            let mut toks = shared.clone();
            let base = 1_000_000u32 + (id as u32) * 1024;
            toks.extend(base..base + (unique_blocks * page_tokens) as u32);
            let pages: Vec<i32> = (0..total_blocks as i32)
                .map(|p| (id as i32) * 256 + p)
                .collect();
            make_cached(id as i64, id + 1, toks, pages, 0, total_blocks, false)
        };

        let n_entries = 512u64;
        let make_base = || -> VecDeque<CachedPrefix> { (0..n_entries).map(&make_entry).collect() };

        // 1. Pure tail append + tail truncate cadence (512 surviving entries).
        {
            let mut leg = LegacyDigestCacheRef::default();
            let mut opt = DualModeDigestCache::default();
            let mut leg_c = make_base();
            let mut opt_c = make_base();
            let _ = leg.refresh_cached(&leg_c, page_tokens);
            let _ = opt.refresh_cached(&opt_c, page_tokens);

            let extra_leg: Vec<CachedPrefix> =
                (0..100u64).map(|k| make_entry(10_000 + k)).collect();
            let extra_opt: Vec<CachedPrefix> =
                (0..100u64).map(|k| make_entry(10_000 + k)).collect();
            let n_steps = extra_leg.len() as f64 * 2.0;

            let t0 = Instant::now();
            for e in extra_leg {
                leg_c.push_back(e);
                black_box(leg.refresh_cached(&leg_c, page_tokens));
                leg_c.pop_back();
                black_box(leg.refresh_cached(&leg_c, page_tokens));
            }
            let leg_us = t0.elapsed().as_secs_f64() * 1e6 / n_steps;

            let t1 = Instant::now();
            for e in extra_opt {
                opt_c.push_back(e);
                black_box(opt.refresh_cached(&opt_c, page_tokens));
                opt_c.pop_back();
                black_box(opt.refresh_cached(&opt_c, page_tokens));
            }
            let opt_us = t1.elapsed().as_secs_f64() * 1e6 / n_steps;
            assert_eq!(opt.stale_digest_rescans(), 0);
            eprintln!(
                "BENCH tail_append_evict_c512_144b: ref={leg_us:.2}us opt={opt_us:.2}us speedup={:.2}x",
                leg_us / opt_us
            );
        }

        // 2. Non-owner interior eviction + tail append cadence (LRU/SLRU churn where
        //    the shared system prefix owner at index 0 is untouched).
        {
            let mut leg = LegacyDigestCacheRef::default();
            let mut opt = DualModeDigestCache::default();
            let mut leg_c = make_base();
            let mut opt_c = make_base();
            let _ = leg.refresh_cached(&leg_c, page_tokens);
            let _ = opt.refresh_cached(&opt_c, page_tokens);

            let extra_leg: Vec<CachedPrefix> =
                (0..100u64).map(|k| make_entry(20_000 + k)).collect();
            let extra_opt: Vec<CachedPrefix> =
                (0..100u64).map(|k| make_entry(20_000 + k)).collect();
            let n_steps = extra_leg.len() as f64;

            let t0 = Instant::now();
            for e in extra_leg {
                leg_c.remove(256);
                leg_c.push_back(e);
                black_box(leg.refresh_cached(&leg_c, page_tokens));
            }
            let leg_us = t0.elapsed().as_secs_f64() * 1e6 / n_steps;

            let t1 = Instant::now();
            for e in extra_opt {
                opt_c.remove(256);
                opt_c.push_back(e);
                black_box(opt.refresh_cached(&opt_c, page_tokens));
            }
            let opt_us = t1.elapsed().as_secs_f64() * 1e6 / n_steps;
            assert_eq!(opt.stale_digest_rescans(), 0);
            eprintln!(
                "BENCH non_owner_churn_c512_144b: ref={leg_us:.2}us opt={opt_us:.2}us speedup={:.2}x",
                leg_us / opt_us
            );
        }

        // 3. FIFO pop_front + push_back cadence (O(1) VecDeque shift, zero prev_by_seq).
        {
            let mut leg = LegacyDigestCacheRef::default();
            let mut opt = DualModeDigestCache::default();
            let mut leg_c = make_base();
            let mut opt_c = make_base();
            let _ = leg.refresh_cached(&leg_c, page_tokens);
            let _ = opt.refresh_cached(&opt_c, page_tokens);

            let extra_leg: Vec<CachedPrefix> =
                (0..100u64).map(|k| make_entry(30_000 + k)).collect();
            let extra_opt: Vec<CachedPrefix> =
                (0..100u64).map(|k| make_entry(30_000 + k)).collect();
            let n_steps = extra_leg.len() as f64;

            let t0 = Instant::now();
            for e in extra_leg {
                leg_c.pop_front();
                leg_c.push_back(e);
                black_box(leg.refresh_cached(&leg_c, page_tokens));
            }
            let leg_us = t0.elapsed().as_secs_f64() * 1e6 / n_steps;

            let t1 = Instant::now();
            for e in extra_opt {
                opt_c.pop_front();
                opt_c.push_back(e);
                black_box(opt.refresh_cached(&opt_c, page_tokens));
            }
            let opt_us = t1.elapsed().as_secs_f64() * 1e6 / n_steps;
            eprintln!(
                "BENCH fifo_rotate_c512_144b: ref={leg_us:.2}us opt={opt_us:.2}us speedup={:.2}x",
                leg_us / opt_us
            );
        }

        // 4. Full index rebuild from already-hashed `cached_entries` (512 × 144 = 73,728 blocks).
        let base_cached = make_base();
        {
            let mut leg = LegacyDigestCacheRef::default();
            let mut opt = DualModeDigestCache::default();
            let _ = leg.refresh_cached(&base_cached, page_tokens);
            let _ = opt.refresh_cached(&base_cached, page_tokens);

            let iters = 40u32;
            let t0 = Instant::now();
            for _ in 0..iters {
                leg.rebuild_full(&base_cached, page_tokens);
                black_box(leg.digest_counts.len());
            }
            let leg_us = t0.elapsed().as_secs_f64() * 1e6 / f64::from(iters);

            let t1 = Instant::now();
            for _ in 0..iters {
                opt.rebuild_full_index(&base_cached, page_tokens);
                black_box(opt.digest_counts.len());
            }
            let opt_us = t1.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
            eprintln!(
                "BENCH full_rebuild_c512_73k_blocks: ref={leg_us:.2}us opt={opt_us:.2}us speedup={:.2}x",
                leg_us / opt_us
            );
        }

        // 5. Hot `lookup_cached_block_page_and_slot` probes across all 8,320 unique digests.
        {
            let mut leg = LegacyDigestCacheRef::default();
            let mut opt = DualModeDigestCache::default();
            let _ = leg.refresh_cached(&base_cached, page_tokens);
            let blocks = opt.refresh_cached(&base_cached, page_tokens);
            let queries: Vec<BlockDigest> = blocks.iter().copied().collect();

            let iters = 100u32;
            let t0 = Instant::now();
            let mut acc_leg = 0u64;
            for _ in 0..iters {
                for &d in &queries {
                    if let Some((pid, _)) = leg.lookup(black_box(d)) {
                        acc_leg = acc_leg.wrapping_add(u64::from(pid));
                    }
                }
            }
            let leg_us = t0.elapsed().as_secs_f64() * 1e6 / f64::from(iters);

            let t1 = Instant::now();
            let mut acc_opt = 0u64;
            for _ in 0..iters {
                for &d in &queries {
                    if let Some((pid, _)) = opt.lookup_cached_block_page_and_slot(black_box(d)) {
                        acc_opt = acc_opt.wrapping_add(u64::from(pid));
                    }
                }
            }
            let opt_us = t1.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
            assert_eq!(acc_leg, acc_opt);
            eprintln!(
                "BENCH lookup_8320_digests: ref={leg_us:.2}us opt={opt_us:.2}us speedup={:.2}x",
                leg_us / opt_us
            );
        }
    }

    #[test]
    fn cache_salt_isolates_dual_mode_digest_cache_and_preserves_unsalted_identity() {
        use crate::prefix_cache::{CacheNamespace, CacheSalt};

        let page_tokens = 16usize;
        let salt_a = CacheSalt::from_raw("tenant-a").expect("salt a");
        let salt_b = CacheSalt::from_raw("tenant-b").expect("salt b");
        let tokens: Vec<u32> = (0..48u32).map(|i| 300 + i).collect();

        // Class A identity: unsalted cached entry & lane produce exact legacy [0u8; 32] digests.
        let mut cache = DualModeDigestCache::default();
        let mut cached = VecDeque::new();
        let entry_unsalted = make_cached(2, 1, tokens.clone(), vec![10, 11, 12], 0, 3, false);
        let mut entry_a = make_cached(3, 2, tokens.clone(), vec![20, 21, 22], 0, 3, false);
        entry_a.key.namespace = Some(CacheNamespace::new(CacheNamespace::with_cache_salt(
            "base",
            Some(salt_a),
        )));
        let mut entry_b = make_cached(4, 3, tokens.clone(), vec![30, 31, 32], 0, 3, false);
        entry_b.key.namespace = Some(CacheNamespace::new(CacheNamespace::with_cache_salt(
            "base",
            Some(salt_b),
        )));
        cached.push_back(entry_unsalted);
        cached.push_back(entry_a);
        cached.push_back(entry_b);

        let blocks = cache.refresh_cached(&cached, page_tokens);
        // 3 identical token streams under 3 distinct domains => 9 distinct whole-block digests.
        assert_eq!(blocks.len(), 9);

        let ids_arc = Arc::new(tokens.clone());
        let lane_u = cache.lane_block_digests_seeded_with_salt(
            1,
            &ids_arc,
            &[],
            3,
            page_tokens,
            &cached,
            2,
            None,
        );
        let oracle_u = oracle_digests(&tokens, page_tokens);
        assert_eq!(lane_u.as_ref(), oracle_u.as_slice());

        let lane_a = cache.lane_block_digests_seeded_with_salt(
            2,
            &ids_arc,
            &[],
            3,
            page_tokens,
            &cached,
            3,
            Some(salt_a),
        );
        let lane_b = cache.lane_block_digests_seeded_with_salt(
            3,
            &ids_arc,
            &[],
            3,
            page_tokens,
            &cached,
            4,
            Some(salt_b),
        );
        // Peer lane with matching salt A gets identical digests even with wrong prefix_slot hint.
        let lane_a_peer = cache.lane_block_digests_seeded_with_salt(
            4,
            &ids_arc,
            &[],
            3,
            page_tokens,
            &cached,
            4,
            Some(salt_a),
        );
        assert_eq!(lane_a.as_ref(), lane_a_peer.as_ref());
        assert_ne!(lane_a.as_ref(), lane_u.as_ref());
        assert_ne!(lane_a.as_ref(), lane_b.as_ref());
        assert_ne!(lane_b.as_ref(), lane_u.as_ref());

        // Each digest resolves strictly to its own domain's physical page & cache slot.
        assert_eq!(
            cache.lookup_cached_block_page_and_slot(lane_u[0]),
            Some((10, 2))
        );
        assert_eq!(
            cache.lookup_cached_block_page_and_slot(lane_a[0]),
            Some((20, 3))
        );
        assert_eq!(
            cache.lookup_cached_block_page_and_slot(lane_b[0]),
            Some((30, 4))
        );

        // Incremental narrow decode blocks stay in the lane's salted domain.
        let extra: Vec<u32> = (0..16u32).map(|i| 900 + i).collect();
        let new_a = cache.newly_completed_lane_blocks_with_salt(
            2,
            &ids_arc,
            &extra,
            3,
            4,
            page_tokens,
            Some(salt_a),
        );
        let new_b = cache.newly_completed_lane_blocks_with_salt(
            3,
            &ids_arc,
            &extra,
            3,
            4,
            page_tokens,
            Some(salt_b),
        );
        assert_eq!(new_a.len(), 1);
        assert_eq!(new_b.len(), 1);
        assert_ne!(new_a[0], new_b[0]);
    }

    #[test]
    fn vmm_tier_state_change_clears_stale_index_and_falls_through_to_vram_duplicate() {
        let page_tokens = 16usize;
        let tokens: Vec<u32> = (0..32u32).map(|i| 500 + i).collect();
        let expected = oracle_digests(&tokens, page_tokens);
        assert_eq!(expected.len(), 2);

        // Entry 0 (earlier) has block 0 on Host-VMM (pid 150 >= limit 100) and block 1 in VRAM (pid 11).
        // Entry 1 (later) has both blocks in VRAM (pids 42, 43 < limit 100).
        let host_first = make_cached(2, 1, tokens.clone(), vec![150, 11], 150, 2, false);
        let vram_second = make_cached(3, 2, tokens.clone(), vec![42, 43], 42, 2, false);
        let mut cached = VecDeque::from([host_first, vram_second]);

        let mut cache = DualModeDigestCache::default();
        // Before VMM tiering is enabled, entry 0 owns both digests.
        let _ = cache.refresh_cached(&cached, page_tokens);
        assert_eq!(
            cache.lookup_cached_block_page_and_slot(expected[0]),
            Some((150, 2))
        );
        assert_eq!(
            cache.lookup_cached_block_page_and_slot(expected[1]),
            Some((11, 2))
        );

        // #2385 rev 9373 NOTE 2: sync_vmm_tier_state immediately invalidates stale
        // `digest_to_page` entries so lookups before the next refresh never return
        // a displaced page ID.
        cache.sync_vmm_tier_state(Some(100), 1);
        assert_eq!(cache.lookup_cached_block_page(expected[0]), None);
        assert_eq!(cache.lookup_cached_block_page_and_slot(expected[0]), None);
        assert_eq!(cache.lookup_cached_block_page_and_slot(expected[1]), None);

        // #2385 rev 9373 NOTE 3 (fallback linear scan path): refresh_entries only
        // without rebuilding `digest_to_page` must skip Host-VMM entry 0 on block 0
        // and fall through to VRAM-resident duplicate entry 1 (pid 42, slot 3).
        assert!(cache.refresh_entries(&cached, page_tokens));
        assert_eq!(
            cache.lookup_cached_block_page_and_slot_with(&cached, expected[0]),
            Some((42, 3))
        );
        assert_eq!(
            cache.lookup_cached_block_page_and_slot_with(&cached, expected[1]),
            Some((11, 2))
        );

        // #2385 rev 9373 NOTE 3 (indexed O(1) path): full rebuild skips Host-VMM
        // entry 0 on block 0 and indexes VRAM duplicate entry 1 (pid 42, slot 3).
        let _ = cache.refresh_cached(&cached, page_tokens);
        assert_eq!(
            cache.lookup_cached_block_page_and_slot(expected[0]),
            Some((42, 3))
        );
        assert_eq!(
            cache.lookup_cached_block_page_and_slot(expected[1]),
            Some((11, 2))
        );

        // Incremental tail-append path: evict entry 1, confirm block 0 resolves to None
        // and is excluded from `cached_blocks` (only Host-VMM copy remains), then tail-append
        // a new VRAM copy (pid 55, slot 4) and confirm O(1) incremental update publishes it.
        cached.pop_back();
        let blocks_after_pop = cache.refresh_cached(&cached, page_tokens);
        assert!(
            !blocks_after_pop.contains(&expected[0]),
            "Host-VMM-only block 0 must not be advertised in cached_blocks"
        );
        assert!(blocks_after_pop.contains(&expected[1]));
        assert_eq!(cache.lookup_cached_block_page_and_slot(expected[0]), None);
        assert_eq!(
            cache.lookup_cached_block_page_and_slot(expected[1]),
            Some((11, 2))
        );

        let vram_third = make_cached(4, 3, tokens, vec![55, 56], 55, 2, false);
        cached.push_back(vram_third);
        let blocks_after_push = cache.refresh_cached(&cached, page_tokens);
        assert!(blocks_after_push.contains(&expected[0]));
        assert!(blocks_after_push.contains(&expected[1]));
        assert_eq!(
            cache.lookup_cached_block_page_and_slot(expected[0]),
            Some((55, 4))
        );
    }

    #[test]
    fn digest_page_entry_24_byte_layout_and_pos_hint_parity() {
        assert_eq!(std::mem::size_of::<DigestPageEntry>(), 24);
        let page_tokens = 16usize;
        let t_pooled: Vec<u32> = (0..64u32).map(|i| 1_000 + i).collect(); // 4 blocks
        let t_contig: Vec<u32> = (0..48u32).map(|i| 2_000 + i).collect(); // 3 blocks
        let t_neg: Vec<u32> = (0..32u32).map(|i| 3_000 + i).collect(); // 2 blocks, negative pid at pos 1
        let d_pooled = oracle_digests(&t_pooled, page_tokens);
        let d_contig = oracle_digests(&t_contig, page_tokens);
        let d_neg = oracle_digests(&t_neg, page_tokens);

        let mut cached = VecDeque::new();
        cached.push_back(make_cached(
            10,
            1,
            t_pooled.clone(),
            vec![10, 20, 30, 40],
            0,
            4,
            false,
        ));
        cached.push_back(make_cached(11, 2, t_contig.clone(), vec![], 500, 3, false));
        cached.push_back(make_cached(12, 3, t_neg.clone(), vec![77, -1], 0, 2, false));
        // Later duplicate of t_neg with valid pid at pos 1 — shadowed by negative pid in slot 12!
        cached.push_back(make_cached(13, 4, t_neg.clone(), vec![88, 99], 0, 2, false));

        // 1. Unindexed fallback path (`refresh_entries` only)
        let mut cache = DualModeDigestCache::default();
        assert!(cache.refresh_entries(&cached, page_tokens));
        for (pos, &d) in d_pooled.iter().enumerate() {
            assert_eq!(
                cache.lookup_cached_block_page_slot_pos_with(&cached, d),
                Some((((pos + 1) * 10) as u32, 10, Some(pos)))
            );
        }
        for (pos, &d) in d_contig.iter().enumerate() {
            assert_eq!(
                cache.lookup_cached_block_page_slot_pos_with(&cached, d),
                Some((500 + pos as u32, 11, Some(pos)))
            );
        }
        assert_eq!(
            cache.lookup_cached_block_page_slot_pos_with(&cached, d_neg[0]),
            Some((77, 12, Some(0)))
        );
        assert_eq!(
            cache.lookup_cached_block_page_slot_pos_with(&cached, d_neg[1]),
            None
        );

        // 2. Indexed O(1) path (`refresh_cached`)
        let _ = cache.refresh_cached(&cached, page_tokens);
        for (pos, &d) in d_pooled.iter().enumerate() {
            assert_eq!(
                cache.lookup_cached_block_page_slot_pos_with(&cached, d),
                Some((((pos + 1) * 10) as u32, 10, Some(pos)))
            );
        }
        for (pos, &d) in d_contig.iter().enumerate() {
            assert_eq!(
                cache.lookup_cached_block_page_slot_pos_with(&cached, d),
                Some((500 + pos as u32, 11, Some(pos)))
            );
        }
        assert_eq!(
            cache.lookup_cached_block_page_slot_pos_with(&cached, d_neg[0]),
            Some((77, 12, Some(0)))
        );
        assert_eq!(
            cache.lookup_cached_block_page_slot_pos_with(&cached, d_neg[1]),
            None
        );

        // 3. Evict slot 12 -> incremental stale rescan resolves d_neg[0..2] to slot 13 with exact pos
        cached.remove(2);
        let _ = cache.refresh_cached(&cached, page_tokens);
        assert_eq!(
            cache.lookup_cached_block_page_slot_pos_with(&cached, d_neg[0]),
            Some((88, 13, Some(0)))
        );
        assert_eq!(
            cache.lookup_cached_block_page_slot_pos_with(&cached, d_neg[1]),
            Some((99, 13, Some(1)))
        );
    }

    #[test]
    fn versioned_refresh_ring_key_matches_unversioned_oracle_across_mutations() {
        let page_tokens = 16usize;
        let mut cached = VecDeque::new();
        let peer = DualModePeerBlockCache::default();
        let mut fast = DualModeDigestCache::default();
        let mut oracle = DualModeDigestCache::default();

        // 1. Initial empty ring at (ring_id=1, epoch=0)
        assert_eq!(
            fast.refresh_cached_with_peer_versioned(&cached, (1, 0), &peer, page_tokens),
            oracle.refresh_cached_with_peer(&cached, &peer, page_tokens)
        );
        let rebuilds_after_empty = fast.cached_rebuilds();
        // Repeated unchanged ring key -> O(1) skip (zero rebuilds)
        assert!(!fast.refresh_entries_versioned(&cached, (1, 0), page_tokens));
        assert_eq!(fast.cached_rebuilds(), rebuilds_after_empty);

        // 2. Push entry -> epoch bumps to 1
        let t1: Vec<u32> = (0..32u32).map(|i| 10 + i).collect();
        cached.push_back(make_cached(5, 1, t1.clone(), vec![1, 2], 0, 2, false));
        assert_eq!(
            fast.refresh_cached_with_peer_versioned(&cached, (1, 1), &peer, page_tokens),
            oracle.refresh_cached_with_peer(&cached, &peer, page_tokens)
        );
        let rebuilds_after_push = fast.cached_rebuilds();
        // Repeated unchanged (1, 1) -> zero rebuilds
        assert_eq!(
            fast.refresh_cached_with_peer_versioned(&cached, (1, 1), &peer, page_tokens),
            oracle.refresh_cached_with_peer(&cached, &peer, page_tokens)
        );
        assert_eq!(fast.cached_rebuilds(), rebuilds_after_push);

        // 3. Interleaved unversioned call clears cached_ring_key so a mutated deque
        //    under the same synthetic key still refreshes cleanly.
        let t2: Vec<u32> = (0..32u32).map(|i| 100 + i).collect();
        cached.push_back(make_cached(6, 2, t2.clone(), vec![3, 4], 0, 2, false));
        assert!(fast.refresh_entries(&cached, page_tokens));
        assert!(oracle.refresh_entries(&cached, page_tokens));
        assert_eq!(
            fast.refresh_cached_with_peer_versioned(&cached, (1, 1), &peer, page_tokens),
            oracle.refresh_cached_with_peer(&cached, &peer, page_tokens)
        );

        // 4. Page-tokens switch under identical ring_key invalidates versioned skip.
        assert_eq!(
            fast.refresh_cached_with_peer_versioned(&cached, (1, 1), &peer, 32),
            oracle.refresh_cached_with_peer(&cached, &peer, 32)
        );

        // 5. sync_vmm_tier_state clears cached_ring_key even when ring_key stays identical.
        fast.sync_vmm_tier_state(Some(3), 1);
        oracle.sync_vmm_tier_state(Some(3), 1);
        assert_eq!(
            fast.refresh_cached_with_peer_versioned(&cached, (1, 1), &peer, page_tokens),
            oracle.refresh_cached_with_peer(&cached, &peer, page_tokens)
        );
        let d2 = oracle_digests(&t2, page_tokens);
        assert_eq!(fast.lookup_cached_block_page(d2[0]), None);
        assert_eq!(oracle.lookup_cached_block_page(d2[0]), None);

        // 6. New ring_id (CachedRing replacement) invalidates cleanly.
        cached.pop_front();
        assert_eq!(
            fast.refresh_cached_with_peer_versioned(&cached, (2, 1), &peer, page_tokens),
            oracle.refresh_cached_with_peer(&cached, &peer, page_tokens)
        );
    }

    #[test]
    fn promote_hit_to_front_updates_first_entry_wins_without_full_rebuild_or_parked_resync() {
        use crate::dual_mode::runtime::DualModeWorldState;
        use crate::dual_mode::DualModePolicy;

        let page_tokens = 16usize;
        let shared: Vec<u32> = (0..32u32).map(|i| 100 + i).collect();
        let make_prompt = |tag: u32| {
            let mut v = shared.clone();
            v.extend((0..16u32).map(|i| tag * 1000 + i));
            v
        };

        // Build 4 entries sharing blocks 0..2 with distinct physical pages,
        // including an entry with a negative page id at pos 0 and one whose
        // pos 1 page resides in Host-VMM (>= vram_page_limit = 500).
        let mut cached = VecDeque::new();
        cached.push_back(make_cached(
            10,
            1,
            make_prompt(1),
            vec![10, 11, 12],
            0,
            3,
            false,
        ));
        cached.push_back(make_cached(
            11,
            2,
            make_prompt(2),
            vec![-1, 21, 22],
            0,
            3,
            false,
        ));
        cached.push_back(make_cached(
            12,
            3,
            make_prompt(3),
            vec![30, 510, 32],
            0,
            3,
            false,
        ));
        cached.push_back(make_cached(
            13,
            4,
            make_prompt(4),
            vec![40, 41, 42],
            0,
            3,
            false,
        ));

        let dm = DualModeWorldState::new(DualModePolicy::for_narrow_lanes(4, 16));
        let mut fast = DualModeDigestCache::default();
        let mut parked_only = DualModeDigestCache::default();
        fast.sync_vmm_tier_state(Some(500), 1);
        parked_only.sync_vmm_tier_state(Some(500), 1);

        let _ = fast.refresh_cached_versioned(&cached, (7, 1), page_tokens);
        assert_eq!(fast.full_index_rebuilds(), 1);
        parked_only.sync_parked_checkpoints_filtered_versioned(
            0,
            &cached,
            (7, 1),
            page_tokens,
            &dm,
            false,
            |_| false,
        );
        let initial_parked_calls = parked_only.parked_sync_calls();
        let initial_cached_rebuilds = fast.cached_rebuilds();

        // Promote entry index 2 (Host-VMM page 510 at pos 1, VRAM page 30 at pos 0)
        // to index 0, then promote entry index 2 again (negative page at pos 0),
        // then promote tail index 3 to index 0.
        for (step, promote_idx) in [2usize, 2, 3, 1].into_iter().enumerate() {
            let promoted = cached.remove(promote_idx).expect("promote idx");
            cached.push_front(promoted);
            let ring_key = (7, 2 + step as u64);

            let fast_blocks = fast.refresh_cached_versioned(&cached, ring_key, page_tokens);
            let mut oracle = DualModeDigestCache::default();
            oracle.sync_vmm_tier_state(Some(500), 1);
            let oracle_blocks = oracle.refresh_cached(&cached, page_tokens);
            assert_eq!(fast_blocks, oracle_blocks, "step {step} cached_blocks");

            for &d in oracle_blocks.iter() {
                assert_eq!(
                    fast.lookup_cached_block_page_and_slot(d),
                    oracle.lookup_cached_block_page_and_slot(d),
                    "step {step} digest_to_page parity"
                );
            }
            assert_eq!(
                fast.full_index_rebuilds(),
                1,
                "step {step}: promote_hit_to_front must not trigger full index rebuild"
            );
            assert_eq!(
                fast.cached_rebuilds(),
                initial_cached_rebuilds,
                "step {step}: promote_hit_to_front must not rebuild cached_entries"
            );

            // Unmaterialized parked-only cache must also skip parked re-registration.
            parked_only.sync_parked_checkpoints_filtered_versioned(
                0,
                &cached,
                ring_key,
                page_tokens,
                &dm,
                false,
                |_| false,
            );
            assert_eq!(
                parked_only.parked_sync_calls(),
                initial_parked_calls,
                "step {step}: promote_hit_to_front must perform 0 parked re-registrations"
            );
        }
    }
}

#[cfg(test)]
#[path = "digest_cache_tests.rs"]
mod extra_tests;
