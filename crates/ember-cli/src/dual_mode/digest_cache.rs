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
#[path = "digest_cache_core_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "digest_cache_tests.rs"]
mod extra_tests;
