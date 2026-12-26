//! Incremental O(1) endpoint-hash `BlockChain` index and mutation-epoch-tracked
//! `CachedRing` over `Serving.cached`.
//!
//! At DSV4.1-Flash C256–C512 with `--snapshot-overflow` (`DEFAULT_HOST_OVERFLOW_ROWS
//! = 2560` plus hot ring + device overflow = ~3,328 resident checkpoints per rank),
//! the unindexed lookup path scans every entry in `self.cached` twice per admission
//! (`preferred_chain_match` + `select_prefix_preferred_with_tokens`) and scans all
//! entries again on every store (`redundant` check, `chain_parent_slot`, legacy
//! non-chain check, `parent` lookup, `release_prefix`, and `stamp_snapshot_writer`).
//!
//! [`CachedRing`] wraps `VecDeque<CachedPrefix>` with a globally unique `ring_id`
//! and a monotonic `epoch` bumped automatically on every `DerefMut` access, making
//! stale index state impossible even across `std::mem::take` / `Default` or direct
//! helper/test mutations. [`ResidentChainIndex`] maps each resident checkpoint's
//! cumulative endpoint `BlockChain` digest to its slot id, tracks active block
//! lengths in a 128-byte bitset (up to 131,072 tokens at `page_tokens = 128`), and
//! resolves `slot -> deque_index` in O(1) via a ring `head_offset`, keeping hit
//! promotions, unpins, writer stamps, and non-evicting stores incremental with zero
//! full-ring scans.

use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::prefix_cache::{CacheSalt, PackageIdentity, StateArm};
use crate::session_cache::BlockChain;

use super::index::SlotMap;
use super::{
    admitted_lookup_with_tokens_for, chain_parent_slot_with_chain, preferred_chain_match,
    prefix_eligible_with_tokens_and_chain, same_session_lineage_with_chain, CachedPrefix,
    PrefixBoot, PrefixExact, PrefixLookup,
};

/// Global monotonic ring-instance counter so `Default` / `std::mem::take`
/// produces a fresh `ring_id` that can never collide with a previous ring's
/// `(ring_id, epoch)` pair.
static NEXT_RING_ID: AtomicU64 = AtomicU64::new(1);

/// Dense `slot -> logical_pos` fast-table limit (`0..32768`), covering C512,
/// C1024 (`10,768` slots), and C2048 (`21,008` slots) snapshot rings plus
/// device and host-tier virtual overflow rows without hashing. `dense_pos`
/// resizes lazily to `max_slot + 1`, so smaller rings allocate proportionally.
const DENSE_SLOT_LIMIT: usize = 32_768;

/// Sentinel indicating a slot is not present in `dense_pos`.
const POS_ABSENT: i64 = i64::MIN;

/// Inline bitset words for `present_blocks`: `16 * 64 = 1024` whole blocks
/// (covering up to 131,072 tokens at `page_tokens = 128`).
const BLOCK_WORDS: usize = 16;
const BITSET_MAX_BLOCKS: usize = BLOCK_WORDS * 64;

/// Zero-overhead identity hasher for 64-bit prefixes of SHA-256 `BlockChain`
/// digests (already uniformly distributed).
#[derive(Default)]
struct Digest64Hasher(u64);

impl Hasher for Digest64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = 0xcbf2_9ce4_8422_2325u64 ^ self.0;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }
}

type Digest64BuildHasher = BuildHasherDefault<Digest64Hasher>;
type EndpointMap = HashMap<u64, EndpointBucket, Digest64BuildHasher>;

#[inline]
fn digest_key64(digest: &[u8; 16]) -> u64 {
    u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

/// Small-buffer-optimized slot list per endpoint digest: zero heap allocation
/// for 1–2 resident checkpoints sharing the same endpoint hash.
#[derive(Debug, Clone)]
enum EndpointBucket {
    One(i64),
    Two(i64, i64),
    Many(Vec<i64>),
}

impl EndpointBucket {
    #[inline]
    fn push(&mut self, slot: i64) {
        match self {
            Self::One(a) => {
                let first = *a;
                *self = Self::Two(first, slot);
            }
            Self::Two(a, b) => {
                let v = vec![*a, *b, slot];
                *self = Self::Many(v);
            }
            Self::Many(v) => v.push(slot),
        }
    }

    #[inline]
    fn for_each(&self, mut f: impl FnMut(i64)) {
        match self {
            Self::One(a) => f(*a),
            Self::Two(a, b) => {
                f(*a);
                f(*b);
            }
            Self::Many(v) => {
                for &s in v {
                    f(s);
                }
            }
        }
    }

    #[inline]
    fn replace_slot(&mut self, old: i64, new: i64) -> bool {
        match self {
            Self::One(a) => {
                if *a == old {
                    *a = new;
                    true
                } else {
                    false
                }
            }
            Self::Two(a, b) => {
                if *a == old {
                    *a = new;
                    true
                } else if *b == old {
                    *b = new;
                    true
                } else {
                    false
                }
            }
            Self::Many(v) => {
                if let Some(slot) = v.iter_mut().find(|s| **s == old) {
                    *slot = new;
                    true
                } else {
                    false
                }
            }
        }
    }
}

/// `VecDeque<CachedPrefix>` wrapper that tracks mutations via `(ring_id, epoch)`.
///
/// Every `&mut VecDeque<CachedPrefix>` borrow through [`DerefMut`] bumps `epoch`
/// and `structural_epoch` automatically, guaranteeing [`ResidentChainIndex`] and
/// `OverflowSyncCache` can never observe stale indices or metadata. Hot-path
/// index-preserving helpers update the underlying deque and keep
/// [`ResidentChainIndex`] synchronized incrementally in O(1) (or
/// `O(min(idx, len - idx))` L1 writes on mid-ring hit promotion) while recording
/// non-structural hit promotions in a bounded ring log so overflow occupancy and
/// hot-ring summaries stay synchronized across interleaved stores, hits,
/// releases, and demotions.
#[derive(Debug)]
pub(crate) struct CachedRing {
    deque: VecDeque<CachedPrefix>,
    ring_id: u64,
    epoch: u64,
    structural_epoch: u64,
    /// Epoch of only the fields that affect the digest cache and parked
    /// checkpoint publication (entry identity/pages, poison/reuse eligibility,
    /// and eligible-entry order). Metadata-only helpers that touch clocks,
    /// readers, writers, leases, or arbitrary link fields keep this unchanged
    /// so the O(N) digest refresh can stay skipped.
    digest_epoch: u64,
    /// Untiered, unpinned reclaim counts depend on topology, readers and lease lengths.
    reclaim_epoch: u64,
    promote_seq: u64,
    recent_promotes: [u32; Self::RECENT_PROMOTE_LOG_CAP],
}

/// Cheap snapshot of the [`CachedPrefix`] fields whose change invalidates
/// `DualModeDigestCache::cached_entries` and the parked-checkpoint snapshot.
#[derive(Clone, Copy, PartialEq, Eq)]
struct DigestRelevantFields {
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
    cache_salt: Option<CacheSalt>,
    arm: StateArm,
    poisoned: bool,
    row_reuse_inflight: bool,
    images_len: usize,
}

impl DigestRelevantFields {
    #[inline]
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
            arm: entry.arm,
            poisoned: entry.poisoned,
            row_reuse_inflight: entry.row_reuse_inflight,
            images_len: entry.key.prefix.images.len(),
        }
    }
}

impl Default for CachedRing {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl CachedRing {
    pub(crate) const RECENT_PROMOTE_LOG_CAP: usize = 16;

    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            deque: VecDeque::new(),
            ring_id: NEXT_RING_ID.fetch_add(1, Ordering::Relaxed),
            epoch: 0,
            structural_epoch: 0,
            digest_epoch: 0,
            reclaim_epoch: 0,
            promote_seq: 0,
            recent_promotes: [0; Self::RECENT_PROMOTE_LOG_CAP],
        }
    }

    #[inline]
    pub(crate) fn ring_id(&self) -> u64 {
        self.ring_id
    }

    #[inline]
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch
    }

    #[inline]
    pub(crate) fn structural_epoch(&self) -> u64 {
        self.structural_epoch
    }

    #[inline]
    pub(crate) fn digest_epoch(&self) -> u64 {
        self.digest_epoch
    }

    /// Explicitly advance `digest_epoch` after an in-place interior page-ID
    /// swap (`0 < idx < pages.len() - 1`) that leaves sampled endpoints
    /// unchanged.
    #[inline]
    pub(crate) fn bump_digest_epoch(&mut self) {
        self.digest_epoch = self.digest_epoch.wrapping_add(1);
    }

    #[inline]
    pub(crate) fn reclaim_epoch(&self) -> u64 {
        self.reclaim_epoch
    }

    #[inline]
    fn track_reclaim<R>(
        epoch: &mut u64,
        entry: &mut CachedPrefix,
        mutate: impl FnOnce(&mut CachedPrefix) -> R,
    ) -> R {
        let signature = |e: &CachedPrefix| {
            (
                e.slot,
                e.in_use,
                e.parent_slot(),
                e.lease.as_ref().map_or(0, ember_core::PageLease::len),
            )
        };
        let before = signature(entry);
        let result = mutate(entry);
        if signature(entry) != before {
            *epoch = epoch.wrapping_add(1);
        }
        result
    }

    #[inline]
    pub(crate) fn promote_seq(&self) -> u64 {
        self.promote_seq
    }

    #[inline]
    pub(crate) fn recent_promote_index(&self, seq: u64) -> usize {
        self.recent_promotes[(seq as usize) & (Self::RECENT_PROMOTE_LOG_CAP - 1)] as usize
    }

    #[cfg(debug_assertions)]
    #[inline]
    fn overflow_indexed_fields(
        entry: &CachedPrefix,
    ) -> (i64, Option<(Option<i64>, bool)>, bool, bool) {
        (
            entry.slot,
            entry.link.map(|link| (link.parent, link.reply)),
            entry.is_head(),
            entry.poisoned,
        )
    }

    /// Remove `deque[index]`, run `mutate(&mut entry)`, and push it to index `0`
    /// while updating `index_state` incrementally without invalidating or
    /// rebuilding `by_endpoint`.
    ///
    /// When `index == 0`, mutates `deque[0]` directly in place with zero
    /// `VecDeque` element moves and zero `slot_pos` shifts.
    #[inline]
    pub(crate) fn promote_hit_to_front<R>(
        &mut self,
        index: usize,
        index_state: &mut ResidentChainIndex,
        mutate: impl FnOnce(&mut CachedPrefix) -> R,
    ) -> R {
        let was_synced = index_state.is_ring_synced(self);
        let result = if index == 0 {
            let entry = self.deque.front_mut().expect("selected entry");
            let digest_before = DigestRelevantFields::of(entry);
            #[cfg(debug_assertions)]
            let before = Self::overflow_indexed_fields(entry);
            let r = Self::track_reclaim(&mut self.reclaim_epoch, entry, mutate);
            #[cfg(debug_assertions)]
            debug_assert_eq!(
                Self::overflow_indexed_fields(entry),
                before,
                "promote_hit_to_front closure must not mutate slot, parent, reply, or head state"
            );
            if DigestRelevantFields::of(entry) != digest_before {
                self.digest_epoch = self.digest_epoch.wrapping_add(1);
            }
            r
        } else {
            let mut entry = self.deque.remove(index).expect("selected entry");
            let digest_before = DigestRelevantFields::of(&entry);
            #[cfg(debug_assertions)]
            let before = Self::overflow_indexed_fields(&entry);
            let r = mutate(&mut entry);
            #[cfg(debug_assertions)]
            debug_assert_eq!(
                Self::overflow_indexed_fields(&entry),
                before,
                "promote_hit_to_front closure must not mutate slot, parent, reply, or head state"
            );
            if DigestRelevantFields::of(&entry) != digest_before {
                self.digest_epoch = self.digest_epoch.wrapping_add(1);
            }
            self.deque.push_front(entry);
            r
        };
        self.epoch = self.epoch.wrapping_add(1);
        if index > 0 {
            // Moving an eligible entry to the front changes the digest cache's
            // parallel entry order even when the closure touched only clocks.
            self.digest_epoch = self.digest_epoch.wrapping_add(1);
            // Reordering can change the first parent chosen for a duplicate slot.
            self.reclaim_epoch = self.reclaim_epoch.wrapping_add(1);
            if let Ok(idx_u32) = u32::try_from(index) {
                let slot = (self.promote_seq as usize) & (Self::RECENT_PROMOTE_LOG_CAP - 1);
                self.recent_promotes[slot] = idx_u32;
                self.promote_seq = self.promote_seq.wrapping_add(1);
            } else {
                self.structural_epoch = self.structural_epoch.wrapping_add(1);
            }
        }
        if was_synced {
            index_state.on_promote_to_front(self, index);
        }
        result
    }

    /// Mutate an existing entry's non-indexed metadata (e.g. `last_used`,
    /// `last_active_ms`, `host_origin`, `writer`, or VMM in-place `lease`/
    /// `pages`/`page_base`) by `deque_index` without invalidating
    /// `index_state` or `OverflowSyncCache`.
    #[inline]
    pub(crate) fn mutate_metadata_at(
        &mut self,
        index: usize,
        index_state: &mut ResidentChainIndex,
        mutate: impl FnOnce(&mut CachedPrefix),
    ) {
        let _ = self.mutate_metadata_at_ret(index, index_state, mutate);
    }

    /// Like [`Self::mutate_metadata_at`], returning `Some(R)` when `index` was
    /// in bounds and mutated in place without bumping `structural_epoch`.
    #[inline]
    pub(crate) fn mutate_metadata_at_ret<R>(
        &mut self,
        index: usize,
        index_state: &mut ResidentChainIndex,
        mutate: impl FnOnce(&mut CachedPrefix) -> R,
    ) -> Option<R> {
        let was_synced = index_state.is_ring_synced(self);
        let entry = self.deque.get_mut(index)?;
        let digest_before = DigestRelevantFields::of(entry);
        #[cfg(debug_assertions)]
        let before = Self::overflow_indexed_fields(entry);
        let out = Self::track_reclaim(&mut self.reclaim_epoch, entry, mutate);
        #[cfg(debug_assertions)]
        debug_assert_eq!(
            Self::overflow_indexed_fields(entry),
            before,
            "mutate_metadata_at_ret closure must not mutate slot, parent, reply, or head state"
        );
        if DigestRelevantFields::of(entry) != digest_before {
            self.digest_epoch = self.digest_epoch.wrapping_add(1);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if was_synced {
            index_state.sync_epoch_only(self);
        }
        Some(out)
    }

    /// O(1) slot lookup + in-place metadata mutation (`host_origin`, `writer`,
    /// `snapshot_pages`, reader pin, row-account clocks) when `index_state` is
    /// synced, falling back cleanly to a non-structural scan otherwise.
    #[inline]
    pub(crate) fn mutate_metadata_by_slot(
        &mut self,
        slot: i64,
        index_state: &mut ResidentChainIndex,
        mutate: impl FnOnce(&mut CachedPrefix),
    ) {
        let _ = self.mutate_metadata_by_slot_ret(slot, index_state, mutate);
    }

    /// Like [`Self::mutate_metadata_by_slot`], returning `Some(R)` when an
    /// entry at `slot` was found and mutated in place without bumping
    /// `structural_epoch`.
    #[inline]
    pub(crate) fn mutate_metadata_by_slot_ret<R>(
        &mut self,
        slot: i64,
        index_state: &mut ResidentChainIndex,
        mutate: impl FnOnce(&mut CachedPrefix) -> R,
    ) -> Option<R> {
        if index_state.is_ring_synced(self) && !index_state.has_duplicate_slots {
            let idx = index_state.slot_deque_index(slot)?;
            let entry = self.deque.get_mut(idx)?;
            if entry.slot != slot {
                return None;
            }
            let digest_before = DigestRelevantFields::of(entry);
            #[cfg(debug_assertions)]
            let before = Self::overflow_indexed_fields(entry);
            let out = Self::track_reclaim(&mut self.reclaim_epoch, entry, mutate);
            #[cfg(debug_assertions)]
            debug_assert_eq!(
                Self::overflow_indexed_fields(entry),
                before,
                "mutate_metadata_by_slot_ret closure must not mutate slot, parent, reply, head, or poisoned state"
            );
            if DigestRelevantFields::of(entry) != digest_before {
                self.digest_epoch = self.digest_epoch.wrapping_add(1);
            }
            self.epoch = self.epoch.wrapping_add(1);
            index_state.sync_epoch_only(self);
            return Some(out);
        }
        let entry = self.deque.iter_mut().find(|entry| entry.slot == slot)?;
        let digest_before = DigestRelevantFields::of(entry);
        #[cfg(debug_assertions)]
        let before = Self::overflow_indexed_fields(entry);
        let out = Self::track_reclaim(&mut self.reclaim_epoch, entry, mutate);
        #[cfg(debug_assertions)]
        debug_assert_eq!(
            Self::overflow_indexed_fields(entry),
            before,
            "mutate_metadata_by_slot_ret closure must not mutate slot, parent, reply, head, or poisoned state"
        );
        if DigestRelevantFields::of(entry) != digest_before {
            self.digest_epoch = self.digest_epoch.wrapping_add(1);
        }
        self.epoch = self.epoch.wrapping_add(1);
        Some(out)
    }

    /// Mutate non-indexed metadata on every resident entry matching `slot`
    /// without bumping `structural_epoch`. Uses O(1) slot lookup when
    /// `index_state` is synced without duplicate slots, and falls back to a
    /// non-structural deque scan otherwise.
    #[inline]
    pub(crate) fn mutate_metadata_for_slot_matches(
        &mut self,
        slot: i64,
        index_state: &mut ResidentChainIndex,
        mut mutate: impl FnMut(&mut CachedPrefix),
    ) {
        if index_state.is_ring_synced(self) && !index_state.has_duplicate_slots {
            if let Some(idx) = index_state.slot_deque_index(slot) {
                if let Some(entry) = self.deque.get_mut(idx) {
                    if entry.slot == slot {
                        let digest_before = DigestRelevantFields::of(entry);
                        #[cfg(debug_assertions)]
                        let before = Self::overflow_indexed_fields(entry);
                        Self::track_reclaim(&mut self.reclaim_epoch, entry, mutate);
                        #[cfg(debug_assertions)]
                        debug_assert_eq!(
                            Self::overflow_indexed_fields(entry),
                            before,
                            "mutate_metadata_for_slot_matches closure must not mutate slot, parent, reply, head, or poisoned state"
                        );
                        if DigestRelevantFields::of(entry) != digest_before {
                            self.digest_epoch = self.digest_epoch.wrapping_add(1);
                        }
                        self.epoch = self.epoch.wrapping_add(1);
                        index_state.sync_epoch_only(self);
                    }
                }
            }
            return;
        }
        let mut touched = false;
        let mut digest_changed = false;
        for entry in &mut self.deque {
            if entry.slot != slot {
                continue;
            }
            let digest_before = DigestRelevantFields::of(entry);
            #[cfg(debug_assertions)]
            let before = Self::overflow_indexed_fields(entry);
            Self::track_reclaim(&mut self.reclaim_epoch, entry, &mut mutate);
            #[cfg(debug_assertions)]
            debug_assert_eq!(
                Self::overflow_indexed_fields(entry),
                before,
                "mutate_metadata_for_slot_matches closure must not mutate slot, parent, reply, head, or poisoned state"
            );
            digest_changed |= DigestRelevantFields::of(entry) != digest_before;
            touched = true;
        }
        if touched {
            self.epoch = self.epoch.wrapping_add(1);
            if digest_changed {
                self.digest_epoch = self.digest_epoch.wrapping_add(1);
            }
        }
    }

    /// Fast O(1) reader release for an unpoisoned ring, avoiding both the
    /// linear scan in `unpin_prefix` and index invalidation.
    ///
    /// Returns `Some(0)` if handled cleanly in place, or `None` when the caller
    /// must fall back to [`super::unpin_prefix`] (e.g. any poisoned entry may
    /// become eligible for subtree retirement, unsynced index, or duplicate
    /// slots).
    #[inline]
    pub(crate) fn try_release_unpoisoned_reader(
        &mut self,
        prefix_slot: i64,
        index_state: &mut ResidentChainIndex,
    ) -> Option<usize> {
        if !index_state.proves_unpoisoned(self) || index_state.has_duplicate_slots {
            return None;
        }
        let Some(idx) = index_state.slot_deque_index(prefix_slot) else {
            return Some(0);
        };
        let entry = self.deque.get_mut(idx)?;
        if entry.slot != prefix_slot || entry.poisoned {
            return None;
        }
        let was_in_use = entry.in_use;
        entry.release_reader();
        if entry.in_use != was_in_use {
            self.reclaim_epoch = self.reclaim_epoch.wrapping_add(1);
        }
        self.epoch = self.epoch.wrapping_add(1);
        index_state.sync_epoch_only(self);
        Some(0)
    }

    /// Rekey `deque[index].slot` from `old_slot` to `new_slot` in place while
    /// updating `index_state` incrementally in O(1) so non-evicting overflow
    /// demotions never force a full [`ResidentChainIndex::rebuild`].
    ///
    /// Returns `true` when `deque[index]` matched `old_slot` and was updated.
    #[inline]
    pub(crate) fn rekey_slot_in_place(
        &mut self,
        index: usize,
        old_slot: i64,
        new_slot: i64,
        index_state: &mut ResidentChainIndex,
    ) -> bool {
        let was_synced = index_state.is_ring_synced(self) && !index_state.has_duplicate_slots;
        let Some(entry) = self.deque.get_mut(index) else {
            return false;
        };
        if entry.slot != old_slot {
            return false;
        }
        entry.slot = new_slot;
        self.epoch = self.epoch.wrapping_add(1);
        self.structural_epoch = self.structural_epoch.wrapping_add(1);
        self.digest_epoch = self.digest_epoch.wrapping_add(1);
        self.reclaim_epoch = self.reclaim_epoch.wrapping_add(1);
        if was_synced {
            if old_slot != new_slot && index_state.parent_count(old_slot) != 0 {
                index_state.synced_ring_id = 0;
            } else {
                index_state.on_rekey_slot(self, index, old_slot, new_slot);
            }
        }
        true
    }

    /// Rekey every resident entry at `old_slot` to `new_slot` and rewrite every
    /// child's `link.parent == Some(old_slot)` to `Some(new_slot)`, keeping
    /// `index_state` (including its `reply_slots` and `parent_counts` topology)
    /// incrementally synchronized whenever `old_slot` is unique or absent.
    pub(crate) fn rekey_slot_and_children_in_place(
        &mut self,
        old_slot: i64,
        new_slot: i64,
        index_state: &mut ResidentChainIndex,
    ) {
        let was_synced = index_state.is_ring_synced(self) && !index_state.has_duplicate_slots;
        let mut rekeyed_idx: Option<usize> = None;
        let mut rekey_count = 0usize;
        let mut rewritten_children: u32 = 0;
        let (front, back) = self.deque.as_mut_slices();
        let front_len = front.len();
        for (i, entry) in front.iter_mut().enumerate() {
            if entry.slot == old_slot {
                entry.slot = new_slot;
                rekeyed_idx = Some(i);
                rekey_count += 1;
            }
            if let Some(link) = entry.link.as_mut() {
                if link.parent == Some(old_slot) {
                    link.parent = Some(new_slot);
                    rewritten_children = rewritten_children.saturating_add(1);
                }
            }
        }
        for (i, entry) in back.iter_mut().enumerate() {
            if entry.slot == old_slot {
                entry.slot = new_slot;
                rekeyed_idx = Some(front_len + i);
                rekey_count += 1;
            }
            if let Some(link) = entry.link.as_mut() {
                if link.parent == Some(old_slot) {
                    link.parent = Some(new_slot);
                    rewritten_children = rewritten_children.saturating_add(1);
                }
            }
        }
        self.epoch = self.epoch.wrapping_add(1);
        self.structural_epoch = self.structural_epoch.wrapping_add(1);
        self.digest_epoch = self.digest_epoch.wrapping_add(1);
        self.reclaim_epoch = self.reclaim_epoch.wrapping_add(1);
        if was_synced {
            if rekey_count == 1 {
                if let Some(idx) = rekeyed_idx {
                    index_state.on_rekey_slot_with_children(
                        self,
                        idx,
                        old_slot,
                        new_slot,
                        rewritten_children,
                    );
                } else {
                    index_state.synced_ring_id = 0;
                }
            } else if rekey_count == 0 {
                index_state.on_rekey_children_only(self, old_slot, new_slot, rewritten_children);
            } else {
                index_state.synced_ring_id = 0;
            }
        }
    }
}

impl Deref for CachedRing {
    type Target = VecDeque<CachedPrefix>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.deque
    }
}

impl DerefMut for CachedRing {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.epoch = self.epoch.wrapping_add(1);
        self.structural_epoch = self.structural_epoch.wrapping_add(1);
        self.digest_epoch = self.digest_epoch.wrapping_add(1);
        self.reclaim_epoch = self.reclaim_epoch.wrapping_add(1);
        &mut self.deque
    }
}

impl FromIterator<CachedPrefix> for CachedRing {
    #[inline]
    fn from_iter<T: IntoIterator<Item = CachedPrefix>>(iter: T) -> Self {
        Self {
            deque: iter.into_iter().collect(),
            ring_id: NEXT_RING_ID.fetch_add(1, Ordering::Relaxed),
            epoch: 0,
            structural_epoch: 0,
            digest_epoch: 0,
            reclaim_epoch: 0,
            promote_seq: 0,
            recent_promotes: [0; Self::RECENT_PROMOTE_LOG_CAP],
        }
    }
}

impl From<VecDeque<CachedPrefix>> for CachedRing {
    #[inline]
    fn from(deque: VecDeque<CachedPrefix>) -> Self {
        Self {
            deque,
            ring_id: NEXT_RING_ID.fetch_add(1, Ordering::Relaxed),
            epoch: 0,
            structural_epoch: 0,
            digest_epoch: 0,
            reclaim_epoch: 0,
            promote_seq: 0,
            recent_promotes: [0; Self::RECENT_PROMOTE_LOG_CAP],
        }
    }
}

impl IntoIterator for CachedRing {
    type Item = CachedPrefix;
    type IntoIter = std::collections::vec_deque::IntoIter<CachedPrefix>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.deque.into_iter()
    }
}

impl<'a> IntoIterator for &'a CachedRing {
    type Item = &'a CachedPrefix;
    type IntoIter = std::collections::vec_deque::Iter<'a, CachedPrefix>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.deque.iter()
    }
}

impl<'a> IntoIterator for &'a mut CachedRing {
    type Item = &'a mut CachedPrefix;
    type IntoIter = std::collections::vec_deque::IterMut<'a, CachedPrefix>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.epoch = self.epoch.wrapping_add(1);
        self.structural_epoch = self.structural_epoch.wrapping_add(1);
        self.digest_epoch = self.digest_epoch.wrapping_add(1);
        self.reclaim_epoch = self.reclaim_epoch.wrapping_add(1);
        self.deque.iter_mut()
    }
}

/// Incremental endpoint-hash index over [`CachedRing`].
#[derive(Debug, Default)]
pub(crate) struct ResidentChainIndex {
    synced_ring_id: u64,
    synced_epoch: u64,
    synced_structural_epoch: u64,
    indexed_page_tokens: usize,
    has_duplicate_slots: bool,
    head_offset: i64,
    by_endpoint: EndpointMap,
    present_blocks: [u64; BLOCK_WORDS],
    overflow_blocks: Vec<usize>,
    unindexed_slots: Vec<i64>,
    /// Superset of resident slots with `link.reply == true` (may retain a slot
    /// whose `link.reply` was cleared in-place during a reply-to-reply
    /// continuation until the next `rebuild()`; readers check `entry.is_reply()`).
    reply_slots: Vec<i64>,
    /// Exact count of resident entries whose `link.parent == Some(slot)`.
    parent_counts: SlotMap<u32>,
    dense_pos: Vec<i64>,
    sparse_pos: SlotMap<i64>,
    poisoned_count: usize,
    non_chain_count: usize,
    min_nonzero_span: usize,
    max_span: usize,
    uniform_model_identity: bool,
    cached_domain: Option<[u8; 32]>,
}

impl ResidentChainIndex {
    #[inline]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn is_ring_synced(&self, ring: &CachedRing) -> bool {
        self.synced_ring_id != 0
            && self.synced_ring_id == ring.ring_id()
            && self.synced_epoch == ring.epoch()
            && self.indexed_page_tokens > 0
    }

    #[inline]
    fn is_synced(&self, ring: &CachedRing, page_tokens: usize) -> bool {
        self.synced_ring_id != 0
            && self.synced_ring_id == ring.ring_id()
            && self.synced_epoch == ring.epoch()
            && self.indexed_page_tokens == page_tokens
    }

    #[inline]
    fn sync_epoch_only(&mut self, ring: &CachedRing) {
        self.synced_ring_id = ring.ring_id();
        self.synced_epoch = ring.epoch();
        self.synced_structural_epoch = ring.structural_epoch();
    }

    #[inline]
    pub(crate) fn ensure_synced(&mut self, ring: &CachedRing, page_tokens: usize) {
        let page = page_tokens.max(1);
        if !self.is_synced(ring, page) {
            self.rebuild(ring, page);
        }
    }

    /// A clean synchronized count lets a batch release skip the mutable
    /// retirement pass. A stale count cannot rule out a newly poisoned row.
    #[inline]
    pub(crate) fn proves_unpoisoned(&self, ring: &CachedRing) -> bool {
        self.is_ring_synced(ring) && self.poisoned_count == 0
    }

    /// Superset of resident slots stamped as reply checkpoints (`link.reply`).
    #[inline]
    pub(crate) fn reply_slots(&self) -> &[i64] {
        &self.reply_slots
    }

    /// Exact number of resident entries whose `link.parent == Some(slot)`.
    #[inline]
    pub(crate) fn parent_count(&self, slot: i64) -> u32 {
        self.parent_counts.get(&slot).copied().unwrap_or(0)
    }

    #[inline]
    fn rename_reply_slot(&mut self, old_slot: i64, new_slot: i64) -> bool {
        if old_slot == new_slot {
            return true;
        }
        if !self.reply_slots.contains(&old_slot) {
            return false;
        }
        self.reply_slots.retain(|&s| s != old_slot && s != new_slot);
        self.reply_slots.push(new_slot);
        true
    }

    /// Number of resident entries with `!entry.in_chain()` (always `0` on a
    /// pooled `--session-cache` boot), allowing O(1) skip of the legacy
    /// non-chain predecessor scan in `store_prefix_checkpoint`.
    #[inline]
    pub(crate) fn non_chain_count(&self) -> usize {
        self.non_chain_count
    }

    /// O(1) exact `slot -> deque_index` lookup when `self` is synced to `ring`
    /// without duplicate slots.
    ///
    /// Returns `Some(Some(idx))` when `slot` is resident at `ring[idx]`,
    /// `Some(None)` when `slot` is guaranteed absent from `ring`, or `None`
    /// when `self` is unsynced or duplicate slots exist and the caller must
    /// fall back to a linear scan.
    #[inline]
    pub(crate) fn try_find_slot_deque_index(
        &self,
        ring: &CachedRing,
        slot: i64,
    ) -> Option<Option<usize>> {
        if !self.is_ring_synced(ring) || self.has_duplicate_slots {
            return None;
        }
        Some(
            self.slot_deque_index(slot)
                .filter(|&idx| ring.get(idx).is_some_and(|e| e.slot == slot)),
        )
    }

    #[inline]
    pub(crate) fn is_synced_to_ring(&self, ring: &CachedRing) -> bool {
        self.is_ring_synced(ring)
    }

    /// Whether this index is synced to `ring` at `page_tokens`' exact block width.
    #[inline]
    pub(crate) fn is_synced_to_ring_for_page(&self, ring: &CachedRing, page_tokens: usize) -> bool {
        self.is_synced(ring, page_tokens.max(1))
    }

    #[inline]
    pub(crate) fn has_duplicate_slots(&self) -> bool {
        self.has_duplicate_slots
    }

    /// Maximum `entry.key.span()` across all entries in `ring` (indexed and
    /// unindexed) when `self` is synced to `ring`, or `None` when unsynced.
    #[inline]
    pub(crate) fn max_span_if_synced(&self, ring: &CachedRing) -> Option<usize> {
        self.is_ring_synced(ring).then_some(self.max_span)
    }

    /// Uniform `domain_digest()` shared by every entry in `ring` when `self`
    /// is synced to `(ring, page_tokens)` without duplicate slots, or `None`
    /// when unsynced, duplicate-slotted, empty, or multi-domain.
    #[inline]
    pub(crate) fn cached_domain_if_synced(
        &self,
        ring: &CachedRing,
        page_tokens: usize,
    ) -> Option<[u8; 32]> {
        let page = page_tokens.max(1);
        if !self.is_synced(ring, page) || self.has_duplicate_slots {
            return None;
        }
        self.cached_domain
    }

    /// Whether any indexed entry in `ring` has strictly more than `blocks`
    /// whole `BlockChain` blocks (`entry_blocks > blocks`), returning `None`
    /// when `self` is unsynced to `(ring, page_tokens)` or has duplicate slots.
    #[inline]
    pub(crate) fn has_indexed_blocks_gt(
        &self,
        ring: &CachedRing,
        page_tokens: usize,
        blocks: usize,
    ) -> Option<bool> {
        let page = page_tokens.max(1);
        if !self.is_synced(ring, page) || self.has_duplicate_slots {
            return None;
        }
        if !self.overflow_blocks.is_empty()
            && self.overflow_blocks.last().copied().unwrap_or(0) > blocks
        {
            return Some(true);
        }
        if blocks >= BITSET_MAX_BLOCKS {
            return Some(false);
        }
        let start_word = blocks >> 6;
        let start_bit = blocks & 63;
        let first_mask = u64::MAX << start_bit;
        if (self.present_blocks[start_word] & first_mask) != 0 {
            return Some(true);
        }
        for &w in &self.present_blocks[start_word + 1..] {
            if w != 0 {
                return Some(true);
            }
        }
        Some(false)
    }

    /// O(1)-accelerated prefix residency check over `ring` for a `span`-token
    /// prefix with `full_blocks = span / page_tokens`.
    ///
    /// Callers' `matches_entry` predicate MUST reject entries with
    /// `entry.key.span() < span`. Returns:
    /// - `Some(true)` on an O(1) exact-block endpoint hit (or `unindexed_slots`
    ///   hit),
    /// - `Some(false)` when `ring` is empty, `span > max_span`, or the synced
    ///   uniform-domain index proves no entry at `blocks >= full_blocks`
    ///   matches,
    /// - `None` when a strictly longer indexed entry exists or the index is
    ///   unsynced / multi-domain / duplicate-slotted (caller falls back to a
    ///   linear scan).
    #[inline]
    pub(crate) fn try_has_resident_prefix(
        &self,
        ring: &CachedRing,
        page_tokens: usize,
        span: usize,
        local_domain: Option<[u8; 32]>,
        expected_block_hash: Option<&[u8; 16]>,
        mut matches_entry: impl FnMut(&CachedPrefix) -> bool,
    ) -> Option<bool> {
        if ring.is_empty() {
            return Some(false);
        }
        if let Some(max_span) = self.max_span_if_synced(ring) {
            if span > max_span {
                return Some(false);
            }
        }
        let page = page_tokens.max(1);
        let full_blocks = span / page;
        if full_blocks == 0 {
            return None;
        }
        let expected = expected_block_hash?;
        let mut found = false;
        let probed = self.for_each_endpoint_match(ring, page, expected, |idx| {
            if !found && matches_entry(&ring[idx]) {
                found = true;
            }
        });
        if !probed {
            return None;
        }
        if found {
            return Some(true);
        }
        if let Some(domain) = local_domain {
            if self.cached_domain_if_synced(ring, page) == Some(domain)
                && self.has_indexed_blocks_gt(ring, page, full_blocks) == Some(false)
            {
                return Some(false);
            }
        }
        None
    }

    /// O(bucket_size) endpoint-digest probe over `ring` when `self` is synced
    /// to `(ring, page_tokens)` without duplicate slots.
    ///
    /// Visits every resident deque index whose indexed `BlockChain` endpoint
    /// shares `target_digest`'s 64-bit key plus every `unindexed_slots` entry
    /// (covering chainless, misaligned, or mismatched-domain entries), and
    /// returns `true`. Returns `false` when `self` is unsynced or contains
    /// duplicate slots so callers can fall back to a full ring scan.
    #[inline]
    pub(crate) fn for_each_endpoint_match(
        &self,
        ring: &CachedRing,
        page_tokens: usize,
        target_digest: &[u8; 16],
        mut f: impl FnMut(usize),
    ) -> bool {
        let page = page_tokens.max(1);
        if !self.is_synced(ring, page) || self.has_duplicate_slots {
            return false;
        }
        let key64 = digest_key64(target_digest);
        if let Some(bucket) = self.by_endpoint.get(&key64) {
            bucket.for_each(|slot| {
                if let Some(idx) = self.slot_deque_index(slot) {
                    if ring.get(idx).is_some_and(|e| e.slot == slot) {
                        f(idx);
                    }
                }
            });
        }
        if !self.unindexed_slots.is_empty() {
            for &slot in &self.unindexed_slots {
                if let Some(idx) = self.slot_deque_index(slot) {
                    if ring.get(idx).is_some_and(|e| e.slot == slot) {
                        f(idx);
                    }
                }
            }
        }
        true
    }

    /// O(present_blocks) deepest-first prefix-ancestor probe over `ring`.
    ///
    /// Syncs `self` to `(ring, page_tokens)` and visits every resident deque
    /// index whose indexed `BlockChain` endpoint matches any prefix block
    /// `1..=max_blocks` of `live_chain` (deepest block first, stopping block
    /// descent as soon as `inspect` reports a match at a block level because
    /// every entry at depth `b` strictly exceeds every entry at depth `< b` in
    /// token span), plus every `unindexed_slots` entry (chainless, sub-page,
    /// misaligned, or cross-domain entries).
    ///
    /// Returns `false` when `self` has duplicate slots or `live_chain` does
    /// not match `(page_tokens, key.domain_digest())` so callers can fall back
    /// to a full ring scan.
    pub(crate) fn for_each_prefix_ancestor_desc(
        &mut self,
        ring: &CachedRing,
        page_tokens: usize,
        live_chain: &BlockChain,
        key: &PackageIdentity,
        max_span: usize,
        mut inspect: impl FnMut(usize) -> bool,
    ) -> bool {
        if ring.is_empty() || max_span == 0 {
            return true;
        }
        let page = page_tokens.max(1);
        self.ensure_synced(ring, page);
        let max_blocks = max_span / page;
        if self.has_duplicate_slots
            || live_chain.block_tokens() != page
            || live_chain.blocks() < max_blocks
        {
            return false;
        }
        let key_domain = if let Some(cached) = self.cached_domain {
            if key.same_domain(&ring[0].key) {
                cached
            } else {
                key.domain_digest()
            }
        } else {
            key.domain_digest()
        };
        if live_chain.domain() != key_domain {
            return false;
        }
        if max_blocks > 0 {
            let live_hashes = live_chain.hashes();
            self.for_each_present_block_desc(max_blocks, |blocks| {
                let target_digest = &live_hashes[blocks - 1];
                let key64 = digest_key64(target_digest);
                let mut found = false;
                if let Some(bucket) = self.by_endpoint.get(&key64) {
                    bucket.for_each(|slot| {
                        let Some(idx) = self.slot_deque_index(slot) else {
                            return;
                        };
                        let entry = &ring[idx];
                        if let Some(ec) = entry.chain.as_deref() {
                            if ec.blocks() == blocks && ec.hashes()[blocks - 1] == *target_digest {
                                found |= inspect(idx);
                            }
                        }
                    });
                }
                found
            });
        }
        if !self.unindexed_slots.is_empty() {
            for &slot in &self.unindexed_slots {
                if let Some(idx) = self.slot_deque_index(slot) {
                    if ring.get(idx).is_some_and(|e| e.slot == slot) {
                        let _ = inspect(idx);
                    }
                }
            }
        }
        true
    }

    /// O(1) `slot -> deque_index` resolution when synced without duplicate slots.
    #[inline]
    pub(crate) fn slot_deque_index(&self, slot: i64) -> Option<usize> {
        if self.has_duplicate_slots {
            return None;
        }
        let raw = if let Ok(idx) = usize::try_from(slot) {
            if idx < DENSE_SLOT_LIMIT {
                *self.dense_pos.get(idx)?
            } else {
                *self.sparse_pos.get(&slot)?
            }
        } else {
            *self.sparse_pos.get(&slot)?
        };
        if raw == POS_ABSENT {
            return None;
        }
        usize::try_from(raw.checked_sub(self.head_offset)?).ok()
    }

    #[inline]
    fn clear_slot_raw_pos(&mut self, slot: i64) -> Option<i64> {
        if let Ok(idx) = usize::try_from(slot) {
            if idx < DENSE_SLOT_LIMIT {
                if let Some(cell) = self.dense_pos.get_mut(idx) {
                    let prev = *cell;
                    *cell = POS_ABSENT;
                    return (prev != POS_ABSENT).then_some(prev);
                }
                return None;
            }
        }
        self.sparse_pos.remove(&slot)
    }

    #[inline]
    fn set_slot_raw_pos(&mut self, slot: i64, raw_pos: i64) -> bool {
        if let Ok(idx) = usize::try_from(slot) {
            if idx < DENSE_SLOT_LIMIT {
                if idx >= self.dense_pos.len() {
                    self.dense_pos.resize(idx + 1, POS_ABSENT);
                }
                let existed = self.dense_pos[idx] != POS_ABSENT;
                self.dense_pos[idx] = raw_pos;
                return existed;
            }
        }
        self.sparse_pos.insert(slot, raw_pos).is_some()
    }

    /// Incremental O(1) update after `ring[idx].slot` changed from `old_slot`
    /// to `new_slot`. Fails closed by invalidating `synced_ring_id` if any
    /// uniqueness or bucket invariant is unexpected.
    fn on_rekey_slot(&mut self, ring: &CachedRing, idx: usize, old_slot: i64, new_slot: i64) {
        if self.has_duplicate_slots {
            self.synced_ring_id = 0;
            return;
        }
        if old_slot == new_slot {
            self.sync_epoch_only(ring);
            return;
        }
        if self.slot_deque_index(new_slot).is_some() {
            self.has_duplicate_slots = true;
            self.synced_ring_id = 0;
            return;
        }
        let Some(raw_pos) = self.clear_slot_raw_pos(old_slot) else {
            self.synced_ring_id = 0;
            return;
        };
        if raw_pos
            .checked_sub(self.head_offset)
            .and_then(|d| usize::try_from(d).ok())
            != Some(idx)
        {
            self.synced_ring_id = 0;
            return;
        }
        self.set_slot_raw_pos(new_slot, raw_pos);

        let entry = &ring[idx];
        let page = self.indexed_page_tokens;
        if let Some(chain) = entry.chain.as_deref() {
            let blocks = chain.blocks();
            if blocks > 0 && chain.block_tokens() == page && blocks == entry.key.span() / page {
                let domain_matches = if let Some(cached) = self.cached_domain {
                    chain.domain() == cached
                } else {
                    chain.domain() == entry.key.domain_digest()
                };
                if domain_matches {
                    let key64 = digest_key64(&chain.hashes()[blocks - 1]);
                    if self
                        .by_endpoint
                        .get_mut(&key64)
                        .is_some_and(|bucket| bucket.replace_slot(old_slot, new_slot))
                    {
                        if ring[idx].is_reply() && !self.rename_reply_slot(old_slot, new_slot) {
                            self.synced_ring_id = 0;
                            return;
                        }
                        self.sync_epoch_only(ring);
                    } else {
                        self.synced_ring_id = 0;
                    }
                    return;
                }
            }
        }
        if let Some(slot_ref) = self.unindexed_slots.iter_mut().find(|s| **s == old_slot) {
            *slot_ref = new_slot;
            if ring[idx].is_reply() && !self.rename_reply_slot(old_slot, new_slot) {
                self.synced_ring_id = 0;
                return;
            }
            self.sync_epoch_only(ring);
        } else {
            self.synced_ring_id = 0;
        }
    }

    fn on_rekey_slot_with_children(
        &mut self,
        ring: &CachedRing,
        idx: usize,
        old_slot: i64,
        new_slot: i64,
        rewritten_children: u32,
    ) {
        self.on_rekey_slot(ring, idx, old_slot, new_slot);
        if !self.is_ring_synced(ring) {
            return;
        }
        if !self.transfer_parent_count(old_slot, new_slot, rewritten_children) {
            self.synced_ring_id = 0;
            return;
        }
        self.sync_epoch_only(ring);
    }

    fn on_rekey_children_only(
        &mut self,
        ring: &CachedRing,
        old_slot: i64,
        new_slot: i64,
        rewritten_children: u32,
    ) {
        // Called only from the `was_synced` branch after the ring epoch advanced.
        if !self.transfer_parent_count(old_slot, new_slot, rewritten_children) {
            self.synced_ring_id = 0;
            return;
        }
        self.sync_epoch_only(ring);
    }

    fn transfer_parent_count(&mut self, old_slot: i64, new_slot: i64, rewritten: u32) -> bool {
        let old_count = self.parent_counts.get(&old_slot).copied().unwrap_or(0);
        if old_count != rewritten {
            return false;
        }
        if old_slot != new_slot {
            self.parent_counts.remove(&old_slot);
            if old_count > 0 {
                let slot = self.parent_counts.entry(new_slot).or_insert(0);
                *slot = slot.saturating_add(old_count);
            }
        }
        true
    }

    #[inline]
    fn mark_block_present(&mut self, blocks: usize) {
        if blocks == 0 {
            return;
        }
        if blocks <= BITSET_MAX_BLOCKS {
            let bit = blocks - 1;
            self.present_blocks[bit >> 6] |= 1u64 << (bit & 63);
        } else if let Err(pos) = self.overflow_blocks.binary_search(&blocks) {
            self.overflow_blocks.insert(pos, blocks);
        }
    }

    #[inline]
    fn index_entry(&mut self, entry: &CachedPrefix, page: usize, domain: [u8; 32]) {
        if entry.poisoned {
            self.poisoned_count += 1;
        }
        if !entry.in_chain() {
            self.non_chain_count += 1;
        }
        let span = entry.key.span();
        if span > 0 && (self.min_nonzero_span == 0 || span < self.min_nonzero_span) {
            self.min_nonzero_span = span;
        }
        if span > self.max_span {
            self.max_span = span;
        }
        if let Some(chain) = entry.chain.as_deref() {
            let blocks = chain.blocks();
            if blocks > 0
                && chain.block_tokens() == page
                && blocks == span / page
                && chain.domain() == domain
            {
                let key64 = digest_key64(&chain.hashes()[blocks - 1]);
                self.by_endpoint
                    .entry(key64)
                    .and_modify(|bucket| bucket.push(entry.slot))
                    .or_insert(EndpointBucket::One(entry.slot));
                self.mark_block_present(blocks);
                return;
            }
        }
        self.unindexed_slots.push(entry.slot);
    }

    /// Full single-pass rebuild over `ring` (called lazily only after an
    /// untracked mutation via `DerefMut`, e.g. eviction or overflow park).
    pub(crate) fn rebuild(&mut self, ring: &CachedRing, page_tokens: usize) {
        let page = page_tokens.max(1);
        self.synced_ring_id = ring.ring_id();
        self.synced_epoch = ring.epoch();
        self.synced_structural_epoch = ring.structural_epoch();
        self.indexed_page_tokens = page;
        self.has_duplicate_slots = false;
        self.head_offset = 0;
        self.by_endpoint.clear();
        self.present_blocks = [0u64; BLOCK_WORDS];
        self.overflow_blocks.clear();
        self.unindexed_slots.clear();
        self.reply_slots.clear();
        self.parent_counts.clear();
        self.dense_pos.fill(POS_ABSENT);
        self.sparse_pos.clear();
        self.poisoned_count = 0;
        self.non_chain_count = 0;
        self.min_nonzero_span = 0;
        self.max_span = 0;
        self.uniform_model_identity = true;
        self.cached_domain = None;

        let len = ring.len();
        if len == 0 {
            return;
        }
        let need_cap = len.saturating_add(len / 4);
        if self.by_endpoint.capacity() < need_cap {
            // `by_endpoint` was cleared above, so `reserve` is relative to a
            // zero length, not the retained capacity: pass the full target.
            self.by_endpoint.reserve(need_cap);
        }

        let first_key = &ring[0].key;
        let first_domain = first_key.domain_digest();
        let mut uniform_domain = true;
        let (s0, s1) = ring.as_slices();
        for (idx, entry) in s0.iter().chain(s1.iter()).enumerate() {
            if self.set_slot_raw_pos(entry.slot, idx as i64) {
                self.has_duplicate_slots = true;
            }
            let domain = if idx == 0 {
                first_domain
            } else {
                if self.uniform_model_identity && !entry.key.model_matches(first_key) {
                    self.uniform_model_identity = false;
                }
                if entry.key.same_domain(first_key) {
                    first_domain
                } else {
                    uniform_domain = false;
                    entry.key.domain_digest()
                }
            };
            self.index_entry(entry, page, domain);
            if entry.is_reply() {
                self.reply_slots.push(entry.slot);
            }
            if let Some(parent) = entry.parent_slot() {
                let count = self.parent_counts.entry(parent).or_insert(0);
                *count = count.saturating_add(1);
            }
        }
        self.cached_domain = uniform_domain.then_some(first_domain);
    }

    /// Incremental O(min(old_index, len - old_index)) update after
    /// `ring.promote_hit_to_front(old_index, ...)`.
    fn on_promote_to_front(&mut self, ring: &CachedRing, old_index: usize) {
        self.synced_ring_id = ring.ring_id();
        self.synced_epoch = ring.epoch();
        self.synced_structural_epoch = ring.structural_epoch();
        if self.has_duplicate_slots || old_index == 0 {
            return;
        }
        let len = ring.len();
        if old_index >= len {
            self.synced_ring_id = 0;
            return;
        }
        if old_index <= len / 2 {
            // `ring[0..=old_index]` hold the rotated prefix; `ring[old_index+1..]`
            // kept their exact positions.
            for idx in 0..=old_index {
                let slot = ring[idx].slot;
                self.set_slot_raw_pos(slot, self.head_offset + idx as i64);
            }
        } else {
            // Decrementing `head_offset` shifts `ring[1..=old_index]` by +1 in O(1);
            // rewrite only `ring[0]` and the shorter suffix `ring[old_index+1..len]`.
            self.head_offset = self.head_offset.wrapping_sub(1);
            let promoted_slot = ring[0].slot;
            self.set_slot_raw_pos(promoted_slot, self.head_offset);
            for idx in (old_index + 1)..len {
                let slot = ring[idx].slot;
                self.set_slot_raw_pos(slot, self.head_offset + idx as i64);
            }
        }
    }

    /// Incremental O(1) update after a single new checkpoint was pushed to
    /// `ring[0]` with zero removals or reorders (`released.is_empty() &&
    /// victims.is_empty() && lineage_saved.is_empty()`).
    ///
    /// Fails closed (invalidating the index) unless `self.synced_structural_epoch
    /// == pre_structural_epoch` and `ring.structural_epoch() ==
    /// pre_structural_epoch + 1`, matching `OverflowSyncCache::on_push_front` so
    /// any extra structural mutation inside the store window cannot silently
    /// desync the index (metadata-only `mutate_metadata_at` stamps bump
    /// `ring.epoch()` without bumping `ring.structural_epoch()`).
    pub(crate) fn on_push_front(
        &mut self,
        ring: &CachedRing,
        page_tokens: usize,
        pre_structural_epoch: u64,
    ) {
        let page = page_tokens.max(1);
        if self.indexed_page_tokens != page
            || self.synced_ring_id != ring.ring_id()
            || self.synced_structural_epoch != pre_structural_epoch
            || ring.structural_epoch() != pre_structural_epoch.wrapping_add(1)
            || self.has_duplicate_slots
            || ring.is_empty()
        {
            self.synced_ring_id = 0;
            return;
        }
        let entry = &ring[0];
        if self.slot_deque_index(entry.slot).is_some() {
            self.has_duplicate_slots = true;
            self.synced_ring_id = 0;
            return;
        }
        self.head_offset = self.head_offset.wrapping_sub(1);
        self.set_slot_raw_pos(entry.slot, self.head_offset);
        let domain = if ring.len() > 1 {
            if self.uniform_model_identity && !entry.key.model_matches(&ring[1].key) {
                self.uniform_model_identity = false;
            }
            if let Some(prev) = self.cached_domain {
                if entry.key.same_domain(&ring[1].key) {
                    prev
                } else {
                    self.cached_domain = None;
                    entry.key.domain_digest()
                }
            } else {
                entry.key.domain_digest()
            }
        } else {
            let d = entry.key.domain_digest();
            self.cached_domain = Some(d);
            d
        };
        self.index_entry(entry, page, domain);
        if entry.is_reply() {
            self.reply_slots.push(entry.slot);
        }
        if let Some(parent) = entry.parent_slot() {
            let count = self.parent_counts.entry(parent).or_insert(0);
            *count = count.saturating_add(1);
        }
        if self.reply_slots.len() > ring.len() {
            self.synced_ring_id = 0;
            return;
        }
        self.synced_epoch = ring.epoch();
        self.synced_structural_epoch = ring.structural_epoch();
    }

    /// Visit every present block length `b` with `1 <= b <= max_blocks` in
    /// strictly descending order, stopping early when `f(b)` returns `true`.
    #[inline]
    fn for_each_present_block_desc(&self, max_blocks: usize, mut f: impl FnMut(usize) -> bool) {
        if max_blocks == 0 {
            return;
        }
        if max_blocks > BITSET_MAX_BLOCKS && !self.overflow_blocks.is_empty() {
            for &b in self.overflow_blocks.iter().rev() {
                if b <= max_blocks && f(b) {
                    return;
                }
            }
        }
        let capped = max_blocks.min(BITSET_MAX_BLOCKS);
        let top_bit = capped - 1;
        let top_word = top_bit >> 6;
        let top_mask = u64::MAX >> (63 - (top_bit & 63));
        for w_idx in (0..=top_word).rev() {
            let mut word = self.present_blocks[w_idx];
            if w_idx == top_word {
                word &= top_mask;
            }
            while word != 0 {
                let high = 63 - word.leading_zeros() as usize;
                let blocks = (w_idx << 6) + high + 1;
                if f(blocks) {
                    return;
                }
                word &= !(1u64 << high);
            }
        }
    }

    /// O(P) indexed equivalent of [`admitted_lookup_with_tokens_for`], returning
    /// bit-identical [`PrefixLookup`] (`index` and `reason`) to the full linear
    /// scan across every hit, tie, cold miss, and mixed-refusal miss.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn admitted_lookup_with_tokens_for(
        &mut self,
        boot: &PrefixBoot,
        ring: &CachedRing,
        live_meta: &PackageIdentity,
        live_tokens: &[u32],
        budget: u32,
        page_tokens: usize,
        dense_reader: bool,
        exact: PrefixExact,
        session_cache: bool,
        chain: Option<Arc<BlockChain>>,
    ) -> PrefixLookup {
        if let Some(reason) = boot.unknown_reason() {
            return PrefixLookup {
                index: None,
                reason,
            };
        }
        if ring.is_empty() {
            return PrefixLookup {
                index: None,
                reason: "identity",
            };
        }
        let page = page_tokens.max(1);
        self.ensure_synced(ring, page);

        if !session_cache || self.has_duplicate_slots || !live_meta.prefix.images.is_empty() {
            return admitted_lookup_with_tokens_for(
                boot,
                ring,
                live_meta,
                live_tokens,
                budget,
                page_tokens,
                dense_reader,
                exact,
                session_cache,
                chain,
            );
        }

        let live_domain = if let Some(cached) = self.cached_domain {
            if live_meta.same_domain(&ring[0].key) {
                cached
            } else {
                live_meta.domain_digest()
            }
        } else {
            live_meta.domain_digest()
        };
        let live_chain =
            chain.unwrap_or_else(|| Arc::new(BlockChain::new(page, live_domain, live_tokens)));
        if live_chain.block_tokens() != page || live_chain.domain() != live_domain {
            return admitted_lookup_with_tokens_for(
                boot,
                ring,
                live_meta,
                live_tokens,
                budget,
                page_tokens,
                dense_reader,
                exact,
                session_cache,
                Some(live_chain),
            );
        }

        let prompt_len = live_tokens.len();
        let max_blocks = if exact.full_hit() {
            live_chain.blocks()
        } else {
            live_chain.max_hit_blocks()
        };
        let live_hashes = live_chain.hashes();

        let mut best_len = 0usize;
        let mut best_min_idx = usize::MAX;
        let mut tie_count = 0usize;
        let mut saw_non_prefix_refusal = false;

        let mut inspect_idx = |idx: usize| -> bool {
            let entry = &ring[idx];
            match prefix_eligible_with_tokens_and_chain(
                entry,
                live_meta,
                live_tokens,
                prompt_len,
                page_tokens,
                boot.mode,
                dense_reader,
                exact,
                Some(&live_chain),
            ) {
                Ok(len) => {
                    if len > best_len {
                        best_len = len;
                        best_min_idx = idx;
                        tie_count = 1;
                    } else if len == best_len {
                        best_min_idx = best_min_idx.min(idx);
                        tie_count += 1;
                    }
                }
                Err(Some(reason)) if reason != "prefix" => {
                    saw_non_prefix_refusal = true;
                }
                Err(_) => {}
            }
            best_len > 0
        };

        // Probe indexed endpoint buckets from largest present block count down
        // to `1`. The first block count `b` with any eligible hit guarantees
        // `best_len >= b * page`, which strictly beats every smaller block
        // count `b' < b` (whose max span is `< b * page`).
        self.for_each_present_block_desc(max_blocks, |blocks| {
            let target_digest = &live_hashes[blocks - 1];
            let key64 = digest_key64(target_digest);
            let mut found = false;
            if let Some(bucket) = self.by_endpoint.get(&key64) {
                bucket.for_each(|slot| {
                    let Some(idx) = self.slot_deque_index(slot) else {
                        return;
                    };
                    let entry = &ring[idx];
                    if let Some(ec) = entry.chain.as_deref() {
                        if ec.blocks() == blocks && ec.hashes()[blocks - 1] == *target_digest {
                            found |= inspect_idx(idx);
                        }
                    }
                });
            }
            found
        });

        // Also check any unindexed entries (normally empty on production boots;
        // covers `< page_tokens` unaligned checkpoints or synthetic fixtures
        // without `entry.chain`).
        if !self.unindexed_slots.is_empty() {
            for &slot in &self.unindexed_slots {
                if let Some(idx) = self.slot_deque_index(slot) {
                    let _ = inspect_idx(idx);
                }
            }
        }

        if best_len > 0 {
            if tie_count == 1 {
                return PrefixLookup {
                    index: Some(best_min_idx),
                    reason: "eligible",
                };
            }
            // Multiple eligible entries share the exact maximum span `best_len`:
            // preserve `preferred_chain_match` tie-breaking when `preferred` is
            // one of the tied eligible entries; otherwise keep the smallest
            // deque index (`best_min_idx`).
            if let Some(pref) = preferred_chain_match(ring, &live_chain) {
                if ring[pref].key.span() == best_len
                    && prefix_eligible_with_tokens_and_chain(
                        &ring[pref],
                        live_meta,
                        live_tokens,
                        prompt_len,
                        page_tokens,
                        boot.mode,
                        dense_reader,
                        exact,
                        Some(&live_chain),
                    ) == Ok(best_len)
                {
                    return PrefixLookup {
                        index: Some(pref),
                        reason: "eligible",
                    };
                }
            }
            return PrefixLookup {
                index: Some(best_min_idx),
                reason: "eligible",
            };
        }

        // Complete miss: O(1) pure-prefix / all-too-long fast paths when proven
        // free of poisoned entries and mixed model-layer metadata.
        if !saw_non_prefix_refusal
            && self.poisoned_count == 0
            && self.uniform_model_identity
            && ring[0].key.model_matches(live_meta)
        {
            let has_in_range_entry = self.min_nonzero_span > 0
                && (self.min_nonzero_span < prompt_len
                    || (exact.full_hit() && self.min_nonzero_span == prompt_len));
            return PrefixLookup {
                index: None,
                reason: if has_in_range_entry {
                    "prefix"
                } else {
                    "identity"
                },
            };
        }

        // Rare mixed-refusal miss (poisoned, `in_use`, `arm`, or heterogeneous
        // model metadata): delegate to the exact linear ranker so `(common_prefix,
        // refusal_rank)` tie-breaking stays 100% identical.
        admitted_lookup_with_tokens_for(
            boot,
            ring,
            live_meta,
            live_tokens,
            budget,
            page_tokens,
            dense_reader,
            exact,
            session_cache,
            Some(live_chain),
        )
    }

    /// O(1) indexed equivalent of `store_prefix_checkpoint`'s equal-span
    /// redundant store check (`cache_glue.rs:338`), returning the smallest
    /// matching deque index.
    pub(crate) fn find_redundant_store_index(
        &mut self,
        ring: &CachedRing,
        page_tokens: usize,
        key: &PackageIdentity,
        stored_tokens: &[u32],
        arm: StateArm,
        store_chain: Option<&BlockChain>,
    ) -> Option<usize> {
        if ring.is_empty() || stored_tokens.is_empty() {
            return None;
        }
        let page = page_tokens.max(1);
        self.ensure_synced(ring, page);

        if self.has_duplicate_slots || !key.prefix.images.is_empty() {
            return ring.iter().position(|entry| {
                !entry.poisoned
                    && entry.key.span() == stored_tokens.len()
                    && (entry.arm == arm || arm == StateArm::Dense)
                    && same_session_lineage_with_chain(entry, key, stored_tokens, store_chain)
            });
        }
        let Some(sc) = store_chain else {
            return ring.iter().position(|entry| {
                !entry.poisoned
                    && entry.key.span() == stored_tokens.len()
                    && (entry.arm == arm || arm == StateArm::Dense)
                    && same_session_lineage_with_chain(entry, key, stored_tokens, None)
            });
        };
        let key_domain = if let Some(cached) = self.cached_domain {
            if key.same_domain(&ring[0].key) {
                cached
            } else {
                key.domain_digest()
            }
        } else {
            key.domain_digest()
        };
        let blocks = sc.blocks();
        if sc.block_tokens() != page
            || blocks != stored_tokens.len() / page
            || sc.domain() != key_domain
        {
            return ring.iter().position(|entry| {
                !entry.poisoned
                    && entry.key.span() == stored_tokens.len()
                    && (entry.arm == arm || arm == StateArm::Dense)
                    && same_session_lineage_with_chain(entry, key, stored_tokens, Some(sc))
            });
        }

        let mut best_idx: Option<usize> = None;
        let mut check_idx = |idx: usize| {
            if best_idx.is_some_and(|b| idx >= b) {
                return;
            }
            let entry = &ring[idx];
            if !entry.poisoned
                && entry.key.span() == stored_tokens.len()
                && (entry.arm == arm || arm == StateArm::Dense)
                && same_session_lineage_with_chain(entry, key, stored_tokens, Some(sc))
            {
                best_idx = Some(idx);
            }
        };

        if blocks > 0 {
            let target_digest = &sc.hashes()[blocks - 1];
            let key64 = digest_key64(target_digest);
            if let Some(bucket) = self.by_endpoint.get(&key64) {
                bucket.for_each(|slot| {
                    if let Some(idx) = self.slot_deque_index(slot) {
                        check_idx(idx);
                    }
                });
            }
        }
        if !self.unindexed_slots.is_empty() {
            for &slot in &self.unindexed_slots {
                if let Some(idx) = self.slot_deque_index(slot) {
                    check_idx(idx);
                }
            }
        }
        best_idx
    }

    /// O(P) indexed equivalent of [`chain_parent_slot_with_chain`], preserving
    /// exact `(span, last_used, seq, Reverse(deque_index))` winner selection.
    pub(crate) fn find_chain_parent_slot(
        &mut self,
        ring: &CachedRing,
        page_tokens: usize,
        key: &PackageIdentity,
        tokens: &[u32],
        arm: StateArm,
        store_chain: Option<&BlockChain>,
    ) -> Option<i64> {
        let max_span = tokens.len().min(key.span());
        if ring.is_empty() || max_span == 0 {
            return None;
        }
        let page = page_tokens.max(1);
        self.ensure_synced(ring, page);

        let Some(sc) = store_chain else {
            return chain_parent_slot_with_chain(ring, key, tokens, arm, None);
        };
        let key_domain = if let Some(cached) = self.cached_domain {
            if key.same_domain(&ring[0].key) {
                cached
            } else {
                key.domain_digest()
            }
        } else {
            key.domain_digest()
        };
        if self.has_duplicate_slots
            || !key.prefix.images.is_empty()
            || sc.block_tokens() != page
            || sc.blocks() < (max_span.saturating_sub(1)) / page
            || sc.domain() != key_domain
        {
            return chain_parent_slot_with_chain(ring, key, tokens, arm, Some(sc));
        }

        let max_parent_blocks = (max_span.saturating_sub(1)) / page;
        let sc_hashes = sc.hashes();
        // Compare `(span, last_used, seq, Reverse(deque_index))` so ties keep
        // the first entry in deque order, matching `chain_parent_slot_with_chain`.
        let mut best: Option<(usize, u64, u64, std::cmp::Reverse<usize>, i64)> = None;

        let mut inspect_idx = |idx: usize| -> bool {
            let entry = &ring[idx];
            if !entry.in_chain()
                || entry.poisoned
                || entry.lease.is_none()
                || (arm != StateArm::Dense && entry.arm != StateArm::Speculative)
            {
                return best.is_some();
            }
            let span = entry.key.span();
            if span >= max_span {
                return best.is_some();
            }
            let cand_key = (span, entry.last_used, entry.seq, std::cmp::Reverse(idx));
            if best.is_some_and(|(bs, bu, bq, br, _)| cand_key <= (bs, bu, bq, br)) {
                return true;
            }
            if same_session_lineage_with_chain(entry, key, tokens, Some(sc)) {
                best = Some((
                    span,
                    entry.last_used,
                    entry.seq,
                    std::cmp::Reverse(idx),
                    entry.slot,
                ));
            }
            best.is_some()
        };

        self.for_each_present_block_desc(max_parent_blocks, |blocks| {
            let target_digest = &sc_hashes[blocks - 1];
            let key64 = digest_key64(target_digest);
            let mut found = false;
            if let Some(bucket) = self.by_endpoint.get(&key64) {
                bucket.for_each(|slot| {
                    let Some(idx) = self.slot_deque_index(slot) else {
                        return;
                    };
                    let entry = &ring[idx];
                    if let Some(ec) = entry.chain.as_deref() {
                        if ec.blocks() == blocks && ec.hashes()[blocks - 1] == *target_digest {
                            found |= inspect_idx(idx);
                        }
                    }
                });
            }
            found
        });

        if !self.unindexed_slots.is_empty() {
            for &slot in &self.unindexed_slots {
                if let Some(idx) = self.slot_deque_index(slot) {
                    let _ = inspect_idx(idx);
                }
            }
        }

        best.map(|(_, _, _, _, slot)| slot)
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn lookup_mode_for_test(&self) -> (u64, u64, usize, usize, usize, bool) {
        (
            self.synced_ring_id,
            self.synced_epoch,
            self.by_endpoint.len(),
            self.unindexed_slots.len(),
            self.poisoned_count,
            self.has_duplicate_slots,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix_cache::StateArm;
    use crate::serve::cache::{ChainLink, PrefixBoot};
    use crate::serve::tests::{test_boot, test_render};
    use ember_core::page_pool::PagePool;
    use std::hint::black_box;
    use std::time::Instant;

    fn make_entry_with_pool(
        boot: &PrefixBoot,
        pool: Option<&PagePool>,
        tokens: Vec<u32>,
        slot: i64,
        seq: u64,
        last_used: u64,
        arm: StateArm,
        in_chain: bool,
        with_chain: bool,
    ) -> CachedPrefix {
        let page = boot.context.page_tokens.max(1) as usize;
        let stored_pages = tokens.len() / page;
        let key = boot.key(tokens, test_render());
        let chain = with_chain.then(|| {
            Arc::new(BlockChain::new(
                page,
                key.domain_digest(),
                key.prefix.tokens.as_slice(),
            ))
        });
        let lease = pool.and_then(|p| p.lease(1).ok());
        let pages = if lease.is_some() {
            (0..stored_pages)
                .map(|p| (slot as i32) * 1024 + p as i32)
                .collect()
        } else {
            Vec::new()
        };
        CachedPrefix {
            key,
            slot,
            page_base: slot * 1024,
            pages,
            lease,
            stored_pages,
            page_count: stored_pages.max(1),
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            writer: None,
            seq,
            last_used,
            last_active_ms: 1_000,
            arm,
            chain,
            link: in_chain.then_some(ChainLink {
                parent: None,
                reply: false,
                stored_alloc: 0,
                stored_turns: 0,
                had_child: false,
                shared_or_forked: false,
                reused: false,
            }),
        }
    }

    fn meta_only(boot: &PrefixBoot) -> PackageIdentity {
        boot.key(Vec::new(), test_render())
    }

    fn make_prompt(sys_seed: u32, sys_len: usize, conv_id: u32, extra_len: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(sys_len + extra_len);
        for i in 0..sys_len {
            out.push((sys_seed.wrapping_mul(131) ^ (i as u32).wrapping_mul(37)) % 129_280);
        }
        for i in 0..extra_len {
            out.push(
                (conv_id
                    .wrapping_mul(2654435761)
                    .wrapping_add((i as u32).wrapping_mul(97)))
                    % 129_280,
            );
        }
        out
    }

    #[test]
    fn rebuild_reserves_full_endpoint_capacity_after_clear() {
        let page = 16usize;
        let boot = test_boot(0x31, page as u32);
        let mut idx = ResidentChainIndex::new();
        // Start with a smaller retained map capacity. `HashMap::reserve` is
        // relative to `len` (zero after `clear`), so subtracting the old
        // capacity from the target under-reserves to the retained capacity.
        idx.by_endpoint = EndpointMap::with_capacity_and_hasher(32, Digest64BuildHasher::default());
        let prior_cap = idx.by_endpoint.capacity();
        assert!(prior_cap > 0);
        let n = prior_cap;
        let mut ring = CachedRing::new();
        for i in 0..n {
            let tokens: Vec<u32> = (0..page as u32)
                .map(|j| (i as u32).wrapping_mul(1009).wrapping_add(j))
                .collect();
            let slot = i as i64 + 1;
            let seq = i as u64 + 1;
            ring.push_back(make_entry_with_pool(
                &boot,
                None,
                tokens,
                slot,
                seq,
                seq,
                StateArm::Speculative,
                true,
                true,
            ));
        }
        idx.rebuild(&ring, page);
        let need_cap = n + n / 4;
        assert_eq!(idx.by_endpoint.len(), n);
        assert!(
            idx.by_endpoint.capacity() >= need_cap,
            "rebuild must reserve {need_cap} endpoint slots, got capacity {} for {n} entries",
            idx.by_endpoint.capacity()
        );
    }

    #[test]
    fn resident_chain_index_matches_linear_oracle_across_all_edge_cases() {
        let page = 16usize;
        let boot = test_boot(0x11, page as u32);
        let alt_boot = test_boot(0x22, page as u32);
        let pool = PagePool::new(1024);
        let meta = meta_only(&boot);

        // 1. Tie-breaking when two eligible entries share the exact same span,
        //    both when `preferred_chain_match` selects one of the tied entries
        //    AND when a longer ineligible sibling out-matches them in
        //    `preferred_chain_match` (forcing smallest deque index to win!).
        let shared = make_prompt(1, 32, 0, 0); // 2 blocks
        let mut ring = CachedRing::new();
        let mut idx = ResidentChainIndex::new();
        // deque[0]: slot 10, older last_used=10
        ring.push_back(make_entry_with_pool(
            &boot,
            Some(&pool),
            shared.clone(),
            10,
            1,
            10,
            StateArm::Speculative,
            true,
            true,
        ));
        // deque[1]: slot 20, newer last_used=99 (wins preferred_chain_match on tie)
        ring.push_back(make_entry_with_pool(
            &boot,
            Some(&pool),
            shared.clone(),
            20,
            2,
            99,
            StateArm::Speculative,
            true,
            true,
        ));
        // Query with 48 tokens starting with `shared`: `preferred` is deque[1] (slot 20).
        let q1 = make_prompt(1, 32, 77, 16);
        let c1 = Arc::new(BlockChain::new(page, meta.domain_digest(), &q1));
        let want1 = admitted_lookup_with_tokens_for(
            &boot,
            &ring,
            &meta,
            &q1,
            64,
            page,
            false,
            PrefixExact::Off,
            true,
            Some(c1.clone()),
        );
        let got1 = idx.admitted_lookup_with_tokens_for(
            &boot,
            &ring,
            &meta,
            &q1,
            64,
            page,
            false,
            PrefixExact::Off,
            true,
            Some(c1),
        );
        assert_eq!(got1, want1);
        assert_eq!(got1.index, Some(1));

        // Now add deque[2]: slot 30 sharing 3 blocks with q2 (80 tokens) but
        // diverging at token 60 (total span 64, so slot 30 matches 3 blocks > 2
        // blocks in `preferred_chain_match` yet fails `continues` at block 3!).
        let mut q2 = make_prompt(1, 32, 77, 48);
        let mut decoy = q2[..64].to_vec();
        decoy[60] ^= 1;
        ring.push_back(make_entry_with_pool(
            &boot,
            Some(&pool),
            decoy,
            30,
            3,
            500,
            StateArm::Speculative,
            true,
            true,
        ));
        let c2 = Arc::new(BlockChain::new(page, meta.domain_digest(), &q2));
        let want2 = admitted_lookup_with_tokens_for(
            &boot,
            &ring,
            &meta,
            &q2,
            64,
            page,
            false,
            PrefixExact::Off,
            true,
            Some(c2.clone()),
        );
        let got2 = idx.admitted_lookup_with_tokens_for(
            &boot,
            &ring,
            &meta,
            &q2,
            64,
            page,
            false,
            PrefixExact::Off,
            true,
            Some(c2),
        );
        assert_eq!(got2, want2);
        // `preferred` picked decoy (rejected), so smallest deque index (0) wins!
        assert_eq!(got2.index, Some(0));

        // 2. Unaligned `--exact-continue`, exact full-hit, `< page_tokens` unindexed
        //    entry, and `chain == None` unindexed entry across all `PrefixExact` modes.
        let unaligned_short = q2[..9].to_vec(); // < page (0 whole blocks -> unindexed)
        let unaligned_mid = q2[..40].to_vec(); // 2 blocks + 8 tail tokens
        let exact_full = q2.clone(); // 80 tokens == prompt_len
        let no_chain_span = q2[..48].to_vec();
        ring.push_back(make_entry_with_pool(
            &boot,
            Some(&pool),
            unaligned_short,
            40,
            4,
            40,
            StateArm::Speculative,
            true,
            true,
        ));
        ring.push_back(make_entry_with_pool(
            &boot,
            Some(&pool),
            unaligned_mid,
            41,
            5,
            41,
            StateArm::Speculative,
            true,
            true,
        ));
        ring.push_back(make_entry_with_pool(
            &boot,
            Some(&pool),
            exact_full,
            42,
            6,
            42,
            StateArm::Speculative,
            true,
            true,
        ));
        ring.push_back(make_entry_with_pool(
            &boot,
            Some(&pool),
            no_chain_span,
            43,
            7,
            43,
            StateArm::Speculative,
            true,
            false,
        ));
        for exact in [PrefixExact::Off, PrefixExact::Resume, PrefixExact::Continue] {
            for dense_reader in [false, true] {
                let c = Arc::new(BlockChain::new(page, meta.domain_digest(), &q2));
                let want = admitted_lookup_with_tokens_for(
                    &boot,
                    &ring,
                    &meta,
                    &q2,
                    64,
                    page,
                    dense_reader,
                    exact,
                    true,
                    Some(c.clone()),
                );
                let got = idx.admitted_lookup_with_tokens_for(
                    &boot,
                    &ring,
                    &meta,
                    &q2,
                    64,
                    page,
                    dense_reader,
                    exact,
                    true,
                    Some(c),
                );
                assert_eq!(got, want, "exact={exact:?} dense={dense_reader}");
            }
        }

        // 3. Cold miss (`"prefix"` vs `"identity"` when all spans >= prompt_len)
        //    and mixed-refusal misses (`poisoned`, `in_use`, `arm`, alt model meta).
        let cold_long = make_prompt(99, 64, 1, 16);
        let cold_short = make_prompt(99, 4, 1, 0);
        for probe in [&cold_long, &cold_short] {
            let c = Arc::new(BlockChain::new(page, meta.domain_digest(), probe));
            let want = admitted_lookup_with_tokens_for(
                &boot,
                &ring,
                &meta,
                probe,
                64,
                page,
                false,
                PrefixExact::Off,
                true,
                Some(c.clone()),
            );
            let got = idx.admitted_lookup_with_tokens_for(
                &boot,
                &ring,
                &meta,
                probe,
                64,
                page,
                false,
                PrefixExact::Off,
                true,
                Some(c),
            );
            assert_eq!(got, want);
        }

        // Poison an entry + add a dense-arm entry + add a non-uniform model meta entry.
        ring[0].poisoned = true;
        ring.push_back(make_entry_with_pool(
            &boot,
            Some(&pool),
            q2[..64].to_vec(),
            50,
            8,
            80,
            StateArm::Dense,
            true,
            true,
        ));
        ring.push_back(make_entry_with_pool(
            &alt_boot,
            Some(&pool),
            q2[..32].to_vec(),
            51,
            9,
            90,
            StateArm::Speculative,
            true,
            true,
        ));
        q2[0] ^= 999; // force miss against all entries -> mixed refusal ranking!
        let c_mix = Arc::new(BlockChain::new(page, meta.domain_digest(), &q2));
        let want_mix = admitted_lookup_with_tokens_for(
            &boot,
            &ring,
            &meta,
            &q2,
            64,
            page,
            true,
            PrefixExact::Off,
            true,
            Some(c_mix.clone()),
        );
        let got_mix = idx.admitted_lookup_with_tokens_for(
            &boot,
            &ring,
            &meta,
            &q2,
            64,
            page,
            true,
            PrefixExact::Off,
            true,
            Some(c_mix),
        );
        assert_eq!(got_mix, want_mix);

        // 4. Overflow bitset (`blocks > 1024`, e.g. 1030 blocks) + incremental
        //    `promote_hit_to_front`, `try_release_unpoisoned_reader`, `on_push_front`,
        //    and `std::mem::take` safety.
        let mut big_ring = CachedRing::new();
        let mut big_idx = ResidentChainIndex::new();
        let long_prefix = make_prompt(7, 1030 * page, 1, 0);
        let mut long_query = long_prefix.clone();
        long_query.extend_from_slice(&[1, 2, 3, 4]);
        for s in 0..8i64 {
            let p = make_prompt(10 + s as u32, 32, s as u32, 0);
            big_ring.push_back(make_entry_with_pool(
                &boot,
                Some(&pool),
                p,
                s + 1,
                (s + 1) as u64,
                (s + 1) as u64,
                StateArm::Speculative,
                true,
                true,
            ));
        }
        big_idx.ensure_synced(&big_ring, page);
        // Push overflow-blocks entry incrementally via `on_push_front`!
        let pre_ring_id = big_ring.ring_id();
        let pre_structural = big_ring.structural_epoch();
        big_ring.push_front(make_entry_with_pool(
            &boot,
            Some(&pool),
            long_prefix,
            (DENSE_SLOT_LIMIT as i64) + 1_807, // also tests sparse_pos (>= DENSE_SLOT_LIMIT)!
            100,
            100,
            StateArm::Speculative,
            true,
            true,
        ));
        assert_eq!(big_ring.ring_id(), pre_ring_id);
        big_idx.on_push_front(&big_ring, page, pre_structural);
        assert!(big_idx.is_synced(&big_ring, page));

        let c_long = Arc::new(BlockChain::new(page, meta.domain_digest(), &long_query));
        let got_long = big_idx.admitted_lookup_with_tokens_for(
            &boot,
            &big_ring,
            &meta,
            &long_query,
            64,
            page,
            false,
            PrefixExact::Off,
            true,
            Some(c_long.clone()),
        );
        assert_eq!(got_long.index, Some(0));

        // Promote from index > len/2 and from index == 0, then release reader in O(1).
        let back_idx = big_ring.len() - 1;
        let back_slot = big_ring[back_idx].slot;
        big_ring.promote_hit_to_front(back_idx, &mut big_idx, |e| e.claim_reader());
        assert!(big_idx.is_synced(&big_ring, page));
        assert_eq!(big_idx.slot_deque_index(back_slot), Some(0));
        assert_eq!(
            big_idx.slot_deque_index((DENSE_SLOT_LIMIT as i64) + 1_807),
            Some(1)
        );
        assert_eq!(
            big_ring.try_release_unpoisoned_reader(back_slot, &mut big_idx),
            Some(0)
        );
        assert!(big_idx.is_synced(&big_ring, page));
        assert!(!big_ring[0].in_use);

        // `std::mem::take` must allocate a brand-new `ring_id` so the index
        // automatically rebuilds instead of trusting stale state.
        let taken = std::mem::take(&mut big_ring);
        assert_ne!(big_ring.ring_id(), taken.ring_id());
        assert!(!big_idx.is_ring_synced(&big_ring));
        let empty_res = big_idx.admitted_lookup_with_tokens_for(
            &boot,
            &big_ring,
            &meta,
            &long_query,
            64,
            page,
            false,
            PrefixExact::Off,
            true,
            Some(c_long),
        );
        assert_eq!(empty_res.index, None);
        assert_eq!(empty_res.reason, "identity");
    }

    #[test]
    fn resident_chain_index_2000_op_randomized_differential_fuzz() {
        let page = 16usize;
        let boot = test_boot(0x11, page as u32);
        let alt_boot = test_boot(0x22, page as u32);
        let pool = PagePool::new(4096);
        let meta = meta_only(&boot);

        // Pre-build a pool of 24 conversations sharing 3 system prompts and 4
        // turn depths (including unaligned lengths).
        let mut prompts: Vec<Vec<u32>> = Vec::new();
        for sys in 0..3u32 {
            for conv in 0..8u32 {
                for extra in [0usize, 16, 24, 48] {
                    prompts.push(make_prompt(sys + 1, 32, conv + 1, extra));
                }
            }
        }
        // Plus one tiny < page prompt.
        prompts.push(vec![42u32; 7]);

        let mut ring = CachedRing::new();
        let mut idx = ResidentChainIndex::new();
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_rand = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut next_slot = 1i64;
        let mut next_seq = 1u64;

        for step in 0..2_000usize {
            let op = next_rand() % 100;
            if op < 22 && ring.len() < 48 {
                // Insert new entry at front (sometimes incrementally via `on_push_front`,
                // sometimes via untracked `DerefMut`).
                let p = prompts[(next_rand() as usize) % prompts.len()].clone();
                let arm = if next_rand() % 5 == 0 {
                    StateArm::Dense
                } else {
                    StateArm::Speculative
                };
                let use_alt = next_rand() % 25 == 0;
                let with_chain = next_rand() % 20 != 0;
                let in_chain = next_rand() % 10 != 0;
                let pooled = next_rand() % 8 != 0;
                let slot = if next_rand() % 30 == 0 {
                    9000 + next_slot // exercise sparse_pos!
                } else {
                    next_slot
                };
                next_slot += 1;
                next_seq += 1;
                let b = if use_alt { &alt_boot } else { &boot };
                let entry = make_entry_with_pool(
                    b,
                    pooled.then_some(&pool),
                    p,
                    slot,
                    next_seq,
                    next_seq,
                    arm,
                    in_chain,
                    with_chain,
                );
                let try_inc = next_rand() % 2 == 0 && idx.is_synced(&ring, page);
                let pre_structural = ring.structural_epoch();
                ring.push_front(entry);
                if try_inc {
                    idx.on_push_front(&ring, page, pre_structural);
                }
            } else if op < 35 && !ring.is_empty() {
                // Promote random index to front incrementally.
                let pos = (next_rand() as usize) % ring.len();
                next_seq += 1;
                let seq = next_seq;
                ring.promote_hit_to_front(pos, &mut idx, |e| {
                    e.claim_reader();
                    e.last_used = seq;
                });
            } else if op < 45 && !ring.is_empty() {
                // Release reader in O(1) or fallback.
                let pos = (next_rand() as usize) % ring.len();
                let slot = ring[pos].slot;
                if ring[pos].in_use && ring.try_release_unpoisoned_reader(slot, &mut idx).is_none()
                {
                    let _ = crate::serve::cache::unpin_prefix(&mut ring, slot);
                }
            } else if op < 52 && !ring.is_empty() {
                // Untracked removal or poison via `DerefMut` (must auto-resync).
                let pos = (next_rand() as usize) % ring.len();
                if next_rand() % 2 == 0 {
                    ring.remove(pos);
                } else {
                    ring[pos].poisoned = !ring[pos].poisoned;
                }
            } else if op < 55 {
                // `mem::take` and restore or replace.
                let old = std::mem::take(&mut ring);
                if next_rand() % 2 == 0 {
                    ring = old;
                } else {
                    for e in old.into_iter().take(12) {
                        ring.push_back(e);
                    }
                }
            } else if op < 80 {
                // Differential `admitted_lookup_with_tokens_for` check!
                let mut q = prompts[(next_rand() as usize) % prompts.len()].clone();
                if next_rand() % 3 == 0 {
                    q.extend_from_slice(&[7, 8, 9, 10, 11]);
                } else if next_rand() % 4 == 0 && !q.is_empty() {
                    q[0] ^= 0x5555;
                }
                let exact = match next_rand() % 3 {
                    0 => PrefixExact::Off,
                    1 => PrefixExact::Resume,
                    _ => PrefixExact::Continue,
                };
                let dense_reader = next_rand() % 3 == 0;
                let c = Arc::new(BlockChain::new(page, meta.domain_digest(), &q));
                let want = admitted_lookup_with_tokens_for(
                    &boot,
                    &ring,
                    &meta,
                    &q,
                    64,
                    page,
                    dense_reader,
                    exact,
                    true,
                    Some(c.clone()),
                );
                let got = idx.admitted_lookup_with_tokens_for(
                    &boot,
                    &ring,
                    &meta,
                    &q,
                    64,
                    page,
                    dense_reader,
                    exact,
                    true,
                    Some(c),
                );
                assert_eq!(
                    got, want,
                    "lookup mismatch at step={step} exact={exact:?} dense={dense_reader}"
                );
            } else {
                // Differential `find_redundant_store_index` and `find_chain_parent_slot` check!
                let q = prompts[(next_rand() as usize) % prompts.len()].clone();
                let key = boot.key(q.clone(), test_render());
                let arm = if next_rand() % 2 == 0 {
                    StateArm::Speculative
                } else {
                    StateArm::Dense
                };
                let sc = BlockChain::new(page, key.domain_digest(), &q);

                let want_red = ring.iter().position(|entry| {
                    !entry.poisoned
                        && entry.key.span() == q.len()
                        && (entry.arm == arm || arm == StateArm::Dense)
                        && same_session_lineage_with_chain(entry, &key, &q, Some(&sc))
                });
                let got_red = idx.find_redundant_store_index(&ring, page, &key, &q, arm, Some(&sc));
                assert_eq!(got_red, want_red, "redundant mismatch at step={step}");

                let want_parent = chain_parent_slot_with_chain(&ring, &key, &q, arm, Some(&sc));
                let got_parent = idx.find_chain_parent_slot(&ring, page, &key, &q, arm, Some(&sc));
                assert_eq!(got_parent, want_parent, "parent mismatch at step={step}");
            }
        }
    }

    #[test]
    #[ignore = "microbenchmark: run with --release -- --ignored --nocapture"]
    fn bench_dsv41_session_cache_o1_chain_index_ab() {
        // Real DSV4.1-Flash C512 `--snapshot-overflow` scale:
        // page_tokens = 128, 3,328 resident checkpoints (512 conversations × 6 turns
        // + 256 overflow rows), all sharing a 16,384-token (128-block) system/tool
        // prompt prefix plus per-conversation multi-turn suffixes.
        let page = 128usize;
        let boot = test_boot(0x11, page as u32);
        let pool = PagePool::new(16_384);
        let meta = meta_only(&boot);
        let sys_len = 16_384usize; // 128 blocks

        let mut ring = CachedRing::new();
        let mut seq = 0u64;
        let mut slot = 1i64;
        // Shared system head (slot 1, 16,384 tokens).
        let sys_head = make_prompt(1, sys_len, 0, 0);
        seq += 1;
        ring.push_back(make_entry_with_pool(
            &boot,
            Some(&pool),
            sys_head.clone(),
            slot,
            seq,
            seq,
            StateArm::Speculative,
            true,
            true,
        ));
        slot += 1;

        // 554 conversations × 6 turn checkpoints = 3,324 + 3 extra = 3,328 resident entries.
        let mut conv_prompts: Vec<Vec<u32>> = Vec::with_capacity(64);
        for conv in 1..=555u32 {
            let max_turns = if conv == 555 { 3 } else { 6 };
            for turn in 1..=max_turns {
                let extra = turn * 1024; // 1K..6K per turn (17K..22K total)
                let p = make_prompt(1, sys_len, conv, extra);
                if conv <= 64 && turn == 5 {
                    conv_prompts.push(p.clone());
                }
                seq += 1;
                ring.push_back(make_entry_with_pool(
                    &boot,
                    Some(&pool),
                    p,
                    slot,
                    seq,
                    seq,
                    StateArm::Speculative,
                    true,
                    true,
                ));
                slot += 1;
            }
        }
        assert_eq!(ring.len(), 3_328);

        let mut idx = ResidentChainIndex::new();
        idx.ensure_synced(&ring, page);

        // Precompute realistic live queries & chains (matching PR #2128's PromptTokenCache).
        let turn5_queries: Vec<(Vec<u32>, Arc<BlockChain>)> = conv_prompts
            .iter()
            .map(|base| {
                let mut q = base.clone();
                q.extend_from_slice(&[9001u32; 512]);
                let c = Arc::new(BlockChain::new(page, meta.domain_digest(), &q));
                (q, c)
            })
            .collect();
        let shared_sys_q = make_prompt(1, sys_len, 99_999, 512);
        let shared_sys_c = Arc::new(BlockChain::new(page, meta.domain_digest(), &shared_sys_q));
        let cold_miss_q = make_prompt(777, sys_len, 1, 512);
        let cold_miss_c = Arc::new(BlockChain::new(page, meta.domain_digest(), &cold_miss_q));

        // Verify bit-exact parity before timing.
        for (q, c) in &turn5_queries {
            let want = admitted_lookup_with_tokens_for(
                &boot,
                &ring,
                &meta,
                q,
                256,
                page,
                false,
                PrefixExact::Off,
                true,
                Some(c.clone()),
            );
            let got = idx.admitted_lookup_with_tokens_for(
                &boot,
                &ring,
                &meta,
                q,
                256,
                page,
                false,
                PrefixExact::Off,
                true,
                Some(c.clone()),
            );
            assert_eq!(got, want);
            assert!(got.index.is_some());
        }
        assert_eq!(
            idx.admitted_lookup_with_tokens_for(
                &boot,
                &ring,
                &meta,
                &shared_sys_q,
                256,
                page,
                false,
                PrefixExact::Off,
                true,
                Some(shared_sys_c.clone()),
            ),
            admitted_lookup_with_tokens_for(
                &boot,
                &ring,
                &meta,
                &shared_sys_q,
                256,
                page,
                false,
                PrefixExact::Off,
                true,
                Some(shared_sys_c.clone()),
            )
        );
        assert_eq!(
            idx.admitted_lookup_with_tokens_for(
                &boot,
                &ring,
                &meta,
                &cold_miss_q,
                256,
                page,
                false,
                PrefixExact::Off,
                true,
                Some(cold_miss_c.clone()),
            ),
            admitted_lookup_with_tokens_for(
                &boot,
                &ring,
                &meta,
                &cold_miss_q,
                256,
                page,
                false,
                PrefixExact::Off,
                true,
                Some(cold_miss_c.clone()),
            )
        );

        fn run_ab<B, D>(label: &str, iters: usize, mut baseline: B, mut indexed: D)
        where
            B: FnMut(usize) -> usize,
            D: FnMut(usize) -> usize,
        {
            const ROUNDS: usize = 5;
            for w in 0..32 {
                black_box(baseline(w));
                black_box(indexed(w));
            }
            let mut b_us = Vec::with_capacity(ROUNDS);
            let mut i_us = Vec::with_capacity(ROUNDS);
            for _ in 0..ROUNDS {
                let t0 = Instant::now();
                let mut acc = 0usize;
                for k in 0..iters {
                    acc = acc.wrapping_add(baseline(k));
                }
                black_box(acc);
                b_us.push(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let t1 = Instant::now();
                let mut acc = 0usize;
                for k in 0..iters {
                    acc = acc.wrapping_add(indexed(k));
                }
                black_box(acc);
                i_us.push(t1.elapsed().as_secs_f64() * 1e6 / iters as f64);
            }
            b_us.sort_by(|a, b| a.total_cmp(b));
            i_us.sort_by(|a, b| a.total_cmp(b));
            let bm = b_us[ROUNDS / 2];
            let im = i_us[ROUNDS / 2];
            eprintln!(
                "[dsv41_chain_index_ab] {label}: linear={bm:.2}us/op indexed={im:.2}us/op speedup={:.2}x",
                bm / im.max(1e-9)
            );
        }

        // 1. Deep multi-turn hit (Turn 5, 22K tokens) at 3,328 resident entries.
        run_ab(
            "c512_overflow_3328_turn5_hit",
            1024,
            |k| {
                let (q, c) = &turn5_queries[k & 63];
                admitted_lookup_with_tokens_for(
                    &boot,
                    &ring,
                    &meta,
                    q,
                    256,
                    page,
                    false,
                    PrefixExact::Off,
                    true,
                    Some(c.clone()),
                )
                .index
                .unwrap_or(0)
            },
            |k| {
                let (q, c) = &turn5_queries[k & 63];
                idx.admitted_lookup_with_tokens_for(
                    &boot,
                    &ring,
                    &meta,
                    q,
                    256,
                    page,
                    false,
                    PrefixExact::Off,
                    true,
                    Some(c.clone()),
                )
                .index
                .unwrap_or(0)
            },
        );

        // 2. Turn-0 shared-system hit (16K shared preamble) at 3,328 resident entries.
        run_ab(
            "c512_overflow_3328_shared_sys_hit",
            1024,
            |_| {
                admitted_lookup_with_tokens_for(
                    &boot,
                    &ring,
                    &meta,
                    &shared_sys_q,
                    256,
                    page,
                    false,
                    PrefixExact::Off,
                    true,
                    Some(shared_sys_c.clone()),
                )
                .index
                .unwrap_or(0)
            },
            |_| {
                idx.admitted_lookup_with_tokens_for(
                    &boot,
                    &ring,
                    &meta,
                    &shared_sys_q,
                    256,
                    page,
                    false,
                    PrefixExact::Off,
                    true,
                    Some(shared_sys_c.clone()),
                )
                .index
                .unwrap_or(0)
            },
        );

        // 3. Turn-0 cold miss (distinct system prompt) at 3,328 resident entries.
        run_ab(
            "c512_overflow_3328_cold_miss",
            1024,
            |_| {
                admitted_lookup_with_tokens_for(
                    &boot,
                    &ring,
                    &meta,
                    &cold_miss_q,
                    256,
                    page,
                    false,
                    PrefixExact::Off,
                    true,
                    Some(cold_miss_c.clone()),
                )
                .reason
                .len()
            },
            |_| {
                idx.admitted_lookup_with_tokens_for(
                    &boot,
                    &ring,
                    &meta,
                    &cold_miss_q,
                    256,
                    page,
                    false,
                    PrefixExact::Off,
                    true,
                    Some(cold_miss_c.clone()),
                )
                .reason
                .len()
            },
        );

        // 4. Store pre-checks: redundant check + parent lookup + lease_offset lookup.
        let store_keys: Vec<(PackageIdentity, Vec<u32>, Arc<BlockChain>)> = conv_prompts
            .iter()
            .map(|base| {
                let mut t = base.clone();
                t.extend_from_slice(&[7777u32; 1024]);
                let key = boot.key(t.clone(), test_render());
                let c = Arc::new(BlockChain::new(page, key.domain_digest(), &t));
                (key, t, c)
            })
            .collect();
        run_ab(
            "c512_overflow_3328_store_precheck",
            1024,
            |k| {
                let (key, toks, c) = &store_keys[k & 63];
                let red = ring.iter().position(|e| {
                    !e.poisoned
                        && e.key.span() == toks.len()
                        && e.arm == StateArm::Speculative
                        && same_session_lineage_with_chain(e, key, toks, Some(c))
                });
                let parent =
                    chain_parent_slot_with_chain(&ring, key, toks, StateArm::Speculative, Some(c));
                let lp = parent
                    .and_then(|s| ring.iter().find(|e| e.slot == s))
                    .map_or(0, |e| e.stored_pages);
                red.unwrap_or(0) + lp
            },
            |k| {
                let (key, toks, c) = &store_keys[k & 63];
                let red = idx.find_redundant_store_index(
                    &ring,
                    page,
                    key,
                    toks,
                    StateArm::Speculative,
                    Some(c),
                );
                let parent = idx.find_chain_parent_slot(
                    &ring,
                    page,
                    key,
                    toks,
                    StateArm::Speculative,
                    Some(c),
                );
                let lp = parent
                    .and_then(|s| idx.slot_deque_index(s).map(|i| ring[i].stored_pages))
                    .unwrap_or(0);
                red.unwrap_or(0) + lp
            },
        );

        // 5. Shared-system hit lifecycle: lookup + promote_hit_to_front(0) + unpin_prefix.
        let mut ring_base = CachedRing::new();
        let mut ring_opt = CachedRing::new();
        let mut idx_opt = ResidentChainIndex::new();
        for s in 1..=3_328i64 {
            let p = if s == 1 {
                sys_head.clone()
            } else {
                make_prompt(1, sys_len, s as u32, ((s as usize % 6) + 1) * 1024)
            };
            ring_base.push_back(make_entry_with_pool(
                &boot,
                Some(&pool),
                p.clone(),
                s,
                s as u64,
                s as u64,
                StateArm::Speculative,
                true,
                true,
            ));
            ring_opt.push_back(make_entry_with_pool(
                &boot,
                Some(&pool),
                p,
                s,
                s as u64,
                s as u64,
                StateArm::Speculative,
                true,
                true,
            ));
        }
        idx_opt.ensure_synced(&ring_opt, page);
        run_ab(
            "c512_overflow_3328_shared_hit_promote_unpin",
            1024,
            |k| {
                let hit = admitted_lookup_with_tokens_for(
                    &boot,
                    &ring_base,
                    &meta,
                    &shared_sys_q,
                    256,
                    page,
                    false,
                    PrefixExact::Off,
                    true,
                    Some(shared_sys_c.clone()),
                )
                .index
                .unwrap();
                let mut e = ring_base.remove(hit).unwrap();
                e.claim_reader();
                e.last_used = k as u64 + 10_000;
                let s = e.slot;
                ring_base.push_front(e);
                let _ = crate::serve::cache::unpin_prefix(&mut ring_base, s);
                s as usize
            },
            |k| {
                let hit = idx_opt
                    .admitted_lookup_with_tokens_for(
                        &boot,
                        &ring_opt,
                        &meta,
                        &shared_sys_q,
                        256,
                        page,
                        false,
                        PrefixExact::Off,
                        true,
                        Some(shared_sys_c.clone()),
                    )
                    .index
                    .unwrap();
                let s = ring_opt.promote_hit_to_front(hit, &mut idx_opt, |e| {
                    e.claim_reader();
                    e.last_used = k as u64 + 10_000;
                    e.slot
                });
                let _ = ring_opt
                    .try_release_unpoisoned_reader(s, &mut idx_opt)
                    .unwrap();
                s as usize
            },
        );
    }

    #[test]
    fn rekey_slot_in_place_and_children_preserve_sync_across_dense_c2048_and_sparse_slots() {
        let page = 16usize;
        let boot = test_boot(0x11, page as u32);
        let pool = PagePool::new(4096);
        let shared: Vec<u32> = (10..26).collect();
        let mut ring = CachedRing::new();
        // Three entries sharing the same endpoint digest exercise `EndpointBucket::Many`,
        // one distinct entry exercises `EndpointBucket::One`, and one short entry exercises
        // `unindexed_slots`.
        for (slot, seq) in [(1i64, 1u64), (2, 2), (3, 3)] {
            ring.push_back(make_entry_with_pool(
                &boot,
                Some(&pool),
                shared.clone(),
                slot,
                seq,
                seq,
                StateArm::Speculative,
                true,
                true,
            ));
        }
        let distinct: Vec<u32> = (100..132).collect();
        let mut parent_entry = make_entry_with_pool(
            &boot,
            Some(&pool),
            distinct.clone(),
            4,
            4,
            4,
            StateArm::Speculative,
            true,
            true,
        );
        parent_entry.link = Some(crate::serve::cache::ChainLink {
            parent: None,
            reply: false,
            stored_alloc: 4,
            stored_turns: 1,
            had_child: true,
            shared_or_forked: false,
            reused: false,
        });
        ring.push_back(parent_entry);
        let mut child_entry = make_entry_with_pool(
            &boot,
            Some(&pool),
            (100..148).collect(),
            5,
            5,
            5,
            StateArm::Speculative,
            true,
            true,
        );
        child_entry.link = Some(crate::serve::cache::ChainLink {
            parent: Some(4),
            reply: false,
            stored_alloc: 5,
            stored_turns: 2,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        });
        ring.push_back(child_entry);
        let short_unindexed = make_entry_with_pool(
            &boot,
            Some(&pool),
            vec![7, 8, 9],
            6,
            6,
            6,
            StateArm::Speculative,
            true,
            true,
        );
        ring.push_back(short_unindexed);

        let mut idx = ResidentChainIndex::new();
        idx.ensure_synced(&ring, page);
        assert!(idx.is_synced(&ring, page));
        assert!(idx.sparse_pos.is_empty());

        // 1. Rekey into C1024 (`10_768`) and C2048 (`21_008`) dense slots: stays synced & dense!
        assert!(ring.rekey_slot_in_place(1, 2, 10_768, &mut idx));
        assert!(idx.is_synced(&ring, page));
        assert!(idx.sparse_pos.is_empty());
        assert_eq!(idx.try_find_slot_deque_index(&ring, 2), Some(None));
        assert_eq!(idx.try_find_slot_deque_index(&ring, 10_768), Some(Some(1)));

        assert!(ring.rekey_slot_in_place(5, 6, 21_008, &mut idx));
        assert!(idx.is_synced(&ring, page));
        assert!(idx.sparse_pos.is_empty());
        assert_eq!(idx.try_find_slot_deque_index(&ring, 6), Some(None));
        assert_eq!(idx.try_find_slot_deque_index(&ring, 21_008), Some(Some(5)));

        // 2. Rekey a parent + rewrite its child's `link.parent` into a sparse slot (`>= 32_768`):
        let sparse_slot = (DENSE_SLOT_LIMIT as i64) + 512;
        ring.rekey_slot_and_children_in_place(4, sparse_slot, &mut idx);
        assert!(idx.is_synced(&ring, page));
        assert_eq!(idx.try_find_slot_deque_index(&ring, 4), Some(None));
        assert_eq!(
            idx.try_find_slot_deque_index(&ring, sparse_slot),
            Some(Some(3))
        );
        assert_eq!(ring[4].parent_slot(), Some(sparse_slot));

        // 3. Lookups after incremental rekeys match a freshly rebuilt index bit-for-bit.
        let meta = ring[0].key.clone();
        let mut q_distinct = distinct;
        q_distinct.push(999);
        let c_distinct = Arc::new(BlockChain::new(page, meta.domain_digest(), &q_distinct));
        let mut fresh = ResidentChainIndex::new();
        fresh.ensure_synced(&ring, page);
        let got_inc = idx.admitted_lookup_with_tokens_for(
            &boot,
            &ring,
            &meta,
            &q_distinct,
            64,
            page,
            false,
            PrefixExact::Off,
            true,
            Some(c_distinct.clone()),
        );
        let got_fresh = fresh.admitted_lookup_with_tokens_for(
            &boot,
            &ring,
            &meta,
            &q_distinct,
            64,
            page,
            false,
            PrefixExact::Off,
            true,
            Some(c_distinct),
        );
        assert_eq!(got_inc, got_fresh);
        assert_eq!(got_inc.index, Some(3));

        // 4. Colliding onto an already-occupied target slot fails closed by invalidating.
        assert!(ring.rekey_slot_in_place(0, 1, 3, &mut idx));
        assert!(!idx.is_synced(&ring, page));
        assert_eq!(idx.try_find_slot_deque_index(&ring, 3), None);
    }

    #[test]
    fn resident_chain_index_on_push_front_enforces_exact_structural_epoch_delta() {
        let page = 64usize;
        let boot = test_boot(0x33, page as u32);
        let pool = PagePool::new(1024);
        let mut ring = CachedRing::new();
        ring.push_back(make_entry_with_pool(
            &boot,
            Some(&pool),
            (0..64u32).collect(),
            1,
            1,
            1,
            StateArm::Speculative,
            true,
            true,
        ));
        let mut idx = ResidentChainIndex::new();
        idx.ensure_synced(&ring, page);

        // 1. Single structural push_front + metadata-only `mutate_metadata_at(0, ...)`
        //    bumps `epoch` by 2 and `structural_epoch` by exactly 1: `on_push_front`
        //    succeeds and keeps the index synced.
        let pre_structural = ring.structural_epoch();
        ring.push_front(make_entry_with_pool(
            &boot,
            Some(&pool),
            (100..164u32).collect(),
            2,
            2,
            2,
            StateArm::Speculative,
            true,
            true,
        ));
        ring.mutate_metadata_at(0, &mut idx, |entry| {
            entry.snapshot_pages = 10..12;
        });
        assert_eq!(ring.structural_epoch(), pre_structural.wrapping_add(1));
        idx.on_push_front(&ring, page, pre_structural);
        assert!(
            idx.is_synced(&ring, page),
            "single push_front + metadata stamp must keep ResidentChainIndex synced"
        );
        assert_eq!(idx.try_find_slot_deque_index(&ring, 2), Some(Some(0)));
        assert_eq!(idx.try_find_slot_deque_index(&ring, 1), Some(Some(1)));

        // 2. An extra `DerefMut` structural bump inside the store window yields
        //    `structural_epoch == pre + 2`, so `on_push_front` must fail closed.
        let pre_structural_2 = ring.structural_epoch();
        let _ = ring.front_mut();
        ring.push_front(make_entry_with_pool(
            &boot,
            Some(&pool),
            (200..264u32).collect(),
            3,
            3,
            3,
            StateArm::Speculative,
            true,
            true,
        ));
        assert_eq!(ring.structural_epoch(), pre_structural_2.wrapping_add(2));
        idx.on_push_front(&ring, page, pre_structural_2);
        assert!(
            !idx.is_synced(&ring, page),
            "on_push_front must fail closed when structural_epoch != pre_structural_epoch + 1"
        );
    }

    #[test]
    fn non_structural_metadata_helpers_preserve_structural_epoch_and_poisoned_fallback() {
        let page = 64usize;
        let boot = test_boot(0x33, page as u32);
        let pool = PagePool::new(512);
        let mut ring = CachedRing::new();
        for slot in 1..=64i64 {
            let start = (slot as u32) * 100;
            ring.push_front(make_entry_with_pool(
                &boot,
                Some(&pool),
                (start..start + 64).collect(),
                slot,
                slot as u64,
                slot as u64,
                StateArm::Speculative,
                true,
                true,
            ));
        }
        let mut idx = ResidentChainIndex::new();
        idx.ensure_synced(&ring, page);
        let structural0 = ring.structural_epoch();

        // 1. `mutate_metadata_by_slot_ret` + `mutate_metadata_for_slot_matches`
        //    + `try_release_unpoisoned_reader` keep `structural_epoch` constant
        //    and `ResidentChainIndex` synced in O(1).
        let got = ring.mutate_metadata_by_slot_ret(17, &mut idx, |entry| {
            entry.claim_reader();
            entry.row_reuse_inflight = true;
            entry.snapshot_pages = 4..6;
            entry.pages.len()
        });
        assert_eq!(got, Some(1));
        assert_eq!(ring.structural_epoch(), structural0);
        assert!(idx.is_synced(&ring, page));

        let mut cleared = false;
        ring.mutate_metadata_for_slot_matches(17, &mut idx, |entry| {
            if entry.row_reuse_inflight {
                cleared = true;
            }
            entry.row_reuse_inflight = false;
        });
        assert!(cleared);
        assert_eq!(ring.structural_epoch(), structural0);
        assert!(idx.is_synced(&ring, page));

        assert_eq!(ring.try_release_unpoisoned_reader(17, &mut idx), Some(0));
        assert_eq!(ring.structural_epoch(), structural0);
        assert!(idx.is_synced(&ring, page));
        let pos17 = idx.try_find_slot_deque_index(&ring, 17).unwrap().unwrap();
        assert!(!ring[pos17].in_use);

        // 2. When ANY entry in the ring is poisoned, `try_release_unpoisoned_reader`
        //    must fail closed (`None`) even for an unpoisoned sibling/child slot
        //    so `retire_poisoned` can retire newly-unblocked poisoned ancestors.
        let pos5 = idx.try_find_slot_deque_index(&ring, 5).unwrap().unwrap();
        ring[pos5].poisoned = true;
        idx.ensure_synced(&ring, page);
        assert_eq!(ring.try_release_unpoisoned_reader(17, &mut idx), None);
    }

    #[test]
    fn digest_epoch_tracks_pages_order_and_eligibility_but_not_clock_metadata() {
        let page = 64usize;
        let boot = test_boot(0x37, page as u32);
        let pool = PagePool::new(512);
        let mut ring = CachedRing::new();
        for slot in 1..=4i64 {
            let start = (slot as u32) * 100;
            ring.push_back(make_entry_with_pool(
                &boot,
                Some(&pool),
                (start..start + 64).collect(),
                slot,
                slot as u64,
                slot as u64,
                StateArm::Speculative,
                true,
                true,
            ));
        }
        let mut idx = ResidentChainIndex::new();
        idx.ensure_synced(&ring, page);

        // Clocks, reader pins, writer stamps, and snapshot aliases are ignored
        // by the digest cache, so metadata-only helpers keep `digest_epoch`.
        let digest0 = ring.digest_epoch();
        ring.mutate_metadata_at(0, &mut idx, |entry| {
            entry.claim_reader();
            entry.last_used = entry.last_used.saturating_add(9);
            entry.last_active_ms = 42;
            entry.snapshot_pages = 4..6;
        });
        assert_eq!(ring.digest_epoch(), digest0);
        ring.mutate_metadata_by_slot(2, &mut idx, |entry| {
            entry.release_reader();
        });
        assert_eq!(ring.digest_epoch(), digest0);

        // Eligibility changes must invalidate the digest cache.
        ring.mutate_metadata_at(0, &mut idx, |entry| {
            entry.row_reuse_inflight = true;
        });
        let digest1 = digest0.wrapping_add(1);
        assert_eq!(ring.digest_epoch(), digest1);
        ring.mutate_metadata_at(0, &mut idx, |entry| {
            entry.row_reuse_inflight = false;
        });
        assert_eq!(ring.digest_epoch(), digest1.wrapping_add(1));

        // In-place VMM page-ID swaps must invalidate the digest cache even
        // though they do not bump `structural_epoch`.
        let digest2 = ring.digest_epoch();
        let structural_before_swap = ring.structural_epoch();
        ring.mutate_metadata_at(0, &mut idx, |entry| {
            entry.page_base = entry.page_base.saturating_add(1);
            if let Some(first) = entry.pages.first_mut() {
                *first += 1;
            }
        });
        assert_eq!(ring.structural_epoch(), structural_before_swap);
        assert_eq!(ring.digest_epoch(), digest2.wrapping_add(1));

        // Reordering an eligible entry changes the digest cache's parallel
        // order: promotion to front must bump `digest_epoch` even when the
        // closure touches only a clock.
        let digest3 = ring.digest_epoch();
        ring.promote_hit_to_front(2, &mut idx, |entry| {
            entry.last_used = entry.last_used.saturating_add(1);
        });
        assert_eq!(ring.digest_epoch(), digest3.wrapping_add(1));
        let digest4 = ring.digest_epoch();
        ring.promote_hit_to_front(0, &mut idx, |entry| {
            entry.last_used = entry.last_used.saturating_add(1);
        });
        assert_eq!(ring.digest_epoch(), digest4);

        // Structural mutation through `DerefMut` also advances `digest_epoch`.
        let digest5 = ring.digest_epoch();
        ring.pop_back();
        assert_eq!(ring.digest_epoch(), digest5.wrapping_add(1));

        // StateArm changes and explicit interior page-swap bumps must also advance `digest_epoch`.
        let digest6 = ring.digest_epoch();
        ring.mutate_metadata_at(0, &mut idx, |entry| {
            entry.arm = StateArm::Dense;
        });
        assert_eq!(ring.digest_epoch(), digest6.wrapping_add(1));
        let digest7 = ring.digest_epoch();
        ring.bump_digest_epoch();
        assert_eq!(ring.digest_epoch(), digest7.wrapping_add(1));
    }

    #[test]
    fn metadata_only_ring_mutation_keeps_versioned_digest_refresh_skipped() {
        let page_tokens = 16usize;
        let boot = test_boot(0x38, page_tokens as u32);
        let pool = PagePool::new(256);
        let mut ring = CachedRing::new();
        ring.push_back(make_entry_with_pool(
            &boot,
            Some(&pool),
            (10..42u32).collect(),
            5,
            1,
            1,
            StateArm::Speculative,
            true,
            true,
        ));
        let ring_key = |ring: &CachedRing| (ring.ring_id(), ring.digest_epoch());
        let mut cache = crate::dual_mode::digest_cache::DualModeDigestCache::default();
        assert!(cache.refresh_entries_versioned(&ring, ring_key(&ring), page_tokens));
        let rebuilds = cache.cached_rebuilds();

        let mut idx = ResidentChainIndex::new();
        idx.ensure_synced(&ring, page_tokens);
        ring.mutate_metadata_at(0, &mut idx, |entry| {
            entry.claim_reader();
            entry.last_used = entry.last_used.saturating_add(3);
            entry.last_active_ms = 99;
        });
        assert!(!cache.refresh_entries_versioned(&ring, ring_key(&ring), page_tokens));
        assert_eq!(cache.cached_rebuilds(), rebuilds);

        // A VMM page swap changes the digest-visible page IDs and must refresh.
        ring.mutate_metadata_at(0, &mut idx, |entry| {
            entry.page_base = entry.page_base.saturating_add(1);
            if let Some(page) = entry.pages.first_mut() {
                *page += 1;
            }
        });
        assert!(cache.refresh_entries_versioned(&ring, ring_key(&ring), page_tokens));
        assert!(cache.cached_rebuilds() > rebuilds);
    }

    #[test]
    #[ignore = "CPU release microbenchmark: run with --release -- --ignored --nocapture"]
    fn bench_cached_ring_non_structural_metadata_vs_deref_mut_thrash() {
        let page = 64usize;
        let boot = test_boot(0x33, page as u32);
        for ring_len in [3_328usize, 10_768usize] {
            let pool = PagePool::new(ring_len * 2 + 64);
            let mut ring_legacy = CachedRing::new();
            let mut ring_fast = CachedRing::new();
            for i in 0..ring_len {
                let slot = (i as i64) + 1;
                let start = (i as u32) * 64 + 1000;
                ring_legacy.push_front(make_entry_with_pool(
                    &boot,
                    Some(&pool),
                    (start..start + 64).collect(),
                    slot,
                    slot as u64,
                    slot as u64,
                    StateArm::Speculative,
                    true,
                    true,
                ));
                ring_fast.push_front(make_entry_with_pool(
                    &boot,
                    Some(&pool),
                    (start..start + 64).collect(),
                    slot,
                    slot as u64,
                    slot as u64,
                    StateArm::Speculative,
                    true,
                    true,
                ));
            }
            let mut idx_legacy = ResidentChainIndex::new();
            let mut idx_fast = ResidentChainIndex::new();
            idx_legacy.ensure_synced(&ring_legacy, page);
            idx_fast.ensure_synced(&ring_fast, page);

            let ops = 128usize;
            let slots: Vec<i64> = (0..ops)
                .map(|k| (((k * 97 + 13) % ring_len) + 1) as i64)
                .collect();

            // Legacy: DerefMut claim_reader + DerefMut release_reader + ensure_synced
            // (reproduces `publication.rs` + `prefix_finish_hit` structural_epoch thrashing).
            let t0 = std::time::Instant::now();
            let mut legacy_sum = 0usize;
            for &s in &slots {
                if let Some(e) = ring_legacy.iter_mut().find(|e| e.slot == s) {
                    e.claim_reader();
                    legacy_sum += e.pages.len();
                }
                idx_legacy.ensure_synced(&ring_legacy, page);
                for e in ring_legacy.iter_mut() {
                    if e.slot == s {
                        e.release_reader();
                    }
                }
                idx_legacy.ensure_synced(&ring_legacy, page);
            }
            let legacy_us = t0.elapsed().as_secs_f64() * 1e6 / ops as f64;

            // Fast: non-structural `mutate_metadata_by_slot_ret` + `try_release_unpoisoned_reader`.
            let structural_before = ring_fast.structural_epoch();
            let t1 = std::time::Instant::now();
            let mut fast_sum = 0usize;
            for &s in &slots {
                if let Some(pages) = ring_fast.mutate_metadata_by_slot_ret(s, &mut idx_fast, |e| {
                    e.claim_reader();
                    e.pages.len()
                }) {
                    fast_sum += pages;
                }
                idx_fast.ensure_synced(&ring_fast, page);
                assert_eq!(
                    ring_fast.try_release_unpoisoned_reader(s, &mut idx_fast),
                    Some(0)
                );
                idx_fast.ensure_synced(&ring_fast, page);
            }
            let fast_us = t1.elapsed().as_secs_f64() * 1e6 / ops as f64;
            assert_eq!(legacy_sum, fast_sum);
            assert_eq!(ring_fast.structural_epoch(), structural_before);
            eprintln!(
                "[bench_cached_ring_epoch] R={ring_len}: legacy_deref_mut={legacy_us:.2} us/hit -> non_structural_o1={fast_us:.2} us/hit ({:.1}x)",
                legacy_us / fast_us.max(1e-9)
            );
        }
    }

    #[test]
    fn try_has_resident_prefix_matches_linear_oracle_across_edge_cases() {
        let page = 16usize;
        let boot = test_boot(0x61, page as u32);
        let domain = meta_only(&boot).domain_digest();
        let pool = ember_core::PagePool::new(4_096);
        let mut ring = CachedRing::new();
        let mut idx = ResidentChainIndex::new();

        // 1. Empty ring short-circuits immediately.
        assert_eq!(
            idx.try_has_resident_prefix(&ring, page, 16, Some(domain), None, |_| true),
            Some(false)
        );

        let sys_a = make_prompt(1, 32, 0, 0); // 2 blocks
        let sys_b = make_prompt(2, 16, 0, 0); // 1 block
        let long_a = make_prompt(1, 32, 7, 16); // 3 blocks (starts with sys_a)
        let miss_same_len = make_prompt(9, 48, 0, 0); // 3 blocks, absent
        let longer_miss = make_prompt(1, 32, 7, 32); // 4 blocks (> max_span)

        ring.push_front(make_entry_with_pool(
            &boot,
            Some(&pool),
            sys_a.clone(),
            10,
            1,
            1,
            StateArm::Speculative,
            true,
            true,
        ));
        // Unsynced ring returns None so caller falls back safely.
        let chain_a = BlockChain::new(page, domain, &sys_a);
        assert_eq!(
            idx.try_has_resident_prefix(
                &ring,
                page,
                sys_a.len(),
                Some(domain),
                Some(&chain_a.hashes()[1]),
                |e| e.key.span() >= sys_a.len() && e.key.prefix.tokens.starts_with(&sys_a),
            ),
            None
        );

        idx.ensure_synced(&ring, page);
        assert_eq!(idx.max_span_if_synced(&ring), Some(32));
        assert_eq!(idx.cached_domain_if_synced(&ring, page), Some(domain));
        assert_eq!(idx.has_indexed_blocks_gt(&ring, page, 1), Some(true));
        assert_eq!(idx.has_indexed_blocks_gt(&ring, page, 2), Some(false));

        // 2. Push a 3-block entry via incremental `on_push_front` and verify
        //    `max_span` + `present_blocks` update without rebuild.
        let pre_struct = ring.structural_epoch();
        ring.push_front(make_entry_with_pool(
            &boot,
            Some(&pool),
            long_a.clone(),
            11,
            2,
            2,
            StateArm::Speculative,
            true,
            true,
        ));
        idx.on_push_front(&ring, page, pre_struct);
        assert!(idx.is_synced_to_ring_for_page(&ring, page));
        assert_eq!(idx.max_span_if_synced(&ring), Some(48));
        assert_eq!(idx.has_indexed_blocks_gt(&ring, page, 2), Some(true));
        assert_eq!(idx.has_indexed_blocks_gt(&ring, page, 3), Some(false));

        // 3. Exact-block hit resolves in O(1) (`Some(true)`) even when strictly
        //    longer indexed entries exist (`has_indexed_blocks_gt == Some(true)`).
        let check = |ring: &CachedRing,
                     idx: &ResidentChainIndex,
                     tokens: &[u32],
                     span: usize,
                     dom: Option<[u8; 32]>,
                     hash: Option<&[u8; 16]>|
         -> (Option<bool>, bool) {
            let head = &tokens[..span];
            let pred = |e: &CachedPrefix| {
                !e.poisoned
                    && e.lease.is_some()
                    && e.key.span() >= span
                    && e.key.prefix.tokens.starts_with(head)
            };
            let fast = idx.try_has_resident_prefix(ring, page, span, dom, hash, pred);
            let oracle = ring.iter().any(pred);
            if let Some(v) = fast {
                assert_eq!(v, oracle, "fast path diverged from linear oracle");
            }
            (fast, oracle)
        };

        assert_eq!(
            check(
                &ring,
                &idx,
                &sys_a,
                32,
                Some(domain),
                Some(&chain_a.hashes()[1])
            ),
            (Some(true), true)
        );

        // 4. `span > max_span` resolves in O(1) (`Some(false)`) even with `hash = None`.
        assert_eq!(
            check(&ring, &idx, &longer_miss, 64, Some(domain), None),
            (Some(false), false)
        );

        // 5. Uniform-domain miss at `blocks == max_blocks` resolves in O(1) (`Some(false)`).
        let chain_miss = BlockChain::new(page, domain, &miss_same_len);
        assert_eq!(
            check(
                &ring,
                &idx,
                &miss_same_len,
                48,
                Some(domain),
                Some(&chain_miss.hashes()[2])
            ),
            (Some(false), false)
        );

        // 6. Probing a 1-block prefix of `sys_a` (2-block entry exists, no 1-block
        //    endpoint entry) must return `None` so fallback finds the longer entry.
        assert_eq!(
            check(
                &ring,
                &idx,
                &sys_a,
                16,
                Some(domain),
                Some(&chain_a.hashes()[0])
            ),
            (None, true)
        );

        // 7. Chainless (unindexed) entry still hits via `unindexed_slots` in `Some(true)`.
        ring.push_front(make_entry_with_pool(
            &boot,
            Some(&pool),
            sys_b.clone(),
            12,
            3,
            3,
            StateArm::Speculative,
            false,
            true,
        ));
        idx.ensure_synced(&ring, page);
        let chain_b = BlockChain::new(page, domain, &sys_b);
        assert_eq!(
            check(
                &ring,
                &idx,
                &sys_b,
                16,
                Some(domain),
                Some(&chain_b.hashes()[0])
            ),
            (Some(true), true)
        );

        // 8. Multi-domain ring (`cached_domain == None`): same-domain hit still
        //    returns `Some(true)`, while miss at `blocks == max_blocks` must NOT
        //    short-circuit past a different-domain entry with identical tokens!
        let other_boot = test_boot(0x77, page as u32);
        ring.push_front(make_entry_with_pool(
            &other_boot,
            Some(&pool),
            miss_same_len.clone(),
            13,
            4,
            4,
            StateArm::Speculative,
            true,
            true,
        ));
        idx.ensure_synced(&ring, page);
        assert_eq!(idx.cached_domain_if_synced(&ring, page), None);
        assert_eq!(
            check(
                &ring,
                &idx,
                &sys_a,
                32,
                Some(domain),
                Some(&chain_a.hashes()[1])
            ),
            (Some(true), true)
        );
        assert_eq!(
            check(
                &ring,
                &idx,
                &miss_same_len,
                48,
                Some(domain),
                Some(&chain_miss.hashes()[2])
            ),
            (None, true)
        );

        // 9. `has_indexed_blocks_gt` bitset word boundaries (63, 64, 1023, 1024)
        //    and `overflow_blocks` (> 1024).
        let mut boundary_idx = ResidentChainIndex::new();
        let mut boundary_ring = CachedRing::new();
        boundary_ring.push_front(make_entry_with_pool(
            &boot,
            Some(&pool),
            sys_b.clone(),
            20,
            10,
            10,
            StateArm::Speculative,
            true,
            true,
        ));
        boundary_idx.ensure_synced(&boundary_ring, page);
        for &b in &[64usize, 1024, 1025] {
            boundary_idx.present_blocks = [0u64; BLOCK_WORDS];
            boundary_idx.overflow_blocks.clear();
            boundary_idx.mark_block_present(b);
            assert_eq!(
                boundary_idx.has_indexed_blocks_gt(&boundary_ring, page, b - 1),
                Some(true),
                "blocks={b} must satisfy > {}",
                b - 1
            );
            assert_eq!(
                boundary_idx.has_indexed_blocks_gt(&boundary_ring, page, b),
                Some(false),
                "blocks={b} must not satisfy > {b}"
            );
        }

        // 10. C512 `--snapshot-overflow` scale (3,328 resident entries):
        //     exact-boundary hit and longer-turn miss resolve in O(1).
        let mut big_ring = CachedRing::new();
        let mut target_tokens = Vec::new();
        for slot in 1..=3_328i64 {
            let toks = make_prompt(100, 16, slot as u32, 16); // 32 tokens = 2 blocks
            if slot == 2_500 {
                target_tokens = toks.clone();
            }
            big_ring.push_front(make_entry_with_pool(
                &boot,
                Some(&pool),
                toks,
                slot,
                slot as u64,
                slot as u64,
                StateArm::Speculative,
                true,
                true,
            ));
        }
        let mut big_idx = ResidentChainIndex::new();
        big_idx.ensure_synced(&big_ring, page);
        let target_chain = BlockChain::new(page, domain, &target_tokens);
        assert_eq!(
            check(
                &big_ring,
                &big_idx,
                &target_tokens,
                32,
                Some(domain),
                Some(&target_chain.hashes()[1])
            ),
            (Some(true), true)
        );
        let absent_32 = make_prompt(999, 16, 99_999, 16);
        let absent_chain = BlockChain::new(page, domain, &absent_32);
        assert_eq!(
            check(
                &big_ring,
                &big_idx,
                &absent_32,
                32,
                Some(domain),
                Some(&absent_chain.hashes()[1])
            ),
            (Some(false), false)
        );
        let longer_48 = make_prompt(100, 16, 2_500, 32);
        assert_eq!(
            check(&big_ring, &big_idx, &longer_48, 48, Some(domain), None),
            (Some(false), false)
        );
    }
}
