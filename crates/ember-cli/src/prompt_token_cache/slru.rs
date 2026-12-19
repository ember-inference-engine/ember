//! O(1) scan-resistant 2-tier intrusive SLRU slab and secondary hash indices
//! for [`PromptTokenCache`]'s render and token caches.
//!
//! Brand-new cold Turn-0 entries enter the probationary list (`prob`, newest at
//! head, oldest at tail). Multi-turn continuations (superseding a previous turn
//! or continuing a non-shared-system conversation render) and exact cache hits
//! reside in the protected list (`prot`, newest at head, oldest at tail),
//! bounded at 75% of entry/byte capacity (floored at 1 entry whenever
//! `max_entries > 0` so small 1–3 slot caches still retain protection) with
//! O(1) in-place tail demotion (`prot` tail -> `prob` head).
//!
//! Because [`SlruRing`] stores items in a zero-`unsafe` intrusive doubly-linked
//! slab addressed by stable [`SlotId`]s:
//! - Promote, touch, and demote relink nodes in place in O(1) with zero element
//!   shifts and zero secondary-index updates.
//! - Remove and LRU eviction unlink in O(1) and recycle slab slots via an
//!   intrusive free list.
//! - Secondary hash indices (`EntryIndices` / `RenderIndices`) map stable
//!   `SlotId`s by `Arc` pointer identity, tail fingerprints, and supersede cuts,
//!   eliminating O(N) linear scans across 4,096 resident sessions under the
//!   process-wide `Mutex<PromptTokenCache>`.

use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};
#[cfg(test)]
use std::ops::{Index, IndexMut};
use std::sync::Arc;

use ember_core::{Message, Tokenizer};

use super::continuation;
use super::raw_match;
use super::{
    hash_render_key, hash_tail64, same_message, Entry, PromptTokenCache, RenderEntry, RenderKey,
    SharedRenderedPrefix,
};

/// Stable physical slot handle inside [`SlruRing`]. Survives promotions,
/// touches, and protected-to-probationary demotions unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct SlotId(pub(super) u32);

const NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tier {
    Prot,
    Prob,
}

enum SlabSlot<T> {
    Occupied {
        value: T,
        prev: u32,
        next: u32,
        tier: Tier,
    },
    Vacant {
        next_free: u32,
    },
}

/// Fast deterministic `FxHasher`-style non-cryptographic hasher for internal
/// trusted keys (`usize` pointers and already-mixed `(usize, u64)` fingerprints).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct FastU64BuildHasher;

pub(super) struct FastU64Hasher {
    state: u64,
}

impl BuildHasher for FastU64BuildHasher {
    type Hasher = FastU64Hasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastU64Hasher { state: 0 }
    }
}

impl FastU64Hasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    fn mix(&mut self, word: u64) {
        self.state = (self.state.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FastU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.state ^ (self.state >> 33)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            self.mix(u64::from_ne_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]));
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = 0u64;
            for &b in rem {
                tail = (tail << 8) | u64::from(b);
            }
            self.mix(tail);
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

pub(super) type FastMap<K, V> = HashMap<K, V, FastU64BuildHasher>;

/// Inline-single / spill-`Vec` bucket for secondary hash indices where >99% of
/// keys map to a single live [`SlotId`].
#[derive(Clone, Debug)]
pub(super) enum SlotBucket {
    One(SlotId),
    Many(Vec<SlotId>),
}

impl SlotBucket {
    #[inline]
    pub(super) fn as_slice(&self) -> &[SlotId] {
        match self {
            Self::One(slot) => std::slice::from_ref(slot),
            Self::Many(vec) => vec.as_slice(),
        }
    }

    #[inline]
    fn insert(map: &mut FastMap<(usize, u64), Self>, key: (usize, u64), slot: SlotId) {
        match map.entry(key) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(Self::One(slot));
            }
            std::collections::hash_map::Entry::Occupied(mut o) => match o.get_mut() {
                Self::One(existing) => {
                    if *existing != slot {
                        let prev = *existing;
                        *o.get_mut() = Self::Many(vec![prev, slot]);
                    }
                }
                Self::Many(vec) => {
                    if !vec.contains(&slot) {
                        vec.push(slot);
                    }
                }
            },
        }
    }

    #[inline]
    fn remove(map: &mut FastMap<(usize, u64), Self>, key: (usize, u64), slot: SlotId) {
        let std::collections::hash_map::Entry::Occupied(mut o) = map.entry(key) else {
            return;
        };
        let empty = match o.get_mut() {
            Self::One(existing) => *existing == slot,
            Self::Many(vec) => {
                if let Some(pos) = vec.iter().position(|&s| s == slot) {
                    vec.swap_remove(pos);
                }
                if vec.len() == 1 {
                    let only = vec[0];
                    *o.get_mut() = Self::One(only);
                    false
                } else {
                    vec.is_empty()
                }
            }
        };
        if empty {
            o.remove();
        }
    }

    #[inline]
    fn insert_ptr(map: &mut FastMap<usize, Self>, key: usize, slot: SlotId) {
        match map.entry(key) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(Self::One(slot));
            }
            std::collections::hash_map::Entry::Occupied(mut o) => match o.get_mut() {
                Self::One(existing) => {
                    if *existing != slot {
                        let prev = *existing;
                        *o.get_mut() = Self::Many(vec![prev, slot]);
                    }
                }
                Self::Many(vec) => {
                    if !vec.contains(&slot) {
                        vec.push(slot);
                    }
                }
            },
        }
    }

    #[inline]
    fn remove_ptr(map: &mut FastMap<usize, Self>, key: usize, slot: SlotId) {
        let std::collections::hash_map::Entry::Occupied(mut o) = map.entry(key) else {
            return;
        };
        let empty = match o.get_mut() {
            Self::One(existing) => *existing == slot,
            Self::Many(vec) => {
                if let Some(pos) = vec.iter().position(|&s| s == slot) {
                    vec.swap_remove(pos);
                }
                if vec.len() == 1 {
                    let only = vec[0];
                    *o.get_mut() = Self::One(only);
                    false
                } else {
                    vec.is_empty()
                }
            }
        };
        if empty {
            o.remove();
        }
    }
}

/// Secondary O(1) lookup indices for `PromptTokenCache::entries`.
/// Updated strictly on insert/remove/evict (never on promote/touch/demote).
#[derive(Default)]
pub(super) struct EntryIndices {
    pub(super) by_ids_ptr: FastMap<usize, SlotId>,
    pub(super) by_ids_tail: FastMap<(usize, u64), SlotBucket>,
    pub(super) by_supersede: FastMap<(usize, u64), SlotBucket>,
    pub(super) by_plain_tail: FastMap<(usize, u64), SlotBucket>,
    pub(super) by_plain_text_ptr: FastMap<usize, SlotBucket>,
}

impl EntryIndices {
    pub(super) fn insert(&mut self, slot: SlotId, entry: &Entry) {
        let ids_ptr = Arc::as_ptr(&entry.ids) as usize;
        let prev = self.by_ids_ptr.insert(ids_ptr, slot);
        debug_assert!(
            prev.is_none(),
            "duplicate Arc<Vec<u32>> pointer inserted into token ring"
        );
        SlotBucket::insert(
            &mut self.by_ids_tail,
            (entry.ids.len(), entry.ids_tail_hash),
            slot,
        );
        if entry.plain_added {
            SlotBucket::insert(
                &mut self.by_plain_tail,
                (entry.text.len(), entry.full_tail_hash),
                slot,
            );
            if let Some(arc) = entry.text.as_single_arc() {
                SlotBucket::insert_ptr(
                    &mut self.by_plain_text_ptr,
                    Arc::as_ptr(arc) as usize,
                    slot,
                );
            }
        } else if entry.supersede_cut > 0 {
            SlotBucket::insert(
                &mut self.by_supersede,
                (entry.supersede_cut, entry.supersede_tail_hash),
                slot,
            );
        }
    }

    pub(super) fn remove(&mut self, slot: SlotId, entry: &Entry) {
        let ids_ptr = Arc::as_ptr(&entry.ids) as usize;
        if self.by_ids_ptr.get(&ids_ptr) == Some(&slot) {
            self.by_ids_ptr.remove(&ids_ptr);
        }
        SlotBucket::remove(
            &mut self.by_ids_tail,
            (entry.ids.len(), entry.ids_tail_hash),
            slot,
        );
        if entry.plain_added {
            SlotBucket::remove(
                &mut self.by_plain_tail,
                (entry.text.len(), entry.full_tail_hash),
                slot,
            );
            if let Some(arc) = entry.text.as_single_arc() {
                SlotBucket::remove_ptr(
                    &mut self.by_plain_text_ptr,
                    Arc::as_ptr(arc) as usize,
                    slot,
                );
            }
        } else if entry.supersede_cut > 0 {
            SlotBucket::remove(
                &mut self.by_supersede,
                (entry.supersede_cut, entry.supersede_tail_hash),
                slot,
            );
        }
    }

    #[cfg(test)]
    pub(super) fn clear(&mut self) {
        self.by_ids_ptr.clear();
        self.by_ids_tail.clear();
        self.by_supersede.clear();
        self.by_plain_tail.clear();
        self.by_plain_text_ptr.clear();
    }
}

/// Secondary O(1) lookup indices for `PromptTokenCache::render`.
/// Updated strictly on insert/remove/evict (never on promote/touch/demote).
#[derive(Default)]
pub(super) struct RenderIndices {
    pub(super) by_prefix_ptr: FastMap<usize, SlotId>,
    pub(super) by_tail: FastMap<(usize, u64), SlotBucket>,
}

impl RenderIndices {
    pub(super) fn insert(&mut self, slot: SlotId, entry: &RenderEntry) {
        let prefix_ptr = Arc::as_ptr(&entry.prefix) as usize;
        let prev = self.by_prefix_ptr.insert(prefix_ptr, slot);
        debug_assert!(
            prev.is_none(),
            "duplicate Arc<SharedRenderedPrefix> pointer inserted into render ring"
        );
        SlotBucket::insert(
            &mut self.by_tail,
            (entry.tail_content_len, entry.tail_content_hash),
            slot,
        );
    }

    pub(super) fn remove(&mut self, slot: SlotId, entry: &RenderEntry) {
        let prefix_ptr = Arc::as_ptr(&entry.prefix) as usize;
        if self.by_prefix_ptr.get(&prefix_ptr) == Some(&slot) {
            self.by_prefix_ptr.remove(&prefix_ptr);
        }
        SlotBucket::remove(
            &mut self.by_tail,
            (entry.tail_content_len, entry.tail_content_hash),
            slot,
        );
    }
}

/// Protected-tier entry cap: 75% of `max_entries`, floored at `1` whenever
/// `max_entries > 0` so small caches (`max_entries` in `1..=3`) still protect
/// a returning session instead of immediately demoting every promoted entry.
#[inline]
pub(super) fn slru_protected_entry_cap(max_entries: usize) -> usize {
    if max_entries == 0 {
        0
    } else {
        (max_entries.saturating_mul(3) / 4).max(1)
    }
}

/// Zero-`unsafe` intrusive doubly-linked two-tier SLRU slab backed by a single
/// `Vec` of slots with stable [`SlotId`] handles.
pub(super) struct SlruRing<T> {
    slots: Vec<SlabSlot<T>>,
    free_head: u32,
    prot_head: u32,
    prot_tail: u32,
    prot_len: usize,
    prob_head: u32,
    prob_tail: u32,
    prob_len: usize,
}

impl<T> Default for SlruRing<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> SlruRing<T> {
    pub(super) fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_head: NONE,
            prot_head: NONE,
            prot_tail: NONE,
            prot_len: 0,
            prob_head: NONE,
            prob_tail: NONE,
            prob_len: 0,
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.prot_len + self.prob_len
    }

    #[inline]
    pub(super) fn prot_len(&self) -> usize {
        self.prot_len
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn prob_len(&self) -> usize {
        self.prob_len
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.prot_len == 0 && self.prob_len == 0
    }

    #[inline]
    pub(super) fn first_slot(&self) -> Option<SlotId> {
        if self.prot_head != NONE {
            Some(SlotId(self.prot_head))
        } else if self.prob_head != NONE {
            Some(SlotId(self.prob_head))
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn first(&self) -> Option<&T> {
        self.first_slot().and_then(|slot| self.get_slot(slot))
    }

    #[inline]
    pub(super) fn get_slot(&self, slot: SlotId) -> Option<&T> {
        match self.slots.get(slot.0 as usize)? {
            SlabSlot::Occupied { value, .. } => Some(value),
            SlabSlot::Vacant { .. } => None,
        }
    }

    #[inline]
    pub(super) fn get_slot_mut(&mut self, slot: SlotId) -> Option<&mut T> {
        match self.slots.get_mut(slot.0 as usize)? {
            SlabSlot::Occupied { value, .. } => Some(value),
            SlabSlot::Vacant { .. } => None,
        }
    }

    #[inline]
    pub(super) fn slot(&self, slot: SlotId) -> &T {
        self.get_slot(slot).expect("valid occupied SLRU slot")
    }

    #[inline]
    pub(super) fn slot_mut(&mut self, slot: SlotId) -> &mut T {
        self.get_slot_mut(slot).expect("valid occupied SLRU slot")
    }

    #[inline]
    pub(super) fn is_slot_protected(&self, slot: SlotId) -> bool {
        matches!(
            self.slots.get(slot.0 as usize),
            Some(SlabSlot::Occupied {
                tier: Tier::Prot,
                ..
            })
        )
    }

    #[inline]
    pub(super) fn iter_prot(&self) -> SlruTierIter<'_, T> {
        SlruTierIter {
            slots: &self.slots,
            cur: self.prot_head,
        }
    }

    #[inline]
    pub(super) fn iter_prob(&self) -> SlruTierIter<'_, T> {
        SlruTierIter {
            slots: &self.slots,
            cur: self.prob_head,
        }
    }

    #[inline]
    pub(super) fn iter(&self) -> SlruIter<'_, T> {
        SlruIter {
            slots: &self.slots,
            cur: if self.prot_head != NONE {
                self.prot_head
            } else {
                self.prob_head
            },
            in_prot: self.prot_head != NONE,
            prob_head: self.prob_head,
        }
    }

    #[inline]
    pub(super) fn iter_slots(&self) -> SlruSlotIter<'_, T> {
        SlruSlotIter {
            slots: &self.slots,
            cur: if self.prot_head != NONE {
                self.prot_head
            } else {
                self.prob_head
            },
            in_prot: self.prot_head != NONE,
            prob_head: self.prob_head,
        }
    }

    #[inline]
    fn link_front(&mut self, idx: u32, tier: Tier) {
        let (head, tail, len) = match tier {
            Tier::Prot => (&mut self.prot_head, &mut self.prot_tail, &mut self.prot_len),
            Tier::Prob => (&mut self.prob_head, &mut self.prob_tail, &mut self.prob_len),
        };
        let old_head = *head;
        *head = idx;
        if old_head == NONE {
            *tail = idx;
        } else if let SlabSlot::Occupied { prev, .. } = &mut self.slots[old_head as usize] {
            *prev = idx;
        }
        if let SlabSlot::Occupied {
            prev,
            next,
            tier: slot_tier,
            ..
        } = &mut self.slots[idx as usize]
        {
            *prev = NONE;
            *next = old_head;
            *slot_tier = tier;
        }
        *len += 1;
    }

    #[inline]
    fn unlink(&mut self, idx: u32) -> Tier {
        let (prev, next, tier) = match self.slots[idx as usize] {
            SlabSlot::Occupied {
                prev, next, tier, ..
            } => (prev, next, tier),
            SlabSlot::Vacant { .. } => panic!("unlinking vacant SLRU slot"),
        };
        let (head, tail, len) = match tier {
            Tier::Prot => (&mut self.prot_head, &mut self.prot_tail, &mut self.prot_len),
            Tier::Prob => (&mut self.prob_head, &mut self.prob_tail, &mut self.prob_len),
        };
        if prev == NONE {
            *head = next;
        } else if let SlabSlot::Occupied { next: p_next, .. } = &mut self.slots[prev as usize] {
            *p_next = next;
        }
        if next == NONE {
            *tail = prev;
        } else if let SlabSlot::Occupied { prev: n_prev, .. } = &mut self.slots[next as usize] {
            *n_prev = prev;
        }
        *len -= 1;
        tier
    }

    #[inline]
    pub(super) fn push_front(&mut self, item: T, protected: bool) -> SlotId {
        let tier = if protected { Tier::Prot } else { Tier::Prob };
        let idx = if self.free_head != NONE {
            let recycled = self.free_head;
            let next_free = match self.slots[recycled as usize] {
                SlabSlot::Vacant { next_free } => next_free,
                SlabSlot::Occupied { .. } => panic!("occupied slot on SLRU free list"),
            };
            self.free_head = next_free;
            self.slots[recycled as usize] = SlabSlot::Occupied {
                value: item,
                prev: NONE,
                next: NONE,
                tier,
            };
            recycled
        } else {
            let idx = u32::try_from(self.slots.len()).expect("SLRU slab index fits u32");
            debug_assert!(idx != NONE);
            self.slots.push(SlabSlot::Occupied {
                value: item,
                prev: NONE,
                next: NONE,
                tier,
            });
            idx
        };
        self.link_front(idx, tier);
        SlotId(idx)
    }

    /// Remove and return the item at `slot` in O(1), recycling its slab slot.
    #[inline]
    pub(super) fn remove_slot(&mut self, slot: SlotId) -> T {
        let idx = slot.0;
        let _ = self.unlink(idx);
        let prev_free = self.free_head;
        self.free_head = idx;
        match std::mem::replace(
            &mut self.slots[idx as usize],
            SlabSlot::Vacant {
                next_free: prev_free,
            },
        ) {
            SlabSlot::Occupied { value, .. } => value,
            SlabSlot::Vacant { .. } => panic!("removing vacant SLRU slot"),
        }
    }

    /// Evict the oldest probationary entry in O(1), falling back to the oldest
    /// protected entry only when the probationary tier is empty.
    #[inline]
    pub(super) fn pop_lru(&mut self) -> Option<(SlotId, T)> {
        let victim = if self.prob_tail != NONE {
            self.prob_tail
        } else if self.prot_tail != NONE {
            self.prot_tail
        } else {
            return None;
        };
        let slot = SlotId(victim);
        Some((slot, self.remove_slot(slot)))
    }

    /// Demote the oldest protected entry to the MRU front of `prob` in O(1)
    /// **in place**, preserving its [`SlotId`] so secondary hash indices need
    /// zero updates.
    #[inline]
    pub(super) fn demote_protected_tail(&mut self) -> Option<SlotId> {
        let victim = self.prot_tail;
        if victim == NONE {
            return None;
        }
        let _ = self.unlink(victim);
        self.link_front(victim, Tier::Prob);
        Some(SlotId(victim))
    }

    /// Move `slot` to the MRU front of `prot` in O(1) **in place**, preserving
    /// its [`SlotId`].
    #[inline]
    pub(super) fn promote_slot(&mut self, slot: SlotId) {
        let idx = slot.0;
        if self.prot_head == idx {
            return;
        }
        let _ = self.unlink(idx);
        self.link_front(idx, Tier::Prot);
    }

    /// Move `slot` to the MRU front of its current tier in O(1) **in place**,
    /// preserving its [`SlotId`] and tier membership.
    #[inline]
    pub(super) fn touch_keep_tier_slot(&mut self, slot: SlotId) {
        let idx = slot.0;
        let tier = match self.slots[idx as usize] {
            SlabSlot::Occupied { tier, .. } => tier,
            SlabSlot::Vacant { .. } => panic!("touching vacant SLRU slot"),
        };
        let already_head = match tier {
            Tier::Prot => self.prot_head == idx,
            Tier::Prob => self.prob_head == idx,
        };
        if already_head {
            return;
        }
        let _ = self.unlink(idx);
        self.link_front(idx, tier);
    }

    #[cfg(test)]
    pub(super) fn pop_protected_tail(&mut self) -> Option<T> {
        let victim = self.prot_tail;
        if victim == NONE {
            return None;
        }
        Some(self.remove_slot(SlotId(victim)))
    }

    #[cfg(test)]
    pub(super) fn push_probationary_front(&mut self, item: T) -> SlotId {
        self.push_front(item, false)
    }

    #[cfg(test)]
    pub(super) fn slot_at(&self, logical_index: usize) -> Option<SlotId> {
        self.iter_slots().nth(logical_index).map(|(slot, _)| slot)
    }

    #[cfg(test)]
    pub(super) fn remove(&mut self, logical_index: usize) -> T {
        let slot = self
            .slot_at(logical_index)
            .expect("valid logical SLRU index");
        self.remove_slot(slot)
    }

    #[cfg(test)]
    pub(super) fn for_each_mut(&mut self, mut f: impl FnMut(&mut T)) {
        for slot in &mut self.slots {
            if let SlabSlot::Occupied { value, .. } = slot {
                f(value);
            }
        }
    }

    #[cfg(test)]
    pub(super) fn clear(&mut self) {
        self.slots.clear();
        self.free_head = NONE;
        self.prot_head = NONE;
        self.prot_tail = NONE;
        self.prot_len = 0;
        self.prob_head = NONE;
        self.prob_tail = NONE;
        self.prob_len = 0;
    }

    #[cfg(test)]
    fn assert_links_valid(&self) {
        let check_list = |head: u32, tail: u32, expected_len: usize, expected_tier: Tier| {
            let mut cur = head;
            let mut prev = NONE;
            let mut count = 0usize;
            while cur != NONE {
                match self.slots[cur as usize] {
                    SlabSlot::Occupied {
                        prev: p,
                        next: n,
                        tier,
                        ..
                    } => {
                        assert_eq!(p, prev, "broken prev link at slot {cur}");
                        assert_eq!(tier, expected_tier, "wrong tier at slot {cur}");
                        prev = cur;
                        cur = n;
                        count += 1;
                        assert!(count <= self.slots.len(), "cycle detected in SLRU list");
                    }
                    SlabSlot::Vacant { .. } => panic!("vacant slot {cur} reachable in SLRU list"),
                }
            }
            assert_eq!(prev, tail, "tail mismatch");
            assert_eq!(count, expected_len, "list length mismatch");
        };
        check_list(self.prot_head, self.prot_tail, self.prot_len, Tier::Prot);
        check_list(self.prob_head, self.prob_tail, self.prob_len, Tier::Prob);
    }
}

pub(super) struct SlruTierIter<'a, T> {
    slots: &'a [SlabSlot<T>],
    cur: u32,
}

impl<'a, T> Iterator for SlruTierIter<'a, T> {
    type Item = &'a T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.cur == NONE {
            return None;
        }
        match &self.slots[self.cur as usize] {
            SlabSlot::Occupied { value, next, .. } => {
                self.cur = *next;
                Some(value)
            }
            SlabSlot::Vacant { .. } => unreachable!("SLRU tier links never point to vacant slots"),
        }
    }
}

pub(super) struct SlruIter<'a, T> {
    slots: &'a [SlabSlot<T>],
    cur: u32,
    in_prot: bool,
    prob_head: u32,
}

impl<'a, T> Iterator for SlruIter<'a, T> {
    type Item = &'a T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.cur == NONE {
            return None;
        }
        let idx = self.cur;
        match &self.slots[idx as usize] {
            SlabSlot::Occupied { value, next, .. } => {
                let mut nxt = *next;
                if nxt == NONE && self.in_prot {
                    self.in_prot = false;
                    nxt = self.prob_head;
                }
                self.cur = nxt;
                Some(value)
            }
            SlabSlot::Vacant { .. } => unreachable!("SLRU links never point to vacant slots"),
        }
    }
}

pub(super) struct SlruSlotIter<'a, T> {
    slots: &'a [SlabSlot<T>],
    cur: u32,
    in_prot: bool,
    prob_head: u32,
}

impl<'a, T> Iterator for SlruSlotIter<'a, T> {
    type Item = (SlotId, &'a T);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.cur == NONE {
            return None;
        }
        let idx = self.cur;
        match &self.slots[idx as usize] {
            SlabSlot::Occupied { value, next, .. } => {
                let mut nxt = *next;
                if nxt == NONE && self.in_prot {
                    self.in_prot = false;
                    nxt = self.prob_head;
                }
                self.cur = nxt;
                Some((SlotId(idx), value))
            }
            SlabSlot::Vacant { .. } => unreachable!("SLRU links never point to vacant slots"),
        }
    }
}

impl<'a, T> IntoIterator for &'a SlruRing<T> {
    type Item = &'a T;
    type IntoIter = SlruIter<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[cfg(test)]
impl<T> Index<usize> for SlruRing<T> {
    type Output = T;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        if index == 0 {
            self.first().expect("non-empty SLRU ring for index 0")
        } else {
            self.iter().nth(index).expect("valid logical SLRU index")
        }
    }
}

#[cfg(test)]
impl<T> IndexMut<usize> for SlruRing<T> {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        let slot = self.slot_at(index).expect("valid logical SLRU index");
        self.slot_mut(slot)
    }
}

/// Resolve `byte_end` inside `ids` to the exact number of whole tokens at or
/// before `byte_end` in O(log E) using the cached tokenization's verified
/// `(byte_offset, token_count)` edge table (decoding only the single plain
/// segment straddling `byte_end` when `byte_end` is not an exact edge).
///
/// Falls back cleanly to a full byte-sum scan only if `edges` does not cover
/// `expected_text_len`. Produces identical results to
/// `serve::chat::token_count_at_byte_offset`, including BPE straddling tokens
/// and fail-closed `None` checks.
pub(crate) fn token_count_at_byte_offset_with_edges(
    tokenizer: &Tokenizer,
    ids: &[u32],
    edges: &[(usize, usize)],
    expected_text_len: usize,
    byte_end: usize,
) -> Option<usize> {
    if byte_end == 0 || byte_end > expected_text_len {
        return None;
    }
    if edges.last() == Some(&(expected_text_len, ids.len())) {
        let pos = edges.partition_point(|&(b, _)| b <= byte_end);
        if pos == 0 {
            return None;
        }
        let (prev_b, prev_tok) = edges[pos - 1];
        if prev_b == byte_end {
            return (prev_tok > 0 && prev_tok <= ids.len()).then_some(prev_tok);
        }
        if let Some(&(next_b, next_tok)) = edges.get(pos) {
            if prev_tok <= next_tok && next_tok <= ids.len() && next_b > prev_b {
                let mut bytes = prev_b;
                let mut token_at: Option<usize> = None;
                for (rel, &id) in ids[prev_tok..next_tok].iter().enumerate() {
                    let len = tokenizer.token_bytes_slice(id)?.len();
                    let next = bytes.checked_add(len)?;
                    if token_at.is_none() {
                        if next == byte_end {
                            token_at = Some(prev_tok + rel + 1);
                        } else if next > byte_end {
                            token_at = Some(prev_tok + rel);
                        }
                    }
                    bytes = next;
                }
                if bytes == next_b {
                    return token_at.filter(|&count| count > 0);
                }
                return None;
            }
        }
    }
    // Fail-closed fallback when `edges` is absent or does not cover `expected_text_len`.
    crate::serve::token_count_at_byte_offset(tokenizer, ids, expected_text_len, byte_end)
}

impl PromptTokenCache {
    /// Iterate every token-ring entry pushed to the front of either tier after
    /// `since_insertions` (exact, O(intervening pushes), or full scan if
    /// `self.insertions` saturated at `u64::MAX`).
    pub(super) fn recent_entries_since(
        &self,
        since_insertions: u64,
    ) -> impl Iterator<Item = &Entry> {
        let saturated = self.insertions == u64::MAX;
        self.entries
            .iter_prot()
            .take_while(move |e| saturated || e.front_seq > since_insertions)
            .chain(
                self.entries
                    .iter_prob()
                    .take_while(move |e| saturated || e.front_seq > since_insertions),
            )
    }

    /// Insert a new render entry at the front of its tier and update all
    /// secondary render indices in O(1).
    pub(super) fn push_render_indexed(&mut self, entry: RenderEntry, protected: bool) -> SlotId {
        let slot = self.render.push_front(entry, protected);
        self.render_indices.insert(slot, self.render.slot(slot));
        slot
    }

    /// Insert a new token entry at the front of its tier and update all
    /// secondary token-entry indices in O(1).
    pub(super) fn push_entry_indexed(&mut self, entry: Entry, protected: bool) -> SlotId {
        let slot = self.entries.push_front(entry, protected);
        self.entry_indices.insert(slot, self.entries.slot(slot));
        slot
    }

    /// Enforce the protected-tier render cap, demoting protected tails in place
    /// to the MRU front of `prob` in O(1) without changing `SlotId`s.
    pub(super) fn enforce_render_protected_cap(&mut self) {
        let cap_n = slru_protected_entry_cap(self.render_max_entries);
        let cap_b = self.render_max_bytes.saturating_mul(3) / 4;
        while self.render_protected > 0
            && ((cap_n == 0)
                || (self.render_protected > 1
                    && (self.render_protected > cap_n || self.render_protected_bytes > cap_b)))
        {
            let Some(victim_slot) = self.render.demote_protected_tail() else {
                break;
            };
            let victim = self.render.slot_mut(victim_slot);
            victim.protected = false;
            self.render_protected = self.render_protected.saturating_sub(1);
            self.render_protected_bytes = self.render_protected_bytes.saturating_sub(victim.bytes);
        }
        debug_assert_eq!(self.render_protected, self.render.prot_len());
    }

    /// Promote `slot` in `self.render` to the MRU front of the protected tier
    /// in O(1) in place, enforce the protected cap, and return the same stable
    /// [`SlotId`] (even when `cap_n == 0` demotes it into `prob`).
    pub(super) fn promote_render(&mut self, slot: SlotId) -> SlotId {
        let was_protected = self.render.is_slot_protected(slot);
        if was_protected {
            self.render.touch_keep_tier_slot(slot);
        } else {
            self.render.promote_slot(slot);
            let entry = self.render.slot_mut(slot);
            debug_assert!(!entry.protected);
            entry.protected = true;
            self.render_protected += 1;
            self.render_protected_bytes = self.render_protected_bytes.saturating_add(entry.bytes);
        }
        self.enforce_render_protected_cap();
        slot
    }

    /// Remove the render entry matching `prefix` by `Arc` pointer identity in O(1).
    pub(super) fn remove_render_by_prefix(&mut self, prefix: &Arc<SharedRenderedPrefix>) {
        let ptr = Arc::as_ptr(prefix) as usize;
        let Some(&slot) = self.render_indices.by_prefix_ptr.get(&ptr) else {
            return;
        };
        let removed = self.render.remove_slot(slot);
        self.render_indices.remove(slot, &removed);
        self.render_bytes = self.render_bytes.saturating_sub(removed.bytes);
        if removed.protected {
            self.render_protected = self.render_protected.saturating_sub(1);
            self.render_protected_bytes = self.render_protected_bytes.saturating_sub(removed.bytes);
        }
        drop(removed);
        self.prune_interned_keys();
        debug_assert_eq!(self.render_protected, self.render.prot_len());
    }

    pub(super) fn evict_one_render(&mut self) -> bool {
        let Some((slot, evicted)) = self.render.pop_lru() else {
            return false;
        };
        self.render_indices.remove(slot, &evicted);
        self.render_bytes = self.render_bytes.saturating_sub(evicted.bytes);
        if evicted.protected {
            self.render_protected = self.render_protected.saturating_sub(1);
            self.render_protected_bytes = self.render_protected_bytes.saturating_sub(evicted.bytes);
        }
        drop(evicted);
        self.prune_interned_keys();
        debug_assert_eq!(self.render_protected, self.render.prot_len());
        true
    }

    /// Enforce the protected-tier token-entry cap, demoting protected tails in
    /// place to the MRU front of `prob` in O(1) while stamping a fresh
    /// `front_seq` and preserving `SlotId`s.
    pub(super) fn enforce_entries_protected_cap(&mut self) {
        let cap_n = slru_protected_entry_cap(self.max_entries);
        let cap_b = self.max_bytes.saturating_mul(3) / 4;
        while self.entries_protected > 0
            && ((cap_n == 0)
                || (self.entries_protected > 1
                    && (self.entries_protected > cap_n || self.entries_protected_bytes > cap_b)))
        {
            let Some(victim_slot) = self.entries.demote_protected_tail() else {
                break;
            };
            self.insertions = self.insertions.saturating_add(1);
            let front_seq = self.insertions;
            let victim = self.entries.slot_mut(victim_slot);
            victim.protected = false;
            victim.front_seq = front_seq;
            self.entries_protected = self.entries_protected.saturating_sub(1);
            self.entries_protected_bytes =
                self.entries_protected_bytes.saturating_sub(victim.bytes);
        }
        debug_assert_eq!(self.entries_protected, self.entries.prot_len());
    }

    /// Promote `slot` in `self.entries` to the MRU front of the protected tier
    /// in O(1) in place, enforce the protected cap, and return the same stable
    /// [`SlotId`].
    pub(super) fn promote_entry(&mut self, slot: SlotId) -> SlotId {
        let already_front =
            self.entries.is_slot_protected(slot) && self.entries.first_slot() == Some(slot);
        if already_front {
            self.enforce_entries_protected_cap();
            return slot;
        }
        let was_protected = self.entries.is_slot_protected(slot);
        self.entries.promote_slot(slot);
        self.insertions = self.insertions.saturating_add(1);
        let front_seq = self.insertions;
        let entry = self.entries.slot_mut(slot);
        if !was_protected {
            debug_assert!(!entry.protected);
            entry.protected = true;
            self.entries_protected += 1;
            self.entries_protected_bytes = self.entries_protected_bytes.saturating_add(entry.bytes);
        }
        entry.front_seq = front_seq;
        self.enforce_entries_protected_cap();
        slot
    }

    pub(super) fn remove_entry_at(&mut self, slot: SlotId) -> Entry {
        let removed = self.entries.remove_slot(slot);
        self.entry_indices.remove(slot, &removed);
        self.entries_bytes = self.entries_bytes.saturating_sub(removed.bytes);
        if removed.protected {
            self.entries_protected = self.entries_protected.saturating_sub(1);
            self.entries_protected_bytes =
                self.entries_protected_bytes.saturating_sub(removed.bytes);
        }
        debug_assert_eq!(self.entries_protected, self.entries.prot_len());
        removed
    }

    pub(super) fn evict_one_entry(&mut self) -> bool {
        let Some((slot, evicted)) = self.entries.pop_lru() else {
            return false;
        };
        self.entry_indices.remove(slot, &evicted);
        self.entries_bytes = self.entries_bytes.saturating_sub(evicted.bytes);
        if evicted.protected {
            self.entries_protected = self.entries_protected.saturating_sub(1);
            self.entries_protected_bytes =
                self.entries_protected_bytes.saturating_sub(evicted.bytes);
        }
        debug_assert_eq!(self.entries_protected, self.entries.prot_len());
        true
    }

    /// O(1) lookup of a cached token entry's `SlotId` by its `Arc<Vec<u32>>` pointer.
    #[inline]
    pub(super) fn entry_slot_by_ids_ptr(&self, ids: &Arc<Vec<u32>>) -> Option<SlotId> {
        let ptr = Arc::as_ptr(ids) as usize;
        self.entry_indices.by_ids_ptr.get(&ptr).copied()
    }

    /// Resolve `shared_context_end` for an already-encoded prompt using its
    /// resident `Entry::edges` in O(log E) (falling back to a full scan only if
    /// the entry was too large to cache).
    pub(super) fn resolve_shared_context_tokens_locked(
        &self,
        tokenizer: &Tokenizer,
        ids: &Arc<Vec<u32>>,
        expected_text_len: usize,
        byte_end: usize,
    ) -> Option<usize> {
        if let Some(slot) = self.entry_slot_by_ids_ptr(ids) {
            let entry = self.entries.slot(slot);
            if entry.text.len() == expected_text_len {
                return token_count_at_byte_offset_with_edges(
                    tokenizer,
                    ids,
                    &entry.edges,
                    expected_text_len,
                    byte_end,
                );
            }
        }
        token_count_at_byte_offset_with_edges(tokenizer, ids, &[], expected_text_len, byte_end)
    }

    /// Core render-ring lookup shared by `render_lookup` and `render_prefix`.
    /// Returns `(slot, is_exact)`.
    ///
    /// For larger rings (`render.len() > 32`), probes `render_indices.by_tail`
    /// in descending prefix length from `max_len` down to `1` so returning
    /// multi-turn continuations (2–4 messages appended) and exact sibling-rank
    /// hits resolve in O(1) hash lookups instead of scanning up to 4,096 slots.
    pub(super) fn render_lookup_index(
        &self,
        messages: &[Message],
        key: &RenderKey<'_>,
        allow_exact: bool,
    ) -> Option<(SlotId, bool)> {
        if self.render.is_empty() || messages.is_empty() {
            return None;
        }
        let mut key_hash: Option<u64> = None;
        let mut verified_key: Option<&Arc<RenderKey<'static>>> = None;

        if self.render.len() > 32 {
            let max_len = if allow_exact {
                messages.len()
            } else {
                messages.len().saturating_sub(1)
            };
            for len in (1..=max_len).rev() {
                let is_exact = allow_exact && len == messages.len();
                let target_msg = &messages[len - 1];
                let tail_key = (
                    target_msg.content.len(),
                    hash_tail64(target_msg.content.as_bytes()),
                );
                let Some(bucket) = self.render_indices.by_tail.get(&tail_key) else {
                    continue;
                };
                for &slot in bucket.as_slice() {
                    let entry = self.render.slot(slot);
                    if entry.msg_len != len {
                        continue;
                    }
                    if !is_exact
                        && entry.has_tool_history
                        && !continuation::suffix_continues_tool_history(&messages[len..])
                    {
                        continue;
                    }
                    let last_cached = entry.messages.last().expect("len > 0");
                    if !same_message(&last_cached.message, target_msg) {
                        continue;
                    }
                    if key_hash.is_some_and(|hash| entry.key_hash != hash) {
                        continue;
                    }
                    if !verified_key.is_some_and(|verified| Arc::ptr_eq(verified, &entry.key)) {
                        if entry.key.as_ref() != key {
                            key_hash.get_or_insert_with(|| hash_render_key(key));
                            continue;
                        }
                        verified_key = Some(&entry.key);
                        key_hash = Some(entry.key_hash);
                    }
                    if !entry
                        .messages
                        .all_prefix_match_rev(&messages[..len - 1], |a, b| {
                            same_message(&a.message, b)
                        })
                    {
                        continue;
                    }
                    return Some((slot, is_exact));
                }
            }
            return None;
        }

        let mut best: Option<SlotId> = None;
        let mut best_len = 0usize;
        let mut tail_hash_cache: [(usize, u64); 8] = [(usize::MAX, 0); 8];
        let mut tail_hash_count = 0usize;
        for (slot, entry) in self.render.iter_slots() {
            let len = entry.msg_len;
            let is_exact = allow_exact && len == messages.len();
            if len == 0 || (!is_exact && (len >= messages.len() || len <= best_len)) {
                continue;
            }
            if !is_exact
                && entry.has_tool_history
                && !continuation::suffix_continues_tool_history(&messages[len..])
            {
                continue;
            }
            let target_msg = &messages[len - 1];
            if entry.tail_content_len != target_msg.content.len() {
                continue;
            }
            let tail_hash = match tail_hash_cache[..tail_hash_count]
                .iter()
                .find(|&&(k, _)| k == len - 1)
            {
                Some(&(_, h)) => h,
                None => {
                    let h = hash_tail64(target_msg.content.as_bytes());
                    if tail_hash_count < tail_hash_cache.len() {
                        tail_hash_cache[tail_hash_count] = (len - 1, h);
                        tail_hash_count += 1;
                    }
                    h
                }
            };
            if entry.tail_content_hash != tail_hash {
                continue;
            }
            let last_cached = entry.messages.last().expect("len > 0");
            if !same_message(&last_cached.message, target_msg) {
                continue;
            }
            if key_hash.is_some_and(|hash| entry.key_hash != hash) {
                continue;
            }
            if !verified_key.is_some_and(|verified| Arc::ptr_eq(verified, &entry.key)) {
                if entry.key.as_ref() != key {
                    key_hash.get_or_insert_with(|| hash_render_key(key));
                    continue;
                }
                verified_key = Some(&entry.key);
                key_hash = Some(entry.key_hash);
            }
            if !entry
                .messages
                .all_prefix_match_rev(&messages[..len - 1], |a, b| same_message(&a.message, b))
            {
                continue;
            }
            if is_exact {
                return Some((slot, true));
            }
            best = Some(slot);
            best_len = len;
            if !allow_exact && best_len + 1 == messages.len() {
                break;
            }
        }
        best.map(|slot| (slot, false))
    }

    /// Raw-JSON mirror of [`Self::render_lookup_index`], probing
    /// `render_indices.by_tail` in O(1) per descending candidate length when
    /// `render.len() > 32`, with exact fallback for rare multi-part array
    /// content messages whose normalized tail string is not directly borrowable.
    pub(super) fn render_lookup_raw_index(
        &self,
        raw_messages: &[serde_json::Value],
        key: &RenderKey<'_>,
        allow_exact: bool,
        normalise_replies: bool,
    ) -> Option<(SlotId, bool)> {
        if self.render.is_empty() || raw_messages.is_empty() {
            return None;
        }
        let mut key_hash: Option<u64> = None;
        let mut verified_key: Option<&Arc<RenderKey<'static>>> = None;

        if self.render.len() > 32 {
            let max_len = if allow_exact {
                raw_messages.len()
            } else {
                raw_messages.len().saturating_sub(1)
            };
            for len in (1..=max_len).rev() {
                let is_exact = allow_exact && len == raw_messages.len();
                let target_raw = &raw_messages[len - 1];
                let mut check_slot = |slot: SlotId| -> bool {
                    let entry = self.render.slot(slot);
                    if entry.msg_len != len {
                        return false;
                    }
                    if !is_exact
                        && entry.has_tool_history
                        && !raw_match::raw_suffix_continues_tool_history(&raw_messages[len..])
                    {
                        return false;
                    }
                    let last_cached = entry.messages.last().expect("len > 0");
                    if !raw_match::raw_matches_cached(target_raw, last_cached, normalise_replies) {
                        return false;
                    }
                    if key_hash.is_some_and(|hash| entry.key_hash != hash) {
                        return false;
                    }
                    if !verified_key.is_some_and(|verified| Arc::ptr_eq(verified, &entry.key)) {
                        if entry.key.as_ref() != key {
                            key_hash.get_or_insert_with(|| hash_render_key(key));
                            return false;
                        }
                        verified_key = Some(&entry.key);
                        key_hash = Some(entry.key_hash);
                    }
                    entry
                        .messages
                        .all_prefix_match_rev(&raw_messages[..len - 1], |cached, raw| {
                            raw_match::raw_matches_cached(raw, cached, normalise_replies)
                        })
                };
                if let Some(s) = raw_match::raw_tail_content_str(target_raw, normalise_replies) {
                    let tail_key = (s.len(), hash_tail64(s.as_bytes()));
                    if let Some(bucket) = self.render_indices.by_tail.get(&tail_key) {
                        for &slot in bucket.as_slice() {
                            if check_slot(slot) {
                                return Some((slot, is_exact));
                            }
                        }
                    }
                } else {
                    for (slot, entry) in self.render.iter_slots() {
                        if entry.msg_len == len && check_slot(slot) {
                            return Some((slot, is_exact));
                        }
                    }
                }
            }
            return None;
        }

        let mut best: Option<SlotId> = None;
        let mut best_len = 0usize;
        let mut tail_hash_cache: [(usize, Option<(usize, u64)>); 8] = [(usize::MAX, None); 8];
        let mut tail_hash_count = 0usize;
        for (slot, entry) in self.render.iter_slots() {
            let len = entry.msg_len;
            let is_exact = allow_exact && len == raw_messages.len();
            if len == 0 || (!is_exact && (len >= raw_messages.len() || len <= best_len)) {
                continue;
            }
            if !is_exact
                && entry.has_tool_history
                && !raw_match::raw_suffix_continues_tool_history(&raw_messages[len..])
            {
                continue;
            }
            let target_raw = &raw_messages[len - 1];
            let cached_tail = match tail_hash_cache[..tail_hash_count]
                .iter()
                .find(|&&(k, _)| k == len - 1)
            {
                Some(&(_, v)) => v,
                None => {
                    let v = raw_match::raw_tail_content_str(target_raw, normalise_replies)
                        .map(|s| (s.len(), hash_tail64(s.as_bytes())));
                    if tail_hash_count < tail_hash_cache.len() {
                        tail_hash_cache[tail_hash_count] = (len - 1, v);
                        tail_hash_count += 1;
                    }
                    v
                }
            };
            if let Some((tail_len, tail_hash)) = cached_tail {
                if entry.tail_content_len != tail_len || entry.tail_content_hash != tail_hash {
                    continue;
                }
            }
            let last_cached = entry.messages.last().expect("len > 0");
            if !raw_match::raw_matches_cached(target_raw, last_cached, normalise_replies) {
                continue;
            }
            if key_hash.is_some_and(|hash| entry.key_hash != hash) {
                continue;
            }
            if !verified_key.is_some_and(|verified| Arc::ptr_eq(verified, &entry.key)) {
                if entry.key.as_ref() != key {
                    key_hash.get_or_insert_with(|| hash_render_key(key));
                    continue;
                }
                verified_key = Some(&entry.key);
                key_hash = Some(entry.key_hash);
            }
            if !entry
                .messages
                .all_prefix_match_rev(&raw_messages[..len - 1], |cached, raw| {
                    raw_match::raw_matches_cached(raw, cached, normalise_replies)
                })
            {
                continue;
            }
            if is_exact {
                return Some((slot, true));
            }
            best = Some(slot);
            best_len = len;
            if !allow_exact && best_len + 1 == raw_messages.len() {
                break;
            }
        }
        best.map(|slot| (slot, false))
    }

    #[cfg(test)]
    pub(super) fn clear_entries_for_test(&mut self) {
        self.entries.clear();
        self.entry_indices.clear();
        self.entries_bytes = 0;
        self.entries_protected = 0;
        self.entries_protected_bytes = 0;
    }

    #[cfg(test)]
    pub(super) fn assert_slru_invariants(&self) {
        self.entries.assert_links_valid();
        self.render.assert_links_valid();
        assert_eq!(self.entries.prot_len(), self.entries_protected);
        assert_eq!(
            self.entries.len(),
            self.entries.prot_len() + self.entries.prob_len()
        );
        let mut prev_seq = u64::MAX;
        for e in self.entries.iter_prot() {
            assert!(e.protected, "protected list entry must have protected=true");
            if self.insertions < u64::MAX {
                assert!(
                    e.front_seq < prev_seq,
                    "entries.prot front_seq must be strictly decreasing"
                );
                prev_seq = e.front_seq;
            }
        }
        let mut prev_seq = u64::MAX;
        for e in self.entries.iter_prob() {
            assert!(
                !e.protected,
                "probationary list entry must have protected=false"
            );
            if self.insertions < u64::MAX {
                assert!(
                    e.front_seq < prev_seq,
                    "entries.prob front_seq must be strictly decreasing"
                );
                prev_seq = e.front_seq;
            }
        }
        assert_eq!(
            self.entries_bytes,
            self.entries.iter().map(|e| e.bytes).sum::<usize>()
        );
        assert_eq!(
            self.entries_protected_bytes,
            self.entries.iter_prot().map(|e| e.bytes).sum::<usize>()
        );

        // Secondary token-entry indices must match live slab 1-to-1.
        assert_eq!(self.entry_indices.by_ids_ptr.len(), self.entries.len());
        let tail_count: usize = self
            .entry_indices
            .by_ids_tail
            .values()
            .map(|b| b.as_slice().len())
            .sum();
        assert_eq!(tail_count, self.entries.len());
        let mut plain_count = 0usize;
        let mut supersede_count = 0usize;
        for (slot, e) in self.entries.iter_slots() {
            assert_eq!(
                self.entry_indices
                    .by_ids_ptr
                    .get(&(Arc::as_ptr(&e.ids) as usize)),
                Some(&slot)
            );
            assert!(self
                .entry_indices
                .by_ids_tail
                .get(&(e.ids.len(), e.ids_tail_hash))
                .is_some_and(|b| b.as_slice().contains(&slot)));
            if e.plain_added {
                plain_count += 1;
                assert!(self
                    .entry_indices
                    .by_plain_tail
                    .get(&(e.text.len(), e.full_tail_hash))
                    .is_some_and(|b| b.as_slice().contains(&slot)));
            } else if e.supersede_cut > 0 {
                supersede_count += 1;
                assert!(self
                    .entry_indices
                    .by_supersede
                    .get(&(e.supersede_cut, e.supersede_tail_hash))
                    .is_some_and(|b| b.as_slice().contains(&slot)));
            }
        }
        assert_eq!(
            self.entry_indices
                .by_plain_tail
                .values()
                .map(|b| b.as_slice().len())
                .sum::<usize>(),
            plain_count
        );
        assert_eq!(
            self.entry_indices
                .by_supersede
                .values()
                .map(|b| b.as_slice().len())
                .sum::<usize>(),
            supersede_count
        );

        assert_eq!(self.render.prot_len(), self.render_protected);
        assert_eq!(
            self.render.len(),
            self.render.prot_len() + self.render.prob_len()
        );
        for r in self.render.iter_prot() {
            assert!(r.protected, "render.prot entry must have protected=true");
        }
        for r in self.render.iter_prob() {
            assert!(!r.protected, "render.prob entry must have protected=false");
        }
        assert_eq!(
            self.render_bytes,
            self.render.iter().map(|e| e.bytes).sum::<usize>()
        );
        assert_eq!(
            self.render_protected_bytes,
            self.render.iter_prot().map(|e| e.bytes).sum::<usize>()
        );

        // Secondary render indices must match live slab 1-to-1.
        assert_eq!(self.render_indices.by_prefix_ptr.len(), self.render.len());
        assert_eq!(
            self.render_indices
                .by_tail
                .values()
                .map(|b| b.as_slice().len())
                .sum::<usize>(),
            self.render.len()
        );
        for (slot, r) in self.render.iter_slots() {
            assert_eq!(
                self.render_indices
                    .by_prefix_ptr
                    .get(&(Arc::as_ptr(&r.prefix) as usize)),
                Some(&slot)
            );
            assert!(self
                .render_indices
                .by_tail
                .get(&(r.tail_content_len, r.tail_content_hash))
                .is_some_and(|b| b.as_slice().contains(&slot)));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::Arc;
    use std::time::Instant;

    use ember_core::dsml::BUILTIN_ASSISTANT_MARKER;
    use ember_core::{Message, Tokenizer};

    use super::super::{
        PromptTokenCache, RenderKey, RenderLookup, RenderStore, RenderTools, MAX_BYTES,
        RENDER_BYTES,
    };
    use super::{slru_protected_entry_cap, SlruRing};

    fn tokenizer() -> Tokenizer {
        let zst = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../fixtures/deepseek-recipe/tokenizer.json.zst"),
        )
        .expect("read tokenizer fixture");
        let json = zstd::stream::decode_all(&zst[..]).expect("decompress tokenizer fixture");
        Tokenizer::from_json(&json).expect("recipe tokenizer")
    }

    fn turn_prompt(tag: &str, turns: usize) -> (String, Vec<Range<usize>>, usize) {
        let mut text = String::new();
        let mut ranges = Vec::new();
        let push_special = |text: &mut String, ranges: &mut Vec<Range<usize>>, tok: &str| {
            let s = text.len();
            text.push_str(tok);
            ranges.push(s..text.len());
        };
        push_special(&mut text, &mut ranges, "<｜begin▁of▁sentence｜>");
        text.push_str(&format!(
            "<｜System｜>Session {tag} coding-agent prompt.\n\n"
        ));
        for t in 0..turns {
            push_special(&mut text, &mut ranges, "<｜User｜>");
            text.push_str(&format!(
                "Turn {t} for {tag}: verify prefix cache continuity across churn.\n"
            ));
            if t + 1 < turns {
                push_special(&mut text, &mut ranges, BUILTIN_ASSISTANT_MARKER);
                text.push_str(&format!("Ack turn {t} for {tag}.\n"));
            }
        }
        push_special(&mut text, &mut ranges, BUILTIN_ASSISTANT_MARKER);
        let boundary = text.len();
        push_special(&mut text, &mut ranges, "<think>");
        (text, ranges, boundary)
    }

    fn render_key() -> RenderKey<'static> {
        RenderKey {
            thinking: true,
            drop_thinking: false,
            effort: None,
            tool_choice_required: false,
            response_format: None,
            tools: RenderTools::Borrowed(&[]),
        }
    }

    fn render_turn(messages: &[Message]) -> ember_core::dsml::RenderedPrompt {
        let mut text = String::new();
        let mut special_ranges = Vec::new();
        let push_special = |text: &mut String, ranges: &mut Vec<Range<usize>>, tok: &str| {
            let s = text.len();
            text.push_str(tok);
            ranges.push(s..text.len());
        };
        push_special(&mut text, &mut special_ranges, "<｜begin▁of▁sentence｜>");
        for m in messages {
            match m.role.as_str() {
                "system" => {
                    text.push_str("<｜System｜>");
                    text.push_str(&m.content);
                }
                "user" => {
                    push_special(&mut text, &mut special_ranges, "<｜User｜>");
                    text.push_str(&m.content);
                }
                _ => {
                    push_special(&mut text, &mut special_ranges, BUILTIN_ASSISTANT_MARKER);
                    text.push_str(&m.content);
                }
            }
        }
        push_special(&mut text, &mut special_ranges, BUILTIN_ASSISTANT_MARKER);
        let replay_end = text.len();
        push_special(&mut text, &mut special_ranges, "<think>");
        ember_core::dsml::RenderedPrompt {
            text,
            special_ranges,
            replay_end: Some(replay_end),
            leading_system_end: None,
            shared_context_end: None,
            continues_marker: false,
        }
    }

    #[test]
    fn token_and_render_rings_protect_continuations_under_continuous_cold_churn() {
        let tok = tokenizer();
        let mut cache = PromptTokenCache::with_limits(16, MAX_BYTES);
        cache.render_max_entries = 16;
        cache.render_max_bytes = RENDER_BYTES;

        // 1. Seed 8 returning multi-turn sessions (Turn 0 -> Turn 1 continuation
        //    promotes both `entries` and `render` into the protected tier).
        let key = render_key();
        let mut warm_render_weaks = Vec::new();
        let mut warm_turn1_prompts = Vec::new();
        let mut warm_turn1_msgs = Vec::new();
        for s in 0..8usize {
            let tag = format!("warm-{s:02}");
            let (p0, r0, b0) = turn_prompt(&tag, 1);
            let _ = cache.encode(&tok, p0, r0, b0).expect("warm t0 encode");
            let (p1, r1, b1) = turn_prompt(&tag, 2);
            let _ = cache
                .encode(&tok, p1.clone(), r1.clone(), b1)
                .expect("warm t1 encode");
            warm_turn1_prompts.push((tag.clone(), p1, r1, b1));

            let m0 = vec![
                Message::system(format!("System {tag}")),
                Message::user(format!("Task {tag} turn 0")),
            ];
            let ren0 = render_turn(&m0);
            let _ = cache
                .store_render(m0.clone(), RenderStore::Full(key.clone()), m0.len(), &ren0)
                .expect("store warm render t0");

            let m1 = vec![
                Message::system(format!("System {tag}")),
                Message::user(format!("Task {tag} turn 0")),
                Message::assistant("Done."),
                Message::user(format!("Task {tag} turn 1")),
            ];
            let ren1 = render_turn(&m1);
            let stored1 = {
                let RenderLookup::Prefix(hit) = cache.render_lookup(&m1, &key, true) else {
                    panic!("warm render t1 must hit t0 prefix");
                };
                cache
                    .store_render(m1.clone(), RenderStore::Continued(&hit), m1.len(), &ren1)
                    .expect("store warm render t1")
            };
            warm_render_weaks.push(Arc::downgrade(&stored1));
            warm_turn1_msgs.push(m1);
        }
        assert_eq!(cache.entries_protected, 8);
        assert_eq!(cache.render_protected, 8);
        cache.assert_slru_invariants();

        // 2. Flood with 64 unique one-shot cold Turn-0 arrivals (4x ring capacity).
        for c in 0..64usize {
            let tag = format!("cold-churn-{c:04}");
            let (p0, r0, b0) = turn_prompt(&tag, 1);
            let _ = cache.encode(&tok, p0, r0, b0).expect("cold encode");
            let m0 = vec![
                Message::system(format!("Unique cold system {tag}")),
                Message::user(format!("One-shot task {tag}")),
            ];
            let ren0 = render_turn(&m0);
            let m0_len = m0.len();
            let _ = cache
                .store_render(m0, RenderStore::Full(key.clone()), m0_len, &ren0)
                .expect("store cold render");
        }
        cache.assert_slru_invariants();

        // Every `RawRenderHandle::Dsml` weak handle into the 8 returning sessions
        // must still be live (`strong_count() > 0`) after 4x cold churn.
        let live_weak = warm_render_weaks
            .iter()
            .filter(|w| w.strong_count() > 0)
            .count();
        assert_eq!(
            live_weak, 8,
            "all 8 protected render prefixes (and RawRenderHandle weak handles) must survive cold churn"
        );

        // Returning Turn-2 token encodings and render lookups must hit 8/8 with 0 misses.
        let before = cache.stats();
        for (i, (tag, _, _, _)) in warm_turn1_prompts.iter().enumerate() {
            let (p2, r2, b2) = turn_prompt(tag, 3);
            let _ = cache.encode(&tok, p2, r2, b2).expect("warm t2 encode");
            let mut m2 = warm_turn1_msgs[i].clone();
            m2.push(Message::assistant("Next."));
            m2.push(Message::user("Turn 2"));
            assert!(
                matches!(
                    cache.render_lookup(&m2, &key, true),
                    RenderLookup::Prefix(_)
                ),
                "returning session {i} render prefix must survive cold churn"
            );
        }
        let after = cache.stats();
        assert_eq!(
            after.hits - before.hits,
            8,
            "all 8 returning sessions must hit the protected token ring"
        );
        assert_eq!(
            after.misses - before.misses,
            0,
            "zero full re-encodes for returning sessions after 4x cold churn"
        );

        // 3. Protected cap (75% = 12 of 16) prevents ossification when 16 new
        //    multi-turn sessions supersede the original 8.
        for s in 0..16usize {
            let tag = format!("newer-warm-{s:02}");
            let (p0, r0, b0) = turn_prompt(&tag, 1);
            let _ = cache.encode(&tok, p0, r0, b0).expect("newer t0");
            let (p1, r1, b1) = turn_prompt(&tag, 2);
            let _ = cache.encode(&tok, p1, r1, b1).expect("newer t1");
        }
        assert!(
            cache.entries_protected <= 12,
            "protected entries must remain bounded at 75% cap ({} <= 12)",
            cache.entries_protected
        );
        cache.assert_slru_invariants();
    }

    #[test]
    fn small_slru_caches_retain_protection_for_caps_one_through_three() {
        assert_eq!(slru_protected_entry_cap(0), 0);
        assert_eq!(slru_protected_entry_cap(1), 1);
        assert_eq!(slru_protected_entry_cap(2), 1);
        assert_eq!(slru_protected_entry_cap(3), 2);
        assert_eq!(slru_protected_entry_cap(4), 3);

        let tok = tokenizer();
        let key = render_key();

        for cap in [1usize, 2, 3] {
            let mut cache = PromptTokenCache::with_limits(cap, MAX_BYTES);
            cache.render_max_entries = cap;
            cache.render_max_bytes = RENDER_BYTES;

            // Promote one returning session in both token and render rings.
            let (p0, r0, b0) = turn_prompt("tiny-warm", 1);
            let _ = cache.encode(&tok, p0, r0, b0).expect("t0");
            let (p1, r1, b1) = turn_prompt("tiny-warm", 2);
            let _ = cache.encode(&tok, p1, r1, b1).expect("t1");

            let m0 = vec![
                Message::system("System tiny-warm".to_owned()),
                Message::user("Turn 0".to_owned()),
            ];
            let ren0 = render_turn(&m0);
            let _ = cache
                .store_render(m0.clone(), RenderStore::Full(key.clone()), m0.len(), &ren0)
                .expect("store t0");
            let m1 = vec![
                Message::system("System tiny-warm".to_owned()),
                Message::user("Turn 0".to_owned()),
                Message::assistant("Ok.".to_owned()),
                Message::user("Turn 1".to_owned()),
            ];
            let ren1 = render_turn(&m1);
            let stored1 = {
                let RenderLookup::Prefix(hit) = cache.render_lookup(&m1, &key, true) else {
                    panic!("cap={cap}: warm t1 must hit t0 render");
                };
                cache
                    .store_render(m1.clone(), RenderStore::Continued(&hit), m1.len(), &ren1)
                    .expect("store t1")
            };
            let weak1 = Arc::downgrade(&stored1);
            assert_eq!(
                cache.entries_protected, 1,
                "cap={cap}: promoted token entry must stay protected"
            );
            assert_eq!(
                cache.render_protected, 1,
                "cap={cap}: promoted render entry must stay protected"
            );
            cache.assert_slru_invariants();

            // For cap >= 2, continuous cold churn rotates solely inside the
            // probationary slot(s) and must never evict the protected session.
            if cap >= 2 {
                for c in 0..8usize {
                    let tag = format!("tiny-cold-{c}");
                    let (cp, cr, cb) = turn_prompt(&tag, 1);
                    let _ = cache.encode(&tok, cp, cr, cb).expect("cold encode");
                    let cm = vec![
                        Message::system(format!("Cold {tag}")),
                        Message::user(format!("One-shot {tag}")),
                    ];
                    let cren = render_turn(&cm);
                    let cm_len = cm.len();
                    let _ = cache
                        .store_render(cm, RenderStore::Full(key.clone()), cm_len, &cren)
                        .expect("cold render");
                }
                assert!(
                    weak1.strong_count() > 0,
                    "cap={cap}: protected render entry must survive cold churn"
                );
                let before = cache.stats();
                let (p2, r2, b2) = turn_prompt("tiny-warm", 3);
                let _ = cache.encode(&tok, p2, r2, b2).expect("warm t2");
                let after = cache.stats();
                assert_eq!(
                    after.hits - before.hits,
                    1,
                    "cap={cap}: protected token entry must survive cold churn"
                );
                assert_eq!(after.misses - before.misses, 0);
                cache.assert_slru_invariants();
            }
        }
    }

    #[test]
    fn slru_ring_and_recent_seq_match_reference_oracle_under_randomized_ops() {
        #[derive(Clone)]
        struct Item {
            id: u64,
            protected: bool,
            front_seq: u64,
        }

        const CAP: usize = 16;
        let prot_cap = slru_protected_entry_cap(CAP);
        let mut ring: SlruRing<Item> = SlruRing::new();
        let mut ref_prot: Vec<Item> = Vec::new();
        let mut ref_prob: Vec<Item> = Vec::new();
        let mut seq = 0u64;
        let mut next_id = 1u64;
        let mut rng = 0x51a7_cafe_1234_5678u64;
        let mut next_rng = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..2_000usize {
            let op = next_rng() % 10;
            match op {
                0..=3 => {
                    // Cold probationary insert (evicting O(1) if full).
                    if ring.len() >= CAP {
                        let got = ring.pop_lru().map(|(_, i)| i.id);
                        let exp = ref_prob.pop().or_else(|| ref_prot.pop()).map(|i| i.id);
                        assert_eq!(got, exp, "step {step}: cold pop_lru mismatch");
                    }
                    seq += 1;
                    let item = Item {
                        id: next_id,
                        protected: false,
                        front_seq: seq,
                    };
                    next_id += 1;
                    ring.push_front(item.clone(), false);
                    ref_prob.insert(0, item);
                }
                4..=5 => {
                    // Protected insert + tail demotion if over 75% cap.
                    if ring.len() >= CAP {
                        let got = ring.pop_lru().map(|(_, i)| i.id);
                        let exp = ref_prob.pop().or_else(|| ref_prot.pop()).map(|i| i.id);
                        assert_eq!(got, exp, "step {step}: prot pop_lru mismatch");
                    }
                    seq += 1;
                    let item = Item {
                        id: next_id,
                        protected: true,
                        front_seq: seq,
                    };
                    next_id += 1;
                    ring.push_front(item.clone(), true);
                    ref_prot.insert(0, item);
                    while ring.prot_len() > prot_cap {
                        let mut d = ring.pop_protected_tail().unwrap();
                        let mut rd = ref_prot.pop().unwrap();
                        assert_eq!(d.id, rd.id, "step {step}: demote victim mismatch");
                        seq += 1;
                        d.protected = false;
                        d.front_seq = seq;
                        rd.protected = false;
                        rd.front_seq = seq;
                        ring.push_probationary_front(d);
                        ref_prob.insert(0, rd);
                    }
                }
                6..=7 => {
                    // Promote random existing index to protected front.
                    if !ring.is_empty() {
                        let idx = (next_rng() as usize) % ring.len();
                        let mut item = ring.remove(idx);
                        let mut ritem = if idx < ref_prot.len() {
                            ref_prot.remove(idx)
                        } else {
                            ref_prob.remove(idx - ref_prot.len())
                        };
                        assert_eq!(item.id, ritem.id, "step {step}: promote index mismatch");
                        seq += 1;
                        item.protected = true;
                        item.front_seq = seq;
                        ritem.protected = true;
                        ritem.front_seq = seq;
                        ring.push_front(item, true);
                        ref_prot.insert(0, ritem);
                        while ring.prot_len() > prot_cap {
                            let mut d = ring.pop_protected_tail().unwrap();
                            let mut rd = ref_prot.pop().unwrap();
                            assert_eq!(d.id, rd.id);
                            seq += 1;
                            d.protected = false;
                            d.front_seq = seq;
                            rd.protected = false;
                            rd.front_seq = seq;
                            ring.push_probationary_front(d);
                            ref_prob.insert(0, rd);
                        }
                    }
                }
                8 => {
                    // Remove random existing index.
                    if !ring.is_empty() {
                        let idx = (next_rng() as usize) % ring.len();
                        let a = ring.remove(idx).id;
                        let b = if idx < ref_prot.len() {
                            ref_prot.remove(idx).id
                        } else {
                            ref_prob.remove(idx - ref_prot.len()).id
                        };
                        assert_eq!(a, b, "step {step}: remove mismatch");
                    }
                }
                _ => {
                    // Pop LRU directly.
                    let a = ring.pop_lru().map(|(_, i)| i.id);
                    let b = ref_prob.pop().or_else(|| ref_prot.pop()).map(|i| i.id);
                    assert_eq!(a, b, "step {step}: direct pop_lru mismatch");
                }
            }

            // Assert exact tier order parity.
            let got_ids: Vec<u64> = ring.iter().map(|i| i.id).collect();
            let exp_ids: Vec<u64> = ref_prot
                .iter()
                .chain(ref_prob.iter())
                .map(|i| i.id)
                .collect();
            assert_eq!(got_ids, exp_ids, "step {step}: ring order mismatch");
            assert_eq!(ring.prot_len(), ref_prot.len());
            assert_eq!(ring.prob_len(), ref_prob.len());

            // Assert `take_while(front_seq > cutoff)` across both tiers finds the
            // exact same set of entries as an exhaustive scan for arbitrary cutoffs.
            let cutoff = seq.saturating_sub(next_rng() % 12);
            let fast_recent: Vec<u64> = ring
                .iter_prot()
                .take_while(|i| i.front_seq > cutoff)
                .chain(ring.iter_prob().take_while(|i| i.front_seq > cutoff))
                .map(|i| i.id)
                .collect();
            let full_recent: Vec<u64> = ring
                .iter()
                .filter(|i| i.front_seq > cutoff)
                .map(|i| i.id)
                .collect();
            assert_eq!(
                fast_recent, full_recent,
                "step {step}: recent_since take_while must match full scan for cutoff={cutoff}"
            );
        }
    }

    #[test]
    #[ignore = "CPU release microbenchmark: PromptTokenCache token+render ring survival under continuous cold churn"]
    fn bench_prompt_token_cache_churn_survival() {
        const CAP: usize = 64;
        const WARM: usize = 32;
        const COLD_FLOOD: usize = 256;

        let tok = tokenizer();
        let key = render_key();
        let mut cache = PromptTokenCache::with_limits(CAP, MAX_BYTES);
        cache.render_max_entries = CAP;
        cache.render_max_bytes = RENDER_BYTES;

        let mut warm_weaks = Vec::with_capacity(WARM);
        let mut warm_tags = Vec::with_capacity(WARM);
        let mut warm_msgs = Vec::with_capacity(WARM);
        for s in 0..WARM {
            let tag = format!("ret-{s:03}");
            let (p0, r0, b0) = turn_prompt(&tag, 1);
            let _ = cache.encode(&tok, p0, r0, b0).unwrap();
            let (p1, r1, b1) = turn_prompt(&tag, 2);
            let _ = cache.encode(&tok, p1, r1, b1).unwrap();

            let m0 = vec![
                Message::system(format!("Returning system {tag}")),
                Message::user(format!("Turn 0 for {tag}")),
            ];
            let ren0 = render_turn(&m0);
            let m0_len = m0.len();
            let _ = cache
                .store_render(m0, RenderStore::Full(key.clone()), m0_len, &ren0)
                .unwrap();
            let m1 = vec![
                Message::system(format!("Returning system {tag}")),
                Message::user(format!("Turn 0 for {tag}")),
                Message::assistant("Ok."),
                Message::user(format!("Turn 1 for {tag}")),
            ];
            let ren1 = render_turn(&m1);
            let stored = {
                let RenderLookup::Prefix(hit) = cache.render_lookup(&m1, &key, true) else {
                    panic!("expected prefix hit");
                };
                cache
                    .store_render(m1.clone(), RenderStore::Continued(&hit), m1.len(), &ren1)
                    .unwrap()
            };
            warm_weaks.push(Arc::downgrade(&stored));
            warm_tags.push(tag);
            warm_msgs.push(m1);
        }

        let t_cold = Instant::now();
        for c in 0..COLD_FLOOD {
            let tag = format!("cold-{c:04}");
            let (p0, r0, b0) = turn_prompt(&tag, 1);
            let _ = cache.encode(&tok, p0, r0, b0).unwrap();
            let m0 = vec![
                Message::system(format!("Cold system {tag}")),
                Message::user(format!("Cold one-shot {tag}")),
            ];
            let ren0 = render_turn(&m0);
            let m0_len = m0.len();
            let _ = cache
                .store_render(m0, RenderStore::Full(key.clone()), m0_len, &ren0)
                .unwrap();
        }
        let cold_us = t_cold.elapsed().as_secs_f64() * 1e6 / COLD_FLOOD as f64;

        let weak_live = warm_weaks.iter().filter(|w| w.strong_count() > 0).count();
        let before = cache.stats();
        let mut render_hits = 0usize;
        let t_ret = Instant::now();
        for (i, tag) in warm_tags.iter().enumerate() {
            let (p2, r2, b2) = turn_prompt(tag, 3);
            let _ = cache.encode(&tok, p2, r2, b2).unwrap();
            let mut m2 = warm_msgs[i].clone();
            m2.push(Message::assistant("Ack."));
            m2.push(Message::user("Turn 2"));
            if matches!(
                cache.render_lookup(&m2, &key, true),
                RenderLookup::Prefix(_)
            ) {
                render_hits += 1;
            }
        }
        let ret_us = t_ret.elapsed().as_secs_f64() * 1e6 / WARM as f64;
        let after = cache.stats();
        let token_hits = after.hits - before.hits;
        let token_misses = after.misses - before.misses;
        assert_eq!(weak_live, WARM);
        assert_eq!(render_hits, WARM);
        assert_eq!(token_hits, WARM as u64);
        assert_eq!(token_misses, 0);
        cache.assert_slru_invariants();
        println!(
            "EMBER_BENCH_PTC_CHURN cap={CAP} warm={WARM} cold_flood={COLD_FLOOD} \
             weak_handles_live={weak_live}/{WARM} render_hits={render_hits}/{WARM} \
             token_hits={token_hits}/{WARM} token_misses={token_misses} \
             cold_us_per_req={cold_us:.1} returning_us_per_req={ret_us:.1}"
        );
    }

    /// Interleaved A/B CPU release microbenchmark comparing the previous O(N)
    /// single-`Vec` `rposition(!protected) + Vec::remove + Vec::insert(0)` cold
    /// eviction/insert path against the O(1) two-deque [`SlruRing`] across
    /// `cap = 256, 1024, 4096` with 50% protected returning sessions.
    #[test]
    #[ignore = "CPU release A/B microbenchmark: O(N) Vec scan+remove vs O(1) SlruRing cold churn"]
    fn bench_slru_ring_o1_vs_vec_scan_evict_ab() {
        #[derive(Clone)]
        struct Slot {
            id: u64,
            protected: bool,
            // ~224 bytes, matching `Entry`/`RenderEntry` inline footprint so
            // `memmove` costs reflect real cache-ring shifts.
            _pad: [u64; 26],
        }

        const CHURN_ITERS: usize = 20_000;
        const ROUNDS: usize = 3;

        for cap in [256usize, 1024, 4096] {
            let warm = cap / 2;
            let mut old_ns = Vec::with_capacity(ROUNDS);
            let mut new_ns = Vec::with_capacity(ROUNDS);

            for round in 0..ROUNDS {
                let run_old = || -> (f64, u64) {
                    let mut v: Vec<Slot> = Vec::with_capacity(cap);
                    for i in 0..warm {
                        v.insert(
                            0,
                            Slot {
                                id: i as u64,
                                protected: true,
                                _pad: [i as u64; 26],
                            },
                        );
                    }
                    for i in warm..cap {
                        v.insert(
                            0,
                            Slot {
                                id: i as u64,
                                protected: false,
                                _pad: [i as u64; 26],
                            },
                        );
                    }
                    let t0 = Instant::now();
                    let mut sink = 0u64;
                    for c in 0..CHURN_ITERS {
                        let victim = v.iter().rposition(|e| !e.protected).unwrap_or(v.len() - 1);
                        let evicted = v.remove(victim);
                        sink ^= evicted.id;
                        v.insert(
                            0,
                            Slot {
                                id: (cap + c) as u64,
                                protected: false,
                                _pad: [c as u64; 26],
                            },
                        );
                    }
                    let ns = t0.elapsed().as_nanos() as f64 / CHURN_ITERS as f64;
                    assert_eq!(v.iter().filter(|e| e.protected).count(), warm);
                    (ns, sink)
                };

                let run_new = || -> (f64, u64) {
                    let mut r: SlruRing<Slot> = SlruRing::new();
                    for i in 0..warm {
                        r.push_front(
                            Slot {
                                id: i as u64,
                                protected: true,
                                _pad: [i as u64; 26],
                            },
                            true,
                        );
                    }
                    for i in warm..cap {
                        r.push_front(
                            Slot {
                                id: i as u64,
                                protected: false,
                                _pad: [i as u64; 26],
                            },
                            false,
                        );
                    }
                    let t0 = Instant::now();
                    let mut sink = 0u64;
                    for c in 0..CHURN_ITERS {
                        let (_, evicted) = r.pop_lru().unwrap();
                        sink ^= evicted.id;
                        r.push_front(
                            Slot {
                                id: (cap + c) as u64,
                                protected: false,
                                _pad: [c as u64; 26],
                            },
                            false,
                        );
                    }
                    let ns = t0.elapsed().as_nanos() as f64 / CHURN_ITERS as f64;
                    assert_eq!(r.prot_len(), warm);
                    (ns, sink)
                };

                // Alternate A/B and B/A order across rounds.
                let ((o, so), (n, sn)) = if round % 2 == 0 {
                    (run_old(), run_new())
                } else {
                    let n = run_new();
                    let o = run_old();
                    (o, n)
                };
                assert_eq!(so, sn, "eviction victim sequence must match bit-for-bit");
                old_ns.push(o);
                new_ns.push(n);
            }
            old_ns.sort_by(f64::total_cmp);
            new_ns.sort_by(f64::total_cmp);
            let old_med = old_ns[ROUNDS / 2];
            let new_med = new_ns[ROUNDS / 2];
            println!(
                "EMBER_BENCH_SLRU_O1_EVICT cap={cap} warm={warm} iters={CHURN_ITERS} \
                 old_vec_med_ns={old_med:.1} new_slru_med_ns={new_med:.1} \
                 speedup={:.1}x old_runs={old_ns:.1?} new_runs={new_ns:.1?}",
                old_med / new_med.max(0.001)
            );
        }
    }

    #[test]
    fn promote_render_and_entry_return_exact_index_including_zero_cap() {
        let tok = tokenizer();
        let key = render_key();
        let mut cache = PromptTokenCache::with_limits(8, MAX_BYTES);
        cache.render_max_entries = 8;
        cache.render_max_bytes = RENDER_BYTES;

        // Seed 1 protected entry (via 2-turn continuation) and 2 probationary entries.
        let (p0, r0, b0) = turn_prompt("prot-s", 1);
        let _ = cache.encode(&tok, p0, r0, b0).unwrap();
        let (p1, r1, b1) = turn_prompt("prot-s", 2);
        let _ = cache.encode(&tok, p1, r1, b1).unwrap();
        let (c1, cr1, cb1) = turn_prompt("prob-a", 1);
        let enc_a = cache.encode(&tok, c1, cr1, cb1).unwrap();
        let (c2, cr2, cb2) = turn_prompt("prob-b", 1);
        let enc_b = cache.encode(&tok, c2, cr2, cb2).unwrap();
        assert_eq!(cache.entries.prot_len(), 1);
        assert_eq!(cache.entries.len(), 3);

        // Normal cap (>= 1): promoting probationary entry `prob-a` (index 2) keeps it at 0.
        let slot_a = cache.entries.slot_at(2).expect("slot 2");
        let promoted_a = cache.promote_entry(slot_a);
        assert_eq!(promoted_a, slot_a);
        assert_eq!(
            cache.entries.slot(promoted_a).ids.as_slice(),
            enc_a.0.as_slice()
        );
        assert!(cache.entries.slot(promoted_a).protected);
        assert_eq!(cache.entries[0].ids.as_slice(), enc_a.0.as_slice());

        // Zero cap (`cap_n == 0`): promoting probationary entry `prob-b` (index 2)
        // drains every protected entry tail-to-front into `prob` so `prot_len()`
        // drops to `0` and `prob-b` (demoted last) lands at `prob[0]` (logical
        // index `0`, never another entry's payload) while preserving its stable `SlotId`.
        cache.max_entries = 0;
        let slot_b = cache.entries.slot_at(2).expect("slot 2");
        let promoted_b = cache.promote_entry(slot_b);
        assert_eq!(promoted_b, slot_b);
        assert_eq!(cache.entries.prot_len(), 0);
        assert_eq!(
            cache.entries.slot(promoted_b).ids.as_slice(),
            enc_b.0.as_slice()
        );
        assert!(!cache.entries.slot(promoted_b).protected);
        assert_eq!(cache.entries[0].ids.as_slice(), enc_b.0.as_slice());

        // Same test on the render ring (`promote_render` + production `render_lookup`
        // exact-hit path under `render_max_entries == 0`).
        let m_alpha = vec![Message::system("Sys alpha"), Message::user("Turn 0 alpha")];
        let ren_alpha = render_turn(&m_alpha);
        let _ = cache
            .store_render(
                m_alpha.clone(),
                RenderStore::Full(key.clone()),
                m_alpha.len(),
                &ren_alpha,
            )
            .unwrap();
        let m_beta = vec![Message::system("Sys beta"), Message::user("Turn 0 beta")];
        let ren_beta = render_turn(&m_beta);
        let _ = cache
            .store_render(
                m_beta.clone(),
                RenderStore::Full(key.clone()),
                m_beta.len(),
                &ren_beta,
            )
            .unwrap();
        // Promote `alpha` (index 1) under normal cap so `prot` is non-empty.
        let r_slot_alpha = cache.render.slot_at(1).expect("render slot 1");
        let r_norm = cache.promote_render(r_slot_alpha);
        assert_eq!(r_norm, r_slot_alpha);
        assert_eq!(cache.render.slot(r_norm).reconstruct_prompt(), ren_alpha);
        assert_eq!(cache.render[0].reconstruct_prompt(), ren_alpha);

        // With `render_max_entries == 0` (`cap_n == 0`), exact `render_lookup` on
        // `m_beta` drains `prot` tail-to-front so `m_beta` lands at `prob[0]`
        // (logical index `0`) and returns `ren_beta` via `promote_render`.
        cache.render_max_entries = 0;
        match cache.render_lookup(&m_beta, &key, true) {
            RenderLookup::ExactRendered { rendered, .. } => {
                assert_eq!(rendered, ren_beta);
            }
            _ => panic!("expected ExactRendered for beta"),
        }
        assert_eq!(cache.render.prot_len(), 0);
        assert_eq!(cache.render[0].reconstruct_prompt(), ren_beta);
        cache.assert_slru_invariants();
    }

    #[test]
    fn indexed_render_lookup_and_raw_match_reference_above_threshold() {
        let tok = tokenizer();
        let key = render_key();
        let mut alt_key = render_key();
        alt_key.thinking = false;

        let mut cache = PromptTokenCache::with_limits(128, MAX_BYTES);
        cache.render_max_entries = 128;
        cache.render_max_bytes = RENDER_BYTES;

        // Populate 48 distinct sessions (> 32 threshold) to exercise all
        // secondary HashMap indices (`render_indices.by_tail`, `by_prefix_ptr`,
        // `entry_indices.by_ids_ptr`, `by_ids_tail`, `by_supersede`).
        let mut sessions = Vec::new();
        for s in 0..48usize {
            let m0 = vec![
                Message::system(format!("System prompt for session {s:03}")),
                Message::user(format!("Task {s:03}\n\nturn 0")),
            ];
            let ren0 = render_turn(&m0);
            let stored0 = cache
                .store_render(m0.clone(), RenderStore::Full(key.clone()), m0.len(), &ren0)
                .expect("store t0");
            let (ids0, replay0, lead0) = cache
                .encode_with_leading(
                    &tok,
                    ren0.text.clone(),
                    ren0.special_ranges.clone(),
                    ren0.replay_end.unwrap(),
                    ren0.leading_system_end,
                )
                .expect("encode t0");
            cache.attach_render_tokens(
                &stored0,
                super::super::ExactTokenized {
                    ids: Arc::clone(&ids0),
                    replay_tokens: replay0,
                    leading_system_tokens: lead0,
                    shared_context_tokens: Some(12),
                    continues_marker: false,
                    max_id: ids0.iter().copied().max().unwrap_or(0),
                },
            );
            sessions.push((m0, stored0, ids0));
        }
        cache.assert_slru_invariants();

        // 1. Exact lookup hits in O(1) via `render_indices.by_tail` and returns
        //    attached `ExactTokenized` with `shared_context_tokens == Some(12)`.
        for (s, (m0, prefix, ids0)) in sessions.iter().enumerate() {
            match cache.render_lookup(m0, &key, true) {
                RenderLookup::ExactTokenized(et) => {
                    assert!(Arc::ptr_eq(&et.ids, ids0), "session {s} exact ids");
                    assert_eq!(et.shared_context_tokens, Some(12));
                }
                _ => panic!("session {s} must hit ExactTokenized"),
            }
            // Different RenderKey must miss.
            assert!(matches!(
                cache.render_lookup(m0, &alt_key, true),
                RenderLookup::Miss
            ));
            // Prematched raw lookup via O(1) `by_prefix_ptr`.
            match cache.render_lookup_prematched(prefix, m0.len(), &[], &key, true) {
                super::super::RawRenderLookup::ExactTokenized { tokenized, .. } => {
                    assert!(Arc::ptr_eq(&tokenized.ids, ids0));
                }
                _ => panic!("session {s} prematched exact must hit"),
            }
        }
        cache.assert_slru_invariants();

        // 2. Multi-turn continuation lookup (appending `[assistant, user]`) via
        //    both `render_lookup` and `render_lookup_raw` (including multi-part
        //    array content fallback).
        let (m0, _, _) = &sessions[17];
        let mut m1 = m0.clone();
        m1.push(Message::assistant("Implemented."));
        m1.push(Message::user("Now add tests."));
        assert!(matches!(
            cache.render_lookup(&m1, &key, true),
            RenderLookup::Prefix(ref hit) if hit.covered == 2
        ));
        let raw_multipart = vec![
            serde_json::json!({"role": "system", "content": "System prompt for session 017"}),
            serde_json::json!({"role": "user", "content": [
                {"type": "text", "text": "Task 017"},
                {"type": "text", "text": "turn 0"}
            ]}),
            serde_json::json!({"role": "assistant", "content": "Implemented."}),
            serde_json::json!({"role": "user", "content": "Now add tests."}),
        ];
        assert!(matches!(
            cache.render_lookup_raw(&raw_multipart, &key, true, false),
            super::super::RawRenderLookup::Prefix(ref hit) if hit.covered() == 2
        ));

        // 3. Duplicate store deduplicates in O(1) without growing ring length.
        let before_len = cache.render.len();
        let ren_dup = render_turn(&sessions[0].0);
        let dup = cache
            .store_render(
                sessions[0].0.clone(),
                RenderStore::Full(key.clone()),
                sessions[0].0.len(),
                &ren_dup,
            )
            .expect("dup store");
        assert!(Arc::ptr_eq(&dup, &sessions[0].1));
        assert_eq!(cache.render.len(), before_len);
        cache.assert_slru_invariants();

        // 4. `remove_render_by_prefix` removes in O(1) and keeps indices exact.
        cache.remove_render_by_prefix(&sessions[17].1);
        assert_eq!(cache.render.len(), before_len - 1);
        assert!(matches!(
            cache.render_lookup(&sessions[17].0, &key, true),
            RenderLookup::Miss
        ));
        cache.assert_slru_invariants();
    }

    #[test]
    fn token_count_at_byte_offset_with_edges_matches_full_scan_every_offset_and_straddle() {
        let tok = tokenizer();
        let enc = ember_core::dsml::DsmlEncoder::from_builtin_asset();
        let opts = ember_core::chat::RenderOptions::default();

        // 1) Aider-style `[system, user(repo), assistant(ok), user(task)]`
        //    (`assistant -> user` exact special-token boundary) + `[user, user]`
        //    with trailing `\n` BPE straddle (`"\n"` + `"\n\n"`).
        let cases: Vec<(&str, Vec<Message>)> = vec![
            (
                "assistant_to_user_exact_edge",
                vec![
                    Message::system("You are a coding assistant."),
                    Message::user("Repository map:\nfn main() {}\n".repeat(12)),
                    Message::assistant("Ok, I will edit those files."),
                    Message::user("Add a test for edge resolution."),
                ],
            ),
            (
                "user_to_user_clean",
                vec![
                    Message::system("You are a coding assistant."),
                    Message::user("Shared repo preamble. END."),
                    Message::user("Explain task A."),
                ],
            ),
            (
                "user_to_user_bpe_straddle",
                vec![
                    Message::user("line\n".repeat(40)),
                    Message::user("Task 1 after newline straddle"),
                ],
            ),
        ];

        let cache = std::sync::Mutex::new(PromptTokenCache::new());
        for (name, msgs) in &cases {
            let rendered = enc.render_prompt(msgs, None, &opts).unwrap();
            let shared_ctx = rendered.shared_context_end.expect("shared_context_end");
            let replay_end = rendered.replay_end.expect("replay_end");
            let (ids, _replay_tok, _lead_tok, fast_ctx, _max_id) =
                PromptTokenCache::encode_shared_arc_with_hint_and_context(
                    &cache,
                    &tok,
                    super::super::ChunkedText::from_string(rendered.text.clone()),
                    super::super::ChunkedRanges::from_vec(rendered.special_ranges.clone()),
                    replay_end,
                    rendered.leading_system_end,
                    Some(shared_ctx),
                    None,
                    None,
                )
                .expect("encode with context");
            let ref_ctx = crate::serve::token_count_at_byte_offset(
                &tok,
                &ids,
                rendered.text.len(),
                shared_ctx,
            );
            assert_eq!(fast_ctx, ref_ctx, "{name}: shared_context_tokens parity");
            assert!(fast_ctx.is_some(), "{name}: must resolve");

            // Exhaustive differential check across EVERY byte offset `0..=text.len()`.
            let edges = {
                let guard = cache.lock().unwrap();
                let slot = guard.entry_slot_by_ids_ptr(&ids).expect("cached entry");
                Arc::clone(&guard.entries.slot(slot).edges)
            };
            for byte_end in 0..=rendered.text.len() {
                let got = super::token_count_at_byte_offset_with_edges(
                    &tok,
                    &ids,
                    &edges,
                    rendered.text.len(),
                    byte_end,
                );
                let expected = crate::serve::token_count_at_byte_offset(
                    &tok,
                    &ids,
                    rendered.text.len(),
                    byte_end,
                );
                assert_eq!(got, expected, "{name}: mismatch at byte_end={byte_end}");
            }
            // Mismatched expected_text_len still fails closed.
            assert_eq!(
                super::token_count_at_byte_offset_with_edges(
                    &tok,
                    &ids,
                    &edges,
                    rendered.text.len() + 1,
                    shared_ctx,
                ),
                None
            );
        }

        // Verify folded render attachment populates `shared_context_tokens` on
        // `ExactTokenized` in the same publish lock (zero second lock).
        let key = render_key();
        let msgs = &cases[0].1;
        let rendered = enc.render_prompt(msgs, None, &opts).unwrap();
        let stored = cache
            .lock()
            .unwrap()
            .store_render(
                msgs.clone(),
                RenderStore::Full(key.clone()),
                msgs.len(),
                &rendered,
            )
            .expect("store render");
        let (ids, _at, _lead, ctx_tok, _max) =
            PromptTokenCache::encode_shared_arc_with_hint_and_context(
                &cache,
                &tok,
                super::super::ChunkedText::from_string(rendered.text.clone()),
                super::super::ChunkedRanges::from_vec(rendered.special_ranges.clone()),
                rendered.replay_end.unwrap(),
                rendered.leading_system_end,
                rendered.shared_context_end,
                None,
                Some((&stored, rendered.continues_marker)),
            )
            .expect("encode with folded render attach");
        match cache.lock().unwrap().render_lookup(msgs, &key, true) {
            RenderLookup::ExactTokenized(et) => {
                assert!(Arc::ptr_eq(&et.ids, &ids));
                assert_eq!(et.shared_context_tokens, ctx_tok);
                assert!(et.shared_context_tokens.is_some());
            }
            _ => panic!("expected ExactTokenized with folded shared_context_tokens"),
        }
        cache.lock().unwrap().assert_slru_invariants();
    }

    #[test]
    #[ignore = "CPU release A/B microbenchmark: 4096-entry O(1) indexed SLRU and 128k edges shared_context_tokens"]
    fn bench_prompt_token_cache_4096_o1_index_and_128k_edges_ab() {
        let tok = tokenizer();
        let key = render_key();

        // Part A: 4,096 resident render+token entries — O(1) indexed lookup +
        // promote + exact_ids_slot vs O(N) linear scan + VecDeque shift.
        const CAP: usize = 4096;
        const PROBES: usize = 2000;
        let mut cache = PromptTokenCache::with_limits(CAP, MAX_BYTES);
        cache.render_max_entries = CAP;
        cache.render_max_bytes = RENDER_BYTES;

        let mut probe_msgs = Vec::with_capacity(CAP);
        let mut probe_ids = Vec::with_capacity(CAP);

        for s in 0..CAP {
            let m0 = vec![
                Message::system(format!("Agent system prompt {s:04}")),
                Message::user(format!("Session {s:04} initial turn body")),
            ];
            let ren0 = render_turn(&m0);
            let _stored = cache
                .store_render(m0.clone(), RenderStore::Full(key.clone()), m0.len(), &ren0)
                .expect("store");
            let mut ids = vec![1000u32 + (s as u32); 32];
            ids[31] = (s as u32) ^ 0x5a5a;
            let entry = super::super::Entry::new(
                super::super::ChunkedText::from_string(ren0.text),
                super::super::ChunkedRanges::from_vec(ren0.special_ranges),
                ids,
                vec![(0, 0), (1, 32)],
                0,
                0,
                10000,
                0,
                0,
                super::super::ChainSeeds::default(),
            );
            let arc_ids = cache.store(entry, None, None);
            probe_msgs.push(m0);
            probe_ids.push(arc_ids);
        }
        cache.assert_slru_invariants();

        // Warmup + measure O(1) indexed render_lookup (continuing Turn 1) vs
        // old O(N) linear scan over all 4,096 resident `RenderEntry` structs,
        // and O(1) `exact_ids_slot` + `promote_entry` vs old O(N) linear scan +
        // `VecDeque::remove` element shift over 4,096 `Entry`-sized structs.
        let cont_msgs: Vec<Vec<Message>> = (0..PROBES)
            .map(|i| {
                let mut m = probe_msgs[(i * 73) % CAP].clone();
                m.push(Message::assistant("Ok."));
                m.push(Message::user("Next."));
                m
            })
            .collect();

        // Warmup pass so allocator / paging / branch predictors are steady-state.
        for m in cont_msgs.iter().take(64) {
            let _ = std::hint::black_box(cache.render_lookup(m, &key, true));
        }

        let t_render_new = Instant::now();
        let mut new_hits = 0usize;
        for m in &cont_msgs {
            if matches!(
                std::hint::black_box(cache.render_lookup(m, &key, true)),
                RenderLookup::Prefix(_)
            ) {
                new_hits += 1;
            }
        }
        let render_new_ns = t_render_new.elapsed().as_nanos() as f64 / PROBES as f64;
        assert_eq!(new_hits, PROBES);

        // Baseline: old O(N) linear scan across all 4,096 `RenderEntry`s.
        let t_render_old = Instant::now();
        let mut old_render_hits = 0usize;
        for m in &cont_msgs {
            let mut best_len = 0usize;
            for entry in cache.render.iter() {
                let len = entry.msg_len;
                if len == 0 || len >= m.len() || len <= best_len {
                    continue;
                }
                let target = &m[len - 1];
                if entry.tail_content_len != target.content.len() {
                    continue;
                }
                if entry.tail_content_hash != super::super::hash_tail64(target.content.as_bytes()) {
                    continue;
                }
                if entry.key.as_ref() != &key {
                    continue;
                }
                if entry.messages.all_prefix_match_rev(&m[..len - 1], |a, b| {
                    super::super::same_message(&a.message, b)
                }) {
                    best_len = len;
                }
            }
            if best_len > 0 {
                old_render_hits += 1;
            }
        }
        let render_old_ns = t_render_old.elapsed().as_nanos() as f64 / PROBES as f64;
        assert_eq!(old_render_hits, PROBES);

        // Measure O(1) `exact_ids_slot` + intrusive `promote_entry`.
        let t_entry_new = Instant::now();
        let mut entry_new_hits = 0usize;
        for i in 0..PROBES {
            let idx = (i * 73) % CAP;
            if let Some(slot) = cache.exact_ids_slot(&probe_ids[idx]) {
                let _ = cache.promote_entry(slot);
                entry_new_hits += 1;
            }
        }
        let entry_new_ns = t_entry_new.elapsed().as_nanos() as f64 / PROBES as f64;
        assert_eq!(entry_new_hits, PROBES);

        // Baseline: old O(N) `VecDeque` linear scan + remove + push_front shift
        // over 4,096 `Entry`-sized records (~`size_of::<Entry>()` bytes each).
        #[derive(Clone)]
        struct OldEntryStub {
            ids_ptr: usize,
            _pad: [u64; 28],
        }
        let mut old_entries: std::collections::VecDeque<OldEntryStub> = probe_ids
            .iter()
            .rev()
            .map(|ids| OldEntryStub {
                ids_ptr: Arc::as_ptr(ids) as usize,
                _pad: [0; 28],
            })
            .collect();
        let t_entry_old = Instant::now();
        let mut entry_old_hits = 0usize;
        for i in 0..PROBES {
            let idx = (i * 73) % CAP;
            let want_ptr = Arc::as_ptr(&probe_ids[idx]) as usize;
            if let Some(pos) = old_entries.iter().position(|e| e.ids_ptr == want_ptr) {
                if let Some(v) = old_entries.remove(pos) {
                    old_entries.push_front(v);
                }
                entry_old_hits += 1;
            }
        }
        let entry_old_ns = t_entry_old.elapsed().as_nanos() as f64 / PROBES as f64;
        assert_eq!(entry_old_hits, PROBES);

        println!(
            "EMBER_BENCH_PTC_4096_O1 cap={CAP} probes={PROBES} \
             render_old_ns={render_old_ns:.1} render_new_ns={render_new_ns:.1} render_speedup={:.1}x \
             entry_old_ns={entry_old_ns:.1} entry_new_ns={entry_new_ns:.1} entry_speedup={:.1}x \
             total_old_ns={:.1} total_new_ns={:.1} total_speedup={:.1}x",
            render_old_ns / render_new_ns.max(0.001),
            entry_old_ns / entry_new_ns.max(0.001),
            render_old_ns + entry_old_ns,
            render_new_ns + entry_new_ns,
            (render_old_ns + entry_old_ns) / (render_new_ns + entry_new_ns).max(0.001)
        );

        // Part B: 128k-token prompt `shared_context_tokens` resolution:
        // old O(N_tokens) `token_count_at_byte_offset` vs new O(log E) `with_edges`.
        let enc = ember_core::dsml::DsmlEncoder::from_builtin_asset();
        let opts = ember_core::chat::RenderOptions::default();
        let big_repo =
            "fn process_batch(idx: usize, x: f32) -> f32 { x * 1.5 + idx as f32 }\n".repeat(6_000); // ~120k+ tokens
        let msgs_128k = vec![
            Message::system("You are an expert Rust systems engineer."),
            Message::user(big_repo),
            Message::assistant("Understood. Ready for the task."),
            Message::user("Optimize the inner loop."),
        ];
        let ren_128k = enc.render_prompt(&msgs_128k, None, &opts).unwrap();
        let ctx_end = ren_128k.shared_context_end.expect("shared_context_end");
        let cache_128k = std::sync::Mutex::new(PromptTokenCache::new());
        let (ids_128k, _, _, fast_ctx, _) =
            PromptTokenCache::encode_shared_arc_with_hint_and_context(
                &cache_128k,
                &tok,
                super::super::ChunkedText::from_string(ren_128k.text.clone()),
                super::super::ChunkedRanges::from_vec(ren_128k.special_ranges.clone()),
                ren_128k.replay_end.unwrap(),
                ren_128k.leading_system_end,
                Some(ctx_end),
                None,
                None,
            )
            .expect("128k encode");
        let edges_128k = {
            let guard = cache_128k.lock().unwrap();
            let slot = guard.entry_slot_by_ids_ptr(&ids_128k).expect("128k entry");
            Arc::clone(&guard.entries.slot(slot).edges)
        };
        let ref_ctx =
            crate::serve::token_count_at_byte_offset(&tok, &ids_128k, ren_128k.text.len(), ctx_end);
        assert_eq!(fast_ctx, ref_ctx);

        const ITERS_OLD: usize = 50;
        const ITERS_NEW: usize = 50_000;
        let t_old_ctx = Instant::now();
        let mut sink = 0usize;
        for _ in 0..ITERS_OLD {
            sink ^= crate::serve::token_count_at_byte_offset(
                &tok,
                &ids_128k,
                ren_128k.text.len(),
                ctx_end,
            )
            .unwrap_or(0);
        }
        let old_ctx_us = t_old_ctx.elapsed().as_secs_f64() * 1e6 / ITERS_OLD as f64;

        let t_new_ctx = Instant::now();
        for _ in 0..ITERS_NEW {
            sink ^= super::token_count_at_byte_offset_with_edges(
                &tok,
                &ids_128k,
                &edges_128k,
                ren_128k.text.len(),
                ctx_end,
            )
            .unwrap_or(0);
        }
        let new_ctx_us = t_new_ctx.elapsed().as_secs_f64() * 1e6 / ITERS_NEW as f64;
        println!(
            "EMBER_BENCH_128K_SHARED_CTX_TOKENS tokens={} edges={} \
             old_full_decode_us={old_ctx_us:.2} new_edges_us={new_ctx_us:.4} \
             speedup={:.0}x sink={sink}",
            ids_128k.len(),
            edges_128k.len(),
            old_ctx_us / new_ctx_us.max(1e-6)
        );
    }
}
