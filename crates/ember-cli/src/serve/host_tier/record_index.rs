//! O(1) intrusive LRU record slab, zero-copy compressed `BlockChain` radix
//! index, and reusable shadow pre-park scratch for [`super::HostTier`].
//!
//! Replaces:
//! - `VecDeque<HostRecord>` + O(N) `origin` linear scans + O(N) mid-deque
//!   removes and `record_id_to_pos` reindexing with [`HostRecordStore`] (an
//!   O(1) intrusive doubly-linked LRU slab with `id -> slot`, `origin -> slots`,
//!   and monotonic `order_epoch` preserving exact canonical tie-breaking).
//! - `EndpointIndex` (up to 1,024 bitset probes per lookup + O(N) ancestor
//!   pruning + O(N) `has_parked_descendant` scans) with
//!   [`BlockChainRadixIndex`] (a zero-copy compressed block-digest radix tree
//!   with per-node non-reply arm counts for O(depth) lookups, O(depth)
//!   ancestor pruning, and O(depth) descendant checks).

use std::cmp::Reverse;
use std::sync::Arc;

use crate::prefix_cache::StateArm;
use crate::serve::cache::CachedPrefix;
use crate::session_cache::{BlockChain, BlockDigest};

use super::shared::{Digest32Map, FastU64Map, HostIdBucket};
use super::{HostRecord, RecordPages};

/// Sentinel slot index for intrusive linked-list ends and radix parent/free lists.
pub(super) const NONE_SLOT: u32 = u32::MAX;

/// Stride between consecutive MRU `order_epoch` assignments, leaving 2^20
/// intermediate slots for O(1) midpoint placement on rare `rollback_restore`
/// calls before ever needing an O(N) epoch relabel.
const ORDER_EPOCH_STEP: u64 = 1 << 20;

#[inline]
fn digest_key64(digest: &BlockDigest) -> u64 {
    u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

#[inline]
fn arm_index(arm: StateArm) -> usize {
    match arm {
        StateArm::Dense => 0,
        StateArm::Speculative => 1,
    }
}

/// Small-buffer-optimized slot list per origin inside [`HostRecordStore`].
#[derive(Debug, Clone)]
enum OriginSlotList {
    One(u32),
    Two(u32, u32),
    Many(Vec<u32>),
}

impl OriginSlotList {
    #[inline]
    fn push(&mut self, slot: u32) {
        match self {
            Self::One(a) => *self = Self::Two(*a, slot),
            Self::Two(a, b) => *self = Self::Many(vec![*a, *b, slot]),
            Self::Many(v) => v.push(slot),
        }
    }

    /// Remove one occurrence of `slot`; returns `true` when the list becomes empty.
    #[inline]
    fn remove(&mut self, slot: u32) -> bool {
        match self {
            Self::One(a) => *a == slot,
            Self::Two(a, b) => {
                if *a == slot {
                    *self = Self::One(*b);
                } else if *b == slot {
                    *self = Self::One(*a);
                }
                false
            }
            Self::Many(v) => {
                if let Some(pos) = v.iter().position(|&s| s == slot) {
                    v.swap_remove(pos);
                }
                match v.as_slice() {
                    [] => true,
                    &[a] => {
                        *self = Self::One(a);
                        false
                    }
                    &[a, b] => {
                        *self = Self::Two(a, b);
                        false
                    }
                    _ => false,
                }
            }
        }
    }

    #[inline]
    fn for_each(&self, mut f: impl FnMut(u32)) {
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
}

struct OriginIndexEntry {
    slots: OriginSlotList,
    total: u32,
    full: u32,
}

struct RecordSlot {
    record: HostRecord,
    prev: u32,
    next: u32,
    /// Strictly decreasing from `head` (MRU, largest) to `tail` (LRU, smallest).
    order_epoch: u64,
}

/// O(1) intrusive doubly-linked LRU slab storing local [`HostRecord`]s with
/// O(1) `id -> slot`, O(1) `origin -> slot/counts`, O(1) MRU promotion, O(1)
/// arbitrary removal, and O(1) canonical MRU order comparison.
pub(super) struct HostRecordStore {
    slots: Vec<Option<RecordSlot>>,
    free: Vec<u32>,
    head: u32,
    tail: u32,
    len: usize,
    next_order_epoch: u64,
    id_to_slot: FastU64Map<u32>,
    origin_index: Digest32Map<OriginIndexEntry>,
}

impl Default for HostRecordStore {
    fn default() -> Self {
        Self::new()
    }
}

impl HostRecordStore {
    pub(super) fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            head: NONE_SLOT,
            tail: NONE_SLOT,
            len: 0,
            next_order_epoch: ORDER_EPOCH_STEP,
            id_to_slot: FastU64Map::default(),
            origin_index: Digest32Map::default(),
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn back(&self) -> Option<&HostRecord> {
        if self.tail == NONE_SLOT {
            None
        } else {
            self.slots[self.tail as usize].as_ref().map(|s| &s.record)
        }
    }

    #[inline]
    pub(super) fn iter(&self) -> HostRecordIter<'_> {
        HostRecordIter {
            store: self,
            cur: self.head,
        }
    }

    #[inline]
    pub(super) fn get_slot(&self, slot: u32) -> Option<&HostRecord> {
        self.slots
            .get(slot as usize)
            .and_then(|s| s.as_ref())
            .map(|s| &s.record)
    }

    #[inline]
    pub(super) fn slot_by_id(&self, id: u64) -> Option<u32> {
        let slot = *self.id_to_slot.get(&id)?;
        debug_assert!(self
            .slots
            .get(slot as usize)
            .and_then(|s| s.as_ref())
            .is_some_and(|s| s.record.id == id));
        Some(slot)
    }

    /// Resolve `id` to `(slot, &HostRecord, order_epoch)` in O(1).
    #[inline]
    pub(super) fn get_by_id(&self, id: u64) -> Option<(u32, &HostRecord, u64)> {
        let slot = self.slot_by_id(id)?;
        let node = self.slots[slot as usize].as_ref()?;
        Some((slot, &node.record, node.order_epoch))
    }

    #[inline]
    pub(super) fn has_origin(&self, origin: [u8; 32]) -> bool {
        self.origin_index.contains_key(&origin)
    }

    #[inline]
    pub(super) fn has_full_origin(&self, origin: [u8; 32]) -> bool {
        self.origin_index
            .get(&origin)
            .is_some_and(|entry| entry.full > 0)
    }

    /// Return the MRU-most slot carrying `origin` (identical to
    /// `records.iter().position(|r| r.origin == origin)`).
    #[inline]
    pub(super) fn mru_slot_by_origin(&self, origin: [u8; 32]) -> Option<u32> {
        let entry = self.origin_index.get(&origin)?;
        match &entry.slots {
            OriginSlotList::One(slot) => Some(*slot),
            _ => {
                let mut best: Option<(u64, u32)> = None;
                entry.slots.for_each(|slot| {
                    if let Some(node) = self.slots[slot as usize].as_ref() {
                        if best.is_none_or(|(epoch, _)| node.order_epoch > epoch) {
                            best = Some((node.order_epoch, slot));
                        }
                    }
                });
                best.map(|(_, slot)| slot)
            }
        }
    }

    /// Scan from LRU tail toward MRU head and return the first slot matching `pred`.
    #[inline]
    pub(super) fn find_from_back(&self, mut pred: impl FnMut(&HostRecord) -> bool) -> Option<u32> {
        let mut cur = self.tail;
        while cur != NONE_SLOT {
            let node = self.slots[cur as usize]
                .as_ref()
                .expect("HostRecordStore tail chain live");
            if pred(&node.record) {
                return Some(cur);
            }
            cur = node.prev;
        }
        None
    }

    /// Collect all live slot indices from head to tail (used only by rare
    /// maintenance passes that may remove multiple slots while iterating).
    pub(super) fn collect_slots(&self, out: &mut Vec<u32>) {
        out.clear();
        out.reserve(self.len);
        let mut cur = self.head;
        while cur != NONE_SLOT {
            out.push(cur);
            cur = self.slots[cur as usize]
                .as_ref()
                .expect("HostRecordStore chain live")
                .next;
        }
    }

    fn alloc_order_epoch(&mut self) -> u64 {
        if self.next_order_epoch > u64::MAX - ORDER_EPOCH_STEP {
            self.relabel_order_epochs();
        }
        let epoch = self.next_order_epoch;
        self.next_order_epoch = self.next_order_epoch.wrapping_add(ORDER_EPOCH_STEP);
        epoch
    }

    /// Re-space all live `order_epoch` values cleanly in strict descending order
    /// from `head` to `tail`. Amortized O(1) across `ORDER_EPOCH_STEP` inserts.
    fn relabel_order_epochs(&mut self) {
        let mut epoch = ORDER_EPOCH_STEP;
        let mut cur = self.tail;
        while cur != NONE_SLOT {
            let node = self.slots[cur as usize]
                .as_mut()
                .expect("HostRecordStore tail chain live");
            node.order_epoch = epoch;
            epoch = epoch.wrapping_add(ORDER_EPOCH_STEP);
            cur = node.prev;
        }
        self.next_order_epoch = epoch;
    }

    fn alloc_slot(&mut self, node: RecordSlot) -> u32 {
        if let Some(slot) = self.free.pop() {
            debug_assert!(self.slots[slot as usize].is_none());
            self.slots[slot as usize] = Some(node);
            slot
        } else {
            let slot = u32::try_from(self.slots.len()).expect("HostRecordStore slot overflow");
            self.slots.push(Some(node));
            slot
        }
    }

    fn index_slot_removed(&mut self, slot: u32, record: &HostRecord) {
        self.id_to_slot.remove(&record.id);
        let remove = if let Some(entry) = self.origin_index.get_mut(&record.origin) {
            let empty = entry.slots.remove(slot);
            entry.total = entry.total.saturating_sub(1);
            if record.pages_kind == RecordPages::Full {
                entry.full = entry.full.saturating_sub(1);
            }
            empty || entry.total == 0
        } else {
            false
        };
        if remove {
            self.origin_index.remove(&record.origin);
        }
    }

    pub(super) fn push_front(&mut self, record: HostRecord) -> u32 {
        let order_epoch = self.alloc_order_epoch();
        let old_head = self.head;
        let slot = self.alloc_slot(RecordSlot {
            record,
            prev: NONE_SLOT,
            next: old_head,
            order_epoch,
        });
        if old_head != NONE_SLOT {
            self.slots[old_head as usize]
                .as_mut()
                .expect("HostRecordStore head live")
                .prev = slot;
        } else {
            self.tail = slot;
        }
        self.head = slot;
        self.len += 1;
        let rec_ref = &self.slots[slot as usize].as_ref().unwrap().record;
        let id = rec_ref.id;
        let origin = rec_ref.origin;
        let pages_kind = rec_ref.pages_kind;
        // Index inline without borrowing `self.slots` across `self.origin_index`.
        self.id_to_slot.insert(id, slot);
        let is_full = pages_kind == RecordPages::Full;
        match self.origin_index.get_mut(&origin) {
            Some(entry) => {
                entry.slots.push(slot);
                entry.total += 1;
                if is_full {
                    entry.full += 1;
                }
            }
            None => {
                self.origin_index.insert(
                    origin,
                    OriginIndexEntry {
                        slots: OriginSlotList::One(slot),
                        total: 1,
                        full: u32::from(is_full),
                    },
                );
            }
        }
        slot
    }

    pub(super) fn pop_back(&mut self) -> Option<HostRecord> {
        if self.tail == NONE_SLOT {
            return None;
        }
        self.remove_slot(self.tail)
    }

    /// Move `slot` to the MRU front in O(1). Returns `true` when `slot` was
    /// moved from a non-head position, or `false` if it was already at `head`.
    pub(super) fn move_to_front(&mut self, slot: u32) -> bool {
        if slot == self.head {
            return false;
        }
        let (prev, next) = {
            let node = self.slots[slot as usize]
                .as_ref()
                .expect("HostRecordStore move_to_front live");
            (node.prev, node.next)
        };
        if prev != NONE_SLOT {
            self.slots[prev as usize]
                .as_mut()
                .expect("HostRecordStore prev live")
                .next = next;
        }
        if next != NONE_SLOT {
            self.slots[next as usize]
                .as_mut()
                .expect("HostRecordStore next live")
                .prev = prev;
        } else {
            self.tail = prev;
        }
        let old_head = self.head;
        let new_epoch = self.alloc_order_epoch();
        if old_head != NONE_SLOT {
            self.slots[old_head as usize]
                .as_mut()
                .expect("HostRecordStore head live")
                .prev = slot;
        } else {
            self.tail = slot;
        }
        let node = self.slots[slot as usize]
            .as_mut()
            .expect("HostRecordStore slot live");
        node.prev = NONE_SLOT;
        node.next = old_head;
        node.order_epoch = new_epoch;
        self.head = slot;
        true
    }

    pub(super) fn remove_slot(&mut self, slot: u32) -> Option<HostRecord> {
        let node = self.slots.get_mut(slot as usize)?.take()?;
        let prev = node.prev;
        let next = node.next;
        if prev != NONE_SLOT {
            self.slots[prev as usize]
                .as_mut()
                .expect("HostRecordStore prev live")
                .next = next;
        } else {
            self.head = next;
        }
        if next != NONE_SLOT {
            self.slots[next as usize]
                .as_mut()
                .expect("HostRecordStore next live")
                .prev = prev;
        } else {
            self.tail = prev;
        }
        self.len = self.len.saturating_sub(1);
        self.free.push(slot);
        self.index_slot_removed(slot, &node.record);
        Some(node.record)
    }

    /// Re-insert a rolled-back record before the first existing entry with
    /// `existing.id < record.id` (or at tail if none), keeping `order_epoch`
    /// strictly decreasing from `head` to `tail`.
    pub(super) fn insert_by_id_desc(&mut self, record: HostRecord) -> u32 {
        let mut next_slot = self.head;
        while next_slot != NONE_SLOT {
            let node = self.slots[next_slot as usize]
                .as_ref()
                .expect("HostRecordStore head chain live");
            if node.record.id < record.id {
                break;
            }
            next_slot = node.next;
        }
        if next_slot == self.head {
            return self.push_front(record);
        }
        let prev_slot = if next_slot == NONE_SLOT {
            self.tail
        } else {
            self.slots[next_slot as usize]
                .as_ref()
                .expect("HostRecordStore next live")
                .prev
        };
        let order_epoch = if next_slot == NONE_SLOT {
            let prev_epoch = self.slots[prev_slot as usize]
                .as_ref()
                .expect("HostRecordStore prev live")
                .order_epoch;
            if prev_epoch > 1 {
                prev_epoch / 2
            } else {
                self.relabel_order_epochs();
                self.slots[prev_slot as usize]
                    .as_ref()
                    .expect("HostRecordStore prev live")
                    .order_epoch
                    / 2
            }
        } else {
            let prev_epoch = self.slots[prev_slot as usize]
                .as_ref()
                .expect("HostRecordStore prev live")
                .order_epoch;
            let next_epoch = self.slots[next_slot as usize]
                .as_ref()
                .expect("HostRecordStore next live")
                .order_epoch;
            if prev_epoch.saturating_sub(next_epoch) > 1 {
                next_epoch + (prev_epoch - next_epoch) / 2
            } else {
                self.relabel_order_epochs();
                let pe = self.slots[prev_slot as usize]
                    .as_ref()
                    .expect("HostRecordStore prev live")
                    .order_epoch;
                let ne = self.slots[next_slot as usize]
                    .as_ref()
                    .expect("HostRecordStore next live")
                    .order_epoch;
                ne + (pe - ne) / 2
            }
        };
        let slot = self.alloc_slot(RecordSlot {
            record,
            prev: prev_slot,
            next: next_slot,
            order_epoch,
        });
        if prev_slot != NONE_SLOT {
            self.slots[prev_slot as usize]
                .as_mut()
                .expect("HostRecordStore prev live")
                .next = slot;
        } else {
            self.head = slot;
        }
        if next_slot != NONE_SLOT {
            self.slots[next_slot as usize]
                .as_mut()
                .expect("HostRecordStore next live")
                .prev = slot;
        } else {
            self.tail = slot;
        }
        self.len += 1;
        let rec_ref = self.slots[slot as usize]
            .as_ref()
            .expect("HostRecordStore inserted slot live");
        let tmp_id = rec_ref.record.id;
        let tmp_origin = rec_ref.record.origin;
        let tmp_kind = rec_ref.record.pages_kind;
        self.id_to_slot.insert(tmp_id, slot);
        let is_full = tmp_kind == RecordPages::Full;
        match self.origin_index.get_mut(&tmp_origin) {
            Some(entry) => {
                entry.slots.push(slot);
                entry.total += 1;
                if is_full {
                    entry.full += 1;
                }
            }
            None => {
                self.origin_index.insert(
                    tmp_origin,
                    OriginIndexEntry {
                        slots: OriginSlotList::One(slot),
                        total: 1,
                        full: u32::from(is_full),
                    },
                );
            }
        }
        slot
    }

    #[cfg(test)]
    pub(super) fn slot_at_nth(&self, index: usize) -> Option<u32> {
        if index >= self.len {
            return None;
        }
        let mut cur = self.head;
        for _ in 0..index {
            cur = self.slots[cur as usize].as_ref()?.next;
        }
        (cur != NONE_SLOT).then_some(cur)
    }

    #[cfg(test)]
    pub(super) fn get_nth(&self, index: usize) -> Option<&HostRecord> {
        let slot = self.slot_at_nth(index)?;
        self.get_slot(slot)
    }
}

#[cfg(test)]
impl std::ops::Index<usize> for HostRecordStore {
    type Output = HostRecord;

    fn index(&self, index: usize) -> &Self::Output {
        self.get_nth(index)
            .expect("HostRecordStore index in bounds")
    }
}

pub(super) struct HostRecordIter<'a> {
    store: &'a HostRecordStore,
    cur: u32,
}

impl<'a> Iterator for HostRecordIter<'a> {
    type Item = &'a HostRecord;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.cur == NONE_SLOT {
            return None;
        }
        let node = self.store.slots[self.cur as usize]
            .as_ref()
            .expect("HostRecordStore iterator live");
        self.cur = node.next;
        Some(&node.record)
    }
}

impl<'a> IntoIterator for &'a HostRecordStore {
    type Item = &'a HostRecord;
    type IntoIter = HostRecordIter<'a>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Small-buffer-optimized child list per 64-bit digest prefix in
/// [`BlockChainRadixIndex`]. Zero heap allocation unless two distinct 128-bit
/// SHA-256 digests collide in their low 64 bits under the same parent.
#[derive(Debug, Clone)]
enum ChildSlotBucket {
    One(u32),
    Many(Vec<u32>),
}

impl ChildSlotBucket {
    #[inline]
    fn push(&mut self, child: u32) {
        match self {
            Self::One(a) => *self = Self::Many(vec![*a, child]),
            Self::Many(v) => v.push(child),
        }
    }

    #[inline]
    fn replace(&mut self, old: u32, new: u32) {
        match self {
            Self::One(a) => {
                debug_assert_eq!(*a, old);
                *a = new;
            }
            Self::Many(v) => {
                if let Some(slot) = v.iter_mut().find(|s| **s == old) {
                    *slot = new;
                }
            }
        }
    }

    /// Remove `child`; returns `true` when the bucket becomes empty.
    #[inline]
    fn remove(&mut self, child: u32) -> bool {
        match self {
            Self::One(a) => *a == child,
            Self::Many(v) => {
                if let Some(pos) = v.iter().position(|&s| s == child) {
                    v.swap_remove(pos);
                }
                match v.as_slice() {
                    [] => true,
                    &[a] => {
                        *self = Self::One(a);
                        false
                    }
                    _ => false,
                }
            }
        }
    }

    #[inline]
    fn single(&self) -> Option<u32> {
        match *self {
            Self::One(a) => Some(a),
            Self::Many(ref v) if v.len() == 1 => Some(v[0]),
            Self::Many(_) => None,
        }
    }

    #[inline]
    fn for_each(&self, mut f: impl FnMut(u32)) {
        match self {
            Self::One(a) => f(*a),
            Self::Many(v) => {
                for &s in v {
                    f(s);
                }
            }
        }
    }
}

struct RadixNode {
    /// Representative `Arc<BlockChain>` backing `edge_start..edge_start+edge_len`
    /// without copying digest bytes. `None` only on root node `0`.
    edge_chain: Option<Arc<BlockChain>>,
    edge_start: u32,
    edge_len: u32,
    parent: u32,
    entries: Option<HostIdBucket>,
    children: FastU64Map<ChildSlotBucket>,
    child_count: u32,
    /// Non-reply record counts in this node's subtree (including `self.entries`),
    /// partitioned by `StateArm` (`[0] = Dense`, `[1] = Speculative`).
    subtree_non_reply: [u32; 2],
    /// Total records in this node's subtree (including `self.entries`).
    subtree_total: u32,
}

impl RadixNode {
    fn root() -> Self {
        Self {
            edge_chain: None,
            edge_start: 0,
            edge_len: 0,
            parent: NONE_SLOT,
            entries: None,
            children: FastU64Map::default(),
            child_count: 0,
            subtree_non_reply: [0; 2],
            subtree_total: 0,
        }
    }

    #[inline]
    fn edge_slice(&self) -> &[BlockDigest] {
        let Some(chain) = self.edge_chain.as_deref() else {
            return &[];
        };
        let start = self.edge_start as usize;
        let end = start + self.edge_len as usize;
        &chain.hashes()[start..end]
    }

    #[inline]
    fn first_digest(&self) -> BlockDigest {
        self.edge_slice()[0]
    }
}

/// Zero-copy compressed `BlockChain` radix tree indexing host-tier records or
/// synced DP-EP peer candidates for:
/// - O(depth) longest-prefix candidate matching (`for_each_matching`, visited
///   deepest-first so longer hits short-circuit shallower eligibility checks),
/// - O(depth) strict-ancestor pruning on `insert_record` (`for_each_prefix_ancestor`),
/// - O(depth) strict-descendant existence checks on eviction / shadow pre-park
///   (`any_strict_descendant`, pruned in O(1) by per-node non-reply arm counts),
/// - O(depth) bottom-up removal with path compression via `id_to_node`.
pub(super) struct BlockChainRadixIndex {
    nodes: Vec<Option<RadixNode>>,
    free_nodes: Vec<u32>,
    id_to_node: FastU64Map<u32>,
    chainless_ids: Vec<u64>,
    chainless_non_reply: [u32; 2],
}

impl Default for BlockChainRadixIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl BlockChainRadixIndex {
    pub(super) fn new() -> Self {
        Self {
            nodes: vec![Some(RadixNode::root())],
            free_nodes: Vec::new(),
            id_to_node: FastU64Map::default(),
            chainless_ids: Vec::new(),
            chainless_non_reply: [0; 2],
        }
    }

    pub(super) fn clear(&mut self) {
        self.nodes.clear();
        self.nodes.push(Some(RadixNode::root()));
        self.free_nodes.clear();
        self.id_to_node.clear();
        self.chainless_ids.clear();
        self.chainless_non_reply = [0; 2];
    }

    #[inline]
    fn node(&self, idx: u32) -> &RadixNode {
        self.nodes[idx as usize]
            .as_ref()
            .expect("BlockChainRadixIndex live node")
    }

    #[inline]
    fn node_mut(&mut self, idx: u32) -> &mut RadixNode {
        self.nodes[idx as usize]
            .as_mut()
            .expect("BlockChainRadixIndex live node")
    }

    fn alloc_node(&mut self, node: RadixNode) -> u32 {
        if let Some(idx) = self.free_nodes.pop() {
            debug_assert!(self.nodes[idx as usize].is_none());
            self.nodes[idx as usize] = Some(node);
            idx
        } else {
            let idx = u32::try_from(self.nodes.len()).expect("BlockChainRadixIndex node overflow");
            self.nodes.push(Some(node));
            idx
        }
    }

    fn free_node(&mut self, idx: u32) {
        debug_assert_ne!(idx, 0, "never free radix root");
        self.nodes[idx as usize] = None;
        self.free_nodes.push(idx);
    }

    #[inline]
    fn find_child(&self, parent: u32, digest: &BlockDigest) -> Option<u32> {
        let key64 = digest_key64(digest);
        let bucket = self.node(parent).children.get(&key64)?;
        match bucket {
            ChildSlotBucket::One(c) => (self.node(*c).first_digest() == *digest).then_some(*c),
            ChildSlotBucket::Many(v) => v
                .iter()
                .copied()
                .find(|&c| self.node(c).first_digest() == *digest),
        }
    }

    fn attach_child(&mut self, parent: u32, child: u32, first_digest: &BlockDigest) {
        let key64 = digest_key64(first_digest);
        let p = self.node_mut(parent);
        match p.children.get_mut(&key64) {
            Some(bucket) => bucket.push(child),
            None => {
                p.children.insert(key64, ChildSlotBucket::One(child));
            }
        }
        p.child_count += 1;
    }

    fn replace_child(
        &mut self,
        parent: u32,
        old_child: u32,
        new_child: u32,
        first_digest: &BlockDigest,
    ) {
        let key64 = digest_key64(first_digest);
        if let Some(bucket) = self.node_mut(parent).children.get_mut(&key64) {
            bucket.replace(old_child, new_child);
        }
    }

    fn detach_child(&mut self, parent: u32, child: u32, first_digest: &BlockDigest) {
        let key64 = digest_key64(first_digest);
        let p = self.node_mut(parent);
        let remove_bucket = p
            .children
            .get_mut(&key64)
            .is_some_and(|bucket| bucket.remove(child));
        if remove_bucket {
            p.children.remove(&key64);
        }
        p.child_count = p.child_count.saturating_sub(1);
    }

    fn bump_subtree_counts(&mut self, mut node: u32, delta_total: i32, arm: usize, delta_nr: i32) {
        while node != NONE_SLOT {
            let n = self.node_mut(node);
            if delta_total > 0 {
                n.subtree_total = n.subtree_total.saturating_add(delta_total as u32);
            } else {
                n.subtree_total = n.subtree_total.saturating_sub((-delta_total) as u32);
            }
            if delta_nr > 0 {
                n.subtree_non_reply[arm] = n.subtree_non_reply[arm].saturating_add(delta_nr as u32);
            } else if delta_nr < 0 {
                n.subtree_non_reply[arm] =
                    n.subtree_non_reply[arm].saturating_sub((-delta_nr) as u32);
            }
            node = n.parent;
        }
    }

    pub(super) fn insert(&mut self, id: u64, meta: &CachedPrefix) {
        let is_non_reply = !meta.is_reply();
        let arm = arm_index(meta.arm);
        let Some(chain) = meta.chain.as_ref().filter(|c| !c.hashes().is_empty()) else {
            self.chainless_ids.push(id);
            if is_non_reply {
                self.chainless_non_reply[arm] += 1;
            }
            return;
        };
        let hashes = chain.hashes();
        let total_blocks = hashes.len();
        let mut cur = 0u32;
        let mut depth = 0usize;

        while depth < total_blocks {
            let Some(child) = self.find_child(cur, &hashes[depth]) else {
                let leaf = self.alloc_node(RadixNode {
                    edge_chain: Some(Arc::clone(chain)),
                    edge_start: depth as u32,
                    edge_len: (total_blocks - depth) as u32,
                    parent: cur,
                    entries: Some(HostIdBucket::One(id)),
                    children: FastU64Map::default(),
                    child_count: 0,
                    subtree_non_reply: [0; 2],
                    subtree_total: 0,
                });
                self.attach_child(cur, leaf, &hashes[depth]);
                self.id_to_node.insert(id, leaf);
                self.bump_subtree_counts(leaf, 1, arm, i32::from(is_non_reply));
                return;
            };

            let (edge_len, matched, child_first, child_chain_shorter) = {
                let c = self.node(child);
                let edge = c.edge_slice();
                let rem = &hashes[depth..];
                let max_cmp = edge.len().min(rem.len());
                let mut m = 1usize; // first digest already matched
                while m < max_cmp && edge[m] == rem[m] {
                    m += 1;
                }
                let shorter = c
                    .edge_chain
                    .as_deref()
                    .is_some_and(|ec| ec.blocks() <= total_blocks);
                (edge.len(), m, edge[0], shorter)
            };

            if matched < edge_len {
                // Split `child` at `depth + matched` into `mid -> child`.
                let (mid_chain, child_sub_total, child_sub_nr) = {
                    let c = self.node(child);
                    let chosen = if child_chain_shorter {
                        Arc::clone(c.edge_chain.as_ref().expect("child edge chain"))
                    } else {
                        Arc::clone(chain)
                    };
                    (chosen, c.subtree_total, c.subtree_non_reply)
                };
                let mid = self.alloc_node(RadixNode {
                    edge_chain: Some(mid_chain),
                    edge_start: depth as u32,
                    edge_len: matched as u32,
                    parent: cur,
                    entries: None,
                    children: FastU64Map::default(),
                    child_count: 0,
                    subtree_non_reply: child_sub_nr,
                    subtree_total: child_sub_total,
                });
                let child_next_first = {
                    let c = self.node_mut(child);
                    c.edge_start += matched as u32;
                    c.edge_len -= matched as u32;
                    c.parent = mid;
                    c.first_digest()
                };
                self.attach_child(mid, child, &child_next_first);
                self.replace_child(cur, child, mid, &child_first);
                cur = mid;
                depth += matched;
            } else {
                // Prefer the shorter representative chain on shared prefix nodes.
                if !child_chain_shorter {
                    self.node_mut(child).edge_chain = Some(Arc::clone(chain));
                }
                cur = child;
                depth += edge_len;
            }
        }

        // Exact match on node `cur`.
        let n = self.node_mut(cur);
        match n.entries.as_mut() {
            Some(bucket) => bucket.push(id),
            None => n.entries = Some(HostIdBucket::One(id)),
        }
        self.id_to_node.insert(id, cur);
        self.bump_subtree_counts(cur, 1, arm, i32::from(is_non_reply));
    }

    pub(super) fn remove(&mut self, id: u64, meta: &CachedPrefix) {
        let is_non_reply = !meta.is_reply();
        let arm = arm_index(meta.arm);
        let Some(node_idx) = self.id_to_node.remove(&id) else {
            if let Some(pos) = self.chainless_ids.iter().position(|&v| v == id) {
                self.chainless_ids.swap_remove(pos);
                if is_non_reply {
                    self.chainless_non_reply[arm] = self.chainless_non_reply[arm].saturating_sub(1);
                }
            }
            return;
        };

        let empty_entries = {
            let n = self.node_mut(node_idx);
            let became_empty = n.entries.as_mut().is_some_and(|b| b.remove(id));
            if became_empty {
                n.entries = None;
            }
            n.entries.is_none()
        };
        self.bump_subtree_counts(node_idx, -1, arm, -i32::from(is_non_reply));

        if !empty_entries {
            return;
        }

        // Prune empty leaves and compress single-child internal nodes bottom-up.
        let mut cur = node_idx;
        while cur != 0 {
            let (parent, has_entries, child_count) = {
                let n = self.node(cur);
                (n.parent, n.entries.is_some(), n.child_count)
            };
            if has_entries {
                break;
            }
            if child_count == 0 {
                let first = self.node(cur).first_digest();
                self.detach_child(parent, cur, &first);
                self.free_node(cur);
                cur = parent;
            } else if child_count == 1 {
                let (cur_edge_len, cur_first, only_child) = {
                    let n = self.node(cur);
                    let only = n
                        .children
                        .values()
                        .next()
                        .and_then(ChildSlotBucket::single)
                        .expect("child_count == 1 implies single child");
                    (n.edge_len, n.first_digest(), only)
                };
                {
                    let c = self.node_mut(only_child);
                    debug_assert!(c.edge_start >= cur_edge_len);
                    c.edge_start -= cur_edge_len;
                    c.edge_len += cur_edge_len;
                    c.parent = parent;
                    debug_assert_eq!(c.first_digest(), cur_first);
                }
                self.replace_child(parent, cur, only_child, &cur_first);
                self.free_node(cur);
                break;
            } else {
                break;
            }
        }
    }

    /// Visit every indexed candidate ID whose `BlockChain` is a prefix of
    /// `live_hashes` (deepest matched prefix first so longer hits short-circuit
    /// shallower eligibility checks), plus any chainless entries.
    pub(super) fn for_each_matching(
        &self,
        live_hashes: &[BlockDigest],
        mut visit: impl FnMut(u64),
    ) {
        if !live_hashes.is_empty() {
            let mut path_nodes: [u32; 64] = [0; 64];
            let mut path_len = 0usize;
            let mut overflow_path: Vec<u32> = Vec::new();

            let mut cur = 0u32;
            let mut depth = 0usize;
            while depth < live_hashes.len() {
                let Some(child) = self.find_child(cur, &live_hashes[depth]) else {
                    break;
                };
                let c = self.node(child);
                let edge = c.edge_slice();
                let rem = &live_hashes[depth..];
                if rem.len() < edge.len() || &rem[..edge.len()] != edge {
                    break;
                }
                cur = child;
                depth += edge.len();
                if c.entries.is_some() {
                    if path_len < path_nodes.len() {
                        path_nodes[path_len] = cur;
                        path_len += 1;
                    } else {
                        overflow_path.push(cur);
                    }
                }
            }

            // Visit deepest-first: overflow (deepest) then inline stack in reverse.
            for &node_idx in overflow_path.iter().rev() {
                if let Some(bucket) = self.node(node_idx).entries.as_ref() {
                    bucket.for_each(&mut visit);
                }
            }
            for &node_idx in path_nodes[..path_len].iter().rev() {
                if let Some(bucket) = self.node(node_idx).entries.as_ref() {
                    bucket.for_each(&mut visit);
                }
            }
        }

        for &id in &self.chainless_ids {
            visit(id);
        }
    }

    /// Visit every indexed candidate ID whose `BlockChain` is a prefix of
    /// `desc_hashes` (used by `insert_record` strict-ancestor pruning), plus
    /// any chainless entries.
    #[inline]
    pub(super) fn for_each_prefix_ancestor(
        &self,
        desc_hashes: &[BlockDigest],
        visit: impl FnMut(u64),
    ) {
        self.for_each_matching(desc_hashes, visit);
    }

    /// Return `true` iff any indexed entry satisfies `pred(id)` among candidates
    /// whose `BlockChain` starts with `anc_hashes` (and matches `arm` as a
    /// non-reply record) or among chainless non-reply entries of `arm`.
    ///
    /// Runs in O(depth) with O(1) subtree pruning via `subtree_non_reply[arm]`.
    pub(super) fn any_strict_descendant(
        &self,
        anc_hashes: &[BlockDigest],
        arm: StateArm,
        mut pred: impl FnMut(u64) -> bool,
    ) -> bool {
        let arm_idx = arm_index(arm);
        if !anc_hashes.is_empty() && self.node(0).subtree_non_reply[arm_idx] > 0 {
            let target = anc_hashes.len();
            let mut cur = 0u32;
            let mut depth = 0usize;
            let mut matched_root: Option<u32> = None;

            while depth < target {
                let Some(child) = self.find_child(cur, &anc_hashes[depth]) else {
                    break;
                };
                let c = self.node(child);
                if c.subtree_non_reply[arm_idx] == 0 {
                    break;
                }
                let edge = c.edge_slice();
                let need = target - depth;
                if need <= edge.len() {
                    if anc_hashes[depth..target] == edge[..need] {
                        matched_root = Some(child);
                    }
                    break;
                }
                if anc_hashes[depth..depth + edge.len()] != *edge {
                    break;
                }
                cur = child;
                depth += edge.len();
            }

            if let Some(root) = matched_root {
                let mut inline_stack: [u32; 32] = [0; 32];
                inline_stack[0] = root;
                let mut inline_len = 1usize;
                let mut overflow_stack: Vec<u32> = Vec::new();
                while inline_len > 0 || !overflow_stack.is_empty() {
                    let u = if let Some(v) = overflow_stack.pop() {
                        v
                    } else {
                        inline_len -= 1;
                        inline_stack[inline_len]
                    };
                    let n = self.node(u);
                    if n.subtree_non_reply[arm_idx] == 0 {
                        continue;
                    }
                    if let Some(bucket) = n.entries.as_ref() {
                        let mut hit = false;
                        bucket.for_each(|id| {
                            if !hit && pred(id) {
                                hit = true;
                            }
                        });
                        if hit {
                            return true;
                        }
                    }
                    if n.child_count > 0 {
                        for bucket in n.children.values() {
                            bucket.for_each(|ch| {
                                if self.node(ch).subtree_non_reply[arm_idx] > 0 {
                                    if inline_len < inline_stack.len() {
                                        inline_stack[inline_len] = ch;
                                        inline_len += 1;
                                    } else {
                                        overflow_stack.push(ch);
                                    }
                                }
                            });
                        }
                    }
                }
            }
        }

        if self.chainless_non_reply[arm_idx] > 0 {
            for &id in &self.chainless_ids {
                if pred(id) {
                    return true;
                }
            }
        }
        false
    }
}

/// Eviction-priority heap key for [`super::Serving::select_prepark_candidate`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct PreparkVictimKey {
    pub(super) not_host_vmm: bool,
    pub(super) not_reply: bool,
    pub(super) protection_tier: u8,
    pub(super) active: bool,
    pub(super) gdsf_band: u8,
    pub(super) last_used: u64,
    pub(super) seq: u64,
    pub(super) slot: i64,
    pub(super) index: usize,
}

impl PreparkVictimKey {
    #[inline]
    pub(super) fn from_entry(
        entry: &CachedPrefix,
        now_ms: u64,
        ctx: &crate::serve::cache::EvictionContext<'_>,
        index: usize,
        not_host_vmm: bool,
    ) -> Self {
        let (not_reply, protection_tier, active, gdsf_band, last_used, seq, slot) =
            crate::serve::cache::idle_victim_rank_with(entry, now_ms, ctx);
        Self {
            not_host_vmm,
            not_reply,
            protection_tier,
            active,
            gdsf_band,
            last_used,
            seq,
            slot,
            index,
        }
    }
}

/// Reusable scratch buffers for [`super::Serving::select_prepark_candidate`],
/// eliminating per-decode-step SipHash `HashMap`, `Vec`, and `BinaryHeap`
/// allocations under steady-state KV pressure.
#[derive(Default)]
pub(super) struct PreparkScratch {
    pub(super) child_count: Vec<u32>,
    pub(super) parent_idx: Vec<usize>,
    pub(super) heap_buf: Vec<Reverse<PreparkVictimKey>>,
    pub(super) fallback_slots: crate::serve::SlotMap<usize>,
}
