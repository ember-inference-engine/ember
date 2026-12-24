//! Indexed parked-checkpoint registry for
//! dual-mode cross-rank burst-and-return hydration (`david/ember#998`).
//!
//! [`ParkedCheckpointStore`] replaces the linear `Vec<ParkedCheckpointRecord>`
//! scan inside `DualModeLiveCoordinatorState`:
//!
//! * `register_parked_checkpoint` deduplicates identical
//!   `(owner_rank, parked_tokens, block_digests, tail_tokens)` entries and
//!   evicts the oldest surviving FIFO entry at `max_capacity` without
//!   scanning up to 8,192 records or shifting the backing `Vec`.
//! * `retain_rank_parked_checkpoint_ids` inspects only entries owned by
//!   `owner_rank` and swap-removes retired slots from the arena indices.
//! * Backed snapshots also maintain a per-rank length histogram in O(log D)
//!   for D distinct lengths, avoiding a world-wide record scan each time
//!   the coordinator republishes peer snapshot maxima.
//! * `lookup_hydration` indexes both snapshot (`has_snapshot_row && !block_digests.is_empty()`)
//!   and non-snapshot (`!has_snapshot_row && !block_digests.is_empty()`)
//!   checkpoints in a path-compressed arena Radix Trie (`<= 2 * live_count + 1`
//!   nodes regardless of prompt length) backed by a process-seeded hash mixer:
//!   - Cold misses reject in O(1) at the trie root without scanning distinct
//!     checkpoint lengths.
//!   - Shared-preamble snapshot queries walk the matching prefix once and check
//!     only matched snapshot depths in strictly descending order, stopping at the
//!     first matching length.
//!   - Non-snapshot queries walk down to the deepest matching trie node in
//!     O(LCP) and inspect only that node's per-rank minimum-`checkpoint_id`
//!     summary (`<= world_size` candidates instead of scanning every checkpoint
//!     sharing `block_digests[0]`).
//!
//! Incremental cached geometry validation proves all live entries valid in
//! O(1) per lookup while falling back to exact FIFO-ordered validation
//! whenever any entry fails validation so error variants and first-failing
//! `lane_id` stay bit-identical to
//! [`super::plan_checkpoint_hydration_exact_with_full_hit`].

use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap, HashSet, VecDeque};
use std::hash::{BuildHasher, Hasher};
use std::sync::OnceLock;

use anyhow::{ensure, Result};

use crate::session_cache::BlockDigest;

use super::live::ParkedCheckpointRecord;
use super::p2p_transfer::PeerStateRowSource;
use super::{
    build_checkpoint_hydration_plan, checkpoint_beats_current, match_parked_checkpoint,
    validate_hydration_inputs, validate_parked_checkpoint, CheckpointHydrationPlan,
    HydrationTieCache, ParkedCheckpoint, TransferGeometry,
};

#[derive(Default, Clone, Copy)]
struct FastMixHasher(u64);

impl FastMixHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FastMixHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_le_bytes(chunk.try_into().expect("exact 8-byte chunk"));
            self.mix(word);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            self.mix(u64::from_le_bytes(tail));
        }
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }
}

#[inline]
fn process_hash_seed() -> u64 {
    static SEED: OnceLock<u64> = OnceLock::new();
    *SEED.get_or_init(|| {
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u64(0x9e37_79b9_7f4a_7c15);
        h.finish()
    })
}

#[derive(Default, Clone, Copy)]
struct FastMixBuildHasher;

impl BuildHasher for FastMixBuildHasher {
    type Hasher = FastMixHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastMixHasher(process_hash_seed())
    }
}

type FastMap<K, V> = HashMap<K, V, FastMixBuildHasher>;

#[inline]
fn hash_tail_tokens(tail: &[u32]) -> u64 {
    if tail.is_empty() {
        return 0;
    }
    let mut h = FastMixHasher(process_hash_seed() ^ (tail.len() as u64));
    for &tok in tail {
        h.mix(u64::from(tok));
    }
    h.finish()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct DedupKey {
    owner_rank: usize,
    parked_tokens: usize,
    blocks_len: usize,
    last_block: Option<BlockDigest>,
    tail_hash: u64,
}

/// Maximum distinct refused peer-source identities retained in the bounded
/// quarantine ring so `owner_rank` `ForceRepublishAll` resyncs cannot
/// immediately re-advertise a checkpoint whose hydrated restore was refused.
const MAX_QUARANTINED_REFUSED: usize = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct QuarantinedRefusedKey {
    owner_rank: usize,
    snapshot_row: Option<usize>,
    dedup_key: DedupKey,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LookupBucket {
    TrieSnap { node: usize },
    SnapZero,
    TrieNoSnap { node: usize },
    None,
}

struct SlotEntry {
    record: ParkedCheckpointRecord,
    dedup_key: DedupKey,
    dedup_pos: usize,
    rank_pos: usize,
    rank_slot_pos: usize,
    lookup_bucket: LookupBucket,
    lookup_pos: usize,
    valid_for_geom: bool,
}

#[inline]
fn swap_remove_slot_ref(
    slots: &mut [Option<SlotEntry>],
    bucket: &mut Vec<usize>,
    pos: usize,
    set_pos: impl Fn(&mut SlotEntry, usize),
) {
    let removed = bucket.swap_remove(pos);
    debug_assert!(slots[removed].is_none());
    if pos < bucket.len() {
        let moved = bucket[pos];
        if let Some(moved_entry) = slots[moved].as_mut() {
            set_pos(moved_entry, pos);
        }
    }
}

/// Threshold above which `TrieChildren::Small` promotes to a hash table.
const TRIE_SMALL_CHILDREN_MAX: usize = 8;

/// Child-fanout threshold above which a `TrieNode` with non-snapshot entries
/// activates lazy per-rank min-heaps (`rank_min_heaps`). Below 64 children, a
/// zero-allocation linear child scan beats heap maintenance; at 64–8,192
/// children, lazy heaps cut FIFO eviction recomputation from O(fanout * W) to
/// O(log fanout) amortized.
const TRIE_HEAP_CHILDREN_MIN: usize = 64;
const TRIE_HEAP_CHILDREN_DEMOTE: usize = TRIE_HEAP_CHILDREN_MIN / 2;

/// Adaptive child map for Radix Trie nodes: zero heap allocations for leaves
/// and single-child nodes, contiguous linear scan for small fanout, and O(1)
/// hash lookup at high-fanout fork points (such as shared system prompts).
#[derive(Default)]
enum TrieChildren {
    #[default]
    Empty,
    One(BlockDigest, usize),
    Small(Vec<(BlockDigest, usize)>),
    Map(FastMap<BlockDigest, usize>),
}

impl TrieChildren {
    #[inline]
    fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::One(_, _) => 1,
            Self::Small(v) => v.len(),
            Self::Map(m) => m.len(),
        }
    }

    #[inline]
    fn get(&self, digest: &BlockDigest) -> Option<usize> {
        match self {
            Self::Empty => None,
            Self::One(d, child) => (d == digest).then_some(*child),
            Self::Small(v) => v.iter().find_map(|(d, c)| (d == digest).then_some(*c)),
            Self::Map(m) => m.get(digest).copied(),
        }
    }

    fn insert(&mut self, digest: BlockDigest, child: usize) {
        match self {
            Self::Empty => *self = Self::One(digest, child),
            Self::One(d0, c0) => {
                if *d0 == digest {
                    *c0 = child;
                } else {
                    let prev = (*d0, *c0);
                    let mut v = Vec::with_capacity(4);
                    v.push(prev);
                    v.push((digest, child));
                    *self = Self::Small(v);
                }
            }
            Self::Small(v) => {
                if let Some((_, c)) = v.iter_mut().find(|(d, _)| *d == digest) {
                    *c = child;
                    return;
                }
                if v.len() < TRIE_SMALL_CHILDREN_MAX {
                    v.push((digest, child));
                } else {
                    let mut map: FastMap<BlockDigest, usize> =
                        FastMap::with_capacity_and_hasher(v.len() * 2, FastMixBuildHasher);
                    for (d, c) in v.drain(..) {
                        map.insert(d, c);
                    }
                    map.insert(digest, child);
                    *self = Self::Map(map);
                }
            }
            Self::Map(m) => {
                m.insert(digest, child);
            }
        }
    }

    fn set(&mut self, digest: &BlockDigest, child: usize) {
        match self {
            Self::One(d, c) if d == digest => *c = child,
            Self::Small(v) => {
                if let Some((_, c)) = v.iter_mut().find(|(d, _)| d == digest) {
                    *c = child;
                } else {
                    debug_assert!(false, "TrieChildren::set missing key in Small");
                }
            }
            Self::Map(m) => {
                let prev = m.insert(*digest, child);
                debug_assert!(prev.is_some(), "TrieChildren::set missing key in Map");
            }
            _ => debug_assert!(false, "TrieChildren::set on Empty/mismatched One"),
        }
    }

    fn remove(&mut self, digest: &BlockDigest) {
        match self {
            Self::Empty => {}
            Self::One(d, _) => {
                if d == digest {
                    *self = Self::Empty;
                }
            }
            Self::Small(v) => {
                if let Some(pos) = v.iter().position(|(d, _)| d == digest) {
                    v.swap_remove(pos);
                }
                match v.len() {
                    0 => *self = Self::Empty,
                    1 => {
                        let (d, c) = v[0];
                        *self = Self::One(d, c);
                    }
                    _ => {}
                }
            }
            Self::Map(m) => {
                m.remove(digest);
                if m.is_empty() {
                    *self = Self::Empty;
                } else if m.len() == 1 {
                    let (&d, &c) = m.iter().next().expect("len == 1");
                    *self = Self::One(d, c);
                } else if m.len() <= TRIE_SMALL_CHILDREN_MAX / 2 {
                    let v: Vec<(BlockDigest, usize)> = m.drain().collect();
                    *self = Self::Small(v);
                }
            }
        }
    }

    #[inline]
    fn any_child(&self) -> Option<usize> {
        match self {
            Self::Empty => None,
            Self::One(_, c) => Some(*c),
            Self::Small(v) => v.first().map(|&(_, c)| c),
            Self::Map(m) => m.values().next().copied(),
        }
    }

    #[inline]
    fn take_sole_child(&mut self) -> Option<usize> {
        match std::mem::take(self) {
            Self::One(_, c) => Some(c),
            Self::Small(mut v) if v.len() == 1 => Some(v.pop().expect("len == 1").1),
            Self::Map(mut m) if m.len() == 1 => m.drain().next().map(|(_, c)| c),
            other => {
                *self = other;
                None
            }
        }
    }

    fn for_each_child(&self, mut f: impl FnMut(usize)) {
        match self {
            Self::Empty => {}
            Self::One(_, c) => f(*c),
            Self::Small(v) => {
                for &(_, c) in v {
                    f(c);
                }
            }
            Self::Map(m) => {
                for &c in m.values() {
                    f(c);
                }
            }
        }
    }
}

type RankMinHeaps = Vec<(usize, BinaryHeap<Reverse<(u64, usize)>>)>;

/// One node in the path-compressed `BlockDigest` Radix Trie.
///
/// Every live non-root node represents the compressed block span
/// `depth_start..depth_end` read directly from `slots[rep_slot].block_digests`,
/// avoiding per-node `Vec<BlockDigest>` copies. Every live slot in this node's
/// subtree shares the exact prefix `0..depth_end`, so `rep_slot` is always a
/// live slot in the subtree and can be replaced in O(1) upon removal.
struct TrieNode {
    parent: usize,
    depth_start: usize,
    depth_end: usize,
    rep_slot: usize,
    snap_slots: Vec<usize>,
    no_snap_slots: Vec<usize>,
    snap_subtree_count: usize,
    no_snap_subtree_count: usize,
    /// For each `owner_rank` present among non-snapshot checkpoints in this
    /// subtree, stores `(owner_rank, slot_idx)` with the minimum `checkpoint_id`.
    /// Because `checkpoint_beats_current` depends only on `(hit_tokens,
    /// missing_across_peers(owner_rank), owner_rank, checkpoint_id)`, no other
    /// non-snapshot checkpoint for the same `owner_rank` in this subtree can beat it.
    best_no_snap_by_rank: Vec<(usize, usize)>,
    /// Lazy per-rank min-heaps of `(checkpoint_id, slot_idx)` activated ONLY
    /// once `children.len() >= TRIE_HEAP_CHILDREN_MIN` and
    /// `no_snap_subtree_count > 0` (boxed to keep `TrieNode` compact on
    /// low-fanout and snapshot-only nodes).
    rank_min_heaps: Option<Box<RankMinHeaps>>,
    children: TrieChildren,
}

impl TrieNode {
    fn root() -> Self {
        Self {
            parent: usize::MAX,
            depth_start: 0,
            depth_end: 0,
            rep_slot: usize::MAX,
            snap_slots: Vec::new(),
            no_snap_slots: Vec::new(),
            snap_subtree_count: 0,
            no_snap_subtree_count: 0,
            best_no_snap_by_rank: Vec::new(),
            rank_min_heaps: None,
            children: TrieChildren::Empty,
        }
    }

    fn reset_unused(&mut self) {
        self.parent = usize::MAX;
        self.depth_start = 0;
        self.depth_end = 0;
        self.rep_slot = usize::MAX;
        self.snap_slots.clear();
        self.no_snap_slots.clear();
        self.snap_subtree_count = 0;
        self.no_snap_subtree_count = 0;
        self.best_no_snap_by_rank.clear();
        self.rank_min_heaps = None;
        self.children = TrieChildren::Empty;
    }

    #[inline]
    fn best_no_snap_for_rank(&self, owner_rank: usize) -> Option<usize> {
        self.best_no_snap_by_rank
            .iter()
            .find_map(|&(r, s)| (r == owner_rank).then_some(s))
    }

    fn set_best_no_snap_for_rank(&mut self, owner_rank: usize, slot_opt: Option<usize>) {
        if let Some(pos) = self
            .best_no_snap_by_rank
            .iter()
            .position(|&(r, _)| r == owner_rank)
        {
            match slot_opt {
                Some(slot) => self.best_no_snap_by_rank[pos].1 = slot,
                None => {
                    self.best_no_snap_by_rank.swap_remove(pos);
                }
            }
        } else if let Some(slot) = slot_opt {
            self.best_no_snap_by_rank.push((owner_rank, slot));
        }
    }
}

struct BlockRadixTrie {
    nodes: Vec<TrieNode>,
    free_nodes: Vec<usize>,
}

impl BlockRadixTrie {
    fn new() -> Self {
        Self {
            nodes: vec![TrieNode::root()],
            free_nodes: Vec::new(),
        }
    }

    fn alloc_node(&mut self, node: TrieNode) -> usize {
        if let Some(idx) = self.free_nodes.pop() {
            self.nodes[idx] = node;
            idx
        } else {
            let idx = self.nodes.len();
            self.nodes.push(node);
            idx
        }
    }

    fn free_node(&mut self, idx: usize) {
        debug_assert_ne!(idx, 0, "root node is never freed");
        self.nodes[idx].reset_unused();
        self.free_nodes.push(idx);
    }

    #[inline]
    fn slot_checkpoint_id(slots: &[Option<SlotEntry>], slot_idx: usize) -> u64 {
        slots[slot_idx]
            .as_ref()
            .expect("indexed trie slot live")
            .record
            .checkpoint
            .checkpoint_id
    }

    fn update_best_no_snap_on_insert(
        node: &mut TrieNode,
        owner_rank: usize,
        slot_idx: usize,
        checkpoint_id: u64,
        slots: &[Option<SlotEntry>],
    ) {
        if let Some((_, existing_slot)) = node
            .best_no_snap_by_rank
            .iter_mut()
            .find(|(r, _)| *r == owner_rank)
        {
            if checkpoint_id < Self::slot_checkpoint_id(slots, *existing_slot) {
                *existing_slot = slot_idx;
            }
        } else {
            node.best_no_snap_by_rank.push((owner_rank, slot_idx));
        }
    }

    fn push_rank_min_heap(
        node: &mut TrieNode,
        owner_rank: usize,
        checkpoint_id: u64,
        slot_idx: usize,
        slots: &[Option<SlotEntry>],
    ) {
        let Some(heaps) = node.rank_min_heaps.as_mut() else {
            return;
        };
        let compact_threshold = node
            .children
            .len()
            .saturating_add(node.no_snap_slots.len())
            .max(16)
            .saturating_mul(2);
        let heap = if let Some((_, h)) = heaps.iter_mut().find(|(r, _)| *r == owner_rank) {
            h
        } else {
            heaps.push((owner_rank, BinaryHeap::new()));
            &mut heaps.last_mut().expect("just pushed").1
        };
        heap.push(Reverse((checkpoint_id, slot_idx)));
        if heap.len() > compact_threshold {
            heap.retain(|Reverse((cid, s))| {
                slots
                    .get(*s)
                    .and_then(Option::as_ref)
                    .is_some_and(|e| e.record.checkpoint.checkpoint_id == *cid)
            });
        }
    }

    fn init_rank_min_heaps(&mut self, node_idx: usize, slots: &[Option<SlotEntry>]) {
        let mut heaps: Vec<(usize, BinaryHeap<Reverse<(u64, usize)>>)> = Vec::new();
        let push_to = |heaps: &mut Vec<(usize, BinaryHeap<Reverse<(u64, usize)>>)>,
                       rank: usize,
                       cid: u64,
                       s: usize| {
            if let Some((_, h)) = heaps.iter_mut().find(|(r, _)| *r == rank) {
                h.push(Reverse((cid, s)));
            } else {
                let mut h = BinaryHeap::new();
                h.push(Reverse((cid, s)));
                heaps.push((rank, h));
            }
        };
        let nodes = &self.nodes;
        for &s in &nodes[node_idx].no_snap_slots {
            let cp = &slots[s]
                .as_ref()
                .expect("indexed no_snap slot live")
                .record
                .checkpoint;
            push_to(&mut heaps, cp.owner_rank, cp.checkpoint_id, s);
        }
        nodes[node_idx].children.for_each_child(|c| {
            for &(rank, s) in &nodes[c].best_no_snap_by_rank {
                push_to(&mut heaps, rank, Self::slot_checkpoint_id(slots, s), s);
            }
        });
        self.nodes[node_idx].rank_min_heaps = Some(Box::new(heaps));
    }

    fn recompute_best_no_snap_for_rank(
        &mut self,
        node_idx: usize,
        owner_rank: usize,
        slots: &[Option<SlotEntry>],
    ) -> Option<(u64, usize)> {
        if let Some(heaps) = self.nodes[node_idx].rank_min_heaps.as_mut() {
            let mut best: Option<(u64, usize)> = None;
            if let Some(pos) = heaps.iter().position(|(r, _)| *r == owner_rank) {
                let heap = &mut heaps[pos].1;
                while let Some(&Reverse((cid, s))) = heap.peek() {
                    let is_live = slots
                        .get(s)
                        .and_then(Option::as_ref)
                        .is_some_and(|e| e.record.checkpoint.checkpoint_id == cid);
                    if is_live {
                        best = Some((cid, s));
                        break;
                    }
                    heap.pop();
                }
                if best.is_none() {
                    heaps.swap_remove(pos);
                }
            }
            self.nodes[node_idx].set_best_no_snap_for_rank(owner_rank, best.map(|(_, s)| s));
            return best;
        }
        let mut best: Option<(u64, usize)> = None;
        let nodes = &self.nodes;
        for &s in &nodes[node_idx].no_snap_slots {
            let cp = &slots[s]
                .as_ref()
                .expect("indexed no_snap slot live")
                .record
                .checkpoint;
            if cp.owner_rank == owner_rank
                && best.is_none_or(|(best_id, _)| cp.checkpoint_id < best_id)
            {
                best = Some((cp.checkpoint_id, s));
            }
        }
        // Inspect each child's already-exact per-rank minimum without allocating.
        nodes[node_idx].children.for_each_child(|c| {
            if let Some(s) = nodes[c].best_no_snap_for_rank(owner_rank) {
                let id = Self::slot_checkpoint_id(slots, s);
                if best.is_none_or(|(best_id, _)| id < best_id) {
                    best = Some((id, s));
                }
            }
        });
        self.nodes[node_idx].set_best_no_snap_for_rank(owner_rank, best.map(|(_, s)| s));
        best
    }

    /// Insert live `slot_idx` (whose `slots[slot_idx]` is already populated with
    /// non-empty `block_digests`) into the Radix Trie. Returns `(node_idx, bucket_pos)`.
    fn insert(
        &mut self,
        slot_idx: usize,
        is_snap: bool,
        slots: &[Option<SlotEntry>],
    ) -> (usize, usize) {
        let cp = &slots[slot_idx]
            .as_ref()
            .expect("slot populated before trie insert")
            .record
            .checkpoint;
        let digests = &cp.block_digests;
        let total_len = digests.len();
        debug_assert!(total_len > 0);
        let owner_rank = cp.owner_rank;
        let checkpoint_id = cp.checkpoint_id;

        let mut u = 0usize;
        let mut pos = 0usize;
        let target_node = loop {
            let first_digest = digests[pos];
            let Some(child) = self.nodes[u].children.get(&first_digest) else {
                let leaf = self.alloc_node(TrieNode {
                    parent: u,
                    depth_start: pos,
                    depth_end: total_len,
                    rep_slot: slot_idx,
                    snap_slots: Vec::new(),
                    no_snap_slots: Vec::new(),
                    snap_subtree_count: 0,
                    no_snap_subtree_count: 0,
                    best_no_snap_by_rank: Vec::new(),
                    rank_min_heaps: None,
                    children: TrieChildren::Empty,
                });
                self.nodes[u].children.insert(first_digest, leaf);
                if self.nodes[u].rank_min_heaps.is_none()
                    && self.nodes[u].children.len() >= TRIE_HEAP_CHILDREN_MIN
                    && self.nodes[u].no_snap_subtree_count > 0
                {
                    self.init_rank_min_heaps(u, slots);
                }
                break leaf;
            };

            let child_depth_start = self.nodes[child].depth_start;
            let child_depth_end = self.nodes[child].depth_end;
            let child_rep = self.nodes[child].rep_slot;
            debug_assert_eq!(child_depth_start, pos);
            let rep_digests = &slots[child_rep]
                .as_ref()
                .expect("live trie rep_slot")
                .record
                .checkpoint
                .block_digests;
            let limit = total_len.min(child_depth_end);
            let mut matched = pos + 1;
            while matched < limit && digests[matched] == rep_digests[matched] {
                matched += 1;
            }

            if matched < child_depth_end {
                // Split `child` at `matched`: insert `mid` between `u` and `child`.
                let split_digest = rep_digests[matched];
                let mid = self.alloc_node(TrieNode {
                    parent: u,
                    depth_start: pos,
                    depth_end: matched,
                    rep_slot: child_rep,
                    snap_slots: Vec::new(),
                    no_snap_slots: Vec::new(),
                    snap_subtree_count: self.nodes[child].snap_subtree_count,
                    no_snap_subtree_count: self.nodes[child].no_snap_subtree_count,
                    best_no_snap_by_rank: self.nodes[child].best_no_snap_by_rank.clone(),
                    rank_min_heaps: None,
                    children: TrieChildren::One(split_digest, child),
                });
                self.nodes[child].parent = mid;
                self.nodes[child].depth_start = matched;
                self.nodes[u].children.set(&first_digest, mid);

                if matched == total_len {
                    break mid;
                }
                let leaf = self.alloc_node(TrieNode {
                    parent: mid,
                    depth_start: matched,
                    depth_end: total_len,
                    rep_slot: slot_idx,
                    snap_slots: Vec::new(),
                    no_snap_slots: Vec::new(),
                    snap_subtree_count: 0,
                    no_snap_subtree_count: 0,
                    best_no_snap_by_rank: Vec::new(),
                    rank_min_heaps: None,
                    children: TrieChildren::Empty,
                });
                self.nodes[mid].children.insert(digests[matched], leaf);
                break leaf;
            }

            // Entire edge matched.
            if child_depth_end == total_len {
                break child;
            }
            u = child;
            pos = child_depth_end;
        };

        let bucket_pos = if is_snap {
            let bucket = &mut self.nodes[target_node].snap_slots;
            let idx = bucket.len();
            bucket.push(slot_idx);
            idx
        } else {
            let bucket = &mut self.nodes[target_node].no_snap_slots;
            let idx = bucket.len();
            bucket.push(slot_idx);
            idx
        };

        // Propagate subtree counts and per-rank minimum-id summary to root.
        let mut curr = target_node;
        loop {
            let node = &mut self.nodes[curr];
            if is_snap {
                node.snap_subtree_count = node.snap_subtree_count.saturating_add(1);
            } else {
                let was_zero = node.no_snap_subtree_count == 0;
                node.no_snap_subtree_count = node.no_snap_subtree_count.saturating_add(1);
                Self::update_best_no_snap_on_insert(
                    node,
                    owner_rank,
                    slot_idx,
                    checkpoint_id,
                    slots,
                );
                if was_zero
                    && node.rank_min_heaps.is_none()
                    && node.children.len() >= TRIE_HEAP_CHILDREN_MIN
                {
                    node.rank_min_heaps = Some(Box::new(Vec::new()));
                }
                Self::push_rank_min_heap(node, owner_rank, checkpoint_id, slot_idx, slots);
            }
            if curr == 0 {
                break;
            }
            curr = node.parent;
        }

        (target_node, bucket_pos)
    }

    /// Remove `slot_idx` (already taken out of `slots[slot_idx]`) from `leaf_node`,
    /// pruning empty nodes, path-compressing 1-child internal nodes, repairing
    /// `rep_slot` in O(1), and updating per-rank minimum-id summaries bottom-up.
    fn remove(
        &mut self,
        leaf_node: usize,
        lookup_pos: usize,
        slot_idx: usize,
        is_snap: bool,
        owner_rank: usize,
        removed_digests: &[BlockDigest],
        slots: &mut [Option<SlotEntry>],
    ) {
        if is_snap {
            swap_remove_slot_ref(
                slots,
                &mut self.nodes[leaf_node].snap_slots,
                lookup_pos,
                |e, p| e.lookup_pos = p,
            );
        } else {
            swap_remove_slot_ref(
                slots,
                &mut self.nodes[leaf_node].no_snap_slots,
                lookup_pos,
                |e, p| e.lookup_pos = p,
            );
        }

        let mut curr = leaf_node;
        let mut need_best_recompute = !is_snap;
        let mut promoted_child_best: Option<(u64, usize)> = None;
        loop {
            if is_snap {
                self.nodes[curr].snap_subtree_count =
                    self.nodes[curr].snap_subtree_count.saturating_sub(1);
            } else {
                self.nodes[curr].no_snap_subtree_count =
                    self.nodes[curr].no_snap_subtree_count.saturating_sub(1);
                if self.nodes[curr].no_snap_subtree_count == 0 {
                    self.nodes[curr].rank_min_heaps = None;
                }
            }

            if let Some((cid, cslot)) = promoted_child_best.take() {
                Self::push_rank_min_heap(&mut self.nodes[curr], owner_rank, cid, cslot, slots);
            }

            if curr == 0 {
                if need_best_recompute
                    && self.nodes[0].best_no_snap_for_rank(owner_rank) == Some(slot_idx)
                {
                    let _ = self.recompute_best_no_snap_for_rank(0, owner_rank, slots);
                }
                break;
            }

            let parent = self.nodes[curr].parent;
            let curr_depth_start = self.nodes[curr].depth_start;
            let no_direct =
                self.nodes[curr].snap_slots.is_empty() && self.nodes[curr].no_snap_slots.is_empty();

            if no_direct && self.nodes[curr].children.is_empty() {
                self.nodes[parent]
                    .children
                    .remove(&removed_digests[curr_depth_start]);
                if self.nodes[parent].children.len() <= TRIE_HEAP_CHILDREN_DEMOTE {
                    self.nodes[parent].rank_min_heaps = None;
                }
                self.free_node(curr);
                curr = parent;
                continue;
            }

            if no_direct && self.nodes[curr].children.len() == 1 {
                let sole_child = self.nodes[curr]
                    .children
                    .take_sole_child()
                    .expect("children.len() == 1");
                self.nodes[sole_child].parent = parent;
                self.nodes[sole_child].depth_start = curr_depth_start;
                self.nodes[parent]
                    .children
                    .set(&removed_digests[curr_depth_start], sole_child);
                if need_best_recompute {
                    if self.nodes[curr].best_no_snap_for_rank(owner_rank) == Some(slot_idx) {
                        promoted_child_best = self.nodes[sole_child]
                            .best_no_snap_for_rank(owner_rank)
                            .map(|s| (Self::slot_checkpoint_id(slots, s), s));
                    } else {
                        need_best_recompute = false;
                    }
                }
                self.free_node(curr);
                curr = parent;
                continue;
            }

            if self.nodes[curr].rep_slot == slot_idx {
                let replacement = self.nodes[curr]
                    .snap_slots
                    .first()
                    .copied()
                    .or_else(|| self.nodes[curr].no_snap_slots.first().copied())
                    .unwrap_or_else(|| {
                        let any_child = self.nodes[curr]
                            .children
                            .any_child()
                            .expect("non-empty trie node must have child");
                        self.nodes[any_child].rep_slot
                    });
                debug_assert_ne!(replacement, slot_idx);
                self.nodes[curr].rep_slot = replacement;
            }

            if need_best_recompute {
                if self.nodes[curr].best_no_snap_for_rank(owner_rank) == Some(slot_idx) {
                    promoted_child_best =
                        self.recompute_best_no_snap_for_rank(curr, owner_rank, slots);
                } else {
                    // No ancestor can hold `slot_idx` as its minimum for `owner_rank`
                    // once a descendant already holds a strictly smaller `checkpoint_id`.
                    need_best_recompute = false;
                }
            }

            curr = parent;
        }
    }
}

/// Ranked Wide-mode cross-rank P2P prefix hydration candidate returned by
/// [`ParkedCheckpointStore::lookup_wide_peer_candidate`].
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug, Clone)]
pub(crate) struct WidePeerCandidate {
    pub(crate) record: ParkedCheckpointRecord,
    pub(crate) snapshot_row: usize,
    pub(crate) hit_blocks: usize,
    pub(crate) hit_tokens: usize,
    /// Number of KV pages on `dst_rank` that must be allocated and copied over
    /// PCIe P2P (missing whole blocks plus optional trailing partial page).
    pub(crate) missing_pages: usize,
}

impl PartialEq for WidePeerCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.record.checkpoint == other.record.checkpoint
            && self.record.snapshot_row == other.record.snapshot_row
            && self.record.snapshot_source == other.record.snapshot_source
            && self.snapshot_row == other.snapshot_row
            && self.hit_blocks == other.hit_blocks
            && self.hit_tokens == other.hit_tokens
            && self.missing_pages == other.missing_pages
    }
}

impl Eq for WidePeerCandidate {}

/// Linearizable outcome of [`ParkedCheckpointStore::try_retire_for_eviction`]
/// when an owner rank prepares to evict one resident `SessionCache` snapshot
/// row and release its physical KV pages.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EvictionRetireOutcome {
    /// Atomically removed `n >= 1` live parked checkpoint entries for
    /// `(owner_rank, snapshot_row)` with zero active peer P2P reader pins; the
    /// owner rank may now safely release the entry's KV pages and snapshot row.
    Retired(usize),
    /// No live or pinned-retired checkpoint existed for `(owner_rank, snapshot_row)`;
    /// safe for the owner rank to release the entry.
    NotRegistered,
    /// At least one peer rank currently holds an active cross-rank BAR1 P2P
    /// reader pin referencing `(owner_rank, snapshot_row)`. The owner rank MUST
    /// skip evicting this victim until the peer's DMA finishes and releases its
    /// pin.
    PinnedByPeer,
}

/// Bounded FIFO parked-checkpoint registry with indexed dedup/eviction/prune and
/// path-compressed Radix Trie hydration lookup.
pub(crate) struct ParkedCheckpointStore {
    max_capacity: usize,
    slots: Vec<Option<SlotEntry>>,
    free_slots: Vec<usize>,
    live_count: usize,
    /// Exact insertion-order `(slot_idx, checkpoint_id)` queue; removals leave
    /// tombstones skipped lazily during FIFO eviction and compacted past `2x`
    /// capacity.
    fifo: VecDeque<(usize, u64)>,
    next_checkpoint_id: u64,
    dedup_buckets: FastMap<DedupKey, Vec<usize>>,
    by_rank: FastMap<usize, Vec<usize>>,
    /// Counts only live, backed snapshot rows. Equal lengths can have
    /// different prompts, so retiring one must not hide another.
    snapshot_lengths: FastMap<usize, std::collections::BTreeMap<usize, usize>>,
    /// O(1) secondary index from `(owner_rank, snapshot_row)` to live arena
    /// `slot_idx`s so owner-side cache eviction can atomically check pins and
    /// retire matching checkpoints before freeing physical VRAM pages.
    by_rank_slot: FastMap<(usize, usize), Vec<usize>>,
    /// O(1) lookup from live `checkpoint_id` to its arena `slot_idx` for
    /// cross-rank reader pinning.
    by_checkpoint_id: FastMap<u64, usize>,
    /// Active cross-rank P2P reader pin counts for live checkpoints.
    /// Pinned checkpoints are skipped during FIFO capacity eviction so `src_rank`
    /// cannot reuse their pages/snapshot row while `dst_rank` DMA is in flight.
    active_pins: FastMap<u64, u32>,
    /// Total active cross-rank P2P reader pins (live + `pinned_retired`) keyed
    /// by `(owner_rank, snapshot_row)` for O(1) eviction protection.
    pinned_slot_refcount: FastMap<(usize, usize), u32>,
    /// Checkpoints retired from lookup indices (e.g., via `retain_rank_ids` or
    /// dedup replacement) while still holding `>= 1` cross-rank P2P reader pins.
    /// Kept here until `unpin_checkpoint` drains the last reader.
    pinned_retired: FastMap<u64, (ParkedCheckpointRecord, u32)>,
    /// Unified path-compressed Radix Trie indexing all snapshot and non-snapshot
    /// checkpoints with `block_digests.len() >= 1`.
    trie: BlockRadixTrie,
    /// Snapshot checkpoints with `block_digests.is_empty()` (`< page_tokens`).
    snap_zero_block: Vec<usize>,
    /// Cached `(world_size, page_tokens)` against which every live slot's
    /// `valid_for_geom` bit is synchronized.
    validated_geom: Option<(usize, usize)>,
    invalid_for_geom: usize,
    /// Bounded quarantine of `(owner_rank, snapshot_row, dedup_key)` identities
    /// whose hydrated restore was refused on a peer rank, blocking
    /// `ForceRepublishAll` from re-advertising the same broken row until
    /// `owner_rank` overwrites `snapshot_row` with a different prefix.
    quarantined_refused: HashSet<QuarantinedRefusedKey>,
    quarantined_refused_order: VecDeque<QuarantinedRefusedKey>,
}

impl ParkedCheckpointStore {
    #[must_use]
    pub(crate) fn new(max_capacity: usize) -> Self {
        Self {
            max_capacity: max_capacity.max(1),
            slots: Vec::new(),
            free_slots: Vec::new(),
            live_count: 0,
            fifo: VecDeque::new(),
            next_checkpoint_id: 0,
            dedup_buckets: FastMap::default(),
            by_rank: FastMap::default(),
            snapshot_lengths: FastMap::default(),
            by_rank_slot: FastMap::default(),
            by_checkpoint_id: FastMap::default(),
            active_pins: FastMap::default(),
            pinned_slot_refcount: FastMap::default(),
            pinned_retired: FastMap::default(),
            trie: BlockRadixTrie::new(),
            snap_zero_block: Vec::new(),
            validated_geom: None,
            invalid_for_geom: 0,
            quarantined_refused: HashSet::new(),
            quarantined_refused_order: VecDeque::new(),
        }
    }

    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.live_count
    }

    /// Acquire a cross-rank P2P reader pin for `checkpoint_id`, protecting its
    /// source pages and snapshot row against FIFO eviction until
    /// [`Self::unpin_checkpoint`] is called.
    ///
    /// Returns the cloned [`ParkedCheckpointRecord`] if live (or already
    /// retired-with-pins), or `None` if absent or if the pin counter would
    /// overflow `u32::MAX`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn pin_checkpoint(&mut self, checkpoint_id: u64) -> Option<ParkedCheckpointRecord> {
        if let Some(&slot_idx) = self.by_checkpoint_id.get(&checkpoint_id) {
            let entry = self.slots[slot_idx].as_ref()?;
            let count = self.active_pins.get(&checkpoint_id).copied().unwrap_or(0);
            let next = count.checked_add(1)?;
            let slot_key = entry
                .record
                .snapshot_row
                .map(|row| (entry.record.checkpoint.owner_rank, row));
            let next_slot_pins = if let Some(key) = slot_key {
                let cur = self.pinned_slot_refcount.get(&key).copied().unwrap_or(0);
                Some((key, cur.checked_add(1)?))
            } else {
                None
            };
            self.active_pins.insert(checkpoint_id, next);
            if let Some((key, val)) = next_slot_pins {
                self.pinned_slot_refcount.insert(key, val);
            }
            return Some(entry.record.clone());
        }
        if let Some((record, pins)) = self.pinned_retired.get_mut(&checkpoint_id) {
            let next = (*pins).checked_add(1)?;
            let slot_key = record
                .snapshot_row
                .map(|row| (record.checkpoint.owner_rank, row));
            let next_slot_pins = if let Some(key) = slot_key {
                let cur = self.pinned_slot_refcount.get(&key).copied().unwrap_or(0);
                Some((key, cur.checked_add(1)?))
            } else {
                None
            };
            *pins = next;
            if let Some((key, val)) = next_slot_pins {
                self.pinned_slot_refcount.insert(key, val);
            }
            return Some(record.clone());
        }
        None
    }

    /// Release one cross-rank P2P reader pin acquired via
    /// [`Self::pin_checkpoint`]. Returns `true` if a pin was released.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn unpin_checkpoint(&mut self, checkpoint_id: u64) -> bool {
        if let Some(pins) = self.active_pins.get_mut(&checkpoint_id) {
            let slot_key = self
                .by_checkpoint_id
                .get(&checkpoint_id)
                .and_then(|&slot_idx| self.slots[slot_idx].as_ref())
                .and_then(|entry| {
                    entry
                        .record
                        .snapshot_row
                        .map(|row| (entry.record.checkpoint.owner_rank, row))
                });
            if *pins > 1 {
                *pins -= 1;
            } else {
                self.active_pins.remove(&checkpoint_id);
            }
            if let Some(key) = slot_key {
                self.decrement_pinned_slot(key);
            }
            return true;
        }
        if let Some((record, pins)) = self.pinned_retired.get_mut(&checkpoint_id) {
            let slot_key = record
                .snapshot_row
                .map(|row| (record.checkpoint.owner_rank, row));
            if *pins > 1 {
                *pins -= 1;
            } else {
                self.pinned_retired.remove(&checkpoint_id);
            }
            if let Some(key) = slot_key {
                self.decrement_pinned_slot(key);
            }
            return true;
        }
        false
    }

    #[inline]
    fn decrement_pinned_slot(&mut self, key: (usize, usize)) {
        if let Some(cnt) = self.pinned_slot_refcount.get_mut(&key) {
            if *cnt > 1 {
                *cnt -= 1;
            } else {
                self.pinned_slot_refcount.remove(&key);
            }
        }
    }

    /// O(1) check for whether `(owner_rank, snapshot_row)` currently has any
    /// active cross-rank BAR1 P2P reader pin (live or retired-pending-unpin).
    #[cfg_attr(not(test), allow(dead_code))]
    #[must_use]
    pub(crate) fn is_rank_slot_pinned(&self, owner_rank: usize, snapshot_row: usize) -> bool {
        self.pinned_slot_refcount
            .contains_key(&(owner_rank, snapshot_row))
    }

    /// Snapshot of `snapshot_row`s owned by `owner_rank` that currently hold
    /// at least one active cross-rank BAR1 P2P reader pin (live or
    /// retired-pending-unpin). Wave-boundary VMM slot-graph builds call this
    /// once instead of taking the world live-state lock per cached entry; the
    /// returned order is unspecified, so callers iterate the pinned rows
    /// directly instead of scanning/sorting them under the world lock.
    #[must_use]
    pub(crate) fn pinned_snapshot_rows_for_rank(&self, owner_rank: usize) -> Vec<usize> {
        self.pinned_slot_refcount
            .keys()
            .filter_map(|&(rank, row)| (rank == owner_rank).then_some(row))
            .collect()
    }

    /// Atomically verify zero active peer P2P reader pins on
    /// `(owner_rank, snapshot_row)` and retire every live parked checkpoint
    /// referencing that slot before `owner_rank` releases its KV pages and
    /// snapshot row.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn try_retire_for_eviction(
        &mut self,
        owner_rank: usize,
        snapshot_row: usize,
    ) -> EvictionRetireOutcome {
        if self
            .pinned_slot_refcount
            .contains_key(&(owner_rank, snapshot_row))
        {
            return EvictionRetireOutcome::PinnedByPeer;
        }
        // Detach the whole bucket after the pin check. remove_slot still
        // repairs every other index, without swap-removing from this one.
        let Some(slot_indices) = self.by_rank_slot.remove(&(owner_rank, snapshot_row)) else {
            return EvictionRetireOutcome::NotRegistered;
        };
        let mut removed = 0usize;
        for slot_idx in slot_indices {
            if self.slots.get(slot_idx).and_then(Option::as_ref).is_some() {
                self.remove_slot(slot_idx);
                removed = removed.saturating_add(1);
            }
        }
        if removed > 0 {
            EvictionRetireOutcome::Retired(removed)
        } else {
            EvictionRetireOutcome::NotRegistered
        }
    }

    /// Retire every live parked checkpoint owned by `owner_rank` (preventing
    /// any new peer pins) and return [`EvictionRetireOutcome::PinnedByPeer`]
    /// until all in-flight peer pins on `owner_rank` have drained.
    pub(crate) fn try_retire_all_for_rank(&mut self, owner_rank: usize) -> EvictionRetireOutcome {
        let mut removed = 0usize;
        if let Some(slot_indices) = self.by_rank.remove(&owner_rank) {
            for slot_idx in slot_indices {
                if self.slots.get(slot_idx).and_then(Option::as_ref).is_some() {
                    self.remove_slot(slot_idx);
                    removed = removed.saturating_add(1);
                }
            }
        }
        let has_in_flight_pins = self
            .pinned_slot_refcount
            .keys()
            .any(|&(r, _)| r == owner_rank)
            || self
                .pinned_retired
                .values()
                .any(|(record, pins)| *pins > 0 && record.checkpoint.owner_rank == owner_rank)
            || self.active_pins.keys().any(|checkpoint_id| {
                self.by_checkpoint_id
                    .get(checkpoint_id)
                    .and_then(|&slot_idx| self.slots.get(slot_idx).and_then(Option::as_ref))
                    .is_some_and(|entry| entry.record.checkpoint.owner_rank == owner_rank)
            });
        if has_in_flight_pins {
            return EvictionRetireOutcome::PinnedByPeer;
        }
        if removed > 0 {
            EvictionRetireOutcome::Retired(removed)
        } else {
            EvictionRetireOutcome::NotRegistered
        }
    }

    fn record_quarantined_refused(&mut self, key: QuarantinedRefusedKey) {
        if !self.quarantined_refused.insert(key) {
            return;
        }
        self.quarantined_refused_order.push_back(key);
        while self.quarantined_refused.len() > MAX_QUARANTINED_REFUSED {
            if let Some(oldest) = self.quarantined_refused_order.pop_front() {
                self.quarantined_refused.remove(&oldest);
            } else {
                break;
            }
        }
    }

    /// Retire and quarantine a parked checkpoint whose hydrated restore was
    /// refused by a peer rank (`restore1` refusal / `invalidate_prefix_entry`).
    ///
    /// Immediately removes the checkpoint from live lookup indexes (preserving
    /// any concurrent peer DMA pins in `pinned_retired` without blocking) and
    /// records its `(owner_rank, snapshot_row, dedup_key)` in the bounded
    /// quarantine ring so subsequent `ForceRepublishAll` resyncs on `owner_rank`
    /// cannot re-advertise the refused row until `owner_rank` overwrites that
    /// snapshot slot with a different prefix.
    ///
    /// Returns `Some((owner_rank, snapshot_row))` when `checkpoint_id` matched a
    /// live or `pinned_retired` record, or `None` if already absent.
    pub(crate) fn retire_refused_checkpoint(
        &mut self,
        checkpoint_id: u64,
    ) -> Option<(usize, Option<usize>)> {
        if checkpoint_id == 0 {
            return None;
        }
        if let Some(&slot_idx) = self.by_checkpoint_id.get(&checkpoint_id) {
            let (owner_rank, snapshot_row, dedup_key) = {
                let entry = self.slots[slot_idx].as_ref()?;
                (
                    entry.record.checkpoint.owner_rank,
                    entry.record.snapshot_row,
                    entry.dedup_key,
                )
            };
            self.remove_slot(slot_idx);
            self.record_quarantined_refused(QuarantinedRefusedKey {
                owner_rank,
                snapshot_row,
                dedup_key,
            });
            return Some((owner_rank, snapshot_row));
        }
        if let Some((record, _)) = self.pinned_retired.get(&checkpoint_id) {
            let owner_rank = record.checkpoint.owner_rank;
            let snapshot_row = record.snapshot_row;
            let dedup_key = DedupKey {
                owner_rank,
                parked_tokens: record.checkpoint.parked_tokens,
                blocks_len: record.checkpoint.block_digests.len(),
                last_block: record.checkpoint.block_digests.last().copied(),
                tail_hash: hash_tail_tokens(&record.checkpoint.tail_tokens),
            };
            self.record_quarantined_refused(QuarantinedRefusedKey {
                owner_rank,
                snapshot_row,
                dedup_key,
            });
            return Some((owner_rank, snapshot_row));
        }
        None
    }

    /// Return whether `checkpoint_id` currently holds at least one cross-rank
    /// P2P reader pin (live or retired-pending-unpin).
    #[cfg_attr(not(test), allow(dead_code))]
    #[must_use]
    pub(crate) fn is_checkpoint_pinned(&self, checkpoint_id: u64) -> bool {
        self.active_pins.contains_key(&checkpoint_id)
            || self.pinned_retired.contains_key(&checkpoint_id)
    }

    /// Total number of distinct checkpoints currently holding cross-rank P2P
    /// reader pins (live + retired-pending-unpin).
    #[cfg_attr(not(test), allow(dead_code))]
    #[must_use]
    pub(crate) fn pinned_count(&self) -> usize {
        self.active_pins
            .len()
            .saturating_add(self.pinned_retired.len())
    }

    /// Total active reader pin refcount across all pinned checkpoints (live +
    /// retired-pending-unpin). Two concurrent peer readers pinned to the same
    /// checkpoint report `active_pin_ref_count() == 2` while `pinned_count() == 1`.
    #[cfg_attr(not(test), allow(dead_code))]
    #[must_use]
    pub(crate) fn active_pin_ref_count(&self) -> usize {
        let live_refs: usize = self.active_pins.values().map(|&refs| refs as usize).sum();
        let retired_refs: usize = self
            .pinned_retired
            .values()
            .map(|(_, refs)| *refs as usize)
            .sum();
        live_refs.saturating_add(retired_refs)
    }

    /// Collect all `checkpoint_id`s owned by `owner_rank` that currently hold
    /// cross-rank P2P reader pins so `owner_rank` keeps their backing KV pages
    /// and snapshot rows live until every peer DMA completes.
    #[cfg_attr(not(test), allow(dead_code))]
    #[must_use]
    pub(crate) fn pinned_checkpoint_ids_for_rank(&self, owner_rank: usize) -> HashSet<u64> {
        let mut out = HashSet::new();
        for &cid in self.active_pins.keys() {
            if let Some(&slot_idx) = self.by_checkpoint_id.get(&cid) {
                if self.slots[slot_idx]
                    .as_ref()
                    .is_some_and(|e| e.record.checkpoint.owner_rank == owner_rank)
                {
                    out.insert(cid);
                }
            }
        }
        for (&cid, (record, _)) in &self.pinned_retired {
            if record.checkpoint.owner_rank == owner_rank {
                out.insert(cid);
            }
        }
        out
    }

    fn remove_slot(&mut self, slot_idx: usize) {
        let Some(entry) = self.slots[slot_idx].take() else {
            return;
        };
        let checkpoint_id = entry.record.checkpoint.checkpoint_id;
        self.by_checkpoint_id.remove(&checkpoint_id);
        self.live_count = self.live_count.saturating_sub(1);
        self.free_slots.push(slot_idx);
        if self.validated_geom.is_some() && !entry.valid_for_geom {
            self.invalid_for_geom = self.invalid_for_geom.saturating_sub(1);
        }

        if let Some(bucket) = self.dedup_buckets.get_mut(&entry.dedup_key) {
            swap_remove_slot_ref(&mut self.slots, bucket, entry.dedup_pos, |e, p| {
                e.dedup_pos = p;
            });
            if bucket.is_empty() {
                self.dedup_buckets.remove(&entry.dedup_key);
            }
        }

        let owner_rank = entry.record.checkpoint.owner_rank;
        if let Some(rank_vec) = self.by_rank.get_mut(&owner_rank) {
            swap_remove_slot_ref(&mut self.slots, rank_vec, entry.rank_pos, |e, p| {
                e.rank_pos = p;
            });
            if rank_vec.is_empty() {
                self.by_rank.remove(&owner_rank);
            }
        }
        if let Some(row) = entry.record.snapshot_row {
            let lengths = self
                .snapshot_lengths
                .get_mut(&owner_rank)
                .expect("live snapshot rank");
            let tokens = entry.record.checkpoint.parked_tokens;
            let count = lengths.get_mut(&tokens).expect("live snapshot length");
            *count -= 1;
            if *count == 0 {
                lengths.remove(&tokens);
                if lengths.is_empty() {
                    self.snapshot_lengths.remove(&owner_rank);
                }
            }
            let key = (owner_rank, row);
            if let Some(slot_vec) = self.by_rank_slot.get_mut(&key) {
                swap_remove_slot_ref(&mut self.slots, slot_vec, entry.rank_slot_pos, |e, p| {
                    e.rank_slot_pos = p;
                });
                if slot_vec.is_empty() {
                    self.by_rank_slot.remove(&key);
                }
            }
        }

        match entry.lookup_bucket {
            LookupBucket::TrieSnap { node } => {
                self.trie.remove(
                    node,
                    entry.lookup_pos,
                    slot_idx,
                    true,
                    owner_rank,
                    &entry.record.checkpoint.block_digests,
                    &mut self.slots,
                );
            }
            LookupBucket::SnapZero => {
                swap_remove_slot_ref(
                    &mut self.slots,
                    &mut self.snap_zero_block,
                    entry.lookup_pos,
                    |e, p| {
                        e.lookup_pos = p;
                    },
                );
            }
            LookupBucket::TrieNoSnap { node } => {
                self.trie.remove(
                    node,
                    entry.lookup_pos,
                    slot_idx,
                    false,
                    owner_rank,
                    &entry.record.checkpoint.block_digests,
                    &mut self.slots,
                );
            }
            LookupBucket::None => {}
        }

        if let Some(pins) = self.active_pins.remove(&checkpoint_id) {
            if pins > 0 {
                self.pinned_retired
                    .insert(checkpoint_id, (entry.record, pins));
            }
        }
    }

    /// O(k) removal of specific `checkpoint_id`s owned by `owner_rank` from all
    /// live lookup indices without allocating a `live_ids` set or scanning
    /// `by_rank` (used on pure cold VMM demotions for non-snapshot checkpoints).
    pub(crate) fn remove_checkpoint_ids_for_rank(
        &mut self,
        owner_rank: usize,
        ids: &[u64],
    ) -> usize {
        let mut removed = 0usize;
        for &cid in ids {
            let Some(&slot_idx) = self.by_checkpoint_id.get(&cid) else {
                continue;
            };
            let matches_rank = self.slots[slot_idx]
                .as_ref()
                .is_some_and(|e| e.record.checkpoint.owner_rank == owner_rank);
            if matches_rank {
                self.remove_slot(slot_idx);
                removed += 1;
            }
        }
        removed
    }

    fn evict_oldest_fifo(&mut self) {
        let mut skipped_pinned: Vec<(usize, u64)> = Vec::new();
        while let Some((slot_idx, expected_id)) = self.fifo.pop_front() {
            let live_match = self.slots[slot_idx]
                .as_ref()
                .is_some_and(|e| e.record.checkpoint.checkpoint_id == expected_id);
            if !live_match {
                continue;
            }
            if self.active_pins.contains_key(&expected_id) {
                skipped_pinned.push((slot_idx, expected_id));
                continue;
            }
            self.remove_slot(slot_idx);
            break;
        }
        for item in skipped_pinned.into_iter().rev() {
            self.fifo.push_front(item);
        }
    }

    fn maybe_compact_fifo(&mut self) {
        let limit = self.max_capacity.saturating_mul(2);
        if self.fifo.len() <= limit {
            return;
        }
        let slots = &self.slots;
        self.fifo.retain(|&(slot_idx, expected_id)| {
            slots
                .get(slot_idx)
                .and_then(Option::as_ref)
                .is_some_and(|e| e.record.checkpoint.checkpoint_id == expected_id)
        });
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn register(
        &mut self,
        owner_rank: usize,
        parked_tokens: usize,
        block_digests: Vec<BlockDigest>,
        tail_tokens: Vec<u32>,
        page_ids: Vec<u32>,
        snapshot_row: Option<usize>,
    ) -> u64 {
        self.register_with_source(
            owner_rank,
            parked_tokens,
            block_digests,
            tail_tokens,
            page_ids,
            snapshot_row,
            snapshot_row.map(PeerStateRowSource::StatePoolRow),
        )
        .0
    }

    /// Return the published ID and the exact same-history ID it superseded.
    /// Capacity eviction and refused registration are not replacements.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn register_with_source(
        &mut self,
        owner_rank: usize,
        parked_tokens: usize,
        block_digests: Vec<BlockDigest>,
        tail_tokens: Vec<u32>,
        page_ids: Vec<u32>,
        snapshot_row: Option<usize>,
        snapshot_source: Option<PeerStateRowSource>,
    ) -> (u64, Option<u64>) {
        let snapshot_source = snapshot_row.and(snapshot_source);
        let has_snapshot_row = snapshot_row.is_some() && snapshot_source.is_some();
        let stored_snapshot_row = has_snapshot_row.then_some(snapshot_row).flatten();

        let dedup_key = DedupKey {
            owner_rank,
            parked_tokens,
            blocks_len: block_digests.len(),
            last_block: block_digests.last().copied(),
            tail_hash: hash_tail_tokens(&tail_tokens),
        };

        if !self.quarantined_refused.is_empty() {
            let quarantine_key = QuarantinedRefusedKey {
                owner_rank,
                snapshot_row: stored_snapshot_row,
                dedup_key,
            };
            if self.quarantined_refused.contains(&quarantine_key) {
                return (0, None);
            }
            if let Some(row) = stored_snapshot_row {
                if self
                    .quarantined_refused
                    .iter()
                    .any(|k| k.owner_rank == owner_rank && k.snapshot_row == Some(row))
                {
                    self.quarantined_refused
                        .retain(|k| !(k.owner_rank == owner_rank && k.snapshot_row == Some(row)));
                    self.quarantined_refused_order
                        .retain(|k| !(k.owner_rank == owner_rank && k.snapshot_row == Some(row)));
                }
            }
        }

        self.next_checkpoint_id = self.next_checkpoint_id.saturating_add(1);
        let id = self.next_checkpoint_id;

        // A bucket can contain hash collisions, but only one exact history:
        // each insertion removes that history's previous live representative.
        let replaced = self.dedup_buckets.get(&dedup_key).and_then(|bucket| {
            bucket.iter().find_map(|&slot_idx| {
                let cp = &self.slots[slot_idx].as_ref()?.record.checkpoint;
                (cp.owner_rank == owner_rank
                    && cp.parked_tokens == parked_tokens
                    && cp.block_digests == block_digests
                    && cp.tail_tokens == tail_tokens)
                    .then_some((slot_idx, cp.checkpoint_id))
            })
        });
        if let Some((slot_idx, _)) = replaced {
            self.remove_slot(slot_idx);
        }

        if self.live_count >= self.max_capacity {
            self.evict_oldest_fifo();
        }

        let has_blocks = !block_digests.is_empty();

        let record = ParkedCheckpointRecord {
            checkpoint: ParkedCheckpoint {
                checkpoint_id: id,
                owner_rank,
                parked_tokens,
                block_digests,
                tail_tokens,
                page_ids,
                has_snapshot_row,
            },
            snapshot_row: stored_snapshot_row,
            snapshot_source,
        };

        let valid_for_geom = if let Some((ws, pt)) = self.validated_geom {
            let ok = validate_parked_checkpoint(&record.checkpoint, ws, pt).is_ok();
            if !ok {
                self.invalid_for_geom = self.invalid_for_geom.saturating_add(1);
            }
            ok
        } else {
            false
        };

        let slot_idx = if let Some(free) = self.free_slots.pop() {
            free
        } else {
            let idx = self.slots.len();
            self.slots.push(None);
            idx
        };

        let dedup_bucket = self.dedup_buckets.entry(dedup_key).or_default();
        let dedup_pos = dedup_bucket.len();
        dedup_bucket.push(slot_idx);

        let rank_vec = self.by_rank.entry(owner_rank).or_default();
        let rank_pos = rank_vec.len();
        rank_vec.push(slot_idx);
        let rank_slot_pos = if let Some(row) = record.snapshot_row {
            // register_with_source normalizes unbacked rows to None above.
            *self
                .snapshot_lengths
                .entry(owner_rank)
                .or_default()
                .entry(parked_tokens)
                .or_default() += 1;
            let slot_vec = self.by_rank_slot.entry((owner_rank, row)).or_default();
            let pos = slot_vec.len();
            slot_vec.push(slot_idx);
            pos
        } else {
            0
        };
        self.by_checkpoint_id.insert(id, slot_idx);

        // Populate `self.slots[slot_idx]` before trie insertion so `rep_slot`
        // can reference its `block_digests` immediately with zero copies.
        self.slots[slot_idx] = Some(SlotEntry {
            record,
            dedup_key,
            dedup_pos,
            rank_pos,
            rank_slot_pos,
            lookup_bucket: LookupBucket::None,
            lookup_pos: 0,
            valid_for_geom,
        });

        let (lookup_bucket, lookup_pos) = if has_snapshot_row {
            if has_blocks {
                let (node, pos) = self.trie.insert(slot_idx, true, &self.slots);
                (LookupBucket::TrieSnap { node }, pos)
            } else {
                let pos = self.snap_zero_block.len();
                self.snap_zero_block.push(slot_idx);
                (LookupBucket::SnapZero, pos)
            }
        } else if has_blocks {
            let (node, pos) = self.trie.insert(slot_idx, false, &self.slots);
            (LookupBucket::TrieNoSnap { node }, pos)
        } else {
            (LookupBucket::None, 0)
        };

        if let Some(entry) = self.slots[slot_idx].as_mut() {
            entry.lookup_bucket = lookup_bucket;
            entry.lookup_pos = lookup_pos;
        }
        self.live_count = self.live_count.saturating_add(1);
        self.fifo.push_back((slot_idx, id));
        self.maybe_compact_fifo();
        (id, replaced.map(|(_, old)| old))
    }

    pub(crate) fn retain_rank_ids(&mut self, owner_rank: usize, live_ids: &HashSet<u64>) {
        let Some(rank_vec) = self.by_rank.get(&owner_rank) else {
            return;
        };
        let mut to_remove: Vec<usize> = Vec::new();
        for &slot_idx in rank_vec {
            if let Some(entry) = self.slots[slot_idx].as_ref() {
                if !live_ids.contains(&entry.record.checkpoint.checkpoint_id) {
                    to_remove.push(slot_idx);
                }
            }
        }
        for slot_idx in to_remove {
            self.remove_slot(slot_idx);
        }
        self.maybe_compact_fifo();
    }

    fn ensure_validated_for(&mut self, world_size: usize, page_tokens: usize) -> Result<()> {
        let geom = (world_size, page_tokens);
        if self.validated_geom != Some(geom) {
            let mut invalid = 0usize;
            for entry in self.slots.iter_mut().flatten() {
                let ok =
                    validate_parked_checkpoint(&entry.record.checkpoint, world_size, page_tokens)
                        .is_ok();
                entry.valid_for_geom = ok;
                if !ok {
                    invalid += 1;
                }
            }
            self.validated_geom = Some(geom);
            self.invalid_for_geom = invalid;
        }
        if self.invalid_for_geom > 0 {
            // Replay exact FIFO insertion order so the returned error matches
            // the first failing checkpoint in `Vec<ParkedCheckpointRecord>`.
            for &(slot_idx, expected_id) in &self.fifo {
                if let Some(entry) = self.slots[slot_idx]
                    .as_ref()
                    .filter(|e| e.record.checkpoint.checkpoint_id == expected_id)
                {
                    validate_parked_checkpoint(&entry.record.checkpoint, world_size, page_tokens)?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lookup_hydration<S>(
        &mut self,
        prompt_blocks: &[BlockDigest],
        prompt_tokens: usize,
        prompt_token_ids: Option<&[u32]>,
        world_size: usize,
        peer_cached_blocks: &[S],
        peer_free_pages: &[usize],
        geometry: TransferGeometry,
        allow_exact_resume: bool,
    ) -> Result<Option<(CheckpointHydrationPlan, Option<usize>)>>
    where
        S: std::borrow::Borrow<BTreeSet<BlockDigest>>,
    {
        if self.live_count == 0 || (prompt_blocks.is_empty() && prompt_token_ids.is_none()) {
            return Ok(None);
        }
        validate_hydration_inputs(world_size, peer_cached_blocks, peer_free_pages, geometry)?;
        if prompt_tokens == 0 {
            return Ok(None);
        }
        self.ensure_validated_for(world_size, geometry.page_tokens)?;

        let page_tokens = geometry.page_tokens;
        let max_hit_blocks = if prompt_tokens.is_multiple_of(page_tokens) {
            prompt_blocks.len().saturating_sub(1)
        } else {
            prompt_blocks.len()
        };
        let max_snap_tokens = if allow_exact_resume {
            prompt_tokens
        } else {
            prompt_tokens.saturating_sub(1)
        };
        let max_snap_blocks = (max_snap_tokens / page_tokens).min(prompt_blocks.len());

        let mut best: Option<(usize, usize, usize)> = None;
        let mut cached_missing: Option<HydrationTieCache> = None;

        // 1. Snapshot checkpoints with >= 1 whole block: descend the compressed
        //    Radix Trie once along `prompt_blocks[..max_snap_blocks]` while
        //    `snap_subtree_count > 0`, collecting matched snapshot nodes and
        //    checking them in strictly descending block-length order.
        if max_snap_blocks > 0 && self.trie.nodes[0].snap_subtree_count > 0 {
            let mut matched_stack = [0usize; 64];
            let mut matched_len = 0usize;
            let mut matched_heap: Vec<usize> = Vec::new();
            let mut u = 0usize;
            let mut u_depth = 0usize;
            while u_depth < max_snap_blocks {
                let Some(child) = self.trie.nodes[u].children.get(&prompt_blocks[u_depth]) else {
                    break;
                };
                let cn = &self.trie.nodes[child];
                if cn.snap_subtree_count == 0 || cn.depth_end > max_snap_blocks {
                    break;
                }
                if cn.depth_end > cn.depth_start + 1 {
                    let rep_blocks = &self.slots[cn.rep_slot]
                        .as_ref()
                        .expect("live trie rep slot")
                        .record
                        .checkpoint
                        .block_digests;
                    if prompt_blocks[cn.depth_start + 1..cn.depth_end]
                        != rep_blocks[cn.depth_start + 1..cn.depth_end]
                    {
                        break;
                    }
                }
                u = child;
                u_depth = cn.depth_end;
                if !cn.snap_slots.is_empty() {
                    if matched_heap.is_empty() && matched_len < matched_stack.len() {
                        matched_stack[matched_len] = u;
                        matched_len += 1;
                    } else {
                        if matched_heap.is_empty() {
                            matched_heap.extend_from_slice(&matched_stack[..matched_len]);
                        }
                        matched_heap.push(u);
                    }
                }
            }

            let matched_nodes: &[usize] = if matched_heap.is_empty() {
                &matched_stack[..matched_len]
            } else {
                &matched_heap
            };
            for &node_idx in matched_nodes.iter().rev() {
                let expected_blocks = self.trie.nodes[node_idx].depth_end;
                for &slot_idx in &self.trie.nodes[node_idx].snap_slots {
                    let record = &self.slots[slot_idx]
                        .as_ref()
                        .expect("indexed snap slot live")
                        .record;
                    // Narrow burst-and-return hydration passes `snapshot_row`
                    // directly to `state_pool` / Narrow `RESTORE`; virtual
                    // `SnapshotOverflow` entries stay exclusively on the Wide
                    // peer hydration path.
                    if !matches!(
                        record.snapshot_source,
                        Some(PeerStateRowSource::StatePoolRow(_))
                    ) {
                        continue;
                    }
                    let cp = &record.checkpoint;
                    let cur_best_tokens = best.map_or(0, |(_, _, t)| t);
                    // The Radix Trie descent already proved `prompt_blocks[..expected_blocks]
                    // == cp.block_digests[..expected_blocks]`, and `ensure_validated_for`
                    // proved `cp.parked_tokens / page_tokens == expected_blocks`. Only the
                    // token bound and optional partial tail remain to check.
                    if cp.parked_tokens == 0
                        || cp.parked_tokens > max_snap_tokens
                        || cp.parked_tokens < cur_best_tokens
                    {
                        continue;
                    }
                    let expected_tail = cp.parked_tokens % page_tokens;
                    if expected_tail > 0 {
                        let Some(ids) = prompt_token_ids else {
                            continue;
                        };
                        let tail_start = expected_blocks.saturating_mul(page_tokens);
                        if ids.len() < cp.parked_tokens
                            || ids[tail_start..cp.parked_tokens] != cp.tail_tokens[..]
                        {
                            continue;
                        }
                    }
                    let (hit_blocks, hit_tokens) = (expected_blocks, cp.parked_tokens);
                    debug_assert_eq!(
                        match_parked_checkpoint(
                            cp,
                            prompt_blocks,
                            prompt_tokens,
                            prompt_token_ids,
                            max_hit_blocks,
                            page_tokens,
                            allow_exact_resume,
                            cur_best_tokens,
                        ),
                        Some((hit_blocks, hit_tokens))
                    );
                    let best_ref = best.map(|(s, b, t)| {
                        (
                            &self.slots[s]
                                .as_ref()
                                .expect("best slot live")
                                .record
                                .checkpoint,
                            b,
                            t,
                        )
                    });
                    if checkpoint_beats_current(
                        best_ref,
                        cp,
                        hit_blocks,
                        hit_tokens,
                        prompt_blocks,
                        world_size,
                        peer_cached_blocks,
                        &mut cached_missing,
                    ) {
                        best = Some((slot_idx, hit_blocks, hit_tokens));
                    }
                }
                if best.is_some() {
                    break;
                }
            }
        }

        // 2. Sub-block (`< page_tokens`) snapshot checkpoints: only reachable
        //    when no `>= 1`-block snapshot checkpoint matched.
        if best.is_none() && !self.snap_zero_block.is_empty() {
            for &slot_idx in &self.snap_zero_block {
                let record = &self.slots[slot_idx]
                    .as_ref()
                    .expect("indexed zero-block snap slot live")
                    .record;
                if !matches!(
                    record.snapshot_source,
                    Some(PeerStateRowSource::StatePoolRow(_))
                ) {
                    continue;
                }
                let cp = &record.checkpoint;
                let cur_best_tokens = best.map_or(0, |(_, _, t)| t);
                let Some((hit_blocks, hit_tokens)) = match_parked_checkpoint(
                    cp,
                    prompt_blocks,
                    prompt_tokens,
                    prompt_token_ids,
                    max_hit_blocks,
                    page_tokens,
                    allow_exact_resume,
                    cur_best_tokens,
                ) else {
                    continue;
                };
                let best_ref = best.map(|(s, b, t)| {
                    (
                        &self.slots[s]
                            .as_ref()
                            .expect("best slot live")
                            .record
                            .checkpoint,
                        b,
                        t,
                    )
                });
                if checkpoint_beats_current(
                    best_ref,
                    cp,
                    hit_blocks,
                    hit_tokens,
                    prompt_blocks,
                    world_size,
                    peer_cached_blocks,
                    &mut cached_missing,
                ) {
                    best = Some((slot_idx, hit_blocks, hit_tokens));
                }
            }
        }

        // 3. Non-snapshot whole-block checkpoints: descend the Radix Trie once
        //    to the deepest matching node with `no_snap_subtree_count > 0` and
        //    evaluate only that node's per-rank minimum-`checkpoint_id` summary.
        if self.trie.nodes[0].no_snap_subtree_count > 0
            && max_hit_blocks > 0
            && !prompt_blocks.is_empty()
        {
            let mut deepest: Option<(usize, usize)> = None;
            let mut u = 0usize;
            let mut u_depth = 0usize;
            while u_depth < max_hit_blocks {
                let Some(child) = self.trie.nodes[u].children.get(&prompt_blocks[u_depth]) else {
                    break;
                };
                let cn = &self.trie.nodes[child];
                if cn.no_snap_subtree_count == 0 {
                    break;
                }
                let edge_limit = cn.depth_end.min(max_hit_blocks);
                let mut matched = cn.depth_start + 1;
                if matched < edge_limit {
                    let rep_blocks = &self.slots[cn.rep_slot]
                        .as_ref()
                        .expect("live trie rep slot")
                        .record
                        .checkpoint
                        .block_digests;
                    while matched < edge_limit && prompt_blocks[matched] == rep_blocks[matched] {
                        matched += 1;
                    }
                }
                deepest = Some((child, matched));
                if matched < cn.depth_end {
                    break;
                }
                u = child;
                u_depth = cn.depth_end;
            }
            if let Some((node_idx, hit_blocks)) = deepest {
                let hit_tokens = hit_blocks.saturating_mul(page_tokens);
                if best.is_none_or(|(_, _, cur_tokens)| hit_tokens >= cur_tokens) {
                    for &(_, slot_idx) in &self.trie.nodes[node_idx].best_no_snap_by_rank {
                        let cp = &self.slots[slot_idx]
                            .as_ref()
                            .expect("indexed no-snap slot live")
                            .record
                            .checkpoint;
                        debug_assert_eq!(
                            match_parked_checkpoint(
                                cp,
                                prompt_blocks,
                                prompt_tokens,
                                prompt_token_ids,
                                max_hit_blocks,
                                page_tokens,
                                allow_exact_resume,
                                best.map_or(0, |(_, _, t)| t),
                            ),
                            Some((hit_blocks, hit_tokens))
                        );
                        let best_ref = best.map(|(s, b, t)| {
                            (
                                &self.slots[s]
                                    .as_ref()
                                    .expect("best slot live")
                                    .record
                                    .checkpoint,
                                b,
                                t,
                            )
                        });
                        if checkpoint_beats_current(
                            best_ref,
                            cp,
                            hit_blocks,
                            hit_tokens,
                            prompt_blocks,
                            world_size,
                            peer_cached_blocks,
                            &mut cached_missing,
                        ) {
                            best = Some((slot_idx, hit_blocks, hit_tokens));
                        }
                    }
                }
            }
        }

        let Some((best_slot, hit_blocks, hit_tokens)) = best else {
            return Ok(None);
        };
        let record = &self.slots[best_slot]
            .as_ref()
            .expect("best slot live")
            .record;
        let plan = build_checkpoint_hydration_plan(
            &record.checkpoint,
            hit_blocks,
            hit_tokens,
            world_size,
            peer_cached_blocks,
            peer_free_pages,
            geometry,
        )?;
        Ok(Some((plan, record.snapshot_row)))
    }

    /// Maximum `parked_tokens` among live snapshot checkpoints owned by
    /// `owner_rank` (`0` when `owner_rank` holds no eligible snapshot row).
    #[must_use]
    pub(crate) fn max_snapshot_tokens_for_rank(&self, owner_rank: usize) -> usize {
        self.snapshot_lengths
            .get(&owner_rank)
            .and_then(|lengths| lengths.last_key_value())
            .map_or(0, |(&tokens, _)| tokens)
    }

    /// Maximum `parked_tokens` among live snapshot checkpoints owned by any
    /// rank `>= min_rank` (overflow bucket for synthetic ranks outside
    /// `0..world_size`).
    #[must_use]
    pub(crate) fn max_snapshot_tokens_for_ranks_at_least(&self, min_rank: usize) -> usize {
        self.snapshot_lengths
            .iter()
            .filter(|&(&rank, _)| rank >= min_rank)
            .filter_map(|(_, lengths)| lengths.last_key_value().map(|(&tokens, _)| tokens))
            .max()
            .unwrap_or(0)
    }

    /// Find the highest-value parked peer snapshot checkpoint owned by a rank
    /// other than `dst_rank` for Wide-mode cross-rank P2P prefix hydration.
    ///
    /// Reuses the path-compressed Radix Trie (`O(LCP)` descent over `snap_slots`)
    /// and checks matched depths strictly descending, breaking ties by:
    /// 1. longest exact prefix (`hit_tokens` descending),
    /// 2. fewest missing pages on `dst_rank` (`missing_pages` ascending),
    /// 3. lowest `checkpoint_id` (deterministic FIFO order).
    ///
    /// Resolves `dst_cached_blocks` lazily via `get_dst_cached` ONLY if at
    /// least one peer snapshot actually matches `[0..expected_blocks]` above
    /// `local_hit_tokens + min_gain_tokens`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lookup_wide_peer_candidate_with_cached<'a>(
        &mut self,
        dst_rank: usize,
        prompt_blocks: &[BlockDigest],
        prompt_tokens: usize,
        prompt_token_ids: Option<&[u32]>,
        world_size: usize,
        page_tokens: usize,
        local_hit_tokens: usize,
        min_gain_tokens: usize,
        mut get_dst_cached: impl FnMut() -> &'a BTreeSet<BlockDigest>,
        allow_exact_resume: bool,
    ) -> Result<Option<WidePeerCandidate>> {
        ensure!(
            world_size >= 2,
            "wide peer lookup requires world_size >= 2, got {world_size}"
        );
        ensure!(
            dst_rank < world_size,
            "wide peer lookup dst_rank {dst_rank} outside world_size {world_size}"
        );
        ensure!(page_tokens > 0, "wide peer lookup requires page_tokens > 0");

        if self.live_count == 0
            || prompt_tokens == 0
            || (prompt_blocks.is_empty() && prompt_token_ids.is_none())
        {
            return Ok(None);
        }
        self.ensure_validated_for(world_size, page_tokens)?;

        let max_snap_tokens = if allow_exact_resume {
            prompt_tokens
        } else {
            prompt_tokens.saturating_sub(1)
        };
        let min_required_tokens = local_hit_tokens.saturating_add(min_gain_tokens).max(1);
        if max_snap_tokens < min_required_tokens {
            return Ok(None);
        }
        let max_snap_blocks = (max_snap_tokens / page_tokens).min(prompt_blocks.len());

        // `(slot_idx, hit_blocks, hit_tokens, missing_pages, checkpoint_id)`
        let mut best: Option<(usize, usize, usize, usize, u64)> = None;

        let mut consider_slot =
            |slot_idx: usize,
             expected_blocks: usize,
             slots: &[Option<SlotEntry>],
             cached_missing_whole: &mut Option<usize>,
             best: &mut Option<(usize, usize, usize, usize, u64)>| {
                let record = &slots[slot_idx]
                    .as_ref()
                    .expect("indexed snap slot live")
                    .record;
                let cp = &record.checkpoint;
                if cp.owner_rank == dst_rank
                    || record.snapshot_row.is_none()
                    || record.snapshot_source.is_none()
                    || !cp.has_snapshot_row
                {
                    return;
                }
                if cp.parked_tokens < min_required_tokens || cp.parked_tokens > max_snap_tokens {
                    return;
                }
                if let Some((_, _, best_tokens, _, _)) = *best {
                    if cp.parked_tokens < best_tokens {
                        return;
                    }
                }
                let expected_tail = cp.parked_tokens % page_tokens;
                if expected_tail > 0 {
                    let Some(ids) = prompt_token_ids else {
                        return;
                    };
                    let tail_start = expected_blocks.saturating_mul(page_tokens);
                    if ids.len() < cp.parked_tokens
                        || ids[tail_start..cp.parked_tokens] != cp.tail_tokens[..]
                    {
                        return;
                    }
                }
                // Every slot at `node_idx` shares `prompt_blocks[..expected_blocks]`,
                // so resolve `dst_cached_blocks` and compute `missing_whole` lazily
                // at most once per matched node (never on `no_candidate` misses).
                let missing_whole = *cached_missing_whole.get_or_insert_with(|| {
                    let dst_cached_blocks = get_dst_cached();
                    cp.block_digests
                        .iter()
                        .filter(|d| !dst_cached_blocks.contains(*d))
                        .count()
                });
                let trailing_page = usize::from(cp.page_ids.len() > expected_blocks);
                let missing_pages = missing_whole.saturating_add(trailing_page);

                let beats = match *best {
                    None => true,
                    Some((_, _, best_tokens, best_missing, best_id)) => {
                        cp.parked_tokens > best_tokens
                            || (cp.parked_tokens == best_tokens
                                && (missing_pages < best_missing
                                    || (missing_pages == best_missing
                                        && cp.checkpoint_id < best_id)))
                    }
                };
                if beats {
                    *best = Some((
                        slot_idx,
                        expected_blocks,
                        cp.parked_tokens,
                        missing_pages,
                        cp.checkpoint_id,
                    ));
                }
            };

        // 1. Snapshot checkpoints with >= 1 whole block: O(LCP) Radix Trie
        //    descent over `snap_slots`, evaluated in strictly descending block
        //    length so the deepest node yielding a peer hit is guaranteed optimal.
        if max_snap_blocks > 0 && self.trie.nodes[0].snap_subtree_count > 0 {
            let mut matched_stack = [0usize; 64];
            let mut matched_len = 0usize;
            let mut matched_heap: Vec<usize> = Vec::new();
            let mut u = 0usize;
            let mut u_depth = 0usize;
            while u_depth < max_snap_blocks {
                let Some(child) = self.trie.nodes[u].children.get(&prompt_blocks[u_depth]) else {
                    break;
                };
                let cn = &self.trie.nodes[child];
                if cn.snap_subtree_count == 0 || cn.depth_end > max_snap_blocks {
                    break;
                }
                if cn.depth_end > cn.depth_start + 1 {
                    let rep_blocks = &self.slots[cn.rep_slot]
                        .as_ref()
                        .expect("live trie rep slot")
                        .record
                        .checkpoint
                        .block_digests;
                    if prompt_blocks[cn.depth_start + 1..cn.depth_end]
                        != rep_blocks[cn.depth_start + 1..cn.depth_end]
                    {
                        break;
                    }
                }
                u = child;
                u_depth = cn.depth_end;
                if !cn.snap_slots.is_empty() {
                    if matched_heap.is_empty() && matched_len < matched_stack.len() {
                        matched_stack[matched_len] = u;
                        matched_len += 1;
                    } else {
                        if matched_heap.is_empty() {
                            matched_heap.extend_from_slice(&matched_stack[..matched_len]);
                        }
                        matched_heap.push(u);
                    }
                }
            }

            let matched_nodes: &[usize] = if matched_heap.is_empty() {
                &matched_stack[..matched_len]
            } else {
                &matched_heap
            };
            for &node_idx in matched_nodes.iter().rev() {
                let expected_blocks = self.trie.nodes[node_idx].depth_end;
                // Stop early if even the maximum possible token count at this
                // depth cannot satisfy `min_required_tokens`.
                if expected_blocks
                    .saturating_add(1)
                    .saturating_mul(page_tokens)
                    .saturating_sub(1)
                    < min_required_tokens
                {
                    break;
                }
                let mut node_missing_whole: Option<usize> = None;
                for &slot_idx in &self.trie.nodes[node_idx].snap_slots {
                    consider_slot(
                        slot_idx,
                        expected_blocks,
                        &self.slots,
                        &mut node_missing_whole,
                        &mut best,
                    );
                }
                if best.is_some() {
                    break;
                }
            }
        }

        // 2. Sub-block (`< page_tokens`) snapshot checkpoints: reachable only
        //    when no `>= 1`-block peer snapshot matched and `min_required_tokens`
        //    is below one full page.
        if best.is_none() && min_required_tokens < page_tokens && !self.snap_zero_block.is_empty() {
            let mut zero_missing_whole: Option<usize> = Some(0);
            for &slot_idx in &self.snap_zero_block {
                consider_slot(slot_idx, 0, &self.slots, &mut zero_missing_whole, &mut best);
            }
        }

        let Some((best_slot, hit_blocks, hit_tokens, missing_pages, _)) = best else {
            return Ok(None);
        };
        let record = self.slots[best_slot]
            .as_ref()
            .expect("best slot live")
            .record
            .clone();
        let snapshot_row = record
            .snapshot_row
            .expect("wide peer candidate requires snapshot_row");
        Ok(Some(WidePeerCandidate {
            record,
            snapshot_row,
            hit_blocks,
            hit_tokens,
            missing_pages,
        }))
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lookup_wide_peer_candidate(
        &mut self,
        dst_rank: usize,
        prompt_blocks: &[BlockDigest],
        prompt_tokens: usize,
        prompt_token_ids: Option<&[u32]>,
        world_size: usize,
        page_tokens: usize,
        local_hit_tokens: usize,
        min_gain_tokens: usize,
        dst_cached_blocks: &BTreeSet<BlockDigest>,
        allow_exact_resume: bool,
    ) -> Result<Option<WidePeerCandidate>> {
        self.lookup_wide_peer_candidate_with_cached(
            dst_rank,
            prompt_blocks,
            prompt_tokens,
            prompt_token_ids,
            world_size,
            page_tokens,
            local_hit_tokens,
            min_gain_tokens,
            || dst_cached_blocks,
            allow_exact_resume,
        )
    }

    /// Read-only observability query: returns `(best_tokens, owner_rank)` for
    /// the longest parked prefix checkpoint held on any sibling rank
    /// (`owner_rank != self_rank`) that matches `prompt_blocks` /
    /// `prompt_token_ids` (covering both snapshot and non-snapshot checkpoints,
    /// with ties broken by lowest `owner_rank`), or `None` if no sibling holds
    /// a matching checkpoint.
    #[must_use]
    pub(crate) fn longest_peer_prefix(
        &self,
        self_rank: usize,
        prompt_blocks: &[BlockDigest],
        prompt_tokens: usize,
        prompt_token_ids: Option<&[u32]>,
        page_tokens: usize,
        allow_exact_resume: bool,
    ) -> Option<(usize, usize)> {
        if self.live_count == 0
            || prompt_tokens == 0
            || page_tokens == 0
            || (prompt_blocks.is_empty() && prompt_token_ids.is_none())
        {
            return None;
        }
        let max_tokens = if allow_exact_resume {
            prompt_tokens
        } else {
            prompt_tokens.saturating_sub(1)
        };
        if max_tokens == 0 {
            return None;
        }
        let max_blocks = (max_tokens / page_tokens).min(prompt_blocks.len());
        let mut best: Option<(usize, usize)> = None;

        let consider_slot = |slot_idx: usize,
                             expected_blocks: usize,
                             slots: &[Option<SlotEntry>],
                             best: &mut Option<(usize, usize)>| {
            let Some(entry) = slots[slot_idx].as_ref() else {
                return;
            };
            let cp = &entry.record.checkpoint;
            if cp.owner_rank == self_rank || cp.parked_tokens == 0 || cp.parked_tokens > max_tokens
            {
                return;
            }
            if let Some((best_tokens, best_rank)) = *best {
                if cp.parked_tokens < best_tokens
                    || (cp.parked_tokens == best_tokens && cp.owner_rank >= best_rank)
                {
                    return;
                }
            }
            let expected_tail = cp.parked_tokens % page_tokens;
            if expected_tail > 0 {
                let Some(ids) = prompt_token_ids else {
                    return;
                };
                let tail_start = expected_blocks.saturating_mul(page_tokens);
                if ids.len() < cp.parked_tokens
                    || ids[tail_start..cp.parked_tokens] != cp.tail_tokens[..]
                {
                    return;
                }
            }
            *best = Some((cp.parked_tokens, cp.owner_rank));
        };

        if max_blocks > 0
            && (self.trie.nodes[0].snap_subtree_count > 0
                || self.trie.nodes[0].no_snap_subtree_count > 0)
        {
            let mut matched_stack = [0usize; 64];
            let mut matched_len = 0usize;
            let mut matched_heap: Vec<usize> = Vec::new();
            let mut u = 0usize;
            let mut u_depth = 0usize;
            while u_depth < max_blocks {
                let Some(child) = self.trie.nodes[u].children.get(&prompt_blocks[u_depth]) else {
                    break;
                };
                let cn = &self.trie.nodes[child];
                if cn.depth_end > max_blocks {
                    break;
                }
                if cn.depth_end > cn.depth_start + 1 {
                    let rep_blocks = &self.slots[cn.rep_slot]
                        .as_ref()
                        .expect("live trie rep slot")
                        .record
                        .checkpoint
                        .block_digests;
                    if prompt_blocks[cn.depth_start + 1..cn.depth_end]
                        != rep_blocks[cn.depth_start + 1..cn.depth_end]
                    {
                        break;
                    }
                }
                u = child;
                u_depth = cn.depth_end;
                if !cn.snap_slots.is_empty() || !cn.no_snap_slots.is_empty() {
                    if matched_heap.is_empty() && matched_len < matched_stack.len() {
                        matched_stack[matched_len] = u;
                        matched_len += 1;
                    } else {
                        if matched_heap.is_empty() {
                            matched_heap.extend_from_slice(&matched_stack[..matched_len]);
                        }
                        matched_heap.push(u);
                    }
                }
            }

            let matched_nodes: &[usize] = if matched_heap.is_empty() {
                &matched_stack[..matched_len]
            } else {
                &matched_heap
            };
            for &node_idx in matched_nodes.iter().rev() {
                let expected_blocks = self.trie.nodes[node_idx].depth_end;
                if let Some((best_tokens, _)) = best {
                    if expected_blocks
                        .saturating_add(1)
                        .saturating_mul(page_tokens)
                        .saturating_sub(1)
                        < best_tokens
                    {
                        break;
                    }
                }
                for &slot_idx in self.trie.nodes[node_idx]
                    .snap_slots
                    .iter()
                    .chain(self.trie.nodes[node_idx].no_snap_slots.iter())
                {
                    consider_slot(slot_idx, expected_blocks, &self.slots, &mut best);
                }
            }
        }

        if best.is_none() && !self.snap_zero_block.is_empty() {
            for &slot_idx in &self.snap_zero_block {
                consider_slot(slot_idx, 0, &self.slots, &mut best);
            }
        }

        best
    }

    #[cfg(test)]
    pub(crate) fn snapshot_fifo_records(&self) -> Vec<ParkedCheckpointRecord> {
        let mut out = Vec::with_capacity(self.live_count);
        for &(slot_idx, expected_id) in &self.fifo {
            if let Some(entry) = self.slots[slot_idx]
                .as_ref()
                .filter(|e| e.record.checkpoint.checkpoint_id == expected_id)
            {
                out.push(entry.record.clone());
            }
        }
        out
    }

    #[cfg(test)]
    fn assert_trie_invariants(&self) {
        use std::collections::BTreeMap;

        let mut visited = vec![false; self.trie.nodes.len()];
        let mut live_nodes = 0usize;

        fn walk(
            store: &ParkedCheckpointStore,
            node_idx: usize,
            expected_parent: usize,
            visited: &mut [bool],
            live_nodes: &mut usize,
        ) -> (usize, usize, BTreeMap<usize, (u64, usize)>) {
            assert!(!visited[node_idx], "cycle or aliased trie node {node_idx}");
            visited[node_idx] = true;
            *live_nodes += 1;

            let node = &store.trie.nodes[node_idx];
            assert_eq!(
                node.parent, expected_parent,
                "node {node_idx} parent mismatch"
            );
            if node_idx == 0 {
                assert_eq!(node.depth_start, 0);
                assert_eq!(node.depth_end, 0);
                assert!(node.snap_slots.is_empty());
                assert!(node.no_snap_slots.is_empty());
            } else {
                let p = &store.trie.nodes[expected_parent];
                assert_eq!(node.depth_start, p.depth_end);
                assert!(node.depth_start < node.depth_end);
                assert!(
                    !node.snap_slots.is_empty()
                        || !node.no_snap_slots.is_empty()
                        || node.children.len() >= 2,
                    "uncompressed degree-{} non-root node {node_idx}",
                    node.children.len()
                );
                let rep = store.slots[node.rep_slot]
                    .as_ref()
                    .expect("rep_slot must be live");
                let rep_blocks = &rep.record.checkpoint.block_digests;
                assert!(rep_blocks.len() >= node.depth_end);
                assert_eq!(
                    p.children.get(&rep_blocks[node.depth_start]),
                    Some(node_idx),
                    "parent edge mismatch for node {node_idx}"
                );
                for (pos, &slot_idx) in node.snap_slots.iter().enumerate() {
                    let e = store.slots[slot_idx]
                        .as_ref()
                        .expect("snap_slots entry must be live");
                    assert!(e.record.checkpoint.has_snapshot_row);
                    assert_eq!(e.record.checkpoint.block_digests.len(), node.depth_end);
                    assert_eq!(
                        e.record.checkpoint.block_digests[..node.depth_end],
                        rep_blocks[..node.depth_end]
                    );
                    assert_eq!(e.lookup_bucket, LookupBucket::TrieSnap { node: node_idx });
                    assert_eq!(e.lookup_pos, pos);
                }
                for (pos, &slot_idx) in node.no_snap_slots.iter().enumerate() {
                    let e = store.slots[slot_idx]
                        .as_ref()
                        .expect("no_snap_slots entry must be live");
                    assert!(!e.record.checkpoint.has_snapshot_row);
                    assert_eq!(e.record.checkpoint.block_digests.len(), node.depth_end);
                    assert_eq!(
                        e.record.checkpoint.block_digests[..node.depth_end],
                        rep_blocks[..node.depth_end]
                    );
                    assert_eq!(e.lookup_bucket, LookupBucket::TrieNoSnap { node: node_idx });
                    assert_eq!(e.lookup_pos, pos);
                }
            }

            let mut snap_total = node.snap_slots.len();
            let mut no_snap_total = node.no_snap_slots.len();
            let mut best_by_rank: BTreeMap<usize, (u64, usize)> = BTreeMap::new();
            for &slot_idx in &node.no_snap_slots {
                let cp = &store.slots[slot_idx].as_ref().unwrap().record.checkpoint;
                best_by_rank
                    .entry(cp.owner_rank)
                    .and_modify(|cur| {
                        if cp.checkpoint_id < cur.0 {
                            *cur = (cp.checkpoint_id, slot_idx);
                        }
                    })
                    .or_insert((cp.checkpoint_id, slot_idx));
            }
            let mut child_ids = Vec::new();
            node.children.for_each_child(|c| child_ids.push(c));
            assert_eq!(child_ids.len(), node.children.len());
            for c in child_ids {
                let (cs, cns, cbest) = walk(store, c, node_idx, visited, live_nodes);
                snap_total += cs;
                no_snap_total += cns;
                for (rank, (cid, slot_idx)) in cbest {
                    best_by_rank
                        .entry(rank)
                        .and_modify(|cur| {
                            if cid < cur.0 {
                                *cur = (cid, slot_idx);
                            }
                        })
                        .or_insert((cid, slot_idx));
                }
            }

            assert_eq!(node.snap_subtree_count, snap_total);
            assert_eq!(node.no_snap_subtree_count, no_snap_total);
            if node.rank_min_heaps.is_some() {
                assert!(
                    node.children.len() > TRIE_HEAP_CHILDREN_DEMOTE && node.no_snap_subtree_count > 0,
                    "node {node_idx} rank_min_heaps active below demote threshold or with 0 no-snap entries"
                );
            }
            if node.children.len() >= TRIE_HEAP_CHILDREN_MIN && node.no_snap_subtree_count > 0 {
                assert!(
                    node.rank_min_heaps.is_some(),
                    "node {node_idx} missing rank_min_heaps at fanout {}",
                    node.children.len()
                );
            }
            assert_eq!(node.best_no_snap_by_rank.len(), best_by_rank.len());
            for &(rank, slot_idx) in &node.best_no_snap_by_rank {
                let &(expected_id, expected_slot) = best_by_rank
                    .get(&rank)
                    .expect("best_no_snap_by_rank contains absent rank");
                let actual_id = store.slots[slot_idx]
                    .as_ref()
                    .expect("best_no_snap_by_rank slot must be live")
                    .record
                    .checkpoint
                    .checkpoint_id;
                assert_eq!(slot_idx, expected_slot);
                assert_eq!(actual_id, expected_id);
            }
            if node_idx != 0 {
                assert!(snap_total + no_snap_total > 0);
            }
            (snap_total, no_snap_total, best_by_rank)
        }

        let (trie_snaps, trie_no_snaps, _) =
            walk(self, 0, usize::MAX, &mut visited, &mut live_nodes);
        assert!(
            live_nodes <= self.live_count.saturating_mul(2) + 1,
            "compressed trie node bound violated: live_nodes={live_nodes} live_count={}",
            self.live_count
        );
        let mut free_seen = vec![false; self.trie.nodes.len()];
        for &free_idx in &self.trie.free_nodes {
            assert!(!visited[free_idx], "node {free_idx} is both live and free");
            assert!(!free_seen[free_idx], "duplicate free node {free_idx}");
            free_seen[free_idx] = true;
        }
        assert_eq!(
            live_nodes + self.trie.free_nodes.len(),
            self.trie.nodes.len()
        );

        let unindexed_zero = self
            .slots
            .iter()
            .flatten()
            .filter(|e| e.lookup_bucket == LookupBucket::None)
            .count();
        assert_eq!(
            trie_snaps + trie_no_snaps + self.snap_zero_block.len() + unindexed_zero,
            self.live_count
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual_mode::{plan_checkpoint_hydration_exact_with_full_hit, DualModeError};

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 16
        }
        fn range(&mut self, upper: usize) -> usize {
            (self.next() as usize) % upper.max(1)
        }
    }

    fn synth_digest(tag: u8) -> BlockDigest {
        let mut out = [0u8; 16];
        out[0] = tag;
        out[7] = tag.wrapping_mul(17);
        out[15] = tag.wrapping_mul(31).wrapping_add(3);
        out
    }

    /// Exact reference model mirroring the pre-optimization `Vec<ParkedCheckpointRecord>`
    /// implementation in `DualModeLiveCoordinatorState`.
    struct ReferenceStore {
        max_capacity: usize,
        records: Vec<ParkedCheckpointRecord>,
        next_id: u64,
    }

    impl ReferenceStore {
        fn new(max_capacity: usize) -> Self {
            Self {
                max_capacity: max_capacity.max(1),
                records: Vec::new(),
                next_id: 0,
            }
        }

        fn register(
            &mut self,
            owner_rank: usize,
            parked_tokens: usize,
            block_digests: Vec<BlockDigest>,
            tail_tokens: Vec<u32>,
            page_ids: Vec<u32>,
            snapshot_row: Option<usize>,
        ) -> u64 {
            self.next_id = self.next_id.saturating_add(1);
            let id = self.next_id;
            self.records.retain(|entry| {
                !(entry.checkpoint.owner_rank == owner_rank
                    && entry.checkpoint.parked_tokens == parked_tokens
                    && entry.checkpoint.block_digests == block_digests
                    && entry.checkpoint.tail_tokens == tail_tokens)
            });
            if self.records.len() >= self.max_capacity {
                self.records.remove(0);
            }
            self.records.push(ParkedCheckpointRecord {
                checkpoint: ParkedCheckpoint {
                    checkpoint_id: id,
                    owner_rank,
                    parked_tokens,
                    block_digests,
                    tail_tokens,
                    page_ids,
                    has_snapshot_row: snapshot_row.is_some(),
                },
                snapshot_row,
                snapshot_source: snapshot_row.map(PeerStateRowSource::StatePoolRow),
            });
            id
        }

        fn retain_rank_ids(&mut self, owner_rank: usize, live_ids: &HashSet<u64>) {
            self.records.retain(|entry| {
                entry.checkpoint.owner_rank != owner_rank
                    || live_ids.contains(&entry.checkpoint.checkpoint_id)
            });
        }

        #[allow(clippy::too_many_arguments)]
        fn lookup_hydration(
            &self,
            prompt_blocks: &[BlockDigest],
            prompt_tokens: usize,
            prompt_token_ids: Option<&[u32]>,
            world_size: usize,
            peer_cached_blocks: &[BTreeSet<BlockDigest>],
            peer_free_pages: &[usize],
            geometry: TransferGeometry,
            allow_exact_resume: bool,
        ) -> Result<Option<(CheckpointHydrationPlan, Option<usize>)>> {
            if self.records.is_empty() || (prompt_blocks.is_empty() && prompt_token_ids.is_none()) {
                return Ok(None);
            }
            let Some(plan) = plan_checkpoint_hydration_exact_with_full_hit(
                prompt_blocks,
                prompt_tokens,
                prompt_token_ids,
                &self.records,
                world_size,
                peer_cached_blocks,
                peer_free_pages,
                geometry,
                allow_exact_resume,
            )?
            else {
                return Ok(None);
            };
            let snap = self
                .records
                .iter()
                .find(|r| r.checkpoint.checkpoint_id == plan.checkpoint_id)
                .and_then(|r| r.snapshot_row);
            Ok(Some((plan, snap)))
        }
    }

    #[test]
    fn store_matches_reference_vec_oracle_across_mutations_evictions_and_queries() {
        let mut rng = Lcg(0x5eed_cafe_1234_5678);
        let world_size = 4usize;
        let page_tokens = 16usize;
        let geometry = TransferGeometry {
            page_tokens,
            ..TransferGeometry::dsv41_gen4_measured()
        };
        let cap = 24usize;
        let mut store = ParkedCheckpointStore::new(cap);
        let mut oracle = ReferenceStore::new(cap);

        // Pool of 6 shared/repeated synthetic digests to deliberately trigger
        // hash ties, repeated-digest prefixes (`[A, A, A]`), and rank ties.
        let digest_pool: Vec<BlockDigest> = (1..=6u8).map(synth_digest).collect();

        for step in 0..320usize {
            let op = rng.range(10);
            if op < 6 {
                let owner_rank = rng.range(world_size);
                let has_snap = rng.range(4) != 0;
                let blocks = if has_snap && rng.range(6) == 0 {
                    0
                } else {
                    1 + rng.range(5)
                };
                let tail_len = if has_snap && (blocks == 0 || rng.range(3) == 0) {
                    1 + rng.range(page_tokens - 1)
                } else {
                    0
                };
                let parked_tokens = blocks * page_tokens + tail_len;
                let mut digests = Vec::with_capacity(blocks);
                for b in 0..blocks {
                    // Mix shared head (pool[0]) and repeated digests.
                    let idx = if b == 0 && rng.range(2) == 0 {
                        0
                    } else {
                        rng.range(digest_pool.len())
                    };
                    digests.push(digest_pool[idx]);
                }
                let tail_tokens: Vec<u32> = (0..tail_len)
                    .map(|t| (10 + (t % 3) + rng.range(2)) as u32)
                    .collect();
                let page_ids: Vec<u32> = (0..blocks)
                    .map(|p| (owner_rank as u32) * 1000 + (step as u32) * 8 + p as u32)
                    .collect();
                let snap_row = has_snap.then(|| 100 + (step % 64));

                let id_fast = store.register(
                    owner_rank,
                    parked_tokens,
                    digests.clone(),
                    tail_tokens.clone(),
                    page_ids.clone(),
                    snap_row,
                );
                let id_ref = oracle.register(
                    owner_rank,
                    parked_tokens,
                    digests,
                    tail_tokens,
                    page_ids,
                    snap_row,
                );
                assert_eq!(id_fast, id_ref);
            } else if op == 6 {
                let owner_rank = rng.range(world_size);
                let mut live_ids = HashSet::new();
                for rec in &oracle.records {
                    if rec.checkpoint.owner_rank == owner_rank && rng.range(3) != 0 {
                        live_ids.insert(rec.checkpoint.checkpoint_id);
                    }
                }
                store.retain_rank_ids(owner_rank, &live_ids);
                oracle.retain_rank_ids(owner_rank, &live_ids);
            }

            assert_eq!(store.len(), oracle.records.len());
            store.assert_trie_invariants();
            let snap_fast: Vec<u64> = store
                .snapshot_fifo_records()
                .iter()
                .map(|r| r.checkpoint.checkpoint_id)
                .collect();
            let snap_ref: Vec<u64> = oracle
                .records
                .iter()
                .map(|r| r.checkpoint.checkpoint_id)
                .collect();
            assert_eq!(snap_fast, snap_ref, "step {step} FIFO order diverged");
            let mut maxima = vec![0; world_size + 1];
            for rec in &oracle.records {
                if rec.snapshot_source.is_some() {
                    let max = &mut maxima[rec.checkpoint.owner_rank];
                    *max = (*max).max(rec.checkpoint.parked_tokens);
                }
            }
            for (rank, &expected) in maxima.iter().enumerate() {
                assert_eq!(store.max_snapshot_tokens_for_rank(rank), expected);
                assert_eq!(
                    store.max_snapshot_tokens_for_ranks_at_least(rank),
                    *maxima[rank..].iter().max().unwrap()
                );
            }

            // Run 3 diverse hydration queries after each mutation.
            for _ in 0..3 {
                let p_blocks = rng.range(7);
                let p_tail = if p_blocks == 0 {
                    rng.range(page_tokens)
                } else if rng.range(2) == 0 {
                    0
                } else {
                    1 + rng.range(page_tokens - 1)
                };
                let prompt_tokens = p_blocks * page_tokens + p_tail;
                let prompt_blocks: Vec<BlockDigest> = (0..p_blocks)
                    .map(|b| {
                        if b == 0 && rng.range(2) == 0 {
                            digest_pool[0]
                        } else {
                            digest_pool[rng.range(digest_pool.len())]
                        }
                    })
                    .collect();
                let mut prompt_ids: Vec<u32> = vec![7u32; prompt_tokens];
                if p_tail > 0 {
                    for (t, dst) in prompt_ids[p_blocks * page_tokens..].iter_mut().enumerate() {
                        *dst = (10 + (t % 3) + rng.range(2)) as u32;
                    }
                }
                let provide_ids = rng.range(4) != 0;
                let allow_exact = rng.range(2) == 0;
                let peer_cached: Vec<BTreeSet<BlockDigest>> = (0..world_size)
                    .map(|_| {
                        let mut s = BTreeSet::new();
                        for &d in &digest_pool {
                            if rng.range(2) == 0 {
                                s.insert(d);
                            }
                        }
                        s
                    })
                    .collect();
                let peer_free: Vec<usize> = (0..world_size)
                    .map(|_| if rng.range(8) == 0 { rng.range(3) } else { 64 })
                    .collect();

                let res_fast = store.lookup_hydration(
                    &prompt_blocks,
                    prompt_tokens,
                    provide_ids.then_some(prompt_ids.as_slice()),
                    world_size,
                    &peer_cached,
                    &peer_free,
                    geometry,
                    allow_exact,
                );
                let res_ref = oracle.lookup_hydration(
                    &prompt_blocks,
                    prompt_tokens,
                    provide_ids.then_some(prompt_ids.as_slice()),
                    world_size,
                    &peer_cached,
                    &peer_free,
                    geometry,
                    allow_exact,
                );
                match (res_fast, res_ref) {
                    (Ok(a), Ok(b)) => assert_eq!(a, b, "step {step} Ok mismatch"),
                    (Err(a), Err(b)) => {
                        let ea = a.downcast_ref::<DualModeError>();
                        let eb = b.downcast_ref::<DualModeError>();
                        assert_eq!(ea, eb, "step {step} Err mismatch");
                    }
                    (a, b) => panic!("step {step} Ok/Err mismatch: fast={a:?} ref={b:?}"),
                }
            }
        }
    }

    #[test]
    fn store_preserves_exact_first_failing_validation_error_order_and_recovers() {
        let geometry = TransferGeometry {
            page_tokens: 16,
            ..TransferGeometry::dsv41_gen4_measured()
        };
        let peer_cached = vec![BTreeSet::new(); 4];
        let peer_free = vec![64; 4];
        let prompt_blocks = vec![synth_digest(1), synth_digest(2)];
        let prompt_ids = vec![1u32; 40];

        let mut store = ParkedCheckpointStore::new(16);
        // Prime cached geometry validation on a valid entry first.
        let valid_id = store.register(0, 16, vec![synth_digest(1)], Vec::new(), vec![10], Some(5));
        let hit = store
            .lookup_hydration(
                &prompt_blocks,
                40,
                Some(&prompt_ids),
                4,
                &peer_cached,
                &peer_free,
                geometry,
                false,
            )
            .unwrap()
            .expect("valid entry must hit");
        assert_eq!(hit.0.checkpoint_id, valid_id);
        assert_eq!(hit.1, Some(5));

        // Register two malformed entries (inconsistent pages first, then invalid rank).
        let bad_pages_id =
            store.register(1, 32, vec![synth_digest(1)], Vec::new(), vec![20], Some(6));
        let bad_rank_id =
            store.register(9, 16, vec![synth_digest(1)], Vec::new(), vec![30], Some(7));

        let err1 = store
            .lookup_hydration(
                &prompt_blocks,
                40,
                Some(&prompt_ids),
                4,
                &peer_cached,
                &peer_free,
                geometry,
                false,
            )
            .unwrap_err();
        assert_eq!(
            err1.downcast_ref::<DualModeError>(),
            Some(&DualModeError::InconsistentLanePages {
                lane_id: bad_pages_id,
                consumed_tokens: 32,
                expected_pages: 2,
                actual_pages: 1,
                expected_blocks: 2,
                actual_blocks: 1,
            })
        );

        // Pruning rank 1 removes `bad_pages_id`, exposing `bad_rank_id` next.
        store.retain_rank_ids(1, &HashSet::new());
        let err2 = store
            .lookup_hydration(
                &prompt_blocks,
                40,
                Some(&prompt_ids),
                4,
                &peer_cached,
                &peer_free,
                geometry,
                false,
            )
            .unwrap_err();
        assert_eq!(
            err2.downcast_ref::<DualModeError>(),
            Some(&DualModeError::InvalidOwnerRank {
                lane_id: bad_rank_id,
                owner_rank: 9,
                world_size: 4,
            })
        );

        // Pruning rank 9 restores clean O(1) validated lookups.
        store.retain_rank_ids(9, &HashSet::new());
        let recovered = store
            .lookup_hydration(
                &prompt_blocks,
                40,
                Some(&prompt_ids),
                4,
                &peer_cached,
                &peer_free,
                geometry,
                false,
            )
            .unwrap()
            .expect("valid entry must hit after pruning bad entries");
        assert_eq!(recovered.0.checkpoint_id, valid_id);
        assert_eq!(recovered.1, Some(5));

        // Changing `world_size` below an existing rank re-validates and errors fail-closed.
        let _rank3_id = store.register(3, 16, vec![synth_digest(2)], Vec::new(), vec![40], Some(8));
        let err_ws = store
            .lookup_hydration(
                &prompt_blocks,
                40,
                Some(&prompt_ids),
                2,
                &peer_cached[..2],
                &peer_free[..2],
                geometry,
                false,
            )
            .unwrap_err();
        assert!(matches!(
            err_ws.downcast_ref::<DualModeError>(),
            Some(DualModeError::InvalidOwnerRank {
                owner_rank: 3,
                world_size: 2,
                ..
            })
        ));
    }

    #[test]
    fn store_radix_trie_high_fanout_compression_and_eviction_parity() {
        // Exercises `TrieChildren` promotion/demotion across `Empty -> One ->
        // Small -> Map -> Small -> One -> Empty` (>8 children at a shared
        // 20-block system prompt fork) together with edge splitting, bottom-up
        // path compression, `rep_slot` repair, and exact `ReferenceStore` parity.
        let mut rng = Lcg(0x9e37_79b9_7f4a_7c15);
        let world_size = 4usize;
        let page_tokens = 16usize;
        let geometry = TransferGeometry {
            page_tokens,
            ..TransferGeometry::dsv41_gen4_measured()
        };
        let cap = 64usize;
        let mut store = ParkedCheckpointStore::new(cap);
        let mut oracle = ReferenceStore::new(cap);

        let sys_prefix: Vec<BlockDigest> = (1..=20u8).map(synth_digest).collect();
        let fanout_pool: Vec<BlockDigest> = (40..60u8).map(synth_digest).collect();
        let tail_pool: Vec<BlockDigest> = (100..124u8).map(synth_digest).collect();

        let peer_cached: Vec<BTreeSet<BlockDigest>> = (0..world_size)
            .map(|r| {
                let mut s = BTreeSet::new();
                for (i, &d) in sys_prefix.iter().enumerate() {
                    if (i + r) % 3 == 0 {
                        s.insert(d);
                    }
                }
                s
            })
            .collect();
        let peer_free = vec![512usize; world_size];

        // Phase 1: push 20 distinct branches off the shared 20-block prefix to
        // force `Small -> Map` promotion, mixing snap and non-snap checkpoints.
        for branch in 0..20usize {
            let owner_rank = branch % world_size;
            let has_snap = branch % 2 == 0;
            let extra = 2 + (branch % 5);
            let mut digests = sys_prefix.clone();
            digests.push(fanout_pool[branch]);
            for k in 0..extra {
                digests.push(tail_pool[(branch * 3 + k) % tail_pool.len()]);
            }
            let tail_len = if has_snap && branch % 4 == 0 {
                1 + (branch % (page_tokens - 1))
            } else {
                0
            };
            let parked_tokens = digests.len() * page_tokens + tail_len;
            let tail_tokens: Vec<u32> = (0..tail_len).map(|t| (500 + branch + t) as u32).collect();
            let page_ids: Vec<u32> = (0..digests.len())
                .map(|p| (branch * 32 + p) as u32)
                .collect();
            let snap_row = has_snap.then_some(branch);

            assert_eq!(
                store.register(
                    owner_rank,
                    parked_tokens,
                    digests.clone(),
                    tail_tokens.clone(),
                    page_ids.clone(),
                    snap_row,
                ),
                oracle.register(
                    owner_rank,
                    parked_tokens,
                    digests,
                    tail_tokens,
                    page_ids,
                    snap_row,
                )
            );
            store.assert_trie_invariants();
        }
        // Confirm the shared prefix fork promoted to `TrieChildren::Map`.
        let mut fork_node = 0usize;
        let mut depth = 0usize;
        while depth < sys_prefix.len() {
            let next = store.trie.nodes[fork_node]
                .children
                .get(&sys_prefix[depth])
                .expect("shared prefix must exist in trie");
            fork_node = next;
            depth = store.trie.nodes[fork_node].depth_end;
        }
        assert!(
            matches!(store.trie.nodes[fork_node].children, TrieChildren::Map(_)),
            "20-way fork must promote to TrieChildren::Map"
        );

        // Phase 2: interleaved splits inside compressed edges, random rank
        // retention, FIFO wrap-around evictions, and exact lookup parity.
        for step in 0..240usize {
            let op = rng.range(10);
            if op < 7 {
                let owner_rank = rng.range(world_size);
                let has_snap = rng.range(2) == 0;
                let shared_len = if rng.range(4) == 0 {
                    1 + rng.range(sys_prefix.len())
                } else {
                    sys_prefix.len()
                };
                let mut digests = sys_prefix[..shared_len].to_vec();
                if shared_len == sys_prefix.len() {
                    let b = rng.range(fanout_pool.len());
                    digests.push(fanout_pool[b]);
                    let extra = rng.range(6);
                    for k in 0..extra {
                        digests.push(tail_pool[(b + k + rng.range(3)) % tail_pool.len()]);
                    }
                }
                let tail_len = if has_snap && rng.range(3) == 0 {
                    1 + rng.range(page_tokens - 1)
                } else {
                    0
                };
                let parked_tokens = digests.len() * page_tokens + tail_len;
                let tail_tokens: Vec<u32> = (0..tail_len).map(|t| (900 + t) as u32).collect();
                let page_ids: Vec<u32> =
                    (0..digests.len()).map(|p| (step * 16 + p) as u32).collect();
                let snap_row = has_snap.then_some(step % 64);

                assert_eq!(
                    store.register(
                        owner_rank,
                        parked_tokens,
                        digests.clone(),
                        tail_tokens.clone(),
                        page_ids.clone(),
                        snap_row,
                    ),
                    oracle.register(
                        owner_rank,
                        parked_tokens,
                        digests,
                        tail_tokens,
                        page_ids,
                        snap_row,
                    )
                );
            } else {
                let owner_rank = rng.range(world_size);
                let mut live_ids = HashSet::new();
                for rec in &oracle.records {
                    if rec.checkpoint.owner_rank == owner_rank && rng.range(4) == 0 {
                        live_ids.insert(rec.checkpoint.checkpoint_id);
                    }
                }
                store.retain_rank_ids(owner_rank, &live_ids);
                oracle.retain_rank_ids(owner_rank, &live_ids);
            }
            store.assert_trie_invariants();

            // Query matching a shared prefix branch and a cold miss.
            for q in 0..2 {
                let mut p_blocks = if q == 0 {
                    let mut v = sys_prefix.clone();
                    let b = rng.range(fanout_pool.len());
                    v.push(fanout_pool[b]);
                    for k in 0..4 {
                        v.push(tail_pool[(b + k) % tail_pool.len()]);
                    }
                    v
                } else {
                    vec![synth_digest(250), synth_digest(251), synth_digest(252)]
                };
                if q == 0 && rng.range(3) == 0 {
                    p_blocks.truncate(1 + rng.range(p_blocks.len()));
                }
                let p_tail = rng.range(page_tokens);
                let prompt_tokens = p_blocks.len() * page_tokens + p_tail;
                let mut prompt_ids = vec![1u32; prompt_tokens];
                for (t, dst) in prompt_ids[p_blocks.len() * page_tokens..]
                    .iter_mut()
                    .enumerate()
                {
                    *dst = (900 + t) as u32;
                }
                let allow_exact = rng.range(2) == 0;
                let fast = store
                    .lookup_hydration(
                        &p_blocks,
                        prompt_tokens,
                        Some(&prompt_ids),
                        world_size,
                        &peer_cached,
                        &peer_free,
                        geometry,
                        allow_exact,
                    )
                    .unwrap();
                let expected = oracle
                    .lookup_hydration(
                        &p_blocks,
                        prompt_tokens,
                        Some(&prompt_ids),
                        world_size,
                        &peer_cached,
                        &peer_free,
                        geometry,
                        allow_exact,
                    )
                    .unwrap();
                assert_eq!(fast, expected, "step {step} q={q} mismatch");
            }
        }

        // Phase 3: drain every rank to empty, verifying `Map -> Small -> One -> Empty`.
        for r in 0..world_size {
            store.retain_rank_ids(r, &HashSet::new());
            oracle.retain_rank_ids(r, &HashSet::new());
            store.assert_trie_invariants();
        }
        assert_eq!(store.len(), 0);
        assert!(store.trie.nodes[0].children.is_empty());
    }

    fn bench_digest(seed: u64) -> BlockDigest {
        let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let lo = x ^ (x >> 31);
        let mut y = lo.wrapping_add(0x9e37_79b9_7f4a_7c15);
        y = (y ^ (y >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        y = (y ^ (y >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let hi = y ^ (y >> 31);
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&lo.to_le_bytes());
        out[8..].copy_from_slice(&hi.to_le_bytes());
        out
    }

    fn crc_mix_plan(crc: &mut u64, res: &Option<(CheckpointHydrationPlan, Option<usize>)>) {
        let mut fold = |v: u64| {
            *crc ^= v;
            *crc = crc.wrapping_mul(0x0000_0100_0000_01b3);
        };
        match res {
            None => fold(0),
            Some((plan, snap)) => {
                fold(1);
                fold(plan.checkpoint_id);
                fold(plan.source_rank as u64);
                fold(plan.hit_tokens as u64);
                fold(plan.hit_blocks as u64);
                fold(plan.page_copies.len() as u64);
                fold(plan.total_bytes);
                fold(snap.map_or(u64::MAX, |s| s as u64));
            }
        }
    }

    #[test]
    #[ignore = "CPU A/B for publishing four ranks of snapshot bounds"]
    fn bench_parked_snapshot_maxima_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        let mut store = ParkedCheckpointStore::new(8192);
        for i in 0..7376 {
            let blocks = 1 + (i / 4) % 32;
            store.register(
                i % 4,
                blocks * 16,
                vec![bench_digest(i as u64); blocks],
                vec![],
                vec![1; blocks],
                Some(i),
            );
        }
        let scan = |rank: usize| {
            store.by_rank[&rank]
                .iter()
                .filter_map(|&idx| store.slots[idx].as_ref())
                .filter(|e| e.record.snapshot_source.is_some())
                .map(|e| e.record.checkpoint.parked_tokens)
                .max()
                .unwrap_or(0)
        };
        let measure = |lookup: &dyn Fn(usize) -> usize| {
            let start = Instant::now();
            let mut checksum = 0;
            for _ in 0..1000 {
                for rank in 0..4 {
                    checksum += black_box(lookup(black_box(rank)));
                }
            }
            (checksum, start.elapsed())
        };
        let (before, linear) = measure(&scan);
        let (after, indexed) = measure(&|rank| store.max_snapshot_tokens_for_rank(rank));
        assert_eq!(before, after);
        eprintln!("7376 records, 1000 publications: scan={linear:?} indexed={indexed:?}");
    }

    #[test]
    #[ignore = "off-card CPU A/B microbenchmark for ParkedCheckpointStore high-concurrency lookups"]
    fn bench_checkpoint_index_high_concurrency_ab() {
        use std::time::Instant;

        let world_size = 4usize;
        let page_tokens = 16usize;
        let geometry = TransferGeometry {
            page_tokens,
            ..TransferGeometry::dsv41_gen4_measured()
        };
        let peer_cached: Vec<BTreeSet<BlockDigest>> = vec![BTreeSet::new(); world_size];
        let peer_free = vec![4096usize; world_size];

        // 1. Cold misses over 2,048 snapshot checkpoints across 256 distinct lengths.
        {
            let mut store = ParkedCheckpointStore::new(2048);
            for i in 0..2048usize {
                let blocks = 1 + (i % 256);
                let digests: Vec<BlockDigest> = (0..blocks)
                    .map(|b| bench_digest((i as u64) * 1024 + b as u64))
                    .collect();
                let pages: Vec<u32> = (0..blocks).map(|p| p as u32).collect();
                store.register(
                    i % world_size,
                    blocks * page_tokens,
                    digests,
                    Vec::new(),
                    pages,
                    Some(i % 64),
                );
            }
            let queries: Vec<Vec<BlockDigest>> = (0..2000usize)
                .map(|q| {
                    (0..256usize)
                        .map(|b| bench_digest(0x7000_0000 + (q as u64) * 512 + b as u64))
                        .collect()
                })
                .collect();
            let prompt_ids = vec![1u32; 256 * page_tokens];
            let mut crc = 0xcbf2_9ce4_8422_2325u64;
            let t0 = Instant::now();
            for q in &queries {
                let res = store
                    .lookup_hydration(
                        q,
                        256 * page_tokens,
                        Some(&prompt_ids),
                        world_size,
                        &peer_cached,
                        &peer_free,
                        geometry,
                        false,
                    )
                    .unwrap();
                crc_mix_plan(&mut crc, &res);
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!("AB cold_miss_snap_c2048_l256: {ms:.3} ms crc=0x{crc:016x}");
            assert_eq!(
                crc, 0x79b4_da79_586c_df65,
                "cold_miss_snap_c2048_l256 CRC mismatch"
            );
        }

        // 2. Shared 20-block system prompt + 64-block tenant prefix snapshot lookups (2,048 cps).
        {
            let sys: Vec<BlockDigest> = (0..20u64).map(|b| bench_digest(10_000 + b)).collect();
            let mut store = ParkedCheckpointStore::new(2048);
            for i in 0..2048usize {
                let tenant = i % 16;
                let extra = 4 + (i % 32);
                let mut digests = sys.clone();
                for b in 0..64u64 {
                    digests.push(bench_digest(20_000 + (tenant as u64) * 100 + b));
                }
                for b in 0..extra {
                    digests.push(bench_digest(500_000 + (i as u64) * 64 + b as u64));
                }
                let tail_len = i % 5;
                let parked_tokens = digests.len() * page_tokens + tail_len;
                let tail_tokens: Vec<u32> =
                    (0..tail_len).map(|t| (300 + (i % 7) + t) as u32).collect();
                let pages: Vec<u32> = (0..digests.len()).map(|p| p as u32).collect();
                store.register(
                    i % world_size,
                    parked_tokens,
                    digests,
                    tail_tokens,
                    pages,
                    Some(i % 64),
                );
            }
            let mut queries: Vec<(Vec<BlockDigest>, usize, Vec<u32>)> = Vec::with_capacity(2000);
            for q in 0..2000usize {
                let target = (q * 13) % 2048;
                let tenant = target % 16;
                let extra = 4 + (target % 32);
                let mut digests = sys.clone();
                for b in 0..64u64 {
                    digests.push(bench_digest(20_000 + (tenant as u64) * 100 + b));
                }
                for b in 0..extra {
                    digests.push(bench_digest(500_000 + (target as u64) * 64 + b as u64));
                }
                // Half exact-ish hits with +1 continuation block, half diverge midway.
                if q % 2 == 0 {
                    digests.push(bench_digest(9_000_000 + q as u64));
                } else {
                    let cut = 20 + 64 + (q % extra);
                    digests[cut] = bench_digest(8_000_000 + q as u64);
                }
                let pt = digests.len() * page_tokens + 7;
                let mut ids = vec![1u32; pt];
                let base_tail = (digests.len() - 1) * page_tokens;
                for t in 0..5 {
                    ids[base_tail + t] = (300 + (target % 7) + t) as u32;
                }
                queries.push((digests, pt, ids));
            }
            let mut crc = 0xcbf2_9ce4_8422_2325u64;
            let t0 = Instant::now();
            for (digests, pt, ids) in &queries {
                let res = store
                    .lookup_hydration(
                        digests,
                        *pt,
                        Some(ids),
                        world_size,
                        &peer_cached,
                        &peer_free,
                        geometry,
                        false,
                    )
                    .unwrap();
                crc_mix_plan(&mut crc, &res);
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!("AB shared_prefix_snap_c2048: {ms:.3} ms crc=0x{crc:016x}");
            assert_eq!(
                crc, 0x0cfd_91f9_e1cf_e297,
                "shared_prefix_snap_c2048 CRC mismatch"
            );
        }

        // 3. Shared 20-block system prompt + 40-block tenant prefix non-snapshot lookups (2,048 cps).
        {
            let sys: Vec<BlockDigest> = (0..20u64).map(|b| bench_digest(30_000 + b)).collect();
            let mut store = ParkedCheckpointStore::new(2048);
            for i in 0..2048usize {
                let tenant = i % 16;
                let extra = 8 + (i % 24);
                let mut digests = sys.clone();
                for b in 0..40u64 {
                    digests.push(bench_digest(40_000 + (tenant as u64) * 100 + b));
                }
                for b in 0..extra {
                    digests.push(bench_digest(700_000 + (i as u64) * 64 + b as u64));
                }
                let parked_tokens = digests.len() * page_tokens;
                let pages: Vec<u32> = (0..digests.len()).map(|p| p as u32).collect();
                store.register(
                    i % world_size,
                    parked_tokens,
                    digests,
                    Vec::new(),
                    pages,
                    None,
                );
            }
            let mut queries: Vec<(Vec<BlockDigest>, usize)> = Vec::with_capacity(2000);
            for q in 0..2000usize {
                let target = (q * 17) % 2048;
                let tenant = target % 16;
                let extra = 8 + (target % 24);
                let mut digests = sys.clone();
                for b in 0..40u64 {
                    digests.push(bench_digest(40_000 + (tenant as u64) * 100 + b));
                }
                let match_tail = (q % extra).min(extra);
                for b in 0..match_tail {
                    digests.push(bench_digest(700_000 + (target as u64) * 64 + b as u64));
                }
                digests.push(bench_digest(9_500_000 + q as u64));
                let pt = digests.len() * page_tokens + 3;
                queries.push((digests, pt));
            }
            let mut crc = 0xcbf2_9ce4_8422_2325u64;
            let t0 = Instant::now();
            for (digests, pt) in &queries {
                let res = store
                    .lookup_hydration(
                        digests,
                        *pt,
                        None,
                        world_size,
                        &peer_cached,
                        &peer_free,
                        geometry,
                        false,
                    )
                    .unwrap();
                crc_mix_plan(&mut crc, &res);
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!("AB shared_prefix_nosnap_c2048: {ms:.3} ms crc=0x{crc:016x}");
            assert_eq!(
                crc, 0xaa37_e772_6546_3e75,
                "shared_prefix_nosnap_c2048 CRC mismatch"
            );
        }

        // 4. Churn: register + FIFO eviction + lookup across 512 capacity (3,000 steps).
        {
            let sys: Vec<BlockDigest> = (0..16u64).map(|b| bench_digest(60_000 + b)).collect();
            let mut store = ParkedCheckpointStore::new(512);
            let mut crc = 0xcbf2_9ce4_8422_2325u64;
            let t0 = Instant::now();
            for step in 0..3000usize {
                let branch = step % 32;
                let mut digests = sys.clone();
                digests.push(bench_digest(70_000 + branch as u64));
                for k in 0..15 {
                    digests.push(bench_digest(800_000 + (step as u64) * 32 + k as u64));
                }
                let has_snap = step % 2 == 0;
                let parked_tokens = digests.len() * page_tokens;
                let pages: Vec<u32> = (0..digests.len()).map(|p| p as u32).collect();
                let id = store.register(
                    step % world_size,
                    parked_tokens,
                    digests.clone(),
                    Vec::new(),
                    pages,
                    has_snap.then_some(step % 32),
                );
                crc ^= id;
                crc = crc.wrapping_mul(0x0000_0100_0000_01b3);
                if step >= 64 && step % 3 == 0 {
                    let mut q = sys.clone();
                    q.push(bench_digest(70_000 + ((step - 16) % 32) as u64));
                    q.push(bench_digest(9_900_000 + step as u64));
                    let res = store
                        .lookup_hydration(
                            &q,
                            q.len() * page_tokens + 4,
                            None,
                            world_size,
                            &peer_cached,
                            &peer_free,
                            geometry,
                            false,
                        )
                        .unwrap();
                    crc_mix_plan(&mut crc, &res);
                }
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!("AB churn_register_evict_c512: {ms:.3} ms crc=0x{crc:016x}");
            assert_eq!(
                crc, 0x54d0_e0b4_aa2b_2797,
                "churn_register_evict_c512 CRC mismatch"
            );
        }
    }

    fn oracle_wide_peer_candidate(
        records: &[ParkedCheckpointRecord],
        dst_rank: usize,
        prompt_blocks: &[BlockDigest],
        prompt_tokens: usize,
        prompt_token_ids: Option<&[u32]>,
        page_tokens: usize,
        local_hit_tokens: usize,
        min_gain_tokens: usize,
        dst_cached_blocks: &BTreeSet<BlockDigest>,
        allow_exact_resume: bool,
    ) -> Option<WidePeerCandidate> {
        let max_snap_tokens = if allow_exact_resume {
            prompt_tokens
        } else {
            prompt_tokens.saturating_sub(1)
        };
        let min_required = local_hit_tokens.saturating_add(min_gain_tokens).max(1);
        if max_snap_tokens < min_required {
            return None;
        }
        let mut best: Option<WidePeerCandidate> = None;
        for record in records {
            let cp = &record.checkpoint;
            let Some(snapshot_row) = record.snapshot_row else {
                continue;
            };
            if !cp.has_snapshot_row || cp.owner_rank == dst_rank {
                continue;
            }
            if cp.parked_tokens < min_required || cp.parked_tokens > max_snap_tokens {
                continue;
            }
            let expected_blocks = cp.parked_tokens / page_tokens;
            if prompt_blocks.len() < expected_blocks
                || prompt_blocks[..expected_blocks] != cp.block_digests[..expected_blocks]
            {
                continue;
            }
            let expected_tail = cp.parked_tokens % page_tokens;
            if expected_tail > 0 {
                let Some(ids) = prompt_token_ids else {
                    continue;
                };
                let tail_start = expected_blocks * page_tokens;
                if ids.len() < cp.parked_tokens
                    || ids[tail_start..cp.parked_tokens] != cp.tail_tokens[..]
                {
                    continue;
                }
            }
            let missing_whole = cp
                .block_digests
                .iter()
                .filter(|d| !dst_cached_blocks.contains(*d))
                .count();
            let missing_pages =
                missing_whole.saturating_add(usize::from(cp.page_ids.len() > expected_blocks));
            let cand = WidePeerCandidate {
                record: record.clone(),
                snapshot_row,
                hit_blocks: expected_blocks,
                hit_tokens: cp.parked_tokens,
                missing_pages,
            };
            let beats = match &best {
                None => true,
                Some(cur) => {
                    cand.hit_tokens > cur.hit_tokens
                        || (cand.hit_tokens == cur.hit_tokens
                            && (cand.missing_pages < cur.missing_pages
                                || (cand.missing_pages == cur.missing_pages
                                    && cand.record.checkpoint.checkpoint_id
                                        < cur.record.checkpoint.checkpoint_id)))
                }
            };
            if beats {
                best = Some(cand);
            }
        }
        best
    }

    #[test]
    fn wide_peer_candidate_lookup_matches_bruteforce_oracle_under_random_churn() {
        let mut rng = 0x5eed_cafe_1234_5678u64;
        let next_u64 = |state: &mut u64| {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            *state
        };

        let world_size = 4usize;
        let page_tokens = 16usize;
        let pool: Vec<BlockDigest> = (0..12u64)
            .map(|i| {
                let mut d = [0u8; 16];
                d[0..8].copy_from_slice(&i.to_le_bytes());
                d
            })
            .collect();

        let mut store = ParkedCheckpointStore::new(48);
        for step in 0..220usize {
            let owner = (next_u64(&mut rng) as usize) % world_size;
            let has_snap = (next_u64(&mut rng) % 4) != 0;
            let blocks_len = (next_u64(&mut rng) as usize) % 6;
            let tail_len = if has_snap {
                (next_u64(&mut rng) as usize) % page_tokens
            } else {
                0
            };
            let parked_tokens = blocks_len * page_tokens + tail_len;
            if parked_tokens == 0 {
                continue;
            }
            let digests: Vec<BlockDigest> = (0..blocks_len)
                .map(|depth| {
                    // Bias early blocks to share prefixes across ranks.
                    let idx = if depth == 0 {
                        (next_u64(&mut rng) as usize) % 3
                    } else {
                        (next_u64(&mut rng) as usize) % 5
                    };
                    pool[idx]
                })
                .collect();
            let tail_tokens: Vec<u32> = (0..tail_len)
                .map(|j| ((next_u64(&mut rng) as u32) % 3) + (j as u32) * 10)
                .collect();
            let include_tail_page = tail_len > 0 && has_snap && (next_u64(&mut rng) % 2 == 0);
            let page_count = blocks_len + usize::from(include_tail_page);
            let pages: Vec<u32> = (0..page_count)
                .map(|p| ((step * 8 + p) % 256) as u32)
                .collect();
            store.register(
                owner,
                parked_tokens,
                digests,
                tail_tokens,
                pages,
                has_snap.then_some(step % 32),
            );
            store.assert_trie_invariants();

            // Periodically prune a random rank's subset.
            if step % 23 == 0 {
                let prune_rank = (next_u64(&mut rng) as usize) % world_size;
                let keep: HashSet<u64> = store
                    .snapshot_fifo_records()
                    .into_iter()
                    .filter(|r| {
                        r.checkpoint.owner_rank == prune_rank
                            && (r.checkpoint.checkpoint_id % 2 == 0)
                    })
                    .map(|r| r.checkpoint.checkpoint_id)
                    .collect();
                store.retain_rank_ids(prune_rank, &keep);
                store.assert_trie_invariants();
            }

            // Run 4 randomized differential queries against exhaustive oracle.
            let snapshot = store.snapshot_fifo_records();
            for _ in 0..4 {
                let dst_rank = (next_u64(&mut rng) as usize) % world_size;
                let q_blocks_len = ((next_u64(&mut rng) as usize) % 6) + 1;
                let q_blocks: Vec<BlockDigest> = (0..q_blocks_len)
                    .map(|depth| {
                        let idx = if depth == 0 {
                            (next_u64(&mut rng) as usize) % 3
                        } else {
                            (next_u64(&mut rng) as usize) % 5
                        };
                        pool[idx]
                    })
                    .collect();
                let q_tail = (next_u64(&mut rng) as usize) % page_tokens;
                let q_tokens = q_blocks_len * page_tokens + q_tail;
                let q_ids: Vec<u32> = (0..q_tokens)
                    .map(|pos| {
                        let in_page = pos % page_tokens;
                        ((next_u64(&mut rng) as u32) % 3) + (in_page as u32) * 10
                    })
                    .collect();
                let provide_ids = (next_u64(&mut rng) % 5) != 0;
                let local_hit = (next_u64(&mut rng) as usize) % (q_tokens + 1);
                let min_gain = match next_u64(&mut rng) % 4 {
                    0 => 1,
                    1 => 8,
                    2 => page_tokens,
                    _ => page_tokens * 2,
                };
                let allow_exact = (next_u64(&mut rng) % 2) == 0;
                let mut dst_cached = BTreeSet::new();
                for d in &pool {
                    if (next_u64(&mut rng) % 3) == 0 {
                        dst_cached.insert(*d);
                    }
                }

                let actual = store
                    .lookup_wide_peer_candidate(
                        dst_rank,
                        &q_blocks,
                        q_tokens,
                        provide_ids.then_some(q_ids.as_slice()),
                        world_size,
                        page_tokens,
                        local_hit,
                        min_gain,
                        &dst_cached,
                        allow_exact,
                    )
                    .unwrap();
                let expected = oracle_wide_peer_candidate(
                    &snapshot,
                    dst_rank,
                    &q_blocks,
                    q_tokens,
                    provide_ids.then_some(q_ids.as_slice()),
                    page_tokens,
                    local_hit,
                    min_gain,
                    &dst_cached,
                    allow_exact,
                );
                assert_eq!(actual, expected, "wide peer oracle mismatch at step {step}");
            }
        }
    }

    #[test]
    fn retire_shared_rows_and_refill_rank_without_losing_other_owners() {
        use EvictionRetireOutcome::{NotRegistered, PinnedByPeer, Retired};

        let mut store = ParkedCheckpointStore::new(32);
        let peer = store.register(1, 128, vec![[1; 16]], vec![], vec![20], Some(7));
        assert!(store.pin_checkpoint(peer).is_some());
        for _ in 0..8 {
            let mut ids = Vec::new();
            for k in 0..16u8 {
                ids.push(store.register(
                    0,
                    128,
                    vec![[k; 16]],
                    vec![],
                    vec![u32::from(k)],
                    Some(7 + usize::from(k % 2)),
                ));
            }
            assert!(store.pin_checkpoint(ids[4]).is_some());
            assert_eq!(store.try_retire_for_eviction(0, 7), PinnedByPeer);
            assert!(store.unpin_checkpoint(ids[4]));
            assert_eq!(store.try_retire_for_eviction(0, 7), Retired(8));
            assert_eq!(store.try_retire_for_eviction(0, 7), NotRegistered);
            for (k, id) in ids.into_iter().enumerate() {
                if k % 2 == 0 {
                    assert!(store.pin_checkpoint(id).is_none());
                } else {
                    assert!(store.pin_checkpoint(id).is_some());
                    assert!(store.unpin_checkpoint(id));
                }
            }
            assert_eq!(store.try_retire_all_for_rank(0), Retired(8));
            assert_eq!(store.try_retire_for_eviction(0, 8), NotRegistered);
            assert_eq!(store.try_retire_for_eviction(1, 7), PinnedByPeer);
            assert_eq!(store.len(), 1);
            store.assert_trie_invariants();
        }
        assert!(store.unpin_checkpoint(peer));
        assert_eq!(store.try_retire_all_for_rank(1), Retired(1));
    }

    #[test]
    fn peer_pin_protects_checkpoint_against_fifo_eviction_and_tracks_retired_readers() {
        let mut store = ParkedCheckpointStore::new(2);
        let mk_digest = |v: u8| [v; 16];

        let id1 = store.register(0, 128, vec![mk_digest(1)], Vec::new(), vec![10], Some(1));
        let id2 = store.register(1, 128, vec![mk_digest(2)], Vec::new(), vec![11], Some(2));
        assert_eq!(store.len(), 2);

        // Pin id1 twice (two concurrent peer readers).
        let rec1 = store.pin_checkpoint(id1).expect("id1 live");
        assert_eq!(rec1.checkpoint.checkpoint_id, id1);
        assert!(store.pin_checkpoint(id1).is_some());
        assert!(store.is_checkpoint_pinned(id1));
        assert_eq!(store.pinned_count(), 1);
        assert_eq!(
            store.pinned_checkpoint_ids_for_rank(0),
            HashSet::from([id1])
        );
        assert!(store.pinned_checkpoint_ids_for_rank(1).is_empty());

        // Inserting id3 at capacity=2 must skip pinned id1 and evict unpinned id2 instead!
        let id3 = store.register(2, 128, vec![mk_digest(3)], Vec::new(), vec![12], Some(3));
        store.assert_trie_invariants();
        let live_ids: HashSet<u64> = store
            .snapshot_fifo_records()
            .into_iter()
            .map(|r| r.checkpoint.checkpoint_id)
            .collect();
        assert_eq!(live_ids, HashSet::from([id1, id3]));

        // Pin id3 too; when ALL entries are pinned, inserting id4 preserves both pinned entries.
        assert!(store.pin_checkpoint(id3).is_some());
        let id4 = store.register(3, 128, vec![mk_digest(4)], Vec::new(), vec![13], Some(4));
        store.assert_trie_invariants();
        assert!(store.is_checkpoint_pinned(id1));
        assert!(store.is_checkpoint_pinned(id3));
        assert_eq!(store.len(), 3);

        // Retiring rank 0's live set moves pinned id1 into `pinned_retired` until both readers unpin.
        store.retain_rank_ids(0, &HashSet::new());
        store.assert_trie_invariants();
        assert!(store.is_checkpoint_pinned(id1));
        assert_eq!(
            store.pinned_checkpoint_ids_for_rank(0),
            HashSet::from([id1])
        );
        assert!(store.unpin_checkpoint(id1));
        assert!(store.is_checkpoint_pinned(id1)); // second reader still active
        assert!(store.unpin_checkpoint(id1));
        assert!(!store.is_checkpoint_pinned(id1));
        assert!(store.pinned_checkpoint_ids_for_rank(0).is_empty());
        assert!(!store.unpin_checkpoint(id1)); // idempotent false once drained

        assert!(store.unpin_checkpoint(id3));
        assert_eq!(store.pinned_count(), 0);
        // Verify unpinned id3 is now eligible for normal FIFO eviction.
        let _id5 = store.register(1, 128, vec![mk_digest(5)], Vec::new(), vec![14], Some(5));
        let _ = id2;
        let _ = id4;
        store.assert_trie_invariants();
    }

    #[test]
    fn snapshot_maxima_follow_duplicate_lengths_pins_and_unbacked_replacement() {
        let mut store = ParkedCheckpointStore::new(16);
        let register = |s: &mut ParkedCheckpointStore, rank, tag, blocks, row| {
            s.register(
                rank,
                blocks * 16,
                vec![synth_digest(tag); blocks],
                vec![],
                vec![1; blocks],
                Some(row),
            )
        };
        register(&mut store, 0, 1, 2, 10);
        register(&mut store, 0, 2, 4, 11);
        let pinned = register(&mut store, 0, 3, 4, 12);
        register(&mut store, 7, 4, 3, 13);
        assert_eq!(store.max_snapshot_tokens_for_ranks_at_least(1), 48);
        assert!(store.pin_checkpoint(pinned).is_some());
        assert_eq!(
            store.try_retire_for_eviction(0, 11),
            EvictionRetireOutcome::Retired(1)
        );
        assert_eq!(
            store.try_retire_for_eviction(0, 12),
            EvictionRetireOutcome::PinnedByPeer
        );
        assert_eq!(store.max_snapshot_tokens_for_rank(0), 64);

        // Dedup moves the pinned record to retired storage; its replacement
        // has no source, so neither may count toward peer lookup bounds.
        store.register_with_source(
            0,
            64,
            vec![synth_digest(3); 4],
            vec![],
            vec![1; 4],
            Some(12),
            None,
        );
        assert_eq!(store.max_snapshot_tokens_for_rank(0), 32);
        assert!(store.unpin_checkpoint(pinned));
        assert_eq!(store.max_snapshot_tokens_for_ranks_at_least(0), 48);
        store.retain_rank_ids(7, &HashSet::new());
        assert_eq!(store.max_snapshot_tokens_for_ranks_at_least(1), 0);
        assert_eq!(store.max_snapshot_tokens_for_ranks_at_least(0), 32);
    }

    #[test]
    fn try_retire_for_eviction_blocks_while_pinned_including_across_retired_readers() {
        let mut store = ParkedCheckpointStore::new(16);
        let mk_digest = |v: u8| [v; 16];

        // Unregistered slot returns NotRegistered.
        assert_eq!(
            store.try_retire_for_eviction(0, 42),
            EvictionRetireOutcome::NotRegistered
        );
        assert!(!store.is_rank_slot_pinned(0, 42));

        // Two distinct checkpoints on rank 0 referencing snapshot_row 7.
        let id_a = store.register(0, 128, vec![mk_digest(1)], Vec::new(), vec![10], Some(7));
        let id_b = store.register(
            0,
            256,
            vec![mk_digest(1), mk_digest(2)],
            Vec::new(),
            vec![10, 11],
            Some(7),
        );
        let id_other = store.register(1, 128, vec![mk_digest(3)], Vec::new(), vec![20], Some(7));

        // Pin id_a -> blocks eviction on (0, 7) ONLY, not on (1, 7).
        assert!(store.pin_checkpoint(id_a).is_some());
        assert!(store.is_rank_slot_pinned(0, 7));
        assert!(!store.is_rank_slot_pinned(1, 7));
        assert_eq!(
            store.try_retire_for_eviction(0, 7),
            EvictionRetireOutcome::PinnedByPeer
        );
        assert_eq!(
            store.try_retire_for_eviction(1, 7),
            EvictionRetireOutcome::Retired(1)
        );
        assert_eq!(store.len(), 2);

        // Even after retain_rank_ids moves pinned id_a into `pinned_retired`,
        // (0, 7) MUST stay blocked until the last reader calls unpin_checkpoint!
        store.retain_rank_ids(0, &HashSet::from([id_b]));
        assert!(store.is_rank_slot_pinned(0, 7));
        assert_eq!(
            store.try_retire_for_eviction(0, 7),
            EvictionRetireOutcome::PinnedByPeer
        );

        // Releasing the pin unblocks eviction and retires remaining live id_b cleanly.
        assert!(store.unpin_checkpoint(id_a));
        assert!(!store.is_rank_slot_pinned(0, 7));
        assert_eq!(
            store.try_retire_for_eviction(0, 7),
            EvictionRetireOutcome::Retired(1)
        );
        assert_eq!(
            store.try_retire_for_eviction(0, 7),
            EvictionRetireOutcome::NotRegistered
        );
        assert_eq!(store.len(), 0);
        let _ = id_other;
        store.assert_trie_invariants();
    }

    #[test]
    fn pinned_snapshot_rows_snapshot_filters_rank_sorts_and_survives_retire() {
        let mut store = ParkedCheckpointStore::new(16);
        let mk_digest = |v: u8| [v; 16];
        let id_hi = store.register(0, 128, vec![mk_digest(1)], Vec::new(), vec![10], Some(9));
        let id_lo = store.register(0, 128, vec![mk_digest(2)], Vec::new(), vec![11], Some(3));
        // A second checkpoint on the same rank/snapshot row: the snapshot must
        // keep the row visible until BOTH pin holders unpin.
        let id_lo_dup = store.register(0, 128, vec![mk_digest(4)], Vec::new(), vec![13], Some(3));
        let id_other = store.register(1, 128, vec![mk_digest(3)], Vec::new(), vec![12], Some(4));
        assert!(store.pinned_snapshot_rows_for_rank(0).is_empty());
        assert!(store.pin_checkpoint(id_hi).is_some());
        assert!(store.pin_checkpoint(id_lo).is_some());
        assert!(store.pin_checkpoint(id_lo_dup).is_some());
        assert!(store.pin_checkpoint(id_other).is_some());
        fn sorted_rows(store: &ParkedCheckpointStore, rank: usize) -> Vec<usize> {
            let mut rows = store.pinned_snapshot_rows_for_rank(rank);
            rows.sort_unstable();
            rows
        }
        assert_eq!(sorted_rows(&store, 0), vec![3, 9]);
        assert_eq!(sorted_rows(&store, 1), vec![4]);
        assert!(store.pinned_snapshot_rows_for_rank(2).is_empty());

        // Retiring live rank-0 checkpoints moves them to `pinned_retired`;
        // the rank's pinned snapshot rows must stay visible to the wave-boundary
        // graph and eviction gates until every reader unpins.
        store.retain_rank_ids(0, &HashSet::new());
        assert_eq!(sorted_rows(&store, 0), vec![3, 9]);
        assert!(store.unpin_checkpoint(id_hi));
        assert_eq!(sorted_rows(&store, 0), vec![3]);
        // Releasing one of two pins on shared row 3 keeps it pinned.
        assert!(store.unpin_checkpoint(id_lo));
        assert_eq!(sorted_rows(&store, 0), vec![3]);
        assert!(store.unpin_checkpoint(id_lo_dup));
        assert!(store.pinned_snapshot_rows_for_rank(0).is_empty());
        assert_eq!(sorted_rows(&store, 1), vec![4]);
        assert!(store.unpin_checkpoint(id_other));
        assert!(store.pinned_snapshot_rows_for_rank(1).is_empty());
        store.assert_trie_invariants();
    }

    #[test]
    fn try_retire_all_for_rank_blocks_on_pinned_snapshotless_readers_until_unpin() {
        let mut store = ParkedCheckpointStore::new(16);
        let mk_digest = |v: u8| [v; 16];

        // A KV-only parked checkpoint has no snapshot row, but its checkpoint id
        // can still be pinned by an in-flight peer hydration reader. Rank-wide
        // retirement must stay blocked until that reader unpins.
        let id = store.register(0, 128, vec![mk_digest(9)], Vec::new(), vec![10], None);
        assert!(id > 0);
        let _rec = store
            .pin_checkpoint(id)
            .expect("snapshotless checkpoint pin");
        assert!(store.is_checkpoint_pinned(id));
        assert!(!store.is_rank_slot_pinned(0, 0));

        assert_eq!(
            store.try_retire_all_for_rank(0),
            EvictionRetireOutcome::PinnedByPeer,
            "in-flight pin on a retired snapshotless checkpoint must block rank retirement"
        );
        assert_eq!(store.len(), 0);
        assert!(store.is_checkpoint_pinned(id));

        // Repeating retirement while the reader is still live must remain blocked.
        assert_eq!(
            store.try_retire_all_for_rank(0),
            EvictionRetireOutcome::PinnedByPeer
        );
        assert!(store.unpin_checkpoint(id));
        assert!(!store.is_checkpoint_pinned(id));
        assert_eq!(
            store.try_retire_all_for_rank(0),
            EvictionRetireOutcome::NotRegistered
        );
        store.assert_trie_invariants();
    }

    #[test]
    fn rank_min_heaps_match_oracle_across_promotions_demotions_compressions_and_non_fifo_removes() {
        let world_size = 8usize;
        let page_tokens = 16usize;
        let geometry = TransferGeometry {
            page_tokens,
            ..TransferGeometry::dsv41_gen4_measured()
        };
        let cap = 320usize;
        let mut store = ParkedCheckpointStore::new(cap);
        let mut oracle = ReferenceStore::new(cap);
        let mut rng = Lcg(0xC0DE_5EED_CAFE_BABEu64);
        let peer_cached: Vec<BTreeSet<BlockDigest>> =
            (0..world_size).map(|_| BTreeSet::new()).collect();
        let peer_free = vec![64usize; world_size];

        // Shared fork preambles + 2-level sub-branches with >64 fanout to trigger
        // `rank_min_heaps` promotions (>= 64), 1-child compressions, non-FIFO
        // `retain_rank_ids` removals, dedup replacements, and demotions (<= 32).
        let shared_a = bench_digest(10_001);
        let shared_b = bench_digest(10_002);
        let mut rank_live_ids: Vec<Vec<u64>> = vec![Vec::new(); world_size];

        // Seed 80 distinct non-snapshot branches under `shared_a` so `rank_min_heaps`
        // promotes past `TRIE_HEAP_CHILDREN_MIN` (64) immediately before randomized churn.
        for i in 0..80usize {
            let rank = i % world_size;
            let blocks = vec![shared_a, bench_digest(30_000 + i as u64)];
            let pt = blocks.len() * page_tokens;
            let pages = vec![0u32, 1u32];
            let id_f = store.register(rank, pt, blocks.clone(), Vec::new(), pages.clone(), None);
            let id_r = oracle.register(rank, pt, blocks, Vec::new(), pages, None);
            assert_eq!(id_f, id_r);
            rank_live_ids[rank].push(id_f);
        }
        store.assert_trie_invariants();
        assert!(
            store.trie.nodes.iter().any(|n| n.rank_min_heaps.is_some()),
            "80-child shared fork must activate rank_min_heaps"
        );
        let mut saw_active_heap_during_churn = false;

        for step in 0..1_500usize {
            let op = rng.range(10);
            if op < 7 {
                // Register non-snapshot (75%) or snapshot (25%) across high-fanout root,
                // shared fork `shared_a` (up to 128 children), or 2-level branch.
                let rank = rng.range(world_size);
                let is_snap = rng.range(4) == 0;
                let shape = rng.range(5);
                let blocks = match shape {
                    0 => vec![bench_digest(20_000 + rng.range(128) as u64)],
                    1 | 2 => vec![shared_a, bench_digest(30_000 + rng.range(128) as u64)],
                    3 => vec![
                        shared_a,
                        bench_digest(40_000 + rng.range(4) as u64),
                        bench_digest(50_000 + rng.range(24) as u64),
                    ],
                    _ => vec![
                        shared_a,
                        shared_b,
                        bench_digest(60_000 + rng.range(16) as u64),
                    ],
                };
                let parked_tokens = blocks.len() * page_tokens;
                let page_ids: Vec<u32> = (0..blocks.len() as u32).collect();
                let snap_row = is_snap.then(|| rng.range(32));
                let id_fast = store.register(
                    rank,
                    parked_tokens,
                    blocks.clone(),
                    Vec::new(),
                    page_ids.clone(),
                    snap_row,
                );
                let id_ref =
                    oracle.register(rank, parked_tokens, blocks, Vec::new(), page_ids, snap_row);
                assert_eq!(id_fast, id_ref);
                rank_live_ids[rank].push(id_fast);
            } else if op < 9 {
                // Non-FIFO mid-tree removal via `retain_rank_ids` (drops random half of one rank).
                let rank = rng.range(world_size);
                let mut keep = HashSet::new();
                for &id in &rank_live_ids[rank] {
                    if rng.range(2) == 0 {
                        keep.insert(id);
                    }
                }
                rank_live_ids[rank].retain(|id| keep.contains(id));
                store.retain_rank_ids(rank, &keep);
                oracle.retain_rank_ids(rank, &keep);
            } else {
                // Verify exact hydration lookup parity across all shapes.
                for query in [
                    vec![shared_a, bench_digest(30_000 + rng.range(40) as u64)],
                    vec![shared_a, bench_digest(40_000 + rng.range(4) as u64)],
                    vec![shared_a, shared_b],
                    vec![bench_digest(20_000 + rng.range(40) as u64)],
                ] {
                    let pt = query.len() * page_tokens + 1;
                    let fast = store
                        .lookup_hydration(
                            &query,
                            pt,
                            None,
                            world_size,
                            &peer_cached,
                            &peer_free,
                            geometry,
                            false,
                        )
                        .unwrap();
                    let expected = oracle
                        .lookup_hydration(
                            &query,
                            pt,
                            None,
                            world_size,
                            &peer_cached,
                            &peer_free,
                            geometry,
                            false,
                        )
                        .unwrap();
                    assert_eq!(fast, expected, "step {step} lookup mismatch");
                }
            }
            if step % 16 == 0 {
                if store.trie.nodes.iter().any(|n| n.rank_min_heaps.is_some()) {
                    saw_active_heap_during_churn = true;
                }
                store.assert_trie_invariants();
            }
        }
        assert!(
            saw_active_heap_during_churn,
            "fuzz test must sustain active rank_min_heaps during randomized churn"
        );
        store.assert_trie_invariants();
        // Drain every rank to verify clean heap demotion back to 0 active heaps.
        for r in 0..world_size {
            store.retain_rank_ids(r, &HashSet::new());
            oracle.retain_rank_ids(r, &HashSet::new());
            store.assert_trie_invariants();
        }
        assert!(store.trie.nodes.iter().all(|n| n.rank_min_heaps.is_none()));

        // Also verify `lookup_wide_peer_candidate` with hoisted `missing_whole` across
        // 8 peers sharing an identical 16-block prefix matches exact manual tie-breaking.
        let mut wide = ParkedCheckpointStore::new(64);
        let shared_16: Vec<BlockDigest> = (0..16u64).map(|k| bench_digest(90_000 + k)).collect();
        let dst_cached: BTreeSet<BlockDigest> = shared_16[..6].iter().copied().collect();
        for r in 0..8usize {
            let pages: Vec<u32> = (0..16u32).collect();
            let _ = wide.register(
                r,
                16 * page_tokens,
                shared_16.clone(),
                Vec::new(),
                pages,
                Some(r),
            );
        }
        // Rank 3 adds a 17-page (partial tail) variant at the exact same 16 whole blocks.
        let mut pages17: Vec<u32> = (0..17u32).collect();
        let id_tail = wide.register(
            3,
            16 * page_tokens + 5,
            shared_16.clone(),
            vec![7, 8, 9, 10, 11],
            pages17.split_off(0),
            Some(99),
        );
        let mut prompt_ids = vec![1u32; 16 * page_tokens + 5];
        prompt_ids[16 * page_tokens..].copy_from_slice(&[7, 8, 9, 10, 11]);
        let cand_tail = wide
            .lookup_wide_peer_candidate(
                0,
                &shared_16,
                16 * page_tokens + 5,
                Some(&prompt_ids),
                8,
                page_tokens,
                0,
                1,
                &dst_cached,
                true,
            )
            .unwrap()
            .expect("peer with longer tail must win");
        assert_eq!(cand_tail.record.checkpoint.checkpoint_id, id_tail);
        assert_eq!(cand_tail.missing_pages, 10 + 1);

        // Without matching tail, lowest non-dst peer (rank 1, id=2) must win with missing_pages=10.
        let cand_whole = wide
            .lookup_wide_peer_candidate(
                0,
                &shared_16,
                16 * page_tokens + 1,
                None,
                8,
                page_tokens,
                0,
                1,
                &dst_cached,
                false,
            )
            .unwrap()
            .expect("peer whole-block match");
        assert_eq!(cand_whole.record.checkpoint.owner_rank, 1);
        assert_eq!(cand_whole.missing_pages, 10);
    }

    #[test]
    #[ignore = "PR4 off-card CPU benchmark: high-fanout no-snap FIFO churn & hoisted wide peer lookup"]
    fn bench_checkpoint_index_high_fanout_nosnap_fifo_and_wide_peer_ab() {
        use std::time::Instant;

        let world_size = 8usize;
        let page_tokens = 128usize;

        // 1. High-fanout root non-snapshot FIFO eviction churn at capacity 4,096.
        {
            const CAP: usize = 4_096;
            const CHURN: usize = 4_096;
            let mut store = ParkedCheckpointStore::new(CAP);
            for i in 0..CAP {
                let _ = store.register(
                    i % world_size,
                    2 * page_tokens,
                    vec![
                        bench_digest(1_000_000 + i as u64),
                        bench_digest(2_000_000 + i as u64),
                    ],
                    Vec::new(),
                    vec![0, 1],
                    None,
                );
            }
            let t0 = Instant::now();
            for i in 0..CHURN {
                let k = (CAP + i) as u64;
                let _ = store.register(
                    i % world_size,
                    2 * page_tokens,
                    vec![bench_digest(1_000_000 + k), bench_digest(2_000_000 + k)],
                    Vec::new(),
                    vec![0, 1],
                    None,
                );
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / CHURN as f64;
            eprintln!("PR4_BENCH nosnap_root_fanout_c4096_fifo_churn us_per_evict={us:.3}");
        }

        // 2. High-fanout shared-preamble non-snapshot FIFO eviction churn at capacity 4,096.
        {
            const CAP: usize = 4_096;
            const CHURN: usize = 4_096;
            let preamble: Vec<BlockDigest> = (0..16u64).map(|k| bench_digest(500 + k)).collect();
            let mut store = ParkedCheckpointStore::new(CAP);
            for i in 0..CAP {
                let mut d = preamble.clone();
                d.push(bench_digest(5_000_000 + i as u64));
                let _ = store.register(
                    i % world_size,
                    d.len() * page_tokens,
                    d,
                    Vec::new(),
                    (0..17u32).collect(),
                    None,
                );
            }
            let t0 = Instant::now();
            for i in 0..CHURN {
                let mut d = preamble.clone();
                d.push(bench_digest(5_000_000 + (CAP + i) as u64));
                let _ = store.register(
                    i % world_size,
                    d.len() * page_tokens,
                    d,
                    Vec::new(),
                    (0..17u32).collect(),
                    None,
                );
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / CHURN as f64;
            eprintln!("PR4_BENCH nosnap_shared_preamble_c4096_fifo_churn us_per_evict={us:.3}");
        }

        // 3. `lookup_wide_peer_candidate` with 16 peer snapshots at the same 512-block node.
        {
            const BLOCKS: usize = 512;
            const QUERIES: usize = 2_000;
            let shared: Vec<BlockDigest> = (0..BLOCKS as u64)
                .map(|k| bench_digest(80_000 + k))
                .collect();
            let dst_cached: BTreeSet<BlockDigest> = (0..1_024u64)
                .map(|k| bench_digest(80_000 + k * 2))
                .collect();
            let mut store = ParkedCheckpointStore::new(64);
            for slot in 0..16usize {
                let rank = (slot % 7) + 1;
                let _ = store.register(
                    rank,
                    BLOCKS * page_tokens,
                    shared.clone(),
                    Vec::new(),
                    (0..BLOCKS as u32).collect(),
                    Some(slot),
                );
            }
            let t0 = Instant::now();
            let mut sum_missing = 0usize;
            for _ in 0..QUERIES {
                let cand = store
                    .lookup_wide_peer_candidate(
                        0,
                        &shared,
                        BLOCKS * page_tokens + 1,
                        None,
                        8,
                        page_tokens,
                        0,
                        1,
                        &dst_cached,
                        false,
                    )
                    .unwrap()
                    .unwrap();
                sum_missing += cand.missing_pages;
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / QUERIES as f64;
            eprintln!(
                "PR4_BENCH wide_peer_hoisted_missing_16peers_512blocks us_per_lookup={us:.3} sum_missing={sum_missing}"
            );
        }
    }

    #[test]
    fn longest_peer_prefix_reports_deepest_sibling_including_non_snapshot_and_sub_page() {
        let page_tokens = 16usize;
        let blocks: Vec<BlockDigest> = (0..6u64).map(|k| bench_digest(91_000 + k)).collect();
        let prompt_ids: Vec<u32> = (0..104u32).collect();
        let mut store = ParkedCheckpointStore::new(32);

        // Rank 0 holds the longest prefix (6 blocks = 96 tok), but queries from
        // Rank 0 must ignore self-owned entries.
        let _ = store.register(
            0,
            6 * page_tokens,
            blocks[..6].to_vec(),
            Vec::new(),
            (0..6u32).collect(),
            Some(1),
        );
        // Rank 3 holds 3 blocks with a snapshot row (48 tok).
        let _ = store.register(
            3,
            3 * page_tokens,
            blocks[..3].to_vec(),
            Vec::new(),
            (10..13u32).collect(),
            Some(2),
        );
        // Rank 2 holds 4 blocks WITHOUT a snapshot row (64 tok) — still visible
        // to observability queries so cross-rank misses attribute truthfully.
        let _ = store.register(
            2,
            4 * page_tokens,
            blocks[..4].to_vec(),
            Vec::new(),
            (20..24u32).collect(),
            None,
        );
        // Rank 1 holds 4 blocks + 5 tail tokens = 69 tok with a snapshot row.
        let _ = store.register(
            1,
            4 * page_tokens + 5,
            blocks[..4].to_vec(),
            prompt_ids[64..69].to_vec(),
            (30..35u32).collect(),
            Some(3),
        );

        // With matching tail tokens, Rank 1's 69-token checkpoint wins for Rank 0.
        assert_eq!(
            store.longest_peer_prefix(
                0,
                &blocks,
                prompt_ids.len(),
                Some(&prompt_ids),
                page_tokens,
                true,
            ),
            Some((69, 1))
        );
        // With diverging tail tokens, Rank 1's sub-page checkpoint is rejected
        // and Rank 2's 64-token non-snapshot checkpoint wins.
        let mut diverged_ids = prompt_ids.clone();
        diverged_ids[66] = 999_999;
        assert_eq!(
            store.longest_peer_prefix(
                0,
                &blocks,
                diverged_ids.len(),
                Some(&diverged_ids),
                page_tokens,
                true,
            ),
            Some((64, 2))
        );
        // Query from Rank 1 sees Rank 0's 96-token checkpoint.
        assert_eq!(
            store.longest_peer_prefix(
                1,
                &blocks,
                prompt_ids.len(),
                Some(&prompt_ids),
                page_tokens,
                true,
            ),
            Some((96, 0))
        );
        // With `allow_exact_resume == false`, an exact-length 64-token prompt
        // cannot match 64-token checkpoints and falls back to Rank 3's 48 tokens.
        assert_eq!(
            store.longest_peer_prefix(
                0,
                &blocks[..4],
                64,
                Some(&prompt_ids[..64]),
                page_tokens,
                false,
            ),
            Some((48, 3))
        );
        // Cold prompt with unknown block 0 returns None.
        let cold = vec![bench_digest(999_999)];
        assert_eq!(
            store.longest_peer_prefix(0, &cold, 16, Some(&prompt_ids[..16]), page_tokens, true),
            None
        );
    }

    #[test]
    fn retire_refused_checkpoint_quarantines_republish_preserves_pins_and_clears_on_slot_reuse() {
        let page_tokens = 16usize;
        let blocks_a: Vec<BlockDigest> = (0..4u64).map(|k| bench_digest(92_000 + k)).collect();
        let blocks_b: Vec<BlockDigest> = (0..4u64).map(|k| bench_digest(93_000 + k)).collect();
        let prompt_a: Vec<u32> = (0..80u32).collect();
        let prompt_b: Vec<u32> = (1000..1080u32).collect();
        let mut store = ParkedCheckpointStore::new(32);

        let cid_a = store.register(
            0,
            4 * page_tokens,
            blocks_a.clone(),
            Vec::new(),
            vec![0, 1, 2, 3],
            Some(7),
        );
        assert!(cid_a > 0);
        assert_eq!(store.len(), 1);

        // Concurrent peer DMA holds a pin on `cid_a` when another rank's
        // `restore1` refuses it.
        assert!(store.pin_checkpoint(cid_a).is_some());
        assert_eq!(store.retire_refused_checkpoint(cid_a), Some((0, Some(7))));
        assert_eq!(
            store.len(),
            0,
            "retired refused checkpoint must disappear immediately from live lookup"
        );
        assert!(
            store.is_checkpoint_pinned(cid_a),
            "in-flight peer DMA pin must move to pinned_retired without blocking"
        );
        assert!(
            store
                .lookup_wide_peer_candidate(
                    1,
                    &blocks_a,
                    prompt_a.len(),
                    Some(&prompt_a),
                    4,
                    page_tokens,
                    0,
                    page_tokens,
                    &BTreeSet::new(),
                    false,
                )
                .expect("lookup after retire")
                .is_none(),
            "peer rank must not re-acquire quarantined checkpoint"
        );

        // Owner `ForceRepublishAll` re-advertising the same `(owner=0, row=7,
        // prefix A)` must be suppressed by the quarantine ring.
        let blocked_id = store.register(
            0,
            4 * page_tokens,
            blocks_a.clone(),
            Vec::new(),
            vec![0, 1, 2, 3],
            Some(7),
        );
        assert_eq!(blocked_id, 0);
        assert_eq!(store.len(), 0);

        // Releasing the in-flight peer DMA pin drains `pinned_retired` cleanly.
        assert!(store.unpin_checkpoint(cid_a));
        assert!(!store.is_checkpoint_pinned(cid_a));
        assert_eq!(store.pinned_count(), 0);

        // Idempotent second retire on already-absent id returns None.
        assert_eq!(store.retire_refused_checkpoint(cid_a), None);

        // Once owner rank 0 overwrites snapshot row 7 with a genuinely new
        // prefix B, registration succeeds and clears the old row-7 quarantine.
        let cid_b = store.register(
            0,
            4 * page_tokens,
            blocks_b.clone(),
            Vec::new(),
            vec![4, 5, 6, 7],
            Some(7),
        );
        assert!(cid_b > 0);
        assert_eq!(store.len(), 1);
        let cand_b = store
            .lookup_wide_peer_candidate(
                1,
                &blocks_b,
                prompt_b.len(),
                Some(&prompt_b),
                4,
                page_tokens,
                0,
                page_tokens,
                &BTreeSet::new(),
                false,
            )
            .expect("lookup new prefix")
            .expect("reused snapshot row with fresh prefix must be visible");
        assert_eq!(cand_b.record.checkpoint.checkpoint_id, cid_b);
    }
}
