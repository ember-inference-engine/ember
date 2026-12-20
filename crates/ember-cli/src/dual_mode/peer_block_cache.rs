//! Pin-safe per-rank follower KV block cache for live dual-mode serving
//! (`david/ember#998`).
//!
//! Under owner-routed Narrow execution (`TP-Attention + EP-MoE`), every request
//! has one `owner_rank` (which publishes its `SessionCache` entry and snapshot
//! row on finish) and `W - 1` follower ranks (which hold `LiveMirror`s with
//! identical MLA KV blocks across the whole prompt and reply). Without a
//! follower block cache, dropping a `LiveMirror` on turn completion or on a
//! `Narrow -> Wide` (`WidenImmediate`) flip discards all `100..250` whole KV
//! pages on the `W - 1` sibling cards, forcing every returning multi-turn
//! request to P2P-copy `30..90 MB` of whole KV pages all over again.
//!
//! [`DualModePeerBlockCache`] lives on `Serving` (persisting across `Done` idle
//! gaps between sequential C1 turns and across `Wide` bursts, while remaining
//! empty and zero-cost whenever `dp_ep_narrow_lanes == 0`). It holds ONLY
//! immutable completed whole KV pages (`BlockDigest -> (phys_page_id, lease)`),
//! needs zero snapshot rows and zero GPU launches, pins active mirror/Phase-1
//! readers against eviction, and yields unpinned pages on demand ahead of
//! `SessionCache` entries so Wide mode keeps 100% of VRAM capacity.

use std::cell::Cell;
use std::collections::hash_map::RandomState;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use ember_core::PageLease;

use crate::session_cache::BlockDigest;

/// Fast zero-`unsafe` 64-bit mixer for internal 128-bit `BlockDigest` maps
/// ([`PeerDigestMap`]), avoiding SipHash-1-3 overhead on every peer-block
/// lookup, pin, insert, and eviction.
///
/// Folds prior hasher state across writes (preserving length prefixes emitted
/// by `[u8; 16]::hash` and arbitrary multi-write sequences) and mixes both
/// 64-bit halves through independent nonlinear steps so algebraic cancellations
/// such as `hi == -rotl(lo, 32)` do not collide. Strictly scoped to internal
/// SHA-256-derived [`BlockDigest`] keys (never for untrusted external map keys).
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
    fn finish(&self) -> u64 {
        Self::mix64(self.0)
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0 ^ (i as u64)).wrapping_mul(Self::K1);
    }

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
}

/// Per-process random seed derived once from [`RandomState`] so fast
/// `BlockDigest` maps resist adversarial collision grinding without SipHash.
#[inline]
fn peer_digest_hash_seed() -> u64 {
    static SEED: OnceLock<u64> = OnceLock::new();
    *SEED.get_or_init(|| RandomState::new().hash_one(0x9e37_79b9_7f4a_7c15u64))
}

#[derive(Clone, Copy)]
struct SeededBlockDigestBuildHasher(u64);

impl Default for SeededBlockDigestBuildHasher {
    #[inline]
    fn default() -> Self {
        Self(peer_digest_hash_seed())
    }
}

impl BuildHasher for SeededBlockDigestBuildHasher {
    type Hasher = BlockDigestHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        BlockDigestHasher(self.0)
    }
}

type PeerDigestMap<V> = HashMap<BlockDigest, V, SeededBlockDigestBuildHasher>;

/// Lock-free O(1) gauges mirrored by [`DualModePeerBlockCache`] for live
/// `/metrics` visibility (`ember_dual_mode_peer_block_cache_pages` and
/// `ember_dual_mode_peer_block_cache_reclaimable_pages`).
#[derive(Debug, Default)]
pub(crate) struct PeerBlockCacheMetrics {
    resident_pages: AtomicU64,
    reclaimable_pages: AtomicU64,
}

impl PeerBlockCacheMetrics {
    #[inline]
    pub(crate) fn update(&self, resident: usize, reclaimable: usize) {
        self.resident_pages
            .store(resident as u64, Ordering::Relaxed);
        self.reclaimable_pages
            .store(reclaimable as u64, Ordering::Relaxed);
    }

    #[inline]
    #[must_use]
    pub(crate) fn snapshot(&self) -> (u64, u64) {
        (
            self.resident_pages.load(Ordering::Relaxed),
            self.reclaimable_pages.load(Ordering::Relaxed),
        )
    }
}

/// Maximum per-cache incremental delta entries retained for O(delta)
/// `DualModeDigestCache::refresh_cached_with_peer` updates before trimming the
/// oldest half and falling back to a single full merge for lagging callers.
const MAX_PEER_DELTA_LOG: usize = 4_096;

static NEXT_PEER_CACHE_ID: AtomicU64 = AtomicU64::new(1);

/// Origin of a resident physical KV page pinned for a `PeerCachedPageBind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PinnedBlockSource {
    /// Pinned via `CachedPrefix::claim_reader()` on `Serving::cached`.
    CacheSlot(i64),
    /// Pinned via [`DualModePeerBlockCache::pin`] on `Serving::peer_block_cache`.
    PeerBlock(BlockDigest),
}

const NONE_POS: u32 = u32::MAX;

/// Compact 8-byte HashMap value (`24 B` total bucket with `16 B` `BlockDigest`)
/// so [`DualModePeerBlockCache::lookup_page`], [`DualModePeerBlockCache::digests`],
/// and [`DualModePeerBlockCache::all_page_ids`] stay 3× denser in cache without
/// touching the backing slot slab.
#[derive(Clone, Copy)]
struct SlotRef {
    slot: u32,
    phys_page_id: u32,
}

#[cfg(test)]
struct PeerCachedBlock {
    phys_page_id: u32,
    lease: Option<PageLease>,
    readers: usize,
    lru_seq: u64,
}

/// Where an unpinned `PageLease`-backed slot currently resides in the exact
/// `(lru_seq, digest)` eviction index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnpinnedLoc {
    /// Pinned, unleased (`lease.is_none()`), or free.
    None,
    /// Linked inside the strictly-increasing `O(1)` intrusive doubly-linked
    /// `mono` list (`mono_prev` / `mono_next`).
    Mono,
    /// Stored inside the 4-ary `out_of_order` min-heap at `heap_pos`.
    OutOfOrder,
}

struct PeerSlot {
    digest: BlockDigest,
    lease: Option<PageLease>,
    readers: usize,
    lru_seq: u64,
    loc: UnpinnedLoc,
    /// Intrusive doubly-linked list links when `loc == UnpinnedLoc::Mono`.
    mono_prev: u32,
    mono_next: u32,
    /// Index inside `out_of_order` heap when `loc == UnpinnedLoc::OutOfOrder`,
    /// or [`NONE_POS`] otherwise.
    heap_pos: u32,
    /// Intrusive free-list link when free (`NONE_POS` when live).
    next_free: u32,
    live: bool,
}

/// Compact 16-byte 4-ary min-heap node (4 entries per 64-byte L1 cache line)
/// used strictly for entries unpinned with an older `lru_seq <= mono_tail` or
/// inserted under `u64::MAX` saturation.
#[derive(Clone, Copy)]
struct HeapEntry {
    lru_seq: u64,
    slot: u32,
}

/// Per-rank LRU cache of immutable whole-block KV pages harvested from
/// follower `LiveMirror`s on clean retirement or `WidenImmediate`.
pub(crate) struct DualModePeerBlockCache {
    cache_id: u64,
    index: PeerDigestMap<SlotRef>,
    slots: Vec<PeerSlot>,
    free_head: u32,
    /// `O(1)` intrusive doubly-linked list of unpinned `PageLease`-backed
    /// blocks in strictly ascending `lru_seq` order (`mono_head` is oldest,
    /// `mono_tail` is newest). Absorbs 100% of monotonic `insert`, `refresh`,
    /// `pin`, in-order `unpin`, and `evict_unpinned` in O(1) with zero tree
    /// walks, zero heap sifts, and zero per-entry allocations.
    mono_head: u32,
    mono_tail: u32,
    mono_len: usize,
    /// Compact 16-byte 4-ary indexed min-heap holding only blocks whose
    /// `lru_seq <= mono_tail.lru_seq` when becoming reclaimable (e.g. blocks
    /// unpinned with an older pin-time `lru_seq`, or ties at `u64::MAX`).
    /// `evict_unpinned` merges `mono_head` against `out_of_order[0]` in O(1),
    /// preserving bit-exact `(lru_seq, digest)` eviction order across every
    /// possible operation sequence.
    out_of_order: Vec<HeapEntry>,
    /// Monotonic epoch bumped whenever the resident digest set or page IDs
    /// change (insert of a new digest or eviction), enabling O(1) steady-state
    /// and O(delta) incremental `BTreeSet<BlockDigest>` caching in
    /// `DualModeDigestCache`.
    epoch: u64,
    /// Bounded chronological log of `(epoch_after_mutation, digest, added)`.
    /// Every epoch strictly greater than `delta_floor_epoch` up to `epoch` is
    /// recorded completely (never splitting a multi-victim `evict_unpinned`
    /// epoch).
    delta_log: Vec<(u64, BlockDigest, bool)>,
    delta_floor_epoch: u64,
    next_lru: u64,
    /// Cached `(vram_limit, unpinned_vram_pages)` count maintained in O(1)
    /// across all unpinned-set transitions so `reclaimable_vram_pages` and
    /// empty-VRAM `evict_unpinned_vram` calls execute in O(1) without scanning
    /// `self.slots`.
    unpinned_vram_memo: Cell<Option<(u64, usize)>>,
    /// Cached `(vram_limit, unpinned_host_vmm_pages)` count maintained in O(1)
    /// across all unpinned-set transitions so empty-HostVmm
    /// `evict_unpinned_host_vmm` calls return in O(1) without popping and
    /// reinserting pure-VRAM peer blocks during sustained L2 maintenance.
    unpinned_host_vmm_memo: Cell<Option<(u64, usize)>>,
    metrics: Arc<PeerBlockCacheMetrics>,
}

impl Default for DualModePeerBlockCache {
    fn default() -> Self {
        Self {
            cache_id: NEXT_PEER_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            index: PeerDigestMap::default(),
            slots: Vec::new(),
            free_head: NONE_POS,
            mono_head: NONE_POS,
            mono_tail: NONE_POS,
            mono_len: 0,
            out_of_order: Vec::new(),
            epoch: 0,
            delta_log: Vec::new(),
            delta_floor_epoch: 0,
            next_lru: 0,
            unpinned_vram_memo: Cell::new(None),
            unpinned_host_vmm_memo: Cell::new(None),
            metrics: Arc::new(PeerBlockCacheMetrics::default()),
        }
    }
}

impl DualModePeerBlockCache {
    #[inline]
    fn slot_vram_pages(slot: &PeerSlot, vram_limit: u64) -> usize {
        slot.lease.as_ref().map_or(0, |lease| {
            lease
                .pages()
                .iter()
                .filter(|&&pid| pid < vram_limit)
                .count()
        })
    }

    fn slot_host_vmm_pages(slot: &PeerSlot, vram_limit: u64) -> usize {
        slot.lease.as_ref().map_or(0, |lease| {
            lease
                .pages()
                .iter()
                .filter(|&&pid| pid >= vram_limit)
                .count()
        })
    }

    #[inline]
    fn note_unpinned_vram_add(&self, slot_idx: u32) {
        let slot = &self.slots[slot_idx as usize];
        if let Some((limit, count)) = self.unpinned_vram_memo.get() {
            let delta = Self::slot_vram_pages(slot, limit);
            if delta > 0 {
                self.unpinned_vram_memo
                    .set(Some((limit, count.saturating_add(delta))));
            }
        }
        if let Some((limit, count)) = self.unpinned_host_vmm_memo.get() {
            let delta = Self::slot_host_vmm_pages(slot, limit);
            if delta > 0 {
                self.unpinned_host_vmm_memo
                    .set(Some((limit, count.saturating_add(delta))));
            }
        }
    }

    #[inline]
    fn note_unpinned_vram_sub(&self, slot_idx: u32) {
        let slot = &self.slots[slot_idx as usize];
        if let Some((limit, count)) = self.unpinned_vram_memo.get() {
            let delta = Self::slot_vram_pages(slot, limit);
            if delta > 0 {
                debug_assert!(
                    count >= delta,
                    "unpinned_vram_memo underflow: count={count} delta={delta}"
                );
                self.unpinned_vram_memo
                    .set(Some((limit, count.saturating_sub(delta))));
            }
        }
        if let Some((limit, count)) = self.unpinned_host_vmm_memo.get() {
            let delta = Self::slot_host_vmm_pages(slot, limit);
            if delta > 0 {
                debug_assert!(
                    count >= delta,
                    "unpinned_host_vmm_memo underflow: count={count} delta={delta}"
                );
                self.unpinned_host_vmm_memo
                    .set(Some((limit, count.saturating_sub(delta))));
            }
        }
    }

    #[inline]
    fn sync_metrics(&self) {
        self.metrics
            .update(self.index.len(), self.reclaimable_pages());
    }

    #[inline(always)]
    fn heap_less(a: HeapEntry, b: HeapEntry, slots: &[PeerSlot]) -> bool {
        if a.lru_seq != b.lru_seq {
            a.lru_seq < b.lru_seq
        } else {
            slots[a.slot as usize].digest < slots[b.slot as usize].digest
        }
    }

    #[inline]
    fn sift_up(heap: &mut [HeapEntry], slots: &mut [PeerSlot], mut pos: usize) {
        let item = heap[pos];
        while pos > 0 {
            let parent = (pos - 1) >> 2;
            let parent_entry = heap[parent];
            if !Self::heap_less(item, parent_entry, slots) {
                break;
            }
            heap[pos] = parent_entry;
            slots[parent_entry.slot as usize].heap_pos = pos as u32;
            pos = parent;
        }
        heap[pos] = item;
        slots[item.slot as usize].heap_pos = pos as u32;
    }

    #[inline]
    fn sift_down(heap: &mut [HeapEntry], slots: &mut [PeerSlot], mut pos: usize) {
        let len = heap.len();
        let item = heap[pos];
        loop {
            let first = (pos << 2) + 1;
            if first >= len {
                break;
            }
            let last = (first + 4).min(len);
            let mut best = first;
            let mut best_entry = heap[first];
            let mut c = first + 1;
            while c < last {
                let cand = heap[c];
                if Self::heap_less(cand, best_entry, slots) {
                    best = c;
                    best_entry = cand;
                }
                c += 1;
            }
            if !Self::heap_less(best_entry, item, slots) {
                break;
            }
            heap[pos] = best_entry;
            slots[best_entry.slot as usize].heap_pos = pos as u32;
            pos = best;
        }
        heap[pos] = item;
        slots[item.slot as usize].heap_pos = pos as u32;
    }

    #[inline]
    fn link_mono_tail(&mut self, slot: u32) {
        let old_tail = self.mono_tail;
        {
            let s = &mut self.slots[slot as usize];
            s.loc = UnpinnedLoc::Mono;
            s.mono_prev = old_tail;
            s.mono_next = NONE_POS;
            s.heap_pos = NONE_POS;
        }
        if old_tail != NONE_POS {
            self.slots[old_tail as usize].mono_next = slot;
        } else {
            self.mono_head = slot;
        }
        self.mono_tail = slot;
        self.mono_len += 1;
        self.note_unpinned_vram_add(slot);
    }

    #[inline]
    fn unlink_mono(&mut self, slot: u32) {
        self.note_unpinned_vram_sub(slot);
        let (prev, next) = {
            let s = &mut self.slots[slot as usize];
            let links = (s.mono_prev, s.mono_next);
            s.loc = UnpinnedLoc::None;
            s.mono_prev = NONE_POS;
            s.mono_next = NONE_POS;
            links
        };
        if prev != NONE_POS {
            self.slots[prev as usize].mono_next = next;
        } else {
            self.mono_head = next;
        }
        if next != NONE_POS {
            self.slots[next as usize].mono_prev = prev;
        } else {
            self.mono_tail = prev;
        }
        self.mono_len -= 1;
    }

    #[inline]
    fn pop_mono_head(&mut self) -> u32 {
        let head = self.mono_head;
        self.note_unpinned_vram_sub(head);
        let next = self.slots[head as usize].mono_next;
        {
            let s = &mut self.slots[head as usize];
            s.loc = UnpinnedLoc::None;
            s.mono_prev = NONE_POS;
            s.mono_next = NONE_POS;
        }
        self.mono_head = next;
        if next != NONE_POS {
            self.slots[next as usize].mono_prev = NONE_POS;
        } else {
            self.mono_tail = NONE_POS;
        }
        self.mono_len -= 1;
        head
    }

    #[inline]
    fn heap_push(&mut self, slot: u32, lru_seq: u64) {
        let pos = self.out_of_order.len();
        self.slots[slot as usize].loc = UnpinnedLoc::OutOfOrder;
        self.out_of_order.push(HeapEntry { lru_seq, slot });
        Self::sift_up(&mut self.out_of_order, &mut self.slots, pos);
        self.note_unpinned_vram_add(slot);
    }

    #[inline]
    fn heap_remove(&mut self, slot: u32) {
        let pos = self.slots[slot as usize].heap_pos as usize;
        assert!(
            pos < self.out_of_order.len() && self.out_of_order[pos].slot == slot,
            "out_of_order heap back-pointer corrupt on remove"
        );
        self.note_unpinned_vram_sub(slot);
        self.slots[slot as usize].loc = UnpinnedLoc::None;
        self.slots[slot as usize].heap_pos = NONE_POS;
        let last = self.out_of_order.pop().expect("heap non-empty on remove");
        if pos < self.out_of_order.len() {
            self.out_of_order[pos] = last;
            self.slots[last.slot as usize].heap_pos = pos as u32;
            if pos > 0 && Self::heap_less(last, self.out_of_order[(pos - 1) >> 2], &self.slots) {
                Self::sift_up(&mut self.out_of_order, &mut self.slots, pos);
            } else {
                Self::sift_down(&mut self.out_of_order, &mut self.slots, pos);
            }
        }
    }

    #[inline]
    fn heap_pop_min(&mut self) -> u32 {
        let min = self.out_of_order[0];
        self.note_unpinned_vram_sub(min.slot);
        self.slots[min.slot as usize].loc = UnpinnedLoc::None;
        self.slots[min.slot as usize].heap_pos = NONE_POS;
        let last = self.out_of_order.pop().expect("heap non-empty on pop");
        if !self.out_of_order.is_empty() {
            self.out_of_order[0] = last;
            self.slots[last.slot as usize].heap_pos = 0;
            Self::sift_down(&mut self.out_of_order, &mut self.slots, 0);
        }
        min.slot
    }

    /// Insert a newly-reclaimable leased `slot` into the `O(1)` `mono` list
    /// when `lru_seq` strictly exceeds `mono_tail.lru_seq` (the 99.9% monotonic
    /// path), or into the 4-ary `out_of_order` heap otherwise.
    #[inline]
    fn unpinned_insert(&mut self, slot: u32, lru_seq: u64) {
        if self.mono_tail == NONE_POS || lru_seq > self.slots[self.mono_tail as usize].lru_seq {
            self.link_mono_tail(slot);
        } else {
            self.heap_push(slot, lru_seq);
        }
    }

    #[inline]
    fn unpinned_remove(&mut self, slot: u32) {
        match self.slots[slot as usize].loc {
            UnpinnedLoc::Mono => self.unlink_mono(slot),
            UnpinnedLoc::OutOfOrder => self.heap_remove(slot),
            UnpinnedLoc::None => {}
        }
    }

    #[inline]
    fn unpinned_refresh_lru(&mut self, slot: u32, new_lru: u64) {
        match self.slots[slot as usize].loc {
            UnpinnedLoc::Mono => {
                if self.mono_tail == slot {
                    return;
                }
                self.unlink_mono(slot);
                self.unpinned_insert(slot, new_lru);
            }
            UnpinnedLoc::OutOfOrder => {
                if self.mono_tail == NONE_POS
                    || new_lru > self.slots[self.mono_tail as usize].lru_seq
                {
                    self.heap_remove(slot);
                    self.link_mono_tail(slot);
                } else {
                    let pos = self.slots[slot as usize].heap_pos as usize;
                    assert!(
                        pos < self.out_of_order.len() && self.out_of_order[pos].slot == slot,
                        "out_of_order heap back-pointer corrupt on refresh"
                    );
                    self.out_of_order[pos].lru_seq = new_lru;
                    Self::sift_down(&mut self.out_of_order, &mut self.slots, pos);
                }
            }
            UnpinnedLoc::None => {}
        }
    }

    #[inline]
    fn mono_precedes_heap(&self, mono: u32) -> bool {
        mono != NONE_POS
            && self.out_of_order.first().is_none_or(|&head| {
                let candidate = HeapEntry {
                    lru_seq: self.slots[mono as usize].lru_seq,
                    slot: mono,
                };
                Self::heap_less(candidate, head, &self.slots)
            })
    }

    #[inline]
    fn unpinned_pop_min(&mut self) -> u32 {
        if self.mono_precedes_heap(self.mono_head) {
            self.pop_mono_head()
        } else {
            self.heap_pop_min()
        }
    }

    #[inline]
    fn alloc_slot(&mut self, digest: BlockDigest, lease: Option<PageLease>, lru_seq: u64) -> u32 {
        if self.free_head != NONE_POS {
            let idx = self.free_head;
            self.free_head = self.slots[idx as usize].next_free;
            self.slots[idx as usize] = PeerSlot {
                digest,
                lease,
                readers: 0,
                lru_seq,
                loc: UnpinnedLoc::None,
                mono_prev: NONE_POS,
                mono_next: NONE_POS,
                heap_pos: NONE_POS,
                next_free: NONE_POS,
                live: true,
            };
            idx
        } else {
            let idx = u32::try_from(self.slots.len()).expect("peer block cache slot overflow");
            assert!(idx != NONE_POS, "peer block cache slot sentinel overflow");
            self.slots.push(PeerSlot {
                digest,
                lease,
                readers: 0,
                lru_seq,
                loc: UnpinnedLoc::None,
                mono_prev: NONE_POS,
                mono_next: NONE_POS,
                heap_pos: NONE_POS,
                next_free: NONE_POS,
                live: true,
            });
            idx
        }
    }

    #[inline]
    fn free_slot(&mut self, idx: u32) -> BlockDigest {
        let slot = &mut self.slots[idx as usize];
        let digest = slot.digest;
        let lease = slot.lease.take();
        slot.readers = 0;
        slot.loc = UnpinnedLoc::None;
        slot.mono_prev = NONE_POS;
        slot.mono_next = NONE_POS;
        slot.heap_pos = NONE_POS;
        slot.live = false;
        slot.next_free = self.free_head;
        self.free_head = idx;
        drop(lease);
        digest
    }

    /// Shared lock-free handle exposing resident and reclaimable page counts to
    /// `/metrics` snapshots.
    #[must_use]
    pub(crate) fn metrics_handle(&self) -> Arc<PeerBlockCacheMetrics> {
        Arc::clone(&self.metrics)
    }

    fn bump_lru(&mut self) -> u64 {
        self.next_lru = self.next_lru.saturating_add(1);
        self.next_lru
    }

    fn record_delta(&mut self, epoch: u64, digest: BlockDigest, added: bool) {
        if epoch == u64::MAX {
            self.delta_log.clear();
            self.delta_floor_epoch = u64::MAX;
            return;
        }
        self.delta_log.push((epoch, digest, added));
        if self.delta_log.len() > MAX_PEER_DELTA_LOG {
            let half = self.delta_log.len() / 2;
            let dropped_epoch = self.delta_log[half - 1].0;
            let cut = self
                .delta_log
                .partition_point(|&(ep, _, _)| ep <= dropped_epoch);
            self.delta_log.drain(..cut);
            self.delta_floor_epoch = dropped_epoch;
        }
    }

    /// Unique instance identifier preventing ABA epoch reuse when a caller
    /// switches between distinct [`DualModePeerBlockCache`] instances.
    #[must_use]
    pub(crate) fn cache_id(&self) -> u64 {
        self.cache_id
    }

    /// Return every chronological `(epoch, digest, added)` mutation strictly
    /// after `since_epoch`, or `None` if the bounded delta log no longer covers
    /// `since_epoch` (caller falls back to a full merge).
    #[must_use]
    pub(crate) fn deltas_since(&self, since_epoch: u64) -> Option<&[(u64, BlockDigest, bool)]> {
        if since_epoch == self.epoch {
            return Some(&[]);
        }
        if self.epoch == u64::MAX
            || since_epoch > self.epoch
            || since_epoch < self.delta_floor_epoch
        {
            return None;
        }
        let start = self
            .delta_log
            .partition_point(|&(ep, _, _)| ep <= since_epoch);
        Some(&self.delta_log[start..])
    }

    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.index.len()
    }

    #[must_use]
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Iterate over all currently resident block digests.
    pub(crate) fn digests(&self) -> impl Iterator<Item = BlockDigest> + '_ {
        self.index.keys().copied()
    }

    /// Iterate over all currently resident physical KV page IDs (e.g. for
    /// snapshot-alias conflict protection).
    pub(crate) fn all_page_ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.index.values().map(|r| r.phys_page_id)
    }

    /// Insert an immutable completed whole KV block harvested from a follower
    /// `LiveMirror`. Duplicate digests refresh LRU recency and immediately drop
    /// the redundant `PageLease` back into `kv_pool`.
    pub(crate) fn insert(
        &mut self,
        digest: BlockDigest,
        phys_page_id: u32,
        lease: Option<PageLease>,
    ) {
        let lru = self.bump_lru();
        if let Some(&slot_ref) = self.index.get(&digest) {
            let slot_idx = slot_ref.slot;
            let (old_lru, reclaimable) = {
                let existing = &mut self.slots[slot_idx as usize];
                let old = existing.lru_seq;
                existing.lru_seq = lru;
                (old, existing.readers == 0 && existing.lease.is_some())
            };
            if old_lru != lru && reclaimable {
                self.unpinned_refresh_lru(slot_idx, lru);
            }
            drop(lease);
            return;
        }
        let has_lease = lease.is_some();
        let slot_idx = self.alloc_slot(digest, lease, lru);
        if has_lease {
            self.unpinned_insert(slot_idx, lru);
        }
        self.index.insert(
            digest,
            SlotRef {
                slot: slot_idx,
                phys_page_id,
            },
        );
        self.epoch = self.epoch.saturating_add(1);
        let ep = self.epoch;
        self.record_delta(ep, digest, true);
        self.sync_metrics();
    }

    /// Pin a resident peer block against eviction while a `LiveMirror` or
    /// Phase-1 transfer binds its physical page ID.
    pub(crate) fn pin(&mut self, digest: BlockDigest) -> Option<u32> {
        let lru = self.bump_lru();
        let slot_ref = *self.index.get(&digest)?;
        let slot_idx = slot_ref.slot;
        let remove_reclaimable = {
            let entry = &mut self.slots[slot_idx as usize];
            let was_reclaimable = entry.readers == 0 && entry.lease.is_some();
            entry.readers = entry.readers.saturating_add(1);
            entry.lru_seq = lru;
            was_reclaimable
        };
        if remove_reclaimable {
            self.unpinned_remove(slot_idx);
            self.sync_metrics();
        }
        Some(slot_ref.phys_page_id)
    }

    /// Release one reader pin acquired by [`Self::pin`].
    pub(crate) fn unpin(&mut self, digest: BlockDigest) {
        let Some(&slot_ref) = self.index.get(&digest) else {
            return;
        };
        let slot_idx = slot_ref.slot;
        let push_lru = {
            let entry = &mut self.slots[slot_idx as usize];
            if entry.readers == 0 {
                return;
            }
            entry.readers -= 1;
            if entry.readers == 0 && entry.lease.is_some() {
                Some(entry.lru_seq)
            } else {
                None
            }
        };
        if let Some(lru_seq) = push_lru {
            self.unpinned_insert(slot_idx, lru_seq);
            self.sync_metrics();
        }
    }

    /// Non-pinning O(1) lookup of a resident physical page ID (used e.g. when
    /// `owner_rank` D2D-copies a local block into its own owned lane lease).
    #[must_use]
    pub(crate) fn lookup_page(&self, digest: BlockDigest) -> Option<u32> {
        self.index.get(&digest).map(|r| r.phys_page_id)
    }

    /// Remove `digest` when no active reader pins it (used to roll back blocks
    /// eagerly seeded during a `NarrowJoin` wave that fails before commit).
    pub(crate) fn remove_if_unpinned(&mut self, digest: BlockDigest) -> bool {
        let Some(&slot_ref) = self.index.get(&digest) else {
            return false;
        };
        let slot_idx = slot_ref.slot;
        if self.slots[slot_idx as usize].readers > 0 {
            return false;
        }
        let removed = self.index.remove(&digest);
        debug_assert!(removed.is_some(), "checked present");
        self.unpinned_remove(slot_idx);
        self.free_slot(slot_idx);
        self.epoch = self.epoch.saturating_add(1);
        let ep = self.epoch;
        self.record_delta(ep, digest, false);
        self.sync_metrics();
        true
    }

    /// Number of unpinned `PageLease`-backed pages that can be reclaimed
    /// immediately back into `kv_pool` on demand, maintained in O(1).
    #[must_use]
    pub(crate) fn reclaimable_pages(&self) -> usize {
        self.mono_len + self.out_of_order.len()
    }

    /// Count unpinned `PageLease`-backed pages strictly below `vram_limit`
    /// (for Two-Tier VMM pools where BAR1 P2P requires physical VRAM).
    ///
    /// Maintained incrementally in O(1) across steady-state inserts, pins,
    /// unpins, and evictions for the active `vram_limit`.
    #[must_use]
    pub(crate) fn reclaimable_vram_pages(&self, vram_limit: u64) -> usize {
        if self.reclaimable_pages() == 0 {
            self.unpinned_vram_memo.set(Some((vram_limit, 0)));
            return 0;
        }
        if let Some((cached_limit, cached_count)) = self.unpinned_vram_memo.get() {
            if cached_limit == vram_limit {
                return cached_count;
            }
        }
        let mut count = 0usize;
        for slot in &self.slots {
            if slot.live && slot.readers == 0 {
                count = count.saturating_add(Self::slot_vram_pages(slot, vram_limit));
            }
        }
        self.unpinned_vram_memo.set(Some((vram_limit, count)));
        count
    }

    /// Evict up to `want_pages` least-recently-used unpinned `PageLease`-backed
    /// blocks, returning their physical pages immediately to `kv_pool`.
    /// Never evicts any block with `readers > 0`.
    pub(crate) fn evict_unpinned(&mut self, want_pages: usize) -> usize {
        let avail = self.reclaimable_pages();
        if want_pages == 0 || avail == 0 {
            return 0;
        }
        let take = want_pages.min(avail);
        self.epoch = self.epoch.saturating_add(1);
        let ep = self.epoch;
        let overflow = take > MAX_PEER_DELTA_LOG || ep == u64::MAX;
        if overflow {
            self.delta_log.clear();
            self.delta_floor_epoch = ep;
        }
        for _ in 0..take {
            let victim_slot = self.unpinned_pop_min();
            let digest = self.free_slot(victim_slot);
            let removed = self.index.remove(&digest);
            assert!(
                removed.is_some(),
                "unpinned digest missing from index on evict_unpinned"
            );
            if !overflow {
                self.record_delta(ep, digest, false);
            }
        }
        self.sync_metrics();
        take
    }

    /// Evict up to `want_pages` least-recently-used unpinned `PageLease`-backed
    /// physical VRAM blocks (`pid < vram_limit`), returning their VRAM pages
    /// immediately to `kv_pool` while leaving all Host-NUMA VMM blocks
    /// (`pid >= vram_limit`) and all pinned blocks (`readers > 0`) untouched.
    ///
    /// Returns the number of physical VRAM pages reclaimed. Walks the merged
    /// `(lru_seq, digest)` order without unlinking skipped monotonic entries.
    pub(crate) fn evict_unpinned_vram(&mut self, want_pages: usize, vram_limit: u64) -> usize {
        if want_pages == 0 || self.reclaimable_pages() == 0 {
            return 0;
        }
        if let Some((cached_limit, cached_count)) = self.unpinned_vram_memo.get() {
            if cached_count == 0 && vram_limit <= cached_limit {
                return 0;
            }
        }
        let freed =
            self.evict_unpinned_tier(want_pages, |slot| Self::slot_vram_pages(slot, vram_limit));
        if freed < want_pages {
            self.unpinned_vram_memo.set(Some((vram_limit, 0)));
        }
        freed
    }

    /// Count unpinned `PageLease`-backed pages at or above `vram_limit`
    /// (`HostVmm` tier). Maintained incrementally in O(1) across inserts, pins,
    /// unpins, and evictions for the active `vram_limit`.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn reclaimable_host_vmm_pages(&self, vram_limit: u64) -> usize {
        if self.reclaimable_pages() == 0 {
            self.unpinned_host_vmm_memo.set(Some((vram_limit, 0)));
            return 0;
        }
        if let Some((cached_limit, cached_count)) = self.unpinned_host_vmm_memo.get() {
            if cached_limit == vram_limit {
                return cached_count;
            }
        }
        let mut count = 0usize;
        for slot in &self.slots {
            if slot.live && slot.readers == 0 {
                count = count.saturating_add(Self::slot_host_vmm_pages(slot, vram_limit));
            }
        }
        self.unpinned_host_vmm_memo.set(Some((vram_limit, count)));
        count
    }

    /// Evict up to `want_pages` least-recently-used unpinned `PageLease`-backed
    /// Host-NUMA VMM blocks (`pid >= vram_limit`), returning their Host-VMM
    /// pages immediately to `kv_pool` while leaving all GDDR7 VRAM blocks
    /// (`pid < vram_limit`) and all pinned blocks (`readers > 0`) untouched.
    ///
    /// Uses an O(1) negative memo mirroring [`Self::evict_unpinned_vram`] so
    /// repeated calls when only pure-VRAM peer blocks exist return immediately
    /// without popping and reinserting every reclaimable slot.
    pub(crate) fn evict_unpinned_host_vmm(&mut self, want_pages: usize, vram_limit: u64) -> usize {
        if want_pages == 0 || self.reclaimable_pages() == 0 {
            return 0;
        }
        if let Some((cached_limit, cached_count)) = self.unpinned_host_vmm_memo.get() {
            if cached_count == 0 && vram_limit >= cached_limit {
                return 0;
            }
        }
        let freed = self.evict_unpinned_tier(want_pages, |slot| {
            Self::slot_host_vmm_pages(slot, vram_limit)
        });
        if freed < want_pages {
            self.unpinned_host_vmm_memo.set(Some((vram_limit, 0)));
        }
        freed
    }

    /// Merge a read cursor over the monotonic list with the heap. Popping
    /// opposite-tier list entries would turn an old skipped prefix into heap
    /// entries on reinsertion. Only skipped heap roots need temporary storage.
    fn evict_unpinned_tier(
        &mut self,
        want_pages: usize,
        tier_pages: impl Fn(&PeerSlot) -> usize,
    ) -> usize {
        let mut mono = self.mono_head;
        let mut skipped = Vec::new();
        let mut freed = 0usize;
        while freed < want_pages && (mono != NONE_POS || !self.out_of_order.is_empty()) {
            let (slot, pages) = if self.mono_precedes_heap(mono) {
                let slot = mono;
                let entry = &self.slots[slot as usize];
                mono = entry.mono_next;
                let pages = tier_pages(entry);
                if pages == 0 {
                    continue;
                }
                self.unlink_mono(slot);
                (slot, pages)
            } else {
                let slot = self.heap_pop_min();
                let pages = tier_pages(&self.slots[slot as usize]);
                if pages == 0 {
                    skipped.push(slot);
                    continue;
                }
                (slot, pages)
            };
            if freed == 0 {
                self.epoch = self.epoch.saturating_add(1);
            }
            freed = freed.saturating_add(pages);
            let digest = self.free_slot(slot);
            let removed = self.index.remove(&digest);
            assert!(removed.is_some(), "unpinned tier victim missing from index");
            // record_delta discards entire epochs on overflow. Do not start
            // recording a partial suffix once this batch has fallen out.
            if self.delta_floor_epoch != self.epoch {
                self.record_delta(self.epoch, digest, false);
            }
        }
        for slot in skipped {
            self.heap_push(slot, self.slots[slot as usize].lru_seq);
        }
        if freed != 0 {
            self.sync_metrics();
        }
        freed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ember_core::{KvHygiene, PagePool};

    fn digest(seed: u8) -> BlockDigest {
        let mut out = [0u8; 16];
        out[0] = seed;
        out[15] = seed.wrapping_mul(31).wrapping_add(7);
        out
    }

    #[test]
    fn peer_block_cache_dedups_pins_protects_and_evicts_lru_into_pool() {
        let pool = PagePool::with_hygiene(8, KvHygiene::Strict); // 7 usable pages (1..8)
        assert_eq!(pool.free_pages(), 7);

        let mut cache = DualModePeerBlockCache::default();
        let metrics = cache.metrics_handle();
        assert_eq!(metrics.snapshot(), (0, 0));
        assert!(cache.is_empty());
        assert_eq!(cache.epoch(), 0);
        assert_eq!(cache.reclaimable_pages(), 0);

        // Insert 3 distinct whole blocks.
        let l1 = pool.lease(1).unwrap();
        let p1 = l1.pages()[0] as u32;
        let l2 = pool.lease(1).unwrap();
        let p2 = l2.pages()[0] as u32;
        let l3 = pool.lease(1).unwrap();
        let p3 = l3.pages()[0] as u32;
        assert_eq!(pool.free_pages(), 4);

        cache.insert(digest(1), p1, Some(l1));
        cache.insert(digest(2), p2, Some(l2));
        cache.insert(digest(3), p3, Some(l3));
        let ep3 = cache.epoch();
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.reclaimable_pages(), 3);
        assert_eq!(metrics.snapshot(), (3, 3));

        // Duplicate insert of digest(1) refreshes LRU and immediately returns redundant lease!
        let dup = pool.lease(1).unwrap();
        let dup_pid = dup.pages()[0] as u32;
        assert_eq!(pool.free_pages(), 3);
        cache.insert(digest(1), dup_pid, Some(dup));
        assert_eq!(
            pool.free_pages(),
            4,
            "duplicate lease must drop immediately"
        );
        assert_eq!(cache.epoch(), ep3, "duplicate insert must not bump epoch");
        assert_eq!(cache.lookup_page(digest(1)), Some(p1));

        // Pin digest(2) twice: protected from eviction until both pins release.
        assert_eq!(cache.pin(digest(2)), Some(p2));
        assert_eq!(cache.pin(digest(2)), Some(p2));
        assert_eq!(cache.reclaimable_pages(), 2);
        assert_eq!(metrics.snapshot(), (3, 2));

        // LRU order among unpinned is digest(3) (older) then digest(1) (refreshed by dup).
        assert_eq!(cache.evict_unpinned(1), 1);
        assert_eq!(pool.free_pages(), 5);
        assert_eq!(cache.lookup_page(digest(3)), None);
        assert_eq!(cache.lookup_page(digest(1)), Some(p1));
        assert_eq!(cache.lookup_page(digest(2)), Some(p2));
        assert!(cache.epoch() > ep3);

        // Asking to evict 5 evicts only unpinned digest(1), never pinned digest(2).
        assert_eq!(cache.evict_unpinned(5), 1);
        assert_eq!(pool.free_pages(), 6);
        assert_eq!(cache.lookup_page(digest(1)), None);
        assert_eq!(cache.lookup_page(digest(2)), Some(p2));
        assert_eq!(cache.reclaimable_pages(), 0);
        assert_eq!(metrics.snapshot(), (1, 0));

        // Unpin once: still 1 reader left, still protected.
        cache.unpin(digest(2));
        assert_eq!(cache.evict_unpinned(1), 0);
        assert_eq!(cache.lookup_page(digest(2)), Some(p2));

        // Second unpin makes digest(2) reclaimable.
        cache.unpin(digest(2));
        assert_eq!(cache.reclaimable_pages(), 1);
        assert_eq!(metrics.snapshot(), (1, 1));
        assert_eq!(cache.evict_unpinned(1), 1);
        assert_eq!(pool.free_pages(), 7);
        assert!(cache.is_empty());
        assert_eq!(metrics.snapshot(), (0, 0));
    }

    #[test]
    fn evict_unpinned_vram_preserves_older_host_vmm_and_pinned_vram_blocks() {
        let pool = PagePool::with_tiers(
            8,
            16,
            KvHygiene::Off,
            ember_core::PageAllocPolicy::default(),
        );
        let vram_limit = pool.tier_stats().vram_capacity as u64;
        assert_eq!(vram_limit, 8);

        let mut cache = DualModePeerBlockCache::default();
        // Insert 3 OLDER Host-VMM blocks first (lower lru_seq).
        for k in 1..=3u8 {
            let l = pool
                .lease_in_tier(ember_core::PageTier::HostVmm, 1)
                .unwrap();
            let pid = l.pages()[0] as u32;
            assert!(u64::from(pid) >= vram_limit);
            cache.insert(digest(k), pid, Some(l));
        }
        // Insert 4 NEWER VRAM blocks: d10 (oldest VRAM), d11 (pinned), d12 (out_of_order), d13 (newest).
        let mut vram_pids = Vec::new();
        for k in 10..=13u8 {
            let l = pool.lease_in_tier(ember_core::PageTier::Vram, 1).unwrap();
            let pid = l.pages()[0] as u32;
            assert!(u64::from(pid) < vram_limit);
            vram_pids.push(pid);
            cache.insert(digest(k), pid, Some(l));
        }
        // Pin d11 (remains pinned), pin d12 then insert d14 (Host-VMM) then unpin d12
        // so d12 lands in the `out_of_order` heap while d10/d13 stay in `mono`.
        assert_eq!(cache.pin(digest(11)), Some(vram_pids[1]));
        assert_eq!(cache.pin(digest(12)), Some(vram_pids[2]));
        let host_tail = pool
            .lease_in_tier(ember_core::PageTier::HostVmm, 1)
            .unwrap();
        let host_tail_pid = host_tail.pages()[0] as u32;
        cache.insert(digest(4), host_tail_pid, Some(host_tail));
        cache.unpin(digest(12));

        let host_in_use_before = pool.tier_stats().host_vmm_in_use;
        assert_eq!(host_in_use_before, 4);
        assert_eq!(cache.reclaimable_pages(), 7);
        assert_eq!(cache.reclaimable_vram_pages(vram_limit), 3);

        // Request 2 VRAM pages: must evict d10 (oldest VRAM, mono) and d13 (next oldest
        // unpinned VRAM, mono — d12 had its lru_seq refreshed when pinned), while keeping
        // ALL 4 Host-VMM blocks and pinned d11 completely untouched.
        let ep_before = cache.epoch();
        let freed = cache.evict_unpinned_vram(2, vram_limit);
        assert_eq!(freed, 2);
        assert_eq!(pool.tier_stats().host_vmm_in_use, host_in_use_before);
        assert_eq!(pool.tier_stats().vram_in_use, 2); // d11 (pinned) + d12 (remaining unpinned)
        assert_eq!(cache.lookup_page(digest(10)), None);
        assert_eq!(cache.lookup_page(digest(13)), None);
        assert_eq!(cache.lookup_page(digest(11)), Some(vram_pids[1]));
        assert_eq!(cache.lookup_page(digest(12)), Some(vram_pids[2]));
        for k in 1..=4u8 {
            assert!(
                cache.lookup_page(digest(k)).is_some(),
                "Host-VMM block {k} must never be evicted by evict_unpinned_vram"
            );
        }
        let deltas = cache.deltas_since(ep_before).expect("deltas retained");
        assert_eq!(deltas.len(), 2);
        assert!(deltas.iter().all(|&(_, _, added)| !added));

        // Request 5 more VRAM pages: only d12 (in `out_of_order` heap) is reclaimable.
        assert_eq!(cache.evict_unpinned_vram(5, vram_limit), 1);
        assert_eq!(pool.tier_stats().host_vmm_in_use, host_in_use_before);
        assert_eq!(pool.tier_stats().vram_in_use, 1); // only pinned d11
        assert_eq!(cache.lookup_page(digest(12)), None);
        assert_eq!(cache.reclaimable_vram_pages(vram_limit), 0);
        assert_eq!(cache.reclaimable_pages(), 4); // the 4 Host-VMM blocks

        // Subsequent call with 0 unpinned VRAM blocks is a strict no-op (no epoch bump)
        // and hits the O(1) zero-VRAM memo fast path.
        let ep_empty = cache.epoch();
        assert_eq!(cache.evict_unpinned_vram(4, vram_limit), 0);
        assert_eq!(cache.epoch(), ep_empty);
        assert_eq!(pool.tier_stats().host_vmm_in_use, host_in_use_before);

        // Unpinning previously-pinned VRAM block d11 immediately updates the O(1)
        // memo so both `reclaimable_vram_pages` and `evict_unpinned_vram` see it!
        cache.unpin(digest(11));
        assert_eq!(cache.reclaimable_vram_pages(vram_limit), 1);
        assert_eq!(cache.evict_unpinned_vram(2, vram_limit), 1);
        assert_eq!(cache.lookup_page(digest(11)), None);
        assert_eq!(cache.reclaimable_vram_pages(vram_limit), 0);
        assert_eq!(pool.tier_stats().vram_in_use, 0);
        assert_eq!(pool.tier_stats().host_vmm_in_use, host_in_use_before);
    }

    #[test]
    fn oversized_tier_eviction_never_exposes_a_partial_delta_batch() {
        let n = MAX_PEER_DELTA_LOG + 2;
        let pool = PagePool::new(n);
        let mut cache = DualModePeerBlockCache::default();
        for i in 0..n {
            let lease = pool.lease(1).unwrap();
            cache.insert(digest_u64(i as u64), lease.pages()[0] as u32, Some(lease));
        }
        let before = cache.epoch();
        assert_eq!(cache.evict_unpinned_vram(n, u64::MAX), n);
        assert_eq!(cache.epoch(), before + 1);
        assert!(cache.deltas_since(before).is_none());
        assert_eq!(pool.free_pages(), n);
        cache.insert(digest(42), 1, None);
        assert_eq!(
            cache.deltas_since(before + 1).unwrap(),
            &[(before + 2, digest(42), true)]
        );
    }

    #[test]
    fn tier_eviction_leaves_skipped_prefix_linked_and_merges_heap_in_lru_order() {
        use ember_core::PageTier::{HostVmm, Vram};
        for (wanted, other) in [(Vram, HostVmm), (HostVmm, Vram)] {
            let pool = PagePool::with_tiers(128, 128, KvHygiene::Off, Default::default());
            let mut cache = DualModePeerBlockCache::default();
            for k in 0..68 {
                let tier = if k < 64 || k == 65 { other } else { wanted };
                let lease = pool.lease_in_tier(tier, 1).unwrap();
                cache.insert(digest(k), lease.pages()[0] as u32, Some(lease));
                if k == 64 || k == 65 {
                    cache.pin(digest(k)).unwrap();
                }
            }
            cache.unpin(digest(65));
            cache.unpin(digest(64));
            let before = cache.epoch();
            let freed = if wanted == Vram {
                cache.evict_unpinned_vram(2, 128)
            } else {
                cache.evict_unpinned_host_vmm(2, 128)
            };
            assert_eq!(freed, 2);
            assert_eq!(
                cache.deltas_since(before).unwrap(),
                &[
                    (before + 1, digest(64), false),
                    (before + 1, digest(66), false),
                ]
            );
            assert_eq!(cache.mono_len, 65);
            assert_eq!(cache.out_of_order.len(), 1);
            assert_eq!(cache.evict_unpinned(65), 65);
            assert_eq!(cache.digests().collect::<Vec<_>>(), [digest(67)]);
        }
    }

    #[test]
    fn evict_unpinned_vram_and_reclaimable_vram_memo_match_scan_oracle() {
        let pool = PagePool::with_tiers(
            48,
            48,
            KvHygiene::Off,
            ember_core::PageAllocPolicy::default(),
        );
        let vram_limit = pool.tier_stats().vram_capacity as u64;
        let mut cache = DualModePeerBlockCache::default();
        let mut rng = 0x5EED_CAFE_BABE_1234u64;
        let mut next_id = 1u64;
        let mut keys: Vec<BlockDigest> = Vec::new();
        let mut pin_counts: HashMap<BlockDigest, usize> = HashMap::new();

        let linear_vram_count = |c: &DualModePeerBlockCache, lim: u64| -> usize {
            c.slots
                .iter()
                .filter(|s| s.live && s.readers == 0)
                .map(|s| DualModePeerBlockCache::slot_vram_pages(s, lim))
                .sum()
        };

        for step in 0..400usize {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let op = (rng >> 33) % 7;
            match op {
                0 | 1 => {
                    // Insert VRAM or Host-VMM block (or refresh an existing digest).
                    let tier = if (rng & 1) == 0 {
                        ember_core::PageTier::Vram
                    } else {
                        ember_core::PageTier::HostVmm
                    };
                    if let Ok(lease) = pool.lease_in_tier(tier, 1) {
                        let pid = lease.pages()[0] as u32;
                        let d = if !keys.is_empty() && (rng >> 8).is_multiple_of(5) {
                            keys[((rng >> 16) as usize) % keys.len()]
                        } else {
                            let d = digest_u64(next_id);
                            next_id += 1;
                            keys.push(d);
                            d
                        };
                        cache.insert(d, pid, Some(lease));
                    }
                }
                2 => {
                    // Pin a resident key.
                    if !keys.is_empty() {
                        let d = keys[((rng >> 16) as usize) % keys.len()];
                        if cache.pin(d).is_some() {
                            *pin_counts.entry(d).or_insert(0) += 1;
                        }
                    }
                }
                3 => {
                    // Unpin a pinned key.
                    if let Some((&d, cnt)) = pin_counts.iter_mut().find(|(_, c)| **c > 0) {
                        cache.unpin(d);
                        *cnt -= 1;
                    }
                }
                4 => {
                    // Verify `evict_unpinned_vram` selects the EXACT same (lru_seq, digest)
                    // victims as a full linear scan + sort oracle.
                    let want = (((rng >> 20) as usize) % 4) + 1;
                    let mut oracle: Vec<(u64, BlockDigest, usize)> = cache
                        .slots
                        .iter()
                        .filter(|s| s.live && s.readers == 0)
                        .filter_map(|s| {
                            let vp = DualModePeerBlockCache::slot_vram_pages(s, vram_limit);
                            (vp > 0).then_some((s.lru_seq, s.digest, vp))
                        })
                        .collect();
                    oracle.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                    let mut expected_victims = Vec::new();
                    let mut expected_freed = 0usize;
                    for &(_, d, vp) in &oracle {
                        if expected_freed >= want {
                            break;
                        }
                        expected_freed += vp;
                        expected_victims.push(d);
                    }
                    let got_freed = cache.evict_unpinned_vram(want, vram_limit);
                    assert_eq!(got_freed, expected_freed, "step {step} freed mismatch");
                    for d in expected_victims {
                        assert_eq!(
                            cache.lookup_page(d),
                            None,
                            "step {step} expected victim must be evicted"
                        );
                    }
                }
                5 => {
                    let want = (((rng >> 20) as usize) % 2) + 1;
                    let _ = cache.evict_unpinned(want);
                }
                _ => {
                    // Exercise remove_if_unpinned + alternate vram_limit query.
                    if !keys.is_empty() {
                        let d = keys[((rng >> 16) as usize) % keys.len()];
                        let _ = cache.remove_if_unpinned(d);
                    }
                    let half = vram_limit / 2;
                    assert_eq!(
                        cache.reclaimable_vram_pages(half),
                        linear_vram_count(&cache, half),
                        "step {step} half-limit memo mismatch"
                    );
                }
            }
            assert_eq!(
                cache.reclaimable_vram_pages(vram_limit),
                linear_vram_count(&cache, vram_limit),
                "step {step} reclaimable_vram_pages memo diverged from linear scan"
            );
        }
    }

    #[test]
    fn evict_unpinned_host_vmm_and_memo_match_scan_oracle() {
        let pool = PagePool::with_tiers(
            48,
            48,
            KvHygiene::Off,
            ember_core::PageAllocPolicy::default(),
        );
        let vram_limit = pool.tier_stats().vram_capacity as u64;
        let mut cache = DualModePeerBlockCache::default();
        let mut rng = 0xCAFE_BABE_1234_5678u64;
        let mut next_id = 1u64;
        let mut keys: Vec<BlockDigest> = Vec::new();
        let mut pin_counts: HashMap<BlockDigest, usize> = HashMap::new();

        let linear_host_vmm_count = |c: &DualModePeerBlockCache, lim: u64| -> usize {
            c.slots
                .iter()
                .filter(|s| s.live && s.readers == 0)
                .map(|s| DualModePeerBlockCache::slot_host_vmm_pages(s, lim))
                .sum()
        };

        // First verify the O(1) negative memo short-circuit directly: with only
        // pure-VRAM peer blocks present, the first miss primes `(vram_limit, 0)`
        // and the second call returns 0 without moving any slot out of `mono`
        // into `out_of_order`!
        for k in 1..=4u64 {
            let l = pool.lease_in_tier(ember_core::PageTier::Vram, 1).unwrap();
            let pid = l.pages()[0] as u32;
            let d = digest_u64(k);
            next_id = k + 1;
            keys.push(d);
            cache.insert(d, pid, Some(l));
        }
        assert_eq!(cache.evict_unpinned_host_vmm(2, vram_limit), 0);
        assert_eq!(cache.unpinned_host_vmm_memo.get(), Some((vram_limit, 0)));
        // Insert 2 more VRAM blocks (kept in `mono`), then call again: O(1)
        // memo short-circuit must leave `mono_len` intact!
        let mono_before = cache.mono_len;
        let l5 = pool.lease_in_tier(ember_core::PageTier::Vram, 1).unwrap();
        let d5 = digest_u64(next_id);
        next_id += 1;
        keys.push(d5);
        cache.insert(d5, l5.pages()[0] as u32, Some(l5));
        assert_eq!(cache.mono_len, mono_before + 1);
        assert_eq!(cache.evict_unpinned_host_vmm(2, vram_limit), 0);
        assert_eq!(
            cache.mono_len,
            mono_before + 1,
            "O(1) negative memo must short-circuit without popping/reinserting pure-VRAM blocks"
        );
        // A higher `vram_limit` also hits the negative memo (`vram_limit >= cached_limit`).
        assert_eq!(cache.evict_unpinned_host_vmm(2, vram_limit + 16), 0);
        assert_eq!(cache.mono_len, mono_before + 1);

        for step in 0..400usize {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let op = (rng >> 33) % 7;
            match op {
                0 | 1 => {
                    let tier = if (rng & 1) == 0 {
                        ember_core::PageTier::Vram
                    } else {
                        ember_core::PageTier::HostVmm
                    };
                    if let Ok(lease) = pool.lease_in_tier(tier, 1) {
                        let pid = lease.pages()[0] as u32;
                        let d = if !keys.is_empty() && (rng >> 8).is_multiple_of(5) {
                            keys[((rng >> 16) as usize) % keys.len()]
                        } else {
                            let d = digest_u64(next_id);
                            next_id += 1;
                            keys.push(d);
                            d
                        };
                        cache.insert(d, pid, Some(lease));
                    }
                }
                2 => {
                    if !keys.is_empty() {
                        let d = keys[((rng >> 16) as usize) % keys.len()];
                        if cache.pin(d).is_some() {
                            *pin_counts.entry(d).or_insert(0) += 1;
                        }
                    }
                }
                3 => {
                    if let Some((&d, cnt)) = pin_counts.iter_mut().find(|(_, c)| **c > 0) {
                        cache.unpin(d);
                        *cnt -= 1;
                    }
                }
                4 => {
                    let want = (((rng >> 20) as usize) % 4) + 1;
                    let mut oracle: Vec<(u64, BlockDigest, usize)> = cache
                        .slots
                        .iter()
                        .filter(|s| s.live && s.readers == 0)
                        .filter_map(|s| {
                            let hp = DualModePeerBlockCache::slot_host_vmm_pages(s, vram_limit);
                            (hp > 0).then_some((s.lru_seq, s.digest, hp))
                        })
                        .collect();
                    oracle.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                    let mut expected_victims = Vec::new();
                    let mut expected_freed = 0usize;
                    for &(_, d, hp) in &oracle {
                        if expected_freed >= want {
                            break;
                        }
                        expected_freed += hp;
                        expected_victims.push(d);
                    }
                    let got_freed = cache.evict_unpinned_host_vmm(want, vram_limit);
                    assert_eq!(
                        got_freed, expected_freed,
                        "step {step} HostVmm freed mismatch"
                    );
                    for d in expected_victims {
                        assert_eq!(
                            cache.lookup_page(d),
                            None,
                            "step {step} expected HostVmm victim must be evicted"
                        );
                    }
                }
                5 => {
                    let want = (((rng >> 20) as usize) % 2) + 1;
                    let _ = cache.evict_unpinned_vram(want, vram_limit);
                }
                _ => {
                    if !keys.is_empty() {
                        let d = keys[((rng >> 16) as usize) % keys.len()];
                        let _ = cache.remove_if_unpinned(d);
                    }
                    let higher = vram_limit + 16;
                    assert_eq!(
                        cache.reclaimable_host_vmm_pages(higher),
                        linear_host_vmm_count(&cache, higher),
                        "step {step} higher-limit HostVmm memo mismatch"
                    );
                }
            }
            assert_eq!(
                cache.reclaimable_host_vmm_pages(vram_limit),
                linear_host_vmm_count(&cache, vram_limit),
                "step {step} reclaimable_host_vmm_pages memo diverged from linear scan"
            );
        }
    }

    fn digest_u64(id: u64) -> BlockDigest {
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&id.to_le_bytes());
        out[8..].copy_from_slice(&(id.wrapping_mul(0x9E37_79B9_7F4A_7C15)).to_le_bytes());
        out
    }

    #[test]
    fn reclaimable_counter_evict_selection_and_delta_log_match_oracle() {
        use std::collections::BTreeSet;

        let pool = PagePool::with_hygiene(512, KvHygiene::Strict);
        let mut cache = DualModePeerBlockCache::default();
        let other = DualModePeerBlockCache::default();
        assert_ne!(cache.cache_id(), other.cache_id());

        let mut mirror_set: BTreeSet<BlockDigest> = BTreeSet::new();
        let mut synced_ep = cache.epoch();
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut next_rand = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        for step in 0..400u64 {
            let op = next_rand() % 6;
            let key_id = next_rand() % 90;
            let d = digest_u64(key_id);
            match op {
                0 | 1 => {
                    let lease = if step % 5 == 0 {
                        None
                    } else {
                        pool.lease(1).ok()
                    };
                    let pid = lease
                        .as_ref()
                        .map_or(key_id as u32, |l| l.pages()[0] as u32);
                    cache.insert(d, pid, lease);
                }
                2 => {
                    let _ = cache.pin(d);
                }
                3 => {
                    // Including unpin on unpinned/absent keys must never inflate `reclaimable`.
                    cache.unpin(d);
                }
                4 => {
                    let _ = cache.evict_unpinned(1);
                }
                _ => {
                    let want = ((next_rand() % 5) + 2) as usize;
                    let _ = cache.evict_unpinned(want);
                }
            }
            let oracle_reclaim = cache
                .slots
                .iter()
                .filter(|e| e.live && e.readers == 0 && e.lease.is_some())
                .count();
            assert_eq!(
                cache.reclaimable_pages(),
                oracle_reclaim,
                "step {step} reclaimable counter drifted"
            );

            if step % 3 == 0 {
                let deltas = cache
                    .deltas_since(synced_ep)
                    .expect("bounded log covers recent epoch");
                for &(_, dd, added) in deltas {
                    if added {
                        mirror_set.insert(dd);
                    } else if cache.lookup_page(dd).is_none() {
                        mirror_set.remove(&dd);
                    }
                }
                synced_ep = cache.epoch();
                let oracle_set: BTreeSet<BlockDigest> = cache.digests().collect();
                assert_eq!(mirror_set, oracle_set, "step {step} delta replay drifted");
            }
        }

        // Overflowing `MAX_PEER_DELTA_LOG` cleanly returns `None` for trimmed epochs
        // and preserves complete exact deltas at and above `delta_floor_epoch`.
        let old_ep = cache.epoch();
        for i in 1_000..(1_000 + MAX_PEER_DELTA_LOG as u64 + 64) {
            cache.insert(digest_u64(i), i as u32, None);
        }
        assert!(cache.deltas_since(old_ep).is_none());
        let recent_ep = cache.epoch();
        let extra = digest_u64(999_999);
        cache.insert(extra, 99, None);
        let tail = cache.deltas_since(recent_ep).expect("recent epoch covered");
        assert_eq!(tail, &[(cache.epoch(), extra, true)]);
    }

    #[test]
    fn remove_if_unpinned_respects_readers_and_records_delta() {
        let mut cache = DualModePeerBlockCache::default();
        let d = digest_u64(42);
        assert!(!cache.remove_if_unpinned(d));
        cache.insert(d, 7, None);
        assert_eq!(cache.pin(d), Some(7));
        assert!(!cache.remove_if_unpinned(d));
        cache.unpin(d);
        let before = cache.epoch();
        assert!(cache.remove_if_unpinned(d));
        assert_eq!(cache.lookup_page(d), None);
        assert_eq!(
            cache.deltas_since(before),
            Some(&[(cache.epoch(), d, false)][..])
        );
    }

    /// Behavioural pre-optimization reference oracle (`HashMap` + `O(N)`
    /// eviction scan / `select_nth_unstable`), mirroring `epoch`, bounded
    /// `delta_log`, and `reclaimable` bookkeeping while intentionally omitting
    /// `unpinned_lru`, `cache_id`, and the lock-free `AtomicU64` metrics handle
    /// under test. Uses an independent `VecDeque` + linear-filter reference
    /// implementation of `record_delta` / `deltas_since` so differential tests
    /// cross-check production's `partition_point` + `Vec::drain` trimming logic
    /// rather than duplicating it.
    #[derive(Default)]
    struct LegacyPeerBlockCache {
        entries: HashMap<BlockDigest, PeerCachedBlock>,
        reclaimable: usize,
        epoch: u64,
        delta_log: std::collections::VecDeque<(u64, BlockDigest, bool)>,
        delta_floor_epoch: u64,
        next_lru: u64,
    }

    impl LegacyPeerBlockCache {
        fn bump_lru(&mut self) -> u64 {
            self.next_lru = self.next_lru.saturating_add(1);
            self.next_lru
        }

        fn record_delta(&mut self, epoch: u64, digest: BlockDigest, added: bool) {
            if epoch == u64::MAX {
                self.delta_log.clear();
                self.delta_floor_epoch = u64::MAX;
                return;
            }
            self.delta_log.push_back((epoch, digest, added));
            if self.delta_log.len() > MAX_PEER_DELTA_LOG {
                let midpoint_idx = (self.delta_log.len() / 2) - 1;
                let dropped_epoch = self.delta_log[midpoint_idx].0;
                while self
                    .delta_log
                    .front()
                    .is_some_and(|&(ep, _, _)| ep <= dropped_epoch)
                {
                    self.delta_log.pop_front();
                }
                self.delta_floor_epoch = dropped_epoch;
            }
        }

        fn deltas_since(&self, since_epoch: u64) -> Option<Vec<(u64, BlockDigest, bool)>> {
            if since_epoch == self.epoch {
                return Some(Vec::new());
            }
            if self.epoch == u64::MAX
                || since_epoch > self.epoch
                || since_epoch < self.delta_floor_epoch
            {
                return None;
            }
            Some(
                self.delta_log
                    .iter()
                    .copied()
                    .filter(|&(ep, _, _)| ep > since_epoch)
                    .collect(),
            )
        }

        fn insert(&mut self, digest: BlockDigest, phys_page_id: u32, lease: Option<PageLease>) {
            let lru = self.bump_lru();
            if let Some(existing) = self.entries.get_mut(&digest) {
                existing.lru_seq = lru;
                drop(lease);
                return;
            }
            if lease.is_some() {
                self.reclaimable = self.reclaimable.saturating_add(1);
            }
            self.entries.insert(
                digest,
                PeerCachedBlock {
                    phys_page_id,
                    lease,
                    readers: 0,
                    lru_seq: lru,
                },
            );
            self.epoch = self.epoch.saturating_add(1);
            let ep = self.epoch;
            self.record_delta(ep, digest, true);
        }

        fn pin(&mut self, digest: BlockDigest) -> Option<u32> {
            let lru = self.bump_lru();
            let entry = self.entries.get_mut(&digest)?;
            if entry.readers == 0 && entry.lease.is_some() {
                self.reclaimable = self.reclaimable.saturating_sub(1);
            }
            entry.readers = entry.readers.saturating_add(1);
            entry.lru_seq = lru;
            Some(entry.phys_page_id)
        }

        fn unpin(&mut self, digest: BlockDigest) {
            if let Some(entry) = self.entries.get_mut(&digest) {
                if entry.readers > 0 {
                    entry.readers -= 1;
                    if entry.readers == 0 && entry.lease.is_some() {
                        self.reclaimable = self.reclaimable.saturating_add(1);
                    }
                }
            }
        }

        fn lookup_page(&self, digest: BlockDigest) -> Option<u32> {
            self.entries.get(&digest).map(|e| e.phys_page_id)
        }

        fn remove_if_unpinned(&mut self, digest: BlockDigest) -> bool {
            let Some(entry) = self.entries.get(&digest) else {
                return false;
            };
            if entry.readers > 0 {
                return false;
            }
            let removed = self.entries.remove(&digest).expect("checked present");
            if removed.lease.is_some() {
                self.reclaimable = self.reclaimable.saturating_sub(1);
            }
            self.epoch = self.epoch.saturating_add(1);
            let ep = self.epoch;
            self.record_delta(ep, digest, false);
            true
        }

        fn evict_unpinned(&mut self, want_pages: usize) -> usize {
            if want_pages == 0 || self.reclaimable == 0 {
                return 0;
            }
            if want_pages == 1 {
                let Some((_, digest)) = self
                    .entries
                    .iter()
                    .filter_map(|(&digest, e)| {
                        (e.readers == 0 && e.lease.is_some()).then_some((e.lru_seq, digest))
                    })
                    .min()
                else {
                    return 0;
                };
                self.entries.remove(&digest);
                self.reclaimable = self.reclaimable.saturating_sub(1);
                self.epoch = self.epoch.saturating_add(1);
                let ep = self.epoch;
                self.record_delta(ep, digest, false);
                return 1;
            }
            let mut victims: Vec<(u64, BlockDigest)> = Vec::with_capacity(self.reclaimable);
            victims.extend(self.entries.iter().filter_map(|(&digest, e)| {
                (e.readers == 0 && e.lease.is_some()).then_some((e.lru_seq, digest))
            }));
            if victims.is_empty() {
                return 0;
            }
            let take = want_pages.min(victims.len());
            if take < victims.len() {
                victims.select_nth_unstable(take - 1);
            }
            self.epoch = self.epoch.saturating_add(1);
            let ep = self.epoch;
            let overflow = take > MAX_PEER_DELTA_LOG || ep == u64::MAX;
            if overflow {
                self.delta_log.clear();
                self.delta_floor_epoch = ep;
            }
            for (_, digest) in victims.into_iter().take(take) {
                self.entries.remove(&digest);
                if !overflow {
                    self.record_delta(ep, digest, false);
                }
            }
            self.reclaimable = self.reclaimable.saturating_sub(take);
            take
        }
    }

    #[test]
    fn block_digest_hasher_folds_prior_state_and_avoids_algebraic_collision_classes() {
        let payload = [0x11u8; 16];
        let hash_with_prefix = |prefix: usize| -> u64 {
            let mut h = BlockDigestHasher::default();
            h.write_usize(prefix);
            h.write(&payload);
            h.finish()
        };
        assert_ne!(
            hash_with_prefix(8),
            hash_with_prefix(16),
            "16-byte fast path must fold prior state instead of overwriting it"
        );
        let mut multi_a = BlockDigestHasher::default();
        multi_a.write(&[1, 2, 3]);
        multi_a.write(&payload);
        let mut multi_b = BlockDigestHasher::default();
        multi_b.write(&[1, 2, 4]);
        multi_b.write(&payload);
        assert_ne!(
            multi_a.finish(),
            multi_b.finish(),
            "prior byte writes must influence subsequent 16-byte hashes"
        );

        // Verify algebraic families that cancelled under `(lo ^ hi.rotate_left(32))`
        // (such as `hi == rotl(lo, 32)` and `hi == -rotl(lo, 32)`) produce distinct hashes.
        let mut seen_rot = std::collections::HashSet::new();
        let mut seen_neg_rot = std::collections::HashSet::new();
        for i in 0..256u64 {
            let lo = i.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1);
            for (hi, seen) in [
                (lo.rotate_left(32), &mut seen_rot),
                (lo.rotate_left(32).wrapping_neg(), &mut seen_neg_rot),
            ] {
                let mut key = [0u8; 16];
                key[..8].copy_from_slice(&lo.to_le_bytes());
                key[8..].copy_from_slice(&hi.to_le_bytes());
                let mut h = BlockDigestHasher::default();
                std::hash::Hash::hash(&key, &mut h);
                seen.insert(h.finish());
            }
        }
        assert_eq!(seen_rot.len(), 256);
        assert_eq!(seen_neg_rot.len(), 256);
    }

    #[test]
    fn unpin_preserves_original_lru_order_and_u64_max_tiebreak_matches_legacy() {
        let pool_opt = PagePool::with_hygiene(32, KvHygiene::Strict);
        let pool_ref = PagePool::with_hygiene(32, KvHygiene::Strict);
        let mut opt = DualModePeerBlockCache::default();
        let mut legacy = LegacyPeerBlockCache::default();

        // Pin A at lru=1, insert B at lru=2, then unpin A: A must retain its
        // older lru=1 rank and evict before B.
        let a = digest(10);
        let b = digest(20);
        let l_a_o = pool_opt.lease(1).unwrap();
        let l_b_o = pool_opt.lease(1).unwrap();
        let l_a_r = pool_ref.lease(1).unwrap();
        let l_b_r = pool_ref.lease(1).unwrap();
        opt.insert(a, 10, Some(l_a_o));
        legacy.insert(a, 10, Some(l_a_r));
        assert_eq!(opt.pin(a), legacy.pin(a));
        opt.insert(b, 20, Some(l_b_o));
        legacy.insert(b, 20, Some(l_b_r));
        opt.unpin(a);
        legacy.unpin(a);

        assert_eq!(opt.evict_unpinned(1), legacy.evict_unpinned(1));
        assert_eq!(
            opt.lookup_page(a),
            None,
            "unpinned older A must evict first"
        );
        assert_eq!(legacy.lookup_page(a), None);
        assert_eq!(opt.lookup_page(b), Some(20));
        assert_eq!(legacy.lookup_page(b), Some(20));

        // Saturation at `next_lru == u64::MAX`: tie-break strictly by `BlockDigest`
        // ascending, matching legacy `(e.lru_seq, digest)`.
        opt.next_lru = u64::MAX;
        legacy.next_lru = u64::MAX;
        let d_hi = digest(90);
        let d_lo = digest(30);
        let l1_o = pool_opt.lease(1).unwrap();
        let l2_o = pool_opt.lease(1).unwrap();
        let l1_r = pool_ref.lease(1).unwrap();
        let l2_r = pool_ref.lease(1).unwrap();
        opt.insert(d_hi, 90, Some(l1_o));
        legacy.insert(d_hi, 90, Some(l1_r));
        opt.insert(d_lo, 30, Some(l2_o));
        legacy.insert(d_lo, 30, Some(l2_r));
        // Duplicate refresh at saturation must keep unpinned_lru consistent.
        let l_dup_o = pool_opt.lease(1).unwrap();
        let l_dup_r = pool_ref.lease(1).unwrap();
        opt.insert(d_lo, 999, Some(l_dup_o));
        legacy.insert(d_lo, 999, Some(l_dup_r));

        // Evict B (lru=3) first, then d_lo (lru=MAX, smaller digest) before d_hi.
        assert_eq!(opt.evict_unpinned(2), legacy.evict_unpinned(2));
        assert_eq!(opt.lookup_page(b), legacy.lookup_page(b));
        assert_eq!(opt.lookup_page(d_lo), None);
        assert_eq!(legacy.lookup_page(d_lo), None);
        assert_eq!(opt.lookup_page(d_hi), Some(90));
        assert_eq!(legacy.lookup_page(d_hi), Some(90));
    }

    #[test]
    fn randomized_500_step_differential_parity_against_legacy_oracle() {
        use std::collections::BTreeSet;
        let pool_opt = PagePool::with_hygiene(1024, KvHygiene::Strict);
        let pool_ref = PagePool::with_hygiene(1024, KvHygiene::Strict);
        let mut opt = DualModePeerBlockCache::default();
        let mut legacy = LegacyPeerBlockCache::default();
        let metrics = opt.metrics_handle();

        let mut rng = 0xCAFE_BABE_DEAD_BEEFu64;
        let mut next_rand = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..500u64 {
            let prev_epoch = opt.epoch();
            let op = next_rand() % 8;
            let key_id = next_rand() % 120;
            let d = digest_u64(key_id);
            match op {
                0 | 1 => {
                    let use_lease = step % 6 != 0;
                    let lo = if use_lease {
                        pool_opt.lease(1).ok()
                    } else {
                        None
                    };
                    let lr = if use_lease {
                        pool_ref.lease(1).ok()
                    } else {
                        None
                    };
                    assert_eq!(lo.is_some(), lr.is_some());
                    let pid = key_id as u32 + 1;
                    opt.insert(d, pid, lo);
                    legacy.insert(d, pid, lr);
                }
                2 => {
                    assert_eq!(opt.pin(d), legacy.pin(d), "step {step} pin mismatch");
                }
                3 => {
                    opt.unpin(d);
                    legacy.unpin(d);
                }
                4 => {
                    assert_eq!(
                        opt.remove_if_unpinned(d),
                        legacy.remove_if_unpinned(d),
                        "step {step} remove_if_unpinned mismatch"
                    );
                }
                5 => {
                    assert_eq!(
                        opt.evict_unpinned(1),
                        legacy.evict_unpinned(1),
                        "step {step} evict(1) mismatch"
                    );
                }
                6 => {
                    let want = ((next_rand() % 12) + 2) as usize;
                    assert_eq!(
                        opt.evict_unpinned(want),
                        legacy.evict_unpinned(want),
                        "step {step} evict({want}) mismatch"
                    );
                }
                _ => {
                    assert_eq!(
                        opt.lookup_page(d),
                        legacy.lookup_page(d),
                        "step {step} lookup mismatch"
                    );
                }
            }
            assert_eq!(opt.len(), legacy.entries.len(), "step {step} len");
            assert_eq!(
                opt.reclaimable_pages(),
                legacy.reclaimable,
                "step {step} reclaimable"
            );
            assert_eq!(opt.epoch(), legacy.epoch, "step {step} epoch");
            // Delta-log parity: exact `(epoch, digest, added)` set match (multi-victim
            // `evict_unpinned` emits the same victim set within one epoch in ascending LRU order
            // instead of `select_nth_unstable` partition order, which `DualModeDigestCache` applies
            // strictly by membership).
            let opt_deltas = opt.deltas_since(prev_epoch).map(|s| {
                let mut v = s.to_vec();
                v.sort_unstable();
                v
            });
            let ref_deltas = legacy.deltas_since(prev_epoch).map(|mut v| {
                v.sort_unstable();
                v
            });
            assert!(
                opt_deltas.is_some(),
                "step {step} per-step delta_log unexpectedly trimmed"
            );
            assert_eq!(opt_deltas, ref_deltas, "step {step} delta_log mismatch");
            assert_eq!(
                metrics.snapshot(),
                (legacy.entries.len() as u64, legacy.reclaimable as u64),
                "step {step} metrics"
            );
            assert_eq!(
                pool_opt.free_pages(),
                pool_ref.free_pages(),
                "step {step} pool free pages"
            );
            if step % 25 == 0 {
                let opt_all = opt.deltas_since(0).map(|s| {
                    let mut v = s.to_vec();
                    v.sort_unstable();
                    v
                });
                let ref_all = legacy.deltas_since(0).map(|mut v| {
                    v.sort_unstable();
                    v
                });
                assert!(
                    opt_all.is_some(),
                    "step {step} cumulative delta_log unexpectedly trimmed"
                );
                assert_eq!(
                    opt_all, ref_all,
                    "step {step} cumulative delta_log mismatch"
                );
                let opt_set: BTreeSet<(BlockDigest, u32)> = opt
                    .index
                    .iter()
                    .map(|(&k, r)| (k, r.phys_page_id))
                    .collect();
                let ref_set: BTreeSet<(BlockDigest, u32)> = legacy
                    .entries
                    .iter()
                    .map(|(&k, v)| (k, v.phys_page_id))
                    .collect();
                assert_eq!(opt_set, ref_set, "step {step} resident entry set diverged");
                assert_peer_cache_invariants(&opt);
            }
        }
        assert_peer_cache_invariants(&opt);
    }

    fn assert_peer_cache_invariants(cache: &DualModePeerBlockCache) {
        let mut live_count = 0usize;
        let mut mono_count = 0usize;
        let mut ooo_count = 0usize;
        for (idx, slot) in cache.slots.iter().enumerate() {
            if slot.live {
                live_count += 1;
                let r = cache
                    .index
                    .get(&slot.digest)
                    .expect("live slot missing from index");
                assert_eq!(r.slot as usize, idx, "index slot mismatch");
                if slot.readers == 0 && slot.lease.is_some() {
                    match slot.loc {
                        UnpinnedLoc::Mono => {
                            mono_count += 1;
                            assert_eq!(slot.heap_pos, NONE_POS);
                        }
                        UnpinnedLoc::OutOfOrder => {
                            ooo_count += 1;
                            let hp = slot.heap_pos as usize;
                            assert!(hp < cache.out_of_order.len(), "reclaimable heap_pos OOB");
                            assert_eq!(cache.out_of_order[hp].slot as usize, idx);
                            assert_eq!(cache.out_of_order[hp].lru_seq, slot.lru_seq);
                        }
                        UnpinnedLoc::None => {
                            panic!("reclaimable slot must be in mono or out_of_order")
                        }
                    }
                } else {
                    assert_eq!(
                        slot.loc,
                        UnpinnedLoc::None,
                        "non-reclaimable slot must not be in unpinned index"
                    );
                    assert_eq!(slot.heap_pos, NONE_POS);
                }
            } else {
                assert_eq!(slot.loc, UnpinnedLoc::None);
                assert_eq!(slot.heap_pos, NONE_POS);
                assert!(slot.lease.is_none());
            }
        }
        assert_eq!(live_count, cache.index.len());
        assert_eq!(mono_count, cache.mono_len);
        assert_eq!(ooo_count, cache.out_of_order.len());
        // Verify mono list strictly ascending `lru_seq` and doubly-linked integrity.
        let mut walked = 0usize;
        let mut cur = cache.mono_head;
        let mut prev = NONE_POS;
        let mut prev_lru: Option<u64> = None;
        while cur != NONE_POS {
            let s = &cache.slots[cur as usize];
            assert!(s.live && s.loc == UnpinnedLoc::Mono);
            assert_eq!(s.mono_prev, prev, "mono_prev link broken");
            if let Some(p_lru) = prev_lru {
                assert!(s.lru_seq > p_lru, "mono list must be strictly increasing");
            }
            prev_lru = Some(s.lru_seq);
            prev = cur;
            cur = s.mono_next;
            walked += 1;
            assert!(walked <= cache.mono_len, "cycle in mono list");
        }
        assert_eq!(prev, cache.mono_tail, "mono_tail mismatch");
        assert_eq!(walked, cache.mono_len, "mono list length mismatch");
        // Verify 4-ary min-heap property across every parent-child edge.
        for pos in 1..cache.out_of_order.len() {
            let parent = (pos - 1) >> 2;
            assert!(
                !DualModePeerBlockCache::heap_less(
                    cache.out_of_order[pos],
                    cache.out_of_order[parent],
                    &cache.slots
                ),
                "4-ary min-heap invariant violated at pos={pos}, parent={parent}"
            );
        }
    }

    #[test]
    fn reverse_unpin_merges_mono_list_and_out_of_order_heap_with_exact_parity() {
        let pool_opt = PagePool::with_hygiene(256, KvHygiene::Strict);
        let pool_ref = PagePool::with_hygiene(256, KvHygiene::Strict);
        let mut opt = DualModePeerBlockCache::default();
        let mut legacy = LegacyPeerBlockCache::default();

        // Seed 64 blocks in mono list, pin the middle 32, insert 32 newer blocks,
        // then unpin the 32 pinned blocks in reverse order so they route into
        // `out_of_order` while newer + older blocks remain in `mono`.
        for i in 0..64u64 {
            let d = digest_u64(i + 1);
            opt.insert(d, i as u32, Some(pool_opt.lease(1).unwrap()));
            legacy.insert(d, i as u32, Some(pool_ref.lease(1).unwrap()));
        }
        for i in 16..48u64 {
            let d = digest_u64(i + 1);
            assert_eq!(opt.pin(d), legacy.pin(d));
        }
        for i in 64..96u64 {
            let d = digest_u64(i + 1);
            opt.insert(d, i as u32, Some(pool_opt.lease(1).unwrap()));
            legacy.insert(d, i as u32, Some(pool_ref.lease(1).unwrap()));
        }
        for i in (16..48u64).rev() {
            let d = digest_u64(i + 1);
            opt.unpin(d);
            legacy.unpin(d);
        }
        assert!(
            !opt.out_of_order.is_empty() && opt.mono_len > 0,
            "both mono and out_of_order must be populated"
        );
        // Refresh a few out_of_order entries so they graduate back to mono_tail.
        for i in [18u64, 30, 42] {
            let d = digest_u64(i + 1);
            opt.insert(d, 999, Some(pool_opt.lease(1).unwrap()));
            legacy.insert(d, 999, Some(pool_ref.lease(1).unwrap()));
        }
        assert_peer_cache_invariants(&opt);
        while opt.reclaimable_pages() > 0 {
            let ep = opt.epoch();
            assert_eq!(opt.evict_unpinned(7), legacy.evict_unpinned(7));
            let mut d_opt = opt.deltas_since(ep).unwrap().to_vec();
            let mut d_ref = legacy.deltas_since(ep).unwrap();
            d_opt.sort_unstable();
            d_ref.sort_unstable();
            assert_eq!(d_opt, d_ref);
            assert_peer_cache_invariants(&opt);
        }
        assert_eq!(legacy.reclaimable, 0);
        assert!(opt.out_of_order.is_empty());
        assert_eq!(opt.mono_len, 0);
    }

    #[test]
    fn four_ary_heap_u64_max_saturation_64_entry_exact_digest_order() {
        let pool_opt = PagePool::with_hygiene(96, KvHygiene::Strict);
        let pool_ref = PagePool::with_hygiene(96, KvHygiene::Strict);
        let mut opt = DualModePeerBlockCache::default();
        let mut legacy = LegacyPeerBlockCache::default();
        opt.next_lru = u64::MAX;
        legacy.next_lru = u64::MAX;

        // Insert 64 digests in reverse-scrambled order at u64::MAX saturation,
        // pin/unpin a subset, and evict in waves verifying exact ascending BlockDigest order.
        for i in 0..64u64 {
            let id = (i * 37 + 13) % 64;
            let d = digest_u64(id + 100);
            opt.insert(d, id as u32, Some(pool_opt.lease(1).unwrap()));
            legacy.insert(d, id as u32, Some(pool_ref.lease(1).unwrap()));
        }
        assert_peer_cache_invariants(&opt);
        for i in (0..64u64).step_by(3) {
            let d = digest_u64(i + 100);
            assert_eq!(opt.pin(d), legacy.pin(d));
        }
        assert_peer_cache_invariants(&opt);
        for i in (0..64u64).step_by(6) {
            let d = digest_u64(i + 100);
            opt.unpin(d);
            legacy.unpin(d);
        }
        assert_peer_cache_invariants(&opt);
        while opt.reclaimable_pages() > 0 {
            let ep = opt.epoch();
            assert_eq!(opt.evict_unpinned(5), legacy.evict_unpinned(5));
            let mut d_opt = opt.deltas_since(ep).unwrap().to_vec();
            let mut d_ref = legacy.deltas_since(ep).unwrap();
            d_opt.sort_unstable();
            d_ref.sort_unstable();
            assert_eq!(d_opt, d_ref);
            assert_peer_cache_invariants(&opt);
        }
        assert_eq!(legacy.reclaimable, 0);
    }

    #[test]
    fn differential_delta_log_trimming_across_multi_victim_epochs() {
        let pool_opt = PagePool::with_hygiene(2_048, KvHygiene::Strict);
        let pool_ref = PagePool::with_hygiene(2_048, KvHygiene::Strict);
        let mut opt = DualModePeerBlockCache::default();
        let mut legacy = LegacyPeerBlockCache::default();
        let mut full_history: Vec<(u64, BlockDigest, bool)> = Vec::new();
        let mut state = 0x55AA_33CC_9911_77EEu64;
        let mut next_rand = || -> u64 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state >> 32
        };

        let mut next_id = 1u64;
        let mut trim_events = 0usize;
        let mut prev_floor = 0u64;
        // Drive enough inserts, removals, and multi-victim evictions to cross
        // `MAX_PEER_DELTA_LOG` multiple times, including multi-entry same-epoch
        // eviction batches straddling the trim midpoint.
        while full_history.len() < MAX_PEER_DELTA_LOG * 2 + 512 {
            let prev_ep = opt.epoch();
            let op = next_rand() % 10;
            if opt.len() < 128 || op < 6 {
                let d = digest_u64(next_id);
                let phys = (next_id & 0xFFFF) as u32;
                next_id += 1;
                let l_opt = pool_opt.lease(1).ok();
                let l_ref = pool_ref.lease(1).ok();
                assert_eq!(l_opt.is_some(), l_ref.is_some());
                opt.insert(d, phys, l_opt);
                legacy.insert(d, phys, l_ref);
            } else if op < 9 {
                let want = ((next_rand() % 12) + 2) as usize;
                assert_eq!(opt.evict_unpinned(want), legacy.evict_unpinned(want));
            } else if let Some(&d) = opt.index.keys().next() {
                assert_eq!(opt.remove_if_unpinned(d), legacy.remove_if_unpinned(d));
            }

            let step_opt = opt
                .deltas_since(prev_ep)
                .expect("single step must remain covered by delta_log");
            let mut step_sorted = step_opt.to_vec();
            step_sorted.sort_unstable();
            let mut ref_sorted = legacy
                .deltas_since(prev_ep)
                .expect("legacy oracle must cover single step");
            ref_sorted.sort_unstable();
            assert_eq!(step_sorted, ref_sorted, "per-step delta mismatch");
            full_history.extend(step_sorted);

            assert_eq!(opt.delta_floor_epoch, legacy.delta_floor_epoch);
            if opt.delta_floor_epoch > prev_floor {
                trim_events += 1;
                prev_floor = opt.delta_floor_epoch;
                let floor = opt.delta_floor_epoch;
                let cur = opt.epoch();
                let probes = [
                    0,
                    floor.saturating_sub(2),
                    floor.saturating_sub(1),
                    floor,
                    floor.saturating_add(1).min(cur),
                    floor.saturating_add((cur.saturating_sub(floor)) / 2),
                    cur.saturating_sub(1),
                    cur,
                    cur.saturating_add(1),
                ];
                for &q in &probes {
                    let got = opt.deltas_since(q).map(|s| {
                        let mut v = s.to_vec();
                        v.sort_unstable();
                        v
                    });
                    let exp = legacy.deltas_since(q).map(|mut v| {
                        v.sort_unstable();
                        v
                    });
                    assert_eq!(
                        got, exp,
                        "trim #{trim_events} probe q={q} floor={floor} cur={cur}"
                    );
                    if q < floor || q > cur {
                        assert!(
                            got.is_none(),
                            "expected None for q={q} floor={floor} cur={cur}"
                        );
                    } else {
                        let got_vec = got.expect("in-range epoch must be covered");
                        let mut expected_from_full: Vec<(u64, BlockDigest, bool)> = full_history
                            .iter()
                            .copied()
                            .filter(|&(ep, _, _)| ep > q)
                            .collect();
                        expected_from_full.sort_unstable();
                        assert_eq!(
                            got_vec, expected_from_full,
                            "trim #{trim_events} suffix mismatch at q={q} floor={floor}"
                        );
                    }
                }
            }
        }
        assert!(
            trim_events >= 3,
            "expected at least 3 delta_log trims, observed {trim_events}"
        );
    }

    #[test]
    #[ignore = "A/B microbenchmark: run with --release -- --ignored --nocapture --test-threads=1"]
    fn bench_peer_block_cache_evict_and_churn_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1. `evict_unpinned(1)` repeated 256 times against 16,384 resident blocks.
        {
            const N: usize = 16_384;
            const EVICTS: usize = 256;
            let pool_a = PagePool::with_hygiene(N + 16, KvHygiene::Strict);
            let pool_b = PagePool::with_hygiene(N + 16, KvHygiene::Strict);
            let mut legacy = LegacyPeerBlockCache::default();
            let mut opt = DualModePeerBlockCache::default();
            for i in 0..N as u64 {
                let d = digest_u64(i);
                legacy.insert(d, i as u32, Some(pool_a.lease(1).unwrap()));
                opt.insert(d, i as u32, Some(pool_b.lease(1).unwrap()));
            }
            let t0 = Instant::now();
            let mut sum_l = 0usize;
            for _ in 0..EVICTS {
                sum_l += legacy.evict_unpinned(1);
            }
            let legacy_us = t0.elapsed().as_secs_f64() * 1e6 / EVICTS as f64;

            let t1 = Instant::now();
            let mut sum_o = 0usize;
            for _ in 0..EVICTS {
                sum_o += opt.evict_unpinned(1);
            }
            let opt_us = t1.elapsed().as_secs_f64() * 1e6 / EVICTS as f64;
            assert_eq!(black_box(sum_l), black_box(sum_o));
            println!(
                "evict_1_from_16k: legacy={legacy_us:.3} us/op opt={opt_us:.3} us/op speedup={:.2}x",
                legacy_us / opt_us.max(1e-9)
            );
        }

        // 2. `evict_unpinned(64)` repeated 64 times against 16,384 and 32,768 resident blocks.
        for &(label, n, batches) in &[
            ("evict_64_from_16k", 16_384usize, 64usize),
            ("evict_64_from_32k", 32_768usize, 64usize),
        ] {
            let pool_a = PagePool::with_hygiene(n + 16, KvHygiene::Strict);
            let pool_b = PagePool::with_hygiene(n + 16, KvHygiene::Strict);
            let mut legacy = LegacyPeerBlockCache::default();
            let mut opt = DualModePeerBlockCache::default();
            for i in 0..n as u64 {
                let d = digest_u64(i);
                legacy.insert(d, i as u32, Some(pool_a.lease(1).unwrap()));
                opt.insert(d, i as u32, Some(pool_b.lease(1).unwrap()));
            }
            let t0 = Instant::now();
            let mut sum_l = 0usize;
            for _ in 0..batches {
                sum_l += legacy.evict_unpinned(64);
            }
            let legacy_us = t0.elapsed().as_secs_f64() * 1e6 / batches as f64;

            let t1 = Instant::now();
            let mut sum_o = 0usize;
            for _ in 0..batches {
                sum_o += opt.evict_unpinned(64);
            }
            let opt_us = t1.elapsed().as_secs_f64() * 1e6 / batches as f64;
            assert_eq!(black_box(sum_l), black_box(sum_o));
            println!(
                "{label}: legacy={legacy_us:.3} us/op opt={opt_us:.3} us/op speedup={:.2}x",
                legacy_us / opt_us.max(1e-9)
            );
        }

        // 3. `lookup_page` 16,384 queries (50% hit / 50% miss) on 16,384 resident blocks.
        {
            const N: usize = 16_384;
            const ROUNDS: usize = 32;
            let mut legacy = LegacyPeerBlockCache::default();
            let mut opt = DualModePeerBlockCache::default();
            let queries: Vec<BlockDigest> = (0..N as u64)
                .map(|i| digest_u64(if i % 2 == 0 { i } else { i + N as u64 }))
                .collect();
            for i in 0..N as u64 {
                let d = digest_u64(i);
                legacy.insert(d, i as u32, None);
                opt.insert(d, i as u32, None);
            }
            let t0 = Instant::now();
            let mut acc_l = 0u64;
            for _ in 0..ROUNDS {
                for &q in &queries {
                    if let Some(p) = legacy.lookup_page(q) {
                        acc_l = acc_l.wrapping_add(u64::from(p));
                    }
                }
            }
            let legacy_us = t0.elapsed().as_secs_f64() * 1e6 / ROUNDS as f64;

            let t1 = Instant::now();
            let mut acc_o = 0u64;
            for _ in 0..ROUNDS {
                for &q in &queries {
                    if let Some(p) = opt.lookup_page(q) {
                        acc_o = acc_o.wrapping_add(u64::from(p));
                    }
                }
            }
            let opt_us = t1.elapsed().as_secs_f64() * 1e6 / ROUNDS as f64;
            assert_eq!(black_box(acc_l), black_box(acc_o));
            println!(
                "lookup_16k_50pct: legacy={legacy_us:.3} us/round opt={opt_us:.3} us/round speedup={:.2}x",
                legacy_us / opt_us.max(1e-9)
            );
        }

        // 4. Mixed churn at 16,384 blocks: 64 rounds of (evict 32 + insert 32 + pin/unpin 32).
        {
            const N: usize = 16_384;
            const ROUNDS: usize = 64;
            let pool_a = PagePool::with_hygiene(N + 128, KvHygiene::Strict);
            let pool_b = PagePool::with_hygiene(N + 128, KvHygiene::Strict);
            let mut legacy = LegacyPeerBlockCache::default();
            let mut opt = DualModePeerBlockCache::default();
            for i in 0..N as u64 {
                let d = digest_u64(i);
                legacy.insert(d, i as u32, Some(pool_a.lease(1).unwrap()));
                opt.insert(d, i as u32, Some(pool_b.lease(1).unwrap()));
            }
            let t0 = Instant::now();
            let mut next_l = N as u64;
            for r in 0..ROUNDS {
                let base = (r * 32 + 4096) as u64;
                for j in 0..32u64 {
                    let _ = legacy.pin(digest_u64(base + j));
                }
                black_box(legacy.evict_unpinned(32));
                for j in 0..32u64 {
                    legacy.unpin(digest_u64(base + j));
                }
                for _ in 0..32 {
                    let d = digest_u64(next_l);
                    legacy.insert(d, next_l as u32, Some(pool_a.lease(1).unwrap()));
                    next_l += 1;
                }
            }
            let legacy_us = t0.elapsed().as_secs_f64() * 1e6 / ROUNDS as f64;

            let t1 = Instant::now();
            let mut next_o = N as u64;
            for r in 0..ROUNDS {
                let base = (r * 32 + 4096) as u64;
                for j in 0..32u64 {
                    let _ = opt.pin(digest_u64(base + j));
                }
                black_box(opt.evict_unpinned(32));
                for j in 0..32u64 {
                    opt.unpin(digest_u64(base + j));
                }
                for _ in 0..32 {
                    let d = digest_u64(next_o);
                    opt.insert(d, next_o as u32, Some(pool_b.lease(1).unwrap()));
                    next_o += 1;
                }
            }
            let opt_us = t1.elapsed().as_secs_f64() * 1e6 / ROUNDS as f64;
            assert_eq!(opt.len(), legacy.entries.len());
            assert_eq!(opt.reclaimable_pages(), legacy.reclaimable);
            println!(
                "mixed_churn_16k_batch32: legacy={legacy_us:.3} us/round opt={opt_us:.3} us/round speedup={:.2}x",
                legacy_us / opt_us.max(1e-9)
            );
        }

        // 5. 5-run median standalone DualModePeerBlockCache suite (insert, pin+unpin, evict, lookup, churn)
        fn median_us(mut v: Vec<f64>) -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        }

        // 5a. Fresh insert of 16,384 leased blocks
        {
            const N: usize = 16_384;
            let mut runs = Vec::with_capacity(5);
            let mut checksum = 0u64;
            for _ in 0..5 {
                let pool = PagePool::with_hygiene(N + 16, KvHygiene::Strict);
                let leases: Vec<(BlockDigest, u32, PageLease)> = (0..N as u64)
                    .map(|i| (digest_u64(i), i as u32, pool.lease(1).unwrap()))
                    .collect();
                let mut cache = DualModePeerBlockCache::default();
                let t0 = Instant::now();
                for (d, pid, lease) in leases {
                    cache.insert(d, pid, Some(lease));
                }
                runs.push(t0.elapsed().as_secs_f64() * 1e6);
                checksum = checksum
                    .wrapping_add(cache.len() as u64)
                    .wrapping_add(cache.reclaimable_pages() as u64);
            }
            println!(
                "[peer_block_cache] insert_16k_fresh: med={:.3} us runs={:?} checksum={checksum}",
                median_us(runs.clone()),
                runs.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>()
            );
        }

        // 5b. Pin + unpin 4,096 blocks in 16,384-block resident cache
        {
            const N: usize = 16_384;
            const OPS: usize = 4_096;
            let pool = PagePool::with_hygiene(N + 16, KvHygiene::Strict);
            let mut cache = DualModePeerBlockCache::default();
            let keys: Vec<BlockDigest> = (0..N as u64).map(digest_u64).collect();
            for (i, &d) in keys.iter().enumerate() {
                cache.insert(d, i as u32, Some(pool.lease(1).unwrap()));
            }
            let mut runs = Vec::with_capacity(5);
            let mut checksum = 0u64;
            for run in 0..5 {
                let offset = (run * 1024) % (N - OPS);
                let t0 = Instant::now();
                for &d in &keys[offset..offset + OPS] {
                    if let Some(pid) = cache.pin(d) {
                        checksum = checksum.wrapping_add(u64::from(pid));
                    }
                }
                for &d in &keys[offset..offset + OPS] {
                    cache.unpin(d);
                }
                runs.push(t0.elapsed().as_secs_f64() * 1e6);
                checksum = checksum.wrapping_add(cache.reclaimable_pages() as u64);
            }
            println!(
                "[peer_block_cache] pin_unpin_4k_in_16k: med={:.3} us runs={:?} checksum={checksum}",
                median_us(runs.clone()),
                runs.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>()
            );
        }

        // 5c. Evict 1,024 blocks from 16,384 resident cache (Wide burst reclaim)
        {
            const N: usize = 16_384;
            const TAKE: usize = 1_024;
            let mut runs = Vec::with_capacity(5);
            let mut checksum = 0u64;
            for _ in 0..5 {
                let pool = PagePool::with_hygiene(N + 16, KvHygiene::Strict);
                let mut cache = DualModePeerBlockCache::default();
                for i in 0..N as u64 {
                    cache.insert(digest_u64(i), i as u32, Some(pool.lease(1).unwrap()));
                }
                let t0 = Instant::now();
                let evicted = cache.evict_unpinned(TAKE);
                runs.push(t0.elapsed().as_secs_f64() * 1e6);
                checksum = checksum
                    .wrapping_add(evicted as u64)
                    .wrapping_add(cache.reclaimable_pages() as u64);
            }
            println!(
                "[peer_block_cache] evict_1024_from_16k: med={:.3} us runs={:?} checksum={checksum}",
                median_us(runs.clone()),
                runs.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>()
            );
        }

        // 5d. Lookup 16,384 queries (50% hit / 50% miss) in 16,384 resident cache
        {
            const N: usize = 16_384;
            const ROUNDS: usize = 16;
            let mut cache = DualModePeerBlockCache::default();
            let queries: Vec<BlockDigest> = (0..N as u64)
                .map(|i| digest_u64(if i % 2 == 0 { i } else { i + N as u64 }))
                .collect();
            for i in 0..N as u64 {
                cache.insert(digest_u64(i), i as u32, None);
            }
            let mut runs = Vec::with_capacity(5);
            let mut checksum = 0u64;
            for _ in 0..5 {
                let t0 = Instant::now();
                for _ in 0..ROUNDS {
                    for &q in &queries {
                        if let Some(pid) = cache.lookup_page(black_box(q)) {
                            checksum = checksum.wrapping_add(u64::from(pid));
                        }
                    }
                }
                runs.push(t0.elapsed().as_secs_f64() * 1e6 / ROUNDS as f64);
            }
            println!(
                "[peer_block_cache] lookup_16k_50pct_5run: med={:.3} us/round runs={:?} checksum={checksum}",
                median_us(runs.clone()),
                runs.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>()
            );
        }

        // 5e. Mixed steady-state churn (64 rounds x (pin 32 + evict 32 + unpin 32 + insert 32))
        {
            const N: usize = 16_384;
            const ROUNDS: usize = 64;
            let mut runs = Vec::with_capacity(5);
            let mut checksum = 0u64;
            for _ in 0..5 {
                let pool = PagePool::with_hygiene(N + 128, KvHygiene::Strict);
                let mut cache = DualModePeerBlockCache::default();
                for i in 0..N as u64 {
                    cache.insert(digest_u64(i), i as u32, Some(pool.lease(1).unwrap()));
                }
                let t0 = Instant::now();
                let mut next_id = N as u64;
                for r in 0..ROUNDS {
                    let base = (r * 32 + 4096) as u64;
                    for j in 0..32u64 {
                        if let Some(pid) = cache.pin(digest_u64(base + j)) {
                            checksum = checksum.wrapping_add(u64::from(pid));
                        }
                    }
                    checksum = checksum.wrapping_add(cache.evict_unpinned(32) as u64);
                    for j in 0..32u64 {
                        cache.unpin(digest_u64(base + j));
                    }
                    for _ in 0..32 {
                        let d = digest_u64(next_id);
                        cache.insert(d, next_id as u32, Some(pool.lease(1).unwrap()));
                        next_id += 1;
                    }
                }
                runs.push(t0.elapsed().as_secs_f64() * 1e6 / ROUNDS as f64);
                checksum = checksum.wrapping_add(cache.reclaimable_pages() as u64);
            }
            println!(
                "[peer_block_cache] mixed_churn_16k_5run: med={:.3} us/round runs={:?} checksum={checksum}",
                median_us(runs.clone()),
                runs.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>()
            );
        }
    }
}
