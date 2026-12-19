//! O(1) intrusive continuation-aware 2-tier SLRU slab + anchor/duplicate/id
//! hash index for [`super::RawChatPrefixCache`] across `/v1/chat/completions`,
//! `/v1/responses`, and `/v1/messages`.
//!
//! Replaces O(N) linear scans under an exclusive mutex and O(N) `Vec::insert(0)`
//! / `Vec::remove` / `rotate_right(1)` shifts across up to 4,096 resident
//! multi-turn sessions (`MAX_MESSAGES_ENTRIES`) with:
//!
//! 1. **Bounded-anchor O(1) session partitioning (`by_anchor`)**: entries with
//!    `len >= 64` are indexed by `(prompt_cache_id, anchor_off, anchor_fp)` where
//!    `anchor_off` is either `0` (first 64 bytes of `raw_inner`) or a shared
//!    leading-system boundary `sys_end` (first 64 bytes of the session's first
//!    user turn right after the shared system prompt). Distinct nonzero anchor
//!    offsets are strictly capped at [`MAX_NONZERO_ANCHORS`] (`8`), so every
//!    lookup probes at most `9` hash buckets (typically `1` bucket with `1`
//!    entry) while remaining mathematically false-negative-free even after
//!    `shared_systems` eviction.
//! 2. **1-cycle `tail8` pre-filter**: each compact slot records the exact last
//!    8 bytes of `raw_inner` (`len >= 8`), rejecting non-matching entries inside
//!    any shared bucket before calling `skip_json_ws` or `tail_fp64`.
//! 3. **Intrusive doubly-linked 2-tier SLRU + `by_id` / `by_dup` hash indexes**:
//!    `insert`, `remove_by_id`, `promote_by_id_with_cap`, `remove_duplicates`, and
//!    `pop_lru` all run in O(1) with zero `memmove` shifts. Cold Turn-0 inserts
//!    enter the probationary list (`prob_head..prob_tail`), while multi-turn
//!    continuations and cache hits reside in the protected list
//!    (`prot_head..prot_tail`, capped at 75% of entry/byte capacity with O(1)
//!    tail demotion back to probationary). `pop_lru` evicts from the
//!    probationary tail before touching protected entries, while preserving
//!    exact byte accounting and `(len, mru_rank)` candidate tie-breaking.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

use super::{head_fp64, skip_json_ws, tail_fp64, MAX_PREFIX_CHUNKS};

/// Immutable chunked byte prefix for cached raw `"messages"` / `"input"`
/// slices.
///
/// Extending a 250 KiB multi-turn conversation allocates only the newly
/// appended ~2–5 KiB suffix chunk outside the cache lock instead of copying
/// and `mmap`/`munmap`-ing the entire 250 KiB history on every turn.
pub(super) struct RawBytePrefix {
    pub(super) chunks: Vec<Arc<[u8]>>,
    len: usize,
}

impl RawBytePrefix {
    pub(super) fn from_slice(bytes: &[u8]) -> Self {
        Self {
            chunks: vec![Arc::from(bytes)],
            len: bytes.len(),
        }
    }

    pub(super) fn extended(&self, suffix: &[u8]) -> Self {
        let new_len = self.len + suffix.len();
        if self.chunks.len() >= MAX_PREFIX_CHUNKS {
            let mut flat = Vec::with_capacity(new_len);
            for chunk in &self.chunks {
                flat.extend_from_slice(chunk);
            }
            flat.extend_from_slice(suffix);
            return Self {
                chunks: vec![Arc::from(flat)],
                len: new_len,
            };
        }
        let mut chunks = Vec::with_capacity(self.chunks.len() + 1);
        chunks.extend(self.chunks.iter().cloned());
        chunks.push(Arc::from(suffix));
        Self {
            chunks,
            len: new_len,
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.len
    }

    /// Compare against `slice`, checking the tail chunk first so diverging
    /// sibling sessions sharing a long system prompt reject in nanoseconds.
    #[inline]
    pub(super) fn matches(&self, slice: &[u8]) -> bool {
        if slice.len() != self.len {
            return false;
        }
        let Some((last, init)) = self.chunks.split_last() else {
            return slice.is_empty();
        };
        let tail_start = self.len - last.len();
        if &slice[tail_start..] != last.as_ref() {
            return false;
        }
        let mut off = 0usize;
        for chunk in init {
            let next = off + chunk.len();
            if &slice[off..next] != chunk.as_ref() {
                return false;
            }
            off = next;
        }
        true
    }
}

/// Compact metadata stored per slot inside [`IndexedPrefixLru`] for Chat
/// `/v1/chat/completions` prefix entries.
#[derive(Clone, Copy)]
pub(super) struct MsgMeta {
    pub(super) prompt_cache_id: u64,
    pub(super) len: usize,
    pub(super) head_fp: u64,
    pub(super) tail_fp: u64,
    pub(super) tail8: u64,
}

impl PrefixSlotMeta for MsgMeta {
    #[inline]
    fn prompt_cache_id(&self) -> u64 {
        self.prompt_cache_id
    }

    #[inline]
    fn inner_len(&self) -> usize {
        self.len
    }

    #[inline]
    fn head_fp(&self) -> u64 {
        self.head_fp
    }

    #[inline]
    fn tail_fp(&self) -> u64 {
        self.tail_fp
    }

    #[inline]
    fn tail8(&self) -> u64 {
        self.tail8
    }
}

/// Sentinel slot index for null prev/next links in the intrusive LRU list.
const NONE: u32 = u32::MAX;

/// Sentinel `anchor_off` for short entries (`raw_inner.len() < 64`).
pub(super) const SHORT_ANCHOR: usize = usize::MAX;

/// Maximum distinct nonzero `anchor_off` values tracked in `active_anchors`
/// (matches `MAX_SHARED_SYSTEM_ENTRIES = 8`). Additional distinct system-prompt
/// lengths fall back to `anchor_off = 0` (`head_fp`), bounding worst-case
/// lookup probes to `<= 9` hash buckets even under adversarial inputs.
const MAX_NONZERO_ANCHORS: usize = 8;

/// Fast SplitMix64 hasher for internal integer/fingerprint index maps,
/// avoiding SipHash-1-3 overhead on hot lookup paths.
#[derive(Default)]
struct FastMixHasher(u64);

impl Hasher for FastMixHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut z = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0 ^ 0xcbf2_9ce4_8422_2325u64;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = self.0.rotate_left(17).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ i;
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

type FastBuildHasher = BuildHasherDefault<FastMixHasher>;
type FastMap<K, V> = HashMap<K, V, FastBuildHasher>;

/// Exact last 8 bytes of `bytes` packed little-endian (`0` when `len < 8`).
#[inline]
pub(super) fn tail8_of(bytes: &[u8]) -> u64 {
    let n = bytes.len();
    if n >= 8 {
        u64::from_le_bytes(bytes[n - 8..n].try_into().expect("len >= 8"))
    } else {
        0
    }
}

/// Mix `(prompt_cache_id, inner_len, head_fp, tail_fp)` into a 64-bit
/// duplicate-bucket key. Exact equality is still confirmed by the caller's
/// `is_dup` predicate so hash collisions never alias distinct entries.
#[inline]
pub(super) fn dup_bucket_key(
    prompt_cache_id: u64,
    inner_len: usize,
    head_fp: u64,
    tail_fp: u64,
) -> u64 {
    let mut h = FastMixHasher::default();
    h.write_u64(prompt_cache_id);
    h.write_usize(inner_len);
    h.write_u64(head_fp);
    h.write_u64(tail_fp);
    h.finish()
}

/// 64-byte anchor fingerprint at `raw_inner[off..off + 64]`.
#[inline]
pub(super) fn anchor_fp64(bytes: &[u8], off: usize) -> u64 {
    debug_assert!(off.checked_add(64).is_some_and(|end| end <= bytes.len()));
    xxhash_rust::xxh3::xxh3_64(&bytes[off..off + 64])
}

pub(super) use crate::prompt_token_cache::shared_system::SharedSystemCounters;

pub(super) fn bump_shared_system_hit(
    hits: &std::sync::atomic::AtomicU64,
    last_hit: &std::sync::atomic::AtomicU64,
) {
    crate::prompt_token_cache::shared_system::bump_shared_system_hit(hits, last_hit);
}

/// Evict one victim from a bounded `shared_systems` side table via the shared
/// scan-resistant probationary policy in `prompt_token_cache::shared_system`.
pub(super) fn evict_shared_system_victim<T>(
    list: &mut Vec<T>,
    hits_and_last: impl Fn(&T) -> (u64, u64),
) -> bool {
    crate::prompt_token_cache::shared_system::evict_least_reused(list, hits_and_last)
}

/// Common byte-prefix metadata required by [`IndexedPrefixLru`] for O(1)
/// candidate filtering.
pub(super) trait PrefixSlotMeta: Copy {
    fn prompt_cache_id(&self) -> u64;
    fn inner_len(&self) -> usize;
    fn head_fp(&self) -> u64;
    fn tail_fp(&self) -> u64;
    fn tail8(&self) -> u64;
}

/// Number of full-capacity inserts skipped between consecutive empty DSML
/// dead-handle sweeps. Zero-expiry (Jinja) tables never sweep at all; DSML
/// tables sweep immediately when any dead entry is found or on `prompt_cache_id`
/// change, and only enter cooldown after a full sweep confirms 0 dead entries.
const SWEEP_COOLDOWN_INSERTS: u32 = 128;

/// Inline single-slot bucket avoiding heap allocation in the common 1-entry-
/// per-session case, with O(1) tracked-index swap-remove.
enum SlotBucket {
    One(u32),
    Many(Vec<u32>),
}

impl SlotBucket {
    /// Append `slot` and return its position inside the bucket.
    #[inline]
    fn push(&mut self, slot: u32) -> u32 {
        match self {
            Self::One(existing) => {
                let first = *existing;
                *self = Self::Many(vec![first, slot]);
                1
            }
            Self::Many(vec) => {
                let pos = u32::try_from(vec.len()).expect("bucket len fits u32");
                vec.push(slot);
                pos
            }
        }
    }

    /// Remove `slot` at tracked position `pos` in O(1).
    ///
    /// Returns `(bucket_is_empty, moved_slot_new_pos)` where
    /// `Some((moved_slot, new_pos))` identifies any sibling slot whose bucket
    /// position changed due to `swap_remove` or `Many -> One` collapse.
    #[inline]
    fn remove_at(&mut self, pos: u32, slot: u32) -> (bool, Option<(u32, u32)>) {
        match self {
            Self::One(existing) => {
                debug_assert_eq!(*existing, slot);
                debug_assert_eq!(pos, 0);
                (true, None)
            }
            Self::Many(vec) => {
                let idx = pos as usize;
                debug_assert!(idx < vec.len() && vec[idx] == slot);
                vec.swap_remove(idx);
                if vec.is_empty() {
                    (true, None)
                } else if vec.len() == 1 {
                    let only = vec[0];
                    *self = Self::One(only);
                    (false, Some((only, 0)))
                } else if idx < vec.len() {
                    let moved = vec[idx];
                    (false, Some((moved, pos)))
                } else {
                    (false, None)
                }
            }
        }
    }

    #[inline]
    fn for_each(&self, mut visit: impl FnMut(u32)) {
        match self {
            Self::One(slot) => visit(*slot),
            Self::Many(vec) => {
                for &slot in vec {
                    visit(slot);
                }
            }
        }
    }

    #[cfg(test)]
    fn slot_at(&self, pos: u32) -> Option<u32> {
        match self {
            Self::One(s) => (pos == 0).then_some(*s),
            Self::Many(vec) => vec.get(pos as usize).copied(),
        }
    }
}

fn bucket_insert<K: Eq + std::hash::Hash>(
    map: &mut FastMap<K, SlotBucket>,
    key: K,
    slot: u32,
) -> u32 {
    match map.entry(key) {
        std::collections::hash_map::Entry::Vacant(v) => {
            v.insert(SlotBucket::One(slot));
            0
        }
        std::collections::hash_map::Entry::Occupied(mut o) => o.get_mut().push(slot),
    }
}

fn bucket_remove_at<K: Eq + std::hash::Hash>(
    map: &mut FastMap<K, SlotBucket>,
    key: &K,
    pos: u32,
    slot: u32,
) -> Option<(u32, u32)> {
    let (empty, moved) = match map.get_mut(key) {
        Some(bucket) => bucket.remove_at(pos, slot),
        None => return None,
    };
    if empty {
        map.remove(key);
    }
    moved
}

struct Slot<E, M> {
    prev: u32,
    next: u32,
    /// O(1) tracked position inside `by_anchor[key]` (or `short_slots` when
    /// `anchor_off == SHORT_ANCHOR`).
    anchor_pos: u32,
    /// O(1) tracked position inside `by_dup[dup_key]`.
    dup_pos: u32,
    mru_rank: u64,
    id: u64,
    byte_charge: usize,
    anchor_off: usize,
    anchor_fp: u64,
    dup_key: u64,
    protected: bool,
    /// True when `entry` holds an expirable handle (e.g., DSML `Weak` prefix)
    /// that can become dead asynchronously; false for always-live Jinja handles.
    can_expire: bool,
    meta: M,
    entry: Arc<E>,
}

/// Top-4 candidate accumulator ranked by `(raw_inner_len, mru_rank)` descending.
///
/// Exact drop-in equivalent of the MRU-ordered linear scan + `push_*_candidate`:
/// longer prefixes always win, and on equal lengths higher `mru_rank` (more
/// recently used) wins.
pub(super) struct TopCandidates<E> {
    entries: [Option<(usize, u64, Arc<E>)>; 4],
    count: usize,
}

impl<E> TopCandidates<E> {
    #[inline]
    pub(super) fn new() -> Self {
        Self {
            entries: [None, None, None, None],
            count: 0,
        }
    }

    #[inline]
    pub(super) fn push(&mut self, len: usize, mru_rank: u64, entry: &Arc<E>) {
        let key = (len, mru_rank);
        if self.count < self.entries.len() {
            let mut pos = self.count;
            while pos > 0
                && self.entries[pos - 1]
                    .as_ref()
                    .is_some_and(|(pl, pr, _)| (*pl, *pr) < key)
            {
                self.entries[pos] = self.entries[pos - 1].take();
                pos -= 1;
            }
            self.entries[pos] = Some((len, mru_rank, Arc::clone(entry)));
            self.count += 1;
        } else if self.entries[self.entries.len() - 1]
            .as_ref()
            .is_some_and(|(pl, pr, _)| (*pl, *pr) < key)
        {
            let mut pos = self.entries.len() - 1;
            while pos > 0
                && self.entries[pos - 1]
                    .as_ref()
                    .is_some_and(|(pl, pr, _)| (*pl, *pr) < key)
            {
                self.entries[pos] = self.entries[pos - 1].take();
                pos -= 1;
            }
            self.entries[pos] = Some((len, mru_rank, Arc::clone(entry)));
        }
    }

    #[inline]
    pub(super) fn into_array(self) -> ([Option<Arc<E>>; 4], usize) {
        let [a, b, c, d] = self.entries;
        (
            [
                a.map(|(_, _, e)| e),
                b.map(|(_, _, e)| e),
                c.map(|(_, _, e)| e),
                d.map(|(_, _, e)| e),
            ],
            self.count,
        )
    }
}

/// O(1) intrusive continuation-aware 2-tier SLRU slab with bounded-anchor, ID,
/// and duplicate secondary hash indexes.
///
/// Cold Turn-0 inserts enter the probationary list (`prob_head..prob_tail`).
/// Multi-turn continuations (`push_front_protected`) and cache hits
/// (`promote_by_id` / `promote_by_id_with_cap`) reside in the protected list
/// (`prot_head..prot_tail`), bounded to 75% of entry/byte capacity with O(1)
/// tail demotion back to probationary so stale sessions still age out. Eviction
/// (`pop_lru`) always retires `prob_tail` before touching protected returning
/// sessions.
pub(super) struct IndexedPrefixLru<E, M: PrefixSlotMeta> {
    slots: Vec<Option<Slot<E, M>>>,
    free_slots: Vec<u32>,
    prob_head: u32,
    prob_tail: u32,
    prob_len: usize,
    prob_bytes: usize,
    prot_head: u32,
    prot_tail: u32,
    prot_len: usize,
    prot_bytes: usize,
    len: usize,
    total_bytes: usize,
    weak_entries: usize,
    empty_sweep_cooldown: u32,
    mru_clock: u64,
    by_id: FastMap<u64, u32>,
    by_anchor: FastMap<(u64, usize, u64), SlotBucket>,
    by_dup: FastMap<u64, SlotBucket>,
    /// Active `(anchor_off, refcount)` pairs across resident entries with
    /// `inner_len >= 64`. Always contains at most `1 + MAX_NONZERO_ANCHORS`
    /// entries (`0` plus at most 8 distinct nonzero system-prompt boundaries).
    active_anchors: Vec<(usize, usize)>,
    /// Slot indices of resident entries with `inner_len < 64`.
    short_slots: Vec<u32>,
}

impl<E, M: PrefixSlotMeta> Default for IndexedPrefixLru<E, M> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            free_slots: Vec::new(),
            prob_head: NONE,
            prob_tail: NONE,
            prob_len: 0,
            prob_bytes: 0,
            prot_head: NONE,
            prot_tail: NONE,
            prot_len: 0,
            prot_bytes: 0,
            len: 0,
            total_bytes: 0,
            weak_entries: 0,
            empty_sweep_cooldown: 0,
            mru_clock: 0,
            by_id: FastMap::default(),
            by_anchor: FastMap::default(),
            by_dup: FastMap::default(),
            active_anchors: Vec::new(),
            short_slots: Vec::new(),
        }
    }
}

impl<E, M: PrefixSlotMeta> IndexedPrefixLru<E, M> {
    #[inline]
    pub(super) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(super) fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn protected_len(&self) -> usize {
        self.prot_len
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn probationary_len(&self) -> usize {
        self.prob_len
    }

    /// True if `id` is already the protected MRU head (so `promote_by_id` would
    /// be a no-op, allowing callers to skip acquiring an exclusive write lock).
    /// Probationary hits return `false` so their first hit promotes them into
    /// the protected tier.
    #[inline]
    pub(super) fn is_head_id(&self, id: u64) -> bool {
        self.prot_head != NONE
            && self.slots[self.prot_head as usize]
                .as_ref()
                .is_some_and(|s| s.id == id)
    }

    /// True if `id` is currently resident in this table.
    #[inline]
    pub(super) fn contains_id(&self, id: u64) -> bool {
        self.by_id.contains_key(&id)
    }

    /// Resolve an adaptive post-element-0 anchor when `preferred` is `None`:
    /// - If `(prompt_cache_id, 0, head_fp)` already collides with a resident
    ///   entry, compute `compute_post_elem0()` and allow registering a new
    ///   nonzero anchor offset (up to [`MAX_NONZERO_ANCHORS`]).
    /// - Otherwise, if nonzero anchors are already active, compute
    ///   `compute_post_elem0()` and adopt it ONLY when its offset already
    ///   matches an active nonzero anchor (so newly arriving sessions in a
    ///   shared-element-0 cohort join the existing offset without letting
    ///   unique-element-0 sessions pollute `active_anchors`).
    /// - Otherwise return `None` in O(1) without scanning `raw_inner`.
    #[inline]
    pub(super) fn adaptive_post_elem0_anchor(
        &self,
        prompt_cache_id: u64,
        head_fp: u64,
        compute_post_elem0: impl FnOnce() -> Option<(usize, u64)>,
    ) -> Option<(usize, u64)> {
        if self.by_anchor.contains_key(&(prompt_cache_id, 0, head_fp)) {
            return compute_post_elem0();
        }
        if self.active_anchors.iter().any(|&(off, _)| off != 0) {
            let (off, fp) = compute_post_elem0()?;
            if self.active_anchors.iter().any(|&(a, _)| a == off) {
                return Some((off, fp));
            }
        }
        None
    }

    /// Choose the stored `(anchor_off, anchor_fp)` for a new entry of length
    /// `inner_len` and `head_fp`, honoring [`MAX_NONZERO_ANCHORS`].
    #[inline]
    pub(super) fn resolve_anchor(
        &self,
        inner_len: usize,
        head_fp: u64,
        preferred_anchor: Option<(usize, u64)>,
    ) -> (usize, u64) {
        if inner_len < 64 {
            return (SHORT_ANCHOR, 0);
        }
        if let Some((off, fp)) = preferred_anchor {
            if off > 0 && off != SHORT_ANCHOR && off.checked_add(64).is_some_and(|e| e <= inner_len)
            {
                let already_active = self.active_anchors.iter().any(|&(a, _)| a == off);
                if already_active {
                    return (off, fp);
                }
                let nonzero_count = self.active_anchors.iter().filter(|&&(a, _)| a != 0).count();
                if nonzero_count < MAX_NONZERO_ANCHORS {
                    return (off, fp);
                }
            }
        }
        (0, head_fp)
    }

    #[inline]
    fn next_mru_rank(&mut self) -> u64 {
        self.mru_clock = self.mru_clock.saturating_add(1);
        self.mru_clock
    }

    #[inline]
    fn link_front(&mut self, slot_idx: u32, protected: bool) {
        let (head, tail, tier_len, tier_bytes) = if protected {
            (
                &mut self.prot_head,
                &mut self.prot_tail,
                &mut self.prot_len,
                &mut self.prot_bytes,
            )
        } else {
            (
                &mut self.prob_head,
                &mut self.prob_tail,
                &mut self.prob_len,
                &mut self.prob_bytes,
            )
        };
        let old_head = *head;
        let charge = {
            let slot = self.slots[slot_idx as usize]
                .as_mut()
                .expect("linking live slot");
            slot.prev = NONE;
            slot.next = old_head;
            slot.protected = protected;
            slot.byte_charge
        };
        if old_head != NONE {
            self.slots[old_head as usize]
                .as_mut()
                .expect("head slot must be live")
                .prev = slot_idx;
        } else {
            *tail = slot_idx;
        }
        *head = slot_idx;
        *tier_len += 1;
        *tier_bytes = tier_bytes.saturating_add(charge);
    }

    #[inline]
    fn unlink(&mut self, slot_idx: u32) {
        let (prev, next, protected, charge) = {
            let slot = self.slots[slot_idx as usize]
                .as_ref()
                .expect("unlinking live slot");
            (slot.prev, slot.next, slot.protected, slot.byte_charge)
        };
        let (head, tail, tier_len, tier_bytes) = if protected {
            (
                &mut self.prot_head,
                &mut self.prot_tail,
                &mut self.prot_len,
                &mut self.prot_bytes,
            )
        } else {
            (
                &mut self.prob_head,
                &mut self.prob_tail,
                &mut self.prob_len,
                &mut self.prob_bytes,
            )
        };
        if prev != NONE {
            self.slots[prev as usize]
                .as_mut()
                .expect("prev slot must be live")
                .next = next;
        } else {
            *head = next;
        }
        if next != NONE {
            self.slots[next as usize]
                .as_mut()
                .expect("next slot must be live")
                .prev = prev;
        } else {
            *tail = prev;
        }
        *tier_len = tier_len.saturating_sub(1);
        *tier_bytes = tier_bytes.saturating_sub(charge);
    }

    /// Demote protected tail entries into the probationary head in O(1) each
    /// until the protected tier fits within 75% of `(max_entries, max_bytes)`
    /// (floored at 1 entry whenever `max_entries > 0` so small 1–3 slot caches
    /// retain protected entries).
    #[inline]
    fn enforce_protected_cap(&mut self, max_entries: usize, max_bytes: usize) {
        let prot_max_entries = if max_entries == 0 {
            0
        } else {
            (max_entries.saturating_mul(3) / 4).max(1)
        };
        let prot_max_bytes = max_bytes.saturating_mul(3) / 4;
        while self.prot_tail != NONE
            && ((prot_max_entries == 0 && self.prot_len > 0)
                || (self.prot_len > 1
                    && (self.prot_len > prot_max_entries || self.prot_bytes > prot_max_bytes)))
        {
            let victim = self.prot_tail;
            self.unlink(victim);
            self.link_front(victim, false);
        }
        debug_assert_eq!(self.prob_len + self.prot_len, self.len);
        debug_assert_eq!(self.prob_bytes + self.prot_bytes, self.total_bytes);
    }

    #[inline]
    fn inc_anchor(&mut self, anchor_off: usize) {
        if let Some((_, count)) = self
            .active_anchors
            .iter_mut()
            .find(|(a, _)| *a == anchor_off)
        {
            *count += 1;
        } else {
            self.active_anchors.push((anchor_off, 1));
        }
    }

    #[inline]
    fn dec_anchor(&mut self, anchor_off: usize) {
        if let Some(pos) = self
            .active_anchors
            .iter()
            .position(|&(a, _)| a == anchor_off)
        {
            if self.active_anchors[pos].1 <= 1 {
                self.active_anchors.swap_remove(pos);
            } else {
                self.active_anchors[pos].1 -= 1;
            }
        }
    }

    fn remove_slot(&mut self, slot_idx: u32) -> Arc<E> {
        self.unlink(slot_idx);
        let slot = self.slots[slot_idx as usize]
            .take()
            .expect("removing live slot");
        self.free_slots.push(slot_idx);
        self.len = self.len.saturating_sub(1);
        self.total_bytes = self.total_bytes.saturating_sub(slot.byte_charge);
        if slot.can_expire {
            self.weak_entries = self.weak_entries.saturating_sub(1);
        }
        self.by_id.remove(&slot.id);
        if let Some((moved, new_pos)) =
            bucket_remove_at(&mut self.by_dup, &slot.dup_key, slot.dup_pos, slot_idx)
        {
            self.slots[moved as usize]
                .as_mut()
                .expect("moved dup bucket slot must be live")
                .dup_pos = new_pos;
        }
        if slot.anchor_off == SHORT_ANCHOR {
            let pos = slot.anchor_pos as usize;
            debug_assert!(pos < self.short_slots.len() && self.short_slots[pos] == slot_idx);
            self.short_slots.swap_remove(pos);
            if pos < self.short_slots.len() {
                let moved = self.short_slots[pos];
                self.slots[moved as usize]
                    .as_mut()
                    .expect("moved short slot must be live")
                    .anchor_pos = pos as u32;
            }
        } else {
            let akey = (slot.meta.prompt_cache_id(), slot.anchor_off, slot.anchor_fp);
            if let Some((moved, new_pos)) =
                bucket_remove_at(&mut self.by_anchor, &akey, slot.anchor_pos, slot_idx)
            {
                self.slots[moved as usize]
                    .as_mut()
                    .expect("moved anchor bucket slot must be live")
                    .anchor_pos = new_pos;
            }
            self.dec_anchor(slot.anchor_off);
        }
        slot.entry
    }

    /// Insert a brand-new cold entry at the probationary MRU head in O(1).
    /// Caller must pass the exact `(anchor_off, anchor_fp)` returned by
    /// [`Self::resolve_anchor`].
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_front(
        &mut self,
        id: u64,
        byte_charge: usize,
        anchor_off: usize,
        anchor_fp: u64,
        dup_key: u64,
        meta: M,
        entry: Arc<E>,
    ) {
        self.push_front_tier(
            id,
            byte_charge,
            anchor_off,
            anchor_fp,
            dup_key,
            meta,
            entry,
            false,
            true,
        );
    }

    /// Insert a brand-new cold entry at the probationary MRU head in O(1) with
    /// explicit expiry tracking (`can_expire = false` for always-live Jinja
    /// handles so full-cache inserts skip dead-handle sweeps in O(1)).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_front_with_expiry(
        &mut self,
        id: u64,
        byte_charge: usize,
        anchor_off: usize,
        anchor_fp: u64,
        dup_key: u64,
        meta: M,
        entry: Arc<E>,
        can_expire: bool,
    ) {
        self.push_front_tier(
            id,
            byte_charge,
            anchor_off,
            anchor_fp,
            dup_key,
            meta,
            entry,
            false,
            can_expire,
        );
    }

    /// Insert a proven multi-turn continuation directly at the protected MRU
    /// head in O(1), demoting the oldest protected tail entry to probationary
    /// if the protected tier exceeds 75% of `(max_entries, max_bytes)`.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_front_protected(
        &mut self,
        id: u64,
        byte_charge: usize,
        anchor_off: usize,
        anchor_fp: u64,
        dup_key: u64,
        meta: M,
        entry: Arc<E>,
        max_entries: usize,
        max_bytes: usize,
    ) {
        self.push_front_protected_with_expiry(
            id,
            byte_charge,
            anchor_off,
            anchor_fp,
            dup_key,
            meta,
            entry,
            max_entries,
            max_bytes,
            true,
        );
    }

    /// Insert a proven multi-turn continuation directly at the protected MRU
    /// head in O(1) with explicit expiry tracking.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_front_protected_with_expiry(
        &mut self,
        id: u64,
        byte_charge: usize,
        anchor_off: usize,
        anchor_fp: u64,
        dup_key: u64,
        meta: M,
        entry: Arc<E>,
        max_entries: usize,
        max_bytes: usize,
        can_expire: bool,
    ) {
        self.push_front_tier(
            id,
            byte_charge,
            anchor_off,
            anchor_fp,
            dup_key,
            meta,
            entry,
            true,
            can_expire,
        );
        self.enforce_protected_cap(max_entries, max_bytes);
    }

    #[allow(clippy::too_many_arguments)]
    fn push_front_tier(
        &mut self,
        id: u64,
        byte_charge: usize,
        anchor_off: usize,
        anchor_fp: u64,
        dup_key: u64,
        meta: M,
        entry: Arc<E>,
        protected: bool,
        can_expire: bool,
    ) {
        let mru_rank = self.next_mru_rank();
        let slot_idx = match self.free_slots.pop() {
            Some(idx) => idx,
            None => {
                let idx = u32::try_from(self.slots.len()).expect("slot count fits u32");
                self.slots.push(None);
                idx
            }
        };
        let prompt_cache_id = meta.prompt_cache_id();
        let dup_pos = bucket_insert(&mut self.by_dup, dup_key, slot_idx);
        let anchor_pos = if anchor_off == SHORT_ANCHOR {
            let pos = u32::try_from(self.short_slots.len()).expect("short_slots len fits u32");
            self.short_slots.push(slot_idx);
            pos
        } else {
            let pos = bucket_insert(
                &mut self.by_anchor,
                (prompt_cache_id, anchor_off, anchor_fp),
                slot_idx,
            );
            self.inc_anchor(anchor_off);
            pos
        };
        self.slots[slot_idx as usize] = Some(Slot {
            prev: NONE,
            next: NONE,
            anchor_pos,
            dup_pos,
            mru_rank,
            id,
            byte_charge,
            anchor_off,
            anchor_fp,
            dup_key,
            protected,
            can_expire,
            meta,
            entry,
        });
        self.link_front(slot_idx, protected);
        self.len += 1;
        self.total_bytes = self.total_bytes.saturating_add(byte_charge);
        if can_expire {
            self.weak_entries += 1;
        }
        self.by_id.insert(id, slot_idx);
        debug_assert_eq!(self.prob_len + self.prot_len, self.len);
        debug_assert_eq!(self.prob_bytes + self.prot_bytes, self.total_bytes);
    }

    /// Remove and return the entry with `id` in O(1), if present.
    #[inline]
    pub(super) fn remove_by_id(&mut self, id: u64) -> Option<Arc<E>> {
        let slot_idx = *self.by_id.get(&id)?;
        Some(self.remove_slot(slot_idx))
    }

    /// Promote the entry with `id` into the protected MRU head in O(1) without
    /// enforcing a protected cap (test helper / unbounded callers).
    #[cfg(test)]
    #[inline]
    pub(super) fn promote_by_id(&mut self, id: u64) {
        self.promote_by_id_with_cap(id, usize::MAX, usize::MAX);
    }

    /// Promote the entry with `id` into the protected MRU head in O(1),
    /// demoting the oldest protected tail to probationary if the protected tier
    /// exceeds 75% of `(max_entries, max_bytes)`.
    #[inline]
    pub(super) fn promote_by_id_with_cap(&mut self, id: u64, max_entries: usize, max_bytes: usize) {
        let Some(&slot_idx) = self.by_id.get(&id) else {
            return;
        };
        let was_protected = self.slots[slot_idx as usize]
            .as_ref()
            .expect("promoted slot must be live")
            .protected;
        if was_protected && self.prot_head == slot_idx {
            return;
        }
        self.unlink(slot_idx);
        let rank = self.next_mru_rank();
        self.slots[slot_idx as usize]
            .as_mut()
            .expect("promoted slot must be live")
            .mru_rank = rank;
        self.link_front(slot_idx, true);
        if !was_protected {
            self.enforce_protected_cap(max_entries, max_bytes);
        }
    }

    /// Evict and return the least-recently-used probationary entry in O(1),
    /// falling back to the least-recently-used protected entry only when the
    /// probationary tier is empty.
    #[inline]
    pub(super) fn pop_lru(&mut self) -> Option<Arc<E>> {
        let victim = if self.prob_tail != NONE {
            self.prob_tail
        } else if self.prot_tail != NONE {
            self.prot_tail
        } else {
            return None;
        };
        Some(self.remove_slot(victim))
    }

    /// Remove every resident entry in `dup_key`'s bucket matching `is_dup` in
    /// O(1) expected time, appending removed handles to `dropped` so callers
    /// can drop them outside the cache lock.
    pub(super) fn remove_duplicates(
        &mut self,
        dup_key: u64,
        mut is_dup: impl FnMut(&M, &E) -> bool,
        dropped: &mut Vec<Arc<E>>,
    ) {
        let mut to_remove_inline = [NONE; 4];
        let mut inline_len = 0usize;
        let mut to_remove_overflow: Vec<u32> = Vec::new();
        if let Some(bucket) = self.by_dup.get(&dup_key) {
            bucket.for_each(|slot_idx| {
                if let Some(slot) = self.slots[slot_idx as usize].as_ref() {
                    if is_dup(&slot.meta, &slot.entry) {
                        if inline_len < to_remove_inline.len() {
                            to_remove_inline[inline_len] = slot_idx;
                            inline_len += 1;
                        } else {
                            to_remove_overflow.push(slot_idx);
                        }
                    }
                }
            });
        }
        for &slot_idx in &to_remove_inline[..inline_len] {
            dropped.push(self.remove_slot(slot_idx));
        }
        for slot_idx in to_remove_overflow {
            dropped.push(self.remove_slot(slot_idx));
        }
    }

    /// Sweep every expirable entry for which `is_live(&entry)` is `false` in
    /// O(N) total time (O(1) per removal), appending removed handles to
    /// `dropped` and returning how many dead entries were reclaimed.
    ///
    /// Returns `0` immediately in O(1) when `weak_entries == 0` (e.g., 100%
    /// Jinja caches where handles never expire).
    pub(super) fn sweep_dead(
        &mut self,
        mut is_live: impl FnMut(&E) -> bool,
        dropped: &mut Vec<Arc<E>>,
    ) -> usize {
        self.empty_sweep_cooldown = 0;
        if self.weak_entries == 0 {
            return 0;
        }
        let mut removed = 0usize;
        for start in [self.prot_head, self.prob_head] {
            let mut cursor = start;
            while cursor != NONE {
                let (next, dead) = {
                    let slot = self.slots[cursor as usize]
                        .as_ref()
                        .expect("SLRU chain must point to live slot");
                    (slot.next, slot.can_expire && !is_live(&slot.entry))
                };
                if dead {
                    dropped.push(self.remove_slot(cursor));
                    removed += 1;
                }
                cursor = next;
            }
        }
        removed
    }

    /// Capacity-pressure dead-handle sweep that eliminates repeated O(N)
    /// exclusive write-lock stalls when the cache is full of live entries:
    /// - Returns `0` in O(1) when `weak_entries == 0` (100% Jinja).
    /// - After a full DSML sweep confirms `0` dead entries, enters a short
    ///   [`SWEEP_COOLDOWN_INSERTS`] cooldown (letting O(1) `pop_lru` evict
    ///   between sweeps) and resets immediately whenever any dead entry is
    ///   reclaimed or `sweep_dead` runs on a `prompt_cache_id` change.
    pub(super) fn sweep_dead_at_capacity(
        &mut self,
        is_live: impl FnMut(&E) -> bool,
        dropped: &mut Vec<Arc<E>>,
    ) -> usize {
        if self.weak_entries == 0 {
            return 0;
        }
        if self.empty_sweep_cooldown > 0 {
            self.empty_sweep_cooldown -= 1;
            return 0;
        }
        let removed = self.sweep_dead(is_live, dropped);
        if removed == 0 {
            self.empty_sweep_cooldown = SWEEP_COOLDOWN_INSERTS;
        }
        removed
    }

    /// Collect top-4 live prefix candidates matching `body[inner_start..]`
    /// into `out`, ranked by `(raw_inner_len, mru_rank)` descending.
    ///
    /// Probes only the `<= 9` active anchor buckets matching `body` plus any
    /// `< 64 B` short entries, using `tail8` as a 1-cycle pre-filter before
    /// `skip_json_ws` and `tail_fp64`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn collect_candidates(
        &self,
        body: &[u8],
        inner_start: usize,
        prompt_cache_id: u64,
        body_head64: Option<u64>,
        mut extra_meta_ok: impl FnMut(&M) -> bool,
        mut is_live: impl FnMut(&E) -> bool,
        out: &mut TopCandidates<E>,
    ) {
        if self.len == 0 {
            return;
        }
        let remaining = body.len().saturating_sub(inner_start);
        let mut visit_slot = |slot_idx: u32| {
            let Some(slot) = self.slots[slot_idx as usize].as_ref() else {
                return;
            };
            let meta = &slot.meta;
            if meta.prompt_cache_id() != prompt_cache_id || !extra_meta_ok(meta) {
                return;
            }
            let n = meta.inner_len();
            if n == 0 || n >= remaining {
                return;
            }
            if n >= 64 && Some(meta.head_fp()) != body_head64 {
                return;
            }
            // 1-cycle exact last-8-bytes filter before touching whitespace or xxh3.
            if n >= 8 {
                let end = inner_start + n;
                let body_tail8 = u64::from_le_bytes(body[end - 8..end].try_into().expect("n >= 8"));
                if body_tail8 != meta.tail8() {
                    return;
                }
            }
            let after = skip_json_ws(body, inner_start + n);
            if after >= body.len() || !matches!(body[after], b',' | b']') {
                return;
            }
            let slice = &body[inner_start..inner_start + n];
            if tail_fp64(slice) != meta.tail_fp() {
                return;
            }
            if n < 64 && head_fp64(slice) != meta.head_fp() {
                return;
            }
            if !is_live(&slot.entry) {
                return;
            }
            out.push(n, slot.mru_rank, &slot.entry);
        };

        for &(anchor_off, _count) in &self.active_anchors {
            if anchor_off.checked_add(64).is_none_or(|end| end > remaining) {
                continue;
            }
            let fp = if anchor_off == 0 {
                let Some(h) = body_head64 else {
                    continue;
                };
                h
            } else {
                anchor_fp64(body, inner_start + anchor_off)
            };
            if let Some(bucket) = self.by_anchor.get(&(prompt_cache_id, anchor_off, fp)) {
                bucket.for_each(&mut visit_slot);
            }
        }
        for &slot_idx in &self.short_slots {
            visit_slot(slot_idx);
        }
    }

    /// Walk both intrusive doubly-linked SLRU chains (`prot_head..prot_tail` and
    /// `prob_head..prob_tail`), asserting head/tail pointers, bidirectional
    /// `prev`/`next` links, `protected` flags, per-tier counts/bytes, and total
    /// slab accounting. Returns `(protected_ids, probationary_ids)` in
    /// head-to-tail chain order.
    #[cfg(test)]
    pub(super) fn assert_chains_valid(&self) -> (Vec<u64>, Vec<u64>) {
        let walk = |head: u32, tail: u32, expected_protected: bool| -> (Vec<u64>, usize) {
            let mut ids = Vec::new();
            let mut bytes = 0usize;
            let mut prev = NONE;
            let mut cur = head;
            let limit = self.len.saturating_add(1);
            while cur != NONE {
                assert!(
                    ids.len() < limit,
                    "cycle detected while walking SLRU chain (protected={expected_protected})"
                );
                let slot = self.slots[cur as usize]
                    .as_ref()
                    .expect("intrusive SLRU chain points to empty slot");
                assert_eq!(
                    slot.prev, prev,
                    "broken prev back-link in SLRU chain (protected={expected_protected})"
                );
                assert_eq!(
                    slot.protected, expected_protected,
                    "slot tier flag disagrees with owning SLRU chain"
                );
                ids.push(slot.id);
                bytes = bytes.saturating_add(slot.byte_charge);
                prev = cur;
                cur = slot.next;
            }
            assert_eq!(
                prev, tail,
                "SLRU chain tail disagrees with last visited node (protected={expected_protected})"
            );
            (ids, bytes)
        };
        let (prot_ids, prot_bytes) = walk(self.prot_head, self.prot_tail, true);
        let (prob_ids, prob_bytes) = walk(self.prob_head, self.prob_tail, false);
        assert_eq!(prot_ids.len(), self.prot_len, "prot_len mismatch");
        assert_eq!(prot_bytes, self.prot_bytes, "prot_bytes mismatch");
        assert_eq!(prob_ids.len(), self.prob_len, "prob_len mismatch");
        assert_eq!(prob_bytes, self.prob_bytes, "prob_bytes mismatch");
        assert_eq!(
            prot_ids.len() + prob_ids.len(),
            self.len,
            "combined SLRU chain length disagrees with self.len"
        );
        assert_eq!(
            prot_bytes + prob_bytes,
            self.total_bytes,
            "combined SLRU chain bytes disagree with self.total_bytes"
        );
        let mut live_weak = 0usize;
        for (idx, slot_opt) in self.slots.iter().enumerate() {
            let Some(slot) = slot_opt.as_ref() else {
                continue;
            };
            let idx_u32 = idx as u32;
            if slot.can_expire {
                live_weak += 1;
            }
            assert_eq!(
                self.by_dup
                    .get(&slot.dup_key)
                    .and_then(|b| b.slot_at(slot.dup_pos)),
                Some(idx_u32),
                "dup_pos out of sync for slot {idx_u32}"
            );
            if slot.anchor_off == SHORT_ANCHOR {
                assert_eq!(
                    self.short_slots.get(slot.anchor_pos as usize).copied(),
                    Some(idx_u32),
                    "short_slots anchor_pos out of sync for slot {idx_u32}"
                );
            } else {
                let akey = (slot.meta.prompt_cache_id(), slot.anchor_off, slot.anchor_fp);
                assert_eq!(
                    self.by_anchor
                        .get(&akey)
                        .and_then(|b| b.slot_at(slot.anchor_pos)),
                    Some(idx_u32),
                    "anchor_pos out of sync for slot {idx_u32}"
                );
            }
        }
        assert_eq!(live_weak, self.weak_entries, "weak_entries out of sync");
        (prot_ids, prob_ids)
    }

    #[cfg(test)]
    pub(super) fn anchor_bucket_summary(&self) -> (usize, usize) {
        let max_bucket = self
            .by_anchor
            .values()
            .map(|b| match b {
                SlotBucket::One(_) => 1,
                SlotBucket::Many(v) => v.len(),
            })
            .max()
            .unwrap_or(0);
        (self.active_anchors.len(), max_bucket)
    }

    #[cfg(test)]
    pub(super) fn weak_entries_len(&self) -> usize {
        self.weak_entries
    }

    #[cfg(test)]
    pub(super) fn mru_first(&self) -> Option<&Arc<E>> {
        self.mru_nth(0)
    }

    #[cfg(test)]
    pub(super) fn mru_nth(&self, n: usize) -> Option<&Arc<E>> {
        let _ = self.assert_chains_valid();
        let mut live: Vec<(u64, &Arc<E>)> = self
            .slots
            .iter()
            .flatten()
            .map(|slot| (slot.mru_rank, &slot.entry))
            .collect();
        live.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        live.get(n).map(|(_, entry)| *entry)
    }

    #[cfg(test)]
    pub(super) fn active_anchor_count(&self) -> usize {
        self.active_anchors.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt_token_cache::SharedRenderedPrefix;
    use crate::serve::raw_body_cache::{RawChatPrefixCache, RawMessagesEntry, RawRenderHandle};
    use std::collections::HashSet;
    use std::sync::{Arc, Barrier, Mutex};
    use std::time::Instant;

    struct DummyEntry {
        id: u64,
        raw: RawBytePrefix,
        live: Arc<std::sync::atomic::AtomicBool>,
    }

    /// Exact linear MRU-ordered `Vec` reference matching `main` (`bec778026`)
    /// for differential parity and A/B benchmarking.
    #[derive(Default)]
    struct LinearRefCache {
        entries: Vec<Arc<DummyEntry>>,
        meta: Vec<MsgMeta>,
        ids: Vec<u64>,
        bytes: usize,
    }

    impl LinearRefCache {
        fn remove_at(&mut self, idx: usize) -> Arc<DummyEntry> {
            self.meta.remove(idx);
            self.ids.remove(idx);
            let old = self.entries.remove(idx);
            self.bytes = self.bytes.saturating_sub(old.raw.len());
            old
        }

        fn push_front(&mut self, id: u64, meta: MsgMeta, entry: Arc<DummyEntry>) {
            self.bytes = self.bytes.saturating_add(entry.raw.len());
            self.ids.insert(0, id);
            self.meta.insert(0, meta);
            self.entries.insert(0, entry);
        }

        fn remove_by_id(&mut self, id: u64) -> Option<Arc<DummyEntry>> {
            let pos = self.ids.iter().position(|&x| x == id)?;
            Some(self.remove_at(pos))
        }

        fn promote_by_id(&mut self, id: u64) {
            if let Some(pos) = self.ids.iter().position(|&x| x == id) {
                if pos != 0 {
                    self.ids[..=pos].rotate_right(1);
                    self.meta[..=pos].rotate_right(1);
                    self.entries[..=pos].rotate_right(1);
                }
            }
        }

        fn pop_lru(&mut self) -> Option<Arc<DummyEntry>> {
            self.ids.pop();
            self.meta.pop();
            let old = self.entries.pop()?;
            self.bytes = self.bytes.saturating_sub(old.raw.len());
            Some(old)
        }

        fn remove_duplicates(&mut self, prompt_cache_id: u64, raw_bytes: &[u8]) {
            let len = raw_bytes.len();
            let hfp = head_fp64(raw_bytes);
            let tfp = tail_fp64(raw_bytes);
            let mut i = 0;
            while i < self.meta.len() {
                let m = self.meta[i];
                if m.prompt_cache_id == prompt_cache_id
                    && m.len == len
                    && m.head_fp == hfp
                    && m.tail_fp == tfp
                    && self.entries[i].raw.matches(raw_bytes)
                {
                    self.remove_at(i);
                } else {
                    i += 1;
                }
            }
        }

        fn sweep_dead(&mut self) {
            let mut i = 0;
            while i < self.entries.len() {
                if !self.entries[i]
                    .live
                    .load(std::sync::atomic::Ordering::Relaxed)
                {
                    self.remove_at(i);
                } else {
                    i += 1;
                }
            }
        }

        fn candidates(&self, body: &[u8], inner_start: usize, prompt_cache_id: u64) -> Vec<u64> {
            let mut out: [Option<Arc<DummyEntry>>; 4] = [None, None, None, None];
            let mut count = 0usize;
            let remaining = body.len().saturating_sub(inner_start);
            let body_head64 =
                (remaining >= 64).then(|| head_fp64(&body[inner_start..inner_start + 64]));
            for (idx, meta) in self.meta.iter().enumerate() {
                if meta.prompt_cache_id != prompt_cache_id {
                    continue;
                }
                let n = meta.len;
                if n == 0 || n >= remaining {
                    continue;
                }
                if n >= 64 && Some(meta.head_fp) != body_head64 {
                    continue;
                }
                let after = skip_json_ws(body, inner_start + n);
                if after >= body.len() || !matches!(body[after], b',' | b']') {
                    continue;
                }
                let slice = &body[inner_start..inner_start + n];
                if tail_fp64(slice) != meta.tail_fp {
                    continue;
                }
                if n < 64 && head_fp64(slice) != meta.head_fp {
                    continue;
                }
                let entry = &self.entries[idx];
                if !entry.live.load(std::sync::atomic::Ordering::Relaxed) {
                    continue;
                }
                if count < out.len() {
                    let mut pos = count;
                    while pos > 0 && out[pos - 1].as_ref().is_some_and(|prev| prev.raw.len() < n) {
                        out[pos] = out[pos - 1].take();
                        pos -= 1;
                    }
                    out[pos] = Some(Arc::clone(entry));
                    count += 1;
                } else if out[out.len() - 1]
                    .as_ref()
                    .is_some_and(|last| last.raw.len() < n)
                {
                    let mut pos = out.len() - 1;
                    while pos > 0 && out[pos - 1].as_ref().is_some_and(|prev| prev.raw.len() < n) {
                        out[pos] = out[pos - 1].take();
                        pos -= 1;
                    }
                    out[pos] = Some(Arc::clone(entry));
                }
            }
            out.into_iter()
                .take(count)
                .flatten()
                .map(|e| e.id)
                .collect()
        }
    }

    #[test]
    fn indexed_prefix_lru_matches_linear_reference_bit_for_bit() {
        let mut idx_lru: IndexedPrefixLru<DummyEntry, MsgMeta> = IndexedPrefixLru::default();
        let mut lin_ref = LinearRefCache::default();
        let mut next_id = 1u64;
        let mut live_flags: Vec<Arc<std::sync::atomic::AtomicBool>> = Vec::new();
        let mut corpus: Vec<(u64, Vec<u8>)> = Vec::new();

        let mut insert_both = |idx_lru: &mut IndexedPrefixLru<DummyEntry, MsgMeta>,
                               lin_ref: &mut LinearRefCache,
                               pcid: u64,
                               raw: &[u8],
                               preferred_anchor: Option<(usize, u64)>|
         -> u64 {
            let id = next_id;
            next_id += 1;
            let live = Arc::new(std::sync::atomic::AtomicBool::new(true));
            live_flags.push(Arc::clone(&live));
            let hfp = head_fp64(raw);
            let tfp = tail_fp64(raw);
            let t8 = tail8_of(raw);
            let meta = MsgMeta {
                prompt_cache_id: pcid,
                len: raw.len(),
                head_fp: hfp,
                tail_fp: tfp,
                tail8: t8,
            };
            let entry = Arc::new(DummyEntry {
                id,
                raw: RawBytePrefix::from_slice(raw),
                live,
            });
            let dk = dup_bucket_key(pcid, raw.len(), hfp, tfp);
            let mut dropped = Vec::new();
            idx_lru.remove_duplicates(
                dk,
                |m, e| {
                    m.prompt_cache_id == pcid
                        && m.len == raw.len()
                        && m.head_fp == hfp
                        && m.tail_fp == tfp
                        && e.raw.matches(raw)
                },
                &mut dropped,
            );
            lin_ref.remove_duplicates(pcid, raw);
            let (aoff, afp) = idx_lru.resolve_anchor(raw.len(), hfp, preferred_anchor);
            idx_lru.push_front(id, raw.len(), aoff, afp, dk, meta, Arc::clone(&entry));
            lin_ref.push_front(id, meta, entry);
            id
        };

        // 1. Short (< 64 B) entries, including < 8 B tiny JSON elements.
        for raw in [
            b"{}".as_slice(),
            b"{\"a\":1}".as_slice(),
            b"{\"role\":\"user\",\"content\":\"hi\"}".as_slice(),
            b"{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"ok\"}"
                .as_slice(),
        ] {
            insert_both(&mut idx_lru, &mut lin_ref, 1, raw, None);
            corpus.push((1, raw.to_vec()));
        }

        // 2a. Sibling sessions with identical head_fp, length, and 64-byte tail:
        //     `IndexedPrefixLru` rejects false positives via `anchor_fp` while
        //     still returning the exact true match as candidate #0.
        let shared_tail_sys = format!("{{\"role\":\"system\",\"content\":\"{}\"}}", "Q".repeat(96));
        let mut shared_tail_raws = Vec::new();
        for sess in 0..6usize {
            let raw = format!(
                "{shared_tail_sys},{{\"role\":\"user\",\"content\":\"sib-{sess:02}-{}\"}}",
                "T".repeat(72)
            );
            let pref = (
                shared_tail_sys.len(),
                anchor_fp64(raw.as_bytes(), shared_tail_sys.len()),
            );
            let id = insert_both(&mut idx_lru, &mut lin_ref, 1, raw.as_bytes(), Some(pref));
            shared_tail_raws.push((id, raw));
        }
        for (expected_id, raw) in &shared_tail_raws {
            let body = format!("{{\"messages\":[{raw}]}}");
            let inner_start = "{\"messages\":[".len();
            let body_head64 = Some(head_fp64(&body.as_bytes()[inner_start..inner_start + 64]));
            let mut top = TopCandidates::new();
            idx_lru.collect_candidates(
                body.as_bytes(),
                inner_start,
                1,
                body_head64,
                |_| true,
                |e| e.live.load(std::sync::atomic::Ordering::Relaxed),
                &mut top,
            );
            let (arr, cnt) = top.into_array();
            assert_eq!(cnt, 1, "anchor_fp must filter out identical-tail siblings");
            assert_eq!(arr[0].as_ref().unwrap().id, *expected_id);
        }

        // 2b. Exceed `MAX_NONZERO_ANCHORS` (12 distinct system prompt lengths > 8)
        //     so both nonzero anchors and fallback `anchor_off = 0` coexist.
        let mut session_ids = Vec::new();
        for sys_idx in 0..12usize {
            let sys = format!(
                "{{\"role\":\"system\",\"content\":\"sys-{sys_idx:02}-{}\"}}",
                "S".repeat(80 + sys_idx * 13)
            );
            let sys_end = sys.len();
            for sess in 0..6usize {
                let raw = format!(
                    "{sys},{{\"role\":\"user\",\"content\":\"session-{sys_idx:02}-{sess:02}-{}-end-{sys_idx:02}-{sess:02}\"}}",
                    "U".repeat(72)
                );
                let pref = (sys_end, anchor_fp64(raw.as_bytes(), sys_end));
                let id = insert_both(&mut idx_lru, &mut lin_ref, 1, raw.as_bytes(), Some(pref));
                session_ids.push((id, raw.clone(), Some(pref)));
                corpus.push((1, raw.into_bytes()));
            }
        }
        assert!(
            idx_lru.active_anchor_count() <= 1 + MAX_NONZERO_ANCHORS,
            "active anchors must stay bounded: {}",
            idx_lru.active_anchor_count()
        );

        // 3. Exact duplicate replacement across mismatched anchor preference (anchor 0 vs sys_end).
        let (dup_orig_id, dup_raw, _) = session_ids[0].clone();
        let dup_new_id = insert_both(&mut idx_lru, &mut lin_ref, 1, dup_raw.as_bytes(), None);
        assert_ne!(dup_orig_id, dup_new_id);
        assert!(!idx_lru.contains_id(dup_orig_id));
        assert_eq!(idx_lru.len(), lin_ref.entries.len());
        assert_eq!(idx_lru.total_bytes(), lin_ref.bytes);

        // 4. Nested prefixes of the same conversation (4+ matching lengths) + MRU promotion.
        let base_sys = format!("{{\"role\":\"system\",\"content\":\"{}\"}}", "X".repeat(96));
        let mut chain = base_sys.clone();
        let mut chain_ids = Vec::new();
        for turn in 0..6usize {
            chain.push_str(&format!(
                ",{{\"role\":\"user\",\"content\":\"turn-{turn:02}-{}\"}}",
                "T".repeat(64)
            ));
            let pref = (
                base_sys.len(),
                anchor_fp64(chain.as_bytes(), base_sys.len()),
            );
            let id = insert_both(&mut idx_lru, &mut lin_ref, 1, chain.as_bytes(), Some(pref));
            chain_ids.push(id);
            corpus.push((1, chain.as_bytes().to_vec()));
        }
        for &id in &[chain_ids[1], chain_ids[4], chain_ids[0]] {
            idx_lru.promote_by_id(id);
            lin_ref.promote_by_id(id);
        }

        // 5. Mark some entries dead, verify lookups skip dead entries identically, then sweep_dead.
        for (i, flag) in live_flags.iter().enumerate() {
            if i % 7 == 0 {
                flag.store(false, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let check_all = |idx_lru: &IndexedPrefixLru<DummyEntry, MsgMeta>,
                         lin_ref: &LinearRefCache,
                         corpus: &[(u64, Vec<u8>)]| {
            assert_eq!(idx_lru.len(), lin_ref.entries.len());
            assert_eq!(idx_lru.total_bytes(), lin_ref.bytes);
            for (pcid, raw) in corpus {
                for suffix in [
                    b"]".as_slice(),
                    b" ,{\"role\":\"user\",\"content\":\"next\"}]",
                ] {
                    let mut body = Vec::with_capacity(16 + raw.len() + suffix.len());
                    body.extend_from_slice(b"{\"messages\":[");
                    let inner_start = body.len();
                    body.extend_from_slice(raw);
                    body.extend_from_slice(suffix);
                    body.push(b'}');

                    let expected = lin_ref.candidates(&body, inner_start, *pcid);
                    let body_head64 = (body.len() - inner_start >= 64)
                        .then(|| head_fp64(&body[inner_start..inner_start + 64]));
                    let mut top = TopCandidates::new();
                    idx_lru.collect_candidates(
                        &body,
                        inner_start,
                        *pcid,
                        body_head64,
                        |_| true,
                        |e| e.live.load(std::sync::atomic::Ordering::Relaxed),
                        &mut top,
                    );
                    let (arr, cnt) = top.into_array();
                    let actual: Vec<u64> =
                        arr.into_iter().take(cnt).flatten().map(|e| e.id).collect();
                    assert_eq!(actual, expected, "candidate mismatch for len={}", raw.len());
                }
            }
        };
        check_all(&idx_lru, &lin_ref, &corpus);

        let mut swept = Vec::new();
        idx_lru.sweep_dead(
            |e| e.live.load(std::sync::atomic::Ordering::Relaxed),
            &mut swept,
        );
        lin_ref.sweep_dead();
        check_all(&idx_lru, &lin_ref, &corpus);

        // 6. Remove specific IDs + pop_lru down to empty, verifying exact LRU order.
        for &(id, _, _) in session_ids.iter().step_by(5) {
            let a = idx_lru.remove_by_id(id).map(|e| e.id);
            let b = lin_ref.remove_by_id(id).map(|e| e.id);
            assert_eq!(a, b);
        }
        check_all(&idx_lru, &lin_ref, &corpus);

        while !lin_ref.entries.is_empty() {
            let a = idx_lru.pop_lru().map(|e| e.id);
            let b = lin_ref.pop_lru().map(|e| e.id);
            assert_eq!(a, b, "LRU eviction order diverged");
        }
        assert!(idx_lru.is_empty());
        assert_eq!(idx_lru.total_bytes(), 0);
        assert_eq!(idx_lru.active_anchor_count(), 0);
    }

    #[test]
    fn dsv41_shared_system_anchor_survives_shared_system_eviction() {
        let cache = RawChatPrefixCache::new();
        let live_sys = Arc::new(SharedRenderedPrefix::test_dummy());
        let live_turn = Arc::new(SharedRenderedPrefix::test_dummy());
        let sys_handle = RawRenderHandle::Dsml {
            prefix: Arc::downgrade(&live_sys),
            msg_len: 1,
            normalise_replies: true,
        };
        let turn_handle = RawRenderHandle::Dsml {
            prefix: Arc::downgrade(&live_turn),
            msg_len: 2,
            normalise_replies: true,
        };

        let sys0 = format!(
            "{{\"role\":\"system\",\"content\":\"{}\"}}",
            "A".repeat(256)
        );
        let raw0 = format!(
            "{sys0},{{\"role\":\"user\",\"content\":\"session-zero-prompt-{}\"}}",
            "Z".repeat(96)
        );
        cache.record_messages_full(
            raw0.as_bytes(),
            2,
            42,
            HashSet::new(),
            turn_handle.clone(),
            Some(sys_handle.clone()),
        );

        // Evict `sys0` out of `shared_systems` (capacity 8) by inserting 12 distinct system prompts.
        for i in 1..=12usize {
            let other_sys = format!(
                "{{\"role\":\"system\",\"content\":\"other-{i:02}-{}\"}}",
                "B".repeat(200 + i * 7)
            );
            let other_raw = format!(
                "{other_sys},{{\"role\":\"user\",\"content\":\"other-user-{i:02}-{}\"}}",
                "Y".repeat(96)
            );
            cache.record_messages_full(
                other_raw.as_bytes(),
                2,
                42,
                HashSet::new(),
                turn_handle.clone(),
                Some(sys_handle.clone()),
            );
        }

        // Turn 1 of session 0 must STILL hit via `active_anchors` with zero false negatives.
        let probe =
            format!("{{\"messages\":[{raw0},{{\"role\":\"assistant\",\"content\":\"reply\"}}]}}");
        let inner_start = probe.find("[{\"role").unwrap() + 1;
        let (cands, count) = cache.message_candidates(probe.as_bytes(), inner_start, 42);
        assert_eq!(count, 1);
        let hit = cands[0].as_ref().unwrap();
        assert_eq!(hit.raw_inner.len(), raw0.len());
        assert!(hit.raw_inner.matches(raw0.as_bytes()));
    }

    #[test]
    fn dsv41_c512_concurrent_rwlock_readers_and_writers_parity() {
        let cache = Arc::new(RawChatPrefixCache::new());
        let live_sys = Arc::new(SharedRenderedPrefix::test_dummy());
        let live_turn = Arc::new(SharedRenderedPrefix::test_dummy());
        let sys_handle = RawRenderHandle::Dsml {
            prefix: Arc::downgrade(&live_sys),
            msg_len: 1,
            normalise_replies: true,
        };
        let turn_handle = RawRenderHandle::Dsml {
            prefix: Arc::downgrade(&live_turn),
            msg_len: 2,
            normalise_replies: true,
        };

        let shared_sys = format!(
            "{{\"role\":\"system\",\"content\":\"DSV41-coding-agent-{}\"}}",
            "S".repeat(16 * 1024)
        );
        let sys_len = shared_sys.len();
        let sessions: Arc<Vec<(Vec<u8>, Vec<u8>)>> = Arc::new(
            (0..512usize)
                .map(|i| {
                    let turn0 = format!(
                        "{shared_sys},{{\"role\":\"user\",\"content\":\"task-{i:04}-{}\"}}",
                        "U".repeat(128 + (i % 64))
                    );
                    let turn1_body = format!(
                        "{{\"messages\":[{turn0},{{\"role\":\"assistant\",\"content\":\"ok-{i:04}\"}}]}}"
                    );
                    (turn0.into_bytes(), turn1_body.into_bytes())
                })
                .collect(),
        );

        // Seed 512 sessions sharing `shared_sys`.
        for (turn0, _) in sessions.iter() {
            cache.record_messages_full(
                turn0,
                2,
                99,
                HashSet::new(),
                turn_handle.clone(),
                Some(sys_handle.clone()),
            );
        }
        assert_eq!(cache.stats().0, 512);
        {
            let guard = cache.state.read().unwrap_or_else(|e| e.into_inner());
            assert_eq!(guard.messages.active_anchor_count(), 1);
        }

        // 8 concurrent threads (4 readers + 4 read-and-continue writers).
        let barrier = Arc::new(Barrier::new(8));
        std::thread::scope(|scope| {
            for tid in 0..8usize {
                let cache = Arc::clone(&cache);
                let sessions = Arc::clone(&sessions);
                let barrier = Arc::clone(&barrier);
                let turn_handle = turn_handle.clone();
                scope.spawn(move || {
                    barrier.wait();
                    for round in 0..4usize {
                        for idx in (tid..512).step_by(8) {
                            let (turn0, body) = &sessions[idx];
                            let inner_start = "{\"messages\":[".len();
                            let (cands, count) = cache.message_candidates(body, inner_start, 99);
                            assert!(count >= 1, "thread {tid} round {round} idx {idx} missed");
                            let hit = cands[0].as_ref().unwrap();
                            assert!(
                                hit.raw_inner.len() >= sys_len,
                                "hit must be at least shared_system length"
                            );
                            assert!(hit
                                .raw_inner
                                .matches(&body[inner_start..inner_start + hit.raw_inner.len()]));
                            if tid % 2 == 0 {
                                cache.touch_mru(Some(hit.id), None);
                            } else if round == 0 && hit.raw_inner.len() == turn0.len() {
                                let ext_len = body.len() - inner_start - 2;
                                let ext_bytes = &body[inner_start..inner_start + ext_len];
                                let pref_anchor = (sys_len, anchor_fp64(ext_bytes, sys_len));
                                cache.record_messages_continued(
                                    hit.id,
                                    Arc::new(HashSet::new()),
                                    Vec::new(),
                                    hit.raw_inner.extended(&ext_bytes[turn0.len()..]),
                                    ext_bytes,
                                    head_fp64(ext_bytes),
                                    tail_fp64(ext_bytes),
                                    Some(pref_anchor),
                                    3,
                                    99,
                                    turn_handle.clone(),
                                    true,
                                );
                            }
                        }
                    }
                });
            }
        });
    }

    #[test]
    #[ignore = "DSV4.1 raw_body_cache O(1) index + RwLock release CPU A/B benchmark"]
    fn bench_dsv41_raw_body_cache_o1_index_and_rwlock_ab() {
        let shared_sys = format!(
            "{{\"role\":\"system\",\"content\":\"DeepSeek-V4.1-Flash-agent-preamble-{}\"}}",
            "S".repeat(72 * 1024)
        );
        let sys_len = shared_sys.len();
        let live = Arc::new(std::sync::atomic::AtomicBool::new(true));

        let make_sessions = |n: usize| -> Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> {
            (0..n)
                .map(|i| {
                    let t0 = format!(
                        "{shared_sys},{{\"role\":\"user\",\"content\":\"repo-task-{i:04}-{}-end-{i:04}\"}}",
                        "U".repeat(1024 + (i % 128) * 16)
                    );
                    let t1_inner = format!(
                        "{t0},{{\"role\":\"assistant\",\"content\":\"plan-{i:04}-{}\"}}",
                        "A".repeat(256)
                    );
                    let t1_body = format!("{{\"messages\":[{t1_inner}]}}");
                    (t0.into_bytes(), t1_inner.into_bytes(), t1_body.into_bytes())
                })
                .collect()
        };

        let run_single_thread_ab = |label: &str, n_sessions: usize, iters: usize| {
            let sessions = make_sessions(n_sessions);
            let inner_start = "{\"messages\":[".len();

            // Build baseline linear `Mutex<LinearRefCache>` vs optimized `RwLock<IndexedPrefixLru>`.
            let lin = Mutex::new(LinearRefCache::default());
            let idx = std::sync::RwLock::new(IndexedPrefixLru::<DummyEntry, MsgMeta>::default());
            {
                let mut lg = lin.lock().unwrap();
                let mut ig = idx.write().unwrap();
                for (i, (t0, _, _)) in sessions.iter().enumerate() {
                    let id = (i + 1) as u64;
                    let hfp = head_fp64(t0);
                    let tfp = tail_fp64(t0);
                    let t8 = tail8_of(t0);
                    let meta = MsgMeta {
                        prompt_cache_id: 7,
                        len: t0.len(),
                        head_fp: hfp,
                        tail_fp: tfp,
                        tail8: t8,
                    };
                    let entry = Arc::new(DummyEntry {
                        id,
                        raw: RawBytePrefix::from_slice(t0),
                        live: Arc::clone(&live),
                    });
                    lg.push_front(id, meta, Arc::clone(&entry));
                    let pref = Some((sys_len, anchor_fp64(t0, sys_len)));
                    let (aoff, afp) = ig.resolve_anchor(t0.len(), hfp, pref);
                    let dk = dup_bucket_key(7, t0.len(), hfp, tfp);
                    ig.push_front(id, t0.len(), aoff, afp, dk, meta, entry);
                }
            }

            // Verify 100% identical lookup results before timing.
            for (i, (_, _, body)) in sessions.iter().enumerate() {
                let expected = lin.lock().unwrap().candidates(body, inner_start, 7);
                let body_head64 = Some(head_fp64(&body[inner_start..inner_start + 64]));
                let mut top = TopCandidates::new();
                idx.read().unwrap().collect_candidates(
                    body,
                    inner_start,
                    7,
                    body_head64,
                    |_| true,
                    |e| e.live.load(std::sync::atomic::Ordering::Relaxed),
                    &mut top,
                );
                let (arr, cnt) = top.into_array();
                let actual: Vec<u64> = arr.into_iter().take(cnt).flatten().map(|e| e.id).collect();
                assert_eq!(actual, expected, "{label} session {i} parity");
                assert_eq!(actual, vec![(i + 1) as u64]);
            }

            // A: Baseline (Mutex + linear scan + Vec::remove + Vec::insert(0) per turn,
            //    using production's chunked `extended` suffix allocation).
            let suffix_256 = vec![b'x'; 256];
            let base_prefix = RawBytePrefix::from_slice(&sessions[0].0[..sys_len]);
            let mut lin_next = (n_sessions + 1) as u64;
            let t0_base = Instant::now();
            for _ in 0..iters {
                for (t0_bytes, _, body) in &sessions {
                    let hit_id = {
                        let lg = lin.lock().unwrap();
                        lg.candidates(body, inner_start, 7)[0]
                    };
                    let hfp = head_fp64(t0_bytes);
                    let tfp = tail_fp64(t0_bytes);
                    let meta = MsgMeta {
                        prompt_cache_id: 7,
                        len: t0_bytes.len(),
                        head_fp: hfp,
                        tail_fp: tfp,
                        tail8: tail8_of(t0_bytes),
                    };
                    let new_id = lin_next;
                    lin_next += 1;
                    // Simulate production `extended(suffix)` (~256 B suffix chunk) without
                    // copying the 72 KiB shared system prompt.
                    let prefix = base_prefix.extended(&t0_bytes[sys_len..]);
                    std::hint::black_box(&suffix_256);
                    let entry = Arc::new(DummyEntry {
                        id: new_id,
                        raw: prefix,
                        live: Arc::clone(&live),
                    });
                    let mut lg = lin.lock().unwrap();
                    let _ = lg.remove_by_id(hit_id);
                    lg.remove_duplicates(7, t0_bytes);
                    lg.push_front(new_id, meta, entry);
                }
            }
            let base_us = t0_base.elapsed().as_secs_f64() * 1e6 / (iters * n_sessions) as f64;

            // B: Optimized (RwLock + O(1) IndexedPrefixLru + anchor + tail8 + O(1) supersede).
            let mut idx_next = (n_sessions + 1) as u64;
            let t0_opt = Instant::now();
            for _ in 0..iters {
                for (t0_bytes, _, body) in &sessions {
                    let body_head64 = Some(head_fp64(&body[inner_start..inner_start + 64]));
                    let hit_id = {
                        let ig = idx.read().unwrap();
                        let mut top = TopCandidates::new();
                        ig.collect_candidates(
                            body,
                            inner_start,
                            7,
                            body_head64,
                            |_| true,
                            |e| e.live.load(std::sync::atomic::Ordering::Relaxed),
                            &mut top,
                        );
                        top.into_array().0[0].as_ref().unwrap().id
                    };
                    let hfp = head_fp64(t0_bytes);
                    let tfp = tail_fp64(t0_bytes);
                    let t8 = tail8_of(t0_bytes);
                    let pref = Some((sys_len, anchor_fp64(t0_bytes, sys_len)));
                    let dk = dup_bucket_key(7, t0_bytes.len(), hfp, tfp);
                    let meta = MsgMeta {
                        prompt_cache_id: 7,
                        len: t0_bytes.len(),
                        head_fp: hfp,
                        tail_fp: tfp,
                        tail8: t8,
                    };
                    let new_id = idx_next;
                    idx_next += 1;
                    let prefix = base_prefix.extended(&t0_bytes[sys_len..]);
                    let entry = Arc::new(DummyEntry {
                        id: new_id,
                        raw: prefix,
                        live: Arc::clone(&live),
                    });
                    let mut dropped = Vec::new();
                    {
                        let mut ig = idx.write().unwrap();
                        if let Some(old) = ig.remove_by_id(hit_id) {
                            dropped.push(old);
                        }
                        ig.remove_duplicates(
                            dk,
                            |m, e| {
                                m.prompt_cache_id == 7
                                    && m.len == t0_bytes.len()
                                    && m.head_fp == hfp
                                    && m.tail_fp == tfp
                                    && e.raw.matches(t0_bytes)
                            },
                            &mut dropped,
                        );
                        let (aoff, afp) = ig.resolve_anchor(t0_bytes.len(), hfp, pref);
                        ig.push_front(new_id, t0_bytes.len(), aoff, afp, dk, meta, entry);
                    }
                    drop(dropped);
                }
            }
            let opt_us = t0_opt.elapsed().as_secs_f64() * 1e6 / (iters * n_sessions) as f64;
            println!(
                "[bench] {label}: base={base_us:.2} us/turn  opt={opt_us:.2} us/turn  speedup={:.2}x",
                base_us / opt_us
            );
        };

        run_single_thread_ab(
            "C512 Chat lookup+supersede (512 x 73 KiB shared-sys)",
            512,
            4,
        );
        run_single_thread_ab(
            "C2048 Chat lookup+supersede (2048 x 73 KiB shared-sys)",
            2048,
            2,
        );

        // Workload 3: 8-thread concurrent DP4-EP4 + HTTP prep lookup burst at C512 (Mutex vs RwLock).
        {
            let sessions = Arc::new(make_sessions(512));
            let inner_start = "{\"messages\":[".len();
            let lin = Arc::new(Mutex::new(LinearRefCache::default()));
            let idx = Arc::new(std::sync::RwLock::new(IndexedPrefixLru::<
                DummyEntry,
                MsgMeta,
            >::default()));
            {
                let mut lg = lin.lock().unwrap();
                let mut ig = idx.write().unwrap();
                for (i, (t0, _, _)) in sessions.iter().enumerate() {
                    let id = (i + 1) as u64;
                    let hfp = head_fp64(t0);
                    let tfp = tail_fp64(t0);
                    let meta = MsgMeta {
                        prompt_cache_id: 7,
                        len: t0.len(),
                        head_fp: hfp,
                        tail_fp: tfp,
                        tail8: tail8_of(t0),
                    };
                    let entry = Arc::new(DummyEntry {
                        id,
                        raw: RawBytePrefix::from_slice(t0),
                        live: Arc::clone(&live),
                    });
                    lg.push_front(id, meta, Arc::clone(&entry));
                    let pref = Some((sys_len, anchor_fp64(t0, sys_len)));
                    let (aoff, afp) = ig.resolve_anchor(t0.len(), hfp, pref);
                    let dk = dup_bucket_key(7, t0.len(), hfp, tfp);
                    ig.push_front(id, t0.len(), aoff, afp, dk, meta, entry);
                }
            }

            let rounds = 8usize;
            let threads = 8usize;
            let bar = Arc::new(Barrier::new(threads));
            let t0 = Instant::now();
            std::thread::scope(|s| {
                for tid in 0..threads {
                    let lin = Arc::clone(&lin);
                    let sessions = Arc::clone(&sessions);
                    let bar = Arc::clone(&bar);
                    s.spawn(move || {
                        bar.wait();
                        let mut sum = 0u64;
                        for _ in 0..rounds {
                            for idx_i in (tid..512).step_by(threads) {
                                let body = &sessions[idx_i].2;
                                let c = lin.lock().unwrap().candidates(body, inner_start, 7);
                                sum = sum.wrapping_add(c[0]);
                            }
                        }
                        std::hint::black_box(sum);
                    });
                }
            });
            let base_wall_us = t0.elapsed().as_secs_f64() * 1e6;

            let t1 = Instant::now();
            std::thread::scope(|s| {
                for tid in 0..threads {
                    let idx = Arc::clone(&idx);
                    let sessions = Arc::clone(&sessions);
                    let bar = Arc::clone(&bar);
                    s.spawn(move || {
                        bar.wait();
                        let mut sum = 0u64;
                        for _ in 0..rounds {
                            for idx_i in (tid..512).step_by(threads) {
                                let body = &sessions[idx_i].2;
                                let body_head64 =
                                    Some(head_fp64(&body[inner_start..inner_start + 64]));
                                let mut top = TopCandidates::new();
                                idx.read().unwrap().collect_candidates(
                                    body,
                                    inner_start,
                                    7,
                                    body_head64,
                                    |_| true,
                                    |e| e.live.load(std::sync::atomic::Ordering::Relaxed),
                                    &mut top,
                                );
                                sum = sum.wrapping_add(top.into_array().0[0].as_ref().unwrap().id);
                            }
                        }
                        std::hint::black_box(sum);
                    });
                }
            });
            let opt_wall_us = t1.elapsed().as_secs_f64() * 1e6;
            println!(
                "[bench] C512 8-thread concurrent lookup (4096 lookups): base={base_wall_us:.2} us  opt={opt_wall_us:.2} us  speedup={:.2}x",
                base_wall_us / opt_wall_us
            );
        }

        // Workload 4: C1024 Responses / Messages API (anchor_off=0 distinct user head_fp) lookup+supersede.
        {
            let n_sessions = 1024usize;
            let iters = 3usize;
            let inner_start = "{\"input\":[".len();
            let sessions: Vec<(Vec<u8>, Vec<u8>)> = (0..n_sessions)
                .map(|i| {
                    let t0 = format!(
                        "{{\"role\":\"user\",\"content\":\"codex-session-{i:04}-{}-end-{i:04}\"}}",
                        "R".repeat(2048 + (i % 64) * 32)
                    );
                    let body = format!(
                        "{{\"input\":[{t0},{{\"role\":\"assistant\",\"content\":\"done\"}}]}}"
                    );
                    (t0.into_bytes(), body.into_bytes())
                })
                .collect();
            let lin = Mutex::new(LinearRefCache::default());
            let idx = std::sync::RwLock::new(IndexedPrefixLru::<DummyEntry, MsgMeta>::default());
            {
                let mut lg = lin.lock().unwrap();
                let mut ig = idx.write().unwrap();
                for (i, (t0, _)) in sessions.iter().enumerate() {
                    let id = (i + 1) as u64;
                    let hfp = head_fp64(t0);
                    let tfp = tail_fp64(t0);
                    let meta = MsgMeta {
                        prompt_cache_id: 11,
                        len: t0.len(),
                        head_fp: hfp,
                        tail_fp: tfp,
                        tail8: tail8_of(t0),
                    };
                    let entry = Arc::new(DummyEntry {
                        id,
                        raw: RawBytePrefix::from_slice(t0),
                        live: Arc::clone(&live),
                    });
                    lg.push_front(id, meta, Arc::clone(&entry));
                    let (aoff, afp) = ig.resolve_anchor(t0.len(), hfp, None);
                    let dk = dup_bucket_key(11, t0.len(), hfp, tfp);
                    ig.push_front(id, t0.len(), aoff, afp, dk, meta, entry);
                }
            }
            let mut lin_next = (n_sessions + 1) as u64;
            let t0 = Instant::now();
            for _ in 0..iters {
                for (t0_bytes, body) in &sessions {
                    let hit_id = lin.lock().unwrap().candidates(body, inner_start, 11)[0];
                    let hfp = head_fp64(t0_bytes);
                    let tfp = tail_fp64(t0_bytes);
                    let meta = MsgMeta {
                        prompt_cache_id: 11,
                        len: t0_bytes.len(),
                        head_fp: hfp,
                        tail_fp: tfp,
                        tail8: tail8_of(t0_bytes),
                    };
                    let new_id = lin_next;
                    lin_next += 1;
                    let entry = Arc::new(DummyEntry {
                        id: new_id,
                        raw: RawBytePrefix::from_slice(t0_bytes),
                        live: Arc::clone(&live),
                    });
                    let mut lg = lin.lock().unwrap();
                    let _ = lg.remove_by_id(hit_id);
                    lg.remove_duplicates(11, t0_bytes);
                    lg.push_front(new_id, meta, entry);
                }
            }
            let base_us = t0.elapsed().as_secs_f64() * 1e6 / (iters * n_sessions) as f64;

            let mut idx_next = (n_sessions + 1) as u64;
            let t1 = Instant::now();
            for _ in 0..iters {
                for (t0_bytes, body) in &sessions {
                    let body_head64 = Some(head_fp64(&body[inner_start..inner_start + 64]));
                    let hit_id = {
                        let ig = idx.read().unwrap();
                        let mut top = TopCandidates::new();
                        ig.collect_candidates(
                            body,
                            inner_start,
                            11,
                            body_head64,
                            |_| true,
                            |e| e.live.load(std::sync::atomic::Ordering::Relaxed),
                            &mut top,
                        );
                        top.into_array().0[0].as_ref().unwrap().id
                    };
                    let hfp = head_fp64(t0_bytes);
                    let tfp = tail_fp64(t0_bytes);
                    let dk = dup_bucket_key(11, t0_bytes.len(), hfp, tfp);
                    let meta = MsgMeta {
                        prompt_cache_id: 11,
                        len: t0_bytes.len(),
                        head_fp: hfp,
                        tail_fp: tfp,
                        tail8: tail8_of(t0_bytes),
                    };
                    let new_id = idx_next;
                    idx_next += 1;
                    let entry = Arc::new(DummyEntry {
                        id: new_id,
                        raw: RawBytePrefix::from_slice(t0_bytes),
                        live: Arc::clone(&live),
                    });
                    let mut dropped = Vec::new();
                    {
                        let mut ig = idx.write().unwrap();
                        if let Some(old) = ig.remove_by_id(hit_id) {
                            dropped.push(old);
                        }
                        ig.remove_duplicates(
                            dk,
                            |m, e| {
                                m.prompt_cache_id == 11
                                    && m.len == t0_bytes.len()
                                    && m.head_fp == hfp
                                    && m.tail_fp == tfp
                                    && e.raw.matches(t0_bytes)
                            },
                            &mut dropped,
                        );
                        let (aoff, afp) = ig.resolve_anchor(t0_bytes.len(), hfp, None);
                        ig.push_front(new_id, t0_bytes.len(), aoff, afp, dk, meta, entry);
                    }
                    drop(dropped);
                }
            }
            let opt_us = t1.elapsed().as_secs_f64() * 1e6 / (iters * n_sessions) as f64;
            println!(
                "[bench] C1024 Responses/Messages lookup+supersede (1024 sessions): base={base_us:.2} us/turn  opt={opt_us:.2} us/turn  speedup={:.2}x",
                base_us / opt_us
            );
        }

        // Workload 5: Full `RawChatPrefixCache` end-to-end 8-thread Turn-0 burst hitting `shared_systems`
        // + `touch_mru(None, Some(tool_id))` over 512 warm multi-turn sessions.
        {
            let cache = Arc::new(RawChatPrefixCache::new());
            let live_sys = Arc::new(SharedRenderedPrefix::test_dummy());
            let live_turn = Arc::new(SharedRenderedPrefix::test_dummy());
            let sys_h = RawRenderHandle::Dsml {
                prefix: Arc::downgrade(&live_sys),
                msg_len: 1,
                normalise_replies: true,
            };
            let turn_h = RawRenderHandle::Dsml {
                prefix: Arc::downgrade(&live_turn),
                msg_len: 2,
                normalise_replies: true,
            };
            let sessions = make_sessions(512);
            for (t0, _, _) in &sessions {
                cache.record_messages_full(
                    t0,
                    2,
                    55,
                    HashSet::new(),
                    turn_h.clone(),
                    Some(sys_h.clone()),
                );
            }
            // Build 512 brand-new Turn-0 arrivals sharing `shared_sys` (must hit `shared_systems` cleanly).
            let new_turn0: Arc<Vec<Vec<u8>>> = Arc::new(
                (0..512usize)
                    .map(|i| {
                        format!(
                            "{{\"messages\":[{shared_sys},{{\"role\":\"user\",\"content\":\"brand-new-{i:04}-{}\"}}]}}",
                            "N".repeat(256)
                        )
                        .into_bytes()
                    })
                    .collect(),
            );
            let inner_start = "{\"messages\":[".len();
            let bar = Arc::new(Barrier::new(8));
            let t0 = Instant::now();
            std::thread::scope(|s| {
                for tid in 0..8usize {
                    let cache = Arc::clone(&cache);
                    let new_turn0 = Arc::clone(&new_turn0);
                    let bar = Arc::clone(&bar);
                    s.spawn(move || {
                        bar.wait();
                        for _ in 0..8 {
                            for idx_i in (tid..512).step_by(8) {
                                let body = &new_turn0[idx_i];
                                let (cands, cnt) = cache.message_candidates(body, inner_start, 55);
                                assert_eq!(cnt, 1);
                                let hit: &Arc<RawMessagesEntry> = cands[0].as_ref().unwrap();
                                assert_eq!(hit.raw_inner.len(), sys_len);
                            }
                        }
                    });
                }
            });
            let turn0_wall_us = t0.elapsed().as_secs_f64() * 1e6;
            println!(
                "[bench] C512 8-thread Turn-0 shared-system burst (4096 lookups over 512 warm sessions): wall={turn0_wall_us:.2} us ({:.2} us/lookup)",
                turn0_wall_us / 4096.0
            );
        }
    }

    /// Reference 2-tier SLRU model built on two simple `Vec`s (`prob`, `prot`)
    /// to verify every invariant of [`IndexedPrefixLru`] under randomized mixes
    /// of cold inserts, protected continuations, promotions, cap demotions,
    /// removals, duplicate replacements, dead-handle sweeps, and evictions.
    #[test]
    fn slru_matches_two_tier_reference_oracle_under_randomized_operations() {
        const CAP_ENTRIES: usize = 24;
        const CAP_BYTES: usize = 24 * 128;

        struct RefSlot {
            id: u64,
            raw: Vec<u8>,
            bytes: usize,
            live: Arc<std::sync::atomic::AtomicBool>,
        }
        #[derive(Default)]
        struct RefSlru {
            prob: Vec<RefSlot>,
            prot: Vec<RefSlot>,
            prob_bytes: usize,
            prot_bytes: usize,
        }
        impl RefSlru {
            fn len(&self) -> usize {
                self.prob.len() + self.prot.len()
            }
            fn total_bytes(&self) -> usize {
                self.prob_bytes + self.prot_bytes
            }
            fn enforce_prot_cap(&mut self, max_entries: usize, max_bytes: usize) {
                let pe = if max_entries == 0 {
                    0
                } else {
                    (max_entries * 3 / 4).max(1)
                };
                let pb = max_bytes * 3 / 4;
                while !self.prot.is_empty()
                    && ((pe == 0 && !self.prot.is_empty())
                        || (self.prot.len() > 1 && (self.prot.len() > pe || self.prot_bytes > pb)))
                {
                    let v = self.prot.pop().unwrap();
                    self.prot_bytes -= v.bytes;
                    self.prob_bytes += v.bytes;
                    self.prob.insert(0, v);
                }
            }
            fn remove_by_id(&mut self, id: u64) -> Option<u64> {
                if let Some(pos) = self.prob.iter().position(|s| s.id == id) {
                    let s = self.prob.remove(pos);
                    self.prob_bytes -= s.bytes;
                    return Some(s.id);
                }
                if let Some(pos) = self.prot.iter().position(|s| s.id == id) {
                    let s = self.prot.remove(pos);
                    self.prot_bytes -= s.bytes;
                    return Some(s.id);
                }
                None
            }
            fn remove_dups(&mut self, raw: &[u8]) {
                self.prob.retain(|s| {
                    let keep = s.raw.as_slice() != raw;
                    if !keep {
                        self.prob_bytes -= s.bytes;
                    }
                    keep
                });
                self.prot.retain(|s| {
                    let keep = s.raw.as_slice() != raw;
                    if !keep {
                        self.prot_bytes -= s.bytes;
                    }
                    keep
                });
            }
            fn pop_lru(&mut self) -> Option<u64> {
                if let Some(s) = self.prob.pop() {
                    self.prob_bytes -= s.bytes;
                    return Some(s.id);
                }
                if let Some(s) = self.prot.pop() {
                    self.prot_bytes -= s.bytes;
                    return Some(s.id);
                }
                None
            }
            fn promote(&mut self, id: u64, max_entries: usize, max_bytes: usize) {
                if let Some(pos) = self.prot.iter().position(|s| s.id == id) {
                    if pos != 0 {
                        self.prot[..=pos].rotate_right(1);
                    }
                    return;
                }
                if let Some(pos) = self.prob.iter().position(|s| s.id == id) {
                    let s = self.prob.remove(pos);
                    self.prob_bytes -= s.bytes;
                    self.prot_bytes += s.bytes;
                    self.prot.insert(0, s);
                    self.enforce_prot_cap(max_entries, max_bytes);
                }
            }
            fn sweep_dead(&mut self) {
                self.prob.retain(|s| {
                    let keep = s.live.load(std::sync::atomic::Ordering::Relaxed);
                    if !keep {
                        self.prob_bytes -= s.bytes;
                    }
                    keep
                });
                self.prot.retain(|s| {
                    let keep = s.live.load(std::sync::atomic::Ordering::Relaxed);
                    if !keep {
                        self.prot_bytes -= s.bytes;
                    }
                    keep
                });
            }
        }

        let mut slru: IndexedPrefixLru<DummyEntry, MsgMeta> = IndexedPrefixLru::default();
        let mut oracle = RefSlru::default();
        let mut live_flags: Vec<(u64, Arc<std::sync::atomic::AtomicBool>)> = Vec::new();
        let mut next_id = 1u64;
        let mut rng = 0x5EED_CAFE_1234_9876u64;
        let next_rng = |state: &mut u64| -> u64 {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *state >> 16
        };

        for step in 0..2_000usize {
            let op = next_rng(&mut rng) % 10;
            match op {
                0..=4 => {
                    // Cold insert (probationary) or multi-turn continuation (protected).
                    let protected = op >= 3;
                    let key_bucket = (next_rng(&mut rng) % 48) as usize;
                    let pad = 32 + ((next_rng(&mut rng) % 160) as usize);
                    let raw = format!(
                        "{{\"role\":\"user\",\"content\":\"k{key_bucket:02}-{}\"}}",
                        "X".repeat(pad)
                    )
                    .into_bytes();
                    let bytes = raw.len();
                    let hfp = head_fp64(&raw);
                    let tfp = tail_fp64(&raw);
                    let t8 = tail8_of(&raw);
                    let dk = dup_bucket_key(1, bytes, hfp, tfp);
                    let mut dropped = Vec::new();
                    slru.remove_duplicates(
                        dk,
                        |m, e| {
                            m.prompt_cache_id == 1
                                && m.len == bytes
                                && m.head_fp == hfp
                                && m.tail_fp == tfp
                                && e.raw.matches(&raw)
                        },
                        &mut dropped,
                    );
                    oracle.remove_dups(&raw);

                    while slru.len() >= CAP_ENTRIES
                        || (slru.total_bytes().saturating_add(bytes) > CAP_BYTES
                            && !slru.is_empty())
                    {
                        let a = slru.pop_lru().map(|e| e.id);
                        let b = oracle.pop_lru();
                        assert_eq!(a, b, "step {step}: eviction victim mismatch");
                    }

                    let id = next_id;
                    next_id += 1;
                    let live = Arc::new(std::sync::atomic::AtomicBool::new(true));
                    live_flags.push((id, Arc::clone(&live)));
                    let (aoff, afp) = slru.resolve_anchor(bytes, hfp, None);
                    let meta = MsgMeta {
                        prompt_cache_id: 1,
                        len: bytes,
                        head_fp: hfp,
                        tail_fp: tfp,
                        tail8: t8,
                    };
                    let entry = Arc::new(DummyEntry {
                        id,
                        raw: RawBytePrefix::from_slice(&raw),
                        live: Arc::clone(&live),
                    });
                    if protected {
                        slru.push_front_protected(
                            id,
                            bytes,
                            aoff,
                            afp,
                            dk,
                            meta,
                            entry,
                            CAP_ENTRIES,
                            CAP_BYTES,
                        );
                        oracle.prot_bytes += bytes;
                        oracle.prot.insert(
                            0,
                            RefSlot {
                                id,
                                raw,
                                bytes,
                                live,
                            },
                        );
                        oracle.enforce_prot_cap(CAP_ENTRIES, CAP_BYTES);
                    } else {
                        slru.push_front(id, bytes, aoff, afp, dk, meta, entry);
                        oracle.prob_bytes += bytes;
                        oracle.prob.insert(
                            0,
                            RefSlot {
                                id,
                                raw,
                                bytes,
                                live,
                            },
                        );
                    }
                }
                5..=7 => {
                    // Promote a live entry (probationary -> protected, or protected -> head).
                    if !live_flags.is_empty() {
                        let pick = (next_rng(&mut rng) as usize) % live_flags.len();
                        let id = live_flags[pick].0;
                        let is_head_oracle = oracle.prot.first().is_some_and(|s| s.id == id);
                        assert_eq!(
                            slru.is_head_id(id),
                            is_head_oracle,
                            "step {step}: is_head_id"
                        );
                        slru.promote_by_id_with_cap(id, CAP_ENTRIES, CAP_BYTES);
                        oracle.promote(id, CAP_ENTRIES, CAP_BYTES);
                    }
                }
                8 => {
                    // Remove by ID.
                    if !live_flags.is_empty() {
                        let pick = (next_rng(&mut rng) as usize) % live_flags.len();
                        let id = live_flags[pick].0;
                        let a = slru.remove_by_id(id).map(|e| e.id);
                        let b = oracle.remove_by_id(id);
                        assert_eq!(a, b, "step {step}: remove_by_id mismatch");
                    }
                }
                _ => {
                    // Kill one handle and sweep dead entries.
                    if !live_flags.is_empty() {
                        let pick = (next_rng(&mut rng) as usize) % live_flags.len();
                        live_flags[pick]
                            .1
                            .store(false, std::sync::atomic::Ordering::Relaxed);
                        let mut dropped = Vec::new();
                        slru.sweep_dead(
                            |e| e.live.load(std::sync::atomic::Ordering::Relaxed),
                            &mut dropped,
                        );
                        oracle.sweep_dead();
                    }
                }
            }

            let (prot_ids, prob_ids) = slru.assert_chains_valid();
            let oracle_prot_ids: Vec<u64> = oracle.prot.iter().map(|s| s.id).collect();
            let oracle_prob_ids: Vec<u64> = oracle.prob.iter().map(|s| s.id).collect();
            assert_eq!(prot_ids, oracle_prot_ids, "step {step}: prot chain order");
            assert_eq!(prob_ids, oracle_prob_ids, "step {step}: prob chain order");
            assert_eq!(slru.len(), oracle.len(), "step {step}: len");
            assert_eq!(
                slru.protected_len(),
                oracle.prot.len(),
                "step {step}: protected_len"
            );
            assert_eq!(
                slru.probationary_len(),
                oracle.prob.len(),
                "step {step}: probationary_len"
            );
            assert_eq!(
                slru.total_bytes(),
                oracle.total_bytes(),
                "step {step}: total_bytes"
            );
        }

        // Drain via pop_lru and assert exact tail-to-head parity.
        while oracle.len() > 0 {
            assert_eq!(slru.pop_lru().map(|e| e.id), oracle.pop_lru());
        }
        assert!(slru.is_empty());
        assert_eq!(slru.total_bytes(), 0);
        assert_eq!(slru.active_anchor_count(), 0);
    }

    #[test]
    fn slru_preserves_returning_continuations_under_continuous_cold_churn() {
        const CAP: usize = 256;
        const MAX_BYTES: usize = 64 * 1024 * 1024;
        const WARM: usize = 128;
        const COLD_CHURN: usize = 2_048;

        let live = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let mut slru: IndexedPrefixLru<DummyEntry, MsgMeta> = IndexedPrefixLru::default();
        let mut plain_lru = LinearRefCache::default();
        let mut warm_ids = Vec::with_capacity(WARM);

        // 1. Admit 128 returning multi-turn sessions (entered via continuation / protected).
        for s in 0..WARM {
            let raw = format!(
                "{{\"role\":\"user\",\"content\":\"warm-session-{s:04}-{}\"}}",
                "W".repeat(96)
            )
            .into_bytes();
            let id = (s + 1) as u64;
            let hfp = head_fp64(&raw);
            let tfp = tail_fp64(&raw);
            let t8 = tail8_of(&raw);
            let dk = dup_bucket_key(1, raw.len(), hfp, tfp);
            let meta = MsgMeta {
                prompt_cache_id: 1,
                len: raw.len(),
                head_fp: hfp,
                tail_fp: tfp,
                tail8: t8,
            };
            let entry = Arc::new(DummyEntry {
                id,
                raw: RawBytePrefix::from_slice(&raw),
                live: Arc::clone(&live),
            });
            let (aoff, afp) = slru.resolve_anchor(raw.len(), hfp, None);
            slru.push_front_protected(
                id,
                raw.len(),
                aoff,
                afp,
                dk,
                meta,
                Arc::clone(&entry),
                CAP,
                MAX_BYTES,
            );
            plain_lru.push_front(id, meta, entry);
            warm_ids.push(id);
        }

        // 2. Stream 2,048 unique one-shot cold arrivals (8x cache capacity).
        for c in 0..COLD_CHURN {
            let raw = format!(
                "{{\"role\":\"user\",\"content\":\"cold-oneshot-{c:06}-{}\"}}",
                "C".repeat(96)
            )
            .into_bytes();
            let id = (WARM + c + 1) as u64;
            let hfp = head_fp64(&raw);
            let tfp = tail_fp64(&raw);
            let t8 = tail8_of(&raw);
            let dk = dup_bucket_key(1, raw.len(), hfp, tfp);
            let meta = MsgMeta {
                prompt_cache_id: 1,
                len: raw.len(),
                head_fp: hfp,
                tail_fp: tfp,
                tail8: t8,
            };
            let entry = Arc::new(DummyEntry {
                id,
                raw: RawBytePrefix::from_slice(&raw),
                live: Arc::clone(&live),
            });
            while slru.len() >= CAP {
                let _ = slru.pop_lru();
            }
            let (aoff, afp) = slru.resolve_anchor(raw.len(), hfp, None);
            slru.push_front(id, raw.len(), aoff, afp, dk, meta, Arc::clone(&entry));

            while plain_lru.entries.len() >= CAP {
                let _ = plain_lru.pop_lru();
            }
            plain_lru.push_front(id, meta, entry);
        }

        let slru_survived = warm_ids.iter().filter(|&&id| slru.contains_id(id)).count();
        let lru_survived = warm_ids
            .iter()
            .filter(|&&id| plain_lru.ids.contains(&id))
            .count();
        assert_eq!(
            slru_survived, WARM,
            "SLRU must retain 100% of active protected continuations under continuous cold churn"
        );
        assert_eq!(
            lru_survived, 0,
            "single-list LRU loses every warm session once cold churn exceeds capacity"
        );
        let _ = slru.assert_chains_valid();

        // 3. Verify the 75% protected cap demotes stale protected entries so new
        //    multi-turn sessions can replace retired ones without ossification.
        let mut next_id = (WARM + COLD_CHURN + 1) as u64;
        for s in 0..256usize {
            let raw = format!(
                "{{\"role\":\"user\",\"content\":\"new-warm-{s:04}-{}\"}}",
                "N".repeat(96)
            )
            .into_bytes();
            let id = next_id;
            next_id += 1;
            let hfp = head_fp64(&raw);
            let tfp = tail_fp64(&raw);
            let t8 = tail8_of(&raw);
            let dk = dup_bucket_key(1, raw.len(), hfp, tfp);
            let meta = MsgMeta {
                prompt_cache_id: 1,
                len: raw.len(),
                head_fp: hfp,
                tail_fp: tfp,
                tail8: t8,
            };
            let entry = Arc::new(DummyEntry {
                id,
                raw: RawBytePrefix::from_slice(&raw),
                live: Arc::clone(&live),
            });
            while slru.len() >= CAP {
                let _ = slru.pop_lru();
            }
            let (aoff, afp) = slru.resolve_anchor(raw.len(), hfp, None);
            slru.push_front_protected(id, raw.len(), aoff, afp, dk, meta, entry, CAP, MAX_BYTES);
        }
        assert!(
            slru.protected_len() <= CAP * 3 / 4,
            "protected tier must remain capped at 75% ({} <= {})",
            slru.protected_len(),
            CAP * 3 / 4
        );
        assert!(
            !slru.contains_id(warm_ids[0]),
            "stale protected sessions must demote and evict once newer continuations fill the 75% tier"
        );
        let _ = slru.assert_chains_valid();
    }

    #[test]
    fn slru_small_caps_one_through_three_preserve_protection() {
        const MAX_BYTES: usize = 64 * 1024;
        let live = Arc::new(std::sync::atomic::AtomicBool::new(true));

        let make_slot = |id: u64, label: &str| {
            let raw = format!("{{\"role\":\"user\",\"content\":\"{label}-{id:04}\"}}").into_bytes();
            let hfp = head_fp64(&raw);
            let tfp = tail_fp64(&raw);
            let t8 = tail8_of(&raw);
            let dk = dup_bucket_key(1, raw.len(), hfp, tfp);
            let meta = MsgMeta {
                prompt_cache_id: 1,
                len: raw.len(),
                head_fp: hfp,
                tail_fp: tfp,
                tail8: t8,
            };
            let entry = Arc::new(DummyEntry {
                id,
                raw: RawBytePrefix::from_slice(&raw),
                live: Arc::clone(&live),
            });
            (raw, hfp, dk, meta, entry)
        };

        for cap in [1usize, 2, 3] {
            let mut slru: IndexedPrefixLru<DummyEntry, MsgMeta> = IndexedPrefixLru::default();

            // 1. `push_front_protected` retains protection even when `cap * 3 / 4 == 0` (`cap == 1`).
            let (raw1, hfp1, dk1, meta1, entry1) = make_slot(1, "warm-push");
            let (aoff1, afp1) = slru.resolve_anchor(raw1.len(), hfp1, None);
            slru.push_front_protected(
                1,
                raw1.len(),
                aoff1,
                afp1,
                dk1,
                meta1,
                entry1,
                cap,
                MAX_BYTES,
            );
            assert_eq!(
                slru.protected_len(),
                1,
                "cap={cap}: push_front_protected must keep entry protected"
            );
            let _ = slru.assert_chains_valid();

            // 2. Promoting a probationary entry via `promote_by_id_with_cap` keeps it protected.
            let mut slru2: IndexedPrefixLru<DummyEntry, MsgMeta> = IndexedPrefixLru::default();
            let (raw2, hfp2, dk2, meta2, entry2) = make_slot(2, "warm-promote");
            let (aoff2, afp2) = slru2.resolve_anchor(raw2.len(), hfp2, None);
            slru2.push_front(2, raw2.len(), aoff2, afp2, dk2, meta2, entry2);
            slru2.promote_by_id_with_cap(2, cap, MAX_BYTES);
            assert_eq!(
                slru2.protected_len(),
                1,
                "cap={cap}: promote_by_id_with_cap must keep entry protected"
            );

            // For cap >= 2, cold churn rotates only in the probationary tier.
            if cap >= 2 {
                for c in 0..8u64 {
                    while slru2.len() >= cap {
                        let _ = slru2.pop_lru();
                    }
                    let id = 100 + c;
                    let (rawc, hfpc, dkc, metac, entryc) = make_slot(id, "cold");
                    let (aoffc, afpc) = slru2.resolve_anchor(rawc.len(), hfpc, None);
                    slru2.push_front(id, rawc.len(), aoffc, afpc, dkc, metac, entryc);
                }
                assert!(
                    slru2.contains_id(2),
                    "cap={cap}: promoted entry must survive cold churn"
                );
                assert_eq!(slru2.protected_len(), 1);
            }
            let _ = slru2.assert_chains_valid();
        }
    }

    #[test]
    #[ignore = "CPU release microbenchmark: single-list LRU vs 2-tier SLRU continuous cold-arrival churn"]
    fn bench_slru_vs_lru_continuous_cold_churn() {
        const CAP: usize = 4096;
        const MAX_BYTES: usize = 1024 * 1024 * 1024;
        const CHURN_BURST: usize = 10_000;

        let live = Arc::new(std::sync::atomic::AtomicBool::new(true));
        for warm_sessions in [1024usize, 2048, 3072] {
            let mut slru: IndexedPrefixLru<DummyEntry, MsgMeta> = IndexedPrefixLru::default();
            let mut lru: IndexedPrefixLru<DummyEntry, MsgMeta> = IndexedPrefixLru::default();
            let mut warm_ids = Vec::with_capacity(warm_sessions);

            for s in 0..warm_sessions {
                let raw = format!(
                    "{{\"role\":\"user\",\"content\":\"returning-user-{s:05}-{}\"}}",
                    "R".repeat(128)
                )
                .into_bytes();
                let id = (s + 1) as u64;
                let hfp = head_fp64(&raw);
                let tfp = tail_fp64(&raw);
                let t8 = tail8_of(&raw);
                let dk = dup_bucket_key(1, raw.len(), hfp, tfp);
                let meta = MsgMeta {
                    prompt_cache_id: 1,
                    len: raw.len(),
                    head_fp: hfp,
                    tail_fp: tfp,
                    tail8: t8,
                };
                let entry = Arc::new(DummyEntry {
                    id,
                    raw: RawBytePrefix::from_slice(&raw),
                    live: Arc::clone(&live),
                });
                let (aoff_s, afp_s) = slru.resolve_anchor(raw.len(), hfp, None);
                slru.push_front_protected(
                    id,
                    raw.len(),
                    aoff_s,
                    afp_s,
                    dk,
                    meta,
                    Arc::clone(&entry),
                    CAP,
                    MAX_BYTES,
                );
                let (aoff_l, afp_l) = lru.resolve_anchor(raw.len(), hfp, None);
                lru.push_front(id, raw.len(), aoff_l, afp_l, dk, meta, entry);
                warm_ids.push(id);
            }

            let cold_payloads: Vec<(u64, Vec<u8>, MsgMeta, u64)> = (0..CHURN_BURST)
                .map(|c| {
                    let raw = format!(
                        "{{\"role\":\"user\",\"content\":\"cold-arrival-{c:06}-{}\"}}",
                        "C".repeat(128)
                    )
                    .into_bytes();
                    let hfp = head_fp64(&raw);
                    let tfp = tail_fp64(&raw);
                    let t8 = tail8_of(&raw);
                    let dk = dup_bucket_key(1, raw.len(), hfp, tfp);
                    let meta = MsgMeta {
                        prompt_cache_id: 1,
                        len: raw.len(),
                        head_fp: hfp,
                        tail_fp: tfp,
                        tail8: t8,
                    };
                    ((warm_sessions + c + 1) as u64, raw, meta, dk)
                })
                .collect();

            let t_lru = Instant::now();
            for (id, raw, meta, dk) in &cold_payloads {
                while lru.len() >= CAP {
                    let _ = lru.pop_lru();
                }
                let (aoff, afp) = lru.resolve_anchor(raw.len(), meta.head_fp, None);
                let entry = Arc::new(DummyEntry {
                    id: *id,
                    raw: RawBytePrefix::from_slice(raw),
                    live: Arc::clone(&live),
                });
                lru.push_front(*id, raw.len(), aoff, afp, *dk, *meta, entry);
            }
            let lru_us = t_lru.elapsed().as_secs_f64() * 1e6 / CHURN_BURST as f64;

            let t_slru = Instant::now();
            for (id, raw, meta, dk) in &cold_payloads {
                while slru.len() >= CAP {
                    let _ = slru.pop_lru();
                }
                let (aoff, afp) = slru.resolve_anchor(raw.len(), meta.head_fp, None);
                let entry = Arc::new(DummyEntry {
                    id: *id,
                    raw: RawBytePrefix::from_slice(raw),
                    live: Arc::clone(&live),
                });
                slru.push_front(*id, raw.len(), aoff, afp, *dk, *meta, entry);
            }
            let slru_us = t_slru.elapsed().as_secs_f64() * 1e6 / CHURN_BURST as f64;

            let lru_survived = warm_ids.iter().filter(|&&id| lru.contains_id(id)).count();
            let slru_survived = warm_ids.iter().filter(|&&id| slru.contains_id(id)).count();
            assert_eq!(slru_survived, warm_sessions);
            assert_eq!(lru_survived, 0);
            println!(
                "EMBER_BENCH_SLRU_CHURN cap={CAP} warm_sessions={warm_sessions} churn={CHURN_BURST} \
                 lru_retained={lru_survived}/{warm_sessions} slru_retained={slru_survived}/{warm_sessions} \
                 lru_us_per_insert={lru_us:.3} slru_us_per_insert={slru_us:.3}"
            );
        }
    }

    #[test]
    fn slot_bucket_o1_remove_matches_oracle_under_heavy_collision_bucket() {
        let mut idx = IndexedPrefixLru::<DummyEntry, MsgMeta>::default();
        let mut oracle = LinearRefCache::default();
        let shared_head = format!("{{\"role\":\"system\",\"content\":\"{}\"}}", "X".repeat(96));
        let mut live_flags = Vec::new();
        let mut next_id = 1u64;

        // 1. Insert 256 entries colliding in the same `by_anchor` bucket (anchor_off = 0).
        let mut anchor_ids = Vec::new();
        for i in 0..256usize {
            let raw = format!("{shared_head},{{\"role\":\"user\",\"content\":\"u-{i:04}\"}}")
                .into_bytes();
            let id = next_id;
            next_id += 1;
            let live = Arc::new(std::sync::atomic::AtomicBool::new(true));
            live_flags.push((id, Arc::clone(&live)));
            let hfp = head_fp64(&raw);
            let tfp = tail_fp64(&raw);
            let t8 = tail8_of(&raw);
            let meta = MsgMeta {
                prompt_cache_id: 1,
                len: raw.len(),
                head_fp: hfp,
                tail_fp: tfp,
                tail8: t8,
            };
            let dk = dup_bucket_key(1, raw.len(), hfp, tfp);
            let entry = Arc::new(DummyEntry {
                id,
                raw: RawBytePrefix::from_slice(&raw),
                live,
            });
            oracle.push_front(id, meta, Arc::clone(&entry));
            idx.push_front_with_expiry(id, raw.len(), 0, hfp, dk, meta, entry, i % 2 == 0);
            anchor_ids.push(id);
        }

        // 2. Insert 32 entries sharing identical `dup_key` (by_dup Many -> One -> empty).
        let dup_raw =
            format!("{shared_head},{{\"role\":\"user\",\"content\":\"dup-payload\"}}").into_bytes();
        let dup_hfp = head_fp64(&dup_raw);
        let dup_tfp = tail_fp64(&dup_raw);
        let dup_t8 = tail8_of(&dup_raw);
        let dup_k = dup_bucket_key(1, dup_raw.len(), dup_hfp, dup_tfp);
        let mut dup_ids = Vec::new();
        for _ in 0..32usize {
            let id = next_id;
            next_id += 1;
            let live = Arc::new(std::sync::atomic::AtomicBool::new(true));
            live_flags.push((id, Arc::clone(&live)));
            let meta = MsgMeta {
                prompt_cache_id: 1,
                len: dup_raw.len(),
                head_fp: dup_hfp,
                tail_fp: dup_tfp,
                tail8: dup_t8,
            };
            let entry = Arc::new(DummyEntry {
                id,
                raw: RawBytePrefix::from_slice(&dup_raw),
                live,
            });
            oracle.push_front(id, meta, Arc::clone(&entry));
            idx.push_front_with_expiry(id, dup_raw.len(), 0, dup_hfp, dup_k, meta, entry, true);
            dup_ids.push(id);
        }

        // 3. Insert 32 short (< 64B) entries in `short_slots`.
        let mut short_ids = Vec::new();
        for i in 0..32usize {
            let raw = format!("{{\"role\":\"u\",\"c\":\"{i:02}\"}}").into_bytes();
            assert!(raw.len() < 64);
            let id = next_id;
            next_id += 1;
            let live = Arc::new(std::sync::atomic::AtomicBool::new(true));
            live_flags.push((id, Arc::clone(&live)));
            let hfp = head_fp64(&raw);
            let tfp = tail_fp64(&raw);
            let t8 = tail8_of(&raw);
            let meta = MsgMeta {
                prompt_cache_id: 1,
                len: raw.len(),
                head_fp: hfp,
                tail_fp: tfp,
                tail8: t8,
            };
            let dk = dup_bucket_key(1, raw.len(), hfp, tfp);
            let entry = Arc::new(DummyEntry {
                id,
                raw: RawBytePrefix::from_slice(&raw),
                live,
            });
            oracle.push_front(id, meta, Arc::clone(&entry));
            idx.push_front_with_expiry(id, raw.len(), SHORT_ANCHOR, 0, dk, meta, entry, i % 3 == 0);
            short_ids.push(id);
        }
        let _ = idx.assert_chains_valid();

        // Remove interleaved middle, head, tail across all three structures.
        for &id in anchor_ids
            .iter()
            .step_by(3)
            .chain(dup_ids.iter().step_by(2))
            .chain(short_ids.iter().step_by(2))
        {
            assert_eq!(
                idx.remove_by_id(id).map(|e| e.id),
                oracle.remove_by_id(id).map(|e| e.id)
            );
            let _ = idx.assert_chains_valid();
        }

        // Collapse remaining `by_dup` entries via `remove_duplicates`.
        let mut dropped = Vec::new();
        idx.remove_duplicates(dup_k, |_, e| e.raw.matches(&dup_raw), &mut dropped);
        assert_eq!(dropped.len(), 16);
        for d in &dropped {
            assert!(oracle.remove_by_id(d.id).is_some());
        }
        let _ = idx.assert_chains_valid();

        // Expire some entries and run `sweep_dead`.
        for (idx_f, (id, flag)) in live_flags.iter().enumerate() {
            if idx_f % 5 == 0 {
                flag.store(false, std::sync::atomic::Ordering::Relaxed);
                let _ = id;
            }
        }
        let mut swept = Vec::new();
        let reclaimed = idx.sweep_dead(
            |e| e.live.load(std::sync::atomic::Ordering::Relaxed),
            &mut swept,
        );
        assert_eq!(reclaimed, swept.len());
        for s in &swept {
            assert!(oracle.remove_by_id(s.id).is_some());
        }
        let _ = idx.assert_chains_valid();

        // Drain the rest via `pop_lru` and verify every `anchor_pos` / `dup_pos`
        // stays valid down to empty.
        while let Some(ev) = idx.pop_lru() {
            assert!(oracle.remove_by_id(ev.id).is_some());
            let _ = idx.assert_chains_valid();
        }
        assert_eq!(idx.len(), 0);
        assert_eq!(idx.weak_entries_len(), 0);
        assert_eq!(oracle.entries.len(), 0);
    }

    #[test]
    fn jinja_full_cache_insert_never_sweeps_and_dsml_cooldown_reclaims_dead() {
        let mut idx = IndexedPrefixLru::<DummyEntry, MsgMeta>::default();
        let live_true = Arc::new(std::sync::atomic::AtomicBool::new(true));

        // 1. 512 always-live Jinja entries (`can_expire = false`).
        for i in 0..512usize {
            let raw = format!(
                "{{\"role\":\"user\",\"content\":\"jinja-{i:04}-{}\"}}",
                "J".repeat(80)
            )
            .into_bytes();
            let hfp = head_fp64(&raw);
            let tfp = tail_fp64(&raw);
            let t8 = tail8_of(&raw);
            let dk = dup_bucket_key(1, raw.len(), hfp, tfp);
            let meta = MsgMeta {
                prompt_cache_id: 1,
                len: raw.len(),
                head_fp: hfp,
                tail_fp: tfp,
                tail8: t8,
            };
            let entry = Arc::new(DummyEntry {
                id: (i + 1) as u64,
                raw: RawBytePrefix::from_slice(&raw),
                live: Arc::clone(&live_true),
            });
            idx.push_front_with_expiry((i + 1) as u64, raw.len(), 0, hfp, dk, meta, entry, false);
        }
        assert_eq!(idx.weak_entries_len(), 0);

        let mut probes = 0usize;
        let mut dropped = Vec::new();
        for _ in 0..512 {
            assert_eq!(
                idx.sweep_dead_at_capacity(
                    |e| {
                        probes += 1;
                        e.live.load(std::sync::atomic::Ordering::Relaxed)
                    },
                    &mut dropped
                ),
                0
            );
        }
        assert_eq!(
            probes, 0,
            "Jinja-only cache (weak_entries == 0) must visit 0 nodes on capacity sweep"
        );
        assert_eq!(
            idx.sweep_dead(
                |e| {
                    probes += 1;
                    e.live.load(std::sync::atomic::Ordering::Relaxed)
                },
                &mut dropped
            ),
            0
        );
        assert_eq!(probes, 0);

        // 2. Add 256 expirable DSML entries (`can_expire = true`).
        let mut dsml_flags = Vec::new();
        for i in 0..256usize {
            let raw = format!(
                "{{\"role\":\"user\",\"content\":\"dsml-{i:04}-{}\"}}",
                "D".repeat(80)
            )
            .into_bytes();
            let id = (1000 + i) as u64;
            let live = Arc::new(std::sync::atomic::AtomicBool::new(true));
            dsml_flags.push(Arc::clone(&live));
            let hfp = head_fp64(&raw);
            let tfp = tail_fp64(&raw);
            let t8 = tail8_of(&raw);
            let dk = dup_bucket_key(1, raw.len(), hfp, tfp);
            let meta = MsgMeta {
                prompt_cache_id: 1,
                len: raw.len(),
                head_fp: hfp,
                tail_fp: tfp,
                tail8: t8,
            };
            let entry = Arc::new(DummyEntry {
                id,
                raw: RawBytePrefix::from_slice(&raw),
                live,
            });
            idx.push_front_with_expiry(id, raw.len(), 0, hfp, dk, meta, entry, true);
        }
        assert_eq!(idx.weak_entries_len(), 256);

        // First empty sweep scans all 256 expirable entries (skipping non-expirable),
        // then enters SWEEP_COOLDOWN_INSERTS cooldown.
        probes = 0;
        assert_eq!(
            idx.sweep_dead_at_capacity(
                |e| {
                    probes += 1;
                    e.live.load(std::sync::atomic::Ordering::Relaxed)
                },
                &mut dropped
            ),
            0
        );
        assert_eq!(probes, 256);

        probes = 0;
        for _ in 0..SWEEP_COOLDOWN_INSERTS {
            assert_eq!(
                idx.sweep_dead_at_capacity(
                    |e| {
                        probes += 1;
                        e.live.load(std::sync::atomic::Ordering::Relaxed)
                    },
                    &mut dropped
                ),
                0
            );
        }
        assert_eq!(probes, 0, "cooldown must skip repeated empty DSML sweeps");

        // Expire 128 DSML entries; the very next call after cooldown reclaims all 128
        // and resets cooldown so a second dead batch is reclaimed immediately.
        for f in &dsml_flags[..128] {
            f.store(false, std::sync::atomic::Ordering::Relaxed);
        }
        let reclaimed1 = idx.sweep_dead_at_capacity(
            |e| e.live.load(std::sync::atomic::Ordering::Relaxed),
            &mut dropped,
        );
        assert_eq!(reclaimed1, 128);
        assert_eq!(idx.weak_entries_len(), 128);

        for f in &dsml_flags[128..192] {
            f.store(false, std::sync::atomic::Ordering::Relaxed);
        }
        let reclaimed2 = idx.sweep_dead_at_capacity(
            |e| e.live.load(std::sync::atomic::Ordering::Relaxed),
            &mut dropped,
        );
        assert_eq!(reclaimed2, 64);
        assert_eq!(idx.weak_entries_len(), 64);

        // Explicit `sweep_dead` (prompt_cache_id change) bypasses any active cooldown.
        assert_eq!(
            idx.sweep_dead_at_capacity(
                |e| e.live.load(std::sync::atomic::Ordering::Relaxed),
                &mut dropped
            ),
            0
        );
        for f in &dsml_flags[192..] {
            f.store(false, std::sync::atomic::Ordering::Relaxed);
        }
        let reclaimed3 = idx.sweep_dead(
            |e| e.live.load(std::sync::atomic::Ordering::Relaxed),
            &mut dropped,
        );
        assert_eq!(reclaimed3, 64);
        assert_eq!(idx.weak_entries_len(), 0);
        let _ = idx.assert_chains_valid();
    }

    #[test]
    fn adaptive_post_elem0_anchor_partitions_shared_cohorts_without_polluting_unique_sessions() {
        use crate::serve::raw_body_cache::post_first_element_anchor;

        let live = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let insert_with_adaptive = |idx: &mut IndexedPrefixLru<DummyEntry, MsgMeta>,
                                    id: u64,
                                    raw: &[u8]| {
            let hfp = head_fp64(raw);
            let tfp = tail_fp64(raw);
            let t8 = tail8_of(raw);
            let dk = dup_bucket_key(1, raw.len(), hfp, tfp);
            let meta = MsgMeta {
                prompt_cache_id: 1,
                len: raw.len(),
                head_fp: hfp,
                tail_fp: tfp,
                tail8: t8,
            };
            let pref = idx.adaptive_post_elem0_anchor(1, hfp, || post_first_element_anchor(raw));
            let (aoff, afp) = idx.resolve_anchor(raw.len(), hfp, pref);
            let entry = Arc::new(DummyEntry {
                id,
                raw: RawBytePrefix::from_slice(raw),
                live: Arc::clone(&live),
            });
            idx.push_front_with_expiry(id, raw.len(), aoff, afp, dk, meta, entry, false);
        };

        // 1. Unique element-0 sessions: stays at 1 anchor (`off = 0`), max_bucket == 1.
        let mut unique_idx = IndexedPrefixLru::<DummyEntry, MsgMeta>::default();
        for i in 0..64usize {
            let raw = format!(
                "{{\"role\":\"system\",\"content\":\"unique-sys-{i:04}-{}\"}},\
                 {{\"role\":\"user\",\"content\":\"unique-user-{i:04}-{}\"}}",
                "S".repeat(120 + i * 7),
                "U".repeat(96)
            )
            .into_bytes();
            insert_with_adaptive(&mut unique_idx, (i + 1) as u64, &raw);
        }
        assert_eq!(unique_idx.anchor_bucket_summary(), (1, 1));

        // 2. Shared element-0 fleet + 32 unique-element-0 sessions in the SAME cache:
        //    shared cohort partitions into 1-entry buckets at `elem0_end`, while unique
        //    sessions stay at `off = 0` without consuming extra `active_anchors` slots!
        let mut mixed_idx = IndexedPrefixLru::<DummyEntry, MsgMeta>::default();
        let mut oracle = LinearRefCache::default();
        let shared_sys = format!(
            "{{\"role\":\"system\",\"content\":\"shared-{}\"}}",
            "P".repeat(2048)
        );
        let mut shared_rows = Vec::new();
        for i in 0..64usize {
            let raw = format!(
                "{shared_sys},{{\"role\":\"user\",\"content\":\"cohort-task-{i:04}-{}-end-{i:04}\"}}",
                "T".repeat(96)
            )
            .into_bytes();
            let id = (i + 1) as u64;
            let meta = MsgMeta {
                prompt_cache_id: 1,
                len: raw.len(),
                head_fp: head_fp64(&raw),
                tail_fp: tail_fp64(&raw),
                tail8: tail8_of(&raw),
            };
            oracle.push_front(
                id,
                meta,
                Arc::new(DummyEntry {
                    id,
                    raw: RawBytePrefix::from_slice(&raw),
                    live: Arc::clone(&live),
                }),
            );
            insert_with_adaptive(&mut mixed_idx, id, &raw);
            shared_rows.push((id, raw));
        }
        // Supersede Session 0 (the lone entry that entered at off=0 before collision)
        // so all 64 shared-system sessions sit at the single post-elem0 anchor.
        let s0_t1 = format!(
            "{},{{\"role\":\"assistant\",\"content\":\"ack-0\"}}",
            std::str::from_utf8(&shared_rows[0].1).unwrap()
        )
        .into_bytes();
        assert!(mixed_idx.remove_by_id(1).is_some());
        assert!(oracle.remove_by_id(1).is_some());
        insert_with_adaptive(&mut mixed_idx, 10_001, &s0_t1);
        oracle.push_front(
            10_001,
            MsgMeta {
                prompt_cache_id: 1,
                len: s0_t1.len(),
                head_fp: head_fp64(&s0_t1),
                tail_fp: tail_fp64(&s0_t1),
                tail8: tail8_of(&s0_t1),
            },
            Arc::new(DummyEntry {
                id: 10_001,
                raw: RawBytePrefix::from_slice(&s0_t1),
                live: Arc::clone(&live),
            }),
        );
        assert_eq!(mixed_idx.anchor_bucket_summary(), (1, 1));

        // Now insert 32 unique-element-0 sessions with 32 distinct element-0 lengths.
        for i in 0..32usize {
            let raw = format!(
                "{{\"role\":\"system\",\"content\":\"lone-sys-{i:04}-{}\"}},\
                 {{\"role\":\"user\",\"content\":\"lone-user-{i:04}-{}\"}}",
                "L".repeat(200 + i * 19),
                "M".repeat(96)
            )
            .into_bytes();
            let id = (2000 + i) as u64;
            let meta = MsgMeta {
                prompt_cache_id: 1,
                len: raw.len(),
                head_fp: head_fp64(&raw),
                tail_fp: tail_fp64(&raw),
                tail8: tail8_of(&raw),
            };
            oracle.push_front(
                id,
                meta,
                Arc::new(DummyEntry {
                    id,
                    raw: RawBytePrefix::from_slice(&raw),
                    live: Arc::clone(&live),
                }),
            );
            insert_with_adaptive(&mut mixed_idx, id, &raw);
        }
        // Only 2 anchors total (`0` for unique sessions + `elem0_end` for shared cohort),
        // and EVERY bucket has length 1!
        assert_eq!(mixed_idx.anchor_bucket_summary(), (2, 1));
        let _ = mixed_idx.assert_chains_valid();

        // Exact lookup parity against linear oracle on every shared session.
        let inner_start = "{\"messages\":[".len();
        for (i, (expected_id, raw)) in shared_rows.iter().enumerate() {
            let (base_raw, exp_id) = if i == 0 {
                (s0_t1.as_slice(), 10_001u64)
            } else {
                (raw.as_slice(), *expected_id)
            };
            let body = format!(
                "{{\"messages\":[{},{{\"role\":\"user\",\"content\":\"next\"}}]}}",
                std::str::from_utf8(base_raw).unwrap()
            )
            .into_bytes();
            let expected = oracle.candidates(&body, inner_start, 1);
            let h64 = Some(head_fp64(&body[inner_start..inner_start + 64]));
            let mut top = TopCandidates::new();
            mixed_idx.collect_candidates(&body, inner_start, 1, h64, |_| true, |_| true, &mut top);
            let (arr, cnt) = top.into_array();
            let actual: Vec<u64> = arr.into_iter().take(cnt).flatten().map(|e| e.id).collect();
            assert_eq!(actual, expected);
            assert_eq!(actual, vec![exp_id]);
        }
    }

    #[test]
    #[ignore = "PR3 raw_body_cache full-sweep + adaptive anchor + O(1) bucket + side-table RwLock release A/B benchmark"]
    fn bench_raw_body_cache_full_sweep_shared_elem0_and_side_table_ab() {
        use crate::serve::raw_body_cache::post_first_element_anchor;

        let live = Arc::new(std::sync::atomic::AtomicBool::new(true));

        // 1. Full 4,096-entry cache insert+evict: unconditional sweep vs `sweep_dead_at_capacity`
        //    (Jinja `can_expire = false` and DSML live-full cooldown).
        {
            const CAP: usize = 4_096;
            const INSERTS: usize = 4_096;
            let payloads: Vec<(Vec<u8>, MsgMeta, u64)> = (0..CAP + INSERTS)
                .map(|i| {
                    let raw = format!(
                        "{{\"role\":\"user\",\"content\":\"full-cap-{i:06}-{}\"}}",
                        "F".repeat(96)
                    )
                    .into_bytes();
                    let hfp = head_fp64(&raw);
                    let tfp = tail_fp64(&raw);
                    let t8 = tail8_of(&raw);
                    let dk = dup_bucket_key(1, raw.len(), hfp, tfp);
                    let meta = MsgMeta {
                        prompt_cache_id: 1,
                        len: raw.len(),
                        head_fp: hfp,
                        tail_fp: tfp,
                        tail8: t8,
                    };
                    (raw, meta, dk)
                })
                .collect();

            let build_full = |can_expire: bool| {
                let mut t = IndexedPrefixLru::<DummyEntry, MsgMeta>::default();
                for (i, (raw, meta, dk)) in payloads[..CAP].iter().enumerate() {
                    let id = (i + 1) as u64;
                    let entry = Arc::new(DummyEntry {
                        id,
                        raw: RawBytePrefix::from_slice(raw),
                        live: Arc::clone(&live),
                    });
                    t.push_front_with_expiry(
                        id,
                        raw.len(),
                        0,
                        meta.head_fp,
                        *dk,
                        *meta,
                        entry,
                        can_expire,
                    );
                }
                t
            };

            let mut t_uncond = build_full(true);
            let mut dropped = Vec::new();
            let t0 = Instant::now();
            for (i, (raw, meta, dk)) in payloads[CAP..].iter().enumerate() {
                let id = (CAP + i + 1) as u64;
                t_uncond.sweep_dead(
                    |e| e.live.load(std::sync::atomic::Ordering::Relaxed),
                    &mut dropped,
                );
                if let Some(ev) = t_uncond.pop_lru() {
                    dropped.push(ev);
                }
                let entry = Arc::new(DummyEntry {
                    id,
                    raw: RawBytePrefix::from_slice(raw),
                    live: Arc::clone(&live),
                });
                t_uncond.push_front_with_expiry(
                    id,
                    raw.len(),
                    0,
                    meta.head_fp,
                    *dk,
                    *meta,
                    entry,
                    true,
                );
                dropped.clear();
            }
            let uncond_us = t0.elapsed().as_secs_f64() * 1e6 / INSERTS as f64;

            let mut t_jinja = build_full(false);
            let t1 = Instant::now();
            for (i, (raw, meta, dk)) in payloads[CAP..].iter().enumerate() {
                let id = (CAP + i + 1) as u64;
                t_jinja.sweep_dead_at_capacity(
                    |e| e.live.load(std::sync::atomic::Ordering::Relaxed),
                    &mut dropped,
                );
                if let Some(ev) = t_jinja.pop_lru() {
                    dropped.push(ev);
                }
                let entry = Arc::new(DummyEntry {
                    id,
                    raw: RawBytePrefix::from_slice(raw),
                    live: Arc::clone(&live),
                });
                t_jinja.push_front_with_expiry(
                    id,
                    raw.len(),
                    0,
                    meta.head_fp,
                    *dk,
                    *meta,
                    entry,
                    false,
                );
                dropped.clear();
            }
            let jinja_us = t1.elapsed().as_secs_f64() * 1e6 / INSERTS as f64;

            let mut t_dsml = build_full(true);
            let t2 = Instant::now();
            for (i, (raw, meta, dk)) in payloads[CAP..].iter().enumerate() {
                let id = (CAP + i + 1) as u64;
                t_dsml.sweep_dead_at_capacity(
                    |e| e.live.load(std::sync::atomic::Ordering::Relaxed),
                    &mut dropped,
                );
                if let Some(ev) = t_dsml.pop_lru() {
                    dropped.push(ev);
                }
                let entry = Arc::new(DummyEntry {
                    id,
                    raw: RawBytePrefix::from_slice(raw),
                    live: Arc::clone(&live),
                });
                t_dsml.push_front_with_expiry(
                    id,
                    raw.len(),
                    0,
                    meta.head_fp,
                    *dk,
                    *meta,
                    entry,
                    true,
                );
                dropped.clear();
            }
            let dsml_us = t2.elapsed().as_secs_f64() * 1e6 / INSERTS as f64;
            eprintln!(
                "PR3_BENCH full_cap_4096_insert_evict uncond_sweep_us={uncond_us:.3} \
                 jinja_o1_us={jinja_us:.3} ({:.1}x) dsml_cooldown_us={dsml_us:.3} ({:.1}x)",
                uncond_us / jinja_us.max(1e-6),
                uncond_us / dsml_us.max(1e-6),
            );
        }

        // 2. 1,024-session shared-element-0 lookup + supersede:
        //    colliding `anchor_off = 0` bucket vs `adaptive_post_elem0_anchor`.
        {
            const SESSIONS: usize = 1_024;
            const ITERS: usize = 4;
            let shared_sys = format!(
                "{{\"role\":\"system\",\"content\":\"shared-jinja-{}\"}}",
                "S".repeat(4096)
            );
            let inner_start = "{\"messages\":[".len();
            let sessions: Vec<(Vec<u8>, Vec<u8>)> = (0..SESSIONS)
                .map(|i| {
                    let t0 = format!(
                        "{shared_sys},{{\"role\":\"user\",\"content\":\"session-{i:04}-{}\"}}",
                        "U".repeat(256)
                    );
                    let t1_body = format!(
                        "{{\"messages\":[{t0},{{\"role\":\"assistant\",\"content\":\"ok-{i:04}\"}}]}}"
                    );
                    (t0.into_bytes(), t1_body.into_bytes())
                })
                .collect();

            let mut colliding = IndexedPrefixLru::<DummyEntry, MsgMeta>::default();
            let mut adaptive = IndexedPrefixLru::<DummyEntry, MsgMeta>::default();
            for (i, (t0, _)) in sessions.iter().enumerate() {
                let id = (i + 1) as u64;
                let hfp = head_fp64(t0);
                let tfp = tail_fp64(t0);
                let t8 = tail8_of(t0);
                let dk = dup_bucket_key(7, t0.len(), hfp, tfp);
                let meta = MsgMeta {
                    prompt_cache_id: 7,
                    len: t0.len(),
                    head_fp: hfp,
                    tail_fp: tfp,
                    tail8: t8,
                };
                let entry = Arc::new(DummyEntry {
                    id,
                    raw: RawBytePrefix::from_slice(t0),
                    live: Arc::clone(&live),
                });
                colliding.push_front_with_expiry(
                    id,
                    t0.len(),
                    0,
                    hfp,
                    dk,
                    meta,
                    Arc::clone(&entry),
                    false,
                );
                let pref =
                    adaptive.adaptive_post_elem0_anchor(7, hfp, || post_first_element_anchor(t0));
                let (aoff, afp) = adaptive.resolve_anchor(t0.len(), hfp, pref);
                adaptive.push_front_with_expiry(id, t0.len(), aoff, afp, dk, meta, entry, false);
            }
            // Supersede session 0 once in adaptive so all 1,024 sit at the single post-elem0 anchor.
            {
                let t0 = &sessions[0].0;
                let hfp = head_fp64(t0);
                let tfp = tail_fp64(t0);
                let t8 = tail8_of(t0);
                let dk = dup_bucket_key(7, t0.len(), hfp, tfp);
                let meta = MsgMeta {
                    prompt_cache_id: 7,
                    len: t0.len(),
                    head_fp: hfp,
                    tail_fp: tfp,
                    tail8: t8,
                };
                let _ = adaptive.remove_by_id(1);
                let pref =
                    adaptive.adaptive_post_elem0_anchor(7, hfp, || post_first_element_anchor(t0));
                let (aoff, afp) = adaptive.resolve_anchor(t0.len(), hfp, pref);
                adaptive.push_front_with_expiry(
                    1,
                    t0.len(),
                    aoff,
                    afp,
                    dk,
                    meta,
                    Arc::new(DummyEntry {
                        id: 1,
                        raw: RawBytePrefix::from_slice(t0),
                        live: Arc::clone(&live),
                    }),
                    false,
                );
            }
            assert_eq!(colliding.anchor_bucket_summary(), (1, SESSIONS));
            assert_eq!(adaptive.anchor_bucket_summary(), (1, 1));

            let suffix = vec![b'a'; 128];
            let mut next_col = (SESSIONS + 1) as u64;
            let t0 = Instant::now();
            for _ in 0..ITERS {
                for (raw, body) in &sessions {
                    let h64 = Some(head_fp64(&body[inner_start..inner_start + 64]));
                    let mut top = TopCandidates::new();
                    colliding.collect_candidates(
                        body,
                        inner_start,
                        7,
                        h64,
                        |_| true,
                        |_| true,
                        &mut top,
                    );
                    let (arr, cnt) = top.into_array();
                    let parent = arr[..cnt].iter().flatten().next().unwrap().clone();
                    let _ = colliding.remove_by_id(parent.id);
                    let id = next_col;
                    next_col += 1;
                    let hfp = head_fp64(raw);
                    let tfp = tail_fp64(raw);
                    let dk = dup_bucket_key(7, raw.len(), hfp, tfp);
                    let meta = MsgMeta {
                        prompt_cache_id: 7,
                        len: raw.len(),
                        head_fp: hfp,
                        tail_fp: tfp,
                        tail8: tail8_of(raw),
                    };
                    let _ = &suffix;
                    colliding.push_front_with_expiry(
                        id,
                        raw.len(),
                        0,
                        hfp,
                        dk,
                        meta,
                        Arc::new(DummyEntry {
                            id,
                            raw: RawBytePrefix {
                                chunks: parent.raw.chunks.clone(),
                                len: parent.raw.len(),
                            },
                            live: Arc::clone(&live),
                        }),
                        false,
                    );
                }
            }
            let col_us = t0.elapsed().as_secs_f64() * 1e6 / (SESSIONS * ITERS) as f64;

            let mut next_ada = (SESSIONS + 1) as u64;
            let t1 = Instant::now();
            for _ in 0..ITERS {
                for (raw, body) in &sessions {
                    let h64 = Some(head_fp64(&body[inner_start..inner_start + 64]));
                    let mut top = TopCandidates::new();
                    adaptive.collect_candidates(
                        body,
                        inner_start,
                        7,
                        h64,
                        |_| true,
                        |_| true,
                        &mut top,
                    );
                    let (arr, cnt) = top.into_array();
                    let parent = arr[..cnt].iter().flatten().next().unwrap().clone();
                    let _ = adaptive.remove_by_id(parent.id);
                    let id = next_ada;
                    next_ada += 1;
                    let hfp = head_fp64(raw);
                    let tfp = tail_fp64(raw);
                    let dk = dup_bucket_key(7, raw.len(), hfp, tfp);
                    let meta = MsgMeta {
                        prompt_cache_id: 7,
                        len: raw.len(),
                        head_fp: hfp,
                        tail_fp: tfp,
                        tail8: tail8_of(raw),
                    };
                    let pref = post_first_element_anchor(raw);
                    let (aoff, afp) = adaptive.resolve_anchor(raw.len(), hfp, pref);
                    adaptive.push_front_with_expiry(
                        id,
                        raw.len(),
                        aoff,
                        afp,
                        dk,
                        meta,
                        Arc::new(DummyEntry {
                            id,
                            raw: RawBytePrefix {
                                chunks: parent.raw.chunks.clone(),
                                len: parent.raw.len(),
                            },
                            live: Arc::clone(&live),
                        }),
                        false,
                    );
                }
            }
            let ada_us = t1.elapsed().as_secs_f64() * 1e6 / (SESSIONS * ITERS) as f64;
            eprintln!(
                "PR3_BENCH shared_elem0_c1024_lookup_supersede colliding_us={col_us:.3} \
                 adaptive_o1_us={ada_us:.3} ({:.1}x)",
                col_us / ada_us.max(1e-6),
            );
        }

        // 3. 8-thread concurrent 3-shell `controls_shells` lookup (`SIDE_TABLE_PROMOTE_MIN_POS`).
        {
            const THREADS: usize = 8;
            const LOOKUPS_PER_THREAD: usize = 4_096;
            let cache = Arc::new(RawChatPrefixCache::default());
            let shells: Vec<(Vec<u8>, u64)> = (0..3usize)
                .map(|s| {
                    let b = format!(
                        "{{\"model\":\"dsv41\",\"temperature\":0.{s},\"max_tokens\":64,\"stream\":true}}"
                    )
                    .into_bytes();
                    let fp = xxhash_rust::xxh3::xxh3_64(&b);
                    cache.record_controls_shell(
                        &b,
                        fp,
                        (s + 1) as u64,
                        Arc::new(serde_json::json!({"model": "dsv41", "stream": true})),
                    );
                    (b, fp)
                })
                .collect();
            let shells = Arc::new(shells);
            let barrier = Arc::new(Barrier::new(THREADS));
            let t0 = Instant::now();
            std::thread::scope(|scope| {
                for tid in 0..THREADS {
                    let c = Arc::clone(&cache);
                    let sh = Arc::clone(&shells);
                    let bar = Arc::clone(&barrier);
                    scope.spawn(move || {
                        bar.wait();
                        for i in 0..LOOKUPS_PER_THREAD {
                            let (ref b, fp) = sh[(tid + i) % sh.len()];
                            let hit =
                                c.lookup_controls_shell(b, fp, ((tid + i) % sh.len() + 1) as u64);
                            assert!(matches!(
                                hit,
                                crate::serve::raw_body_cache::ControlsShellLookup::Hit(_, _)
                            ));
                        }
                    });
                }
            });
            let wall_us = t0.elapsed().as_secs_f64() * 1e6;
            eprintln!(
                "PR3_BENCH controls_shells_8t_3shells total_lookups={} wall_us={wall_us:.1} ns_per_lookup={:.1}",
                THREADS * LOOKUPS_PER_THREAD,
                wall_us * 1e3 / (THREADS * LOOKUPS_PER_THREAD) as f64,
            );
        }
    }
}
