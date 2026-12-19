//! Fast O(1) `BlockChain` pre-filtering, O(log B) common-prefix scoring, and
//! zero-allocation dense-slot parent/subtree walks for `serve::cache`.
//!
//! Every helper here is an exact, semantics-preserving accelerator over
//! `VecDeque<CachedPrefix>`:
//! - Negative `BlockChain` pruning (`chain_prefix_diverges`) rejects entries
//!   whose cumulative block hash disagrees with the live chain without reading
//!   thousands of shared system/tool prompt tokens, with zero false negatives.
//! - `common_prefix_u32_with_chains` binary-searches cumulative block hashes in
//!   O(log B) and scans at most one diverging block (`<= block_tokens`).
//! - Dense-slot tables (`0..DENSE_SLOT_LIMIT`, lazily sized up to `32,768` in
//!   generation-stamped thread-local scratch) replace per-call stack memsets
//!   and `HashMap`/`HashSet` heap allocations across C64–C2048 snapshot rings
//!   plus device and host-tier virtual overflow rows, falling back to
//!   `SlotMap`/`SlotSet` whenever a fixture uses negative, out-of-range,
//!   sentinel, or duplicate slot ids.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};

use crate::session_cache::BlockChain;

use super::{
    chain_root_in, children_by_parent, common_prefix_u32, slot_parents, CachedPrefix,
    CHECKPOINTS_PER_CONVERSATION,
};

/// Fast SplitMix64 hasher for integer cache slot ids, avoiding SipHash-1-3
/// overhead in fallback graph/eviction maps.
#[derive(Default)]
pub(crate) struct SlotMixHasher(u64);

impl Hasher for SlotMixHasher {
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
    fn write_i64(&mut self, i: i64) {
        self.write_u64(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        let mut z = i.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.0 = z ^ (z >> 31);
    }
}

pub(crate) type SlotBuildHasher = BuildHasherDefault<SlotMixHasher>;
pub(crate) type SlotMap<V> = HashMap<i64, V, SlotBuildHasher>;
pub(crate) type SlotSet = HashSet<i64, SlotBuildHasher>;

/// Maximum range span (`max - min + 1`) represented by a compact heap bitset
/// in [`SlotPresence`] (16 KiB) before falling back to a `SlotSet`.
const RANGE_BITSET_LIMIT: u64 = 131_072;

/// Maximum linear branch members captured inline (`CHECKPOINTS_PER_CONVERSATION`
/// plus reply-row allowance plus one over-budget slot for zero-allocation
/// steady-state retirement in `enforce_branch_budget`).
pub(super) const MAX_LINEAR_BRANCH: usize = CHECKPOINTS_PER_CONVERSATION + 3;

/// Dense slot range (`0..32_768`), covering C64–C2048 snapshot rings plus
/// device and host-tier virtual overflow rows (C1024 ~10,768 slots; C2048
/// ~21,008 slots) without hashing or per-call heap allocation.
pub(crate) const DENSE_SLOT_LIMIT: usize = 32_768;
pub(crate) const DENSE_WORDS: usize = DENSE_SLOT_LIMIT / 64;
pub(crate) const DENSE_RETAIN_SLOTS: usize = 4_096;
pub(crate) const DENSE_SHRINK_STREAK: u32 = 64;
const SLOT_HEAD_PARENT: i64 = i64::MIN;

/// Shared generation-advance helper for generation-stamped dense slot tables
/// (`DenseScratch` and `serve::reply_continue::ReplyScratch`): wraps cleanly
/// from `u32::MAX` back to `1` after invoking `clear` to zero stale tags.
#[inline]
pub(crate) fn advance_dense_gen(gen: &mut u32, clear: impl FnOnce()) -> u32 {
    let next = gen.wrapping_add(1);
    if next == 0 {
        clear();
        *gen = 1;
    } else {
        *gen = next;
    }
    *gen
}

/// Shared power-of-two growth curve for `0..DENSE_SLOT_LIMIT` dense slot tables.
#[inline]
pub(crate) fn dense_grown_len(slot: usize) -> usize {
    (slot + 1).next_power_of_two().clamp(256, DENSE_SLOT_LIMIT)
}

/// Lazily sized, generation-stamped per-thread scratch covering `0..DENSE_SLOT_LIMIT`
/// without per-call stack memsets (C64–C512 touch only their active slots) and
/// without heap allocation or hashing on C1024/C2048 virtual-overflow rings.
///
/// Automatically shrinks oversized tables back to `DENSE_RETAIN_SLOTS` after
/// `DENSE_SHRINK_STREAK` consecutive small calls, and can also be reclaimed
/// immediately via [`reset_dense_scratch`].
pub(crate) struct DenseScratch {
    gen: u32,
    small_streak: u32,
    last_peak_slot: usize,
    parent_gen: Vec<u32>,
    parent_val: Vec<i64>,
    meta_gen: Vec<u32>,
    meta: Vec<u8>,
    state_gen: Vec<u32>,
    state: Vec<u8>,
    seen_gen: Vec<u32>,
    pub(super) idx_gen: Vec<u32>,
    pub(super) idx_val: Vec<u32>,
    pub(super) child_gen: Vec<u32>,
    pub(super) child_val: Vec<u32>,
    pub(super) rank_gen: Vec<u32>,
    pub(super) rank_val: Vec<u32>,
    pub(super) leaves: Vec<std::cmp::Reverse<super::eviction::IdleVictimKey>>,
    pinned_slots: Vec<i64>,
    shared_slots: Vec<usize>,
    span_gen: Vec<u32>,
    span_val: Vec<u64>,
}

impl DenseScratch {
    const fn new() -> Self {
        Self {
            gen: 0,
            small_streak: 0,
            last_peak_slot: 0,
            parent_gen: Vec::new(),
            parent_val: Vec::new(),
            meta_gen: Vec::new(),
            meta: Vec::new(),
            state_gen: Vec::new(),
            state: Vec::new(),
            seen_gen: Vec::new(),
            idx_gen: Vec::new(),
            idx_val: Vec::new(),
            child_gen: Vec::new(),
            child_val: Vec::new(),
            rank_gen: Vec::new(),
            rank_val: Vec::new(),
            leaves: Vec::new(),
            pinned_slots: Vec::new(),
            shared_slots: Vec::new(),
            span_gen: Vec::new(),
            span_val: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn next_gen(&mut self) -> u32 {
        self.last_peak_slot = 0;
        advance_dense_gen(&mut self.gen, || {
            self.parent_gen.fill(0);
            self.meta_gen.fill(0);
            self.state_gen.fill(0);
            self.seen_gen.fill(0);
            self.idx_gen.fill(0);
            self.child_gen.fill(0);
            self.rank_gen.fill(0);
            self.span_gen.fill(0);
        })
    }

    #[inline]
    fn grown_len(slot: usize) -> usize {
        dense_grown_len(slot)
    }

    #[inline]
    fn note_slot(&mut self, slot: usize) {
        if slot >= self.last_peak_slot {
            self.last_peak_slot = slot + 1;
        }
    }

    fn maybe_shrink_after_call(&mut self) {
        if self.leaves.capacity() > DENSE_RETAIN_SLOTS && self.leaves.is_empty() {
            self.leaves.shrink_to(DENSE_RETAIN_SLOTS);
        }
        self.pinned_slots.clear();
        if self.pinned_slots.capacity() > DENSE_RETAIN_SLOTS {
            self.pinned_slots.shrink_to(DENSE_RETAIN_SLOTS);
        }
        self.shared_slots.clear();
        if self.shared_slots.capacity() > DENSE_RETAIN_SLOTS {
            self.shared_slots.shrink_to(DENSE_RETAIN_SLOTS);
        }
        let max_len = self
            .parent_gen
            .len()
            .max(self.meta_gen.len())
            .max(self.state_gen.len())
            .max(self.seen_gen.len())
            .max(self.idx_gen.len())
            .max(self.child_gen.len())
            .max(self.rank_gen.len())
            .max(self.span_gen.len());
        if max_len <= DENSE_RETAIN_SLOTS {
            self.small_streak = 0;
            return;
        }
        if self.last_peak_slot <= DENSE_RETAIN_SLOTS {
            self.small_streak = self.small_streak.saturating_add(1);
            if self.small_streak >= DENSE_SHRINK_STREAK {
                fn shrink_vec<T>(v: &mut Vec<T>) {
                    if v.len() > DENSE_RETAIN_SLOTS {
                        v.truncate(DENSE_RETAIN_SLOTS);
                        v.shrink_to_fit();
                    }
                }
                shrink_vec(&mut self.parent_gen);
                shrink_vec(&mut self.parent_val);
                shrink_vec(&mut self.meta_gen);
                shrink_vec(&mut self.meta);
                shrink_vec(&mut self.state_gen);
                shrink_vec(&mut self.state);
                shrink_vec(&mut self.seen_gen);
                shrink_vec(&mut self.idx_gen);
                shrink_vec(&mut self.idx_val);
                shrink_vec(&mut self.child_gen);
                shrink_vec(&mut self.child_val);
                shrink_vec(&mut self.rank_gen);
                shrink_vec(&mut self.rank_val);
                shrink_vec(&mut self.span_gen);
                shrink_vec(&mut self.span_val);
                self.small_streak = 0;
            }
        } else {
            self.small_streak = 0;
        }
    }

    #[cold]
    #[inline(never)]
    fn grow_parents(&mut self, slot: usize) {
        let new_len = Self::grown_len(slot);
        self.parent_gen.resize(new_len, 0);
        self.parent_val.resize(new_len, 0);
    }

    #[cold]
    #[inline(never)]
    fn grow_parents_and_idx(&mut self, slot: usize) {
        let new_len = Self::grown_len(slot);
        if self.parent_gen.len() < new_len {
            self.parent_gen.resize(new_len, 0);
            self.parent_val.resize(new_len, 0);
        }
        if self.idx_val.len() < new_len {
            self.idx_gen.resize(new_len, 0);
            self.idx_val.resize(new_len, 0);
        }
    }

    #[inline]
    fn ensure_parents_and_idx(&mut self, slot: usize) {
        self.note_slot(slot);
        if slot >= self.parent_gen.len() || slot >= self.idx_val.len() {
            self.grow_parents_and_idx(slot);
        }
    }

    #[inline]
    fn ensure_parents(&mut self, slot: usize) {
        self.note_slot(slot);
        if slot >= self.parent_gen.len() {
            self.grow_parents(slot);
        }
    }

    #[cold]
    #[inline(never)]
    fn grow_meta(&mut self, slot: usize) {
        let new_len = Self::grown_len(slot);
        self.meta_gen.resize(new_len, 0);
        self.meta.resize(new_len, 0);
    }

    #[inline]
    fn ensure_meta(&mut self, slot: usize) {
        self.note_slot(slot);
        if slot >= self.meta_gen.len() {
            self.grow_meta(slot);
        }
    }

    #[cold]
    #[inline(never)]
    fn grow_state(&mut self, slot: usize) {
        let new_len = Self::grown_len(slot);
        self.state_gen.resize(new_len, 0);
        self.state.resize(new_len, 0);
    }

    #[inline]
    fn ensure_state(&mut self, slot: usize) {
        self.note_slot(slot);
        if slot >= self.state_gen.len() {
            self.grow_state(slot);
        }
    }

    #[cold]
    #[inline(never)]
    fn grow_seen(&mut self, slot: usize) {
        let new_len = Self::grown_len(slot);
        self.seen_gen.resize(new_len, 0);
    }

    #[inline]
    fn ensure_seen(&mut self, slot: usize) {
        self.note_slot(slot);
        if slot >= self.seen_gen.len() {
            self.grow_seen(slot);
        }
    }

    #[cold]
    #[inline(never)]
    fn grow_idx(&mut self, slot: usize) {
        let new_len = Self::grown_len(slot);
        self.idx_gen.resize(new_len, 0);
        self.idx_val.resize(new_len, 0);
    }

    #[inline]
    pub(super) fn ensure_idx(&mut self, slot: usize) {
        self.note_slot(slot);
        if slot >= self.idx_gen.len() {
            self.grow_idx(slot);
        }
    }

    #[cold]
    #[inline(never)]
    fn grow_child(&mut self, slot: usize) {
        let new_len = Self::grown_len(slot);
        self.child_gen.resize(new_len, 0);
        self.child_val.resize(new_len, 0);
    }

    #[inline]
    pub(super) fn ensure_child(&mut self, slot: usize) {
        self.note_slot(slot);
        if slot >= self.child_gen.len() {
            self.grow_child(slot);
        }
    }

    #[cold]
    #[inline(never)]
    fn grow_rank(&mut self, len: usize) {
        let new_len = len.next_power_of_two().clamp(256, DENSE_SLOT_LIMIT);
        self.rank_gen.resize(new_len, 0);
        self.rank_val.resize(new_len, 0);
    }

    #[inline]
    pub(super) fn ensure_rank_len(&mut self, len: usize) {
        if len > self.last_peak_slot {
            self.last_peak_slot = len;
        }
        if len > self.rank_gen.len() {
            self.grow_rank(len);
        }
    }

    #[cold]
    #[inline(never)]
    fn grow_span(&mut self, slot: usize) {
        let new_len = Self::grown_len(slot);
        self.span_gen.resize(new_len, 0);
        self.span_val.resize(new_len, 0);
    }

    #[inline]
    fn ensure_span(&mut self, slot: usize) {
        self.note_slot(slot);
        if slot >= self.span_gen.len() {
            self.grow_span(slot);
        }
    }

    #[inline]
    fn parent_of(&self, g: u32, slot: i64) -> Option<Option<i64>> {
        let idx = usize::try_from(slot).ok()?;
        if idx >= self.parent_gen.len() || self.parent_gen[idx] != g {
            return None;
        }
        let val = self.parent_val[idx];
        if val == SLOT_HEAD_PARENT {
            Some(None)
        } else {
            Some(Some(val))
        }
    }

    #[inline]
    fn meta_of(&self, g: u32, idx: usize) -> u8 {
        if idx < self.meta_gen.len() && self.meta_gen[idx] == g {
            self.meta[idx]
        } else {
            0
        }
    }

    #[inline]
    fn meta_mut(&mut self, g: u32, idx: usize) -> &mut u8 {
        self.ensure_meta(idx);
        if self.meta_gen[idx] != g {
            self.meta_gen[idx] = g;
            self.meta[idx] = 0;
        }
        &mut self.meta[idx]
    }

    #[inline]
    fn state_of(&self, g: u32, idx: usize) -> u8 {
        if idx < self.state_gen.len() && self.state_gen[idx] == g {
            self.state[idx]
        } else {
            0
        }
    }

    #[inline]
    fn set_state(&mut self, g: u32, idx: usize, val: u8) {
        self.ensure_state(idx);
        self.state_gen[idx] = g;
        self.state[idx] = val;
    }

    #[inline]
    fn is_shared_boundary(&self, g: u32, slot: i64) -> bool {
        let Ok(idx) = usize::try_from(slot) else {
            return true;
        };
        if idx >= self.parent_gen.len() || self.parent_gen[idx] != g {
            return true;
        }
        if self.parent_val[idx] == SLOT_HEAD_PARENT {
            return true;
        }
        let m = self.meta_of(g, idx);
        let exact_kids = m & DENSE_EXACT_CHILD_MASK;
        (m & DENSE_SHARED_FLAG) != 0
            && (exact_kids >= 3 || (exact_kids >= 2 && (m & DENSE_HAS_GRANDCHILD) != 0))
    }

    #[inline]
    fn try_fill_parents(&mut self, g: u32, cached: &VecDeque<CachedPrefix>) -> Option<bool> {
        let mut has_dup = false;
        let (s0, s1) = cached.as_slices();
        for entry in s0.iter().chain(s1.iter()) {
            let Ok(idx) = usize::try_from(entry.slot) else {
                return None;
            };
            if idx >= DENSE_SLOT_LIMIT {
                return None;
            }
            let encoded = match entry.parent_slot() {
                None => SLOT_HEAD_PARENT,
                Some(parent) => {
                    if parent == SLOT_HEAD_PARENT {
                        return None;
                    }
                    parent
                }
            };
            self.ensure_parents(idx);
            if self.parent_gen[idx] != g {
                self.parent_gen[idx] = g;
                self.parent_val[idx] = encoded;
            } else {
                has_dup = true;
            }
        }
        Some(has_dup)
    }

    /// Single-pass `parent_gen`/`parent_val` fill that also records whether any
    /// non-root entry is `is_shared_or_forked()`. When `has_non_root_shared` is
    /// false (the common case), callers skip `meta_gen`/`meta` writes completely.
    #[inline]
    fn try_fill_parents_with_shared(
        &mut self,
        g: u32,
        cached: &VecDeque<CachedPrefix>,
    ) -> Option<(bool, bool)> {
        let mut has_dup = false;
        self.shared_slots.clear();
        let (s0, s1) = cached.as_slices();
        for entry in s0.iter().chain(s1.iter()) {
            let Ok(idx) = usize::try_from(entry.slot) else {
                return None;
            };
            if idx >= DENSE_SLOT_LIMIT {
                return None;
            }
            let encoded = match entry.parent_slot() {
                None => SLOT_HEAD_PARENT,
                Some(parent) => {
                    if parent == SLOT_HEAD_PARENT {
                        return None;
                    }
                    parent
                }
            };
            self.ensure_parents(idx);
            if self.parent_gen[idx] != g {
                self.parent_gen[idx] = g;
                self.parent_val[idx] = encoded;
                if encoded != SLOT_HEAD_PARENT && entry.is_shared_or_forked() {
                    self.shared_slots.push(idx);
                }
            } else {
                has_dup = true;
            }
        }
        Some((has_dup, !self.shared_slots.is_empty()))
    }

    /// Populate `meta_gen`/`meta` after [`Self::try_fill_parents_with_shared`]
    /// discovered at least one non-root shared/forked slot, skipping the
    /// grandchild scan whenever no shared slot has `exact_kids == 2`.
    fn fill_branch_meta_for_shared(&mut self, g: u32, cached: &VecDeque<CachedPrefix>) {
        let (s0, s1) = cached.as_slices();
        for i in 0..self.shared_slots.len() {
            let idx = self.shared_slots[i];
            *self.meta_mut(g, idx) |= DENSE_SHARED_FLAG;
        }
        for entry in s0.iter().chain(s1.iter()) {
            if let Some(parent) = entry.parent_slot() {
                if let Ok(p_idx) = usize::try_from(parent) {
                    if p_idx < DENSE_SLOT_LIMIT {
                        let m = self.meta_mut(g, p_idx);
                        *m |= DENSE_HAS_ANY_CHILD;
                        if !entry.is_reply() && (*m & DENSE_EXACT_CHILD_MASK) < 3 {
                            *m += 1;
                        }
                    }
                }
            }
        }
        let need_grandchild = self
            .shared_slots
            .iter()
            .any(|&idx| (self.meta_of(g, idx) & DENSE_EXACT_CHILD_MASK) == 2);
        if need_grandchild {
            for entry in s0.iter().chain(s1.iter()) {
                let idx = entry.slot as usize;
                if !entry.is_reply() && (self.meta_of(g, idx) & DENSE_HAS_ANY_CHILD) != 0 {
                    if let Some(parent) = entry.parent_slot() {
                        if let Ok(p_idx) = usize::try_from(parent) {
                            if p_idx < DENSE_SLOT_LIMIT {
                                *self.meta_mut(g, p_idx) |= DENSE_HAS_GRANDCHILD;
                            }
                        }
                    }
                }
            }
        }
    }

    fn collect_subtree_indices(
        &mut self,
        g: u32,
        cached: &VecDeque<CachedPrefix>,
        target: i64,
    ) -> Vec<usize> {
        if let Ok(t_idx) = usize::try_from(target) {
            if t_idx < DENSE_SLOT_LIMIT {
                self.set_state(g, t_idx, 1);
            }
        }
        let mut trail: Vec<usize> = Vec::new();
        let mut out: Vec<usize> = Vec::new();
        let (s0, s1) = cached.as_slices();
        for (index, entry) in s0.iter().chain(s1.iter()).enumerate() {
            let start = entry.slot as usize;
            if self.state_of(g, start) == 0 {
                trail.clear();
                let mut cur = entry.slot;
                let verdict = loop {
                    if cur == target {
                        break 1u8;
                    }
                    let Ok(c_idx) = usize::try_from(cur) else {
                        break 2u8;
                    };
                    if c_idx >= DENSE_SLOT_LIMIT {
                        break 2u8;
                    }
                    match self.state_of(g, c_idx) {
                        1 => break 1u8,
                        2 | 3 => break 2u8,
                        _ => {
                            self.set_state(g, c_idx, 3);
                            trail.push(c_idx);
                            match self.parent_of(g, cur) {
                                None | Some(None) => break 2u8,
                                Some(Some(parent)) => cur = parent,
                            }
                        }
                    }
                };
                for &idx in &trail {
                    self.set_state(g, idx, verdict);
                }
            }
            if self.state_of(g, start) == 1 {
                out.push(index);
            }
        }
        out
    }
}

thread_local! {
    static DENSE_SCRATCH: RefCell<DenseScratch> = const { RefCell::new(DenseScratch::new()) };
}

/// Borrow the per-thread generation-stamped dense scratch non-reentrantly.
/// Returns `None` only if re-entered recursively on the same thread so callers
/// fall back cleanly to their sparse path instead of panicking.
#[inline]
pub(super) fn with_dense_scratch<R>(f: impl FnOnce(&mut DenseScratch) -> R) -> Option<R> {
    DENSE_SCRATCH.with(|cell| {
        cell.try_borrow_mut().ok().map(|mut s| {
            let out = f(&mut s);
            s.maybe_shrink_after_call();
            out
        })
    })
}

/// Release the calling thread's lazily grown [`DenseScratch`] buffers back to
/// the allocator so long-lived thread pools can reclaim peak C2048 scratch
/// memory after transient walks without affecting subsequent calls.
#[allow(dead_code)]
pub(crate) fn reset_dense_scratch() {
    DENSE_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            *scratch = DenseScratch::new();
        }
    });
}

/// Returns `true` when `entry_chain` and `live_chain` prove in O(1) that
/// `entry_tokens` and `live_tokens` diverge inside their shared whole-block
/// prefix (`min(entry_blocks, live_blocks) * block_tokens`).
///
/// Mathematically zero false negatives: unequal cumulative SHA-256 digests
/// guarantee the underlying token prefixes differ, so neither slice can equal
/// or be a prefix of the other.
#[inline]
pub(super) fn chain_prefix_diverges(
    entry_chain: Option<&BlockChain>,
    live_chain: Option<&BlockChain>,
    max_tokens: usize,
) -> bool {
    let (Some(ec), Some(lc)) = (entry_chain, live_chain) else {
        return false;
    };
    let bt = ec.block_tokens();
    if bt == 0 || bt != lc.block_tokens() || ec.domain() != lc.domain() {
        return false;
    }
    let check_blocks = ec.blocks().min(lc.blocks());
    if check_blocks == 0 {
        return false;
    }
    if check_blocks.saturating_mul(bt) > max_tokens {
        return false;
    }
    lc.hashes()[check_blocks - 1] != ec.hashes()[check_blocks - 1]
}

/// Exact longest-common-prefix length over `u32` token slices, accelerated by
/// O(log B) binary search over cumulative `BlockChain` hashes when both chains
/// share `(block_tokens, domain)`.
#[inline]
pub(super) fn common_prefix_u32_with_chains(
    left: &[u32],
    right: &[u32],
    left_chain: Option<&BlockChain>,
    right_chain: Option<&BlockChain>,
) -> usize {
    let limit = left.len().min(right.len());
    if let (Some(lc), Some(rc)) = (left_chain, right_chain) {
        let bt = lc.block_tokens();
        let min_blocks = lc.blocks().min(rc.blocks());
        if bt > 0
            && bt == rc.block_tokens()
            && lc.domain() == rc.domain()
            && min_blocks > 0
            && min_blocks.saturating_mul(bt) <= limit
        {
            let lh = lc.hashes();
            let rh = rc.hashes();
            let matched_blocks = if lh[0] != rh[0] {
                0
            } else if lh[min_blocks - 1] == rh[min_blocks - 1] {
                min_blocks
            } else {
                // Invariant: `lh[lo - 1] == rh[lo - 1]` and `lh[hi] != rh[hi]`.
                let mut lo = 1usize;
                let mut hi = min_blocks - 1;
                while lo < hi {
                    let mid = lo + ((hi - lo) >> 1);
                    if lh[mid] == rh[mid] {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                lo
            };
            let start = matched_blocks * bt;
            debug_assert_eq!(left[..start], right[..start]);
            return start + common_prefix_u32(&left[start..limit], &right[start..limit]);
        }
    }
    common_prefix_u32(left, right)
}

/// Stack-backed (`0..32_768`, 4 KiB), range-bitset, or `SlotSet`-backed slot
/// presence set for eviction filters (`slots_with_children`) and snapshot-ring
/// occupancy checks.
pub(crate) enum SlotPresence {
    Dense([u64; DENSE_WORDS]),
    Range { base: i64, bits: Vec<u64> },
    Sparse(SlotSet),
}

impl SlotPresence {
    pub(crate) fn from_slots_with(
        cached: &VecDeque<CachedPrefix>,
        mut extract: impl FnMut(&CachedPrefix) -> Option<i64>,
    ) -> Self {
        let mut bits = [0u64; DENSE_WORDS];
        let mut overflow_at = None;
        let (s0, s1) = cached.as_slices();
        for (idx, entry) in s0.iter().chain(s1.iter()).enumerate() {
            let Some(slot) = extract(entry) else {
                continue;
            };
            if let Ok(slot_idx) = usize::try_from(slot) {
                if slot_idx < DENSE_SLOT_LIMIT {
                    bits[slot_idx >> 6] |= 1u64 << (slot_idx & 63);
                    continue;
                }
            }
            overflow_at = Some((idx, slot));
            break;
        }
        let Some((_, first_overflow)) = overflow_at else {
            return Self::Dense(bits);
        };
        let mut min_p = first_overflow;
        let mut max_p = first_overflow;
        for entry in s0.iter().chain(s1.iter()) {
            if let Some(p) = extract(entry) {
                min_p = min_p.min(p);
                max_p = max_p.max(p);
            }
        }
        let span = max_p.abs_diff(min_p);
        if span < RANGE_BITSET_LIMIT {
            let words = ((span as usize) >> 6) + 1;
            let mut range_bits = vec![0u64; words];
            for entry in s0.iter().chain(s1.iter()) {
                if let Some(p) = extract(entry) {
                    let off = p.abs_diff(min_p) as usize;
                    range_bits[off >> 6] |= 1u64 << (off & 63);
                }
            }
            return Self::Range {
                base: min_p,
                bits: range_bits,
            };
        }
        let mut set = SlotSet::with_capacity_and_hasher(cached.len(), SlotBuildHasher::default());
        for entry in s0.iter().chain(s1.iter()) {
            if let Some(p) = extract(entry) {
                set.insert(p);
            }
        }
        Self::Sparse(set)
    }

    pub(crate) fn from_parents(cached: &VecDeque<CachedPrefix>) -> Self {
        Self::from_slots_with(cached, CachedPrefix::parent_slot)
    }

    pub(crate) fn from_in_use(cached: &VecDeque<CachedPrefix>) -> Self {
        Self::from_slots_with(cached, |entry| entry.in_use.then_some(entry.slot))
    }

    pub(crate) fn from_seed_indices(cached: &VecDeque<CachedPrefix>, seeds: &[usize]) -> Self {
        let mut bits = [0u64; DENSE_WORDS];
        let mut overflow_at = None;
        for &idx in seeds {
            let slot = cached[idx].slot;
            if let Ok(slot_idx) = usize::try_from(slot) {
                if slot_idx < DENSE_SLOT_LIMIT {
                    bits[slot_idx >> 6] |= 1u64 << (slot_idx & 63);
                    continue;
                }
            }
            overflow_at = Some(slot);
            break;
        }
        let Some(first_overflow) = overflow_at else {
            return Self::Dense(bits);
        };
        let mut min_p = first_overflow;
        let mut max_p = first_overflow;
        for &idx in seeds {
            let p = cached[idx].slot;
            min_p = min_p.min(p);
            max_p = max_p.max(p);
        }
        let span = max_p.abs_diff(min_p);
        if span < RANGE_BITSET_LIMIT {
            let words = ((span as usize) >> 6) + 1;
            let mut range_bits = vec![0u64; words];
            for &idx in seeds {
                let off = cached[idx].slot.abs_diff(min_p) as usize;
                range_bits[off >> 6] |= 1u64 << (off & 63);
            }
            return Self::Range {
                base: min_p,
                bits: range_bits,
            };
        }
        let mut set = SlotSet::with_capacity_and_hasher(seeds.len(), SlotBuildHasher::default());
        for &idx in seeds {
            set.insert(cached[idx].slot);
        }
        Self::Sparse(set)
    }

    #[inline]
    pub(crate) fn contains(&self, slot: i64) -> bool {
        match self {
            Self::Dense(bits) => usize::try_from(slot).ok().is_some_and(|idx| {
                idx < DENSE_SLOT_LIMIT && ((bits[idx >> 6] >> (idx & 63)) & 1) != 0
            }),
            Self::Range { base, bits } => {
                if slot < *base {
                    return false;
                }
                usize::try_from(slot.abs_diff(*base)).is_ok_and(|off| {
                    let word = off >> 6;
                    word < bits.len() && ((bits[word] >> (off & 63)) & 1) != 0
                })
            }
            Self::Sparse(set) => set.contains(&slot),
        }
    }
}

const DIRECT_CHAIN_MAX_DEPTH: usize = 16;
const DIRECT_CHAIN_LOCAL_WINDOW: usize = 16;

struct DirectChain {
    slots: [i64; DIRECT_CHAIN_MAX_DEPTH],
    len: usize,
    has_non_root_shared: bool,
}

enum DirectChainResult {
    Found(DirectChain),
    Absent,
    Fallback,
}

/// Stack-only, zero-scratch ancestor chain walk for `chain_root`,
/// `chain_branch_root`, and `chain_ancestors`.
///
/// 1. Locates `start_slot` with a bidirectional front/back probe (O(1) on both
///    `push_front` serving rings and `push_back` benchmark rings, touching only
///    `entry.slot` and immediately returning `Absent` when no entry matches).
/// 2. Follows parent pointers inside a local neighbor window up to the root
///    (`parent_slot().is_none()`), tracking whether any non-root node on the
///    chain has `is_shared_or_forked()`.
/// 3. Verifies exact first-wins duplicate-slot safety by checking `0..max_idx`
///    against only `entry.slot` using a 2-instruction unsigned range pre-filter
///    (`(slot - min_slot) as u64 <= max_slot - min_slot`), touching zero
///    `entry.link` fields and writing zero bytes to `DenseScratch`.
///
/// Falls back to `DenseScratch` / sparse maps on cycles, missing parents,
/// duplicate slots, distant parents, or chains deeper than 16 turns.
fn try_direct_chain_walk(cached: &VecDeque<CachedPrefix>, start_slot: i64) -> DirectChainResult {
    let (s0, s1) = cached.as_slices();
    let total_len = s0.len() + s1.len();
    if total_len == 0 {
        return DirectChainResult::Absent;
    }

    // Bidirectional probe: O(1) for both `push_front` (near 0) and `push_back`
    // (near `total_len - 1`) without touching `entry.link` or `DenseScratch`.
    let mut lo = 0usize;
    let mut hi = total_len - 1;
    let start_idx = loop {
        if entry_at(s0, s1, lo).slot == start_slot {
            break lo;
        }
        if lo == hi {
            return DirectChainResult::Absent;
        }
        if entry_at(s0, s1, hi).slot == start_slot {
            break hi;
        }
        lo += 1;
        if lo == hi {
            return DirectChainResult::Absent;
        }
        hi -= 1;
    };

    let mut slots = [0i64; DIRECT_CHAIN_MAX_DEPTH];
    let mut indices = [0usize; DIRECT_CHAIN_MAX_DEPTH];
    let mut len = 0usize;
    let mut cur_idx = start_idx;
    let mut has_non_root_shared = false;

    loop {
        if len >= DIRECT_CHAIN_MAX_DEPTH {
            return DirectChainResult::Fallback;
        }
        let entry = entry_at(s0, s1, cur_idx);
        let cur_slot = entry.slot;
        if slots[..len].contains(&cur_slot) {
            return DirectChainResult::Fallback;
        }
        slots[len] = cur_slot;
        indices[len] = cur_idx;
        len += 1;
        let Some(parent) = entry.parent_slot() else {
            break;
        };
        if entry.is_shared_or_forked() {
            has_non_root_shared = true;
        }
        // Check immediate backward and forward neighbors first, then a bounded
        // local window in both directions.
        let next_idx = if cur_idx > 0 && entry_at(s0, s1, cur_idx - 1).slot == parent {
            Some(cur_idx - 1)
        } else if cur_idx + 1 < total_len && entry_at(s0, s1, cur_idx + 1).slot == parent {
            Some(cur_idx + 1)
        } else {
            let mut found = None;
            let back_lo = cur_idx.saturating_sub(DIRECT_CHAIN_LOCAL_WINDOW);
            for i in (back_lo..cur_idx.saturating_sub(1)).rev() {
                if entry_at(s0, s1, i).slot == parent {
                    found = Some(i);
                    break;
                }
            }
            if found.is_none() {
                let fwd_hi = (cur_idx + 1 + DIRECT_CHAIN_LOCAL_WINDOW).min(total_len);
                for i in (cur_idx + 2).min(total_len)..fwd_hi {
                    if entry_at(s0, s1, i).slot == parent {
                        found = Some(i);
                        break;
                    }
                }
            }
            found
        };
        let Some(idx) = next_idx else {
            return DirectChainResult::Fallback;
        };
        cur_idx = idx;
    }

    // Verify first-wins duplicate-slot safety across `0..max_idx`: no earlier
    // index `i < indices[j]` may carry `slots[j]`. On `push_front` rings this
    // checks O(depth) entries; on `push_back` rings it touches only `entry.slot`
    // with a 2-instruction range check and zero `DenseScratch` writes.
    let mut max_idx = indices[0];
    let mut min_slot = slots[0];
    let mut max_slot = slots[0];
    for j in 1..len {
        max_idx = max_idx.max(indices[j]);
        min_slot = min_slot.min(slots[j]);
        max_slot = max_slot.max(slots[j]);
    }
    let slot_range = max_slot.wrapping_sub(min_slot) as u64;
    let check_slice = |slice: &[CachedPrefix], base: usize| -> bool {
        for (rel, entry) in slice.iter().enumerate() {
            let s = entry.slot;
            if (s.wrapping_sub(min_slot) as u64) <= slot_range {
                let abs = base + rel;
                for j in 0..len {
                    if s == slots[j] && abs < indices[j] {
                        return false;
                    }
                }
            }
        }
        true
    };
    let end0 = max_idx.min(s0.len());
    if !check_slice(&s0[..end0], 0) {
        return DirectChainResult::Fallback;
    }
    if max_idx > s0.len() {
        let end1 = max_idx - s0.len();
        if !check_slice(&s1[..end1], s0.len()) {
            return DirectChainResult::Fallback;
        }
    }

    DirectChainResult::Found(DirectChain {
        slots,
        len,
        has_non_root_shared,
    })
}

/// Zero-allocation fast path for `chain_root`.
pub(super) fn chain_root_fast(cached: &VecDeque<CachedPrefix>, slot: i64) -> Option<i64> {
    if cached.is_empty() {
        return None;
    }
    match try_direct_chain_walk(cached, slot) {
        DirectChainResult::Found(chain) => return Some(chain.slots[chain.len - 1]),
        DirectChainResult::Absent => return None,
        DirectChainResult::Fallback => {}
    }
    if let Some(Some(res)) = with_dense_scratch(|scratch| {
        let g = scratch.next_gen();
        scratch.try_fill_parents(g, cached)?;
        let mut current = slot;
        for _ in 0..cached.len().saturating_add(1) {
            match scratch.parent_of(g, current) {
                Some(None) => return Some(Some(current)),
                Some(Some(parent)) => current = parent,
                None => return Some(None),
            }
        }
        Some(None)
    }) {
        return res;
    }
    chain_root_in(&slot_parents(cached), cached.len(), slot)
}

const DENSE_SHARED_FLAG: u8 = 0x80;
const DENSE_HAS_GRANDCHILD: u8 = 0x40;
const DENSE_HAS_ANY_CHILD: u8 = 0x20;
const DENSE_EXACT_CHILD_MASK: u8 = 0x03;

/// Zero-allocation fast path for `chain_branch_root`.
///
/// Both root heads (`parent_slot().is_none()`) and forked non-root shared
/// heads (`is_shared_or_forked()` with `>= 3` exact children or `>= 2` exact
/// children where at least one has a resident child) act as shared-head
/// boundaries, so concurrent sessions sharing a longer preamble below a
/// shorter cached prompt each keep an independent branch root while a single
/// conversation's 2-way leaf/reply fork stays inside its branch budget.
pub(super) fn chain_branch_root_fast(cached: &VecDeque<CachedPrefix>, slot: i64) -> Option<i64> {
    if cached.is_empty() {
        return None;
    }
    match try_direct_chain_walk(cached, slot) {
        DirectChainResult::Absent => return None,
        DirectChainResult::Found(chain) if !chain.has_non_root_shared => {
            return if chain.len < 2 {
                None
            } else {
                Some(chain.slots[chain.len - 2])
            };
        }
        DirectChainResult::Found(_) | DirectChainResult::Fallback => {}
    }
    if let Some(Some(res)) = with_dense_scratch(|scratch| {
        let g = scratch.next_gen();
        let (_, has_non_root_shared) = scratch.try_fill_parents_with_shared(g, cached)?;
        let mut current = slot;
        if !has_non_root_shared {
            for _ in 0..cached.len().saturating_add(1) {
                match scratch.parent_of(g, current) {
                    None | Some(None) => return Some(None),
                    Some(Some(parent)) => match scratch.parent_of(g, parent) {
                        None | Some(None) => return Some(Some(current)),
                        Some(Some(_)) => current = parent,
                    },
                }
            }
            return Some(None);
        }
        scratch.fill_branch_meta_for_shared(g, cached);
        for _ in 0..cached.len().saturating_add(1) {
            let Some(parent_opt) = scratch.parent_of(g, current) else {
                return Some(None);
            };
            if scratch.is_shared_boundary(g, current) {
                return Some(None);
            }
            let Some(parent) = parent_opt else {
                return Some(None);
            };
            if scratch.is_shared_boundary(g, parent) {
                return Some(Some(current));
            }
            current = parent;
        }
        Some(None)
    }) {
        return res;
    }
    let has_non_root_shared = cached
        .iter()
        .any(|entry| entry.parent_slot().is_some() && entry.is_shared_or_forked());
    if !has_non_root_shared {
        let parents = slot_parents(cached);
        let mut current = slot;
        for _ in 0..cached.len().saturating_add(1) {
            match *parents.get(&current)? {
                None => return None,
                Some(parent) => match parents.get(&parent) {
                    None | Some(None) => return Some(current),
                    Some(Some(_)) => current = parent,
                },
            }
        }
        return None;
    }
    let mut slot_info: SlotMap<(Option<i64>, bool)> =
        SlotMap::with_capacity_and_hasher(cached.len(), SlotBuildHasher::default());
    let mut exact_counts: SlotMap<u8> =
        SlotMap::with_capacity_and_hasher(cached.len(), SlotBuildHasher::default());
    let mut has_any_child: SlotSet =
        SlotSet::with_capacity_and_hasher(cached.len(), SlotBuildHasher::default());
    for entry in cached {
        slot_info
            .entry(entry.slot)
            .or_insert_with(|| (entry.parent_slot(), entry.is_shared_or_forked()));
        if let Some(parent) = entry.parent_slot() {
            has_any_child.insert(parent);
            if !entry.is_reply() {
                let count = exact_counts.entry(parent).or_insert(0);
                if *count < 3 {
                    *count += 1;
                }
            }
        }
    }
    let mut has_grandchild: SlotSet = SlotSet::with_hasher(SlotBuildHasher::default());
    for entry in cached {
        if !entry.is_reply() && has_any_child.contains(&entry.slot) {
            if let Some(parent) = entry.parent_slot() {
                has_grandchild.insert(parent);
            }
        }
    }
    let is_shared_boundary = |s: i64| -> bool {
        match slot_info.get(&s) {
            None | Some(&(None, _)) => true,
            Some(&(Some(_), shared)) => {
                if !shared {
                    return false;
                }
                let exact_kids = exact_counts.get(&s).copied().unwrap_or(0);
                exact_kids >= 3 || (exact_kids >= 2 && has_grandchild.contains(&s))
            }
        }
    };
    let mut current = slot;
    for _ in 0..cached.len().saturating_add(1) {
        let &(parent_opt, _) = slot_info.get(&current)?;
        if is_shared_boundary(current) {
            return None;
        }
        let parent = parent_opt?;
        if is_shared_boundary(parent) {
            return Some(current);
        }
        current = parent;
    }
    None
}

/// Zero-`HashMap` fast path for `chain_ancestors`.
pub(super) fn chain_ancestors_fast(cached: &VecDeque<CachedPrefix>, parent: i64) -> Vec<i64> {
    if cached.is_empty() {
        return vec![parent];
    }
    match try_direct_chain_walk(cached, parent) {
        DirectChainResult::Found(chain) => return chain.slots[..chain.len].to_vec(),
        DirectChainResult::Absent => return vec![parent],
        DirectChainResult::Fallback => {}
    }
    if let Some(Some(protected)) = with_dense_scratch(|scratch| {
        let g = scratch.next_gen();
        scratch.try_fill_parents(g, cached)?;
        let mut protected = vec![parent];
        let mut current = scratch.parent_of(g, parent).flatten();
        while let Some(slot) = current {
            protected.push(slot);
            current = scratch.parent_of(g, slot).flatten();
        }
        Some(protected)
    }) {
        return protected;
    }
    let parents = slot_parents(cached);
    let mut protected = vec![parent];
    let mut current = parents.get(&parent).copied().flatten();
    while let Some(slot) = current {
        protected.push(slot);
        current = parents.get(&slot).copied().flatten();
    }
    protected
}

/// Zero-`HashMap`/`HashSet` fast path for `chain_members` on dense unique rings.
pub(super) fn chain_members_fast(cached: &VecDeque<CachedPrefix>, slot: i64) -> Vec<usize> {
    if cached.is_empty() {
        return Vec::new();
    }
    if let Some(Some(res)) = with_dense_scratch(|scratch| {
        let g = scratch.next_gen();
        if scratch.try_fill_parents(g, cached) != Some(false) {
            return None;
        }
        let mut current = slot;
        let mut root = None;
        for _ in 0..cached.len().saturating_add(1) {
            match scratch.parent_of(g, current) {
                Some(None) => {
                    root = Some(current);
                    break;
                }
                Some(Some(parent)) => current = parent,
                None => break,
            }
        }
        let Some(root) = root else {
            return Some(Vec::new());
        };
        Some(scratch.collect_subtree_indices(g, cached, root))
    }) {
        return res;
    }
    let parents = slot_parents(cached);
    let Some(root) = chain_root_in(&parents, cached.len(), slot) else {
        return Vec::new();
    };
    let children = children_by_parent(cached);
    let mut members: SlotSet = SlotSet::with_hasher(SlotBuildHasher::default());
    members.insert(root);
    let mut pending = vec![root];
    while let Some(slot) = pending.pop() {
        if let Some(kids) = children.get(&slot) {
            for &child in kids {
                if members.insert(child) {
                    pending.push(child);
                }
            }
        }
    }
    cached
        .iter()
        .enumerate()
        .filter(|(_, entry)| members.contains(&entry.slot))
        .map(|(index, _)| index)
        .collect()
}

/// Zero-`HashMap`/`HashSet` fast path for `chain_branch_members` on dense
/// unique rings, stopping at any nested forked shared-head boundary below
/// `branch`.
pub(super) fn chain_branch_members_fast(
    cached: &VecDeque<CachedPrefix>,
    branch: i64,
) -> Vec<usize> {
    if cached.is_empty() {
        return Vec::new();
    }
    if let Some(Some(res)) = with_dense_scratch(|scratch| {
        let g = scratch.next_gen();
        let (has_dup, has_non_root_shared) = scratch.try_fill_parents_with_shared(g, cached)?;
        if has_dup {
            return None;
        }
        if has_non_root_shared {
            scratch.fill_branch_meta_for_shared(g, cached);
            for i in 0..scratch.shared_slots.len() {
                let s_idx = scratch.shared_slots[i];
                let s = s_idx as i64;
                if s != branch && scratch.is_shared_boundary(g, s) {
                    scratch.parent_val[s_idx] = SLOT_HEAD_PARENT;
                }
            }
        }
        Some(scratch.collect_subtree_indices(g, cached, branch))
    }) {
        return res;
    }
    let has_non_root_shared = cached
        .iter()
        .any(|entry| entry.parent_slot().is_some() && entry.is_shared_or_forked());
    if !has_non_root_shared {
        let children = children_by_parent(cached);
        let mut members: SlotSet = SlotSet::with_hasher(SlotBuildHasher::default());
        members.insert(branch);
        let mut pending = vec![branch];
        while let Some(slot) = pending.pop() {
            if let Some(kids) = children.get(&slot) {
                for &child in kids {
                    if members.insert(child) {
                        pending.push(child);
                    }
                }
            }
        }
        return cached
            .iter()
            .enumerate()
            .filter(|(_, entry)| members.contains(&entry.slot))
            .map(|(index, _)| index)
            .collect();
    }
    let mut slot_info: SlotMap<(Option<i64>, bool)> =
        SlotMap::with_capacity_and_hasher(cached.len(), SlotBuildHasher::default());
    let mut exact_counts: SlotMap<u8> =
        SlotMap::with_capacity_and_hasher(cached.len(), SlotBuildHasher::default());
    for entry in cached {
        slot_info
            .entry(entry.slot)
            .or_insert_with(|| (entry.parent_slot(), entry.is_shared_or_forked()));
        if !entry.is_reply() {
            if let Some(parent) = entry.parent_slot() {
                let count = exact_counts.entry(parent).or_insert(0);
                if *count < 3 {
                    *count += 1;
                }
            }
        }
    }
    let children = children_by_parent(cached);
    let mut has_grandchild: SlotSet = SlotSet::with_hasher(SlotBuildHasher::default());
    for entry in cached {
        if !entry.is_reply() && children.contains_key(&entry.slot) {
            if let Some(parent) = entry.parent_slot() {
                has_grandchild.insert(parent);
            }
        }
    }
    let is_shared_boundary = |s: i64| -> bool {
        match slot_info.get(&s) {
            Some(&(None, _)) => true,
            Some(&(Some(_), shared)) => {
                if !shared {
                    return false;
                }
                let exact_kids = exact_counts.get(&s).copied().unwrap_or(0);
                exact_kids >= 3 || (exact_kids >= 2 && has_grandchild.contains(&s))
            }
            None => false,
        }
    };
    let mut members: SlotSet = SlotSet::with_hasher(SlotBuildHasher::default());
    members.insert(branch);
    let mut pending = vec![branch];
    while let Some(slot) = pending.pop() {
        if let Some(kids) = children.get(&slot) {
            for &child in kids {
                if !is_shared_boundary(child) && members.insert(child) {
                    pending.push(child);
                }
            }
        }
    }
    cached
        .iter()
        .enumerate()
        .filter(|(_, entry)| members.contains(&entry.slot))
        .map(|(index, _)| index)
        .collect()
}

/// Zero-`HashMap`/`HashSet` single-pass dense-slot fast path for
/// `slots_with_live_subtree`.
#[cfg(test)]
pub(super) fn slots_with_live_subtree_fast(cached: &VecDeque<CachedPrefix>) -> Vec<i64> {
    if cached.is_empty() {
        return Vec::new();
    }
    if let Some(Some(blocked)) = with_dense_scratch(|scratch| {
        let g = scratch.next_gen();
        scratch.pinned_slots.clear();
        let (s0, s1) = cached.as_slices();
        for entry in s0.iter().chain(s1.iter()) {
            let Ok(idx) = usize::try_from(entry.slot) else {
                return None;
            };
            if idx >= DENSE_SLOT_LIMIT {
                return None;
            }
            let encoded = match entry.parent_slot() {
                None => SLOT_HEAD_PARENT,
                Some(parent) => {
                    if parent == SLOT_HEAD_PARENT {
                        return None;
                    }
                    parent
                }
            };
            scratch.ensure_parents(idx);
            if scratch.parent_gen[idx] != g {
                scratch.parent_gen[idx] = g;
                scratch.parent_val[idx] = encoded;
            }
            if entry.in_use {
                scratch.pinned_slots.push(entry.slot);
            }
        }
        if scratch.pinned_slots.is_empty() {
            return Some(Vec::new());
        }
        let mut blocked = Vec::with_capacity(scratch.pinned_slots.len());
        let mut sparse_seen: Option<SlotSet> = None;
        for i in 0..scratch.pinned_slots.len() {
            let mut current = Some(scratch.pinned_slots[i]);
            while let Some(slot) = current {
                let inserted = match usize::try_from(slot) {
                    Ok(idx) if idx < DENSE_SLOT_LIMIT => {
                        scratch.ensure_seen(idx);
                        if scratch.seen_gen[idx] == g {
                            false
                        } else {
                            scratch.seen_gen[idx] = g;
                            true
                        }
                    }
                    _ => sparse_seen
                        .get_or_insert_with(|| SlotSet::with_hasher(SlotBuildHasher::default()))
                        .insert(slot),
                };
                if !inserted {
                    break;
                }
                blocked.push(slot);
                current = scratch.parent_of(g, slot).flatten();
            }
        }
        Some(blocked)
    }) {
        return blocked;
    }
    if !cached.iter().any(|entry| entry.in_use) {
        return Vec::new();
    }
    let parents: SlotMap<Option<i64>> = slot_parents(cached);
    let mut blocked = Vec::new();
    let mut seen: SlotSet = SlotSet::with_hasher(SlotBuildHasher::default());
    for entry in cached.iter().filter(|entry| entry.in_use) {
        let mut current = Some(entry.slot);
        while let Some(slot) = current {
            if !seen.insert(slot) {
                break;
            }
            blocked.push(slot);
            current = parents.get(&slot).copied().flatten();
        }
    }
    blocked
}

/// Zero-allocation single-slot live-subtree test plus same-slot presence check.
///
/// Returns `(in_live_subtree, has_same_slot)`, matching
/// `(slots_with_live_subtree(cached).contains(&target_slot), cached.iter().any(|e| e.slot == target_slot))`
/// identically (including orphaned parent references and duplicate-slot rings)
/// while skipping parent-table writes and allocations whenever no entry is
/// `in_use` or `target_slot` is unreferenced.
pub(super) fn slot_has_live_subtree_and_present_fast(
    cached: &VecDeque<CachedPrefix>,
    target_slot: i64,
) -> (bool, bool) {
    if cached.is_empty() {
        return (false, false);
    }
    let mut has_same_slot = false;
    let mut any_in_use = false;
    let mut target_referenced = false;
    let mut needs_walk = false;
    let (s0, s1) = cached.as_slices();
    'probe: for slice in [s0, s1] {
        for entry in slice {
            if entry.slot == target_slot {
                if entry.in_use {
                    return (true, true);
                }
                has_same_slot = true;
                target_referenced = true;
                if any_in_use {
                    needs_walk = true;
                    break 'probe;
                }
            } else {
                if entry.in_use {
                    any_in_use = true;
                    if target_referenced {
                        needs_walk = true;
                        break 'probe;
                    }
                }
                if !target_referenced && entry.parent_slot() == Some(target_slot) {
                    target_referenced = true;
                    if any_in_use {
                        needs_walk = true;
                        break 'probe;
                    }
                }
            }
        }
    }
    if !needs_walk {
        return (false, has_same_slot);
    }
    if let Some(Some((hit, found_same))) = with_dense_scratch(|scratch| {
        let g = scratch.next_gen();
        scratch.pinned_slots.clear();
        let mut found_same = has_same_slot;
        for slice in [s0, s1] {
            for entry in slice {
                if !found_same && entry.slot == target_slot {
                    if entry.in_use {
                        return Some((true, true));
                    }
                    found_same = true;
                }
                let Ok(idx) = usize::try_from(entry.slot) else {
                    return None;
                };
                if idx >= DENSE_SLOT_LIMIT {
                    return None;
                }
                let encoded = match entry.parent_slot() {
                    None => SLOT_HEAD_PARENT,
                    Some(parent) => {
                        if parent == SLOT_HEAD_PARENT {
                            return None;
                        }
                        parent
                    }
                };
                scratch.ensure_parents(idx);
                if scratch.parent_gen[idx] != g {
                    scratch.parent_gen[idx] = g;
                    scratch.parent_val[idx] = encoded;
                }
                if entry.in_use {
                    scratch.pinned_slots.push(entry.slot);
                }
            }
        }
        let mut sparse_seen: Option<SlotSet> = None;
        for i in 0..scratch.pinned_slots.len() {
            let mut current = Some(scratch.pinned_slots[i]);
            while let Some(slot) = current {
                if slot == target_slot {
                    return Some((true, found_same));
                }
                let inserted = match usize::try_from(slot) {
                    Ok(idx) if idx < DENSE_SLOT_LIMIT => {
                        scratch.ensure_seen(idx);
                        if scratch.seen_gen[idx] == g {
                            false
                        } else {
                            scratch.seen_gen[idx] = g;
                            true
                        }
                    }
                    _ => sparse_seen
                        .get_or_insert_with(|| SlotSet::with_hasher(SlotBuildHasher::default()))
                        .insert(slot),
                };
                if !inserted {
                    break;
                }
                current = scratch.parent_of(g, slot).flatten();
            }
        }
        Some((false, found_same))
    }) {
        return (hit, found_same);
    }
    if !has_same_slot {
        has_same_slot = s0
            .iter()
            .chain(s1.iter())
            .any(|entry| entry.slot == target_slot);
    }
    let parents: SlotMap<Option<i64>> = slot_parents(cached);
    let mut seen: SlotSet = SlotSet::with_hasher(SlotBuildHasher::default());
    for entry in s0.iter().chain(s1.iter()).filter(|entry| entry.in_use) {
        let mut current = Some(entry.slot);
        while let Some(slot) = current {
            if slot == target_slot {
                return (true, has_same_slot);
            }
            if !seen.insert(slot) {
                break;
            }
            current = parents.get(&slot).copied().flatten();
        }
    }
    (false, has_same_slot)
}

/// Conflict-first, zero-`Vec<i64>` check for whether any entry matching
/// `matches` exists and whether any matching entry belongs to a live subtree.
///
/// Returns `(any_match, any_match_in_live_subtree)` in O(R) without allocating
/// a blocked-slot list or running O(R * |blocked|) linear `.contains()` scans,
/// and returns `(false, false)` / `(true, false)` in a single read-only scan
/// whenever no entry matches or no entry is `in_use`.
pub(super) fn any_matching_in_live_subtree_fast(
    cached: &VecDeque<CachedPrefix>,
    mut matches: impl FnMut(&CachedPrefix) -> bool,
) -> (bool, bool) {
    if cached.is_empty() {
        return (false, false);
    }
    let mut any_match = false;
    let mut any_in_use = false;
    let (s0, s1) = cached.as_slices();
    for entry in s0.iter().chain(s1.iter()) {
        if matches(entry) {
            if entry.in_use {
                return (true, true);
            }
            any_match = true;
        } else if entry.in_use {
            any_in_use = true;
        }
    }
    if !any_match {
        return (false, false);
    }
    if !any_in_use {
        return (true, false);
    }
    if let Some(Some(blocked)) = with_dense_scratch(|scratch| {
        let g = scratch.next_gen();
        scratch.pinned_slots.clear();
        for entry in s0.iter().chain(s1.iter()) {
            let Ok(idx) = usize::try_from(entry.slot) else {
                return None;
            };
            if idx >= DENSE_SLOT_LIMIT {
                return None;
            }
            let encoded = match entry.parent_slot() {
                None => SLOT_HEAD_PARENT,
                Some(parent) => {
                    if parent == SLOT_HEAD_PARENT {
                        return None;
                    }
                    parent
                }
            };
            scratch.ensure_parents(idx);
            if scratch.parent_gen[idx] != g {
                scratch.parent_gen[idx] = g;
                scratch.parent_val[idx] = encoded;
            }
            if entry.in_use {
                scratch.pinned_slots.push(entry.slot);
            }
            if matches(entry) {
                scratch.ensure_meta(idx);
                scratch.meta_gen[idx] = g;
            }
        }
        let mut sparse_seen: Option<SlotSet> = None;
        for i in 0..scratch.pinned_slots.len() {
            let mut current = Some(scratch.pinned_slots[i]);
            while let Some(slot) = current {
                let inserted = match usize::try_from(slot) {
                    Ok(idx) if idx < DENSE_SLOT_LIMIT => {
                        if idx < scratch.meta_gen.len() && scratch.meta_gen[idx] == g {
                            return Some(true);
                        }
                        scratch.ensure_seen(idx);
                        if scratch.seen_gen[idx] == g {
                            false
                        } else {
                            scratch.seen_gen[idx] = g;
                            true
                        }
                    }
                    _ => sparse_seen
                        .get_or_insert_with(|| SlotSet::with_hasher(SlotBuildHasher::default()))
                        .insert(slot),
                };
                if !inserted {
                    break;
                }
                current = scratch.parent_of(g, slot).flatten();
            }
        }
        Some(false)
    }) {
        return (true, blocked);
    }
    let parents: SlotMap<Option<i64>> = slot_parents(cached);
    let mut matched: SlotSet = SlotSet::with_hasher(SlotBuildHasher::default());
    for entry in s0.iter().chain(s1.iter()) {
        if matches(entry) {
            matched.insert(entry.slot);
        }
    }
    let mut seen: SlotSet = SlotSet::with_hasher(SlotBuildHasher::default());
    for entry in s0.iter().chain(s1.iter()).filter(|entry| entry.in_use) {
        let mut current = Some(entry.slot);
        while let Some(slot) = current {
            if matched.contains(&slot) {
                return (true, true);
            }
            if !seen.insert(slot) {
                break;
            }
            current = parents.get(&slot).copied().flatten();
        }
    }
    (true, false)
}

/// Zero-`Vec<i64>` O(1)-lookup membership set of every slot whose subtree has a
/// live reader. Returns `None` when no entry in `cached` is `in_use`.
pub(super) fn live_subtree_presence_fast(cached: &VecDeque<CachedPrefix>) -> Option<SlotPresence> {
    if cached.is_empty() {
        return None;
    }
    if let Some(Some(result)) = with_dense_scratch(|scratch| {
        let g = scratch.next_gen();
        scratch.pinned_slots.clear();
        let (s0, s1) = cached.as_slices();
        for entry in s0.iter().chain(s1.iter()) {
            let Ok(idx) = usize::try_from(entry.slot) else {
                return None;
            };
            if idx >= DENSE_SLOT_LIMIT {
                return None;
            }
            let encoded = match entry.parent_slot() {
                None => SLOT_HEAD_PARENT,
                Some(parent) => {
                    if parent == SLOT_HEAD_PARENT {
                        return None;
                    }
                    parent
                }
            };
            scratch.ensure_parents(idx);
            if scratch.parent_gen[idx] != g {
                scratch.parent_gen[idx] = g;
                scratch.parent_val[idx] = encoded;
            }
            if entry.in_use {
                scratch.pinned_slots.push(entry.slot);
            }
        }
        if scratch.pinned_slots.is_empty() {
            return Some(None);
        }
        let mut bits = [0u64; DENSE_WORDS];
        let mut overflow: Option<SlotSet> = None;
        for i in 0..scratch.pinned_slots.len() {
            let mut current = Some(scratch.pinned_slots[i]);
            while let Some(slot) = current {
                let inserted = match usize::try_from(slot) {
                    Ok(idx) if idx < DENSE_SLOT_LIMIT => {
                        let word = idx >> 6;
                        let mask = 1u64 << (idx & 63);
                        if (bits[word] & mask) != 0 {
                            false
                        } else {
                            bits[word] |= mask;
                            true
                        }
                    }
                    _ => overflow
                        .get_or_insert_with(|| SlotSet::with_hasher(SlotBuildHasher::default()))
                        .insert(slot),
                };
                if !inserted {
                    break;
                }
                current = scratch.parent_of(g, slot).flatten();
            }
        }
        if let Some(mut set) = overflow {
            for (w, &word) in bits.iter().enumerate() {
                let mut rem = word;
                while rem != 0 {
                    let b = rem.trailing_zeros() as usize;
                    set.insert(((w << 6) + b) as i64);
                    rem &= rem - 1;
                }
            }
            return Some(Some(SlotPresence::Sparse(set)));
        }
        Some(Some(SlotPresence::Dense(bits)))
    }) {
        return result;
    }
    if !cached.iter().any(|entry| entry.in_use) {
        return None;
    }
    let parents: SlotMap<Option<i64>> = slot_parents(cached);
    let mut seen: SlotSet = SlotSet::with_hasher(SlotBuildHasher::default());
    for entry in cached.iter().filter(|entry| entry.in_use) {
        let mut current = Some(entry.slot);
        while let Some(slot) = current {
            if !seen.insert(slot) {
                break;
            }
            current = parents.get(&slot).copied().flatten();
        }
    }
    Some(SlotPresence::Sparse(seen))
}

/// Single-pass, zero-`HashMap` fast path for `Serving::idle_cached_reclaimable_pages`.
///
/// Computes the exact sum of `entry.lease.len()` over all entries not protected
/// by `entry.in_use` or any `in_use` descendant via first-wins `parent_slot`
/// links, falling back to exact `SlotMap<usize>` index semantics on duplicate,
/// negative, out-of-range, or re-entrant rings.
pub(super) fn idle_cached_reclaimable_pages_fast(cached: &VecDeque<CachedPrefix>) -> usize {
    let len = cached.len();
    if len == 0 {
        return 0;
    }
    let (s0, s1) = cached.as_slices();
    if let Some(Some(reclaimable)) = with_dense_scratch(|scratch| {
        let g = scratch.next_gen();
        scratch.pinned_slots.clear();
        let mut total_pages = 0usize;
        let mut live_pages = 0usize;
        let mut any_live_has_parent = false;
        let mut peak_slot = 0usize;
        for slice in [s0, s1] {
            for entry in slice {
                let Ok(idx) = usize::try_from(entry.slot) else {
                    return None;
                };
                if idx >= DENSE_SLOT_LIMIT {
                    return None;
                }
                let encoded = match entry.parent_slot() {
                    None => SLOT_HEAD_PARENT,
                    Some(parent) => {
                        if parent == SLOT_HEAD_PARENT {
                            return None;
                        }
                        parent
                    }
                };
                let lease_pages = entry.lease.as_ref().map_or(0, ember_core::PageLease::len);
                let Ok(lease_u32) = u32::try_from(lease_pages) else {
                    return None;
                };
                if idx >= peak_slot {
                    peak_slot = idx + 1;
                }
                if idx >= scratch.parent_gen.len() || idx >= scratch.idx_val.len() {
                    scratch.ensure_parents_and_idx(idx);
                }
                if scratch.parent_gen[idx] == g {
                    // Duplicate slot: defer to exact index-based fallback.
                    return None;
                }
                scratch.parent_gen[idx] = g;
                scratch.parent_val[idx] = encoded;
                scratch.idx_val[idx] = lease_u32;
                total_pages += lease_pages;
                if entry.in_use {
                    live_pages += lease_pages;
                    if encoded != SLOT_HEAD_PARENT {
                        any_live_has_parent = true;
                    }
                    scratch.pinned_slots.push(entry.slot);
                }
            }
        }
        if peak_slot > scratch.last_peak_slot {
            scratch.last_peak_slot = peak_slot;
        }
        if !any_live_has_parent {
            return Some(total_pages - live_pages);
        }
        let mut protected_pages = 0usize;
        for i in 0..scratch.pinned_slots.len() {
            let mut current = Some(scratch.pinned_slots[i]);
            while let Some(slot) = current {
                let Ok(sidx) = usize::try_from(slot) else {
                    break;
                };
                if sidx >= scratch.parent_gen.len() || scratch.parent_gen[sidx] != g {
                    break;
                }
                scratch.ensure_seen(sidx);
                if scratch.seen_gen[sidx] == g {
                    break;
                }
                scratch.seen_gen[sidx] = g;
                protected_pages += scratch.idx_val[sidx] as usize;
                let parent = scratch.parent_val[sidx];
                current = (parent != SLOT_HEAD_PARENT).then_some(parent);
            }
        }
        Some(total_pages - protected_pages)
    }) {
        return reclaimable;
    }
    let mut total_pages = 0usize;
    let mut live_pages = 0usize;
    let mut any_live_has_parent = false;
    for entry in s0.iter().chain(s1.iter()) {
        let lease_pages = entry.lease.as_ref().map_or(0, ember_core::PageLease::len);
        total_pages += lease_pages;
        if entry.in_use {
            live_pages += lease_pages;
            if entry.parent_slot().is_some() {
                any_live_has_parent = true;
            }
        }
    }
    if !any_live_has_parent {
        return total_pages - live_pages;
    }
    let mut slot_to_idx: SlotMap<usize> =
        SlotMap::with_capacity_and_hasher(len, SlotBuildHasher::default());
    for (idx, entry) in s0.iter().chain(s1.iter()).enumerate() {
        slot_to_idx.entry(entry.slot).or_insert(idx);
    }
    let mut protected = vec![false; len];
    for (idx, entry) in s0.iter().chain(s1.iter()).enumerate() {
        if !entry.in_use {
            continue;
        }
        let mut cur = idx;
        let mut hops = 0usize;
        while !protected[cur] && hops <= len {
            protected[cur] = true;
            hops += 1;
            let Some(parent_slot) = entry_at(s0, s1, cur).parent_slot() else {
                break;
            };
            let Some(&pidx) = slot_to_idx.get(&parent_slot) else {
                break;
            };
            cur = pidx;
        }
    }
    s0.iter()
        .chain(s1.iter())
        .enumerate()
        .filter(|&(idx, _)| !protected[idx])
        .map(|(_, entry)| entry.lease.as_ref().map_or(0, ember_core::PageLease::len))
        .sum()
}

#[inline(always)]
pub(super) fn slot_bloom_bit(slot: i64) -> u64 {
    1u64 << ((slot as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58)
}

#[inline(always)]
fn entry_at<'a>(s0: &'a [CachedPrefix], s1: &'a [CachedPrefix], idx: usize) -> &'a CachedPrefix {
    if idx < s0.len() {
        &s0[idx]
    } else {
        &s1[idx - s0.len()]
    }
}

#[inline]
fn find_slot_from(
    s0: &[CachedPrefix],
    s1: &[CachedPrefix],
    start: usize,
    wanted: i64,
) -> Option<usize> {
    if start < s0.len() {
        if let Some(rel) = s0[start..].iter().position(|entry| entry.slot == wanted) {
            return Some(start + rel);
        }
        s1.iter()
            .position(|entry| entry.slot == wanted)
            .map(|rel| s0.len() + rel)
    } else {
        let off = start - s0.len();
        s1.get(off..)?
            .iter()
            .position(|entry| entry.slot == wanted)
            .map(|rel| start + rel)
    }
}

#[inline]
fn find_slot_rev_before(
    s0: &[CachedPrefix],
    s1: &[CachedPrefix],
    end: usize,
    wanted: i64,
) -> Option<usize> {
    if end > s0.len() {
        let end1 = (end - s0.len()).min(s1.len());
        if let Some(rev) = s1[..end1].iter().rposition(|entry| entry.slot == wanted) {
            return Some(s0.len() + rev);
        }
    }
    let end0 = end.min(s0.len());
    s0[..end0].iter().rposition(|entry| entry.slot == wanted)
}

enum AncestorWalk {
    Absent,
    Head(usize),
    SharedCandidate(usize),
    Chain {
        slots: [i64; MAX_LINEAR_BRANCH],
        indices: [usize; MAX_LINEAR_BRANCH],
        len: usize,
        head: Option<(i64, usize)>,
        head_needs_fork_check: bool,
    },
    Complex,
}

/// Walk `start_slot -> parent -> ... -> head` adaptively across both
/// newest-first (`push_front`) and oldest-first (`push_back`) deque orderings:
/// `len == 0` stays strictly first-wins forward for `Head`/`SharedCandidate`,
/// and subsequent parent hops follow the observed chain direction (`idx + 1..`
/// or `(0..idx).rev()`), avoiding O(depth * N) wraparound rescans while
/// `try_linear_branch`'s full-ring verification still rejects any duplicate
/// slot to `LinearBranch::Complex`.
fn walk_ancestor_chain(
    s0: &[CachedPrefix],
    s1: &[CachedPrefix],
    start_slot: i64,
    max_len: usize,
) -> AncestorWalk {
    let cap = max_len.min(MAX_LINEAR_BRANCH);
    let mut slots = [0i64; MAX_LINEAR_BRANCH];
    let mut indices = [0usize; MAX_LINEAR_BRANCH];
    let mut len = 0usize;
    let mut cur = start_slot;
    let mut prev_idx = 0usize;
    let mut prefer_reverse = false;

    loop {
        let found = if len == 0 {
            find_slot_from(s0, s1, 0, cur)
        } else if prefer_reverse {
            if let Some(idx) = find_slot_rev_before(s0, s1, prev_idx, cur) {
                Some(idx)
            } else {
                let fwd = find_slot_from(s0, s1, prev_idx + 1, cur);
                if fwd.is_some() {
                    prefer_reverse = false;
                }
                fwd
            }
        } else if prev_idx > 0 && entry_at(s0, s1, prev_idx - 1).slot == cur {
            prefer_reverse = true;
            Some(prev_idx - 1)
        } else if let Some(idx) = find_slot_from(s0, s1, prev_idx + 1, cur) {
            Some(idx)
        } else {
            let rev = find_slot_rev_before(s0, s1, prev_idx, cur);
            if rev.is_some() {
                prefer_reverse = true;
            }
            rev
        };
        let Some(idx) = found else {
            return if len == 0 {
                AncestorWalk::Absent
            } else {
                AncestorWalk::Chain {
                    slots,
                    indices,
                    len,
                    head: None,
                    head_needs_fork_check: false,
                }
            };
        };
        let entry = entry_at(s0, s1, idx);
        match entry.parent_slot() {
            None => {
                return if len == 0 {
                    AncestorWalk::Head(idx)
                } else {
                    AncestorWalk::Chain {
                        slots,
                        indices,
                        len,
                        head: Some((cur, idx)),
                        head_needs_fork_check: false,
                    }
                };
            }
            Some(parent) => {
                if entry.is_shared_or_forked() {
                    return if len == 0 {
                        AncestorWalk::SharedCandidate(idx)
                    } else {
                        AncestorWalk::Chain {
                            slots,
                            indices,
                            len,
                            head: Some((cur, idx)),
                            head_needs_fork_check: true,
                        }
                    };
                }
                if len == cap || slots[..len].contains(&cur) {
                    return AncestorWalk::Complex;
                }
                slots[len] = cur;
                indices[len] = idx;
                len += 1;
                cur = parent;
                prev_idx = idx;
            }
        }
    }
}

/// Classification of `slot`'s branch from a single-pass forward walk plus
/// range/bloom fork and duplicate verification.
pub(super) enum LinearBranch {
    /// `slot` is a head (root or forked shared head) or absent from `cached`.
    HeadOrAbsent,
    /// Exact unforked linear branch `[slot, parent, ..., branch_root]`
    /// (excluding any shared head), proven free of duplicates and forks in
    /// `cached`, with `1 <= len <= max_len`.
    Linear {
        indices: [usize; MAX_LINEAR_BRANCH],
        len: usize,
    },
    /// Forked, cyclic, duplicate-slot, or longer than `max_len`.
    Complex,
}

/// Fast single-pass linear-branch verifier for `branch_fits_budget` and
/// `enforce_branch_budget`.
pub(super) fn try_linear_branch(
    cached: &VecDeque<CachedPrefix>,
    slot: i64,
    max_len: usize,
) -> LinearBranch {
    let (s0, s1) = cached.as_slices();
    let (slots, indices, len, head, head_needs_fork_check) =
        match walk_ancestor_chain(s0, s1, slot, max_len) {
            AncestorWalk::Absent | AncestorWalk::Head(_) => return LinearBranch::HeadOrAbsent,
            AncestorWalk::SharedCandidate(head_idx) => {
                let mut head_exact_children = 0usize;
                for (idx, entry) in s0.iter().chain(s1.iter()).enumerate() {
                    if entry.slot == slot && idx != head_idx {
                        return LinearBranch::Complex;
                    }
                    if entry.parent_slot() == Some(slot) && !entry.is_reply() {
                        head_exact_children += 1;
                    }
                }
                return if head_exact_children >= 3 {
                    LinearBranch::HeadOrAbsent
                } else {
                    LinearBranch::Complex
                };
            }
            AncestorWalk::Complex => return LinearBranch::Complex,
            AncestorWalk::Chain {
                slots,
                indices,
                len,
                head,
                head_needs_fork_check,
            } => (slots, indices, len, head, head_needs_fork_check),
        };
    let path = &slots[..len];
    let mut min_slot = path[0];
    let mut max_slot = path[0];
    let mut bloom = slot_bloom_bit(path[0]);
    for &s in &path[1..] {
        min_slot = min_slot.min(s);
        max_slot = max_slot.max(s);
        bloom |= slot_bloom_bit(s);
    }
    let (has_head, head_slot, head_idx) = match head {
        Some((s, i)) => (true, s, i),
        None => (false, 0, 0),
    };
    let min_head_exact = if len >= 2 && !entry_at(s0, s1, indices[len - 1]).is_reply() {
        2
    } else {
        3
    };
    let mut head_exact_children = 0usize;
    let mut verify_slice = |slice: &[CachedPrefix], base: usize| -> bool {
        for (rel, entry) in slice.iter().enumerate() {
            let idx = base + rel;
            let s = entry.slot;
            if has_head && s == head_slot && idx != head_idx {
                return false;
            }
            let p_opt = entry.parent_slot();
            if head_needs_fork_check && p_opt == Some(head_slot) && !entry.is_reply() {
                head_exact_children += 1;
            }
            if s >= min_slot && s <= max_slot && (bloom & slot_bloom_bit(s)) != 0 {
                if let Some(pos) = path.iter().position(|&ps| ps == s) {
                    if idx != indices[pos] {
                        return false;
                    }
                    continue;
                }
            }
            if let Some(p) = p_opt {
                if p >= min_slot
                    && p <= max_slot
                    && (bloom & slot_bloom_bit(p)) != 0
                    && path.contains(&p)
                {
                    return false;
                }
            }
        }
        true
    };
    // Verify the local span `[lo_idx..=hi_idx]` covering the branch turns first
    // so reply-leaf forks interleaved with the branch bail out immediately in
    // O(branch_span) instead of scanning half the ring, while unforked linear
    // branches still verify every index `0..total_len` exactly once.
    let mut lo_idx = indices[0];
    let mut hi_idx = indices[0];
    for &i in &indices[1..len] {
        lo_idx = lo_idx.min(i);
        hi_idx = hi_idx.max(i);
    }
    let total_len = s0.len() + s1.len();
    let verify_range =
        |verify_slice: &mut dyn FnMut(&[CachedPrefix], usize) -> bool, start: usize, end: usize| {
            if start >= end {
                return true;
            }
            let s0_end = end.min(s0.len());
            if start < s0_end && !verify_slice(&s0[start..s0_end], start) {
                return false;
            }
            if end > s0.len() {
                let s1_start = start.saturating_sub(s0.len());
                let s1_end = end - s0.len();
                if s1_start < s1_end && !verify_slice(&s1[s1_start..s1_end], s0.len() + s1_start) {
                    return false;
                }
            }
            true
        };
    let span_end = (hi_idx + 1).min(total_len);
    if !verify_range(&mut verify_slice, lo_idx, span_end)
        || !verify_range(&mut verify_slice, 0, lo_idx)
        || !verify_range(&mut verify_slice, span_end, total_len)
        || (head_needs_fork_check && head_exact_children < min_head_exact)
    {
        return LinearBranch::Complex;
    }
    LinearBranch::Linear { indices, len }
}

/// Fused single-pass pre-insert scan result for
/// `insert_checkpoint_releasing_with_victims_and_chain`.
pub(super) struct InsertPrecheck {
    pub(super) has_same_slot: bool,
    pub(super) parent: Option<usize>,
    pub(super) resident_pages: u64,
    /// When `Some((indices, len))`, `parent` was proven to be the tip of an
    /// unforked, duplicate-free linear branch of `len` entries (`len == 0` when
    /// `parent` is a head) and no existing entry has `parent_slot == Some(slot)`.
    /// Provided no same-slot replacement or capacity eviction mutates `cached`,
    /// pushing `slot` at index 0 produces the exact linear branch
    /// `[0, indices[0] + 1, ..., indices[len - 1] + 1]` of length `len + 1`.
    pub(super) linear_parent_branch: Option<([usize; MAX_LINEAR_BRANCH], usize)>,
}

/// Fuse same-slot detection, parent resolution, resident page summation, and
/// unforked linear-branch certification into one contiguous scan over `cached`.
pub(super) fn precheck_checkpoint_insert(
    cached: &VecDeque<CachedPrefix>,
    slot: i64,
    parent_slot: Option<i64>,
    count_pages: bool,
    page: usize,
    budget: usize,
) -> InsertPrecheck {
    let (s0, s1) = cached.as_slices();
    let mut chain_slots = [0i64; MAX_LINEAR_BRANCH];
    let mut chain_indices = [0usize; MAX_LINEAR_BRANCH];
    let mut chain_len = 0usize;
    let mut head: Option<(i64, usize)> = None;
    let mut head_needs_fork_check = false;
    let mut linear_ok = false;

    if let Some(wanted) = parent_slot {
        if cached.len() >= budget && budget > 0 {
            let max_parent = budget.saturating_add(1).min(MAX_LINEAR_BRANCH - 1);
            match walk_ancestor_chain(s0, s1, wanted, max_parent) {
                AncestorWalk::Head(h_idx) => {
                    head = Some((wanted, h_idx));
                    linear_ok = true;
                }
                AncestorWalk::SharedCandidate(h_idx) => {
                    head = Some((wanted, h_idx));
                    head_needs_fork_check = true;
                    linear_ok = true;
                }
                AncestorWalk::Chain {
                    slots,
                    indices,
                    len,
                    head: walk_head,
                    head_needs_fork_check: needs_check,
                } => {
                    chain_slots = slots;
                    chain_indices = indices;
                    chain_len = len;
                    head = walk_head;
                    head_needs_fork_check = needs_check;
                    linear_ok = true;
                }
                AncestorWalk::Absent | AncestorWalk::Complex => {}
            }
        }
    }

    let mut min_slot = 0i64;
    let mut max_slot = 0i64;
    let mut bloom = 0u64;
    if linear_ok && chain_len > 0 {
        min_slot = chain_slots[0];
        max_slot = chain_slots[0];
        bloom = slot_bloom_bit(chain_slots[0]);
        for &s in &chain_slots[1..chain_len] {
            min_slot = min_slot.min(s);
            max_slot = max_slot.max(s);
            bloom |= slot_bloom_bit(s);
        }
    }
    let (has_head, head_slot, head_idx) = match head {
        Some((s, i)) => (true, s, i),
        None => (false, 0, 0),
    };

    let mut has_same_slot = false;
    let mut parent: Option<usize> = None;
    let mut resident_pages = 0u64;
    let mut head_children = 0usize;
    let path = &chain_slots[..chain_len];

    let mut scan_slice = |slice: &[CachedPrefix], base: usize| {
        for (rel, entry) in slice.iter().enumerate() {
            let idx = base + rel;
            let s = entry.slot;
            if s == slot {
                has_same_slot = true;
            }
            if parent.is_none() && parent_slot == Some(s) && !entry.poisoned {
                parent = Some(idx);
            }
            if count_pages {
                resident_pages += entry.pages(page);
            }
            if linear_ok {
                let p_opt = entry.parent_slot();
                if p_opt == Some(slot) || (has_head && s == head_slot && idx != head_idx) {
                    linear_ok = false;
                    continue;
                }
                if head_needs_fork_check && p_opt == Some(head_slot) && !entry.is_reply() {
                    head_children += 1;
                }
                if chain_len > 0 {
                    if s >= min_slot && s <= max_slot && (bloom & slot_bloom_bit(s)) != 0 {
                        if let Some(pos) = path.iter().position(|&ps| ps == s) {
                            if idx != chain_indices[pos] {
                                linear_ok = false;
                            }
                            continue;
                        }
                    }
                    if let Some(p) = p_opt {
                        if p >= min_slot
                            && p <= max_slot
                            && (bloom & slot_bloom_bit(p)) != 0
                            && path.contains(&p)
                        {
                            linear_ok = false;
                        }
                    }
                }
            }
        }
    };
    scan_slice(s0, 0);
    scan_slice(s1, s0.len());

    if has_same_slot {
        linear_ok = false;
    } else if linear_ok {
        let min_head_exact =
            if chain_len >= 1 && !entry_at(s0, s1, chain_indices[chain_len - 1]).is_reply() {
                2
            } else {
                3
            };
        if head_needs_fork_check && head_children < min_head_exact {
            linear_ok = false;
        } else {
            linear_ok = if chain_len == 0 {
                has_head && parent == Some(head_idx)
            } else {
                parent == Some(chain_indices[0])
            };
        }
    }

    InsertPrecheck {
        has_same_slot,
        parent,
        resident_pages,
        linear_parent_branch: linear_ok.then_some((chain_indices, chain_len)),
    }
}

/// Compute `PrefixMetricsView::resident_tokens` in O(N) using a dense or
/// range-indexed span table when `sessions` (already stably sorted by `slot`)
/// fits within `RANGE_BITSET_LIMIT`, falling back to `partition_point` for
/// unbounded sparse slot ids.
pub(super) fn resident_tokens_fast(
    cached: &VecDeque<CachedPrefix>,
    sessions: &[(i64, u64)],
) -> u64 {
    if sessions.is_empty() {
        return 0;
    }
    let min_slot = sessions[0].0;
    let max_slot = sessions[sessions.len() - 1].0;
    let (s0, s1) = cached.as_slices();
    if min_slot >= 0 && (max_slot as u64) < DENSE_SLOT_LIMIT as u64 {
        if let Some(total) = with_dense_scratch(|scratch| {
            let g = scratch.next_gen();
            scratch.ensure_span(max_slot as usize);
            for &(slot, span) in sessions {
                let idx = slot as usize;
                if scratch.span_gen[idx] != g {
                    scratch.span_gen[idx] = g;
                    scratch.span_val[idx] = span;
                }
            }
            s0.iter()
                .chain(s1.iter())
                .map(|entry| {
                    let span = entry.key.span();
                    let inherited = entry
                        .parent_slot()
                        .and_then(|slot| usize::try_from(slot).ok())
                        .filter(|&idx| idx < scratch.span_gen.len() && scratch.span_gen[idx] == g)
                        .map(|idx| (scratch.span_val[idx] as usize).min(span))
                        .unwrap_or(0);
                    span.saturating_sub(inherited) as u64
                })
                .sum()
        }) {
            return total;
        }
    }
    let span_range = max_slot.abs_diff(min_slot);
    if span_range < RANGE_BITSET_LIMIT {
        let len = span_range as usize + 1;
        let mut table = vec![u64::MAX; len];
        for &(slot, span) in sessions {
            let idx = slot.abs_diff(min_slot) as usize;
            if table[idx] == u64::MAX {
                table[idx] = span;
            }
        }
        return s0
            .iter()
            .chain(s1.iter())
            .map(|entry| {
                let span = entry.key.span();
                let inherited = entry
                    .parent_slot()
                    .filter(|&slot| slot >= min_slot)
                    .and_then(|slot| usize::try_from(slot.abs_diff(min_slot)).ok())
                    .filter(|&idx| idx < table.len())
                    .map(|idx| table[idx])
                    .filter(|&parent_span| parent_span != u64::MAX)
                    .map_or(0, |parent_span| (parent_span as usize).min(span));
                span.saturating_sub(inherited) as u64
            })
            .sum();
    }
    s0.iter()
        .chain(s1.iter())
        .map(|entry| {
            let span = entry.key.span();
            let inherited = entry
                .parent_slot()
                .and_then(|slot| {
                    let idx = sessions.partition_point(|&(s, _)| s < slot);
                    sessions
                        .get(idx)
                        .filter(|&&(s, _)| s == slot)
                        .map(|&(_, parent_span)| (parent_span as usize).min(span))
                })
                .unwrap_or(0);
            span.saturating_sub(inherited) as u64
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use std::collections::{HashSet, VecDeque};
    use std::sync::Arc;

    use crate::prefix_cache::{ContinuationMode, StateArm};
    use crate::serve::cache::{
        admitted_lookup_with_tokens_for, chain_ancestors, chain_branch_members, chain_branch_root,
        chain_members, chain_parent_slot, chain_parent_slot_with_chain, chain_root, chain_root_in,
        children_by_parent, common_prefix_u32, select_prefix_preferred_with_tokens,
        session_lineage_predecessors, session_lineage_predecessors_with_chain, slot_parents,
        slots_with_children, slots_with_live_subtree, CachedPrefix, ChainLink, PrefixExact,
    };
    use crate::serve::tests::{cached_for, test_boot, test_render};
    use crate::session_cache::BlockChain;

    use super::{chain_prefix_diverges, common_prefix_u32_with_chains, SlotPresence};

    fn make_entry(
        boot: &crate::serve::cache::PrefixBoot,
        tokens: &[u32],
        slot: i64,
        parent: Option<i64>,
        page: usize,
        arm: StateArm,
    ) -> CachedPrefix {
        let mut entry = cached_for(boot, tokens, slot, 0, tokens.len() / page.max(1));
        entry.arm = arm;
        entry.link = Some(ChainLink {
            parent,
            reply: false,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        });
        entry
    }

    #[test]
    fn common_prefix_u32_with_chains_matches_scalar_at_every_offset() {
        let domain = [0x5Au8; 32];
        for page in [16usize, 64, 128] {
            let base: Vec<u32> = (0..(page * 5 + 19) as u32).collect();
            let base_chain = BlockChain::new(page, domain, &base);
            for diff_at in 0..=base.len() {
                let mut other = base.clone();
                if diff_at < other.len() {
                    other[diff_at] ^= 0x1234_5678;
                }
                let other_chain = BlockChain::new(page, domain, &other);
                let expected = common_prefix_u32(&base, &other);
                assert_eq!(expected, diff_at);
                let got = common_prefix_u32_with_chains(
                    &base,
                    &other,
                    Some(&base_chain),
                    Some(&other_chain),
                );
                assert_eq!(got, expected, "page={page} diff_at={diff_at}");
            }
            // Mismatched domain / block width / None chains still match scalar.
            let mut mutated = base.clone();
            mutated[page * 2 + 7] ^= 1;
            let wrong_domain = BlockChain::new(page, [0x99u8; 32], &mutated);
            let wrong_width = BlockChain::new(page / 2, domain, &mutated);
            assert_eq!(
                common_prefix_u32_with_chains(
                    &base,
                    &mutated,
                    Some(&base_chain),
                    Some(&wrong_domain)
                ),
                page * 2 + 7
            );
            assert_eq!(
                common_prefix_u32_with_chains(
                    &base,
                    &mutated,
                    Some(&base_chain),
                    Some(&wrong_width)
                ),
                page * 2 + 7
            );
            assert_eq!(
                common_prefix_u32_with_chains(&base, &mutated, Some(&base_chain), None),
                page * 2 + 7
            );
        }
    }

    #[test]
    fn chain_prefix_filter_matches_linear_lookup_across_hits_cold_misses_and_mixed_refusals() {
        let page = 16usize;
        let boot = test_boot(0x33, page as u32);
        let shared_head: Vec<u32> = (0..128).collect();
        let mut cached: VecDeque<CachedPrefix> = VecDeque::new();

        // Populate diverse entries sharing a 128-token system prompt, plus
        // poisoned, pinned (`in_use`), dense-arm, and exact-length entries.
        for i in 0..32u32 {
            let mut tok = shared_head.clone();
            tok.extend((0..64).map(|k| 10_000 + i * 1000 + k));
            let mut entry = make_entry(&boot, &tok, i as i64, None, page, StateArm::Speculative);
            if i == 3 {
                entry.poisoned = true;
            }
            if i == 7 {
                entry.in_use = true;
                entry.lease = None;
            }
            if i == 11 {
                entry.arm = StateArm::Dense;
            }
            cached.push_back(entry);
        }

        // Build queries covering: cold miss sharing 128-tok head, cold miss
        // diverging at token 0, hit matching entry 15, mixed refusal hitting
        // pinned entry 7, mixed refusal hitting dense entry 11 under dense_reader,
        // and model-mismatch (wrong weights) query.
        let mut q_cold_shared = shared_head.clone();
        q_cold_shared.extend(999_000..999_096);
        let q_cold_zero: Vec<u32> = (500_000..500_224).collect();
        let mut q_hit = cached[15].key.prefix.tokens.clone();
        q_hit.extend(888_000..888_032);
        let mut q_pinned = cached[7].key.prefix.tokens.clone();
        q_pinned.extend(777_000..777_032);
        let mut q_dense_arm = cached[11].key.prefix.tokens.clone();
        q_dense_arm.extend(666_000..666_032);

        let wrong_boot = test_boot(0x44, page as u32);
        let live_ok = boot.key(Vec::new(), test_render());
        let live_wrong = wrong_boot.key(Vec::new(), test_render());

        for (meta, tokens) in [
            (&live_ok, q_cold_shared.as_slice()),
            (&live_ok, q_cold_zero.as_slice()),
            (&live_ok, q_hit.as_slice()),
            (&live_ok, q_pinned.as_slice()),
            (&live_ok, q_dense_arm.as_slice()),
            (&live_wrong, q_cold_shared.as_slice()),
            (&live_wrong, q_hit.as_slice()),
        ] {
            let live_chain = Arc::new(BlockChain::new(page, meta.domain_digest(), tokens));
            for dense_reader in [false, true] {
                for exact in [PrefixExact::Off, PrefixExact::Resume, PrefixExact::Continue] {
                    let unindexed = select_prefix_preferred_with_tokens(
                        &cached,
                        meta,
                        tokens,
                        tokens.len(),
                        16,
                        page,
                        ContinuationMode::Mtp,
                        dense_reader,
                        exact,
                        None,
                        None,
                    );
                    let indexed = select_prefix_preferred_with_tokens(
                        &cached,
                        meta,
                        tokens,
                        tokens.len(),
                        16,
                        page,
                        ContinuationMode::Mtp,
                        dense_reader,
                        exact,
                        None,
                        Some(live_chain.as_ref()),
                    );
                    assert_eq!(
                        (indexed.index, indexed.reason),
                        (unindexed.index, unindexed.reason),
                        "mismatch for dense_reader={dense_reader} exact={exact:?}"
                    );
                    let admitted_indexed = admitted_lookup_with_tokens_for(
                        &boot,
                        &cached,
                        meta,
                        tokens,
                        16,
                        page,
                        dense_reader,
                        exact,
                        true,
                        Some(Arc::clone(&live_chain)),
                    );
                    assert_eq!(
                        (admitted_indexed.index, admitted_indexed.reason),
                        (unindexed.index, unindexed.reason)
                    );
                }
            }
        }

        // Verify `chain_prefix_diverges` catches block-level divergence in O(1).
        let a: Vec<u32> = (0..128).collect();
        let mut b = a.clone();
        b[70] ^= 1;
        let ca = BlockChain::new(page, live_ok.domain_digest(), &a);
        let cb = BlockChain::new(page, live_ok.domain_digest(), &b);
        assert!(chain_prefix_diverges(Some(&ca), Some(&cb), 128));
        assert!(!chain_prefix_diverges(Some(&ca), Some(&ca), 128));
    }

    #[test]
    fn chain_parent_and_lineage_with_chain_match_unindexed_scans() {
        let page = 16usize;
        let boot = test_boot(0x21, page as u32);
        let pool = ember_core::page_pool::PagePool::new(256);
        let shared: Vec<u32> = (0..64).collect();
        let mut cached: VecDeque<CachedPrefix> = VecDeque::new();

        for i in 0..12u32 {
            let mut tok = shared.clone();
            if i > 0 {
                tok.extend((0..32).map(|k| 1000 * i + k));
            }
            let pages = tok.len() / page;
            let mut entry = make_entry(
                &boot,
                &tok,
                i as i64,
                (i > 0).then_some(0),
                page,
                if i % 2 == 0 {
                    StateArm::Speculative
                } else {
                    StateArm::Dense
                },
            );
            entry.lease = Some(pool.lease(pages).expect("lease"));
            if i == 5 {
                entry.in_use = true;
            }
            cached.push_back(entry);
        }

        // Query continuing entry 4 (speculative) and entry 5 (pinned dense) and cold fork.
        let mut q_spec = cached[4].key.prefix.tokens.clone();
        q_spec.extend(90_000..90_048);
        let mut q_pinned = cached[5].key.prefix.tokens.clone();
        q_pinned.extend(91_000..91_048);
        let mut q_cold = shared.clone();
        q_cold.extend(92_000..92_048);

        for q in [&q_spec, &q_pinned, &q_cold] {
            let key = boot.key(q.clone(), test_render());
            let chain = BlockChain::new(page, key.domain_digest(), q);
            for arm in [StateArm::Dense, StateArm::Speculative] {
                assert_eq!(
                    chain_parent_slot_with_chain(&cached, &key, q, arm, Some(&chain)),
                    chain_parent_slot(&cached, &key, q, arm)
                );
            }
            assert_eq!(
                session_lineage_predecessors_with_chain(&cached, &key, q, Some(&chain)),
                session_lineage_predecessors(&cached, &key, q)
            );
        }
    }

    #[test]
    fn dense_slot_chain_walks_match_hashmap_reference_including_cycles_duplicates_and_sparse_slots()
    {
        let page = 16usize;
        let boot = test_boot(0x55, page as u32);
        let tok: Vec<u32> = (0..32).collect();

        let ref_is_shared_boundary =
            |cached: &VecDeque<CachedPrefix>, slot: i64, missing_is_boundary: bool| -> bool {
                let Some(entry) = cached.iter().find(|e| e.slot == slot) else {
                    return missing_is_boundary;
                };
                if entry.parent_slot().is_none() {
                    return true;
                }
                if !entry.is_shared_or_forked() {
                    return false;
                }
                let mut exact_kids = 0usize;
                let mut has_grandchild = false;
                for child in cached {
                    if child.parent_slot() == Some(slot) && !child.is_reply() {
                        exact_kids += 1;
                        if !has_grandchild
                            && cached
                                .iter()
                                .any(|grand| grand.parent_slot() == Some(child.slot))
                        {
                            has_grandchild = true;
                        }
                    }
                }
                exact_kids >= 3 || (exact_kids >= 2 && has_grandchild)
            };
        let ref_branch_root = |cached: &VecDeque<CachedPrefix>, slot: i64| -> Option<i64> {
            let parents = slot_parents(cached);
            let mut current = slot;
            for _ in 0..cached.len().saturating_add(1) {
                let parent_opt = *parents.get(&current)?;
                if ref_is_shared_boundary(cached, current, true) {
                    return None;
                }
                let parent = parent_opt?;
                if ref_is_shared_boundary(cached, parent, true) {
                    return Some(current);
                }
                current = parent;
            }
            None
        };
        let ref_members = |cached: &VecDeque<CachedPrefix>, slot: i64| -> Vec<usize> {
            let parents = slot_parents(cached);
            let Some(root) = chain_root_in(&parents, cached.len(), slot) else {
                return Vec::new();
            };
            let children = children_by_parent(cached);
            let mut members = HashSet::new();
            members.insert(root);
            let mut pending = vec![root];
            while let Some(s) = pending.pop() {
                if let Some(kids) = children.get(&s) {
                    for &c in kids {
                        if members.insert(c) {
                            pending.push(c);
                        }
                    }
                }
            }
            cached
                .iter()
                .enumerate()
                .filter(|(_, e)| members.contains(&e.slot))
                .map(|(i, _)| i)
                .collect()
        };
        let ref_branch_members = |cached: &VecDeque<CachedPrefix>, branch: i64| -> Vec<usize> {
            let children = children_by_parent(cached);
            let mut members = HashSet::new();
            members.insert(branch);
            let mut pending = vec![branch];
            while let Some(s) = pending.pop() {
                if let Some(kids) = children.get(&s) {
                    for &c in kids {
                        if !ref_is_shared_boundary(cached, c, false) && members.insert(c) {
                            pending.push(c);
                        }
                    }
                }
            }
            cached
                .iter()
                .enumerate()
                .filter(|(_, e)| members.contains(&e.slot))
                .map(|(i, _)| i)
                .collect()
        };

        // 1. Dense tree with multiple branches, a broken parent link, and pinned leaves.
        let build_dense = || -> VecDeque<CachedPrefix> {
            let mut entries = VecDeque::new();
            for &(slot, parent, in_use) in &[
                (10i64, None, false),
                (11, Some(10), false),
                (12, Some(11), true),
                (13, Some(10), false),
                (14, Some(13), false),
                (20, Some(999), true), // broken parent link (999 absent)
                (21, Some(20), false),
                (30, Some(31), false), // cycle 30 <-> 31
                (31, Some(30), false),
            ] {
                let mut e = make_entry(&boot, &tok, slot, parent, page, StateArm::Speculative);
                e.in_use = in_use;
                entries.push_back(e);
            }
            entries
        };
        let dense = build_dense();

        // 2. Duplicate-slot fixture.
        let mut dup = build_dense();
        dup.push_back(make_entry(
            &boot,
            &tok,
            14,
            Some(10),
            page,
            StateArm::Speculative,
        ));

        // 3. C512/C1024/C2048 host-overflow dense range (1024..8192) — stays on dense path.
        let mut host_overflow: VecDeque<CachedPrefix> = VecDeque::new();
        for &(slot, parent, in_use) in &[
            (0i64, None, false),
            (641, Some(0), false),
            (1024, Some(641), false),
            (2560, Some(1024), true),
            (4096, Some(2560), false),
            (7500, Some(4096), true),
            (8191, Some(641), true),
            (10_768, Some(8191), false),
            (21_008, Some(10_768), true),
            (32_767, Some(21_008), true),
        ] {
            let mut e = make_entry(&boot, &tok, slot, parent, page, StateArm::Speculative);
            e.in_use = in_use;
            host_overflow.push_back(e);
        }
        assert!(matches!(
            SlotPresence::from_parents(&host_overflow),
            SlotPresence::Dense(_)
        ));
        assert_eq!(
            super::with_dense_scratch(|scratch| {
                let g = scratch.next_gen();
                scratch.try_fill_parents(g, &host_overflow)
            }),
            Some(Some(false))
        );

        // 4. Sparse / negative / out-of-range (>= 32768) / sentinel parent slots.
        let mut sparse: VecDeque<CachedPrefix> = VecDeque::new();
        for &(slot, parent, in_use) in &[
            (-5i64, None, false),
            (32_768, Some(-5), false),
            (40_000, Some(32_768), true),
        ] {
            let mut e = make_entry(&boot, &tok, slot, parent, page, StateArm::Speculative);
            e.in_use = in_use;
            sparse.push_back(e);
        }
        let mut sentinel_parent: VecDeque<CachedPrefix> = VecDeque::new();
        sentinel_parent.push_back(make_entry(
            &boot,
            &tok,
            7,
            Some(super::SLOT_HEAD_PARENT),
            page,
            StateArm::Speculative,
        ));
        sentinel_parent.push_back(make_entry(
            &boot,
            &tok,
            8,
            Some(i64::from(i16::MAX) + 1),
            page,
            StateArm::Speculative,
        ));

        // 5. Non-root shared-head fixtures (dense, sparse >= 32768, and duplicate-slot ring):
        // verifies `try_fill_branch_meta`, sparse fallback, and reference oracle agree
        // on 3-child shared heads, 2-child+grandchild shared heads, 2-leaf non-shared forks,
        // and duplicate child slots in transient rings.
        let build_shared_head_fixture =
            |base: i64, duplicate_child: bool| -> VecDeque<CachedPrefix> {
                let mut entries = VecDeque::new();
                for &(slot, parent, shared, reply) in &[
                    (base, None, false, false),
                    (base + 1, Some(base), false, false),
                    // 3 exact children (shared head).
                    (base + 2, Some(base + 1), true, false),
                    (base + 3, Some(base + 2), false, false),
                    (base + 4, Some(base + 2), false, false),
                    (base + 5, Some(base + 2), false, false),
                    // 2 exact children where one has a grandchild (shared head).
                    (base + 6, Some(base + 1), true, false),
                    (base + 7, Some(base + 6), false, false),
                    (base + 8, Some(base + 7), false, false),
                    (base + 9, Some(base + 6), false, false),
                    // 2 exact leaf children + 1 reply leaf (NOT shared head unless duplicated).
                    (base + 10, Some(base + 1), true, false),
                    (base + 11, Some(base + 10), false, false),
                    (base + 12, Some(base + 10), false, false),
                    (base + 13, Some(base + 10), false, true),
                ] {
                    let mut e = make_entry(&boot, &tok, slot, parent, page, StateArm::Speculative);
                    let link = e.link.as_mut().unwrap();
                    link.shared_or_forked = shared;
                    link.reply = reply;
                    entries.push_back(e);
                }
                if duplicate_child {
                    // Transient duplicate of exact child `base + 11` under `base + 10`:
                    // dense, sparse, and `enforce_branch_budget` all count duplicate
                    // deque entries identically, so all paths must agree with the oracle.
                    let mut dup_child = make_entry(
                        &boot,
                        &tok,
                        base + 11,
                        Some(base + 10),
                        page,
                        StateArm::Speculative,
                    );
                    dup_child.link.as_mut().unwrap().reply = false;
                    entries.push_back(dup_child);
                }
                entries
            };
        let dense_shared = build_shared_head_fixture(100, false);
        let sparse_shared = build_shared_head_fixture(9_100, false);
        let dense_shared_dup = build_shared_head_fixture(200, true);
        let sparse_shared_dup = build_shared_head_fixture(9_200, true);

        for fixture in [
            &dense,
            &dup,
            &host_overflow,
            &sparse,
            &sentinel_parent,
            &dense_shared,
            &sparse_shared,
            &dense_shared_dup,
            &sparse_shared_dup,
        ] {
            let expected_children = slots_with_children(fixture);
            let presence = SlotPresence::from_parents(fixture);
            for e in fixture {
                assert_eq!(
                    presence.contains(e.slot),
                    expected_children.contains(&e.slot)
                );
                assert_eq!(
                    chain_root(fixture, e.slot),
                    chain_root_in(&slot_parents(fixture), fixture.len(), e.slot)
                );
                assert_eq!(
                    chain_branch_root(fixture, e.slot),
                    ref_branch_root(fixture, e.slot)
                );
                assert_eq!(chain_members(fixture, e.slot), ref_members(fixture, e.slot));
                assert_eq!(
                    chain_branch_members(fixture, e.slot),
                    ref_branch_members(fixture, e.slot)
                );
            }
            // Also verify `chain_ancestors` on all non-cyclic slots and `slots_with_live_subtree`.
            for e in fixture {
                if e.slot == 30 || e.slot == 31 {
                    continue;
                }
                let anc = chain_ancestors(fixture, e.slot);
                let parents = slot_parents(fixture);
                let mut expected = vec![e.slot];
                let mut cur = parents.get(&e.slot).copied().flatten();
                while let Some(s) = cur {
                    expected.push(s);
                    cur = parents.get(&s).copied().flatten();
                }
                assert_eq!(
                    anc, expected,
                    "chain_ancestors mismatch for slot {}",
                    e.slot
                );
            }
            let live_fast: HashSet<i64> = slots_with_live_subtree(fixture).into_iter().collect();
            let parents = slot_parents(fixture);
            let mut live_ref = HashSet::new();
            for e in fixture.iter().filter(|e| e.in_use) {
                let mut cur = Some(e.slot);
                while let Some(s) = cur {
                    if !live_ref.insert(s) {
                        break;
                    }
                    cur = parents.get(&s).copied().flatten();
                }
            }
            assert_eq!(live_fast, live_ref);
        }
    }

    #[test]
    fn linear_branch_verifier_matches_graph_across_wrapped_forked_duplicate_and_cyclic_stores() {
        let page = 16usize;
        let boot = test_boot(0x41, page as u32);
        let tok: Vec<u32> = (0..32).collect();

        // Build a wrapped VecDeque (both `as_slices()` halves non-empty) with a
        // 6-checkpoint linear branch under shared head 100 plus a sibling branch.
        let entries_spec: [(i64, Option<i64>); 10] = [
            (100i64, None),
            (101, Some(100)),
            (102, Some(101)),
            (201, Some(100)),
            (103, Some(102)),
            (300, None),
            (301, Some(300)),
            (104, Some(103)),
            (105, Some(104)),
            (106, Some(105)),
        ];
        let build_wrapped = || -> VecDeque<CachedPrefix> {
            let mut d: VecDeque<CachedPrefix> = VecDeque::with_capacity(16);
            // Push/pop to force ring-buffer wraparound so `s0` and `s1` are both non-empty.
            for pad in 0..5 {
                d.push_back(make_entry(
                    &boot,
                    &tok,
                    500 + pad,
                    None,
                    page,
                    StateArm::Dense,
                ));
            }
            for _ in 0..5 {
                d.pop_front();
            }
            // Newest-first chain: 106 -> 105 -> 104 -> 103 -> 102 -> 101 -> 100 (head)
            // plus sibling 201 -> 100 and unrelated 301 -> 300.
            for &(slot, parent) in &entries_spec {
                d.push_front(make_entry(&boot, &tok, slot, parent, page, StateArm::Dense));
            }
            d
        };
        let wrapped = build_wrapped();
        let (s0, s1) = wrapped.as_slices();
        assert!(
            !s0.is_empty() && !s1.is_empty(),
            "fixture must span both VecDeque slices"
        );

        // Unforked linear branch of length 6 under head 100.
        match super::try_linear_branch(&wrapped, 106, 6) {
            super::LinearBranch::Linear { indices, len } => {
                assert_eq!(len, 6);
                let got_slots: Vec<i64> = indices[..len].iter().map(|&i| wrapped[i].slot).collect();
                assert_eq!(got_slots, vec![106, 105, 104, 103, 102, 101]);
            }
            _ => panic!("expected clean linear branch of length 6"),
        }
        // Limit smaller than length must return Complex.
        assert!(matches!(
            super::try_linear_branch(&wrapped, 106, 5),
            super::LinearBranch::Complex
        ));
        // Head and absent slots return HeadOrAbsent.
        assert!(matches!(
            super::try_linear_branch(&wrapped, 100, 6),
            super::LinearBranch::HeadOrAbsent
        ));
        assert!(matches!(
            super::try_linear_branch(&wrapped, 9999, 6),
            super::LinearBranch::HeadOrAbsent
        ));
        // Interior node (has child 106) must be Complex.
        assert!(matches!(
            super::try_linear_branch(&wrapped, 105, 6),
            super::LinearBranch::Complex
        ));

        // Out-of-order parent-before-child deque still resolves exact linear branch.
        let mut reversed: VecDeque<CachedPrefix> = VecDeque::new();
        for &(slot, parent) in &entries_spec {
            reversed.push_back(make_entry(&boot, &tok, slot, parent, page, StateArm::Dense));
        }
        match super::try_linear_branch(&reversed, 106, 6) {
            super::LinearBranch::Linear { indices, len } => {
                assert_eq!(len, 6);
                let got_slots: Vec<i64> =
                    indices[..len].iter().map(|&i| reversed[i].slot).collect();
                assert_eq!(got_slots, vec![106, 105, 104, 103, 102, 101]);
            }
            _ => panic!("out-of-order unforked branch must still resolve cleanly"),
        }

        // Adding a fork off interior 103 forces Complex.
        let mut forked = build_wrapped();
        forked.push_back(make_entry(
            &boot,
            &tok,
            999,
            Some(103),
            page,
            StateArm::Dense,
        ));
        assert!(matches!(
            super::try_linear_branch(&forked, 106, 8),
            super::LinearBranch::Complex
        ));

        // Adding a duplicate of a branch member OR the shared head forces Complex.
        let mut dup_member = build_wrapped();
        dup_member.push_back(make_entry(
            &boot,
            &tok,
            104,
            Some(300),
            page,
            StateArm::Dense,
        ));
        assert!(matches!(
            super::try_linear_branch(&dup_member, 106, 8),
            super::LinearBranch::Complex
        ));
        let mut dup_head = build_wrapped();
        dup_head.push_front(make_entry(
            &boot,
            &tok,
            100,
            Some(300),
            page,
            StateArm::Dense,
        ));
        assert!(matches!(
            super::try_linear_branch(&dup_head, 106, 8),
            super::LinearBranch::Complex
        ));

        // Cycle 101 -> 106 forces Complex.
        let entry101 = reversed.iter_mut().find(|e| e.slot == 101).unwrap();
        entry101.link.as_mut().unwrap().parent = Some(106);
        assert!(matches!(
            super::try_linear_branch(&reversed, 106, 8),
            super::LinearBranch::Complex
        ));
    }

    #[test]
    fn fused_checkpoint_insert_and_linear_retirement_match_invariants() {
        use crate::prefix_cache::StoreOutcome;
        use crate::prefix_hook::ServingPrefixHook;
        use crate::serve::cache::{insert_checkpoint_releasing, CachedPrefix};
        use ember_core::page_pool::PagePool;

        let page = 16usize;
        let boot = test_boot(0x42, page as u32);
        let pool = PagePool::new(512);
        let mut cached: VecDeque<CachedPrefix> = VecDeque::new();
        let mut next_seq = 0u64;
        let mut hook = ServingPrefixHook::new();
        let mut tokens: Vec<u32> = (0..32).collect();
        let mut all_pages: Vec<i32> = Vec::new();
        let mut parent_slot: Option<i64> = None;

        // Grow one conversation past budget=4 (1 head + 5 branch members -> retires 1 interior).
        for step in 0..6i64 {
            if step > 0 {
                let base = tokens.len() as u32;
                tokens.extend((0..16).map(|k| 10_000 + base + k));
            }
            let prev_pages = all_pages.len();
            let new_pages = tokens.len() / page;
            let owned = new_pages - prev_pages;
            let mut lease = pool.lease(owned).unwrap();
            let new_ids: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
            all_pages.extend_from_slice(&new_ids);
            let key = boot.key(tokens.clone(), test_render());
            let mut released = Vec::new();
            let out = insert_checkpoint_releasing(
                &mut cached,
                page,
                Some(256),
                100_000,
                key,
                1000 + step,
                parent_slot,
                0,
                all_pages.clone(),
                Some(&mut lease),
                0,
                new_pages,
                StateArm::Dense,
                4,
                &mut next_seq,
                &mut hook,
                &mut released,
            );
            assert_eq!(out, StoreOutcome::Stored);
            if step <= 4 {
                assert!(released.is_empty(), "step {step} fits budget 4");
            } else {
                // Step 5 makes 5 branch members (1001..=1005) under head 1000.
                // Protected: branch root 1001 and newest tip 1005.
                // Oldest mergeable interior: 1002.
                assert_eq!(released.len(), 1);
                assert_eq!(released[0].slot, 1002);
                let live_slots: Vec<i64> = cached.iter().map(|e| e.slot).collect();
                assert_eq!(live_slots, vec![1005, 1004, 1003, 1001, 1000]);
                // Merged child 1003 must now point directly to 1001.
                let c1003 = cached.iter().find(|e| e.slot == 1003).unwrap();
                assert_eq!(c1003.parent_slot(), Some(1001));
            }
            parent_slot = Some(1000 + step);
        }

        // Pre-existing orphan child of the newly inserted slot must NOT be misclassified
        // as an unforked linear branch by `precheck_checkpoint_insert`.
        cached.push_back(make_entry(
            &boot,
            &tokens,
            9999,
            Some(1006), // points to the slot about to be inserted!
            page,
            StateArm::Dense,
        ));
        let pre = super::precheck_checkpoint_insert(&cached, 1006, Some(1005), true, page, 4);
        assert!(
            pre.linear_parent_branch.is_none(),
            "orphan child of new slot must force graph fallback"
        );
    }

    #[test]
    fn slot_presence_and_resident_tokens_match_reference_across_dense_range_and_sparse() {
        let page = 16usize;
        let boot = test_boot(0x43, page as u32);
        let mk = |slots_and_parents: &[(i64, Option<i64>, usize)]| -> VecDeque<CachedPrefix> {
            let mut d = VecDeque::new();
            for &(slot, parent, len) in slots_and_parents {
                let tok: Vec<u32> = (0..len as u32).collect();
                d.push_back(make_entry(&boot, &tok, slot, parent, page, StateArm::Dense));
            }
            d
        };

        let dense = mk(&[(1, None, 32), (2, Some(1), 64), (3, Some(2), 96)]);
        let dense_c2048 = mk(&[
            (10_768, None, 32),
            (21_008, Some(10_768), 64),
            (32_767, Some(21_008), 128),
        ]);
        let range_pos = mk(&[
            (40_000, None, 32),
            (40_500, Some(40_000), 64),
            (55_000, Some(40_500), 128),
        ]);
        let range_neg = mk(&[(-50, None, 32), (200, Some(-50), 80), (4500, Some(200), 96)]);
        let sparse = mk(&[
            (i64::MIN / 4, None, 32),
            (0, Some(i64::MIN / 4), 64),
            (i64::MAX / 4, Some(0), 112),
        ]);
        let dup_range = mk(&[
            (40_000, None, 32),
            (40_000, None, 48), // later duplicate must NOT overwrite first-wins 32
            (40_001, Some(40_000), 96),
        ]);

        assert!(matches!(
            SlotPresence::from_parents(&dense),
            SlotPresence::Dense(_)
        ));
        assert!(matches!(
            SlotPresence::from_parents(&dense_c2048),
            SlotPresence::Dense(_)
        ));
        assert!(matches!(
            SlotPresence::from_parents(&range_pos),
            SlotPresence::Range { .. }
        ));
        assert!(matches!(
            SlotPresence::from_parents(&range_neg),
            SlotPresence::Range { .. }
        ));
        assert!(matches!(
            SlotPresence::from_parents(&sparse),
            SlotPresence::Sparse(_)
        ));

        for fixture in [
            &dense,
            &dense_c2048,
            &range_pos,
            &range_neg,
            &sparse,
            &dup_range,
        ] {
            let presence = SlotPresence::from_parents(fixture);
            let ref_children = slots_with_children(fixture);
            for e in fixture {
                assert_eq!(presence.contains(e.slot), ref_children.contains(&e.slot));
            }
            assert!(!presence.contains(-999_999_999));
            assert!(!presence.contains(999_999_999));

            let mut sessions: Vec<(i64, u64)> = fixture
                .iter()
                .map(|e| (e.slot, e.key.span() as u64))
                .collect();
            sessions.sort_by_key(|(s, _)| *s);
            let ref_tokens: u64 = fixture
                .iter()
                .map(|entry| {
                    let span = entry.key.span();
                    let inherited = entry
                        .parent_slot()
                        .and_then(|slot| {
                            let idx = sessions.partition_point(|&(s, _)| s < slot);
                            sessions
                                .get(idx)
                                .filter(|&&(s, _)| s == slot)
                                .map(|&(_, parent_span)| (parent_span as usize).min(span))
                        })
                        .unwrap_or(0);
                    span.saturating_sub(inherited) as u64
                })
                .sum();
            assert_eq!(super::resident_tokens_fast(fixture, &sessions), ref_tokens);
        }
    }

    #[test]
    fn non_root_shared_head_dense_sparse_and_linear_branch_match_reference() {
        let page = 16usize;
        let boot = test_boot(0x63, page as u32);
        let tok: Vec<u32> = (0..32).collect();

        // Test identical topology on dense (`base = 10`), C1024/C2048 virtual-overflow
        // dense (`base = 21_000`), and sparse (`base = 40_000`) slot IDs:
        //   A (base+0, None)
        //     -> B (base+1, A)
        //          -> H (base+2, B, shared_or_forked=true)
        //               -> S1_0 (base+3, H) -> S1_1 (base+4, S1_0)
        //               -> S2_0 (base+5, H)
        //               -> S3_0 (base+6, H)
        //          -> F (base+7, B, shared_or_forked=true)  [2 exact leaves + 1 reply leaf: NOT shared head!]
        //               -> F_e1 (base+8, F)
        //               -> F_e2 (base+9, F)
        //               -> F_r  (base+10, F, reply=true)
        for base in [10i64, 21_000i64, 40_000i64] {
            let mut d: VecDeque<CachedPrefix> = VecDeque::new();
            let specs: &[(i64, Option<i64>, bool, bool)] = &[
                (base, None, false, false),
                (base + 1, Some(base), false, false),
                (base + 2, Some(base + 1), true, false),
                (base + 3, Some(base + 2), false, false),
                (base + 4, Some(base + 3), false, false),
                (base + 5, Some(base + 2), false, false),
                (base + 6, Some(base + 2), false, false),
                (base + 7, Some(base + 1), true, false),
                (base + 8, Some(base + 7), false, false),
                (base + 9, Some(base + 7), false, false),
                (base + 10, Some(base + 7), false, true),
            ];
            for &(slot, parent, shared, reply) in specs {
                let mut e = make_entry(&boot, &tok, slot, parent, page, StateArm::Speculative);
                let link = e.link.as_mut().unwrap();
                link.shared_or_forked = shared;
                link.reply = reply;
                d.push_front(e);
            }

            // H (base+2) is a non-root shared head (3 exact children + grandchild).
            assert_eq!(chain_branch_root(&d, base + 2), None);
            assert_eq!(chain_branch_root(&d, base + 4), Some(base + 3));
            assert_eq!(chain_branch_root(&d, base + 5), Some(base + 5));
            assert_eq!(chain_branch_root(&d, base + 6), Some(base + 6));
            // F (base+7) has only 2 exact leaf children + 1 reply leaf: stays in B's branch!
            assert_eq!(chain_branch_root(&d, base + 8), Some(base + 1));
            assert_eq!(chain_branch_root(&d, base + 10), Some(base + 1));

            // B's branch members must exclude nested shared head H and H's sessions.
            let b_member_slots: Vec<i64> = chain_branch_members(&d, base + 1)
                .into_iter()
                .map(|idx| d[idx].slot)
                .collect();
            assert!(!b_member_slots.contains(&(base + 2)));
            assert!(!b_member_slots.contains(&(base + 3)));
            assert!(!b_member_slots.contains(&(base + 4)));
            assert!(b_member_slots.contains(&(base + 1)));
            assert!(b_member_slots.contains(&(base + 7)));
            assert!(b_member_slots.contains(&(base + 8)));
            assert!(b_member_slots.contains(&(base + 10)));

            // `try_linear_branch` certifies S1 (`[S1_1, S1_0]`) and S2 (`[S2_0]`)
            // and classifies H as `HeadOrAbsent`.
            assert!(matches!(
                super::try_linear_branch(&d, base + 2, 8),
                super::LinearBranch::HeadOrAbsent
            ));
            match super::try_linear_branch(&d, base + 4, 8) {
                super::LinearBranch::Linear { indices, len } => {
                    let slots: Vec<i64> = indices[..len].iter().map(|&i| d[i].slot).collect();
                    assert_eq!(slots, vec![base + 4, base + 3]);
                }
                _ => panic!("S1 under shared head H (base={base}) must certify as Linear"),
            }
            match super::try_linear_branch(&d, base + 5, 8) {
                super::LinearBranch::Linear { indices, len } => {
                    let slots: Vec<i64> = indices[..len].iter().map(|&i| d[i].slot).collect();
                    assert_eq!(slots, vec![base + 5]);
                }
                _ => panic!("S2 under shared head H (base={base}) must certify as Linear"),
            }
            // F_e1 under F (only 2 exact leaf children) falls back to Complex so
            // `branch_fits_budget` never hides a retirement of reply leaf F_r.
            assert!(matches!(
                super::try_linear_branch(&d, base + 8, 8),
                super::LinearBranch::Complex
            ));

            // Certificate invariant: `branch_fits_budget` must never hide a
            // retirement for any slot or limit on either dense or sparse rings.
            for row in &d {
                let size = chain_branch_root(&d, row.slot)
                    .map_or(0, |root| chain_branch_members(&d, root).len());
                for limit in 0..=d.len() {
                    if crate::serve::cache::branch_fits_budget(&d, row.slot, limit) {
                        assert!(
                            size <= limit,
                            "base={base} slot={} size={size} limit={limit}",
                            row.slot
                        );
                    }
                }
            }

            // Removing S3_0 leaves H with 2 exact children (S1_0 with child S1_1, and S2_0):
            // H STILL qualifies via `exact_kids >= 2 && has_grandchild`!
            d.retain(|e| e.slot != base + 6);
            for row in &d {
                let size = chain_branch_root(&d, row.slot)
                    .map_or(0, |root| chain_branch_members(&d, root).len());
                for limit in 0..=d.len() {
                    if crate::serve::cache::branch_fits_budget(&d, row.slot, limit) {
                        assert!(
                            size <= limit,
                            "2-child+grandchild base={base} slot={} size={size} limit={limit}",
                            row.slot
                        );
                    }
                }
            }
            assert_eq!(chain_branch_root(&d, base + 2), None);
            assert_eq!(chain_branch_root(&d, base + 4), Some(base + 3));
            assert_eq!(chain_branch_root(&d, base + 5), Some(base + 5));
            match super::try_linear_branch(&d, base + 4, 8) {
                super::LinearBranch::Linear { indices, len } => {
                    let slots: Vec<i64> = indices[..len].iter().map(|&i| d[i].slot).collect();
                    assert_eq!(slots, vec![base + 4, base + 3]);
                }
                _ => panic!("S1 (len 2) under 2-child+grandchild H must still certify Linear"),
            }
        }
    }

    #[test]
    fn dense_scratch_hysteresis_shrinks_after_c2048_spike() {
        super::reset_dense_scratch();
        // Grow `idx_gen`/`parent_gen` to C2048 scale (32,768) and spike `leaves`
        // strictly past `DENSE_RETAIN_SLOTS * 2` (12,288 > 8,192), then clear `leaves`
        // so `maybe_shrink_after_call` must visibly shrink `leaves.capacity()`.
        let mut leaves_cap_before = 0usize;
        super::with_dense_scratch(|s| {
            let _ = s.next_gen();
            s.ensure_parents(24_000);
            s.ensure_idx(24_000);
            s.leaves.reserve(super::DENSE_RETAIN_SLOTS * 3);
            leaves_cap_before = s.leaves.capacity();
            assert_eq!(s.parent_gen.len(), super::DENSE_SLOT_LIMIT);
            assert_eq!(s.idx_gen.len(), super::DENSE_SLOT_LIMIT);
            assert!(
                leaves_cap_before > super::DENSE_RETAIN_SLOTS * 2,
                "pre-shrink leaves spike {} must exceed 2x retain cap",
                leaves_cap_before
            );
            s.leaves.clear();
        });
        super::with_dense_scratch(|s| {
            let cap_after = s.leaves.capacity();
            assert!(
                cap_after > 0
                    && cap_after < leaves_cap_before
                    && cap_after <= super::DENSE_RETAIN_SLOTS,
                "leaves capacity did not shrink into retain bound: before={leaves_cap_before}, after={cap_after}, retain={}",
                super::DENSE_RETAIN_SLOTS
            );
        });
        // Sustained small calls trigger automatic post-spike shrink back to DENSE_RETAIN_SLOTS.
        for _ in 0..super::DENSE_SHRINK_STREAK {
            super::with_dense_scratch(|s| {
                let _ = s.next_gen();
                s.ensure_parents(64);
                s.ensure_idx(64);
            });
        }
        super::with_dense_scratch(|s| {
            assert!(
                s.parent_gen.len() <= super::DENSE_RETAIN_SLOTS,
                "parent_gen len {} exceeded retain bound {}",
                s.parent_gen.len(),
                super::DENSE_RETAIN_SLOTS
            );
            assert!(
                s.idx_gen.len() <= super::DENSE_RETAIN_SLOTS,
                "idx_gen len {} exceeded retain bound {}",
                s.idx_gen.len(),
                super::DENSE_RETAIN_SLOTS
            );
        });
        super::reset_dense_scratch();
    }

    #[test]
    fn direct_chain_walk_matches_first_wins_across_orderings_duplicates_and_extremes() {
        let page = 16usize;
        let boot = test_boot(0x64, page as u32);
        let tok: Vec<u32> = (0..32).collect();
        let make = |slot: i64, parent: Option<i64>, shared: bool| {
            let mut e = cached_for(&boot, &tok, slot, 0, 2);
            e.link = Some(ChainLink {
                parent,
                reply: false,
                stored_alloc: 0,
                stored_turns: 0,
                had_child: false,
                shared_or_forked: shared,
                reused: false,
            });
            e
        };
        let check_all = |ring: &VecDeque<CachedPrefix>, probes: &[i64]| {
            let parents = slot_parents(ring);
            for &p in probes {
                let ref_root = chain_root_in(&parents, ring.len(), p);
                assert_eq!(super::chain_root_fast(ring, p), ref_root, "chain_root({p})");
                let mut ref_anc = vec![p];
                let mut cur = parents.get(&p).copied().flatten();
                let mut guard = 0usize;
                while let Some(s) = cur {
                    ref_anc.push(s);
                    cur = parents.get(&s).copied().flatten();
                    guard += 1;
                    if guard > ring.len() + 2 {
                        break;
                    }
                }
                if guard <= ring.len() + 2 {
                    assert_eq!(
                        super::chain_ancestors_fast(ring, p),
                        ref_anc,
                        "chain_ancestors({p})"
                    );
                }
            }
        };

        // 1. push_front & push_back & rotated VecDeque (both s0 and s1 non-empty)
        for push_front in [false, true] {
            let mut ring = VecDeque::with_capacity(64);
            for i in 0..32i64 {
                let slot = 100 + i;
                let parent = if i % 4 == 0 { None } else { Some(slot - 1) };
                let e = make(slot, parent, false);
                if push_front {
                    ring.push_front(e);
                } else {
                    ring.push_back(e);
                }
            }
            // Rotate so both `as_slices()` halves are non-empty.
            for _ in 0..5 {
                let front = ring.pop_front().unwrap();
                ring.push_back(front);
            }
            check_all(&ring, &[99, 100, 103, 115, 131, 999]);
            assert_eq!(super::chain_branch_root_fast(&ring, 100), None);
            assert_eq!(super::chain_branch_root_fast(&ring, 103), Some(101));
            assert_eq!(super::chain_branch_root_fast(&ring, 131), Some(129));
            assert_eq!(super::chain_branch_root_fast(&ring, 999), None);
        }

        // 2. Duplicate slots: earlier duplicate of start or intermediate ancestor
        //    must strictly win (forcing fallback from direct walk).
        let mut dup_ring = VecDeque::new();
        dup_ring.push_back(make(10, None, false));
        dup_ring.push_back(make(20, Some(10), false)); // first-wins for 20 -> 10
        dup_ring.push_back(make(30, Some(20), false)); // first-wins for 30 -> 20
        dup_ring.push_back(make(99, None, false));
        dup_ring.push_back(make(20, Some(99), false)); // later duplicate of 20
        dup_ring.push_back(make(30, Some(20), false)); // later duplicate of 30 at back!
        check_all(&dup_ring, &[10, 20, 30, 99, 777]);
        assert_eq!(super::chain_branch_root_fast(&dup_ring, 30), Some(20));

        // 3. Extreme i64 slot IDs (range-filter two's-complement wraparound check)
        let mut extreme = VecDeque::new();
        extreme.push_back(make(i64::MIN + 1, None, false));
        extreme.push_back(make(i64::MAX - 1, Some(i64::MIN + 1), false));
        extreme.push_back(make(0, Some(i64::MAX - 1), false));
        check_all(&extreme, &[i64::MIN + 1, i64::MAX - 1, 0, -1, 1]);
        assert_eq!(
            super::chain_branch_root_fast(&extreme, 0),
            Some(i64::MAX - 1)
        );

        // 4. Cycle safety (must terminate without infinite loop)
        let mut cyc = VecDeque::new();
        cyc.push_back(make(1, Some(2), false));
        cyc.push_back(make(2, Some(1), false));
        assert_eq!(super::chain_root_fast(&cyc, 1), None);
        assert_eq!(super::chain_branch_root_fast(&cyc, 1), None);
    }

    #[test]
    fn live_subtree_and_idle_reclaimable_fast_paths_match_oracles_across_edge_cases() {
        use std::collections::HashMap;

        use crate::serve::cache::take_with_descendants;
        use ember_core::page_pool::PagePool;

        fn legacy_idle_reclaimable(cached: &VecDeque<CachedPrefix>) -> usize {
            let len = cached.len();
            if len == 0 {
                return 0;
            }
            let mut slot_to_idx: HashMap<i64, usize> = HashMap::with_capacity(len);
            for (idx, entry) in cached.iter().enumerate() {
                slot_to_idx.entry(entry.slot).or_insert(idx);
            }
            let mut protected = vec![false; len];
            for (idx, entry) in cached.iter().enumerate() {
                if !entry.in_use {
                    continue;
                }
                let mut cur = idx;
                let mut hops = 0usize;
                while !protected[cur] && hops <= len {
                    protected[cur] = true;
                    hops += 1;
                    let Some(parent_slot) = cached[cur].parent_slot() else {
                        break;
                    };
                    let Some(&pidx) = slot_to_idx.get(&parent_slot) else {
                        break;
                    };
                    cur = pidx;
                }
            }
            cached
                .iter()
                .enumerate()
                .filter(|&(idx, _)| !protected[idx])
                .map(|(_, entry)| entry.lease.as_ref().map_or(0, ember_core::PageLease::len))
                .sum()
        }

        fn legacy_slots_with_live_subtree(cached: &VecDeque<CachedPrefix>) -> HashSet<i64> {
            let parents = slot_parents(cached);
            let mut blocked = HashSet::new();
            for entry in cached.iter().filter(|e| e.in_use) {
                let mut cur = Some(entry.slot);
                while let Some(slot) = cur {
                    if !blocked.insert(slot) {
                        break;
                    }
                    cur = parents.get(&slot).copied().flatten();
                }
            }
            blocked
        }

        let boot = test_boot(0x65, 16);
        let tok: Vec<u32> = (0..32).collect();
        let pool = PagePool::new(4096);
        let make = |slot: i64, parent: Option<i64>, in_use: bool, pages: usize| {
            let mut e = cached_for(&boot, &tok, slot, 0, pages);
            e.in_use = in_use;
            e.link = Some(ChainLink {
                parent,
                reply: false,
                stored_alloc: 0,
                stored_turns: 0,
                had_child: false,
                shared_or_forked: false,
                reused: false,
            });
            if pages > 0 {
                e.lease = Some(pool.lease(pages).expect("pool has room"));
            }
            e
        };

        let verify_ring = |label: &str, ring: &VecDeque<CachedPrefix>, probes: &[i64]| {
            let ref_blocked = legacy_slots_with_live_subtree(ring);
            let ref_reclaim = legacy_idle_reclaimable(ring);
            assert_eq!(
                super::idle_cached_reclaimable_pages_fast(ring),
                ref_reclaim,
                "{label}: idle_cached_reclaimable_pages_fast mismatch"
            );
            let presence = super::live_subtree_presence_fast(ring);
            assert_eq!(
                presence.is_none(),
                ref_blocked.is_empty(),
                "{label}: live_subtree_presence_fast emptiness mismatch"
            );
            for &probe in probes {
                let ref_in_live = ref_blocked.contains(&probe);
                let ref_present = ring.iter().any(|e| e.slot == probe);
                assert_eq!(
                    super::slot_has_live_subtree_and_present_fast(ring, probe),
                    (ref_in_live, ref_present),
                    "{label}: slot_has_live_subtree_and_present_fast({probe}) mismatch"
                );
                assert_eq!(
                    presence.as_ref().is_some_and(|p| p.contains(probe)),
                    ref_in_live,
                    "{label}: live_subtree_presence_fast.contains({probe}) mismatch"
                );
                let ref_any_match = ring.iter().any(|e| e.slot == probe);
                let ref_any_blocked = ring
                    .iter()
                    .any(|e| e.slot == probe && ref_blocked.contains(&e.slot));
                assert_eq!(
                    super::any_matching_in_live_subtree_fast(ring, |e| e.slot == probe),
                    (ref_any_match, ref_any_blocked),
                    "{label}: any_matching_in_live_subtree_fast({probe}) mismatch"
                );
            }
            // Multi-entry predicate test (all even slots).
            let ref_even_match = ring.iter().any(|e| e.slot % 2 == 0);
            let ref_even_blocked = ring
                .iter()
                .any(|e| e.slot % 2 == 0 && ref_blocked.contains(&e.slot));
            assert_eq!(
                super::any_matching_in_live_subtree_fast(ring, |e| e.slot % 2 == 0),
                (ref_even_match, ref_even_blocked),
                "{label}: even-slot predicate mismatch"
            );
        };

        // 1. Empty ring
        let empty = VecDeque::new();
        verify_ring("empty", &empty, &[0, 1, -1]);

        // 2. All-idle ring & root-only pinned ring
        let mut root_only = VecDeque::new();
        for i in 0..16i64 {
            root_only.push_back(make(i, None, false, (i as usize % 4) + 1));
        }
        verify_ring("all_idle", &root_only, &[0, 7, 15, 99]);
        root_only[3].in_use = true;
        root_only[11].in_use = true;
        verify_ring("root_only_pinned", &root_only, &[0, 3, 7, 11, 15, 99]);

        // 3. Multi-turn dense ring with shared ancestors + rotated deque (`s0` & `s1` non-empty)
        let mut dense = VecDeque::with_capacity(64);
        // Shared root 10 -> interior 11 -> two pinned leaves 12, 13 (tests no double-subtraction!)
        dense.push_back(make(10, None, false, 7));
        dense.push_back(make(11, Some(10), false, 5));
        dense.push_back(make(12, Some(11), true, 3));
        dense.push_back(make(13, Some(11), true, 4));
        // Unpinned branch 20 -> 21 -> 22
        dense.push_back(make(20, None, false, 6));
        dense.push_back(make(21, Some(20), false, 2));
        dense.push_back(make(22, Some(21), false, 8));
        // Orphaned dense parent 777 & orphaned negative parent -42
        dense.push_back(make(30, Some(777), true, 3));
        dense.push_back(make(31, Some(-42), true, 2));
        dense.push_back(make(32, Some(99_999), true, 1));
        for _ in 0..4 {
            let x = dense.pop_front().unwrap();
            dense.push_back(x);
        }
        verify_ring(
            "dense_shared_orphans_rotated",
            &dense,
            &[
                10, 11, 12, 13, 20, 21, 22, 30, 31, 32, 777, -42, 99_999, 500,
            ],
        );

        // 4. Duplicate slots (first-wins parent link + distinct index `in_use` semantics)
        let mut dup = VecDeque::new();
        dup.push_back(make(5, None, false, 9)); // idx 0: first-wins parent=None, idle
        dup.push_back(make(5, Some(8), true, 4)); // idx 1: duplicate slot 5, in_use=true, parent=8
        dup.push_back(make(8, None, false, 6)); // idx 2: slot 8
        dup.push_back(make(9, Some(5), false, 3));
        verify_ring("dup_slots", &dup, &[5, 8, 9, 10]);

        // 5. Cycles & sentinel i64::MIN & out-of-range slots
        let mut cyc = VecDeque::new();
        cyc.push_back(make(1, Some(2), true, 5));
        cyc.push_back(make(2, Some(1), false, 7));
        cyc.push_back(make(3, Some(3), true, 2));
        cyc.push_back(make(4, None, false, 11));
        verify_ring("cycles", &cyc, &[1, 2, 3, 4, 5]);

        let mut sparse = VecDeque::new();
        sparse.push_back(make(i64::MIN, None, false, 4));
        sparse.push_back(make(100_000, Some(i64::MIN), true, 3));
        sparse.push_back(make(-5, Some(100_000), false, 6));
        sparse.push_back(make(200_000, None, false, 8));
        verify_ring(
            "sparse_sentinel",
            &sparse,
            &[i64::MIN, 100_000, -5, 200_000, 0],
        );

        // 6. Multi-seed `take_with_descendants` leaf fast path vs brute-force multi-pass oracle
        //    covering <=16 seeds, >16 seeds (dense + sparse), rotated deque, and non-leaf seeds.
        fn brute_take_with_descendants(
            cached: &mut VecDeque<CachedPrefix>,
            mut select: impl FnMut(&CachedPrefix) -> bool,
        ) -> Vec<CachedPrefix> {
            let mut dropped = Vec::new();
            let mut drop_slots: HashSet<i64> = HashSet::new();
            loop {
                let mut moved = false;
                let mut kept = VecDeque::with_capacity(cached.len());
                while let Some(entry) = cached.pop_front() {
                    let hit = select(&entry)
                        || entry.parent_slot().is_some_and(|p| drop_slots.contains(&p));
                    if hit {
                        drop_slots.insert(entry.slot);
                        dropped.push(entry);
                        moved = true;
                    } else {
                        kept.push_back(entry);
                    }
                }
                *cached = kept;
                if !moved {
                    break;
                }
            }
            dropped
        }

        for &(label, base_slot, count, seed_stride, add_child_of_seed) in &[
            ("dense_4_leaves", 0i64, 32usize, 7usize, false),
            ("dense_24_leaves", 0i64, 64, 2, false),
            ("sparse_neg_24_leaves", -1000i64, 64, 2, false),
            ("sparse_high_24_leaves", 100_000i64, 64, 2, false),
            ("dense_24_with_child", 0i64, 64, 2, true),
        ] {
            let build = || {
                let mut q = VecDeque::with_capacity(count + 8);
                for i in 0..count {
                    let s = base_slot + i as i64;
                    let parent = if i % 4 == 0 { None } else { Some(s - 1) };
                    q.push_back(make(s, parent, false, 0));
                }
                if add_child_of_seed {
                    // Add a child pointing to a selected leaf seed at index 0 to trigger BFS!
                    q.push_front(make(base_slot + 9999, Some(base_slot + 3), false, 0));
                }
                for _ in 0..5 {
                    let x = q.pop_front().unwrap();
                    q.push_back(x);
                }
                q
            };
            let mut q_opt = build();
            let mut q_ref = build();
            // Select leaves (i % 4 == 3) matching stride
            let pred = |e: &CachedPrefix| {
                let rel = e.slot - base_slot;
                rel >= 0
                    && (rel as usize) < count
                    && (rel as usize) % 4 == 3
                    && ((rel as usize) / 4).is_multiple_of(seed_stride.max(1))
            };
            let d_opt: Vec<i64> = take_with_descendants(&mut q_opt, pred)
                .into_iter()
                .map(|e| e.slot)
                .collect();
            let d_ref: Vec<i64> = brute_take_with_descendants(&mut q_ref, pred)
                .into_iter()
                .map(|e| e.slot)
                .collect();
            let k_opt: Vec<i64> = q_opt.iter().map(|e| e.slot).collect();
            let k_ref: Vec<i64> = q_ref.iter().map(|e| e.slot).collect();
            assert_eq!(d_opt, d_ref, "{label}: dropped order mismatch");
            assert_eq!(k_opt, k_ref, "{label}: kept order mismatch");
        }
    }

    #[test]
    #[ignore = "timed release microbenchmark: run with --release --ignored --nocapture"]
    fn bench_live_subtree_reclaimable_and_multi_seed_leaf_ab() {
        use std::collections::HashMap;
        use std::hint::black_box;
        use std::time::Instant;

        use super::{SlotBuildHasher, SlotMap};
        use ember_core::page_pool::PagePool;

        fn legacy_idle_reclaimable(cached: &VecDeque<CachedPrefix>) -> usize {
            let len = cached.len();
            if len == 0 {
                return 0;
            }
            let mut slot_to_idx: HashMap<i64, usize> = HashMap::with_capacity(len);
            for (idx, entry) in cached.iter().enumerate() {
                slot_to_idx.entry(entry.slot).or_insert(idx);
            }
            let mut protected = vec![false; len];
            for (idx, entry) in cached.iter().enumerate() {
                if !entry.in_use {
                    continue;
                }
                let mut cur = idx;
                let mut hops = 0usize;
                while !protected[cur] && hops <= len {
                    protected[cur] = true;
                    hops += 1;
                    let Some(parent_slot) = cached[cur].parent_slot() else {
                        break;
                    };
                    let Some(&pidx) = slot_to_idx.get(&parent_slot) else {
                        break;
                    };
                    cur = pidx;
                }
            }
            cached
                .iter()
                .enumerate()
                .filter(|&(idx, _)| !protected[idx])
                .map(|(_, entry)| entry.lease.as_ref().map_or(0, ember_core::PageLease::len))
                .sum()
        }

        let boot = test_boot(0x66, 16);
        let tok: Vec<u32> = (0..32).collect();
        for &(label, ring_len, pinned_chains, iters) in &[
            ("c512_r3328_chains", 3_328usize, 256usize, 400usize),
            ("c1024_r10768_chains", 10_768, 512, 150),
            ("c1024_r10768_roots", 10_768, 0, 150),
        ] {
            let pool = PagePool::new(ring_len * 2 + 16);
            let mut ring = VecDeque::with_capacity(ring_len);
            for i in 0..ring_len {
                let slot = i as i64;
                let depth = i % 4;
                let parent = if pinned_chains == 0 || depth == 0 {
                    None
                } else {
                    Some(slot - 1)
                };
                let mut e = cached_for(&boot, &tok, slot, (i * 2) as i64, 2);
                e.lease = Some(pool.lease(2).expect("pool"));
                e.link = Some(ChainLink {
                    parent,
                    reply: false,
                    stored_alloc: 0,
                    stored_turns: depth as u64,
                    had_child: depth < 3 && pinned_chains > 0,
                    shared_or_forked: false,
                    reused: false,
                });
                if pinned_chains > 0 {
                    if i < pinned_chains * 4 && depth == 3 {
                        e.in_use = true;
                    }
                } else if i < 512 {
                    e.in_use = true;
                }
                ring.push_back(e);
            }

            // Warmup + parity assert
            let ref_v = legacy_idle_reclaimable(&ring);
            let opt_v = super::idle_cached_reclaimable_pages_fast(&ring);
            assert_eq!(ref_v, opt_v);

            let mut leg_rounds = [0.0f64; 5];
            let mut opt_rounds = [0.0f64; 5];
            for r in 0..5 {
                let t0 = Instant::now();
                let mut s0 = 0usize;
                for _ in 0..iters {
                    s0 = s0.wrapping_add(legacy_idle_reclaimable(black_box(&ring)));
                }
                leg_rounds[r] = t0.elapsed().as_nanos() as f64 / iters as f64;

                let t1 = Instant::now();
                let mut s1 = 0usize;
                for _ in 0..iters {
                    s1 = s1
                        .wrapping_add(super::idle_cached_reclaimable_pages_fast(black_box(&ring)));
                }
                opt_rounds[r] = t1.elapsed().as_nanos() as f64 / iters as f64;
                assert_eq!(s0, s1);
            }
            leg_rounds.sort_by(|a, b| a.total_cmp(b));
            opt_rounds.sort_by(|a, b| a.total_cmp(b));
            println!(
                "BENCH_IDLE_RECLAIMABLE {label}: legacy_med={:.1}us opt_med={:.1}us speedup={:.2}x",
                leg_rounds[2] / 1e3,
                opt_rounds[2] / 1e3,
                leg_rounds[2] / opt_rounds[2].max(1e-6)
            );

            // slot_has_live_subtree_and_present_fast vs slots_with_live_subtree().contains()
            let probe_miss = (ring_len + 100) as i64;
            let probe_hit = 0i64;
            for &(plabel, probe) in &[("miss", probe_miss), ("hit", probe_hit)] {
                let mut lr = [0.0f64; 5];
                let mut or = [0.0f64; 5];
                for r in 0..5 {
                    let t0 = Instant::now();
                    let mut c0 = 0usize;
                    for _ in 0..iters {
                        c0 +=
                            usize::from(slots_with_live_subtree(black_box(&ring)).contains(&probe));
                    }
                    lr[r] = t0.elapsed().as_nanos() as f64 / iters as f64;

                    let t1 = Instant::now();
                    let mut c1 = 0usize;
                    for _ in 0..iters {
                        c1 += usize::from(
                            super::slot_has_live_subtree_and_present_fast(black_box(&ring), probe)
                                .0,
                        );
                    }
                    or[r] = t1.elapsed().as_nanos() as f64 / iters as f64;
                    assert_eq!(c0, c1);
                }
                lr.sort_by(|a, b| a.total_cmp(b));
                or.sort_by(|a, b| a.total_cmp(b));
                println!(
                    "BENCH_SLOT_LIVE_SUBTREE {label}_{plabel}: legacy_med={:.1}us opt_med={:.1}us speedup={:.2}x",
                    lr[2] / 1e3,
                    or[2] / 1e3,
                    lr[2] / or[2].max(1e-6)
                );
            }
        }

        // Multi-seed leaf `take_with_descendants` (34 leaves at R=10,768) vs legacy SlotMap+BFS
        let build_leaf_ring = |n: usize| {
            let mut q = VecDeque::with_capacity(n);
            for i in 0..n {
                let s = i as i64;
                let depth = i % 4;
                let mut e = cached_for(&boot, &tok, s, (i * 2) as i64, 2);
                e.link = Some(ChainLink {
                    parent: if depth == 0 { None } else { Some(s - 1) },
                    reply: false,
                    stored_alloc: 0,
                    stored_turns: depth as u64,
                    had_child: depth < 3,
                    shared_or_forked: false,
                    reused: false,
                });
                q.push_back(e);
            }
            q
        };
        let legacy_take_multi = |cached: &mut VecDeque<CachedPrefix>, stride: usize| {
            let len = cached.len();
            let mut seeds: Vec<usize> = Vec::new();
            for (index, entry) in cached.iter().enumerate() {
                if entry.slot % 4 == 3 && ((entry.slot as usize) / 4).is_multiple_of(stride) {
                    seeds.push(index);
                }
            }
            let mut children: SlotMap<Vec<usize>> =
                SlotMap::with_capacity_and_hasher(len, SlotBuildHasher::default());
            for (index, entry) in cached.iter().enumerate() {
                if let Some(parent) = entry.parent_slot() {
                    children.entry(parent).or_default().push(index);
                }
            }
            let mut best_pass = vec![u32::MAX; len];
            let mut queue: VecDeque<(u32, usize)> = VecDeque::with_capacity(seeds.len());
            for idx in seeds {
                best_pass[idx] = 0;
                queue.push_back((0, idx));
            }
            let mut removed_count = 0usize;
            while let Some((pass, idx)) = queue.pop_front() {
                if pass > best_pass[idx] {
                    continue;
                }
                removed_count += 1;
                if let Some(kids) = children.get(&cached[idx].slot) {
                    for &child_idx in kids {
                        let next_pass = if child_idx > idx { pass } else { pass + 1 };
                        if next_pass < best_pass[child_idx] {
                            best_pass[child_idx] = next_pass;
                            if next_pass == pass {
                                queue.push_front((next_pass, child_idx));
                            } else {
                                queue.push_back((next_pass, child_idx));
                            }
                        }
                    }
                }
            }
            let old = std::mem::take(cached);
            cached.reserve(len.saturating_sub(removed_count));
            let mut dropped = Vec::with_capacity(removed_count);
            for (idx, entry) in old.into_iter().enumerate() {
                if best_pass[idx] != u32::MAX {
                    dropped.push(entry);
                } else {
                    cached.push_back(entry);
                }
            }
            dropped.len()
        };
        let mut lt = [0.0f64; 5];
        let mut ot = [0.0f64; 5];
        let take_iters = 20usize;
        for r in 0..5 {
            let mut leg_ns = 0u128;
            let mut opt_ns = 0u128;
            for _ in 0..take_iters {
                let mut q0 = build_leaf_ring(10_768);
                let mut q1 = build_leaf_ring(10_768);
                let t0 = Instant::now();
                let n0 = legacy_take_multi(black_box(&mut q0), 80);
                leg_ns += t0.elapsed().as_nanos();
                let t1 = Instant::now();
                let n1 = crate::serve::cache::take_with_descendants(black_box(&mut q1), |e| {
                    e.slot % 4 == 3 && ((e.slot as usize) / 4).is_multiple_of(80)
                })
                .len();
                opt_ns += t1.elapsed().as_nanos();
                assert_eq!(n0, n1);
                assert_eq!(q0.len(), q1.len());
            }
            lt[r] = leg_ns as f64 / take_iters as f64;
            ot[r] = opt_ns as f64 / take_iters as f64;
        }
        lt.sort_by(|a, b| a.total_cmp(b));
        ot.sort_by(|a, b| a.total_cmp(b));
        println!(
            "BENCH_TAKE_MULTI_LEAF r10768_34leaves: legacy_med={:.1}us opt_med={:.1}us speedup={:.2}x",
            lt[2] / 1e3,
            ot[2] / 1e3,
            lt[2] / ot[2].max(1e-6)
        );
    }
}
