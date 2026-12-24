//! Scan-resistant leaf-victim eviction policy and chain-topology helpers for
//! the resident prefix cache.

use super::{index, CachedPrefix};

/// Child indices of a resident parent inside a single pass: linear chains
/// (the common case) stay inline without allocating, while shared/forked heads
/// spill to a `Vec<usize>`.
pub(super) enum ChildIndices {
    One(usize),
    Many(Vec<usize>),
}

impl ChildIndices {
    pub(super) fn push(&mut self, index: usize) {
        match self {
            Self::One(first) => *self = Self::Many(vec![*first, index]),
            Self::Many(list) => list.push(index),
        }
    }

    pub(super) fn single(&self) -> Option<usize> {
        match *self {
            Self::One(index) => Some(index),
            Self::Many(_) => None,
        }
    }

    pub(super) fn has_multiple(&self) -> bool {
        matches!(self, Self::Many(_))
    }

    pub(super) fn for_each(&self, mut f: impl FnMut(usize)) {
        match self {
            Self::One(index) => f(*index),
            Self::Many(list) => {
                for &index in list {
                    f(index);
                }
            }
        }
    }
}

/// Every resident slot and its chain parent (`None` for a head or a legacy
/// entry). Building this once turns the chain walks below from "scan the deque
/// for each parent step" into O(entries + depth); the deque remains the owner.
pub(super) fn slot_parents(
    cached: &std::collections::VecDeque<CachedPrefix>,
) -> index::SlotMap<Option<i64>> {
    let mut parents =
        index::SlotMap::with_capacity_and_hasher(cached.len(), index::SlotBuildHasher::default());
    for entry in cached {
        // First wins, matching the `cached.iter().find(slot)` walk this
        // replaces if a malformed fixture ever repeats a slot.
        parents
            .entry(entry.slot)
            .or_insert_with(|| entry.parent_slot());
    }
    parents
}

/// The resident slots some entry names as its parent. A slot in this set is an
/// interior checkpoint: it has pages a child's restore still names.
#[cfg(test)]
pub(crate) fn slots_with_children(
    cached: &std::collections::VecDeque<CachedPrefix>,
) -> std::collections::HashSet<i64> {
    cached
        .iter()
        .filter_map(CachedPrefix::parent_slot)
        .collect()
}

/// Parent slot -> child slots, in deque order. Used where an operation needs
/// the children of a handful of chain members without scanning the deque for
/// each one.
pub(crate) fn children_by_parent(
    cached: &std::collections::VecDeque<CachedPrefix>,
) -> index::SlotMap<Vec<i64>> {
    let mut children: index::SlotMap<Vec<i64>> =
        index::SlotMap::with_hasher(index::SlotBuildHasher::default());
    for entry in cached {
        if let Some(parent) = entry.parent_slot() {
            children.entry(parent).or_default().push(entry.slot);
        }
    }
    children
}

/// `chain_root` over a prebuilt parent table, so a caller that walks many
/// slots does not rebuild the table per walk.
pub(super) fn chain_root_in(
    parents: &index::SlotMap<Option<i64>>,
    resident: usize,
    slot: i64,
) -> Option<i64> {
    let mut current = slot;
    for _ in 0..resident.saturating_add(1) {
        match parents.get(&current) {
            Some(None) => return Some(current),
            Some(Some(parent)) => current = *parent,
            None => return None,
        }
    }
    None
}

/// Every slot whose subtree (the slot itself or a descendant) still has a live
/// reader.
///
/// A removal must never take one of these: a chain child names its ancestors'
/// pages, so dropping an ancestor frees pages a pinned child's restore or
/// decode may still read. The set is built by walking each pinned entry's
/// parent links, which also covers the pinned entry itself.
#[cfg(test)]
pub(crate) fn slots_with_live_subtree(
    cached: &std::collections::VecDeque<CachedPrefix>,
) -> Vec<i64> {
    index::slots_with_live_subtree_fast(cached)
}

/// Zero-allocation check for whether `slot` belongs to any live subtree.
pub(crate) fn slot_has_live_subtree(
    cached: &std::collections::VecDeque<CachedPrefix>,
    slot: i64,
) -> bool {
    index::slot_has_live_subtree_and_present_fast(cached, slot).0
}

/// Zero-allocation check returning `(in_live_subtree, has_same_slot)` for `slot`.
pub(crate) fn slot_has_live_subtree_and_present(
    cached: &std::collections::VecDeque<CachedPrefix>,
    slot: i64,
) -> (bool, bool) {
    index::slot_has_live_subtree_and_present_fast(cached, slot)
}

/// Conflict-first check returning `(any_match, any_match_in_live_subtree)` without
/// allocating a blocked-slot list or running O(R * |blocked|) `.contains()` scans.
pub(crate) fn any_matching_in_live_subtree(
    cached: &std::collections::VecDeque<CachedPrefix>,
    matches: impl FnMut(&CachedPrefix) -> bool,
) -> (bool, bool) {
    index::any_matching_in_live_subtree_fast(cached, matches)
}

/// Zero-`Vec<i64>` O(1)-lookup membership set of slots with a live subtree.
pub(crate) fn live_subtree_presence(
    cached: &std::collections::VecDeque<CachedPrefix>,
) -> Option<index::SlotPresence> {
    index::live_subtree_presence_fast(cached)
}

/// Single-pass, zero-`HashMap` idle reclaimable page counter matching
/// `Serving::idle_cached_reclaimable_pages`.
pub(crate) fn idle_cached_reclaimable_pages_fast(
    cached: &std::collections::VecDeque<CachedPrefix>,
) -> usize {
    index::idle_cached_reclaimable_pages_fast(cached)
}

/// Idle reclaimable page count that also excludes explicitly pinned Brain
/// Anchor entries (`#2658`) and every ancestor whose pages their restore may
/// still read.
///
/// [`idle_cached_reclaimable_pages_fast`] cannot see the continuation store's
/// pinned `(domain, tip_hash)` keys, so a pinned multi-turn anchor and its
/// parent chain were still reported as reclaimable headroom by callers such as
/// Wide P2P hydration, CP warm hydration, and transfer-index admission. Those
/// callers use the count to decide whether a P2P copy can be admitted or a
/// cold eviction is needed; over-counting pinned pages can trigger a pointless
/// eviction pass before the real `InsufficientHeadroom` refusal and can leave
/// a caller believing it freed pages that the eviction path is forbidden to
/// drop. When no anchors are pinned (the default) this is the exact fast path
/// with one atomic-load-equivalent branch at the caller.
pub(crate) fn idle_cached_reclaimable_pages_with_pinned_anchors(
    cached: &std::collections::VecDeque<CachedPrefix>,
    pinned_anchors: Option<&std::collections::HashSet<crate::serve::continuations::AnchorPinKey>>,
) -> usize {
    let Some(pinned) = pinned_anchors.filter(|pins| !pins.is_empty()) else {
        return idle_cached_reclaimable_pages_fast(cached);
    };
    let ctx = super::gdsf::EvictionContext::default().with_pinned_anchors(Some(pinned));
    idle_pages_by_slot(cached, &ctx)
}

pub(super) fn idle_pages_by_slot(
    cached: &std::collections::VecDeque<CachedPrefix>,
    ctx: &super::gdsf::EvictionContext<'_>,
) -> usize {
    let blocked = super::protected_reclaim_slots(cached, |e| e.in_use || ctx.is_pinned(e));
    cached
        .iter()
        .filter(|entry| !blocked.contains(&entry.slot))
        .map(|entry| entry.lease.as_ref().map_or(0, ember_core::PageLease::len))
        .sum()
}

/// How long a checkpoint stays "active" for eviction ordering.
///
/// The agent replay alternates C1 and C4 passes over the same eight
/// conversations; a pass ends, the other starts, and the second pass re-reads
/// checkpoints the first stored. A conversation touched inside this window is
/// never displaced while an older checkpoint is resident. The policy is a
/// ranking, not a reservation: the hot set draws from the same fixed pool, so
/// no bytes are added beyond the cache's `capacity_pages x page_bytes` bound,
/// and when every candidate is active the ordinary LRU order still applies
/// (the cache cannot exceed its bound by keeping them).
pub(crate) const CACHE_ACTIVE_WINDOW_MS: u64 = 60_000;

/// Reuse-protection window (4 minutes) for checkpoints that have already served
/// a hit (or continued a reused private session) or anchored a shared preamble
/// or fork.
///
/// At high concurrency (C512-C1024), active multi-turn sessions routinely see
/// 60-180 s inter-turn gaps while queued behind decode/prefill waves, exceeding
/// [`CACHE_ACTIVE_WINDOW_MS`]. Ranking proven-reusable checkpoints in higher
/// eviction tiers inside this window keeps continuous cold one-shot arrivals in
/// the probationary tier so they evict each other before displacing active
/// multi-turn sessions or shared roots, while abandoned sessions — including
/// orphaned `shared_or_forked` heads whose last child has already retired —
/// demote back to tier 0 past this window and reclaim in ordinary LRU order.
pub(crate) const CACHE_PROTECTED_WINDOW_MS: u64 = 240_000;

/// Whether a checkpoint with `last_active_ms` is inside the active window at
/// `now_ms`.
#[inline]
fn cache_entry_active_at(last_active_ms: u64, now_ms: u64) -> bool {
    last_active_ms != 0 && now_ms.saturating_sub(last_active_ms) < CACHE_ACTIVE_WINDOW_MS
}

/// Whether `entry` was touched inside the active window at `now_ms`.
///
/// `last_active_ms == 0` is a fixture or a pre-clock entry; it ranks as old so
/// the deterministic LRU tests keep their order.
#[inline]
pub(crate) fn cache_entry_active(entry: &CachedPrefix, now_ms: u64) -> bool {
    cache_entry_active_at(entry.last_active_ms, now_ms)
}

/// Eviction-protection tier of `entry` evaluated at `last_active_ms` relative
/// to `now_ms`.
#[inline]
fn cache_entry_protection_tier_at(entry: &CachedPrefix, last_active_ms: u64, now_ms: u64) -> u8 {
    if last_active_ms == 0 || now_ms.saturating_sub(last_active_ms) >= CACHE_PROTECTED_WINDOW_MS {
        return 0;
    }
    if entry.is_shared_or_forked() {
        3
    } else if entry.is_reused() {
        2
    } else if entry.parent_slot().is_some() {
        1
    } else {
        0
    }
}

/// Eviction-protection tier of `entry` at `now_ms`:
/// - `0`: standalone probationary root (never reused, no parent, not
///   shared/forked; also pre-clock fixtures with `last_active_ms == 0`, or any
///   entry stale past [`CACHE_PROTECTED_WINDOW_MS`]).
/// - `1`: probationary chain child (an unreused Turn-0 branch anchored under a
///   resident parent such as a shared system preamble, within
///   [`CACHE_PROTECTED_WINDOW_MS`]). Evicts before any proven-reusable session
///   (`2`) while surviving standalone one-shot cold-document scans (`0`).
/// - `2`: protected reusable session checkpoint (`is_reused()`).
/// - `3`: shared preamble or multi-branch fork anchor (`is_shared_or_forked()`).
///
/// Note on `shared_or_forked` expiry: while any descendant remains resident,
/// the anchor is an interior node and is excluded from eviction by the
/// leaves-first filter regardless of age. Once orphaned (zero resident
/// children) AND idle for at least [`CACHE_PROTECTED_WINDOW_MS`] (4 minutes),
/// it intentionally demotes to tier `0` so retired system prompts from past
/// workloads reclaim cleanly in ordinary LRU order instead of pinning VRAM
/// indefinitely.
#[cfg(test)]
#[inline]
pub(crate) fn cache_entry_protection_tier(entry: &CachedPrefix, now_ms: u64) -> u8 {
    cache_entry_protection_tier_at(entry, entry.last_active_ms, now_ms)
}

/// Canonical eviction priority key for `entry` evaluated with an explicit
/// `effective_last_active_ms` (e.g. `max(entry.last_active_ms, hottest_descendant_active_ms)`
/// for VMM tiering of interior chain ancestors).
#[inline]
pub(crate) fn idle_victim_rank_with_effective_active(
    entry: &CachedPrefix,
    effective_last_active_ms: u64,
    now_ms: u64,
    ctx: &super::gdsf::EvictionContext<'_>,
) -> (bool, u8, bool, u8, u64, u64, i64) {
    let gdsf = if effective_last_active_ms == 0 {
        0
    } else {
        super::gdsf::gdsf_value_band_live(
            entry,
            now_ms.saturating_sub(effective_last_active_ms),
            ctx,
        )
    };
    (
        !entry.is_reply(),
        cache_entry_protection_tier_at(entry, effective_last_active_ms, now_ms),
        cache_entry_active_at(effective_last_active_ms, now_ms),
        gdsf,
        entry.last_used,
        entry.seq,
        entry.slot,
    )
}

/// Canonical eviction priority key for an idle leaf checkpoint with optional
/// rank-local offload and reuse-frequency context.
///
/// Lower keys evict first:
/// 1. reply leaves before exact boundaries (`!entry.is_reply()`)
/// 2. standalone probationary (`0`) before chained probationary (`1`) before
///    reused (`2`) before shared/forked (`3`)
/// 3. outside [`CACHE_ACTIVE_WINDOW_MS`] before inside
/// 4. quantized offload-aware GDSF value-density band (`0..=63`, `0` for
///    pre-clock deterministic fixtures with `last_active_ms == 0`)
/// 5. deterministic LRU `(last_used, seq, slot)`
#[inline]
pub(crate) fn idle_victim_rank_with(
    entry: &CachedPrefix,
    now_ms: u64,
    ctx: &super::gdsf::EvictionContext<'_>,
) -> (bool, u8, bool, u8, u64, u64, i64) {
    idle_victim_rank_with_effective_active(entry, entry.last_active_ms, now_ms, ctx)
}

/// Canonical eviction priority key for an idle leaf checkpoint without
/// rank-local shadow-prepark or multi-hit frequency context.
#[inline]
pub(crate) fn idle_victim_rank(
    entry: &CachedPrefix,
    now_ms: u64,
) -> (bool, u8, bool, u8, u64, u64, i64) {
    idle_victim_rank_with(entry, now_ms, &super::gdsf::EvictionContext::default())
}

/// The idle cache entry a pressure eviction takes next, incorporating
/// rank-local shadow-prepark and hit-frequency GDSF context.
pub(crate) fn idle_victim_index_with(
    cached: &std::collections::VecDeque<CachedPrefix>,
    now_ms: u64,
    ctx: &super::gdsf::EvictionContext<'_>,
) -> Option<usize> {
    let children = index::SlotPresence::from_parents(cached);
    // This path removes every alias of the selected leaf. Parent slots
    // already have a child and are not candidates.
    let blocked: index::SlotSet = cached
        .iter()
        .filter(|entry| entry.in_use || ctx.is_pinned(entry))
        .map(|entry| entry.slot)
        .collect();
    let (s0, s1) = cached.as_slices();
    let mut best: Option<IdleVictimKey> = None;
    for (index, entry) in s0.iter().chain(s1.iter()).enumerate() {
        // Leaves first: a chain parent's pages back its descendants, so an
        // idle parent is not a victim until the last child has retired. A
        // reply leaf goes before any exact boundary.
        if children.contains(entry.slot) || blocked.contains(&entry.slot) {
            continue;
        }
        let (flags, idle_ms) = IdleVictimKey::flags_and_idle(entry, now_ms);
        if let Some(cur) = best {
            if flags > cur.flags {
                continue;
            }
        }
        let key = IdleVictimKey::from_entry_with_flags(entry, flags, idle_ms, ctx, index);
        if best.is_none_or(|cur| key < cur) {
            best = Some(key);
        }
    }
    best.map(|key| key.index as usize)
}

/// The idle cache entry a pressure eviction takes next.
///
/// Order is [`idle_victim_rank`]: reply leaves first, then probationary leaves
/// before reused sessions and shared/forked anchors (within
/// [`CACHE_PROTECTED_WINDOW_MS`]), then outside [`CACHE_ACTIVE_WINDOW_MS`]
/// before inside, then quantized offload-aware GDSF value-density band, and
/// deterministic LRU `(last_used, seq, slot)` within each class. A pinned entry
/// (`in_use`) is never a victim: a live request is reading its prefix, and the
/// pool rule never preempts a running request.
#[cfg(test)]
pub(crate) fn idle_victim_index(
    cached: &std::collections::VecDeque<CachedPrefix>,
    now_ms: u64,
) -> Option<usize> {
    idle_victim_index_with(cached, now_ms, &super::gdsf::EvictionContext::default())
}

#[cfg(test)]
thread_local! {
    static EVICTION_FRONT_COMPACTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static EVICTION_BACK_COMPACTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn eviction_front_compactions() -> usize {
    EVICTION_FRONT_COMPACTIONS.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(super) fn eviction_back_compactions() -> usize {
    EVICTION_BACK_COMPACTIONS.with(std::cell::Cell::get)
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct IdleVictimKey {
    /// Packed lexicographical prefix `(not_reply << 4) | (protection_tier.min(7) << 1) | active`
    /// matching [`idle_victim_rank_with`]'s leading 3 fields identically in 1 byte.
    flags: u8,
    /// Quantized offload-aware GDSF value-density band (`0..=63`), occupying
    /// an existing alignment padding byte (`0` bytes struct growth).
    gdsf_band: u8,
    last_used: u64,
    seq: u64,
    slot: i64,
    index: u32,
}

impl IdleVictimKey {
    /// Total saturating bit-packing of `(not_reply, protection_tier, active)` so
    /// even an out-of-range future `protection_tier > 7` saturates at the 3-bit
    /// field ceiling `7` instead of wrapping modulo 8 in release builds.
    #[inline]
    pub(super) const fn pack_flags(not_reply: bool, protection_tier: u8, active: bool) -> u8 {
        let clamped_tier = if protection_tier > 0x7 {
            0x7
        } else {
            protection_tier
        };
        ((not_reply as u8) << 4) | (clamped_tier << 1) | (active as u8)
    }

    #[inline]
    fn flags_and_idle(entry: &CachedPrefix, now_ms: u64) -> (u8, Option<u64>) {
        let not_reply = !entry.is_reply();
        if entry.last_active_ms == 0 {
            return (Self::pack_flags(not_reply, 0, false), None);
        }
        let idle_ms = now_ms.saturating_sub(entry.last_active_ms);
        let active = idle_ms < CACHE_ACTIVE_WINDOW_MS;
        let protection_tier = if idle_ms >= CACHE_PROTECTED_WINDOW_MS {
            0
        } else if entry.is_shared_or_forked() {
            3
        } else if entry.is_reused() {
            2
        } else if entry.parent_slot().is_some() {
            1
        } else {
            0
        };
        (
            Self::pack_flags(not_reply, protection_tier, active),
            Some(idle_ms),
        )
    }

    #[inline]
    fn from_entry_with_flags(
        entry: &CachedPrefix,
        flags: u8,
        idle_ms: Option<u64>,
        ctx: &super::gdsf::EvictionContext<'_>,
        index: usize,
    ) -> Self {
        let gdsf_band = match idle_ms {
            Some(idle) => super::gdsf::gdsf_value_band_live(entry, idle, ctx),
            None => 0,
        };
        Self {
            flags,
            gdsf_band,
            last_used: entry.last_used,
            seq: entry.seq,
            slot: entry.slot,
            index: index as u32,
        }
    }

    #[inline]
    fn from_entry(
        entry: &CachedPrefix,
        now_ms: u64,
        ctx: &super::gdsf::EvictionContext<'_>,
        index: usize,
    ) -> Self {
        let (flags, idle_ms) = Self::flags_and_idle(entry, now_ms);
        Self::from_entry_with_flags(entry, flags, idle_ms, ctx, index)
    }
}

/// Remove idle leaf victims in exact [`idle_victim_index`] priority order until
/// their dropped leases return at least `need_pages` pages or no unpinned leaf
/// remains.
///
/// Uses generation-stamped thread-local dense scratch (`0..DENSE_SLOT_LIMIT`,
/// lazily grown up to `32,768` slots covering C64–C2048 virtual overflow rings
/// without per-call stack memset, heap allocation, or hashing; falling back to
/// `SlotMap` when any slot falls outside `0..32_768`), short-circuiting with
/// zero auxiliary heap allocations when the single highest-priority leaf
/// already satisfies `need_pages`, and driving multi-victim leaf unlocking with
/// `O(N)` Floyd heap construction, reused scratch buffers, and zero-allocation
/// in-place deque ring compaction instead of `O(K * N)` repeated scans or
/// reallocating `cached`.
/// Returns `None` when `cached` contains duplicate `slot` values (unreachable
/// in serving, possible in synthetic fixtures) or a ring too large for the
/// `u32` index table (`len >= u32::MAX`) so the caller can fall back to
/// single-victim removal.
#[cfg(test)]
pub(crate) fn take_idle_victims_for_pages(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    need_pages: usize,
    now_ms: u64,
) -> Option<Vec<CachedPrefix>> {
    take_idle_victims_for_pages_with(
        cached,
        need_pages,
        now_ms,
        &super::gdsf::EvictionContext::default(),
    )
}

/// Remove idle leaf victims in exact [`idle_victim_index_with`] priority order
/// until their dropped leases return at least `need_pages` pages or no unpinned
/// leaf remains, incorporating rank-local offload and frequency GDSF context.
pub(crate) fn take_idle_victims_for_pages_with(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    need_pages: usize,
    now_ms: u64,
    ctx: &super::gdsf::EvictionContext<'_>,
) -> Option<Vec<CachedPrefix>> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    let len = cached.len();
    if need_pages == 0 || len == 0 {
        return Some(Vec::new());
    }
    if len >= u32::MAX as usize {
        return None;
    }

    const NO_IDX: u32 = u32::MAX;

    if let Some(Some(dense_result)) = index::with_dense_scratch(|scratch| {
        let g = scratch.next_gen();
        let (s0, s1) = cached.as_slices();
        for (idx, entry) in s0.iter().chain(s1.iter()).enumerate() {
            let Ok(slot_idx) = usize::try_from(entry.slot) else {
                return None;
            };
            if slot_idx >= index::DENSE_SLOT_LIMIT {
                return None;
            }
            scratch.ensure_idx(slot_idx);
            if scratch.idx_gen[slot_idx] == g {
                return Some(None);
            }
            scratch.idx_gen[slot_idx] = g;
            scratch.idx_val[slot_idx] = idx as u32;
            if let Some(parent) = entry.parent_slot() {
                if let Ok(p_slot) = usize::try_from(parent) {
                    if p_slot < index::DENSE_SLOT_LIMIT {
                        scratch.ensure_child(p_slot);
                        if scratch.child_gen[p_slot] == g {
                            scratch.child_val[p_slot] = scratch.child_val[p_slot].saturating_add(1);
                        } else {
                            scratch.child_gen[p_slot] = g;
                            scratch.child_val[p_slot] = 1;
                        }
                    }
                }
            }
        }

        // Unified single-pass leaf scan for both single-victim and multi-victim
        // eviction across C64–C2048 (`0..32_768`): check `child_gen` FIRST so
        // interior nodes skip before touching `entry.in_use` / `entry.lease` /
        // `entry.link`, track the minimum `best` leaf in registers, and record
        // idle leaves directly into reusable `scratch.leaves` so multi-victim
        // eviction never rescans `cached` a third time.
        let child_gen = scratch.child_gen.as_slice();
        let child_len = child_gen.len();
        let mut leaves = std::mem::take(&mut scratch.leaves);
        leaves.clear();
        let mut best: Option<IdleVictimKey> = None;
        for (idx, entry) in s0.iter().chain(s1.iter()).enumerate() {
            let slot_idx = entry.slot as usize;
            if slot_idx < child_len && child_gen[slot_idx] == g {
                continue;
            }
            if entry.in_use || ctx.is_pinned(entry) {
                continue;
            }
            let key = IdleVictimKey::from_entry(entry, now_ms, ctx, idx);
            if best.is_none_or(|cur| key < cur) {
                best = Some(key);
            }
            leaves.push(Reverse(key));
        }
        let Some(best_leaf) = best else {
            leaves.clear();
            scratch.leaves = leaves;
            return Some(Some(Vec::new()));
        };
        let best_idx = best_leaf.index as usize;
        let best_pages = cached[best_idx]
            .lease
            .as_ref()
            .map_or(0, ember_core::PageLease::len);
        if best_pages >= need_pages {
            leaves.clear();
            scratch.leaves = leaves;
            return Some(Some(vec![cached
                .remove(best_idx)
                .expect("selected victim index is in bounds")]));
        }

        // Multi-victim path: `leaves` already holds every idle leaf from the
        // unified pass above; build the heap directly without a third O(N)
        // scan over `cached`.
        let mut heap = BinaryHeap::from(leaves);
        scratch.ensure_rank_len(len);
        let idx_len = scratch.idx_gen.len();
        let mut removed_count = 0usize;
        let mut sole_removed = usize::MAX;
        let mut min_idx = usize::MAX;
        let mut max_idx = 0usize;
        let mut freed_pages = 0usize;
        while freed_pages < need_pages {
            let Some(Reverse(victim)) = heap.pop() else {
                break;
            };
            let idx = victim.index as usize;
            scratch.rank_gen[idx] = g;
            scratch.rank_val[idx] = removed_count as u32;
            sole_removed = idx;
            min_idx = min_idx.min(idx);
            max_idx = max_idx.max(idx);
            removed_count += 1;
            freed_pages = freed_pages.saturating_add(
                cached[idx]
                    .lease
                    .as_ref()
                    .map_or(0, ember_core::PageLease::len),
            );
            if let Some(parent_slot) = cached[idx].parent_slot() {
                if let Ok(p_slot) = usize::try_from(parent_slot) {
                    if p_slot < idx_len && scratch.idx_gen[p_slot] == g {
                        let count = &mut scratch.child_val[p_slot];
                        debug_assert!(*count > 0);
                        *count -= 1;
                        if *count == 0 {
                            let pidx = scratch.idx_val[p_slot] as usize;
                            if !cached[pidx].in_use && !ctx.is_pinned(&cached[pidx]) {
                                heap.push(Reverse(IdleVictimKey::from_entry(
                                    &cached[pidx],
                                    now_ms,
                                    ctx,
                                    pidx,
                                )));
                            }
                        }
                    }
                }
            }
        }
        let mut recycled = heap.into_vec();
        recycled.clear();
        scratch.leaves = recycled;
        if removed_count == 0 {
            return Some(Some(Vec::new()));
        }
        if removed_count == 1 {
            return Some(Some(vec![cached
                .remove(sole_removed)
                .expect("selected victim index is in bounds")]));
        }
        // Minimal-shift two-ended in-place compaction: shift only the shorter
        // deque end (`0..=max_idx` when LRU victims cluster near the front, or
        // `min_idx..len` when near the back), drain victims into one `Vec`, and
        // permute in-place by eviction rank (eliminating the second `Vec<Option<_>>`
        // allocation and double move).
        let (mut out, rank_base) = if max_idx < len - min_idx {
            #[cfg(test)]
            EVICTION_FRONT_COMPACTIONS.with(|c| c.set(c.get() + 1));
            let mut write = max_idx + 1;
            for read in (0..=max_idx).rev() {
                if scratch.rank_gen[read] != g {
                    write -= 1;
                    if write != read {
                        cached.swap(write, read);
                        scratch.rank_val[read] = scratch.rank_val[write];
                    }
                }
            }
            debug_assert_eq!(write, removed_count);
            (cached.drain(..removed_count).collect::<Vec<_>>(), 0usize)
        } else {
            #[cfg(test)]
            EVICTION_BACK_COMPACTIONS.with(|c| c.set(c.get() + 1));
            let mut write = min_idx;
            for read in min_idx..len {
                if scratch.rank_gen[read] != g {
                    if write != read {
                        cached.swap(write, read);
                        scratch.rank_val[read] = scratch.rank_val[write];
                    }
                    write += 1;
                }
            }
            let tail_start = len - removed_count;
            debug_assert_eq!(write, tail_start);
            (cached.drain(tail_start..).collect::<Vec<_>>(), tail_start)
        };
        let ranks = &mut scratch.rank_val[rank_base..rank_base + removed_count];
        for i in 0..removed_count {
            while (ranks[i] as usize) != i {
                let target = ranks[i] as usize;
                debug_assert!(target < removed_count);
                out.swap(i, target);
                ranks.swap(i, target);
            }
        }
        Some(Some(out))
    }) {
        return dense_result;
    }

    let mut child_count = vec![0u32; len];
    let mut parent_idx = vec![NO_IDX; len];
    let mut leaves: Vec<Reverse<IdleVictimKey>> = Vec::with_capacity(len);
    let mut slot_to_idx: index::SlotMap<u32> =
        index::SlotMap::with_capacity_and_hasher(len, index::SlotBuildHasher::default());
    for (idx, entry) in cached.iter().enumerate() {
        if slot_to_idx.insert(entry.slot, idx as u32).is_some() {
            return None;
        }
    }
    for (idx, entry) in cached.iter().enumerate() {
        if let Some(parent_slot) = entry.parent_slot() {
            if let Some(&pidx) = slot_to_idx.get(&parent_slot) {
                parent_idx[idx] = pidx;
                child_count[pidx as usize] = child_count[pidx as usize].saturating_add(1);
            }
        }
    }
    for (idx, entry) in cached.iter().enumerate() {
        if !entry.in_use && !ctx.is_pinned(entry) && child_count[idx] == 0 {
            leaves.push(Reverse(IdleVictimKey::from_entry(entry, now_ms, ctx, idx)));
        }
    }
    if leaves.is_empty() {
        return Some(Vec::new());
    }
    let mut heap = BinaryHeap::from(leaves);

    let mut rank = vec![NO_IDX; len];
    let mut removed_count = 0usize;
    let mut sole_removed = usize::MAX;
    let mut freed_pages = 0usize;
    while freed_pages < need_pages {
        let Some(Reverse(victim)) = heap.pop() else {
            break;
        };
        let idx = victim.index as usize;
        rank[idx] = removed_count as u32;
        sole_removed = idx;
        removed_count += 1;
        freed_pages = freed_pages.saturating_add(
            cached[idx]
                .lease
                .as_ref()
                .map_or(0, ember_core::PageLease::len),
        );
        let pidx = parent_idx[idx];
        if pidx != NO_IDX {
            let pidx = pidx as usize;
            child_count[pidx] -= 1;
            if child_count[pidx] == 0 && !cached[pidx].in_use && !ctx.is_pinned(&cached[pidx]) {
                let parent = &cached[pidx];
                heap.push(Reverse(IdleVictimKey::from_entry(
                    parent, now_ms, ctx, pidx,
                )));
            }
        }
    }

    if removed_count == 0 {
        return Some(Vec::new());
    }
    if removed_count == 1 {
        return Some(vec![cached
            .remove(sole_removed)
            .expect("selected victim index is in bounds")]);
    }

    // Compact survivors in-place through the existing `VecDeque` ring buffer:
    // each iteration pops before pushing, so `cached` never reallocates or
    // triggers `mmap`/`munmap` churn while preserving exact survivor order.
    let mut slots: Vec<Option<CachedPrefix>> = (0..removed_count).map(|_| None).collect();
    for &r in &rank {
        let entry = cached.pop_front().expect("len entries present");
        if r == NO_IDX {
            cached.push_back(entry);
        } else {
            slots[r as usize] = Some(entry);
        }
    }
    Some(
        slots
            .into_iter()
            .map(|slot| slot.expect("every eviction rank was filled"))
            .collect(),
    )
}

#[inline]
fn entry_own_host_vmm_pages(
    entry: &CachedPrefix,
    vram_boundary: u64,
    total_capacity: u64,
) -> usize {
    entry.lease.as_ref().map_or(0, |lease| {
        lease.host_vmm_pages_in_range(vram_boundary, total_capacity)
    })
}

/// Remove idle leaf victims whose dropped leases free `HostVmm` pages
/// (`vram_boundary <= pid < total_capacity`), preferring leaves that directly
/// own `HostVmm` pages in [`idle_victim_index_with`] coldness order (and only
/// peeling idle children off unblocked `HostVmm` parents when no direct
/// `HostVmm` leaf remains), until at least `need_host_vmm_pages` Host-VMM
/// pages are returned or no eligible leaf remains.
///
/// Pure-VRAM chains, active/shared/rewriting entries, `excluded_slots`, and
/// any ancestor of a blocked entry are never selected.
#[allow(clippy::too_many_arguments)]
pub(crate) fn take_idle_host_vmm_victims_for_pages_with(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    need_host_vmm_pages: usize,
    vram_boundary: u64,
    total_capacity: u64,
    excluded_slots: &[i64],
    now_ms: u64,
    ctx: &super::gdsf::EvictionContext<'_>,
) -> Option<Vec<CachedPrefix>> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    let len = cached.len();
    if need_host_vmm_pages == 0 || len == 0 || vram_boundary >= total_capacity {
        return Some(Vec::new());
    }
    if len >= u32::MAX as usize {
        return None;
    }

    const NO_IDX: u32 = u32::MAX;

    let mut own_host_vmm = vec![0usize; len];
    let mut any_host_vmm = false;
    let mut slot_to_idx: index::SlotMap<u32> =
        index::SlotMap::with_capacity_and_hasher(len, index::SlotBuildHasher::default());
    for (idx, entry) in cached.iter().enumerate() {
        if slot_to_idx.insert(entry.slot, idx as u32).is_some() {
            return None;
        }
        let own = entry_own_host_vmm_pages(entry, vram_boundary, total_capacity);
        own_host_vmm[idx] = own;
        if own > 0 {
            any_host_vmm = true;
        }
    }
    if !any_host_vmm {
        return Some(Vec::new());
    }

    let mut child_count = vec![0u32; len];
    let mut parent_idx = vec![NO_IDX; len];
    let mut blocked = vec![false; len];
    // The unique-slot map already covers every resident, so protecting a
    // chain costs one probe per exclusion, not one chain walk per resident.
    for slot in excluded_slots {
        if let Some(&idx) = slot_to_idx.get(slot) {
            blocked[idx as usize] = true;
        }
    }
    for (idx, entry) in cached.iter().enumerate() {
        if entry.in_use
            || entry.shared_readers > 0
            || entry.row_reuse_inflight
            || ctx.is_pinned(entry)
        {
            blocked[idx] = true;
        }
        if let Some(parent_slot) = entry.parent_slot() {
            if let Some(&pidx) = slot_to_idx.get(&parent_slot) {
                parent_idx[idx] = pidx;
                child_count[pidx as usize] = child_count[pidx as usize].saturating_add(1);
            }
        }
    }
    // Propagate `blocked` upward so ancestors of pinned/excluded nodes cannot
    // be unlocked or targeted by peeling their idle siblings.
    for idx in 0..len {
        if !blocked[idx] {
            continue;
        }
        let mut cur = parent_idx[idx];
        while cur != NO_IDX {
            let p = cur as usize;
            if blocked[p] {
                break;
            }
            blocked[p] = true;
            cur = parent_idx[p];
        }
    }

    // Memoize whether evicting `idx` directly frees `HostVmm` pages or unlocks
    // an unblocked ancestor that owns `HostVmm` pages.
    // 0 = unvisited, 1 = false (or visiting cycle guard), 2 = true.
    let mut unlock_state = vec![0u8; len];
    let mut walk_stack: Vec<usize> = Vec::with_capacity(8);
    for idx in 0..len {
        if unlock_state[idx] != 0 {
            continue;
        }
        walk_stack.clear();
        let mut cur = idx;
        let result = loop {
            if blocked[cur] {
                break 1u8;
            }
            if own_host_vmm[cur] > 0 {
                break 2u8;
            }
            if unlock_state[cur] != 0 {
                break unlock_state[cur];
            }
            // Mark as visiting (1) to guard against synthetic parent cycles.
            unlock_state[cur] = 1;
            walk_stack.push(cur);
            let p = parent_idx[cur];
            if p == NO_IDX {
                break 1u8;
            }
            cur = p as usize;
        };
        for node in walk_stack.drain(..) {
            unlock_state[node] = result;
        }
        if unlock_state[idx] == 0 {
            unlock_state[idx] = result;
        }
    }

    // Order direct `HostVmm` leaves (`own_host_vmm > 0`, key `false`) strictly
    // ahead of indirect pure-VRAM children (`own_host_vmm == 0`, key `true`),
    // preserving exact `IdleVictimKey` coldness priority within each group.
    let mut leaves: Vec<Reverse<(bool, IdleVictimKey)>> = Vec::with_capacity(len);
    for (idx, entry) in cached.iter().enumerate() {
        if child_count[idx] == 0 && unlock_state[idx] == 2 {
            leaves.push(Reverse((
                own_host_vmm[idx] == 0,
                IdleVictimKey::from_entry(entry, now_ms, ctx, idx),
            )));
        }
    }
    if leaves.is_empty() {
        return Some(Vec::new());
    }
    let mut heap = BinaryHeap::from(leaves);

    let mut rank = vec![NO_IDX; len];
    let mut removed_count = 0usize;
    let mut sole_removed = usize::MAX;
    let mut freed_host_vmm = 0usize;
    while freed_host_vmm < need_host_vmm_pages {
        let Some(Reverse((_, victim))) = heap.pop() else {
            break;
        };
        let idx = victim.index as usize;
        rank[idx] = removed_count as u32;
        sole_removed = idx;
        removed_count += 1;
        freed_host_vmm = freed_host_vmm.saturating_add(own_host_vmm[idx]);
        let pidx = parent_idx[idx];
        if pidx != NO_IDX {
            let pidx = pidx as usize;
            child_count[pidx] -= 1;
            if child_count[pidx] == 0 && unlock_state[pidx] == 2 {
                heap.push(Reverse((
                    own_host_vmm[pidx] == 0,
                    IdleVictimKey::from_entry(&cached[pidx], now_ms, ctx, pidx),
                )));
            }
        }
    }

    if removed_count == 0 {
        return Some(Vec::new());
    }
    if removed_count == 1 {
        return Some(vec![cached
            .remove(sole_removed)
            .expect("selected victim index is in bounds")]);
    }

    let mut slots: Vec<Option<CachedPrefix>> = (0..removed_count).map(|_| None).collect();
    for &r in &rank {
        let entry = cached.pop_front().expect("len entries present");
        if r == NO_IDX {
            cached.push_back(entry);
        } else {
            slots[r as usize] = Some(entry);
        }
    }
    Some(
        slots
            .into_iter()
            .map(|slot| slot.expect("every eviction rank was filled"))
            .collect(),
    )
}
