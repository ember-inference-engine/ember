//! Interior-row reclaim and per-branch checkpoint budget enforcement.
//!
//! Extracted from `serve/cache.rs` and scaled for C1024 (`~10,768` overflow
//! slots) and C2048 (`~21,008` overflow slots) using lazily-sized,
//! generation-stamped thread-local scratch (`span <= 32,768`) with SplitMix64
//! `SlotMap` / `SlotSet` fallbacks for wider or sparse slot ranges.

use super::*;
use crate::serve::continuations::ContinuationStore;
use std::cell::RefCell;

/// Dense slot-span cap shared across interior reclaim and branch-budget graphs,
/// pinned to [`super::DENSE_SLOT_LIMIT`] (`32,768`, covering C256, C512, C1024
/// `~10,768` virtual-overflow slots, and C2048 `~21,008` virtual-overflow slots)
/// so reclaim and cache-index thresholds cannot drift.
const DENSE_RECLAIM_LIMIT: usize = super::DENSE_SLOT_LIMIT;
const RECLAIM_RETAIN_SLOTS: usize = 4_096;
const RECLAIM_RETAIN_AUX: usize = 4_096;
const RECLAIM_SHRINK_STREAK: u32 = 64;
const NONE: u32 = u32::MAX;

/// Policy filter for [`reclaim_interior_row_with`].
#[derive(Clone, Copy, Default)]
pub(crate) struct InteriorReclaimOptions {
    /// Restrict victims to never-hit, never-shared/forked linear checkpoints
    /// (`!entry.was_hit() && !entry.is_shared_or_forked()`).
    pub(crate) only_unhit_private: bool,
    /// Permit merging a branch root (direct child of a shared head) when it is
    /// private (`!entry.is_shared_or_forked()`). Callers keep this `false`
    /// while non-root interiors exist, and enable it only before evicting a
    /// returning session's leaf or refusing an allocation.
    pub(crate) allow_private_branch_root: bool,
}

const RECLAIM_FLAG_IS_REPLY: u8 = 0x01;
const RECLAIM_FLAG_HAS_GRANDCHILD: u8 = 0x02;
const RECLAIM_FLAG_FIRST_IS_HEAD: u8 = 0x04;
const RECLAIM_FLAG_FIRST_IS_SHARED_OR_FORKED: u8 = 0x08;

#[derive(Clone, Copy)]
struct DenseReclaimSlot {
    gen_tag: u32,
    seen_tag: u32,
    first_idx: u32,
    child_head: u32,
    child_tail: u32,
    child_count: u8,
    exact_child_count: u8,
    flags: u8,
    _pad: u8,
}

impl DenseReclaimSlot {
    #[inline]
    fn is_reply(self) -> bool {
        (self.flags & RECLAIM_FLAG_IS_REPLY) != 0
    }

    #[inline]
    fn is_shared_head(self) -> bool {
        (self.flags & RECLAIM_FLAG_FIRST_IS_HEAD) != 0
            || ((self.flags & RECLAIM_FLAG_FIRST_IS_SHARED_OR_FORKED) != 0
                && (self.exact_child_count >= 3
                    || (self.exact_child_count >= 2
                        && (self.flags & RECLAIM_FLAG_HAS_GRANDCHILD) != 0)))
    }
}

impl Default for DenseReclaimSlot {
    #[inline]
    fn default() -> Self {
        Self {
            gen_tag: 0,
            seen_tag: 0,
            first_idx: NONE,
            child_head: NONE,
            child_tail: NONE,
            child_count: 0,
            exact_child_count: 0,
            flags: 0,
            _pad: 0,
        }
    }
}

struct ReclaimScratch {
    gen: u32,
    small_streak: u32,
    child_next_small_streak: u32,
    slots: Vec<DenseReclaimSlot>,
    child_next: Vec<u32>,
    members: Vec<usize>,
    pending: Vec<i64>,
}

impl ReclaimScratch {
    const fn new() -> Self {
        Self {
            gen: 0,
            small_streak: 0,
            child_next_small_streak: 0,
            slots: Vec::new(),
            child_next: Vec::new(),
            members: Vec::new(),
            pending: Vec::new(),
        }
    }

    fn begin(&mut self, span: usize, entry_count: usize) -> u32 {
        if span <= RECLAIM_RETAIN_SLOTS && self.slots.len() > RECLAIM_RETAIN_SLOTS {
            self.small_streak = self.small_streak.saturating_add(1);
            if self.small_streak >= RECLAIM_SHRINK_STREAK {
                self.slots.truncate(RECLAIM_RETAIN_SLOTS);
                self.slots.shrink_to_fit();
                self.small_streak = 0;
            }
        } else {
            self.small_streak = 0;
        }
        if entry_count <= RECLAIM_RETAIN_AUX
            && (self.child_next.len() > RECLAIM_RETAIN_AUX
                || self.child_next.capacity() > RECLAIM_RETAIN_AUX)
        {
            self.child_next_small_streak = self.child_next_small_streak.saturating_add(1);
            if self.child_next_small_streak >= RECLAIM_SHRINK_STREAK {
                self.child_next.truncate(RECLAIM_RETAIN_AUX);
                self.child_next.shrink_to(RECLAIM_RETAIN_AUX);
                self.child_next_small_streak = 0;
            }
        } else {
            self.child_next_small_streak = 0;
        }
        if self.slots.len() < span {
            let new_len = span.next_power_of_two().min(DENSE_RECLAIM_LIMIT);
            self.slots.resize(new_len, DenseReclaimSlot::default());
        }
        if self.child_next.len() < entry_count {
            self.child_next.resize(entry_count, NONE);
        }
        let next = self.gen.wrapping_add(1);
        if next == 0 {
            for slot in &mut self.slots {
                slot.gen_tag = 0;
                slot.seen_tag = 0;
            }
            self.gen = 1;
        } else {
            self.gen = next;
        }
        self.gen
    }

    #[inline]
    fn trim_aux(&mut self) {
        self.members.clear();
        if self.members.capacity() > RECLAIM_RETAIN_AUX {
            self.members.shrink_to(RECLAIM_RETAIN_AUX);
        }
        self.pending.clear();
        if self.pending.capacity() > RECLAIM_RETAIN_AUX {
            self.pending.shrink_to(RECLAIM_RETAIN_AUX);
        }
    }

    fn begin_direct(&mut self, entry_count: usize) -> u32 {
        if entry_count <= RECLAIM_RETAIN_AUX
            && (self.child_next.len() > RECLAIM_RETAIN_AUX
                || self.child_next.capacity() > RECLAIM_RETAIN_AUX)
        {
            self.child_next_small_streak = self.child_next_small_streak.saturating_add(1);
            if self.child_next_small_streak >= RECLAIM_SHRINK_STREAK {
                self.child_next.truncate(RECLAIM_RETAIN_AUX);
                self.child_next.shrink_to(RECLAIM_RETAIN_AUX);
                self.child_next_small_streak = 0;
            }
        } else {
            self.child_next_small_streak = 0;
        }
        if self.child_next.len() < entry_count {
            self.child_next.resize(entry_count, NONE);
        }
        let next = self.gen.wrapping_add(1);
        if next == 0 {
            for slot in &mut self.slots {
                slot.gen_tag = 0;
                slot.seen_tag = 0;
            }
            self.gen = 1;
        } else {
            self.gen = next;
        }
        self.gen
    }

    #[inline]
    fn finish_direct_slots_shrink(&mut self, peak_span: usize) {
        if peak_span <= RECLAIM_RETAIN_SLOTS && self.slots.len() > RECLAIM_RETAIN_SLOTS {
            self.small_streak = self.small_streak.saturating_add(1);
            if self.small_streak >= RECLAIM_SHRINK_STREAK {
                self.slots.truncate(RECLAIM_RETAIN_SLOTS);
                self.slots.shrink_to_fit();
                self.small_streak = 0;
            }
        } else {
            self.small_streak = 0;
        }
    }

    #[cold]
    #[inline(never)]
    fn grow_slots(&mut self, off: usize) {
        let new_len = (off + 1)
            .next_power_of_two()
            .clamp(256, DENSE_RECLAIM_LIMIT);
        self.slots.resize(new_len, DenseReclaimSlot::default());
    }

    #[inline]
    fn touch_direct(&mut self, off: usize, gen: u32) -> &mut DenseReclaimSlot {
        if off >= self.slots.len() {
            self.grow_slots(off);
        }
        self.touch(off, gen)
    }

    #[inline]
    fn touch(&mut self, off: usize, gen: u32) -> &mut DenseReclaimSlot {
        let cell = &mut self.slots[off];
        if cell.gen_tag != gen {
            *cell = DenseReclaimSlot {
                gen_tag: gen,
                ..DenseReclaimSlot::default()
            };
        }
        cell
    }
}

thread_local! {
    static RECLAIM_SCRATCH: RefCell<ReclaimScratch> = const { RefCell::new(ReclaimScratch::new()) };
}

/// Release the calling thread's lazily grown [`ReclaimScratch`] buffers back to
/// the allocator so long-lived thread pools can reclaim peak C2048 scratch
/// memory after transient walks without affecting subsequent calls.
#[allow(dead_code)]
pub(crate) fn reset_reclaim_scratch() {
    let _ = RECLAIM_SCRATCH.try_with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            *scratch = ReclaimScratch::new();
        }
    });
}

fn with_reclaim_scratch<R>(f: impl FnOnce(&mut ReclaimScratch) -> R) -> Option<R> {
    RECLAIM_SCRATCH
        .try_with(|cell| {
            cell.try_borrow_mut().ok().map(|mut scratch| {
                let out = f(&mut scratch);
                scratch.trim_aux();
                out
            })
        })
        .ok()
        .flatten()
}

/// Single source of truth for the non-root shared-head boundary threshold used
/// across both interior reclaim and branch-budget walks:
/// a root (`parent_slot().is_none()`) is always a boundary, and a non-root
/// shared/forked node is a boundary iff it has `>= 3` exact children or
/// `>= 2` exact children with at least one grandchild.
#[inline]
fn dense_entry_is_shared_head_with_counts(
    entry: &CachedPrefix,
    exact_child_count: u8,
    has_grandchild: bool,
) -> bool {
    entry.parent_slot().is_none()
        || (entry.is_shared_or_forked()
            && (exact_child_count >= 3 || (exact_child_count >= 2 && has_grandchild)))
}

/// Shared-head boundary check over the dense `ReclaimScratch` adjacency lists
/// used by both branch-root ascent and branch-member collection in
/// `select_branch_budget_dense`.
#[inline]
fn dense_slot_is_shared_head_from_lists(
    cached: &std::collections::VecDeque<CachedPrefix>,
    table: &[DenseReclaimSlot],
    child_next: &[u32],
    min_slot: i64,
    max_slot: i64,
    gen: u32,
    slot: i64,
) -> bool {
    if slot < min_slot || slot > max_slot {
        return true;
    }
    let meta = table[(slot - min_slot) as usize];
    if meta.gen_tag != gen || meta.first_idx == NONE {
        return true;
    }
    let entry = &cached[meta.first_idx as usize];
    if entry.parent_slot().is_none() {
        return true;
    }
    if !entry.is_shared_or_forked() || meta.child_count < 2 {
        return false;
    }
    let mut exact_kids = 0u8;
    let mut has_grandchild = false;
    let mut cur = meta.child_head;
    while cur != NONE {
        let child = &cached[cur as usize];
        if !child.is_reply() {
            if exact_kids < 3 {
                exact_kids += 1;
            }
            if !has_grandchild {
                let cmeta = table[(child.slot - min_slot) as usize];
                if cmeta.gen_tag == gen && cmeta.child_count > 0 {
                    has_grandchild = true;
                }
            }
        }
        cur = child_next[cur as usize];
    }
    dense_entry_is_shared_head_with_counts(entry, exact_kids, has_grandchild)
}

#[inline]
fn dense_slot_bounds(
    cached: &std::collections::VecDeque<CachedPrefix>,
) -> Option<(i64, i64, usize)> {
    let mut min_slot = i64::MAX;
    let mut max_slot = i64::MIN;
    for entry in cached.iter() {
        min_slot = min_slot.min(entry.slot);
        max_slot = max_slot.max(entry.slot);
    }
    let span = max_slot
        .checked_sub(min_slot)
        .and_then(|d| d.checked_add(1))
        .and_then(|s| usize::try_from(s).ok())
        .filter(|&s| s <= DENSE_RECLAIM_LIMIT && cached.len() < u32::MAX as usize)?;
    Some((min_slot, max_slot, span))
}

/// Reclaim one row of a full snapshot ring without losing any session's
/// longest prefix: merge the least recently used mergeable interior checkpoint
/// (a turn boundary that is not a leaf, a head or a branch root) into its only
/// child. The merge frees the interior's snapshot row while every leaf keeps
/// its own row and every page. The ordering is the cache's logical recency
/// (`last_used`, then `seq`), the same key the leaf fallback uses; a wall-clock
/// active window would need the clock this allocator does not hold.
///
/// The branch root is the first checkpoint after a shared head; a ladder's
/// warm pass replays the session's first turns, so it is protected even though
/// merging it would also be safe for the pages. An interior with two children
/// is a fork and stays. Returns whether a row was released.
pub(crate) fn reclaim_interior_row(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    slot_lo: i64,
    slot_hi: i64,
    reserved: &std::collections::BTreeSet<i64>,
    usable: &mut impl FnMut(i64) -> bool,
    released: &mut Vec<CachedPrefix>,
) -> bool {
    reclaim_interior_row_with(
        cached,
        slot_lo,
        slot_hi,
        reserved,
        usable,
        InteriorReclaimOptions::default(),
        released,
    )
    .is_some()
}

fn reclaim_interior_dense(
    cached: &std::collections::VecDeque<CachedPrefix>,
    min_slot: i64,
    max_slot: i64,
    span: usize,
    slot_lo: i64,
    slot_hi: i64,
    reserved: &std::collections::BTreeSet<i64>,
    usable: &mut impl FnMut(i64) -> bool,
    options: InteriorReclaimOptions,
    scratch: &mut ReclaimScratch,
) -> Option<(u64, u64, usize, usize, i64)> {
    let gen = scratch.begin(span, 0);
    scratch.pending.clear();
    let (s0, s1) = cached.as_slices();
    for (index, entry) in s0.iter().chain(s1.iter()).enumerate() {
        let slot_off = (entry.slot - min_slot) as usize;
        let is_reply = entry.is_reply();
        let parent_opt = entry.parent_slot();
        let meta = scratch.touch(slot_off, gen);
        if is_reply {
            meta.flags |= RECLAIM_FLAG_IS_REPLY;
        }
        let track_shared = if meta.first_idx == NONE {
            meta.first_idx = index as u32;
            if parent_opt.is_none() {
                meta.flags |= RECLAIM_FLAG_FIRST_IS_HEAD;
                false
            } else if entry.is_shared_or_forked() {
                meta.flags |= RECLAIM_FLAG_FIRST_IS_SHARED_OR_FORKED;
                true
            } else {
                false
            }
        } else {
            false
        };
        if track_shared {
            scratch.pending.push(entry.slot);
        }
        if let Some(parent) = parent_opt {
            if parent >= min_slot && parent <= max_slot {
                let pmeta = scratch.touch((parent - min_slot) as usize, gen);
                if pmeta.child_count == 0 {
                    pmeta.child_head = index as u32;
                    pmeta.child_count = 1;
                } else {
                    pmeta.child_count = 2;
                }
                if !is_reply && pmeta.exact_child_count < 3 {
                    pmeta.exact_child_count += 1;
                }
            }
        }
    }
    let need_grandchild = scratch.pending.iter().any(|&s| {
        let cell = scratch.slots[(s - min_slot) as usize];
        cell.gen_tag == gen && cell.exact_child_count == 2
    });
    if need_grandchild {
        for entry in s0.iter().chain(s1.iter()) {
            if !entry.is_reply() {
                let slot_cell = scratch.slots[(entry.slot - min_slot) as usize];
                if slot_cell.gen_tag == gen && slot_cell.child_count > 0 {
                    if let Some(parent) = entry.parent_slot() {
                        if parent >= min_slot && parent <= max_slot {
                            scratch.touch((parent - min_slot) as usize, gen).flags |=
                                RECLAIM_FLAG_HAS_GRANDCHILD;
                        }
                    }
                }
            }
        }
    }
    select_reclaim_interior_from_table(
        cached,
        min_slot,
        max_slot,
        slot_lo,
        slot_hi,
        reserved,
        usable,
        options,
        gen,
        &scratch.slots,
    )
}

/// Single-pass direct `0..DENSE_RECLAIM_LIMIT` interior reclaim avoiding the
/// separate `dense_slot_bounds` O(N) pass for standard C64–C2048 slot ranges.
/// Returns `None` if any entry slot falls outside `0..DENSE_RECLAIM_LIMIT` so
/// the caller falls back to shifted-base dense or sparse reclaim.
#[allow(clippy::too_many_arguments)]
fn reclaim_interior_direct(
    cached: &std::collections::VecDeque<CachedPrefix>,
    slot_lo: i64,
    slot_hi: i64,
    reserved: &std::collections::BTreeSet<i64>,
    usable: &mut impl FnMut(i64) -> bool,
    options: InteriorReclaimOptions,
    scratch: &mut ReclaimScratch,
) -> Option<Option<(u64, u64, usize, usize, i64)>> {
    if cached.len() >= u32::MAX as usize {
        return None;
    }
    let gen = scratch.begin_direct(0);
    scratch.pending.clear();
    let mut peak_slot = 0usize;
    let (s0, s1) = cached.as_slices();
    for (index, entry) in s0.iter().chain(s1.iter()).enumerate() {
        let Ok(slot_idx) = usize::try_from(entry.slot) else {
            return None;
        };
        if slot_idx >= DENSE_RECLAIM_LIMIT {
            return None;
        }
        if slot_idx >= peak_slot {
            peak_slot = slot_idx + 1;
        }
        let is_reply = entry.is_reply();
        let parent_opt = entry.parent_slot();
        let meta = scratch.touch_direct(slot_idx, gen);
        if is_reply {
            meta.flags |= RECLAIM_FLAG_IS_REPLY;
        }
        let track_shared = if meta.first_idx == NONE {
            meta.first_idx = index as u32;
            if parent_opt.is_none() {
                meta.flags |= RECLAIM_FLAG_FIRST_IS_HEAD;
                false
            } else if entry.is_shared_or_forked() {
                meta.flags |= RECLAIM_FLAG_FIRST_IS_SHARED_OR_FORKED;
                true
            } else {
                false
            }
        } else {
            false
        };
        if track_shared {
            scratch.pending.push(entry.slot);
        }
        if let Some(parent) = parent_opt {
            if let Ok(p_idx) = usize::try_from(parent) {
                if p_idx < DENSE_RECLAIM_LIMIT {
                    if p_idx >= peak_slot {
                        peak_slot = p_idx + 1;
                    }
                    let pmeta = scratch.touch_direct(p_idx, gen);
                    if pmeta.child_count == 0 {
                        pmeta.child_head = index as u32;
                        pmeta.child_count = 1;
                    } else {
                        pmeta.child_count = 2;
                    }
                    if !is_reply && pmeta.exact_child_count < 3 {
                        pmeta.exact_child_count += 1;
                    }
                }
            }
        }
    }
    let need_grandchild = scratch.pending.iter().any(|&s| {
        let cell = scratch.slots[s as usize];
        cell.gen_tag == gen && cell.exact_child_count == 2
    });
    if need_grandchild {
        for entry in s0.iter().chain(s1.iter()) {
            if !entry.is_reply() {
                let slot_cell = scratch.slots[entry.slot as usize];
                if slot_cell.gen_tag == gen && slot_cell.child_count > 0 {
                    if let Some(parent) = entry.parent_slot() {
                        if let Ok(p_idx) = usize::try_from(parent) {
                            if p_idx < DENSE_RECLAIM_LIMIT {
                                if p_idx >= peak_slot {
                                    peak_slot = p_idx + 1;
                                }
                                scratch.touch_direct(p_idx, gen).flags |=
                                    RECLAIM_FLAG_HAS_GRANDCHILD;
                            }
                        }
                    }
                }
            }
        }
    }
    let max_slot = (scratch.slots.len() as i64).saturating_sub(1);
    let best = select_reclaim_interior_from_table(
        cached,
        0,
        max_slot,
        slot_lo,
        slot_hi,
        reserved,
        usable,
        options,
        gen,
        &scratch.slots,
    );
    scratch.finish_direct_slots_shrink(peak_slot);
    Some(best)
}

#[allow(clippy::too_many_arguments)]
fn select_reclaim_interior_from_table(
    cached: &std::collections::VecDeque<CachedPrefix>,
    min_slot: i64,
    max_slot: i64,
    slot_lo: i64,
    slot_hi: i64,
    reserved: &std::collections::BTreeSet<i64>,
    usable: &mut impl FnMut(i64) -> bool,
    options: InteriorReclaimOptions,
    gen: u32,
    table: &[DenseReclaimSlot],
) -> Option<(u64, u64, usize, usize, i64)> {
    let mut best: Option<(u64, u64, usize, usize, i64)> = None;
    let has_reserved = !reserved.is_empty();
    let (s0, s1) = cached.as_slices();
    for (index, entry) in s0.iter().chain(s1.iter()).enumerate() {
        let slot = entry.slot;
        if slot < slot_lo || slot > slot_hi {
            continue;
        }
        let meta = table[(slot - min_slot) as usize];
        if meta.gen_tag != gen || meta.child_count != 1 {
            continue;
        }
        if best.is_some_and(|(used, seq, _, _, _)| (entry.last_used, entry.seq) >= (used, seq)) {
            continue;
        }
        if entry.in_use
            || entry.shared_readers > 0
            || entry.is_head()
            || entry.is_reply()
            || entry.lease.is_none()
            || entry.poisoned
            || entry.row_reuse_inflight
        {
            continue;
        }
        if options.only_unhit_private && (entry.was_hit() || entry.is_shared_or_forked()) {
            continue;
        }
        let parent_opt = if meta.first_idx == index as u32 {
            entry.parent_slot()
        } else {
            cached[meta.first_idx as usize].parent_slot()
        };
        let is_branch_root = parent_opt.is_some_and(|parent| {
            if parent < min_slot || parent > max_slot {
                true
            } else {
                let pmeta = table[(parent - min_slot) as usize];
                pmeta.gen_tag != gen || pmeta.first_idx == NONE || pmeta.is_shared_head()
            }
        });
        if is_branch_root && (!options.allow_private_branch_root || entry.is_shared_or_forked()) {
            continue;
        }
        let child_index = meta.child_head as usize;
        if child_index == index {
            continue;
        }
        let child = &cached[child_index];
        let child_slot = child.slot;
        let child_cell = table[(child_slot - min_slot) as usize];
        if child_slot == slot
            || child.lease.is_none()
            || child.poisoned
            || (child_cell.gen_tag == gen && child_cell.is_reply())
        {
            continue;
        }
        if (has_reserved && reserved.contains(&slot)) || !usable(slot) {
            continue;
        }
        best = Some((entry.last_used, entry.seq, index, child_index, slot));
    }
    best
}

struct SparseReclaimMeta {
    parent: Option<i64>,
    reply: bool,
    // Only shared non-heads need a child walk. Cache its result for every
    // sibling considered later in the same immutable selection pass.
    shared_head: Option<bool>,
}

#[cfg(test)]
thread_local! {
    static SPARSE_FORK_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn sparse_fork_boundary(
    cached: &std::collections::VecDeque<CachedPrefix>,
    children: &index::SlotMap<ChildIndices>,
    slot: i64,
) -> bool {
    let Some(kids) = children.get(&slot) else {
        return false;
    };
    if !kids.has_multiple() {
        return false;
    }
    let mut exact_kids = 0usize;
    let mut has_grandchild = false;
    kids.for_each(|child_idx| {
        #[cfg(test)]
        SPARSE_FORK_VISITS.with(|count| count.set(count.get() + 1));
        let child = &cached[child_idx];
        if !child.is_reply() {
            exact_kids += 1;
            has_grandchild = has_grandchild || children.contains_key(&child.slot);
        }
    });
    exact_kids >= 3 || (exact_kids >= 2 && has_grandchild)
}

fn reclaim_interior_sparse(
    cached: &std::collections::VecDeque<CachedPrefix>,
    slot_lo: i64,
    slot_hi: i64,
    reserved: &std::collections::BTreeSet<i64>,
    usable: &mut impl FnMut(i64) -> bool,
    options: InteriorReclaimOptions,
) -> Option<(u64, u64, usize, usize, i64)> {
    let mut slot_meta: index::SlotMap<SparseReclaimMeta> =
        index::SlotMap::with_capacity_and_hasher(cached.len(), index::SlotBuildHasher::default());
    let mut children: index::SlotMap<ChildIndices> =
        index::SlotMap::with_capacity_and_hasher(cached.len(), index::SlotBuildHasher::default());
    for (index, entry) in cached.iter().enumerate() {
        let is_reply = entry.is_reply();
        let parent = entry.parent_slot();
        slot_meta
            .entry(entry.slot)
            .and_modify(|meta| meta.reply |= is_reply)
            .or_insert_with(|| SparseReclaimMeta {
                parent,
                reply: is_reply,
                shared_head: if parent.is_none() {
                    Some(true)
                } else if entry.is_shared_or_forked() {
                    None
                } else {
                    Some(false)
                },
            });
        if let Some(parent) = parent {
            children
                .entry(parent)
                .and_modify(|kids| kids.push(index))
                .or_insert(ChildIndices::One(index));
        }
    }
    let mut best: Option<(u64, u64, usize, usize, i64)> = None;
    for (index, entry) in cached.iter().enumerate() {
        if entry.in_use
            || entry.shared_readers > 0
            || entry.is_head()
            || entry.is_reply()
            || entry.lease.is_none()
            || entry.poisoned
            || entry.row_reuse_inflight
            || entry.slot < slot_lo
            || entry.slot > slot_hi
        {
            continue;
        }
        if options.only_unhit_private && (entry.was_hit() || entry.is_shared_or_forked()) {
            continue;
        }
        if best.is_some_and(|(used, seq, _, _, _)| (entry.last_used, entry.seq) >= (used, seq)) {
            continue;
        }
        let Some(child_index) = children.get(&entry.slot).and_then(ChildIndices::single) else {
            continue;
        };
        let child = &cached[child_index];
        let child_slot = child.slot;
        if child_index == index
            || child_slot == entry.slot
            || child.lease.is_none()
            || child.poisoned
        {
            continue;
        }
        if slot_meta[&child_slot].reply {
            continue;
        }
        let parent = slot_meta[&entry.slot].parent;
        let is_branch_root = parent.is_some_and(|slot| {
            slot_meta.get_mut(&slot).is_none_or(|meta| {
                *meta
                    .shared_head
                    .get_or_insert_with(|| sparse_fork_boundary(cached, &children, slot))
            })
        });
        if is_branch_root && (!options.allow_private_branch_root || entry.is_shared_or_forked()) {
            continue;
        }
        if reserved.contains(&entry.slot) || !usable(entry.slot) {
            continue;
        }
        best = Some((entry.last_used, entry.seq, index, child_index, entry.slot));
    }
    best
}

/// Generalized [`reclaim_interior_row`] across any contiguous slot range
/// (package hot ring or virtual overflow tier), returning the merged interior's
/// slot when a merge succeeded.
///
/// Uses generation-stamped thread-local scratch (`span <= 32,768`, covering
/// normal, C512, C1024, and C2048 virtual-overflow rings with zero hashing and
/// zero per-call heap allocations) and falls back to SplitMix64 `SlotMap` for
/// wider or sparse slot spaces.
pub(crate) fn reclaim_interior_row_with(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    slot_lo: i64,
    slot_hi: i64,
    reserved: &std::collections::BTreeSet<i64>,
    usable: &mut impl FnMut(i64) -> bool,
    options: InteriorReclaimOptions,
    released: &mut Vec<CachedPrefix>,
) -> Option<i64> {
    if slot_lo > slot_hi || cached.len() < 2 {
        return None;
    }
    let best = if let Some(Some(res)) = with_reclaim_scratch(|scratch| {
        reclaim_interior_direct(cached, slot_lo, slot_hi, reserved, usable, options, scratch)
    }) {
        res
    } else if let Some((min_slot, max_slot, span)) = dense_slot_bounds(cached) {
        if let Some(res) = with_reclaim_scratch(|scratch| {
            reclaim_interior_dense(
                cached, min_slot, max_slot, span, slot_lo, slot_hi, reserved, usable, options,
                scratch,
            )
        }) {
            res
        } else {
            reclaim_interior_sparse(cached, slot_lo, slot_hi, reserved, usable, options)
        }
    } else {
        reclaim_interior_sparse(cached, slot_lo, slot_hi, reserved, usable, options)
    };
    let (_, _, index, child_index, freed) = best?;
    merge_interior_indices(cached, index, child_index, released).then_some(freed)
}

/// A short private branch needs no victim graph. Walk the leaf's parent path
/// (first row wins, as in `slot_parents`), then prove it is the whole branch:
/// no entry outside that path is a child of a path member. The shared head's
/// other children do not count. A fork or a longer walk uses the usual graph.
pub(crate) fn branch_fits_budget(
    cached: &std::collections::VecDeque<CachedPrefix>,
    slot: i64,
    limit: usize,
) -> bool {
    if cached.len() <= limit {
        return true;
    }
    let cap = limit.min(CHECKPOINTS_PER_CONVERSATION + 2);
    matches!(
        index::try_linear_branch(cached, slot, cap),
        index::LinearBranch::HeadOrAbsent | index::LinearBranch::Linear { .. }
    )
}

/// Retire the oldest mergeable interior checkpoint along an already-certified
/// unforked linear branch `indices[0..len]` (`indices[0]` = newest leaf `slot`,
/// `indices[len - 1]` = branch root, both protected; every interior
/// `indices[k]` has `indices[k - 1]` as its unique resident child).
pub(super) fn retire_linear_branch_interior(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    indices: &[usize],
    now_ms: u64,
    continuations: Option<&ContinuationStore>,
    released: &mut Vec<CachedPrefix>,
    hook: &mut ServingPrefixHook,
) {
    let blocked = eviction_anchor_slots(cached, continuations, now_ms);
    let mut best_interior: Option<(bool, u64, u64, usize, usize)> = None;
    for k in 1..indices.len().saturating_sub(1) {
        let index = indices[k];
        let child_idx = indices[k - 1];
        let entry = &cached[index];
        if entry.in_use
            || entry.is_head()
            || entry.lease.is_none()
            || cached[child_idx].is_reply()
            || blocked.contains(&entry.slot)
        {
            continue;
        }
        let key = (
            cache_entry_active(entry, now_ms),
            entry.last_used,
            entry.seq,
            index,
        );
        if best_interior.is_none_or(|cur| key < (cur.0, cur.1, cur.2, cur.3)) {
            best_interior = Some((key.0, key.1, key.2, key.3, child_idx));
        }
    }
    if let Some((_, _, _, index, child_idx)) = best_interior {
        if merge_interior_indices(cached, index, child_idx, released) {
            if released.last().is_some_and(CachedPrefix::is_reply) {
                hook.reply_evicted("budget");
            }
            hook.evicted();
        }
    }
}

enum BranchRetirement {
    WithinBudget,
    Remove(usize),
    Merge(usize, usize),
    NoneEligible,
}

/// Single-pass direct `0..DENSE_RECLAIM_LIMIT` branch budget selection
/// avoiding the separate `dense_slot_bounds` O(N) pass for standard C64–C2048
/// slot ranges.
fn select_branch_budget_direct(
    cached: &std::collections::VecDeque<CachedPrefix>,
    slot: i64,
    limit: usize,
    now_ms: u64,
    continuations: Option<&ContinuationStore>,
    scratch: &mut ReclaimScratch,
) -> Option<(BranchRetirement, usize)> {
    if cached.len() >= u32::MAX as usize {
        return None;
    }
    let gen = scratch.begin_direct(cached.len());
    let mut peak_slot = 0usize;
    let (s0, s1) = cached.as_slices();
    for (index, entry) in s0.iter().chain(s1.iter()).enumerate() {
        let Ok(off) = usize::try_from(entry.slot) else {
            return None;
        };
        if off >= DENSE_RECLAIM_LIMIT {
            return None;
        }
        if off >= peak_slot {
            peak_slot = off + 1;
        }
        let meta = scratch.touch_direct(off, gen);
        if meta.first_idx == NONE {
            meta.first_idx = index as u32;
        }
        if entry.is_reply() {
            meta.flags |= RECLAIM_FLAG_IS_REPLY;
        }
        scratch.child_next[index] = NONE;
        if let Some(parent) = entry.parent_slot() {
            if let Ok(poff) = usize::try_from(parent) {
                if poff < DENSE_RECLAIM_LIMIT {
                    if poff >= peak_slot {
                        peak_slot = poff + 1;
                    }
                    let pmeta = scratch.touch_direct(poff, gen);
                    let idx_u32 = index as u32;
                    if pmeta.child_head == NONE {
                        pmeta.child_head = idx_u32;
                        pmeta.child_tail = idx_u32;
                        pmeta.child_count = 1;
                    } else {
                        let prev_tail = pmeta.child_tail as usize;
                        pmeta.child_tail = idx_u32;
                        pmeta.child_count = 2;
                        scratch.child_next[prev_tail] = idx_u32;
                    }
                }
            }
        }
    }
    let max_slot = (scratch.slots.len() as i64).saturating_sub(1);
    let out = select_branch_budget_from_table(
        cached,
        slot,
        limit,
        now_ms,
        continuations,
        0,
        max_slot,
        gen,
        scratch,
    );
    scratch.finish_direct_slots_shrink(peak_slot);
    Some(out)
}

fn select_branch_budget_dense(
    cached: &std::collections::VecDeque<CachedPrefix>,
    slot: i64,
    limit: usize,
    now_ms: u64,
    continuations: Option<&ContinuationStore>,
    min_slot: i64,
    max_slot: i64,
    span: usize,
    scratch: &mut ReclaimScratch,
) -> (BranchRetirement, usize) {
    let gen = scratch.begin(span, cached.len());
    let (s0, s1) = cached.as_slices();
    for (index, entry) in s0.iter().chain(s1.iter()).enumerate() {
        let off = (entry.slot - min_slot) as usize;
        let meta = scratch.touch(off, gen);
        if meta.first_idx == NONE {
            meta.first_idx = index as u32;
        }
        if entry.is_reply() {
            meta.flags |= RECLAIM_FLAG_IS_REPLY;
        }
        scratch.child_next[index] = NONE;
        if let Some(parent) = entry.parent_slot() {
            if parent >= min_slot && parent <= max_slot {
                let poff = (parent - min_slot) as usize;
                let pmeta = scratch.touch(poff, gen);
                let idx_u32 = index as u32;
                if pmeta.child_head == NONE {
                    pmeta.child_head = idx_u32;
                    pmeta.child_tail = idx_u32;
                    pmeta.child_count = 1;
                } else {
                    let prev_tail = pmeta.child_tail as usize;
                    pmeta.child_tail = idx_u32;
                    pmeta.child_count = 2;
                    scratch.child_next[prev_tail] = idx_u32;
                }
            }
        }
    }
    select_branch_budget_from_table(
        cached,
        slot,
        limit,
        now_ms,
        continuations,
        min_slot,
        max_slot,
        gen,
        scratch,
    )
}

#[allow(clippy::too_many_arguments)]
fn select_branch_budget_from_table(
    cached: &std::collections::VecDeque<CachedPrefix>,
    slot: i64,
    limit: usize,
    now_ms: u64,
    continuations: Option<&ContinuationStore>,
    min_slot: i64,
    max_slot: i64,
    gen: u32,
    scratch: &mut ReclaimScratch,
) -> (BranchRetirement, usize) {
    let table = &scratch.slots;
    let child_next = &scratch.child_next;
    let is_shared_head = |s: i64| -> bool {
        dense_slot_is_shared_head_from_lists(cached, table, child_next, min_slot, max_slot, gen, s)
    };

    let mut current = slot;
    let mut branch: Option<i64> = None;
    for _ in 0..cached.len().saturating_add(1) {
        if current < min_slot || current > max_slot {
            break;
        }
        let meta = table[(current - min_slot) as usize];
        if meta.gen_tag != gen || meta.first_idx == NONE {
            break;
        }
        if is_shared_head(current) {
            break;
        }
        let Some(parent) = cached[meta.first_idx as usize].parent_slot() else {
            break;
        };
        if is_shared_head(parent) {
            branch = Some(current);
            break;
        }
        current = parent;
    }
    let Some(branch) = branch else {
        return (BranchRetirement::WithinBudget, 0);
    };
    let branch_off = (branch - min_slot) as usize;
    let branch_meta = table[branch_off];
    if branch_meta.gen_tag != gen || branch_meta.first_idx == NONE {
        return (BranchRetirement::WithinBudget, 0);
    }
    let branch_idx = branch_meta.first_idx as usize;

    // Collect this branch's subtree indices in O(branch_size) and sort into
    // deque order so tie-breaking matches `chain_branch_members`.
    scratch.members.clear();
    scratch.pending.clear();
    scratch.slots[branch_off].seen_tag = gen;
    scratch.members.push(branch_idx);
    scratch.pending.push(branch);
    while let Some(member_slot) = scratch.pending.pop() {
        let mmeta = scratch.slots[(member_slot - min_slot) as usize];
        if mmeta.gen_tag != gen {
            continue;
        }
        let mut cur = mmeta.child_head;
        while cur != NONE {
            let child_idx = cur as usize;
            let child_slot = cached[child_idx].slot;
            let child_off = (child_slot - min_slot) as usize;
            if scratch.slots[child_off].seen_tag != gen {
                let shared_head = dense_slot_is_shared_head_from_lists(
                    cached,
                    &scratch.slots,
                    &scratch.child_next,
                    min_slot,
                    max_slot,
                    gen,
                    child_slot,
                );
                if !shared_head {
                    scratch.slots[child_off].seen_tag = gen;
                    scratch.members.push(child_idx);
                    scratch.pending.push(child_slot);
                }
            }
            cur = scratch.child_next[child_idx];
        }
    }

    let member_count = scratch.members.len();
    if member_count <= limit {
        return (BranchRetirement::WithinBudget, member_count);
    }
    exclude_anchor_victims(cached, &mut scratch.members, continuations, now_ms);
    scratch.members.sort_unstable();
    let protect = [branch, slot];

    // 1. Reply leaf first.
    let reply_victim = scratch
        .members
        .iter()
        .copied()
        .filter(|&index| {
            let entry = &cached[index];
            let emeta = scratch.slots[(entry.slot - min_slot) as usize];
            let has_children = emeta.gen_tag == gen && emeta.child_count > 0;
            entry.is_reply() && !entry.in_use && !protect.contains(&entry.slot) && !has_children
        })
        .min_by_key(|&index| {
            (
                cached[index].last_used,
                cached[index].seq,
                cached[index].slot,
            )
        });
    if let Some(index) = reply_victim {
        return (BranchRetirement::Remove(index), member_count);
    }

    // 2. Oldest mergeable interior checkpoint.
    let mut best_interior: Option<(bool, u64, u64, usize, usize)> = None;
    for &index in &scratch.members {
        let entry = &cached[index];
        if entry.in_use || entry.is_head() || entry.lease.is_none() || protect.contains(&entry.slot)
        {
            continue;
        }
        let emeta = scratch.slots[(entry.slot - min_slot) as usize];
        if emeta.gen_tag != gen || emeta.child_count != 1 {
            continue;
        }
        let child_idx = emeta.child_head as usize;
        let child_meta = scratch.slots[(cached[child_idx].slot - min_slot) as usize];
        if child_meta.gen_tag == gen && child_meta.is_reply() {
            continue;
        }
        let key = (
            cache_entry_active(entry, now_ms),
            entry.last_used,
            entry.seq,
        );
        if best_interior.is_none_or(|cur| key < (cur.0, cur.1, cur.2)) {
            best_interior = Some((key.0, key.1, key.2, index, child_idx));
        }
    }
    if let Some((_, _, _, index, child_idx)) = best_interior {
        return (BranchRetirement::Merge(index, child_idx), member_count);
    }

    // 3. Oldest unpinned, unprotected leaf.
    let leaf_victim = scratch
        .members
        .iter()
        .copied()
        .filter(|&index| {
            let entry = &cached[index];
            let emeta = scratch.slots[(entry.slot - min_slot) as usize];
            let has_children = emeta.gen_tag == gen && emeta.child_count > 0;
            !entry.in_use && !entry.is_head() && !protect.contains(&entry.slot) && !has_children
        })
        .min_by_key(|&index| {
            (
                cache_entry_active(&cached[index], now_ms),
                cached[index].last_used,
                cached[index].seq,
                cached[index].slot,
            )
        });
    match leaf_victim {
        Some(index) => (BranchRetirement::Remove(index), member_count),
        None => (BranchRetirement::NoneEligible, member_count),
    }
}

// Count all members toward the budget, then filter only the victim list.
// Child counts and fork boundaries must still include protected rows.
fn exclude_anchor_victims(
    cached: &std::collections::VecDeque<CachedPrefix>,
    members: &mut Vec<usize>,
    continuations: Option<&ContinuationStore>,
    now_ms: u64,
) {
    let blocked = eviction_anchor_slots(cached, continuations, now_ms);
    if !blocked.is_empty() {
        members.retain(|&index| !blocked.contains(&cached[index].slot));
    }
}

fn select_branch_budget_sparse(
    cached: &std::collections::VecDeque<CachedPrefix>,
    slot: i64,
    limit: usize,
    now_ms: u64,
    continuations: Option<&ContinuationStore>,
) -> (BranchRetirement, usize) {
    let mut slot_to_idx: index::SlotMap<usize> =
        index::SlotMap::with_capacity_and_hasher(cached.len(), index::SlotBuildHasher::default());
    let mut reply_slots: index::SlotSet =
        index::SlotSet::with_hasher(index::SlotBuildHasher::default());
    let mut children: index::SlotMap<ChildIndices> =
        index::SlotMap::with_capacity_and_hasher(cached.len(), index::SlotBuildHasher::default());
    for (index, entry) in cached.iter().enumerate() {
        slot_to_idx.entry(entry.slot).or_insert(index);
        if entry.is_reply() {
            reply_slots.insert(entry.slot);
        }
        if let Some(parent) = entry.parent_slot() {
            children
                .entry(parent)
                .and_modify(|kids| kids.push(index))
                .or_insert(ChildIndices::One(index));
        }
    }
    let is_shared_head = |s: i64| -> bool {
        let Some(&idx) = slot_to_idx.get(&s) else {
            return true;
        };
        let entry = &cached[idx];
        if entry.parent_slot().is_none() {
            return true;
        }
        if !entry.is_shared_or_forked() {
            return false;
        }
        sparse_fork_boundary(cached, &children, s)
    };
    let mut current = slot;
    let mut branch: Option<i64> = None;
    for _ in 0..cached.len().saturating_add(1) {
        let Some(&cur_idx) = slot_to_idx.get(&current) else {
            break;
        };
        if is_shared_head(current) {
            break;
        }
        let Some(parent) = cached[cur_idx].parent_slot() else {
            break;
        };
        if is_shared_head(parent) {
            branch = Some(current);
            break;
        }
        current = parent;
    }
    let Some(branch) = branch else {
        return (BranchRetirement::WithinBudget, 0);
    };
    let Some(&branch_idx) = slot_to_idx.get(&branch) else {
        return (BranchRetirement::WithinBudget, 0);
    };
    let mut seen_slots = index::SlotSet::with_hasher(index::SlotBuildHasher::default());
    seen_slots.insert(branch);
    let mut members = vec![branch_idx];
    let mut pending = vec![branch];
    while let Some(member_slot) = pending.pop() {
        if let Some(kids) = children.get(&member_slot) {
            kids.for_each(|child_idx| {
                let child_slot = cached[child_idx].slot;
                if !is_shared_head(child_slot) && seen_slots.insert(child_slot) {
                    members.push(child_idx);
                    pending.push(child_slot);
                }
            });
        }
    }
    let member_count = members.len();
    if member_count <= limit {
        return (BranchRetirement::WithinBudget, member_count);
    }
    exclude_anchor_victims(cached, &mut members, continuations, now_ms);
    members.sort_unstable();
    let protect = [branch, slot];

    let reply_victim = members
        .iter()
        .copied()
        .filter(|&index| {
            let entry = &cached[index];
            entry.is_reply()
                && !entry.in_use
                && !protect.contains(&entry.slot)
                && !children.contains_key(&entry.slot)
        })
        .min_by_key(|&index| {
            (
                cached[index].last_used,
                cached[index].seq,
                cached[index].slot,
            )
        });
    if let Some(index) = reply_victim {
        return (BranchRetirement::Remove(index), member_count);
    }
    let mut best_interior: Option<(bool, u64, u64, usize, usize)> = None;
    for &index in &members {
        let entry = &cached[index];
        if entry.in_use || entry.is_head() || entry.lease.is_none() || protect.contains(&entry.slot)
        {
            continue;
        }
        let Some(child_idx) = children.get(&entry.slot).and_then(ChildIndices::single) else {
            continue;
        };
        if reply_slots.contains(&cached[child_idx].slot) {
            continue;
        }
        let key = (
            cache_entry_active(entry, now_ms),
            entry.last_used,
            entry.seq,
        );
        if best_interior.is_none_or(|cur| key < (cur.0, cur.1, cur.2)) {
            best_interior = Some((key.0, key.1, key.2, index, child_idx));
        }
    }
    if let Some((_, _, _, index, child_idx)) = best_interior {
        return (BranchRetirement::Merge(index, child_idx), member_count);
    }
    let leaf_victim = members
        .iter()
        .copied()
        .filter(|&index| {
            let entry = &cached[index];
            !entry.in_use
                && !entry.is_head()
                && !protect.contains(&entry.slot)
                && !children.contains_key(&entry.slot)
        })
        .min_by_key(|&index| {
            (
                cache_entry_active(&cached[index], now_ms),
                cached[index].last_used,
                cached[index].seq,
                cached[index].slot,
            )
        });
    match leaf_victim {
        Some(index) => (BranchRetirement::Remove(index), member_count),
        None => (BranchRetirement::NoneEligible, member_count),
    }
}

/// Enforce the per-branch checkpoint budget for the newly stored `slot`,
/// using the zero-allocation linear-branch path for unforked conversations,
/// generation-stamped dense thread-local scratch (`span <= 32,768`) for forked
/// or multi-retirement branches, and SplitMix64 `SlotMap`/`SlotSet` fallback
/// for sparse slot ranges.
#[allow(clippy::too_many_arguments)]
pub(crate) fn enforce_branch_budget(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    slot: i64,
    limit: usize,
    now_ms: u64,
    continuations: Option<&ContinuationStore>,
    released: &mut Vec<CachedPrefix>,
    hook: &mut ServingPrefixHook,
) {
    loop {
        if cached.len() <= limit {
            return;
        }
        match index::try_linear_branch(cached, slot, limit.saturating_add(1)) {
            index::LinearBranch::HeadOrAbsent => return,
            index::LinearBranch::Linear { indices, len } => {
                if len <= limit {
                    return;
                }
                retire_linear_branch_interior(
                    cached,
                    &indices[..len],
                    now_ms,
                    continuations,
                    released,
                    hook,
                );
                return;
            }
            index::LinearBranch::Complex => {}
        }
        let (action, member_count) = if let Some(Some(res)) = with_reclaim_scratch(|scratch| {
            select_branch_budget_direct(cached, slot, limit, now_ms, continuations, scratch)
        }) {
            res
        } else if let Some((min_slot, max_slot, span)) = dense_slot_bounds(cached) {
            if let Some(res) = with_reclaim_scratch(|scratch| {
                select_branch_budget_dense(
                    cached,
                    slot,
                    limit,
                    now_ms,
                    continuations,
                    min_slot,
                    max_slot,
                    span,
                    scratch,
                )
            }) {
                res
            } else {
                select_branch_budget_sparse(cached, slot, limit, now_ms, continuations)
            }
        } else {
            select_branch_budget_sparse(cached, slot, limit, now_ms, continuations)
        };
        let retired = match action {
            BranchRetirement::WithinBudget | BranchRetirement::NoneEligible => false,
            BranchRetirement::Remove(index) => {
                released.push(cached.remove(index).expect("the victim index is live"));
                true
            }
            BranchRetirement::Merge(index, child_idx) => {
                merge_interior_indices(cached, index, child_idx, released)
            }
        };
        if !retired {
            return;
        }
        if released.last().is_some_and(CachedPrefix::is_reply) {
            hook.reply_evicted("budget");
        }
        hook.evicted();
        // One retirement shrinks the branch by exactly one entry; when that
        // satisfies `limit` (the steady-state single-turn store), exit without
        // rebuilding the store index.
        if member_count - 1 <= limit {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix_cache::{PrefixIdentity, RenderIdentity, StateArm};
    use std::collections::{BTreeSet, HashSet, VecDeque};
    use std::time::Instant;

    fn make_entry(
        pool: &ember_core::PagePool,
        slot: i64,
        parent: Option<i64>,
        seq: u64,
        last_used: u64,
        reply: bool,
        shared_or_forked: bool,
        reused: bool,
        in_use: bool,
        last_active_ms: u64,
    ) -> CachedPrefix {
        let lease = pool.lease(1).expect("test page lease");
        let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
        CachedPrefix {
            key: PackageIdentity::new(PrefixIdentity {
                tokens: vec![slot as u32, seq as u32].into(),
                render: RenderIdentity {
                    style: 0,
                    thinking: false,
                },
                images: Vec::new(),
                page_tokens: 16,
            }),
            slot,
            page_base: 0,
            pages,
            lease: Some(lease),
            stored_pages: 1,
            page_count: 1,
            snapshot_pages: 0..0,
            in_use,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            seq,
            last_used,
            last_active_ms,
            arm: StateArm::Speculative,
            chain: None,
            link: Some(ChainLink {
                parent,
                reply,
                stored_alloc: 1,
                stored_turns: 1,
                had_child: false,
                shared_or_forked,
                reused,
            }),
            writer: Some((1, 1)),
        }
    }

    #[test]
    fn branch_budget_preserves_pinned_boundaries_and_chooses_younger_interior() {
        use crate::serve::continuations::PinBasis;
        for slots in [
            [0, 1, 2, 3, 4],
            [70000, 70001, 70002, 70003, 70004],
            [0, 1, 2, 3, 70000],
        ] {
            for pinned_index in [2, 3] {
                let pool = ember_core::PagePool::new(8);
                let mut cached = VecDeque::new();
                for (i, &slot) in slots.iter().enumerate() {
                    let parent = i.checked_sub(1).map(|p| slots[p]);
                    let mut entry = make_entry(
                        &pool, slot, parent, i as u64, i as u64, false, false, false, false, 0,
                    );
                    entry.chain = Some(std::sync::Arc::new(crate::session_cache::BlockChain::new(
                        16,
                        entry.key.domain_digest(),
                        &[i as u32; 16],
                    )));
                    cached.push_back(entry);
                }
                let chain = cached[pinned_index].chain.as_ref().unwrap();
                let pin = (chain.domain(), *chain.hashes().last().unwrap());
                let store = ContinuationStore::default();
                store.create_or_append(
                    &serde_json::json!({"messages":[{"role":"user","content":"anchor"}],"pinned":true}),
                    None, "scope", "", 1,
                    |_, _, _, _, _| PinBasis { token_count: 16, pin_keys: vec![pin] },
                ).unwrap();
                let tip = slots[4];
                let select = |action: BranchRetirement, count| {
                    assert_eq!(count, 4);
                    if pinned_index == 2 {
                        assert!(matches!(action, BranchRetirement::Merge(3, 4)));
                    } else {
                        assert!(matches!(action, BranchRetirement::NoneEligible));
                    }
                };
                let mut scratch = ReclaimScratch::new();
                if let Some((action, count)) =
                    select_branch_budget_direct(&cached, tip, 3, 2, Some(&store), &mut scratch)
                {
                    select(action, count);
                } else if let Some((min, max, span)) = dense_slot_bounds(&cached) {
                    let (action, count) = select_branch_budget_dense(
                        &cached,
                        tip,
                        3,
                        2,
                        Some(&store),
                        min,
                        max,
                        span,
                        &mut scratch,
                    );
                    select(action, count);
                } else {
                    let (action, count) =
                        select_branch_budget_sparse(&cached, tip, 3, 2, Some(&store));
                    select(action, count);
                }
                let mut released = Vec::new();
                enforce_branch_budget(
                    &mut cached,
                    tip,
                    3,
                    2,
                    Some(&store),
                    &mut released,
                    &mut ServingPrefixHook::default(),
                );
                assert_eq!(
                    released.iter().map(|e| e.slot).collect::<Vec<_>>(),
                    if pinned_index == 2 {
                        vec![slots[3]]
                    } else {
                        vec![]
                    }
                );
                assert!(cached.iter().any(|e| e.slot == slots[pinned_index]));
            }
        }
    }

    #[test]
    fn page_id_set_inline_offset_and_sparse_match_hashset() {
        let cases: Vec<Vec<i32>> = vec![
            vec![],
            vec![0, 5, 17],
            vec![
                50_000, 50_001, 50_063, 50_064, 50_120, 50_121, 50_122, 50_123,
            ],
            (50_000..50_200).collect(),
            vec![-5, -1, 0, 128, 129, 256, 4096, 8192, 16384, 32768],
            // Huge span forcing sparse fallback (> 64 Mi pages)
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, i32::MAX - 1, -42],
        ];
        for ids in cases {
            let set = PageIdSet::from_slice(&ids);
            let oracle: HashSet<i32> = ids.iter().copied().collect();
            for &id in &ids {
                assert!(set.contains(id), "missing inserted id {id}");
            }
            for probe in [
                -42,
                -5,
                -2,
                -1,
                0,
                1,
                5,
                6,
                17,
                128,
                130,
                50_000,
                50_063,
                50_064,
                50_199,
                50_200,
                i32::MAX - 1,
                i32::MAX,
            ] {
                assert_eq!(
                    set.contains(probe),
                    oracle.contains(&probe),
                    "PageIdSet mismatch on probe {probe}"
                );
            }
        }
    }

    #[test]
    fn sparse_reclaim_classifies_shared_fork_once_for_all_siblings() {
        let pool = ember_core::PagePool::new(1024);
        let mut cached = VecDeque::new();
        let head = DENSE_RECLAIM_LIMIT as i64 + 2;
        let mut push = |slot: i64, parent, shared| {
            let seq = slot as u64;
            cached.push_back(make_entry(
                &pool, slot, parent, seq, seq, false, shared, false, false, 0,
            ));
        };
        push(1, None, false);
        push(head, Some(1), true);
        let branches = 256;
        for i in 0..branches {
            let root = head + 1 + 2 * i;
            push(root, Some(head), false);
            push(root + 1, Some(root), false);
        }
        assert!(dense_slot_bounds(&cached).is_none());
        for allow_private_branch_root in [false, true] {
            SPARSE_FORK_VISITS.with(|count| count.set(0));
            let victim = reclaim_interior_sparse(
                &cached,
                1,
                i64::MAX,
                &BTreeSet::new(),
                &mut |_| true,
                InteriorReclaimOptions {
                    allow_private_branch_root,
                    ..Default::default()
                },
            );
            assert_eq!(
                victim.map(|v| v.4),
                allow_private_branch_root.then_some(head + 1)
            );
            SPARSE_FORK_VISITS.with(|count| assert!(count.get() <= branches as usize));
        }
    }

    #[test]
    fn reclaim_interior_and_enforce_branch_budget_match_sparse_oracle() {
        // Exercise four distinct dispatch regimes:
        // 1. `(1, 1)`: small dense (`span < 100`)
        // 2. `(10_000, 1)`: shifted dense (`span < 100`, offset 10_000)
        // 3. `(-500, 800)`: C2048 wide dense (`21_008 < span <= 32_768`, proving
        //    dense coverage above the ~21,008-slot C2048 virtual-overflow ring)
        // 4. `(-500, 2_000)`: true sparse fallback (`span > 32_768`)
        let regimes: [(i64, i64, bool, usize); 4] = [
            (1, 1, true, 0),
            (10_000, 1, true, 0),
            (-500, 800, true, 21_009),
            (-500, 2_000, false, 0),
        ];
        let mut rng: u64 = 0x2026_1213_9999_beef;
        let mut next_u64 = || -> u64 {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            rng.wrapping_mul(0x2545_f491_4f6c_dd1d)
        };
        for &(base, step, expect_dense, min_expected_span) in &regimes {
            let mut saw_wide_c2048_span = false;
            for trial in 0..24u64 {
                let pool_a = ember_core::PagePool::new(512);
                let pool_b = ember_core::PagePool::new(512);
                let mut cached_a = VecDeque::new();
                let mut cached_b = VecDeque::new();
                let mut seq = 1u64;
                let mut next_slot = base;
                let mut alloc_slot = || {
                    let s = next_slot;
                    next_slot += step;
                    s
                };
                // Shared root + shared head with 3 branches + reply leaves + nested turns.
                let root = alloc_slot();
                let head = alloc_slot();
                for (pool, cached) in [(&pool_a, &mut cached_a), (&pool_b, &mut cached_b)] {
                    cached.push_back(make_entry(
                        pool, root, None, seq, 10, false, true, true, false, 0,
                    ));
                    cached.push_back(make_entry(
                        pool,
                        head,
                        Some(root),
                        seq + 1,
                        11,
                        false,
                        true,
                        true,
                        false,
                        0,
                    ));
                }
                seq += 2;
                let mut tips = Vec::new();
                for b in 0..4usize {
                    let mut parent = head;
                    let depth = 5 + ((next_u64() as usize) % 4);
                    for d in 0..depth {
                        let s = alloc_slot();
                        let used = 20 + (next_u64() % 40);
                        let shared = d == 1 && (b % 2 == 0) && (trial % 3 == 0);
                        let reused = (next_u64() % 4) == 0;
                        let active_ms = if (next_u64() % 3) == 0 { 1000 } else { 0 };
                        for (pool, cached) in [(&pool_a, &mut cached_a), (&pool_b, &mut cached_b)] {
                            cached.push_back(make_entry(
                                pool,
                                s,
                                Some(parent),
                                seq,
                                used,
                                false,
                                shared,
                                reused,
                                false,
                                active_ms,
                            ));
                        }
                        seq += 1;
                        if d == 2 && (next_u64() & 1) == 0 {
                            // Attach a reply sibling to create a forked/complex branch.
                            let rs = alloc_slot();
                            let rused = 15 + (next_u64() % 40);
                            for (pool, cached) in
                                [(&pool_a, &mut cached_a), (&pool_b, &mut cached_b)]
                            {
                                cached.push_back(make_entry(
                                    pool,
                                    rs,
                                    Some(s),
                                    seq,
                                    rused,
                                    true,
                                    false,
                                    false,
                                    false,
                                    0,
                                ));
                            }
                            seq += 1;
                        }
                        parent = s;
                    }
                    tips.push(parent);
                }

                // Verify the intended dense vs sparse dispatch regime non-vacuously.
                let bounds = dense_slot_bounds(&cached_a);
                if expect_dense {
                    let (_, _, span) =
                        bounds.expect("dense regime must fit within DENSE_RECLAIM_LIMIT");
                    if span >= min_expected_span {
                        saw_wide_c2048_span = true;
                    }
                } else {
                    assert!(
                        bounds.is_none(),
                        "sparse regime base={base} step={step} must exceed DENSE_RECLAIM_LIMIT"
                    );
                }

                // 1. Compare reclaim_interior_row_with (dense/scratch vs verbatim sparse reference).
                let slot_lo = base;
                let slot_hi = next_slot;
                let reserved = BTreeSet::from([tips[0]]);
                let options = InteriorReclaimOptions {
                    only_unhit_private: (trial & 1) != 0,
                    allow_private_branch_root: (trial & 2) != 0,
                };
                let mut rel_a = Vec::new();
                let mut rel_b = Vec::new();
                let got = reclaim_interior_row_with(
                    &mut cached_a,
                    slot_lo,
                    slot_hi,
                    &reserved,
                    &mut |s| (s & 7) != 5,
                    options,
                    &mut rel_a,
                );
                let want_best = reclaim_interior_sparse(
                    &cached_b,
                    slot_lo,
                    slot_hi,
                    &reserved,
                    &mut |s| (s & 7) != 5,
                    options,
                );
                let want = want_best.and_then(|(_, _, i, ci, freed)| {
                    merge_interior_indices(&mut cached_b, i, ci, &mut rel_b).then_some(freed)
                });
                assert_eq!(
                    got, want,
                    "reclaim_interior mismatch base={base} trial={trial}"
                );
                let slots_a: Vec<(i64, Option<i64>)> =
                    cached_a.iter().map(|e| (e.slot, e.parent_slot())).collect();
                let slots_b: Vec<(i64, Option<i64>)> =
                    cached_b.iter().map(|e| (e.slot, e.parent_slot())).collect();
                assert_eq!(slots_a, slots_b);

                // 2. Compare enforce_branch_budget dense vs sparse reference.
                let tip = tips[1];
                let mut hook_a = ServingPrefixHook::default();
                let mut hook_b = ServingPrefixHook::default();
                enforce_branch_budget(&mut cached_a, tip, 4, 1500, None, &mut rel_a, &mut hook_a);
                loop {
                    let (act, count) = select_branch_budget_sparse(&cached_b, tip, 4, 1500, None);
                    let retired = match act {
                        BranchRetirement::WithinBudget | BranchRetirement::NoneEligible => false,
                        BranchRetirement::Remove(idx) => {
                            rel_b.push(cached_b.remove(idx).unwrap());
                            true
                        }
                        BranchRetirement::Merge(i, ci) => {
                            merge_interior_indices(&mut cached_b, i, ci, &mut rel_b)
                        }
                    };
                    if !retired {
                        break;
                    }
                    if rel_b.last().is_some_and(CachedPrefix::is_reply) {
                        hook_b.reply_evicted("budget");
                    }
                    hook_b.evicted();
                    if count - 1 <= 4 {
                        break;
                    }
                }
                let final_a: Vec<(i64, Option<i64>, u64)> = cached_a
                    .iter()
                    .map(|e| (e.slot, e.parent_slot(), e.seq))
                    .collect();
                let final_b: Vec<(i64, Option<i64>, u64)> = cached_b
                    .iter()
                    .map(|e| (e.slot, e.parent_slot(), e.seq))
                    .collect();
                assert_eq!(
                    final_a, final_b,
                    "enforce_branch_budget diverged base={base} trial={trial}"
                );
                assert_eq!(rel_a.len(), rel_b.len());
            }
            if min_expected_span > 0 {
                assert!(
                    saw_wide_c2048_span,
                    "C2048 dense regime base={base} step={step} must exercise span >= {min_expected_span}"
                );
            }
        }
    }

    #[test]
    fn reclaim_scratch_reset_and_hysteresis_shrink_bound_memory() {
        reset_reclaim_scratch();
        // Spike `slots` to C2048 scale (32,768).
        let _ = with_reclaim_scratch(|sc| {
            let _ = sc.begin(24_000, 128);
            assert_eq!(sc.slots.len(), DENSE_RECLAIM_LIMIT);
        });
        // Explicit reset reclaims immediately.
        reset_reclaim_scratch();
        let _ = with_reclaim_scratch(|sc| {
            assert_eq!(sc.slots.len(), 0);
            let _ = sc.begin(24_000, 128);
            assert_eq!(sc.slots.len(), DENSE_RECLAIM_LIMIT);
        });
        // Sustained small calls trigger automatic hysteresis shrink back to RECLAIM_RETAIN_SLOTS.
        for _ in 0..RECLAIM_SHRINK_STREAK {
            let _ = with_reclaim_scratch(|sc| {
                let _ = sc.begin(128, 16);
            });
        }
        let _ = with_reclaim_scratch(|sc| {
            assert!(
                sc.slots.len() <= RECLAIM_RETAIN_SLOTS,
                "expected hysteresis shrink <= {}, got {}",
                RECLAIM_RETAIN_SLOTS,
                sc.slots.len()
            );
        });
        // Independent `child_next` shrink even when `slots.len() <= RECLAIM_RETAIN_SLOTS`
        // (small slot span with a transient `entry_count > RECLAIM_RETAIN_AUX * 2` spike).
        reset_reclaim_scratch();
        let mut child_next_cap_before = 0usize;
        let _ = with_reclaim_scratch(|sc| {
            let _ = sc.begin(64, RECLAIM_RETAIN_AUX * 2 + 2_048);
            child_next_cap_before = sc.child_next.capacity();
            assert!(sc.slots.len() <= RECLAIM_RETAIN_SLOTS);
            assert!(sc.child_next.len() >= RECLAIM_RETAIN_AUX * 2 + 2_048);
            assert!(child_next_cap_before > RECLAIM_RETAIN_AUX * 2);
        });
        for _ in 0..RECLAIM_SHRINK_STREAK {
            let _ = with_reclaim_scratch(|sc| {
                let _ = sc.begin(64, 32);
            });
        }
        let _ = with_reclaim_scratch(|sc| {
            let cap_after = sc.child_next.capacity();
            assert!(
                sc.child_next.len() <= RECLAIM_RETAIN_AUX
                    && cap_after > 0
                    && cap_after < child_next_cap_before
                    && cap_after <= RECLAIM_RETAIN_AUX,
                "child_next must shrink independently of slots.len(): len={} before_cap={child_next_cap_before} after_cap={cap_after}",
                sc.child_next.len()
            );
        });
        reset_reclaim_scratch();
    }

    #[test]
    #[ignore = "CPU release microbenchmark for serve::cache reclaim_interior_row_with and enforce_branch_budget C256/C1024/C2048"]
    fn bench_serve_cache_reclaim_and_branch_budget_c1024_c2048() {
        // Mirror Ember's real hot-ring + virtual-overflow slot layout:
        // shared root/head sit in the hot ring (slots 1..2) while session turns
        // occupy the overflow range (C256: ~512 span, C1024: ~10,768 span,
        // C2048: ~21,008 span).
        let configs: [(&str, i64, usize, usize); 3] = [
            ("C256_512", 4, 64, 128),
            ("C1024_10768", 6_672, 512, 64),
            ("C2048_21008", 12_816, 1_024, 32),
        ];
        for (label, overflow_base, sessions, iters) in configs {
            let entries_per_sess = 8usize;
            let total_entries = sessions * entries_per_sess + 4;
            let pool = ember_core::PagePool::new(total_entries * 2 + 1024);
            let mut cached = VecDeque::with_capacity(total_entries);
            let mut seq = 1u64;
            let root = 1i64;
            let head = 2i64;
            cached.push_back(make_entry(
                &pool, root, None, seq, 1, false, true, true, false, 0,
            ));
            cached.push_back(make_entry(
                &pool,
                head,
                Some(root),
                seq + 1,
                2,
                false,
                true,
                true,
                false,
                0,
            ));
            seq += 2;
            let mut slot = overflow_base;
            let mut fork_tips = Vec::with_capacity(sessions);
            for s in 0..sessions {
                let mut parent = head;
                for turn in 0..6usize {
                    let cur = slot;
                    slot += 1;
                    cached.push_back(make_entry(
                        &pool,
                        cur,
                        Some(parent),
                        seq,
                        10 + (s as u64) * 16 + turn as u64,
                        false,
                        false,
                        false,
                        false,
                        0,
                    ));
                    seq += 1;
                    if turn == 2 {
                        // Add a reply child so the branch is forked (`LinearBranch::Complex`).
                        let rslot = slot;
                        slot += 1;
                        cached.push_back(make_entry(
                            &pool,
                            rslot,
                            Some(cur),
                            seq,
                            5 + s as u64,
                            true,
                            false,
                            false,
                            true, // pinned reply keeps budget steady during benchmark probes
                            0,
                        ));
                        seq += 1;
                    }
                    parent = cur;
                }
                fork_tips.push(parent);
            }
            let slot_lo = 1i64;
            let slot_hi = slot + 1;
            let reserved = BTreeSet::new();
            let mut released = Vec::new();

            // Benchmark 1: reclaim_interior_row_with (read-only selection by marking usable=false
            // on every slot after visiting the full ring, exercising full dense/sparse build + scan).
            let t_reclaim = Instant::now();
            let mut reclaim_probes = 0u64;
            for _ in 0..iters {
                let res = reclaim_interior_row_with(
                    &mut cached,
                    slot_lo,
                    slot_hi,
                    &reserved,
                    &mut |s| {
                        reclaim_probes = reclaim_probes.wrapping_add(s as u64);
                        false
                    },
                    InteriorReclaimOptions::default(),
                    &mut released,
                );
                assert!(res.is_none());
            }
            let reclaim_us = t_reclaim.elapsed().as_secs_f64() * 1e6 / iters as f64;

            // Benchmark 2: enforce_branch_budget on forked branches (`LinearBranch::Complex`,
            // `limit = 8` -> traverses full branch graph cleanly without mutating the ring).
            let mut hook = ServingPrefixHook::default();
            let t_budget = Instant::now();
            let mut budget_chk = 0u64;
            for iter in 0..iters {
                let tip = fork_tips[iter % fork_tips.len()];
                enforce_branch_budget(&mut cached, tip, 8, 1_000, None, &mut released, &mut hook);
                budget_chk = budget_chk.wrapping_add(cached.len() as u64);
            }
            let budget_us = t_budget.elapsed().as_secs_f64() * 1e6 / iters as f64;

            println!(
                "RECLAIM_BENCH {label} entries={} span={} reclaim_us={reclaim_us:.2} budget_us={budget_us:.2} chk=({reclaim_probes},{budget_chk})",
                cached.len(),
                slot - root + 1
            );
        }
    }
}
