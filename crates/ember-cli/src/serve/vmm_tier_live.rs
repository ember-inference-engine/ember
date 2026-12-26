//! Live serving-loop integration for the Two-Tier VRAM + Host-NUMA CUDA VMM
//! async migrator (`#2348`, `#2363`, `#2371`, `Refs #2334`).
//!
//! Bridges [`crate::session::vmm_controller::VmmTierRuntime`] directly into
//! [`Serving`]'s wave-boundary maintenance (`adopt_deferred_host_rows`, called
//! on every DP-EP Wide/Narrow wave, TP4 wave, and idle dispatch turn) and into
//! the front's lock-free `/metrics` scrape renderer (`serve/front.rs`):
//!
//! 1. **Zero-Overhead Single-Tier Fast Path:** When `self.kv_pool` has no
//!    Host-NUMA VMM tier (`has_host_vmm_tier() == false`), maintenance exits
//!    in a single branch with zero allocations and `/metrics` appends nothing.
//! 2. **Bounded Event-Fenced Watermark Migration:** At each wave boundary on
//!    two-tier VMM boots:
//!    - Polls completed async retirements first (`poll_retirements`), returning
//!      displaced VRAM leases back to [`PagePool`] without stalling the host.
//!    - Checks VRAM usage/free watermarks in O(1) before scanning `self.cached`.
//!    - Excludes every `CachedPrefix` entry that is active, poisoned,
//!      rewriting, has any active reader in its chain subtree
//!      (`slots_with_live_subtree`), or has any cross-rank BAR1 P2P reader pin
//!      anywhere in its subtree (`try_retire_parked_subtree`).
//!    - Executes bounded async demotion (`Vram -> HostVmm` under pressure) or
//!      warm promotion (`HostVmm -> Vram` on VRAM headroom recovery) on the
//!      dedicated `copy_stream`, propagates `old_pid -> new_pid` across idle
//!      chain descendants' `pages`, fences `self.stream` behind the copy event
//!      via GPU-only `cuStreamWaitEvent` (zero host sync; falling back to
//!      `drain_all` if stream-wait fails), invalidates `self.wave_resident`,
//!      and advances `self.prefix_seq`.
//! 3. **Dual-Mode VRAM Coherence:** Exposes `vmm_vram_page_limit()` and
//!    `vmm_migration_epoch()` to `DualModeDigestCache` so pages residing in
//!    local Host-NUMA VMM are never advertised for cross-rank BAR1 P2P or
//!    selected for VRAM-only local D2D dedup.

use std::cell::RefCell;
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::sync::Arc;

use ember_core::{PageLease, PagePool, PageTier};

use crate::dual_mode::runtime::{DualModeWorldState, SubtreeRetireStatus};
use crate::serve::cache::{
    idle_victim_rank_with, idle_victim_rank_with_effective_active, EvictionContext,
};
use crate::serve::{CachedPrefix, Serving};
use crate::session::vmm_controller::{
    VmmTierMetrics, VmmTierMetricsSnapshot, VmmTierRuntime, VmmWaveCommitOutcome,
};
use crate::session::vmm_migrate::{
    page_tier_from_bounds, vmm_rebalance_page_budget, CudaVmmCopyBackend, SeededU64BuildHasher,
    VmmCopyBackend,
};

#[path = "vmm_tier_live/dsa_prefetch.rs"]
pub(crate) mod dsa_prefetch;

/// Dense generation-stamped slot table limit for live VMM maintenance
/// (`32,768` slots covers production KV rings without hashing or heap traffic).
const LIVE_DENSE_SLOT_LIMIT: usize = 32_768;
const LIVE_DENSE_RETAIN_LEN: usize = 4_096;
const LIVE_ENTRY_RETAIN_CAP: usize = 8_192;
const LIVE_ACTION_RETAIN_CAP: usize = 512;
const LIVE_SHRINK_STREAK: u32 = 32;

const LIVE_NONE: u32 = u32::MAX;
const LIVE_NO_PARENT_U16: u16 = u16::MAX;

const LIVE_FLAG_ACTIVE: u8 = 1 << 0;
const LIVE_FLAG_P2P: u8 = 1 << 1;
const LIVE_FLAG_HAS_ENTRY: u8 = 1 << 2;
const LIVE_FLAG_UNSETTLED_PROMO: u8 = 1 << 3;

/// Compact 32-byte per-slot node for generation-stamped O(1) parent, active/P2P
/// exclusion, child-list, duplicate-slot, and BFS-visited lookups.
#[derive(Clone, Copy)]
struct DenseSlotNode {
    gen: u32,
    visit_gen: u32,
    child_head: u32,
    child_tail: u32,
    entry_head: u32,
    entry_tail: u32,
    parent_first: u16,
    parent_last: u16,
    flags: u8,
}

impl DenseSlotNode {
    #[inline(always)]
    const fn zeroed() -> Self {
        Self {
            gen: 0,
            visit_gen: 0,
            child_head: LIVE_NONE,
            child_tail: LIVE_NONE,
            entry_head: LIVE_NONE,
            entry_tail: LIVE_NONE,
            parent_first: LIVE_NO_PARENT_U16,
            parent_last: LIVE_NO_PARENT_U16,
            flags: 0,
        }
    }

    #[inline(always)]
    const fn fresh(gen: u32) -> Self {
        Self {
            gen,
            visit_gen: 0,
            child_head: LIVE_NONE,
            child_tail: LIVE_NONE,
            entry_head: LIVE_NONE,
            entry_tail: LIVE_NONE,
            parent_first: LIVE_NO_PARENT_U16,
            parent_last: LIVE_NO_PARENT_U16,
            flags: 0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct DemoteHeapItem {
    hit_count: u32,
    last_used: u64,
    rev_eligible_pages: Reverse<usize>,
    seq: u64,
    slot: i64,
    deque_idx: usize,
    own_offset: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct PromoteHeapItem {
    rev_hit_count: Reverse<u32>,
    rev_last_used: Reverse<u64>,
    seq: u64,
    slot: i64,
    deque_idx: usize,
    own_offset: usize,
    eligible_pages: usize,
}

#[derive(Clone, Copy)]
struct LiveSelectedAction {
    deque_idx: usize,
    own_offset: usize,
    pages: usize,
}

/// Per-slot generation-stamped maximum heat propagated bottom-up from live
/// (`last_active_ms != 0`) descendants in the resident prefix tree.
#[derive(Clone, Copy)]
struct SubtreeHeat {
    gen: u32,
    max_prio_no_reply: u32,
    max_last_used: u64,
    max_active_ms: u64,
}

impl SubtreeHeat {
    #[inline(always)]
    const fn zeroed() -> Self {
        Self {
            gen: 0,
            max_prio_no_reply: 0,
            max_last_used: 0,
            max_active_ms: 0,
        }
    }
}

/// Reusable per-thread scratch eliminating per-wave `BTreeSet`/`HashMap`/`Vec`
/// allocations on live VMM tier maintenance.
struct VmmLiveScratch {
    gen_cur: u32,
    visit_gen_cur: u32,
    heat_gen: u32,
    dense_small_streak: u32,
    entry_small_streak: u32,
    last_max_dense_slot: usize,
    nodes: Vec<DenseSlotNode>,
    subtree_heat: Vec<SubtreeHeat>,
    next_child: Vec<u32>,
    next_same_slot: Vec<u32>,
    entry_slot_u16: Vec<u16>,
    active_roots: Vec<u16>,
    unsettled_promo_roots: Vec<u16>,
    demote_heap: BinaryHeap<DemoteHeapItem>,
    promote_heap: BinaryHeap<PromoteHeapItem>,
    selected_actions: Vec<LiveSelectedAction>,
    subtree_slots: Vec<i64>,
    invalidated_slots: Vec<i64>,
    demoted_slots: Vec<i64>,
    unsettled_demoted_slots: Vec<i64>,
    promoted_slots: Vec<i64>,
    positions: Vec<usize>,
    swaps: Vec<(usize, i32, i32)>,
}

impl VmmLiveScratch {
    const fn new() -> Self {
        Self {
            gen_cur: 0,
            visit_gen_cur: 0,
            heat_gen: 0,
            dense_small_streak: 0,
            entry_small_streak: 0,
            last_max_dense_slot: 0,
            nodes: Vec::new(),
            subtree_heat: Vec::new(),
            next_child: Vec::new(),
            next_same_slot: Vec::new(),
            entry_slot_u16: Vec::new(),
            active_roots: Vec::new(),
            unsettled_promo_roots: Vec::new(),
            demote_heap: BinaryHeap::new(),
            promote_heap: BinaryHeap::new(),
            selected_actions: Vec::new(),
            subtree_slots: Vec::new(),
            invalidated_slots: Vec::new(),
            demoted_slots: Vec::new(),
            unsettled_demoted_slots: Vec::new(),
            promoted_slots: Vec::new(),
            positions: Vec::new(),
            swaps: Vec::new(),
        }
    }

    #[inline]
    fn next_gen(&mut self) -> u32 {
        let next = self.gen_cur.wrapping_add(1);
        if next == 0 {
            for node in &mut self.nodes {
                node.gen = 0;
            }
            for h in &mut self.subtree_heat {
                h.gen = 0;
            }
            self.heat_gen = 0;
            self.gen_cur = 1;
        } else {
            self.gen_cur = next;
        }
        self.gen_cur
    }

    #[inline]
    fn next_visit_gen(&mut self) -> u32 {
        let next = self.visit_gen_cur.wrapping_add(1);
        if next == 0 {
            for node in &mut self.nodes {
                node.visit_gen = 0;
            }
            self.visit_gen_cur = 1;
        } else {
            self.visit_gen_cur = next;
        }
        self.visit_gen_cur
    }

    #[inline]
    fn ensure_node(&mut self, idx: usize) {
        if idx >= self.nodes.len() {
            let new_len = (idx + 1)
                .next_power_of_two()
                .clamp(256, LIVE_DENSE_SLOT_LIMIT);
            self.nodes.resize(new_len, DenseSlotNode::zeroed());
        }
    }

    /// Single-pass dense slot graph construction (`0..LIVE_DENSE_SLOT_LIMIT`):
    /// builds first-wins/last-wins parent links, deque-order intrusive child &
    /// duplicate-slot lists, active-subtree flags, and P2P-pinned-subtree flags.
    /// Returns `false` if any entry or parent slot falls outside the dense range.
    fn try_build_dense(
        &mut self,
        cached: &VecDeque<CachedPrefix>,
        dm: Option<&DualModeWorldState>,
        rank: usize,
        host_prepark_slot: Option<i64>,
        runtime: &VmmTierRuntime,
    ) -> bool {
        let n = cached.len();
        if n >= u32::MAX as usize {
            return false;
        }

        let g = self.next_gen();
        let has_unsettled_promos = runtime.has_unsettled_promotions();
        self.next_child.clear();
        self.next_same_slot.clear();
        self.entry_slot_u16.clear();
        self.active_roots.clear();
        self.unsettled_promo_roots.clear();
        self.next_child.reserve(n);
        self.next_same_slot.reserve(n);
        self.entry_slot_u16.reserve(n);

        let mut max_dense_slot = 0usize;
        let mut has_aliases = false;
        let (s0, s1) = cached.as_slices();
        for (idx, entry) in s0.iter().chain(s1.iter()).enumerate() {
            let Ok(slot_idx) = usize::try_from(entry.slot) else {
                return false;
            };
            if slot_idx >= LIVE_DENSE_SLOT_LIMIT {
                return false;
            }
            let parent_u16 = match entry.parent_slot() {
                None => LIVE_NO_PARENT_U16,
                Some(p) => {
                    let Ok(p_idx) = usize::try_from(p) else {
                        return false;
                    };
                    if p_idx >= LIVE_DENSE_SLOT_LIMIT {
                        return false;
                    }
                    p_idx as u16
                }
            };
            let hi = if parent_u16 == LIVE_NO_PARENT_U16 {
                slot_idx
            } else {
                slot_idx.max(parent_u16 as usize)
            };
            if hi > max_dense_slot {
                max_dense_slot = hi;
            }
            self.ensure_node(hi);

            let idx_u32 = idx as u32;
            self.entry_slot_u16.push(slot_idx as u16);
            self.next_same_slot.push(LIVE_NONE);
            self.next_child.push(LIVE_NONE);

            let node = &mut self.nodes[slot_idx];
            if node.gen != g {
                *node = DenseSlotNode::fresh(g);
            }
            if (node.flags & LIVE_FLAG_HAS_ENTRY) == 0 {
                node.flags |= LIVE_FLAG_HAS_ENTRY;
                node.parent_first = parent_u16;
            }
            node.parent_last = parent_u16;
            if node.entry_head == LIVE_NONE {
                node.entry_head = idx_u32;
                node.entry_tail = idx_u32;
            } else {
                has_aliases = true;
                let prev = node.entry_tail as usize;
                self.next_same_slot[prev] = idx_u32;
                node.entry_tail = idx_u32;
            }

            if parent_u16 != LIVE_NO_PARENT_U16 {
                let pnode = &mut self.nodes[parent_u16 as usize];
                if pnode.gen != g {
                    *pnode = DenseSlotNode::fresh(g);
                }
                if pnode.child_head == LIVE_NONE {
                    pnode.child_head = idx_u32;
                    pnode.child_tail = idx_u32;
                } else {
                    let prev = pnode.child_tail as usize;
                    self.next_child[prev] = idx_u32;
                    pnode.child_tail = idx_u32;
                }
            }

            if entry.in_use
                || entry.shared_readers > 0
                || entry.row_reuse_inflight
                || host_prepark_slot == Some(entry.slot)
            {
                self.active_roots.push(slot_idx as u16);
            }
            if has_unsettled_promos && runtime.is_slot_promotion_unsettled(entry.slot) {
                self.unsettled_promo_roots.push(slot_idx as u16);
            }
        }

        for i in 0..self.active_roots.len() {
            let mut cur = self.active_roots[i];
            while cur != LIVE_NO_PARENT_U16 {
                let node = &mut self.nodes[cur as usize];
                if node.gen != g || (node.flags & LIVE_FLAG_ACTIVE) != 0 {
                    break;
                }
                node.flags |= LIVE_FLAG_ACTIVE;
                cur = node.parent_first;
            }
        }

        for i in 0..self.unsettled_promo_roots.len() {
            let mut cur = self.unsettled_promo_roots[i];
            while cur != LIVE_NO_PARENT_U16 {
                let node = &mut self.nodes[cur as usize];
                if node.gen != g || (node.flags & LIVE_FLAG_UNSETTLED_PROMO) != 0 {
                    break;
                }
                node.flags |= LIVE_FLAG_UNSETTLED_PROMO;
                cur = node.parent_first;
            }
        }

        if let Some(dm_ref) = dm {
            // Snapshot active peer-reader pins once for the whole graph build
            // (O(1) when no P2P pins exist) instead of taking the global
            // live-state lock once per cached entry on every wave-boundary VMM
            // maintenance pass. `try_retire_parked_subtree` remains the
            // authoritative atomic pin gate before any page swap.
            let pinned_rows = dm_ref.pinned_parked_snapshot_rows_for_rank(rank);
            for row in pinned_rows {
                // Skip stale-generation nodes and parent-only nodes (a pinned
                // snapshot row with no resident cached entry), matching the
                // per-entry loop this replaces. `LIVE_DENSE_SLOT_LIMIT` fits
                // in `u16`.
                let Some(node) = self.nodes.get(row) else {
                    continue;
                };
                if node.gen != g
                    || (node.flags & LIVE_FLAG_HAS_ENTRY) == 0
                    || (node.flags & LIVE_FLAG_P2P) != 0
                {
                    continue;
                }
                let Ok(mut cur) = u16::try_from(row) else {
                    continue;
                };
                while cur != LIVE_NO_PARENT_U16 {
                    let node = &mut self.nodes[cur as usize];
                    if node.gen != g || (node.flags & LIVE_FLAG_P2P) != 0 {
                        break;
                    }
                    node.flags |= LIVE_FLAG_P2P;
                    cur = node.parent_last;
                }
            }
        }

        // First/last links are sufficient on unique rings. On aliases, each
        // marked slot must propagate its own reasons over *all* parent edges.
        if has_aliases {
            let reasons = LIVE_FLAG_ACTIVE | LIVE_FLAG_UNSETTLED_PROMO | LIVE_FLAG_P2P;
            self.active_roots.clear();
            for (idx, &slot) in self.entry_slot_u16.iter().enumerate() {
                let node = &self.nodes[slot as usize];
                if node.entry_head as usize == idx
                    && node.entry_head != node.entry_tail
                    && node.flags & reasons != 0
                {
                    self.active_roots.push(slot);
                }
            }
            while let Some(slot) = self.active_roots.pop() {
                let node = &self.nodes[slot as usize];
                let flags = node.flags & reasons;
                let mut idx = node.entry_head;
                while idx != LIVE_NONE {
                    if let Some(parent) = cached[idx as usize].parent_slot() {
                        let ancestor = &mut self.nodes[parent as usize];
                        if ancestor.flags & flags != flags {
                            ancestor.flags |= flags;
                            self.active_roots.push(parent as u16);
                        }
                    }
                    idx = self.next_same_slot[idx as usize];
                }
            }
        }

        self.last_max_dense_slot = max_dense_slot;
        true
    }

    #[inline]
    fn dense_slot_blocked(&self, slot: i64) -> bool {
        let Ok(slot_idx) = usize::try_from(slot) else {
            return true;
        };
        if slot_idx >= self.nodes.len() {
            return false;
        }
        let node = &self.nodes[slot_idx];
        node.gen == self.gen_cur && (node.flags & (LIVE_FLAG_ACTIVE | LIVE_FLAG_P2P)) != 0
    }

    #[inline]
    fn dense_slot_demote_blocked(&self, slot: i64, excluded_gen: u32) -> bool {
        let Ok(slot_idx) = usize::try_from(slot) else {
            return true;
        };
        if slot_idx >= self.nodes.len() {
            return false;
        }
        let node = &self.nodes[slot_idx];
        node.gen == self.gen_cur
            && (node.visit_gen == excluded_gen
                || (node.flags & (LIVE_FLAG_ACTIVE | LIVE_FLAG_P2P | LIVE_FLAG_UNSETTLED_PROMO))
                    != 0)
    }

    /// Dense-graph counterpart to [`SparseSlotGraph::mark_pinned_anchor_subtrees`]:
    /// stamp each pinned continuation anchor and its ancestor slots with
    /// `excluded_gen` so `select_cold_vram_demote_actions` cannot demote a
    /// pinned chain's parent/root checkpoints to Host-VMM.
    fn mark_pinned_anchor_ancestors_dense(
        &mut self,
        cached: &VecDeque<CachedPrefix>,
        evict_ctx: &EvictionContext<'_>,
        excluded_gen: u32,
    ) {
        if !evict_ctx.has_anchor_pins() {
            return;
        }
        // The graph indexes every parent and every alias. A protected
        // descendant can reach an alias without that alias itself being pinned.
        self.subtree_slots.clear();
        for entry in cached.iter().filter(|e| evict_ctx.is_pinned(e)) {
            self.subtree_slots.push(entry.slot);
        }
        while let Some(slot) = self.subtree_slots.pop() {
            let node = &mut self.nodes[slot as usize];
            if node.visit_gen == excluded_gen {
                continue;
            }
            node.visit_gen = excluded_gen;
            let mut idx = node.entry_head;
            while idx != LIVE_NONE {
                if let Some(parent) = cached[idx as usize].parent_slot() {
                    self.subtree_slots.push(parent);
                }
                idx = self.next_same_slot[idx as usize];
            }
        }
    }

    #[inline]
    fn dense_subtree_heat(&self, slot: i64) -> Option<(u32, u64, u64)> {
        let slot_idx = usize::try_from(slot).ok()?;
        let h = self.subtree_heat.get(slot_idx)?;
        (h.gen == self.gen_cur && h.max_active_ms > 0).then_some((
            h.max_prio_no_reply,
            h.max_last_used,
            h.max_active_ms,
        ))
    }

    /// Propagate live (`last_active_ms != 0`) descendant recency, protection
    /// tier, GDSF band, and `last_used` bottom-up across the dense parent
    /// pointers once per generation so interior chain ancestors (shared roots
    /// and earlier turns of active multi-turn sessions) never score colder
    /// than their live descendant leaves.
    ///
    /// Pre-clock fixtures (`last_active_ms == 0` everywhere) skip the walk in
    /// one branch per entry, preserving exact legacy deterministic LRU order.
    fn ensure_subtree_heat_dense(
        &mut self,
        cached: &VecDeque<CachedPrefix>,
        now_ms: u64,
        evict_ctx: &EvictionContext<'_>,
    ) {
        if self.heat_gen == self.gen_cur {
            return;
        }
        self.heat_gen = self.gen_cur;
        let g = self.gen_cur;
        if self.subtree_heat.len() < self.nodes.len() {
            self.subtree_heat
                .resize(self.nodes.len(), SubtreeHeat::zeroed());
        }
        let (s0, s1) = cached.as_slices();
        for entry in s0.iter().chain(s1.iter()) {
            if entry.poisoned || entry.slot < 0 {
                continue;
            }
            let Some(p_slot) = entry.parent_slot() else {
                continue;
            };
            let existing = self.dense_subtree_heat(entry.slot);
            let eff_active_ms = entry
                .last_active_ms
                .max(existing.map_or(0, |(_, _, am)| am));
            if eff_active_ms == 0 {
                continue;
            }
            let Ok(mut cur) = usize::try_from(p_slot) else {
                continue;
            };
            let (_, tier, active, gdsf, own_last_used, _, _) =
                idle_victim_rank_with_effective_active(entry, eff_active_ms, now_ms, evict_ctx);
            let mut prop_prio = pack_idle_victim_priority(false, tier, active, gdsf);
            let mut prop_last_used = own_last_used;
            if let Some((desc_prio, desc_last_used, _)) = existing {
                prop_prio = prop_prio.max(desc_prio);
                prop_last_used = prop_last_used.max(desc_last_used);
            }
            while cur < self.nodes.len() && self.nodes[cur].gen == g {
                let h = &mut self.subtree_heat[cur];
                if h.gen != g {
                    *h = SubtreeHeat {
                        gen: g,
                        max_prio_no_reply: 0,
                        max_last_used: 0,
                        max_active_ms: 0,
                    };
                }
                if prop_prio <= h.max_prio_no_reply
                    && prop_last_used <= h.max_last_used
                    && eff_active_ms <= h.max_active_ms
                {
                    break;
                }
                h.max_prio_no_reply = h.max_prio_no_reply.max(prop_prio);
                h.max_last_used = h.max_last_used.max(prop_last_used);
                h.max_active_ms = h.max_active_ms.max(eff_active_ms);
                let next = self.nodes[cur].parent_first;
                if next == LIVE_NO_PARENT_U16 {
                    break;
                }
                cur = next as usize;
            }
        }
    }

    /// Collect `root_slot` followed by all descendant slots in exact deque-order
    /// BFS into `self.subtree_slots` with zero allocations.
    fn collect_subtree_dense(&mut self, root_slot: usize) {
        self.subtree_slots.clear();
        let vg = self.next_visit_gen();
        let g = self.gen_cur;
        if root_slot < self.nodes.len() && self.nodes[root_slot].gen == g {
            self.nodes[root_slot].visit_gen = vg;
        }
        self.subtree_slots.push(root_slot as i64);
        let mut head = 0usize;
        while head < self.subtree_slots.len() {
            let slot = self.subtree_slots[head] as usize;
            head += 1;
            if slot >= self.nodes.len() || self.nodes[slot].gen != g {
                continue;
            }
            let mut child_entry = self.nodes[slot].child_head;
            while child_entry != LIVE_NONE {
                let kid_slot = self.entry_slot_u16[child_entry as usize] as usize;
                if self.nodes[kid_slot].visit_gen != vg {
                    self.nodes[kid_slot].visit_gen = vg;
                    self.subtree_slots.push(kid_slot as i64);
                }
                child_entry = self.next_child[child_entry as usize];
            }
        }
    }

    /// Drain the bounded top-K max-heap into `self.selected_actions` in exact
    /// ascending priority order, capping the final action to `remaining`.
    fn finalize_selected_actions(&mut self, target_tier: PageTier, mut remaining: usize) {
        self.selected_actions.clear();
        match target_tier {
            PageTier::HostVmm => {
                while let Some(item) = self.demote_heap.pop() {
                    self.selected_actions.push(LiveSelectedAction {
                        deque_idx: item.deque_idx,
                        own_offset: item.own_offset,
                        pages: item.rev_eligible_pages.0,
                    });
                }
            }
            PageTier::Vram => {
                while let Some(item) = self.promote_heap.pop() {
                    self.selected_actions.push(LiveSelectedAction {
                        deque_idx: item.deque_idx,
                        own_offset: item.own_offset,
                        pages: item.eligible_pages,
                    });
                }
            }
        }
        self.selected_actions.reverse();
        let mut keep = 0usize;
        for action in &mut self.selected_actions {
            if remaining == 0 {
                break;
            }
            let take = action.pages.min(remaining);
            action.pages = take;
            remaining -= take;
            keep += 1;
        }
        self.selected_actions.truncate(keep);
    }

    fn trim_after_wave(&mut self, cached_len: usize, used_dense: bool) {
        if used_dense {
            if self.nodes.len() > LIVE_DENSE_RETAIN_LEN
                && self.last_max_dense_slot < LIVE_DENSE_RETAIN_LEN
            {
                self.dense_small_streak = self.dense_small_streak.saturating_add(1);
                if self.dense_small_streak >= LIVE_SHRINK_STREAK {
                    self.nodes.truncate(LIVE_DENSE_RETAIN_LEN);
                    self.nodes.shrink_to_fit();
                    self.subtree_heat.truncate(LIVE_DENSE_RETAIN_LEN);
                    self.subtree_heat.shrink_to_fit();
                    self.dense_small_streak = 0;
                }
            } else {
                self.dense_small_streak = 0;
            }
        }

        if cached_len <= LIVE_ENTRY_RETAIN_CAP && self.next_child.capacity() > LIVE_ENTRY_RETAIN_CAP
        {
            self.entry_small_streak = self.entry_small_streak.saturating_add(1);
            if self.entry_small_streak >= LIVE_SHRINK_STREAK {
                self.next_child.clear();
                self.next_child.shrink_to(LIVE_ENTRY_RETAIN_CAP);
                self.next_same_slot.clear();
                self.next_same_slot.shrink_to(LIVE_ENTRY_RETAIN_CAP);
                self.entry_slot_u16.clear();
                self.entry_slot_u16.shrink_to(LIVE_ENTRY_RETAIN_CAP);
                self.active_roots.clear();
                self.active_roots.shrink_to(LIVE_ACTION_RETAIN_CAP);
                self.unsettled_promo_roots.clear();
                self.unsettled_promo_roots.shrink_to(LIVE_ACTION_RETAIN_CAP);
                self.entry_small_streak = 0;
            }
        } else {
            self.entry_small_streak = 0;
        }

        self.demote_heap.clear();
        if self.demote_heap.capacity() > LIVE_ACTION_RETAIN_CAP {
            self.demote_heap.shrink_to(LIVE_ACTION_RETAIN_CAP);
        }
        self.promote_heap.clear();
        if self.promote_heap.capacity() > LIVE_ACTION_RETAIN_CAP {
            self.promote_heap.shrink_to(LIVE_ACTION_RETAIN_CAP);
        }

        self.selected_actions.clear();
        if self.selected_actions.capacity() > LIVE_ACTION_RETAIN_CAP {
            self.selected_actions.shrink_to(LIVE_ACTION_RETAIN_CAP);
        }
        self.subtree_slots.clear();
        if self.subtree_slots.capacity() > LIVE_ACTION_RETAIN_CAP {
            self.subtree_slots.shrink_to(LIVE_ACTION_RETAIN_CAP);
        }
        self.invalidated_slots.clear();
        if self.invalidated_slots.capacity() > LIVE_ACTION_RETAIN_CAP {
            self.invalidated_slots.shrink_to(LIVE_ACTION_RETAIN_CAP);
        }
        self.demoted_slots.clear();
        if self.demoted_slots.capacity() > LIVE_ACTION_RETAIN_CAP {
            self.demoted_slots.shrink_to(LIVE_ACTION_RETAIN_CAP);
        }
        self.unsettled_demoted_slots.clear();
        if self.unsettled_demoted_slots.capacity() > LIVE_ACTION_RETAIN_CAP {
            self.unsettled_demoted_slots
                .shrink_to(LIVE_ACTION_RETAIN_CAP);
        }
        self.promoted_slots.clear();
        if self.promoted_slots.capacity() > LIVE_ACTION_RETAIN_CAP {
            self.promoted_slots.shrink_to(LIVE_ACTION_RETAIN_CAP);
        }
        self.positions.clear();
        if self.positions.capacity() > LIVE_ACTION_RETAIN_CAP {
            self.positions.shrink_to(LIVE_ACTION_RETAIN_CAP);
        }
        self.swaps.clear();
        if self.swaps.capacity() > LIVE_ACTION_RETAIN_CAP {
            self.swaps.shrink_to(LIVE_ACTION_RETAIN_CAP);
        }
    }
}

thread_local! {
    static VMM_LIVE_SCRATCH: RefCell<VmmLiveScratch> = const { RefCell::new(VmmLiveScratch::new()) };
}

#[inline]
fn with_live_scratch<R>(f: impl FnOnce(&mut VmmLiveScratch) -> R) -> R {
    VMM_LIVE_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut fallback = VmmLiveScratch::new();
            f(&mut fallback)
        }
    })
}

/// Sparse rings usually have one record per slot and one continuation
/// per turn. Only aliases and forks need a separate allocation.
enum SlotBucket<T> {
    One(T),
    Many(Vec<T>),
}

impl<T: Copy> SlotBucket<T> {
    fn push(&mut self, value: T) {
        match self {
            Self::One(first) => *self = Self::Many(vec![*first, value]),
            Self::Many(values) => values.push(value),
        }
    }
}

impl<'a, T> IntoIterator for &'a SlotBucket<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        match self {
            SlotBucket::One(value) => std::slice::from_ref(value).iter(),
            SlotBucket::Many(values) => values.iter(),
        }
    }
}

/// Sparse fallback slot graph used only when a cached slot or parent slot falls
/// outside `0..LIVE_DENSE_SLOT_LIMIT`.
struct SparseSlotGraph {
    active_subtrees: HashSet<i64, SeededU64BuildHasher>,
    unsettled_promo_subtrees: HashSet<i64, SeededU64BuildHasher>,
    p2p_pinned_subtrees: HashSet<i64, SeededU64BuildHasher>,
    pinned_anchor_subtrees: HashSet<i64, SeededU64BuildHasher>,
    parent_first: HashMap<i64, Option<i64>, SeededU64BuildHasher>,
    children: HashMap<i64, SlotBucket<i64>, SeededU64BuildHasher>,
    entries_by_slot: HashMap<i64, SlotBucket<usize>, SeededU64BuildHasher>,
    subtree_heat_ready: bool,
    subtree_heat: HashMap<i64, (u32, u64, u64), SeededU64BuildHasher>,
}

impl SparseSlotGraph {
    fn build(
        cached: &VecDeque<CachedPrefix>,
        dm: Option<&DualModeWorldState>,
        rank: usize,
        host_prepark_slot: Option<i64>,
        runtime: &VmmTierRuntime,
    ) -> Self {
        let pinned_rows: Vec<usize> = dm.map_or_else(Vec::new, |dm_ref| {
            dm_ref.pinned_parked_snapshot_rows_for_rank(rank)
        });
        let has_p2p_pins = !pinned_rows.is_empty();
        let has_unsettled_promos = runtime.has_unsettled_promotions();
        let cap = cached.len();
        let mut parent_first: HashMap<i64, Option<i64>, SeededU64BuildHasher> =
            HashMap::with_capacity_and_hasher(cap, SeededU64BuildHasher::default());
        let mut parent_last: HashMap<i64, Option<i64>, SeededU64BuildHasher> = if has_p2p_pins {
            HashMap::with_capacity_and_hasher(cap, SeededU64BuildHasher::default())
        } else {
            HashMap::with_hasher(SeededU64BuildHasher::default())
        };
        let mut children: HashMap<i64, SlotBucket<i64>, SeededU64BuildHasher> =
            HashMap::with_hasher(SeededU64BuildHasher::default());
        let mut entries_by_slot: HashMap<i64, SlotBucket<usize>, SeededU64BuildHasher> =
            HashMap::with_capacity_and_hasher(cap, SeededU64BuildHasher::default());
        let mut active_roots: Vec<i64> = Vec::new();
        let mut unsettled_promo_roots: Vec<i64> = Vec::new();

        let (s0, s1) = cached.as_slices();
        for (idx, entry) in s0.iter().chain(s1.iter()).enumerate() {
            let parent = entry.parent_slot();
            parent_first.entry(entry.slot).or_insert(parent);
            if has_p2p_pins {
                parent_last.insert(entry.slot, parent);
            }
            if let Some(p) = parent {
                children
                    .entry(p)
                    .and_modify(|kids| kids.push(entry.slot))
                    .or_insert(SlotBucket::One(entry.slot));
            }
            entries_by_slot
                .entry(entry.slot)
                .and_modify(|entries| entries.push(idx))
                .or_insert(SlotBucket::One(idx));
            if entry.in_use
                || entry.shared_readers > 0
                || entry.row_reuse_inflight
                || host_prepark_slot == Some(entry.slot)
            {
                active_roots.push(entry.slot);
            }
            if has_unsettled_promos && runtime.is_slot_promotion_unsettled(entry.slot) {
                unsettled_promo_roots.push(entry.slot);
            }
        }

        let mut active_subtrees: HashSet<i64, SeededU64BuildHasher> =
            HashSet::with_hasher(SeededU64BuildHasher::default());
        for &root in &active_roots {
            let mut cur = Some(root);
            while let Some(slot) = cur {
                if !active_subtrees.insert(slot) {
                    break;
                }
                cur = parent_first.get(&slot).copied().flatten();
            }
        }

        let mut unsettled_promo_subtrees: HashSet<i64, SeededU64BuildHasher> =
            HashSet::with_hasher(SeededU64BuildHasher::default());
        for root in unsettled_promo_roots {
            let mut cur = Some(root);
            while let Some(slot) = cur {
                if !unsettled_promo_subtrees.insert(slot) {
                    break;
                }
                cur = parent_first.get(&slot).copied().flatten();
            }
        }

        let mut p2p_pinned_subtrees: HashSet<i64, SeededU64BuildHasher> =
            HashSet::with_hasher(SeededU64BuildHasher::default());
        if has_p2p_pins {
            for row in pinned_rows {
                let Ok(row_slot) = i64::try_from(row) else {
                    continue;
                };
                // Match the per-entry loop this replaces: a pinned snapshot row
                // with no resident cached entry marks nothing in the sparse graph.
                if !entries_by_slot.contains_key(&row_slot)
                    || p2p_pinned_subtrees.contains(&row_slot)
                {
                    continue;
                }
                let mut cur = Some(row_slot);
                while let Some(slot) = cur {
                    if !p2p_pinned_subtrees.insert(slot) {
                        break;
                    }
                    cur = parent_last.get(&slot).copied().flatten();
                }
            }
        }

        if entries_by_slot.len() < cached.len() {
            for protected in [
                &mut active_subtrees,
                &mut unsettled_promo_subtrees,
                &mut p2p_pinned_subtrees,
            ] {
                active_roots.clear();
                active_roots.extend(
                    protected.iter().copied().filter(|slot| {
                        matches!(entries_by_slot.get(slot), Some(SlotBucket::Many(_)))
                    }),
                );
                while let Some(slot) = active_roots.pop() {
                    if let Some(entries) = entries_by_slot.get(&slot) {
                        for &idx in entries {
                            if let Some(parent) = cached[idx].parent_slot() {
                                if protected.insert(parent) {
                                    active_roots.push(parent);
                                }
                            }
                        }
                    }
                }
            }
        }

        Self {
            active_subtrees,
            unsettled_promo_subtrees,
            p2p_pinned_subtrees,
            pinned_anchor_subtrees: HashSet::with_hasher(SeededU64BuildHasher::default()),
            parent_first,
            children,
            entries_by_slot,
            subtree_heat_ready: false,
            subtree_heat: HashMap::with_hasher(SeededU64BuildHasher::default()),
        }
    }

    #[inline]
    fn is_blocked(&self, slot: i64) -> bool {
        self.active_subtrees.contains(&slot) || self.p2p_pinned_subtrees.contains(&slot)
    }

    #[inline]
    fn is_demote_blocked(&self, slot: i64) -> bool {
        self.is_blocked(slot)
            || self.unsettled_promo_subtrees.contains(&slot)
            || self.pinned_anchor_subtrees.contains(&slot)
    }

    /// Mark every pinned continuation anchor and its ancestor slots so cold
    /// VRAM demotion keeps a pinned chain's parent checkpoints resident too. A
    /// pinned child's logical page table names its ancestors' pages, and the
    /// #2658 contract promises matching entries *and* ancestors stay protected
    /// until unpinned or TTL-expired (host-VMM eviction already propagates
    /// `blocked` upward the same way).
    fn mark_pinned_anchor_subtrees(
        &mut self,
        cached: &VecDeque<CachedPrefix>,
        evict_ctx: &EvictionContext<'_>,
        pending: &mut Vec<i64>,
    ) {
        self.pinned_anchor_subtrees.clear();
        pending.clear();
        if !evict_ctx.has_anchor_pins() {
            return;
        }
        pending.extend(
            cached
                .iter()
                .filter(|e| evict_ctx.is_pinned(e))
                .map(|e| e.slot),
        );
        while let Some(slot) = pending.pop() {
            if !self.pinned_anchor_subtrees.insert(slot) {
                continue;
            }
            if let Some(entries) = self.entries_by_slot.get(&slot) {
                pending.extend(
                    entries
                        .into_iter()
                        .filter_map(|&idx| cached[idx].parent_slot()),
                );
            }
        }
    }

    #[inline]
    fn subtree_heat(&self, slot: i64) -> Option<(u32, u64, u64)> {
        self.subtree_heat
            .get(&slot)
            .copied()
            .filter(|&(_, _, am)| am > 0)
    }

    /// Sparse-graph counterpart to [`VmmLiveScratch::ensure_subtree_heat_dense`].
    fn ensure_subtree_heat(
        &mut self,
        cached: &VecDeque<CachedPrefix>,
        now_ms: u64,
        evict_ctx: &EvictionContext<'_>,
    ) {
        if self.subtree_heat_ready {
            return;
        }
        self.subtree_heat_ready = true;
        let (s0, s1) = cached.as_slices();
        for entry in s0.iter().chain(s1.iter()) {
            if entry.poisoned || entry.slot < 0 {
                continue;
            }
            let Some(p_slot) = entry.parent_slot() else {
                continue;
            };
            let existing = self.subtree_heat(entry.slot);
            let eff_active_ms = entry
                .last_active_ms
                .max(existing.map_or(0, |(_, _, am)| am));
            if eff_active_ms == 0 {
                continue;
            }
            let (_, tier, active, gdsf, own_last_used, _, _) =
                idle_victim_rank_with_effective_active(entry, eff_active_ms, now_ms, evict_ctx);
            let mut prop_prio = pack_idle_victim_priority(false, tier, active, gdsf);
            let mut prop_last_used = own_last_used;
            if let Some((desc_prio, desc_last_used, _)) = existing {
                prop_prio = prop_prio.max(desc_prio);
                prop_last_used = prop_last_used.max(desc_last_used);
            }
            let mut cur = Some(p_slot);
            while let Some(slot) = cur {
                let h = self.subtree_heat.entry(slot).or_insert((0, 0, 0));
                if prop_prio <= h.0 && prop_last_used <= h.1 && eff_active_ms <= h.2 {
                    break;
                }
                h.0 = h.0.max(prop_prio);
                h.1 = h.1.max(prop_last_used);
                h.2 = h.2.max(eff_active_ms);
                cur = self.parent_first.get(&slot).copied().flatten();
            }
        }
    }

    fn collect_subtree(&self, root_slot: i64, out: &mut Vec<i64>) {
        out.clear();
        out.push(root_slot);
        let mut visited: HashSet<i64, SeededU64BuildHasher> =
            HashSet::with_hasher(SeededU64BuildHasher::default());
        let mut head = 0usize;
        while head < out.len() {
            let slot = out[head];
            head += 1;
            if let Some(kids) = self.children.get(&slot) {
                // Root is already in the output. Exclude it explicitly so
                // a leaf walk never allocates a visited table.
                for &kid in kids {
                    if kid != root_slot && visited.insert(kid) {
                        out.push(kid);
                    }
                }
            }
        }
    }
}

// Tier counts establish how many pages can move, not whether the cached
// logical tail still names the lease. Never migrate a stale or truncated row.
#[inline]
fn aligned_lease_tail(owned: &[u64], tail: &[i32]) -> bool {
    owned.len() == tail.len()
        && owned
            .iter()
            .zip(tail)
            .all(|(&pid, &logical)| i32::try_from(pid).ok() == Some(logical))
}

#[inline]
fn apply_swaps_to_entry(entry: &mut CachedPrefix, swaps: &[(usize, i32, i32)]) -> bool {
    let mut touched = false;
    for &(logical_idx, old_i32, new_i32) in swaps {
        if let Some(slot_pid) = entry.pages.get_mut(logical_idx) {
            if *slot_pid == old_i32 {
                *slot_pid = new_i32;
                if logical_idx == 0 {
                    entry.page_base = i64::from(new_i32);
                }
                touched = true;
            }
        }
    }
    touched
}

/// Maximum PCIe H2D bytes promoted in one on-demand prefix-hit chain burst
/// (`2 GiB` covers `~2.4M` DeepSeek V4.1 tokens — `~18,850` pages at
/// `113,920 B/page` — in a single async copy while still bounded by available
/// GDDR7 VRAM headroom/swap budget).
///
/// Completed 152-cell re-soak telemetry (`7d1f4730`, `dsv41-receipts e4726459`)
/// showed `39.5%` of resident agent sessions (`1,028 / 2,604`, max `815k`
/// tokens = `725 MiB`) exceeding the prior `256 MiB` (`301k`-token) cap;
/// truncating promotion left up to `469 MiB` of recent KV/DSA-index pages on
/// PCIe, spiking 1-lane prefill to `1.0–2.7 s` and Wide decode to `220–273 ms`.
const HIT_PROMOTE_MAX_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Host-NUMA VMM L2 occupancy high watermark (`95%`) at which wave-boundary
/// maintenance proactively evicts the coldest idle `HostVmm` chains so L2
/// never saturates at `100%` (`host_vmm_free == 0`) and stalls VRAM demotions.
const HOST_VMM_EVICT_HIGH_WATER_BPS: u16 = 9_500;
/// Host-NUMA VMM L2 occupancy target (`92%`) restored whenever proactive L2
/// eviction fires, keeping an `8%` free L2 cushion (hysteresis band).
const HOST_VMM_EVICT_TARGET_BPS: u16 = 9_200;

/// Result of one wave-boundary live VMM tier maintenance turn.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct VmmLiveMaintenanceReport {
    pub(crate) retired_leases: usize,
    pub(crate) entries_migrated: usize,
    pub(crate) pages_demoted: usize,
    pub(crate) pages_promoted: usize,
    pub(crate) descendants_updated: usize,
    pub(crate) skipped_p2p_pinned: usize,
    pub(crate) evicted_host_vmm_entries: usize,
    pub(crate) updated_target_idx: Option<usize>,
    pub(crate) compute_stream_fenced: bool,
    pub(crate) pcie_bytes: u64,
    pub(crate) gddr7_d2d_bytes: u64,
}

impl Serving {
    /// Lock-free telemetry handle for the active [`VmmTierRuntime`], or `None`
    /// on single-tier pure-VRAM boots.
    #[must_use]
    pub(in crate::serve) fn vmm_tier_metrics_handle(&self) -> Option<Arc<VmmTierMetrics>> {
        self.s
            .session
            .as_ref()
            .and_then(|s| s.vmm_runtime.as_ref())
            .map(VmmTierRuntime::metrics)
    }

    /// Exclusive upper bound on GDDR7 VRAM physical page IDs when a Two-Tier
    /// Host-NUMA VMM KV pool is active (`None` on pure-VRAM boots).
    #[inline]
    #[must_use]
    pub(in crate::serve) fn vmm_vram_page_limit(&self) -> Option<u32> {
        let pool = self.kv_pool.as_ref().filter(|p| p.has_host_vmm_tier())?;
        u32::try_from(pool.vram_boundary()).ok()
    }

    /// Monotonic count of committed async VMM tier migrations whose physical
    /// page IDs actually moved in `CachedPrefix::pages` (`0` on pure-VRAM boots).
    #[must_use]
    pub(in crate::serve) fn vmm_page_swap_epoch(&self) -> u64 {
        self.s
            .session
            .as_ref()
            .and_then(|s| s.vmm_runtime.as_ref())
            .map_or(0, VmmTierRuntime::page_swap_epoch)
    }

    /// Monotonic count of committed async VMM tier migrations plus
    /// partial-retire parked-checkpoint resyncs on this rank (`0` on pure-VRAM
    /// boots or before the first migration/resync).
    #[must_use]
    pub(in crate::serve) fn vmm_migration_epoch(&self) -> u64 {
        self.s
            .session
            .as_ref()
            .and_then(|s| s.vmm_runtime.as_ref())
            .map_or(0, VmmTierRuntime::migration_epoch)
    }

    /// Transfer unsettled VMM promotion and demotion tracking when
    /// `snapshot_overflow` rekeys physical state-pool row `old_slot` onto
    /// virtual slot `new_slot`.
    #[inline]
    pub(in crate::serve) fn rekey_vmm_unsettled_slot(&mut self, old_slot: i64, new_slot: i64) {
        #[cfg(test)]
        if let Some(rt) = self.s.test_vmm_runtime.as_mut() {
            rt.rekey_unsettled_slot(old_slot, new_slot);
            return;
        }
        if let Some(rt) = self.s.session.as_mut().and_then(|s| s.vmm_runtime.as_mut()) {
            rt.rekey_unsettled_slot(old_slot, new_slot);
        }
    }

    /// O(1) check whether any async Host-VMM -> VRAM promotion is currently
    /// unsettled on this rank's copy stream (`false` on pure-VRAM boots).
    #[inline]
    #[must_use]
    pub(in crate::serve) fn has_unsettled_vmm_promotions(&self) -> bool {
        #[cfg(test)]
        if let Some(rt) = self.s.test_vmm_runtime.as_ref() {
            return rt.has_unsettled_promotions();
        }
        self.s
            .session
            .as_ref()
            .and_then(|s| s.vmm_runtime.as_ref())
            .is_some_and(VmmTierRuntime::has_unsettled_promotions)
    }

    /// O(1) count of resident slots currently covered by an unsettled async
    /// Host-VMM -> VRAM promotion (`0` on pure-VRAM boots).
    #[inline]
    #[must_use]
    pub(in crate::serve) fn vmm_unsettled_promoted_slot_count(&self) -> usize {
        #[cfg(test)]
        if let Some(rt) = self.s.test_vmm_runtime.as_ref() {
            return rt.unsettled_promoted_slot_count();
        }
        self.s
            .session
            .as_ref()
            .and_then(|s| s.vmm_runtime.as_ref())
            .map_or(0, VmmTierRuntime::unsettled_promoted_slot_count)
    }

    /// Check whether `target_deque_idx` or any resident ancestor in its chain
    /// currently has an unsettled async Host-VMM -> VRAM promotion on
    /// `copy_stream`. Exits in one branch (`false`) when no promotion is
    /// unsettled.
    #[inline]
    #[must_use]
    pub(in crate::serve) fn cached_chain_has_unsettled_vmm_promotion(
        &self,
        target_deque_idx: usize,
    ) -> bool {
        if !self.has_unsettled_vmm_promotions() {
            return false;
        }
        #[cfg(test)]
        if let Some(rt) = self.s.test_vmm_runtime.as_ref() {
            return self.cached_chain_slots_any(target_deque_idx, |slot| {
                rt.is_slot_promotion_unsettled(slot)
            });
        }
        let Some(rt) = self.s.session.as_ref().and_then(|s| s.vmm_runtime.as_ref()) else {
            return false;
        };
        self.cached_chain_slots_any(target_deque_idx, |slot| {
            rt.is_slot_promotion_unsettled(slot)
        })
    }

    /// Pre-admission non-blocking retirement poll (`cuEventQuery`): retires any
    /// already-completed async VMM D2H demotions and H2D promotions from prior
    /// GPU waves, returning displaced leases to `PagePool` and republishing
    /// settled Wide P2P promotions without queuing new demotions ahead of
    /// admission. Exits in one branch on pure-VRAM boots.
    pub(in crate::serve) fn poll_vmm_retirements(&mut self) {
        if self.context_dead || self.abandoned_launch {
            return;
        }
        let Some(pool) = self
            .kv_pool
            .as_ref()
            .filter(|p| p.has_host_vmm_tier())
            .cloned()
        else {
            return;
        };
        #[cfg(test)]
        if let Some(mut runtime) = self.s.test_vmm_runtime.take() {
            let resync_before = runtime.parked_resync_epoch();
            if let Some(probe) = self.s.test_vmm_backend.clone() {
                let mut guard = probe.borrow_mut();
                let mut dyn_backend: &mut dyn VmmCopyBackend = &mut *guard;
                let _ = runtime.poll_retirements(&mut dyn_backend);
            } else if let Some(cuda) = runtime.cuda_handle() {
                let mut backend = CudaVmmCopyBackend::new(&cuda);
                let _ = runtime.poll_retirements(&mut backend);
            }
            runtime.metrics().record_tier_stats(pool.tier_stats());
            if runtime.parked_resync_epoch() != resync_before {
                self.sync_wide_parked_after_vmm_maintenance(&runtime, runtime.migration_epoch());
            }
            self.s.test_vmm_runtime = Some(runtime);
            return;
        }
        let Some(mut runtime) = self.s.session.as_mut().and_then(|s| s.vmm_runtime.take()) else {
            return;
        };
        let resync_before = runtime.parked_resync_epoch();
        if let Some(cuda) = runtime.cuda_handle() {
            let mut backend = CudaVmmCopyBackend::new(&cuda);
            if let Err(err) = runtime.poll_retirements(&mut backend) {
                serve_err!("[  warn  ] VMM tier. pre-admit retirement poll failed: {err:#}");
            }
        }
        runtime.metrics().record_tier_stats(pool.tier_stats());
        if runtime.parked_resync_epoch() != resync_before {
            self.sync_wide_parked_after_vmm_maintenance(&runtime, runtime.migration_epoch());
        }
        if let Some(session) = self.s.session.as_mut() {
            session.vmm_runtime = Some(runtime);
        }
    }

    /// Settle all unsettled async Host-VMM -> VRAM promotions on this rank's
    /// `vmm_copy_stream` before a cross-rank barrier releases sibling GPUs to
    /// issue BAR1 `cuMemcpyPeerAsync` on their own CUDA streams (`NarrowJoin`,
    /// `StartWideToNarrowMirror`, `CommitWideToNarrow`, `wide_rebalance`,
    /// `dcp_sharded`).
    ///
    /// Fast paths:
    /// - Returns `Ok(())` in one branch when no promotion is unsettled.
    /// - Uses a non-blocking `cuEventQuery` poll before blocking on
    ///   `cuEventSynchronize` and leaves any trailing demotions running async.
    pub(in crate::serve) fn settle_vmm_promotions_for_peer_read(&mut self) -> anyhow::Result<()> {
        if self.context_dead || self.abandoned_launch || !self.has_unsettled_vmm_promotions() {
            return Ok(());
        }
        let Some(mut runtime) = self.s.session.as_mut().and_then(|s| s.vmm_runtime.take()) else {
            return Ok(());
        };
        let res = if let Some(cuda) = runtime.cuda_handle() {
            let mut backend = CudaVmmCopyBackend::new(&cuda);
            self.settle_vmm_promotions_for_peer_read_with(&mut runtime, &mut backend)
                .map(|_| ())
        } else {
            Ok(())
        };
        if let Some(session) = self.s.session.as_mut() {
            session.vmm_runtime = Some(runtime);
        }
        res
    }

    /// Cross-GPU BAR1 fence right before `DualModeWorldState::agree_step`:
    /// settles unsettled VMM promotions only when this rank's report advertises
    /// VRAM pages that sibling GPUs may P2P-read (`NarrowJoin` or
    /// `Wide -> Narrow` mirror) AND at least one of those pages is an exact
    /// destination written by an unsettled promoted cached-prefix entry,
    /// aborting the world cleanly on driver failure.
    pub(in crate::serve) fn settle_vmm_promotions_for_dual_mode_report(
        &mut self,
        report: &crate::dual_mode::live::DualModeRankReport,
        world: &crate::rank_group::RankWorld,
    ) -> anyhow::Result<()> {
        if self.vmm_report_requires_promotion_peer_read_fence(report) {
            self.settle_vmm_promotions_for_peer_read()
                .inspect_err(|e| {
                    world.abort_in_wave(
                        self.rank,
                        self.generation,
                        format!("vmm promotion peer-read fence: {e:#}"),
                    );
                })?;
        }
        Ok(())
    }

    /// Whether `report` requires settling unsettled Host-VMM -> VRAM
    /// promotions before a cross-rank BAR1 peer read.
    ///
    /// The report advertises cross-rank BAR1-readable KV pages only through
    /// `DualModeLaneReport::page_ids` and
    /// `NarrowJoinAnnouncement::owner_local_prefix_pages`. An in-flight
    /// promotion of an idle cached prefix whose pages appear in neither field
    /// cannot be read by a sibling rank on this step, so blocking the host on
    /// `cuEventSynchronize` for it is unnecessary wave-boundary work.
    ///
    /// Exact destination page ids are captured on each in-flight promotion
    /// event at enqueue, so no `Serving::cached` slot/alias scan is needed and
    /// stale slot reuse cannot hide a promoted page.
    ///
    /// Fails closed (`true`): if any unsettled promotion lacks exact
    /// destination page evidence or a permanently unsettled `event_sync`
    /// taint exists, the report cannot be proven disjoint from that promotion
    /// DMA and the caller must settle every promotion. When the report
    /// advertises no pages at all, returns `false` before allocating any
    /// snapshot, matching the prior empty-report fast path.
    pub(in crate::serve) fn vmm_report_requires_promotion_peer_read_fence(
        &self,
        report: &crate::dual_mode::live::DualModeRankReport,
    ) -> bool {
        let report_has_pages = report.lanes.iter().any(|lane| !lane.page_ids.is_empty())
            || report
                .new_joins
                .iter()
                .any(|join| !join.owner_local_prefix_pages.is_empty());
        if !report_has_pages || !self.has_unsettled_vmm_promotions() {
            return false;
        }
        let (promoted_pages, complete) = self.unsettled_promoted_page_ids_snapshot();
        if !complete || promoted_pages.is_empty() {
            return true;
        }
        Self::report_references_promoted_pages(&promoted_pages, report)
    }

    /// Snapshot of exact unsettled promoted destination page ids visible to
    /// this serving rank (the injected test runtime in unit tests, otherwise
    /// the attached [`VmmTierRuntime`]).
    fn unsettled_promoted_page_ids_snapshot(&self) -> (std::borrow::Cow<'_, [u32]>, bool) {
        #[cfg(test)]
        if let Some(rt) = self.s.test_vmm_runtime.as_ref() {
            return rt.unsettled_promoted_page_ids();
        }
        self.s
            .session
            .as_ref()
            .and_then(|s| s.vmm_runtime.as_ref())
            .map_or_else(
                || (std::borrow::Cow::Borrowed(&[] as &[u32]), true),
                VmmTierRuntime::unsettled_promoted_page_ids,
            )
    }

    /// Whether any report lane or new join advertises one of `promoted_pages`.
    /// `promoted_pages` is sorted and deduplicated by the queue snapshot.
    fn report_references_promoted_pages(
        promoted_pages: &[u32],
        report: &crate::dual_mode::live::DualModeRankReport,
    ) -> bool {
        if promoted_pages.is_empty() {
            return false;
        }
        let contains = |pid: u32| promoted_pages.binary_search(&pid).is_ok();
        report
            .lanes
            .iter()
            .any(|lane| lane.page_ids.iter().any(|&pid| contains(pid)))
            || report.new_joins.iter().any(|join| {
                join.owner_local_prefix_pages
                    .iter()
                    .any(|&pid| contains(pid))
            })
    }

    /// Backend-generic core of [`Self::settle_vmm_promotions_for_peer_read`]
    /// for deterministic CPU testing.
    pub(crate) fn settle_vmm_promotions_for_peer_read_with<B: VmmCopyBackend>(
        &mut self,
        runtime: &mut VmmTierRuntime,
        backend: &mut B,
    ) -> anyhow::Result<usize> {
        if !runtime.has_unsettled_promotions() {
            return Ok(0);
        }
        let epoch_before = runtime.migration_epoch();
        let res = runtime.drain_unsettled_promotions(backend);
        if let Some(pool) = self.kv_pool.as_ref().filter(|p| p.has_host_vmm_tier()) {
            runtime.metrics().record_tier_stats(pool.tier_stats());
        }
        let epoch_after = runtime.migration_epoch();
        if epoch_after != epoch_before {
            self.sync_wide_parked_after_vmm_maintenance(runtime, epoch_after);
        }
        res
    }

    /// Issue a GPU-only `cuStreamWaitEvent(self.stream, latest_copy_event)` so
    /// `compute_stream` waits for any in-flight `copy_stream` transfer before
    /// reading/overwriting migrated pages (falling back to synchronous
    /// `drain_all` if the driver rejects the stream wait, and to a blocking
    /// `stream_sync(copy_stream)` if that event-sync drain also fails).
    fn fence_compute_stream_for_vmm<B: VmmCopyBackend>(
        &self,
        runtime: &mut VmmTierRuntime,
        backend: &mut B,
        report: &mut VmmLiveMaintenanceReport,
    ) {
        match runtime.fence_compute_stream(self.stream, backend) {
            Ok(Some(_)) => report.compute_stream_fenced = true,
            Ok(None) => {}
            Err(err) => {
                serve_err!(
                    "[  warn  ] VMM tier. compute-stream event fence failed ({err:#}); \
                     draining copy stream synchronously for safety"
                );
                if runtime.drain_all(backend).is_err() {
                    if let Err(sync_err) = backend.stream_sync(runtime.copy_stream()) {
                        serve_err!(
                            "[  warn  ] VMM tier. compute-stream fence fallback stream_sync \
                             failed ({sync_err:#}); migrated pages may still have active DMA"
                        );
                    }
                }
                report.compute_stream_fenced = true;
            }
        }
    }

    /// Issue a targeted GPU-only `cuStreamWaitEvent(self.stream, event)` ONLY
    /// when one of `slots` has an unsettled `copy_stream` demotion not yet
    /// fenced on `self.stream` (ordering behind that slot's specific demotion
    /// event rather than unrelated newer demotions; falling back to synchronous
    /// copy-stream drain on driver error or permanent demotion taint).
    fn fence_compute_stream_for_vmm_demoted_slots<B: VmmCopyBackend>(
        &self,
        runtime: &mut VmmTierRuntime,
        slots: &[i64],
        backend: &mut B,
        report: &mut VmmLiveMaintenanceReport,
    ) {
        match runtime.fence_compute_stream_for_demoted_slots(self.stream, slots, backend) {
            Ok(Some(_)) => report.compute_stream_fenced = true,
            Ok(None) => {}
            Err(err) => {
                serve_err!(
                    "[  warn  ] VMM tier. targeted compute-stream demotion fence failed ({err:#}); \
                     draining copy stream synchronously for safety"
                );
                let _ = runtime.drain_all(backend);
                if runtime.has_permanently_unsettled_demotions() {
                    let _ = backend.stream_sync(runtime.copy_stream());
                }
                report.compute_stream_fenced = true;
            }
        }
    }

    /// Issue a targeted GPU-only `cuStreamWaitEvent(self.stream, event)` ONLY
    /// when one of `slots` has an unsettled `copy_stream` promotion not yet
    /// fenced on `self.stream` (ordering behind that slot's specific promotion
    /// event rather than unrelated newer copies; falling back to synchronous
    /// copy-stream drain on driver error or permanent promotion taint).
    fn fence_compute_stream_for_vmm_promoted_slots<B: VmmCopyBackend>(
        &self,
        runtime: &mut VmmTierRuntime,
        slots: &[i64],
        backend: &mut B,
        report: &mut VmmLiveMaintenanceReport,
    ) {
        match runtime.fence_compute_stream_for_promoted_slots(self.stream, slots, backend) {
            Ok(Some(_)) => report.compute_stream_fenced = true,
            Ok(None) => {}
            Err(err) => {
                serve_err!(
                    "[  warn  ] VMM tier. targeted compute-stream promotion fence failed ({err:#}); \
                     draining copy stream synchronously for safety"
                );
                let _ = runtime.drain_all(backend);
                if runtime.has_permanently_unsettled_promotions() {
                    let _ = backend.stream_sync(runtime.copy_stream());
                }
                report.compute_stream_fenced = true;
            }
        }
    }

    /// Issue a GPU-only `cuStreamWaitEvent(self.stream, latest_demote_event)`
    /// for standalone `HostVmm` [`PageLease`] releases carrying no cached slot
    /// ID (falling back to synchronous copy-stream drain on driver error or
    /// permanent demotion taint).
    fn fence_compute_stream_for_vmm_demotions<B: VmmCopyBackend>(
        &self,
        runtime: &mut VmmTierRuntime,
        backend: &mut B,
        report: &mut VmmLiveMaintenanceReport,
    ) {
        match runtime.fence_compute_stream_for_demotions(self.stream, backend) {
            Ok(Some(_)) => report.compute_stream_fenced = true,
            Ok(None) => {}
            Err(err) => {
                serve_err!(
                    "[  warn  ] VMM tier. compute-stream demotion fence failed ({err:#}); \
                     draining copy stream synchronously for safety"
                );
                let _ = runtime.drain_all(backend);
                if runtime.has_permanently_unsettled_demotions() {
                    let _ = backend.stream_sync(runtime.copy_stream());
                }
                report.compute_stream_fenced = true;
            }
        }
    }

    #[inline]
    fn has_unsettled_vmm_demotions(&self) -> bool {
        #[cfg(test)]
        if let Some(rt) = self.s.test_vmm_runtime.as_ref() {
            return rt.has_unsettled_demotions();
        }
        self.s
            .session
            .as_ref()
            .and_then(|s| s.vmm_runtime.as_ref())
            .is_some_and(VmmTierRuntime::has_unsettled_demotions)
    }

    #[inline]
    pub(in crate::serve) fn slot_has_unsettled_vmm_copy(&self, slot: i64) -> bool {
        #[cfg(test)]
        if let Some(rt) = self.s.test_vmm_runtime.as_ref() {
            return (rt.has_unsettled_demotions() || rt.has_unsettled_promotions())
                && (rt.is_slot_demotion_unsettled(slot) || rt.is_slot_promotion_unsettled(slot));
        }
        let Some(rt) = self.s.session.as_ref().and_then(|s| s.vmm_runtime.as_ref()) else {
            return false;
        };
        (rt.has_unsettled_demotions() || rt.has_unsettled_promotions())
            && (rt.is_slot_demotion_unsettled(slot) || rt.is_slot_promotion_unsettled(slot))
    }

    fn entries_have_unsettled_vmm_copy(&self, entries: &[CachedPrefix]) -> bool {
        #[cfg(test)]
        if let Some(rt) = self.s.test_vmm_runtime.as_ref() {
            return (rt.has_unsettled_demotions() || rt.has_unsettled_promotions())
                && entries.iter().any(|entry| {
                    rt.is_slot_demotion_unsettled(entry.slot)
                        || rt.is_slot_promotion_unsettled(entry.slot)
                });
        }
        let Some(rt) = self.s.session.as_ref().and_then(|s| s.vmm_runtime.as_ref()) else {
            return false;
        };
        (rt.has_unsettled_demotions() || rt.has_unsettled_promotions())
            && entries.iter().any(|entry| {
                rt.is_slot_demotion_unsettled(entry.slot)
                    || rt.is_slot_promotion_unsettled(entry.slot)
            })
    }

    #[inline]
    pub(in crate::serve) fn vmm_in_flight_displaced_vram_pages(&self) -> usize {
        #[cfg(test)]
        if let Some(rt) = self.s.test_vmm_runtime.as_ref() {
            return rt.in_flight_displaced_vram_pages();
        }
        self.s
            .session
            .as_ref()
            .and_then(|s| s.vmm_runtime.as_ref())
            .map_or(0, VmmTierRuntime::in_flight_displaced_vram_pages)
    }

    /// Centralized targeted lazy compute-stream fence before parking, clearing,
    /// or dropping any evicted/released `CachedPrefix` entry.
    ///
    /// Fast paths:
    /// - Exits in one branch when no async `copy_stream` demotion or promotion
    ///   is unsettled (including all pure-VRAM boots).
    /// - Checks ONLY whether any released entry's `slot` has an unsettled
    ///   `copy_stream` demotion or promotion in `O(entries.len())` with zero
    ///   page scans and zero allocations; settled cold `HostVmm` evictions while
    ///   an unrelated migration is in flight emit ZERO `cuStreamWaitEvent` calls.
    /// - When a released entry IS targeted by an unsettled demotion or
    ///   promotion, orders `self.stream` behind that slot's specific copy event
    ///   (not newer unrelated migrations queued behind it).
    #[inline]
    pub(in crate::serve) fn fence_compute_stream_if_entries_hold_host_vmm(
        &mut self,
        entries: &[CachedPrefix],
    ) {
        if entries.is_empty()
            || self.context_dead
            || self.abandoned_launch
            || !self.entries_have_unsettled_vmm_copy(entries)
        {
            return;
        }
        const STACK_SLOTS: usize = 16;
        if entries.len() <= STACK_SLOTS {
            let mut slots = [0i64; STACK_SLOTS];
            for (slot, entry) in slots.iter_mut().zip(entries) {
                *slot = entry.slot;
            }
            self.fence_compute_stream_for_inflight_vmm_slots(&slots[..entries.len()]);
        } else {
            let slots: Vec<i64> = entries.iter().map(|entry| entry.slot).collect();
            self.fence_compute_stream_for_inflight_vmm_slots(&slots);
        }
    }

    /// Centralized lazy compute-stream fence before clearing or returning a
    /// standalone [`PageLease`] holding `HostVmm` pages while a VMM demotion
    /// event is unsettled on `copy_stream`.
    #[inline]
    pub(in crate::serve) fn fence_compute_stream_if_lease_holds_host_vmm(
        &mut self,
        lease: &PageLease,
    ) {
        if self.context_dead || self.abandoned_launch || !self.has_unsettled_vmm_demotions() {
            return;
        }
        let Some((vram_boundary, total_capacity)) = self
            .kv_pool
            .as_ref()
            .filter(|p| p.has_host_vmm_tier())
            .map(|p| {
                let ts = p.tier_stats();
                (
                    ts.vram_capacity as u64,
                    ts.vram_capacity.saturating_add(ts.host_vmm_capacity) as u64,
                )
            })
        else {
            return;
        };
        if lease
            .pages()
            .iter()
            .any(|&pid| pid >= vram_boundary && pid < total_capacity)
        {
            self.fence_compute_stream_for_inflight_vmm_demotions();
        }
    }

    fn fence_compute_stream_for_inflight_vmm_slots(&mut self, slots: &[i64]) {
        if self.context_dead || self.abandoned_launch || slots.is_empty() {
            return;
        }
        #[cfg(test)]
        if let Some(mut runtime) = self.s.test_vmm_runtime.take() {
            if runtime.has_unsettled_demotions() || runtime.has_unsettled_promotions() {
                if let Some(probe) = self.s.test_vmm_backend.clone() {
                    let mut guard = probe.borrow_mut();
                    let mut dyn_backend: &mut dyn VmmCopyBackend = &mut *guard;
                    let mut report = VmmLiveMaintenanceReport::default();
                    self.fence_compute_stream_for_vmm_demoted_slots(
                        &mut runtime,
                        slots,
                        &mut dyn_backend,
                        &mut report,
                    );
                    self.fence_compute_stream_for_vmm_promoted_slots(
                        &mut runtime,
                        slots,
                        &mut dyn_backend,
                        &mut report,
                    );
                } else if let Some(cuda) = runtime.cuda_handle() {
                    let mut backend = CudaVmmCopyBackend::new(&cuda);
                    let mut report = VmmLiveMaintenanceReport::default();
                    self.fence_compute_stream_for_vmm_demoted_slots(
                        &mut runtime,
                        slots,
                        &mut backend,
                        &mut report,
                    );
                    self.fence_compute_stream_for_vmm_promoted_slots(
                        &mut runtime,
                        slots,
                        &mut backend,
                        &mut report,
                    );
                }
            }
            self.s.test_vmm_runtime = Some(runtime);
            return;
        }
        let Some(mut runtime) = self.s.session.as_mut().and_then(|s| s.vmm_runtime.take()) else {
            return;
        };
        if runtime.has_unsettled_demotions() || runtime.has_unsettled_promotions() {
            if let Some(cuda) = runtime.cuda_handle() {
                let mut backend = CudaVmmCopyBackend::new(&cuda);
                let mut report = VmmLiveMaintenanceReport::default();
                self.fence_compute_stream_for_vmm_demoted_slots(
                    &mut runtime,
                    slots,
                    &mut backend,
                    &mut report,
                );
                self.fence_compute_stream_for_vmm_promoted_slots(
                    &mut runtime,
                    slots,
                    &mut backend,
                    &mut report,
                );
            }
        }
        if let Some(session) = self.s.session.as_mut() {
            session.vmm_runtime = Some(runtime);
        }
    }

    fn fence_compute_stream_for_inflight_vmm_demotions(&mut self) {
        if self.context_dead || self.abandoned_launch {
            return;
        }
        #[cfg(test)]
        if let Some(mut runtime) = self.s.test_vmm_runtime.take() {
            if runtime.has_unsettled_demotions() {
                if let Some(probe) = self.s.test_vmm_backend.clone() {
                    let mut guard = probe.borrow_mut();
                    let mut dyn_backend: &mut dyn VmmCopyBackend = &mut *guard;
                    let mut report = VmmLiveMaintenanceReport::default();
                    self.fence_compute_stream_for_vmm_demotions(
                        &mut runtime,
                        &mut dyn_backend,
                        &mut report,
                    );
                } else if let Some(cuda) = runtime.cuda_handle() {
                    let mut backend = CudaVmmCopyBackend::new(&cuda);
                    let mut report = VmmLiveMaintenanceReport::default();
                    self.fence_compute_stream_for_vmm_demotions(
                        &mut runtime,
                        &mut backend,
                        &mut report,
                    );
                }
            }
            self.s.test_vmm_runtime = Some(runtime);
            return;
        }
        let Some(mut runtime) = self.s.session.as_mut().and_then(|s| s.vmm_runtime.take()) else {
            return;
        };
        if runtime.has_unsettled_demotions() {
            if let Some(cuda) = runtime.cuda_handle() {
                let mut backend = CudaVmmCopyBackend::new(&cuda);
                let mut report = VmmLiveMaintenanceReport::default();
                self.fence_compute_stream_for_vmm_demotions(
                    &mut runtime,
                    &mut backend,
                    &mut report,
                );
            }
        }
        if let Some(session) = self.s.session.as_mut() {
            session.vmm_runtime = Some(runtime);
        }
    }

    /// Visit `target_deque_idx` and its resident parent chain leaf-to-root,
    /// returning `true` as soon as `pred` accepts an entry's slot. Reuses the
    /// per-thread VMM scratch `positions` vector as the visited-index stack so
    /// the common cache-hit admission / Wide-P2P fence check performs zero heap
    /// allocations once the thread-local scratch has grown to the chain depth.
    fn cached_chain_slots_any(
        &self,
        target_deque_idx: usize,
        mut pred: impl FnMut(i64) -> bool,
    ) -> bool {
        with_live_scratch(|scratch| {
            scratch.positions.clear();
            let cached_len = self.cached.len();
            let mut cur_idx = target_deque_idx;
            while scratch.positions.len() < cached_len {
                let Some(cur_entry) = self.cached.get(cur_idx) else {
                    break;
                };
                if pred(cur_entry.slot) {
                    return true;
                }
                scratch.positions.push(cur_idx);
                let Some(p_slot) = cur_entry.parent_slot() else {
                    break;
                };
                let next_parent = {
                    let matches_parent = |cand_idx: usize, cand: &CachedPrefix| -> bool {
                        cand_idx != cur_idx
                            && !scratch.positions.contains(&cand_idx)
                            && cand.slot == p_slot
                            && !cand.poisoned
                            && cand.pages.len() <= cur_entry.pages.len()
                            && cur_entry.pages.starts_with(&cand.pages)
                    };
                    match self
                        .resident_chain_index
                        .try_find_slot_deque_index(&self.cached, p_slot)
                    {
                        Some(Some(cand_idx)) => self
                            .cached
                            .get(cand_idx)
                            .filter(|cand| matches_parent(cand_idx, cand))
                            .map(|_| cand_idx),
                        Some(None) => None,
                        None => {
                            let (s0, s1) = self.cached.as_slices();
                            s0.iter()
                                .chain(s1.iter())
                                .enumerate()
                                .find(|&(cand_idx, cand)| matches_parent(cand_idx, cand))
                                .map(|(cand_idx, _)| cand_idx)
                        }
                    }
                };
                let Some(p_idx) = next_parent else {
                    break;
                };
                cur_idx = p_idx;
            }
            false
        })
    }

    /// Resolve `target_deque_idx` and its resident ancestor chain in
    /// root-to-leaf order `(chain_indices, chain_slots)`.
    fn resolve_cached_chain(&self, target_deque_idx: usize) -> (Vec<usize>, Vec<i64>) {
        let cached_len = self.cached.len();
        let mut chain_indices: Vec<usize> = Vec::with_capacity(8);
        let mut chain_slots: Vec<i64> = Vec::with_capacity(8);
        let mut cur_idx = target_deque_idx;
        while chain_indices.len() < cached_len {
            let Some(cur_entry) = self.cached.get(cur_idx) else {
                break;
            };
            chain_indices.push(cur_idx);
            chain_slots.push(cur_entry.slot);
            let Some(p_slot) = cur_entry.parent_slot() else {
                break;
            };
            let matches_parent = |cand_idx: usize, cand: &CachedPrefix| -> bool {
                cand_idx != cur_idx
                    && !chain_indices.contains(&cand_idx)
                    && cand.slot == p_slot
                    && !cand.poisoned
                    && cand.pages.len() <= cur_entry.pages.len()
                    && cur_entry.pages.starts_with(&cand.pages)
            };
            let next_parent = match self
                .resident_chain_index
                .try_find_slot_deque_index(&self.cached, p_slot)
            {
                Some(Some(cand_idx)) => self
                    .cached
                    .get(cand_idx)
                    .filter(|cand| matches_parent(cand_idx, cand))
                    .map(|_| cand_idx),
                Some(None) => None,
                None => {
                    let (s0, s1) = self.cached.as_slices();
                    s0.iter()
                        .chain(s1.iter())
                        .enumerate()
                        .find(|&(cand_idx, cand)| matches_parent(cand_idx, cand))
                        .map(|(cand_idx, _)| cand_idx)
                }
            };
            let Some(p_idx) = next_parent else {
                break;
            };
            cur_idx = p_idx;
        }
        chain_indices.reverse();
        chain_slots.reverse();
        (chain_indices, chain_slots)
    }

    /// Minimum GDDR7 VRAM pages reserved for active decode-page growth
    /// (`1 - demote_urgent_water_bps`, default 2.5%) when gating new joins
    /// while other lanes are already live (`!lives.is_empty()`).
    ///
    /// Shares one formula with [`Self::promote_cached_chain_on_hit_gated_with`]
    /// so hit promotion, post-promotion suffix gating, and fresh-miss gating
    /// enforce the exact same GDDR7 headroom ceiling.
    pub(in crate::serve) fn vmm_active_vram_reserve_pages(
        &self,
        stats: ember_core::PagePoolTierStats,
    ) -> usize {
        #[cfg(test)]
        let policy = self
            .s
            .test_vmm_runtime
            .as_ref()
            .or_else(|| self.s.session.as_ref().and_then(|s| s.vmm_runtime.as_ref()))
            .map(|rt| rt.config().policy)
            .unwrap_or_default();
        #[cfg(not(test))]
        let policy = self
            .s
            .session
            .as_ref()
            .and_then(|s| s.vmm_runtime.as_ref())
            .map(|rt| rt.config().policy)
            .unwrap_or_default();
        Self::vmm_urgent_free_floor(stats, policy)
    }

    #[inline]
    fn vmm_urgent_free_floor(
        stats: ember_core::PagePoolTierStats,
        policy: crate::session::vmm_migrate::VmmTierRebalancePolicy,
    ) -> usize {
        let usable_vram = stats.vram_capacity.saturating_sub(stats.vram_reserved);
        if usable_vram == 0 {
            return 0;
        }
        let promote_water_bps = policy
            .demote_urgent_water_bps
            .max(policy.demote_high_water_bps)
            .min(10_000);
        let urgent_used_cap = ((u128::from(usable_vram as u64) * u128::from(promote_water_bps))
            .saturating_sub(1)
            / 10_000) as usize;
        usable_vram.saturating_sub(urgent_used_cap)
    }

    /// On-demand async promotion of a `HostVmm`-resident cached prefix chain
    /// back to GDDR7 VRAM right before a resident prefix cache hit claims
    /// `in_use = true` / `shared_readers > 0`.
    ///
    /// Without this, a cached prefix demoted to `HostVmm` during a burst stays
    /// pinned in `HostVmm` for the entire lifetime of the decoding request
    /// (36× slower PCIe Gen5 decode attention per step, `mask_requires_wide`
    /// fleet-wide Narrow TP4 lockout, zero `NarrowJoin` P2P reuse, and
    /// `wide_rebalance` disqualification) even when ample VRAM headroom exists.
    ///
    /// Strictly preserves `urgent_free_floor + suffix_pages` free in GDDR7 VRAM
    /// so the hit's own upcoming suffix allocation still lands in VRAM and VRAM
    /// never crosses `demote_urgent_water_bps`. When `require_full_vram` is
    /// true (another lane is already active and the caller can defer cleanly
    /// onto `deferred_joins`), promotion refuses partial H2D copies when GDDR7
    /// VRAM is active-saturated or an ancestor is blocked, while still allowing
    /// cold idle VRAM swap-demotion to reclaim headroom so the queued join
    /// converges monotonically to full GDDR7 fit. Returns the refreshed deque
    /// index of the matched target entry (which may shift if cold idle L2
    /// Host-VMM eviction ran to unlock swap-demotion headroom).
    pub(in crate::serve) fn promote_cached_chain_on_hit_gated(
        &mut self,
        target_deque_idx: usize,
        suffix_pages: usize,
        require_full_vram: bool,
    ) -> usize {
        if self.context_dead || self.abandoned_launch {
            return target_deque_idx;
        }
        let Some(pool) = self
            .kv_pool
            .as_ref()
            .filter(|p| p.has_host_vmm_tier())
            .cloned()
        else {
            return target_deque_idx;
        };
        let stats = pool.tier_stats();
        let has_unsettled_promos = self.has_unsettled_vmm_promotions();
        if stats.host_vmm_in_use == 0 && !has_unsettled_promos {
            return target_deque_idx;
        }
        let vram_boundary = stats.vram_capacity as u64;
        let total_capacity = stats.vram_capacity.saturating_add(stats.host_vmm_capacity) as u64;
        let Some(target) = self.cached.get(target_deque_idx) else {
            return target_deque_idx;
        };
        let target_has_host_vmm = target.pages.iter().any(|&p| {
            u64::try_from(p).is_ok_and(|pid| pid >= vram_boundary && pid < total_capacity)
        });
        let target_ineligible = target.in_use
            || target.shared_readers > 0
            || target.row_reuse_inflight
            || target.poisoned
            || target.pages.is_empty();
        if target_ineligible {
            return target_deque_idx;
        }
        let needs_vmm_work = target_has_host_vmm
            || (has_unsettled_promos
                && self.cached_chain_has_unsettled_vmm_promotion(target_deque_idx));
        if !needs_vmm_work {
            return target_deque_idx;
        }
        #[cfg(test)]
        if let Some(mut runtime) = self.s.test_vmm_runtime.take() {
            let mut refreshed_idx = target_deque_idx;
            if let Some(probe) = self.s.test_vmm_backend.clone() {
                let mut guard = probe.borrow_mut();
                let mut dyn_backend: &mut dyn VmmCopyBackend = &mut *guard;
                let report = self.promote_cached_chain_on_hit_gated_with(
                    &mut runtime,
                    &pool,
                    &mut dyn_backend,
                    target_deque_idx,
                    suffix_pages,
                    require_full_vram,
                );
                if let Some(idx) = report.updated_target_idx {
                    refreshed_idx = idx;
                }
            } else if let Some(cuda) = runtime.cuda_handle() {
                let mut backend = CudaVmmCopyBackend::new(&cuda);
                let report = self.promote_cached_chain_on_hit_gated_with(
                    &mut runtime,
                    &pool,
                    &mut backend,
                    target_deque_idx,
                    suffix_pages,
                    require_full_vram,
                );
                if let Some(idx) = report.updated_target_idx {
                    refreshed_idx = idx;
                }
            }
            self.s.test_vmm_runtime = Some(runtime);
            return refreshed_idx;
        }
        let Some(mut runtime) = self.s.session.as_mut().and_then(|s| s.vmm_runtime.take()) else {
            return target_deque_idx;
        };
        let mut refreshed_idx = target_deque_idx;
        if let Some(cuda) = runtime.cuda_handle() {
            let mut backend = CudaVmmCopyBackend::new(&cuda);
            let report = self.promote_cached_chain_on_hit_gated_with(
                &mut runtime,
                &pool,
                &mut backend,
                target_deque_idx,
                suffix_pages,
                require_full_vram,
            );
            if let Some(idx) = report.updated_target_idx {
                refreshed_idx = idx;
            }
        }
        if let Some(session) = self.s.session.as_mut() {
            session.vmm_runtime = Some(runtime);
        }
        refreshed_idx
    }

    /// Backend-generic core of [`Self::promote_cached_chain_on_hit`] so CPU
    /// tests verify exact root-to-leaf promotion, headroom reservation, active
    /// sibling/pre-park blocking, P2P pin fail-closed behavior, and unsettled
    /// promotion tracking.
    #[cfg(test)]
    pub(crate) fn promote_cached_chain_on_hit_with<B: VmmCopyBackend>(
        &mut self,
        runtime: &mut VmmTierRuntime,
        pool: &PagePool,
        backend: &mut B,
        target_deque_idx: usize,
        suffix_pages: usize,
    ) -> VmmLiveMaintenanceReport {
        self.promote_cached_chain_on_hit_gated_with(
            runtime,
            pool,
            backend,
            target_deque_idx,
            suffix_pages,
            false,
        )
    }

    /// Backend-generic core of [`Self::promote_cached_chain_on_hit_gated`].
    pub(crate) fn promote_cached_chain_on_hit_gated_with<B: VmmCopyBackend>(
        &mut self,
        runtime: &mut VmmTierRuntime,
        pool: &PagePool,
        backend: &mut B,
        target_deque_idx: usize,
        suffix_pages: usize,
        require_full_vram: bool,
    ) -> VmmLiveMaintenanceReport {
        let mut report = VmmLiveMaintenanceReport::default();
        if !pool.has_host_vmm_tier() || self.cached.is_empty() {
            return report;
        }
        let resync_before = runtime.parked_resync_epoch();

        // Flush any already-completed async demotions first so their freed
        // VRAM pages immediately count toward on-demand hit-promotion headroom.
        match runtime.poll_retirements(backend) {
            Ok(retired) => report.retired_leases = retired,
            Err(err) => {
                serve_err!("[  warn  ] VMM tier. hit-promote retirement poll failed: {err:#}");
                return report;
            }
        }

        let mut stats = pool.tier_stats();
        runtime.metrics().record_tier_stats(stats);
        if stats.host_vmm_in_use == 0 && !runtime.has_unsettled_promotions() {
            if runtime.parked_resync_epoch() != resync_before {
                self.sync_wide_parked_after_vmm_maintenance(runtime, runtime.migration_epoch());
            }
            return report;
        }

        let vram_boundary = stats.vram_capacity as u64;
        let total_capacity = stats.vram_capacity.saturating_add(stats.host_vmm_capacity) as u64;
        let Some(target) = self.cached.get(target_deque_idx) else {
            return report;
        };
        let target_slot = target.slot;
        let target_seq = target.seq;
        report.updated_target_idx = Some(target_deque_idx);
        let target_host_vmm_pages = if target.in_use
            || target.shared_readers > 0
            || target.row_reuse_inflight
            || target.poisoned
            || target.pages.is_empty()
        {
            0
        } else {
            target
                .pages
                .iter()
                .filter(|&&p| {
                    u64::try_from(p).is_ok_and(|pid| pid >= vram_boundary && pid < total_capacity)
                })
                .count()
        };
        if target_host_vmm_pages == 0 {
            if !require_full_vram && runtime.has_unsettled_promotions() {
                let (_, chain_slots) = self.resolve_cached_chain(target_deque_idx);
                self.fence_compute_stream_for_vmm_promoted_slots(
                    runtime,
                    &chain_slots,
                    backend,
                    &mut report,
                );
            }
            if runtime.parked_resync_epoch() != resync_before {
                self.sync_wide_parked_after_vmm_maintenance(runtime, runtime.migration_epoch());
            }
            return report;
        }

        let policy = runtime.config().policy;
        // Cap on-demand hit promotions strictly below `demote_urgent_water_bps`
        // (default 97.5%, floored at `demote_high_water_bps`) instead of
        // `demote_high_water_bps` (90%). At steady-state 90% VRAM, returning
        // Host-VMM hits borrow from the ~7.5% (`90% -> 97.5%`) burst cushion
        // with zero blocking `cuEventSynchronize` (`drain_all`) host stalls;
        // the next wave's async background demotion smoothly returns cold idle
        // entries back to 90% without ping-ponging the newly active hit.
        let urgent_free_floor = Self::vmm_urgent_free_floor(stats, policy);
        let reserve = urgent_free_floor.saturating_add(suffix_pages);
        // On-demand hit promotion intentionally uses a per-hit burst ceiling
        // floored at `HIT_PROMOTE_MAX_BYTES` (`2 GiB`, enough for full
        // long-context `300k–1M+` agent chains in one admission) while honoring
        // any larger configured `policy.max_promote_bytes_per_step`.
        let max_bytes = HIT_PROMOTE_MAX_BYTES.max(policy.max_promote_bytes_per_step);
        let byte_cap_pages = if runtime.latent_bytes_per_page() > 0 {
            (max_bytes / runtime.latent_bytes_per_page()) as usize
        } else {
            0
        };
        if byte_cap_pages == 0 {
            if !require_full_vram
                && (runtime.has_unsettled_demotions() || runtime.has_unsettled_promotions())
            {
                let (_, chain_slots) = self.resolve_cached_chain(target_deque_idx);
                if runtime.has_unsettled_demotions() {
                    self.fence_compute_stream_for_vmm_demoted_slots(
                        runtime,
                        &chain_slots,
                        backend,
                        &mut report,
                    );
                }
                if runtime.has_unsettled_promotions() {
                    self.fence_compute_stream_for_vmm_promoted_slots(
                        runtime,
                        &chain_slots,
                        backend,
                        &mut report,
                    );
                }
            }
            if runtime.parked_resync_epoch() != resync_before {
                self.sync_wide_parked_after_vmm_maintenance(runtime, runtime.migration_epoch());
            }
            return report;
        }

        // Resolve the matched entry's ancestor chain (target -> ... -> root),
        // then reverse to promote root-to-leaf so shared roots benefit first if
        // VRAM headroom only covers part of the chain.
        let (mut chain_indices, mut chain_slots) = self.resolve_cached_chain(target_deque_idx);

        let dm: Option<Arc<DualModeWorldState>> =
            self.rank_world_ref().and_then(|w| w.dual_mode_arc());
        let now_ms = self.cache_now_ms();
        let (preparked_buf, preparked_len) = self.host_tier.preparked_seqs();
        let host_prepark_slot = self.host_tier.active_prepark_slot();

        with_live_scratch(|scratch| {
            let mut cached_len = self.cached.len();
            let mut used_dense = scratch.try_build_dense(
                &self.cached,
                dm.as_deref(),
                self.rank,
                host_prepark_slot,
                runtime,
            );
            let mut sparse = if used_dense {
                None
            } else {
                Some(SparseSlotGraph::build(
                    &self.cached,
                    dm.as_deref(),
                    self.rank,
                    host_prepark_slot,
                    runtime,
                ))
            };

            let collect_chain_eligible = |cached: &VecDeque<CachedPrefix>,
                                          chain_indices: &[usize],
                                          scratch: &VmmLiveScratch,
                                          sparse: Option<&SparseSlotGraph>|
             -> (Vec<(usize, usize, usize)>, usize) {
                let mut out: Vec<(usize, usize, usize)> = Vec::with_capacity(chain_indices.len());
                let mut total = 0usize;
                for &cand_idx in chain_indices {
                    let Some(entry) = cached.get(cand_idx) else {
                        continue;
                    };
                    if entry.in_use
                        || entry.shared_readers > 0
                        || entry.row_reuse_inflight
                        || entry.poisoned
                        || !entry.snapshot_pages.is_empty()
                        || entry.slot < 0
                    {
                        continue;
                    }
                    let blocked = if let Some(sp) = sparse {
                        sp.is_blocked(entry.slot)
                    } else {
                        scratch.dense_slot_blocked(entry.slot)
                    };
                    if blocked {
                        continue;
                    }
                    let Some(lease) = entry.lease.as_ref() else {
                        continue;
                    };
                    let eligible_pages =
                        lease.host_vmm_pages_in_range(vram_boundary, total_capacity);
                    if eligible_pages == 0 {
                        continue;
                    }
                    let Some(own_offset) = entry.pages.len().checked_sub(lease.len()) else {
                        continue;
                    };
                    if !aligned_lease_tail(lease.pages(), &entry.pages[own_offset..]) {
                        continue;
                    }
                    out.push((cand_idx, own_offset, eligible_pages));
                    total = total.saturating_add(eligible_pages);
                }
                (out, total)
            };

            let (mut chain_eligible, mut promotable_pages) =
                collect_chain_eligible(&self.cached, &chain_indices, scratch, sparse.as_ref());
            if require_full_vram
                && (promotable_pages < target_host_vmm_pages || promotable_pages > byte_cap_pages)
            {
                // An ancestor is blocked (active/pinned/prepark) or the chain
                // exceeds the per-hit byte cap. Skip swap-demote and H2D copy
                // so the caller defers with zero wasted PCIe traffic.
                scratch.trim_after_wave(cached_len, used_dense);
                return;
            }
            let mut want_promote = promotable_pages.min(byte_cap_pages);
            if want_promote == 0 {
                scratch.trim_after_wave(cached_len, used_dense);
                return;
            }

            let want_vram_free = reserve.saturating_add(want_promote);
            // Reclaim unpinned follower `peer_block_cache` VRAM pages ahead of
            // declining or swap-demoting for an on-demand `HostVmm -> VRAM` hit
            // promotion so stale mirror blocks never trap a live hit on PCIe.
            if stats.vram_free < want_vram_free && !self.peer_block_cache.is_empty() {
                let deficit = want_vram_free.saturating_sub(stats.vram_free);
                if self
                    .peer_block_cache
                    .evict_unpinned_vram(deficit, vram_boundary)
                    > 0
                {
                    stats = pool.tier_stats();
                    runtime.metrics().record_tier_stats(stats);
                }
            }

            // Net-zero-VRAM swap-to-promote: when VRAM is at or above
            // `demote_urgent_water_bps` (so `free_headroom < want_promote`),
            // first drain any already-in-flight demoted VRAM leases, probe
            // whether cold idle VRAM exists to demote, evict only as much cold
            // idle L2 Host-VMM as needed for those demotable VRAM pages, and
            // finally demote them (excluding this hit's ancestor chain and
            // respecting `phase1_source_hold` and BAR1 P2P pins) so an active
            // hit is never trapped behind cold idle history and an active-full
            // rank never evicts warm L2 cache for zero freed VRAM.
            let compute_swap_target = |vram_free: usize, want_p: usize| -> usize {
                if require_full_vram {
                    reserve.saturating_add(want_p).saturating_sub(vram_free)
                } else {
                    let free_headroom = vram_free.saturating_sub(reserve);
                    let need_swap = want_p.saturating_sub(free_headroom);
                    let suffix_shortfall = suffix_pages.saturating_sub(vram_free);
                    need_swap.saturating_add(suffix_shortfall)
                }
            };
            let mut freed_by_swap = 0usize;
            let mut swap_target = compute_swap_target(stats.vram_free, want_promote);
            if swap_target > 0 && self.phase1_source_hold.active_pages.is_empty() {
                let in_flight_vram = runtime.in_flight_displaced_vram_pages();
                let mut preselected_demote = false;
                let mut can_satisfy_swap = true;
                if require_full_vram {
                    // Wave-overlapped non-blocking swap (`!lives.is_empty()`):
                    // NEVER block the running GPU wave on synchronous
                    // `drain_all(backend)`. If in-flight displaced VRAM already
                    // covers `swap_target`, let the running GPU wave overlap
                    // its completion; otherwise queue only `extra_needed` cold
                    // idle VRAM pages asynchronously on `copy_stream` (when
                    // cold VRAM can cover `extra_needed`) so the next wave
                    // retires both with zero host sync.
                    let extra_needed = swap_target.saturating_sub(in_flight_vram);
                    if extra_needed == 0 {
                        can_satisfy_swap = false;
                    } else {
                        let pinned_anchors = self.continuations.snapshot_pinned_anchors(now_ms);
                        let evict_ctx = EvictionContext::new(
                            &preparked_buf[..preparked_len],
                            Some(&self.host_tier.prefix_hits),
                        )
                        .with_pinned_anchors(pinned_anchors.as_deref());
                        self.select_cold_vram_demote_actions(
                            scratch,
                            sparse.as_mut(),
                            now_ms,
                            &evict_ctx,
                            vram_boundary,
                            extra_needed,
                            &chain_slots,
                            false,
                        );
                        let demotable_vram_pages: usize =
                            scratch.selected_actions.iter().map(|a| a.pages).sum();
                        if demotable_vram_pages < extra_needed {
                            can_satisfy_swap = false;
                        } else {
                            preselected_demote = true;
                            swap_target = extra_needed;
                        }
                    }
                } else if in_flight_vram > 0 {
                    match runtime.drain_all(backend) {
                        Ok(retired) => {
                            report.retired_leases = report.retired_leases.saturating_add(retired);
                            stats = pool.tier_stats();
                            runtime.metrics().record_tier_stats(stats);
                            swap_target = compute_swap_target(stats.vram_free, want_promote);
                        }
                        Err(err) => {
                            serve_err!(
                                "[  warn  ] VMM tier. hit-promote pre-drain failed closed: {err:#}"
                            );
                            swap_target = 0;
                        }
                    }
                }
                if can_satisfy_swap && swap_target > 0 {
                    if !preselected_demote {
                        let pinned_anchors = self.continuations.snapshot_pinned_anchors(now_ms);
                        let evict_ctx = EvictionContext::new(
                            &preparked_buf[..preparked_len],
                            Some(&self.host_tier.prefix_hits),
                        )
                        .with_pinned_anchors(pinned_anchors.as_deref());
                        self.select_cold_vram_demote_actions(
                            scratch,
                            sparse.as_mut(),
                            now_ms,
                            &evict_ctx,
                            vram_boundary,
                            swap_target,
                            &chain_slots,
                            false,
                        );
                    }
                    let demotable_vram_pages: usize =
                        scratch.selected_actions.iter().map(|a| a.pages).sum();
                    if demotable_vram_pages > 0
                        && (!require_full_vram || demotable_vram_pages >= swap_target)
                    {
                        let mut reselect_needed = demotable_vram_pages > swap_target;
                        if stats.host_vmm_free < demotable_vram_pages {
                            let need_l2 = demotable_vram_pages.saturating_sub(stats.host_vmm_free);
                            if !self.peer_block_cache.is_empty()
                                && self
                                    .peer_block_cache
                                    .evict_unpinned_host_vmm(need_l2, vram_boundary)
                                    > 0
                            {
                                stats = pool.tier_stats();
                                runtime.metrics().record_tier_stats(stats);
                            }
                            if stats.host_vmm_free < demotable_vram_pages {
                                let need_l2 = demotable_vram_pages
                                    .saturating_sub(stats.host_vmm_free)
                                    .min(stats.host_vmm_in_use);
                                if need_l2 > 0 {
                                    let ring_key_before_evict =
                                        (self.cached.ring_id(), self.cached.digest_epoch());
                                    let evicted_slots = self
                                        .evict_idle_host_vmm_pages_with_fence_slots(
                                            need_l2,
                                            &chain_slots,
                                            |serving, evicted_slots| {
                                                if runtime.has_unsettled_demotions() {
                                                    serving
                                                        .fence_compute_stream_for_vmm_demoted_slots(
                                                            runtime,
                                                            evicted_slots,
                                                            backend,
                                                            &mut report,
                                                        );
                                                }
                                                if runtime.has_unsettled_promotions() {
                                                    serving
                                                        .fence_compute_stream_for_vmm_promoted_slots(
                                                            runtime,
                                                            evicted_slots,
                                                            backend,
                                                            &mut report,
                                                        );
                                                }
                                            },
                                        );
                                    let evicted = evicted_slots.len();
                                    if evicted > 0 {
                                        self.retire_wide_parked_after_l2_eviction(
                                            dm.as_deref(),
                                            runtime,
                                            evicted_slots,
                                            ring_key_before_evict,
                                        );
                                        report.evicted_host_vmm_entries =
                                            report.evicted_host_vmm_entries.saturating_add(evicted);
                                        stats = pool.tier_stats();
                                        runtime.metrics().record_tier_stats(stats);
                                        // L2 eviction compacted `self.cached`; re-resolve
                                        // the protected target entry and rebuild the
                                        // chain + slot graph before selecting actions.
                                        let Some(new_target_idx) = self
                                            .cached_slot_deque_index_matching(target_slot, |e| {
                                                e.seq == target_seq
                                            })
                                        else {
                                            scratch.trim_after_wave(self.cached.len(), used_dense);
                                            return;
                                        };
                                        report.updated_target_idx = Some(new_target_idx);
                                        let (new_indices, new_slots) =
                                            self.resolve_cached_chain(new_target_idx);
                                        chain_indices = new_indices;
                                        chain_slots = new_slots;
                                        cached_len = self.cached.len();
                                        used_dense = scratch.try_build_dense(
                                            &self.cached,
                                            dm.as_deref(),
                                            self.rank,
                                            host_prepark_slot,
                                            runtime,
                                        );
                                        sparse = if used_dense {
                                            None
                                        } else {
                                            Some(SparseSlotGraph::build(
                                                &self.cached,
                                                dm.as_deref(),
                                                self.rank,
                                                host_prepark_slot,
                                                runtime,
                                            ))
                                        };
                                        let (new_eligible, new_promotable) = collect_chain_eligible(
                                            &self.cached,
                                            &chain_indices,
                                            scratch,
                                            sparse.as_ref(),
                                        );
                                        chain_eligible = new_eligible;
                                        promotable_pages = new_promotable;
                                        want_promote = promotable_pages.min(byte_cap_pages);
                                        swap_target =
                                            compute_swap_target(stats.vram_free, want_promote);
                                        if require_full_vram {
                                            swap_target =
                                                swap_target.saturating_sub(in_flight_vram);
                                        }
                                        reselect_needed = true;
                                    }
                                }
                            }
                            if stats.host_vmm_free < demotable_vram_pages {
                                reselect_needed = true;
                            }
                        }
                        if swap_target > 0
                            && (!require_full_vram || stats.host_vmm_free >= swap_target)
                        {
                            if reselect_needed {
                                let pinned_anchors =
                                    self.continuations.snapshot_pinned_anchors(now_ms);
                                let evict_ctx = EvictionContext::new(
                                    &preparked_buf[..preparked_len],
                                    Some(&self.host_tier.prefix_hits),
                                )
                                .with_pinned_anchors(pinned_anchors.as_deref());
                                let swap_budget = swap_target.min(stats.host_vmm_free);
                                self.select_cold_vram_demote_actions(
                                    scratch,
                                    sparse.as_mut(),
                                    now_ms,
                                    &evict_ctx,
                                    vram_boundary,
                                    swap_budget,
                                    &chain_slots,
                                    false,
                                );
                            }
                            if !scratch.selected_actions.is_empty() && stats.host_vmm_free > 0 {
                                let vram_free_before_swap = stats.vram_free;
                                let demoted_before = report.pages_demoted;
                                self.execute_vmm_selected_actions(
                                    scratch,
                                    sparse.as_ref(),
                                    dm.as_deref(),
                                    runtime,
                                    pool,
                                    backend,
                                    PageTier::HostVmm,
                                    vram_boundary,
                                    total_capacity,
                                    false,
                                    None,
                                    &mut report,
                                );
                                // When `require_full_vram` (`!lives.is_empty()`),
                                // keep the swap-demote asynchronous so the
                                // running GPU wave overlaps the D2H DMA; only
                                // idle ranks (`!require_full_vram`) drain
                                // synchronously to avoid an extra C1 wave.
                                if !require_full_vram && report.pages_demoted > demoted_before {
                                    match runtime.drain_all(backend) {
                                        Ok(retired) => {
                                            report.retired_leases =
                                                report.retired_leases.saturating_add(retired);
                                            stats = pool.tier_stats();
                                            runtime.metrics().record_tier_stats(stats);
                                            freed_by_swap = stats
                                                .vram_free
                                                .saturating_sub(vram_free_before_swap);
                                        }
                                        Err(err) => {
                                            serve_err!(
                                                "[  warn  ] VMM tier. hit-promote swap-demote drain failed closed: {err:#}"
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let post_headroom = stats.vram_free.saturating_sub(reserve);
            let mut remaining_budget = if require_full_vram {
                if promotable_pages == target_host_vmm_pages
                    && post_headroom >= promotable_pages
                    && byte_cap_pages >= promotable_pages
                {
                    promotable_pages
                } else {
                    0
                }
            } else {
                let swap_credit = freed_by_swap.min(stats.vram_free.saturating_sub(suffix_pages));
                post_headroom.max(swap_credit).min(byte_cap_pages)
            };
            if remaining_budget > 0 {
                scratch.selected_actions.clear();
                for &(cand_idx, own_offset, eligible_pages) in &chain_eligible {
                    if remaining_budget == 0 {
                        break;
                    }
                    let take = eligible_pages.min(remaining_budget);
                    scratch.selected_actions.push(LiveSelectedAction {
                        deque_idx: cand_idx,
                        own_offset,
                        pages: take,
                    });
                    remaining_budget -= take;
                }
                if !scratch.selected_actions.is_empty() {
                    // When `require_full_vram` (`!lives.is_empty()`), launch the
                    // H2D promotion asynchronously on `copy_stream` WITHOUT
                    // fencing `self.stream` during this wave; admission defers
                    // one wave (`cached_chain_has_unsettled_vmm_promotion`) so
                    // active GPU compute overlaps the H2D DMA with zero stall.
                    // Idle ranks (`!require_full_vram`) fence immediately for
                    // zero extra C1 wave latency. Passing `hit_promote_touch`
                    // refreshes `last_active_ms`, `last_used`, and `reused`
                    // across the promoted chain inside the existing page-swap
                    // `mutate_metadata_at_ret` so sibling swap-demotes cannot
                    // livelock-demote a freshly promoted chain before admission
                    // and `wide_parked_sync` stays warm in O(1).
                    self.prefix_seq = self.prefix_seq.saturating_add(1);
                    let touch_seq = self.prefix_seq;
                    self.execute_vmm_selected_actions(
                        scratch,
                        sparse.as_ref(),
                        dm.as_deref(),
                        runtime,
                        pool,
                        backend,
                        PageTier::Vram,
                        vram_boundary,
                        total_capacity,
                        !require_full_vram,
                        Some((now_ms, touch_seq)),
                        &mut report,
                    );
                }
            }

            scratch.trim_after_wave(cached_len, used_dense);
        });

        // Targeted lazy compute-stream fence: if admission may still execute on
        // `self.stream` against any `HostVmm` page or already-promoted ancestor
        // in this hit's chain (`!require_full_vram`), order `self.stream` behind
        // ONLY unsettled `copy_stream` demotions/promotions targeting a slot in
        // `chain_slots`. Doomed `require_full_vram` probes (`pages_promoted == 0`,
        // which defer via `VramTierBusy` without touching `self.stream`), settled
        // chains, and chains already covered by an earlier promotion fence emit
        // zero `cuStreamWaitEvent` calls; meanwhile, a prior L2-eviction fence
        // on an older event still advances cleanly if `chain_slots` needs a
        // newer unsettled event.
        if !require_full_vram && runtime.has_unsettled_demotions() {
            self.fence_compute_stream_for_vmm_demoted_slots(
                runtime,
                &chain_slots,
                backend,
                &mut report,
            );
        }
        if !require_full_vram && runtime.has_unsettled_promotions() {
            self.fence_compute_stream_for_vmm_promoted_slots(
                runtime,
                &chain_slots,
                backend,
                &mut report,
            );
        }

        runtime.metrics().record_tier_stats(pool.tier_stats());
        let epoch_after = runtime.migration_epoch();
        if runtime.parked_resync_epoch() != resync_before {
            self.sync_wide_parked_after_vmm_maintenance(runtime, epoch_after);
        }

        report
    }

    /// Reclaim GDDR7 VRAM pages into Host-NUMA VMM ahead of a live request
    /// admission or decode page growth when `vram_free < want_vram_free`
    /// (evicting cold idle L2 Host-VMM entries first only if demotable cold
    /// idle VRAM exists and Host-VMM is saturated), so active prefill/decode
    /// pages never spill onto PCIe `HostVmm` while cold idle checkpoints sit in
    /// GDDR7.
    /// Pre-reclaim disjoint cold VRAM pages before Phase-1 P2P page copies on
    /// `my_rank` and return the rank's destination copy count.
    pub(in crate::serve) fn pre_reclaim_phase1_dst_copies(
        &mut self,
        copies: &[crate::dual_mode::PeerPageCopy],
        my_rank: usize,
    ) -> usize {
        let count = copies
            .iter()
            .filter(|copy| copy.dst_rank == my_rank)
            .count();
        if count > 0
            && self
                .kv_pool
                .as_ref()
                .is_some_and(|pool| pool.has_host_vmm_tier() && pool.tier_stats().vram_free < count)
        {
            self.reclaim_vram_to_host_vmm(count);
        }
        count
    }

    pub(in crate::serve) fn reclaim_vram_to_host_vmm(&mut self, want_vram_free: usize) {
        let _ = self.reclaim_vram_to_host_vmm_inner(None, want_vram_free, false);
    }

    /// Admission-gated variant of [`Self::reclaim_vram_to_host_vmm`] for
    /// `ensure_fresh_vram_for_join`: skips synchronous `drain_all(backend)`, L2
    /// eviction, and swap-demote when in-flight + cold idle VRAM cannot reach
    /// `want_vram_free` (preventing synchronous GPU stream stalls on doomed
    /// `VramTierBusy` probes).
    pub(in crate::serve) fn reclaim_vram_to_host_vmm_for_admission(
        &mut self,
        want_vram_free: usize,
    ) {
        let _ = self.reclaim_vram_to_host_vmm_inner(None, want_vram_free, true);
    }

    /// Reclaim GDDR7 VRAM pages into Host-NUMA VMM ahead of a resident hit's
    /// suffix admission while strictly protecting `target_deque_idx` and its
    /// ancestor chain from demotion and L2 eviction. Returns the refreshed
    /// deque index of `target_deque_idx` if L2 eviction compacted `self.cached`.
    pub(in crate::serve) fn reclaim_vram_to_host_vmm_excluding_chain(
        &mut self,
        target_deque_idx: usize,
        want_vram_free: usize,
    ) -> usize {
        self.reclaim_vram_to_host_vmm_inner(Some(target_deque_idx), want_vram_free, true)
            .unwrap_or(target_deque_idx)
    }

    fn reclaim_vram_to_host_vmm_inner(
        &mut self,
        protect_deque_idx: Option<usize>,
        want_vram_free: usize,
        require_full_vram: bool,
    ) -> Option<usize> {
        if self.context_dead || self.abandoned_launch || want_vram_free == 0 {
            return protect_deque_idx;
        }
        let Some(pool) = self
            .kv_pool
            .as_ref()
            .filter(|p| p.has_host_vmm_tier())
            .cloned()
        else {
            return protect_deque_idx;
        };
        let stats = pool.tier_stats();
        if stats.vram_free >= want_vram_free || stats.host_vmm_capacity == 0 {
            return protect_deque_idx;
        }
        #[cfg(test)]
        if let Some(mut runtime) = self.s.test_vmm_runtime.take() {
            let mut refreshed = protect_deque_idx;
            if let Some(probe) = self.s.test_vmm_backend.clone() {
                let mut guard = probe.borrow_mut();
                let mut dyn_backend: &mut dyn VmmCopyBackend = &mut *guard;
                let report = self.reclaim_vram_to_host_vmm_excluding_with(
                    &mut runtime,
                    &pool,
                    &mut dyn_backend,
                    want_vram_free,
                    protect_deque_idx,
                    require_full_vram,
                );
                if let Some(idx) = report.updated_target_idx {
                    refreshed = Some(idx);
                }
            } else if let Some(cuda) = runtime.cuda_handle() {
                let mut backend = CudaVmmCopyBackend::new(&cuda);
                let report = self.reclaim_vram_to_host_vmm_excluding_with(
                    &mut runtime,
                    &pool,
                    &mut backend,
                    want_vram_free,
                    protect_deque_idx,
                    require_full_vram,
                );
                if let Some(idx) = report.updated_target_idx {
                    refreshed = Some(idx);
                }
            }
            self.s.test_vmm_runtime = Some(runtime);
            return refreshed;
        }
        let Some(mut runtime) = self.s.session.as_mut().and_then(|s| s.vmm_runtime.take()) else {
            return protect_deque_idx;
        };
        let mut refreshed = protect_deque_idx;
        if let Some(cuda) = runtime.cuda_handle() {
            let mut backend = CudaVmmCopyBackend::new(&cuda);
            let report = self.reclaim_vram_to_host_vmm_excluding_with(
                &mut runtime,
                &pool,
                &mut backend,
                want_vram_free,
                protect_deque_idx,
                require_full_vram,
            );
            if let Some(idx) = report.updated_target_idx {
                refreshed = Some(idx);
            }
        }
        if let Some(session) = self.s.session.as_mut() {
            session.vmm_runtime = Some(runtime);
        }
        refreshed
    }

    /// Backend-generic core of [`Self::reclaim_vram_to_host_vmm`] for
    /// deterministic CPU tests.
    #[cfg(test)]
    pub(crate) fn reclaim_vram_to_host_vmm_with<B: VmmCopyBackend>(
        &mut self,
        runtime: &mut VmmTierRuntime,
        pool: &PagePool,
        backend: &mut B,
        want_vram_free: usize,
    ) -> VmmLiveMaintenanceReport {
        self.reclaim_vram_to_host_vmm_excluding_with(
            runtime,
            pool,
            backend,
            want_vram_free,
            None,
            false,
        )
    }

    /// Backend-generic core of [`Self::reclaim_vram_to_host_vmm_excluding_chain`]
    /// and [`Self::reclaim_vram_to_host_vmm`].
    pub(crate) fn reclaim_vram_to_host_vmm_excluding_with<B: VmmCopyBackend>(
        &mut self,
        runtime: &mut VmmTierRuntime,
        pool: &PagePool,
        backend: &mut B,
        want_vram_free: usize,
        protect_deque_idx: Option<usize>,
        require_full_vram: bool,
    ) -> VmmLiveMaintenanceReport {
        let mut report = VmmLiveMaintenanceReport {
            updated_target_idx: protect_deque_idx,
            ..Default::default()
        };
        if !pool.has_host_vmm_tier() || want_vram_free == 0 {
            return report;
        }
        let resync_before = runtime.parked_resync_epoch();
        match runtime.poll_retirements(backend) {
            Ok(retired) => report.retired_leases = retired,
            Err(err) => {
                serve_err!("[  warn  ] VMM tier. live VRAM reclaim poll failed: {err:#}");
                return report;
            }
        }
        let mut stats = pool.tier_stats();
        // `DualModePeerBlockCache` holds only follower-rank immutable blocks,
        // and any block bound by Phase-1 is explicitly pinned (`readers > 0`)
        // before the copy loop; keeping `evict_unpinned_vram` active preserves
        // peer-cache-before-SessionCache priority during `phase1_source_hold`.
        if stats.vram_free < want_vram_free && !self.peer_block_cache.is_empty() {
            let need = want_vram_free.saturating_sub(stats.vram_free);
            if self
                .peer_block_cache
                .evict_unpinned_vram(need, stats.vram_capacity as u64)
                > 0
            {
                stats = pool.tier_stats();
            }
        }
        let mut in_flight_vram = runtime.in_flight_displaced_vram_pages();
        let deficit = want_vram_free.saturating_sub(stats.vram_free);
        let covered = in_flight_vram >= deficit;
        // Live reclaim needs actual free pages. Tagged promotions can hide
        // the only demotable source (or its ancestors) until settlement,
        // even when there is plenty of destination space.
        if !require_full_vram
            && deficit > 0
            && (covered
                || (in_flight_vram > 0 && self.cached.is_empty())
                || (!self.cached.is_empty()
                    && ((in_flight_vram > 0 && runtime.has_unsettled_promotions())
                        || (stats.host_vmm_free < deficit.saturating_sub(in_flight_vram)
                            && runtime.retirements().held_displaced_pages() > in_flight_vram))))
        {
            match runtime.drain_all(backend) {
                Ok(retired) => {
                    report.retired_leases = report.retired_leases.saturating_add(retired);
                    stats = pool.tier_stats();
                    in_flight_vram = runtime.in_flight_displaced_vram_pages();
                }
                Err(err) => {
                    serve_err!("[  warn  ] VMM tier. live VRAM reclaim drain failed: {err:#}");
                    runtime.metrics().record_tier_stats(pool.tier_stats());
                    if runtime.parked_resync_epoch() != resync_before {
                        self.sync_wide_parked_after_vmm_maintenance(
                            runtime,
                            runtime.migration_epoch(),
                        );
                    }
                    return report;
                }
            }
        }
        if stats.vram_free >= want_vram_free
            || self.cached.is_empty()
            || (require_full_vram && covered)
        {
            runtime.metrics().record_tier_stats(stats);
            if runtime.parked_resync_epoch() != resync_before {
                self.sync_wide_parked_after_vmm_maintenance(runtime, runtime.migration_epoch());
            }
            return report;
        }

        let target_identity = protect_deque_idx
            .and_then(|idx| self.cached.get(idx))
            .map(|entry| (entry.slot, entry.seq));
        let mut chain_slots = match protect_deque_idx {
            Some(idx) if idx < self.cached.len() => self.resolve_cached_chain(idx).1,
            _ => Vec::new(),
        };
        if !self.phase1_source_hold.active_pages.is_empty() {
            for entry in &self.cached {
                if entry.slot >= 0
                    && entry
                        .lease
                        .as_ref()
                        .is_some_and(|lease| self.phase1_source_hold_overlaps_lease(lease))
                    && !chain_slots.contains(&entry.slot)
                {
                    chain_slots.push(entry.slot);
                }
            }
        }

        let vram_boundary = stats.vram_capacity as u64;
        let total_capacity = stats.vram_capacity.saturating_add(stats.host_vmm_capacity) as u64;
        let dm: Option<Arc<DualModeWorldState>> =
            self.rank_world_ref().and_then(|w| w.dual_mode_arc());
        let now_ms = self.cache_now_ms();
        let (preparked_buf, preparked_len) = self.host_tier.preparked_seqs();
        let host_prepark_slot = self.host_tier.active_prepark_slot();

        with_live_scratch(|scratch| {
            let mut cached_len = self.cached.len();
            let mut used_dense = scratch.try_build_dense(
                &self.cached,
                dm.as_deref(),
                self.rank,
                host_prepark_slot,
                runtime,
            );
            let mut sparse = if used_dense {
                None
            } else {
                Some(SparseSlotGraph::build(
                    &self.cached,
                    dm.as_deref(),
                    self.rank,
                    host_prepark_slot,
                    runtime,
                ))
            };
            let pinned_anchors = self.continuations.snapshot_pinned_anchors(now_ms);
            let evict_ctx = EvictionContext::new(
                &preparked_buf[..preparked_len],
                Some(&self.host_tier.prefix_hits),
            )
            .with_pinned_anchors(pinned_anchors.as_deref());
            let vram_deficit = want_vram_free.saturating_sub(stats.vram_free);
            // Pending async D2H source leases still count as in use and will
            // return to VRAM once the copy event retires, so both admission
            // (`require_full_vram`) and live reclaim (`!require_full_vram`)
            // discount them from the pages that still need a new demotion.
            let extra_needed = vram_deficit.saturating_sub(in_flight_vram);
            self.select_cold_vram_demote_actions(
                scratch,
                sparse.as_mut(),
                now_ms,
                &evict_ctx,
                vram_boundary,
                extra_needed,
                &chain_slots,
                false,
            );
            let demotable_vram_pages: usize =
                scratch.selected_actions.iter().map(|a| a.pages).sum();
            if demotable_vram_pages == 0
                || (require_full_vram && demotable_vram_pages < extra_needed)
            {
                scratch.trim_after_wave(cached_len, used_dense);
                return;
            }
            // Only evict cold idle L2 Host-VMM entries when cold idle VRAM
            // actually exists to demote into the freed L2 space, so an
            // active-saturated rank waiting on `VramTierBusy` never evicts warm
            // L2 history for zero reclaimed VRAM.
            let mut reselect_needed = demotable_vram_pages > extra_needed;
            if stats.host_vmm_free < demotable_vram_pages {
                let need_l2 = demotable_vram_pages.saturating_sub(stats.host_vmm_free);
                if !self.peer_block_cache.is_empty()
                    && self
                        .peer_block_cache
                        .evict_unpinned_host_vmm(need_l2, vram_boundary)
                        > 0
                {
                    stats = pool.tier_stats();
                }
                if stats.host_vmm_free < demotable_vram_pages && !self.cached.is_empty() {
                    let need_l2 = demotable_vram_pages
                        .saturating_sub(stats.host_vmm_free)
                        .min(stats.host_vmm_in_use);
                    if need_l2 > 0 {
                        let ring_key_before_evict =
                            (self.cached.ring_id(), self.cached.digest_epoch());
                        let evicted_slots = self.evict_idle_host_vmm_pages_with_fence_slots(
                            need_l2,
                            &chain_slots,
                            |serving, evicted_slots| {
                                if runtime.has_unsettled_demotions() {
                                    serving.fence_compute_stream_for_vmm_demoted_slots(
                                        runtime,
                                        evicted_slots,
                                        backend,
                                        &mut report,
                                    );
                                }
                                if runtime.has_unsettled_promotions() {
                                    serving.fence_compute_stream_for_vmm_promoted_slots(
                                        runtime,
                                        evicted_slots,
                                        backend,
                                        &mut report,
                                    );
                                }
                            },
                        );
                        let evicted = evicted_slots.len();
                        if evicted > 0 {
                            self.retire_wide_parked_after_l2_eviction(
                                dm.as_deref(),
                                runtime,
                                evicted_slots,
                                ring_key_before_evict,
                            );
                            report.evicted_host_vmm_entries =
                                report.evicted_host_vmm_entries.saturating_add(evicted);
                            stats = pool.tier_stats();
                            // A targeted fence callback can fail closed into
                            // `runtime.drain_all`, retiring pre-existing
                            // displaced VRAM leases while L2 eviction runs.
                            // Refresh the pending-return credit alongside the
                            // post-eviction tier stats so it is never
                            // double-subtracted from the remaining deficit.
                            in_flight_vram = runtime.in_flight_displaced_vram_pages();
                            if let Some((target_slot, target_seq)) = target_identity {
                                let Some(new_idx) = self
                                    .cached
                                    .iter()
                                    .position(|e| e.slot == target_slot && e.seq == target_seq)
                                else {
                                    scratch.trim_after_wave(self.cached.len(), used_dense);
                                    return;
                                };
                                report.updated_target_idx = Some(new_idx);
                                chain_slots = self.resolve_cached_chain(new_idx).1;
                            }
                            cached_len = self.cached.len();
                            used_dense = scratch.try_build_dense(
                                &self.cached,
                                dm.as_deref(),
                                self.rank,
                                host_prepark_slot,
                                runtime,
                            );
                            sparse = if used_dense {
                                None
                            } else {
                                Some(SparseSlotGraph::build(
                                    &self.cached,
                                    dm.as_deref(),
                                    self.rank,
                                    host_prepark_slot,
                                    runtime,
                                ))
                            };
                            reselect_needed = true;
                        }
                    }
                }
                if stats.host_vmm_free < demotable_vram_pages {
                    reselect_needed = true;
                }
            }
            let post_evict_deficit = want_vram_free
                .saturating_sub(stats.vram_free)
                .saturating_sub(in_flight_vram);
            if post_evict_deficit == 0
                || stats.host_vmm_free == 0
                || (require_full_vram && stats.host_vmm_free < post_evict_deficit)
            {
                scratch.trim_after_wave(cached_len, used_dense);
                return;
            }
            if reselect_needed {
                let pinned_anchors = self.continuations.snapshot_pinned_anchors(now_ms);
                let evict_ctx = EvictionContext::new(
                    &preparked_buf[..preparked_len],
                    Some(&self.host_tier.prefix_hits),
                )
                .with_pinned_anchors(pinned_anchors.as_deref());
                let need = post_evict_deficit.min(stats.host_vmm_free);
                self.select_cold_vram_demote_actions(
                    scratch,
                    sparse.as_mut(),
                    now_ms,
                    &evict_ctx,
                    vram_boundary,
                    need,
                    &chain_slots,
                    false,
                );
            }
            if !scratch.selected_actions.is_empty() {
                self.execute_vmm_selected_actions(
                    scratch,
                    sparse.as_ref(),
                    dm.as_deref(),
                    runtime,
                    pool,
                    backend,
                    PageTier::HostVmm,
                    vram_boundary,
                    total_capacity,
                    false,
                    None,
                    &mut report,
                );
            }
            scratch.trim_after_wave(cached_len, used_dense);
        });

        // Only live decode growth / idle ranks (`!require_full_vram`) need the
        // displaced page leases returned before returning; admission probes
        // (`require_full_vram`) let the running GPU wave overlap async D2H
        // demotion. One FIFO drain phase after selection still synchronizes
        // each outstanding event before releasing its displaced leases.
        //
        // When selection still came up short while unsettled promotions exist
        // with `in_flight_vram == 0`, drain lazily once here (never eagerly
        // before selection) and retry once only if at least one unsettled
        // promotion settled.
        let unsettled_promoted_before = if !require_full_vram
            && runtime.has_unsettled_promotions()
            && pool
                .tier_stats()
                .vram_free
                .saturating_add(report.pages_demoted)
                < want_vram_free
        {
            runtime.unsettled_promoted_slot_count()
        } else {
            0
        };
        let had_unsettled_shortfall = unsettled_promoted_before > 0;
        if !require_full_vram
            && (report.pages_demoted > 0 || in_flight_vram > 0 || had_unsettled_shortfall)
        {
            match runtime.drain_all(backend) {
                Ok(retired) => {
                    report.retired_leases = report.retired_leases.saturating_add(retired);
                    if had_unsettled_shortfall
                        && runtime.unsettled_promoted_slot_count() < unsettled_promoted_before
                        && pool.tier_stats().vram_free < want_vram_free
                    {
                        let retry = self.reclaim_vram_to_host_vmm_excluding_with(
                            runtime,
                            pool,
                            backend,
                            want_vram_free,
                            report.updated_target_idx,
                            require_full_vram,
                        );
                        report.retired_leases =
                            report.retired_leases.saturating_add(retry.retired_leases);
                        report.entries_migrated = report
                            .entries_migrated
                            .saturating_add(retry.entries_migrated);
                        report.pages_demoted =
                            report.pages_demoted.saturating_add(retry.pages_demoted);
                        report.pages_promoted =
                            report.pages_promoted.saturating_add(retry.pages_promoted);
                        report.descendants_updated = report
                            .descendants_updated
                            .saturating_add(retry.descendants_updated);
                        report.skipped_p2p_pinned = report
                            .skipped_p2p_pinned
                            .saturating_add(retry.skipped_p2p_pinned);
                        report.evicted_host_vmm_entries = report
                            .evicted_host_vmm_entries
                            .saturating_add(retry.evicted_host_vmm_entries);
                        report.updated_target_idx = retry.updated_target_idx;
                        report.compute_stream_fenced |= retry.compute_stream_fenced;
                        report.pcie_bytes = report.pcie_bytes.saturating_add(retry.pcie_bytes);
                        report.gddr7_d2d_bytes =
                            report.gddr7_d2d_bytes.saturating_add(retry.gddr7_d2d_bytes);
                    }
                }
                Err(err) => {
                    serve_err!(
                        "[  warn  ] VMM tier. live VRAM reclaim sync drain failed closed: {err:#}"
                    );
                }
            }
        }

        runtime.metrics().record_tier_stats(pool.tier_stats());
        if runtime.parked_resync_epoch() != resync_before {
            self.sync_wide_parked_after_vmm_maintenance(runtime, runtime.migration_epoch());
        }
        report
    }

    /// Incrementally retire L2-evicted `CachedPrefix` slots from
    /// `wide_parked_sync` (and any non-snapshot checkpoints from
    /// `DualModeLiveState`) in `O(k)` while keeping `wide_parked_sync`'s dirty
    /// signature warm across `ring_key_before -> ring_key_after`.
    fn retire_wide_parked_after_l2_eviction(
        &self,
        dm: Option<&DualModeWorldState>,
        runtime: &VmmTierRuntime,
        mut evicted_slots: Vec<i64>,
        ring_key_before: (u64, u64),
    ) {
        if evicted_slots.is_empty() {
            return;
        }
        let Some(dm_ref) = dm else {
            return;
        };
        evicted_slots.sort_unstable();
        evicted_slots.dedup();
        let ring_key_after = (self.cached.ring_id(), self.cached.digest_epoch());
        let epoch = runtime.migration_epoch();
        dm_ref.retire_rank_wide_parked_demoted_slots(
            self.rank,
            &evicted_slots,
            self.cached_head_sig(),
            ring_key_before,
            ring_key_after,
            self.vmm_vram_page_limit(),
            epoch,
            epoch,
        );
    }

    /// Immediately synchronize `DualModeWorldState`'s authoritative Wide parked
    /// checkpoints using the post-migration `vmm_migration_epoch` so sibling
    /// ranks never observe stale freed VRAM page IDs or unsettled promoted VRAM
    /// pages (and newly settled promotions / partial-retire resyncs publish
    /// promptly).
    fn sync_wide_parked_after_vmm_maintenance(
        &self,
        runtime: &VmmTierRuntime,
        vmm_migration_epoch: u64,
    ) {
        let Some(dm) = self.rank_world_ref().and_then(|w| w.dual_mode()) else {
            return;
        };
        if !self.session_cache {
            return;
        }
        let sig = self.cached_head_sig();
        let page_tokens = self.page_tokens.max(1);
        let overflow_epoch = self.poll_wide_parked_overflow_epoch();
        dm.sync_rank_wide_parked_checkpoints_with_sources(
            self.rank,
            sig,
            (self.cached.ring_id(), self.cached.digest_epoch()),
            &self.cached,
            page_tokens,
            self.mtp,
            self.vmm_vram_page_limit(),
            vmm_migration_epoch,
            overflow_epoch,
            |slot| self.wide_parked_snapshot_source_with_runtime(Some(runtime), slot),
            crate::dual_mode::runtime::ParkedCheckpointSyncMode::Incremental,
        );
    }

    /// Wave-boundary Two-Tier VMM maintenance hook called from
    /// [`Self::adopt_deferred_host_rows`].
    ///
    /// Returns immediately in one branch on single-tier pure-VRAM boots.
    pub(in crate::serve) fn step_vmm_tier_maintenance(&mut self) {
        let Some(pool) = self
            .kv_pool
            .as_ref()
            .filter(|p| p.has_host_vmm_tier())
            .cloned()
        else {
            return;
        };
        let Some(mut runtime) = self.s.session.as_mut().and_then(|s| s.vmm_runtime.take()) else {
            return;
        };
        if let Some(cuda) = runtime.cuda_handle() {
            let mut backend = CudaVmmCopyBackend::new(&cuda);
            let _ = self.step_vmm_tier_maintenance_with(&mut runtime, &pool, &mut backend);
        }
        if let Some(session) = self.s.session.as_mut() {
            session.vmm_runtime = Some(runtime);
        }
    }

    /// Backend-generic core of [`Self::step_vmm_tier_maintenance`] so CPU tests
    /// exercise the exact live `Serving` + `CachedRing` + `PagePool` +
    /// `DualModeWorldState` path with a mock backend.
    pub(crate) fn step_vmm_tier_maintenance_with<B: VmmCopyBackend>(
        &mut self,
        runtime: &mut VmmTierRuntime,
        pool: &PagePool,
        backend: &mut B,
    ) -> VmmLiveMaintenanceReport {
        let mut report = VmmLiveMaintenanceReport::default();
        if !pool.has_host_vmm_tier() {
            return report;
        }
        let resync_before = runtime.parked_resync_epoch();

        match runtime.poll_retirements(backend) {
            Ok(retired) => report.retired_leases = retired,
            Err(err) => {
                serve_err!("[  warn  ] VMM tier. retirement poll failed: {err:#}");
                return report;
            }
        }

        let mut stats = pool.tier_stats();
        runtime.metrics().record_tier_stats(stats);
        let policy = runtime.config().policy;

        // Proactive L2 Host-NUMA VMM eviction cushion (`95% -> 92%` hysteresis):
        // keep an 8% free L2 cushion (and at least one demotion step when VRAM
        // is at/above `demote_high_water_bps`) by evicting only the coldest idle
        // `HostVmm`-resident chains, never pure-VRAM chains, so sustained multi-hour
        // soaks never hit a `host_vmm_free == 0` thrash cliff.
        if stats.host_vmm_capacity > 0
            && self.phase1_source_hold.active_pages.is_empty()
            && (!self.cached.is_empty() || !self.peer_block_cache.is_empty())
        {
            let host_used_bps = ((u128::from(stats.host_vmm_in_use as u64) * 10_000)
                / u128::from(stats.host_vmm_capacity as u64))
                as u16;
            if host_used_bps >= HOST_VMM_EVICT_HIGH_WATER_BPS {
                let target_host_used = ((u128::from(stats.host_vmm_capacity as u64)
                    * u128::from(HOST_VMM_EVICT_TARGET_BPS))
                    / 10_000) as usize;
                let cushion_free = stats
                    .host_vmm_capacity
                    .saturating_sub(target_host_used)
                    .max(1);
                let usable_vram = stats.vram_capacity.saturating_sub(stats.vram_reserved);
                let vram_used_bps = if usable_vram == 0 {
                    0
                } else {
                    ((u128::from(stats.vram_in_use as u64) * 10_000)
                        / u128::from(usable_vram as u64)) as u32
                };
                let step_want_demote = if vram_used_bps >= policy.demote_high_water_bps
                    && runtime.latent_bytes_per_page() > 0
                {
                    let target_vram_used = ((u128::from(usable_vram as u64)
                        * u128::from(policy.demote_low_water_bps))
                        / 10_000) as usize;
                    let in_flight_vram = runtime.in_flight_displaced_vram_pages();
                    let vram_excess = stats
                        .vram_in_use
                        .saturating_sub(in_flight_vram)
                        .saturating_sub(target_vram_used);
                    let budget_pages = (policy.effective_max_demote_bytes_per_step(vram_used_bps)
                        / runtime.latent_bytes_per_page())
                        as usize;
                    vram_excess.min(budget_pages)
                } else {
                    0
                };
                let target_free = cushion_free
                    .max(step_want_demote)
                    .min(stats.host_vmm_capacity);
                let mut need_l2_evict = target_free.saturating_sub(stats.host_vmm_free);
                // Reclaim lower-priority unpinned follower `peer_block_cache`
                // Host-VMM blocks before evicting `SessionCache` checkpoints
                // (leaving VRAM peer blocks untouched).
                if need_l2_evict > 0
                    && !self.peer_block_cache.is_empty()
                    && self
                        .peer_block_cache
                        .evict_unpinned_host_vmm(need_l2_evict, stats.vram_capacity as u64)
                        > 0
                {
                    stats = pool.tier_stats();
                    runtime.metrics().record_tier_stats(stats);
                    need_l2_evict = target_free.saturating_sub(stats.host_vmm_free);
                }
                if need_l2_evict > 0 && !self.cached.is_empty() {
                    let ring_key_before_evict = (self.cached.ring_id(), self.cached.digest_epoch());
                    let evicted_slots = self.evict_idle_host_vmm_pages_with_fence_slots(
                        need_l2_evict,
                        &[],
                        |serving, evicted_slots| {
                            if runtime.has_unsettled_demotions() {
                                serving.fence_compute_stream_for_vmm_demoted_slots(
                                    runtime,
                                    evicted_slots,
                                    backend,
                                    &mut report,
                                );
                            }
                            if runtime.has_unsettled_promotions() {
                                serving.fence_compute_stream_for_vmm_promoted_slots(
                                    runtime,
                                    evicted_slots,
                                    backend,
                                    &mut report,
                                );
                            }
                        },
                    );
                    let evicted = evicted_slots.len();
                    if evicted > 0 {
                        let dm: Option<Arc<DualModeWorldState>> =
                            self.rank_world_ref().and_then(|w| w.dual_mode_arc());
                        self.retire_wide_parked_after_l2_eviction(
                            dm.as_deref(),
                            runtime,
                            evicted_slots,
                            ring_key_before_evict,
                        );
                        report.evicted_host_vmm_entries =
                            report.evicted_host_vmm_entries.saturating_add(evicted);
                        stats = pool.tier_stats();
                        runtime.metrics().record_tier_stats(stats);
                    }
                }
            }
        }

        let Some((target_tier, mut remaining_budget)) =
            vmm_rebalance_page_budget(stats, runtime.latent_bytes_per_page(), policy)
        else {
            if runtime.parked_resync_epoch() != resync_before {
                self.sync_wide_parked_after_vmm_maintenance(runtime, runtime.migration_epoch());
            }
            return report;
        };
        // Never demote VRAM pages to Host-NUMA VMM (or evict VRAM
        // `peer_block_cache` pages) while a `Wide -> Narrow` Phase-1 mirror is
        // reading owner VRAM pages over PCIe BAR1: a live lane finishing
        // mid-Phase-1 may publish a brand-new unpinned `CachedPrefix` owning
        // `active_pages` that was not present when `arm_phase1_source_hold`
        // ran, and VMM demotion drops its old VRAM `PageLease` directly inside
        // `vmm_controller`. Promotions (`HostVmm -> Vram`) remain safe.
        if target_tier == PageTier::HostVmm && !self.phase1_source_hold.active_pages.is_empty() {
            if runtime.parked_resync_epoch() != resync_before {
                self.sync_wide_parked_after_vmm_maintenance(runtime, runtime.migration_epoch());
            }
            return report;
        }
        // Reclaim unpinned dual-mode follower `peer_block_cache` VRAM pages
        // BEFORE demoting `SessionCache` checkpoints from GDDR7 VRAM into
        // Host-NUMA VMM over PCIe. Follower mirror blocks have no snapshot row
        // and are strictly lower-priority than resident `SessionCache`
        // checkpoints (preserving BAR1 P2P visibility to sibling ranks and
        // avoiding a perpetual `SessionCache -> HostVmm` PCIe demotion loop
        // whenever `peer_block_cache` pushes VRAM over `demote_high_water_bps`).
        let mut in_flight_vram = 0;
        if target_tier == PageTier::HostVmm {
            // In-flight D2H leases still count as in use, but will return to
            // the pool without another eviction or copy. Credit them against
            // both peer reclamation and the post-reclaim demotion budget.
            in_flight_vram = runtime.in_flight_displaced_vram_pages();
            let usable_vram = stats.vram_capacity.saturating_sub(stats.vram_reserved);
            let target_in_use = ((u128::from(usable_vram as u64)
                * u128::from(policy.demote_low_water_bps))
                / 10_000) as usize;
            let excess = |used: usize| {
                used.saturating_sub(in_flight_vram)
                    .saturating_sub(target_in_use)
            };
            let need_vram = excess(stats.vram_in_use);
            if need_vram > 0
                && !self.peer_block_cache.is_empty()
                && self
                    .peer_block_cache
                    .evict_unpinned_vram(need_vram, stats.vram_capacity as u64)
                    > 0
            {
                stats = pool.tier_stats();
                runtime.metrics().record_tier_stats(stats);
                // Strict hysteresis: no same-step swing to promotion.
                remaining_budget =
                    match vmm_rebalance_page_budget(stats, runtime.latent_bytes_per_page(), policy)
                    {
                        Some((PageTier::HostVmm, next_budget)) => next_budget,
                        _ => 0,
                    };
            }
            remaining_budget = remaining_budget.min(excess(stats.vram_in_use));
        }
        if remaining_budget == 0 || self.cached.is_empty() {
            if runtime.parked_resync_epoch() != resync_before {
                self.sync_wide_parked_after_vmm_maintenance(runtime, runtime.migration_epoch());
            }
            return report;
        }

        let vram_boundary = stats.vram_capacity as u64;
        let total_capacity = stats.vram_capacity.saturating_add(stats.host_vmm_capacity) as u64;
        let want_demote = target_tier == PageTier::HostVmm;

        let dm: Option<Arc<DualModeWorldState>> =
            self.rank_world_ref().and_then(|w| w.dual_mode_arc());
        let now_ms = self.cache_now_ms();
        let (preparked_buf, preparked_len) = self.host_tier.preparked_seqs();
        let host_prepark_slot = self.host_tier.active_prepark_slot();
        let cached_len = self.cached.len();

        with_live_scratch(|scratch| {
            let used_dense = scratch.try_build_dense(
                &self.cached,
                dm.as_deref(),
                self.rank,
                host_prepark_slot,
                runtime,
            );
            let mut sparse = if used_dense {
                None
            } else {
                Some(SparseSlotGraph::build(
                    &self.cached,
                    dm.as_deref(),
                    self.rank,
                    host_prepark_slot,
                    runtime,
                ))
            };

            let pinned_anchors = self.continuations.snapshot_pinned_anchors(now_ms);
            let evict_ctx = EvictionContext::new(
                &preparked_buf[..preparked_len],
                Some(&self.host_tier.prefix_hits),
            )
            .with_pinned_anchors(pinned_anchors.as_deref());
            if want_demote {
                let usable_vram = stats.vram_capacity.saturating_sub(stats.vram_reserved);
                let vram_used_bps = if usable_vram == 0 {
                    0
                } else {
                    ((u128::from(stats.vram_in_use as u64) * 10_000)
                        / u128::from(usable_vram as u64)) as u32
                };
                // First select strictly cold (`!active`) or probationary
                // (`protection_tier <= 1`) entries so active-window reused and
                // shared multi-turn sessions stay in GDDR7 across the
                // `[demote_high_water_bps, demote_urgent_water_bps)` headroom
                // instead of ping-ponging across PCIe down to
                // `demote_low_water_bps`.
                self.select_cold_vram_demote_actions(
                    scratch,
                    sparse.as_mut(),
                    now_ms,
                    &evict_ctx,
                    vram_boundary,
                    remaining_budget,
                    &[],
                    true,
                );
                // Only once VRAM reaches `demote_urgent_water_bps` (default
                // 97.5%) and cold/probationary pages cannot restore the urgent
                // cushion (`urgent - 2.5%`, default 95%), trim oldest hot
                // active-window sessions just enough to restore that cushion
                // (preserving the live decode-growth reserve without draining
                // hot sessions all the way down to `demote_low_water_bps`).
                if vram_used_bps >= policy.demote_urgent_water_bps {
                    let cold_pages: usize = scratch.selected_actions.iter().map(|a| a.pages).sum();
                    let urgent_target_bps = policy
                        .demote_urgent_water_bps
                        .saturating_sub(URGENT_HOT_TRIM_CUSHION_BPS)
                        .max(policy.demote_low_water_bps);
                    let target_hot_used = ((u128::from(usable_vram as u64)
                        * u128::from(urgent_target_bps))
                        / 10_000) as usize;
                    let urgent_hot_excess = stats
                        .vram_in_use
                        .saturating_sub(in_flight_vram)
                        .saturating_sub(target_hot_used);
                    if cold_pages < urgent_hot_excess {
                        let urgent_budget = remaining_budget.min(urgent_hot_excess);
                        self.select_cold_vram_demote_actions(
                            scratch,
                            sparse.as_mut(),
                            now_ms,
                            &evict_ctx,
                            vram_boundary,
                            urgent_budget,
                            &[],
                            false,
                        );
                    }
                }
            } else {
                if let Some(sp) = sparse.as_mut() {
                    sp.ensure_subtree_heat(&self.cached, now_ms, &evict_ctx);
                } else {
                    scratch.ensure_subtree_heat_dense(&self.cached, now_ms, &evict_ctx);
                }
                scratch.promote_heap.clear();
                let remaining_u128 = remaining_budget as u128;
                let mut heap_pages = 0u128;
                let (s0, s1) = self.cached.as_slices();
                for (idx, entry) in s0.iter().chain(s1.iter()).enumerate() {
                    if entry.in_use
                        || entry.shared_readers > 0
                        || entry.row_reuse_inflight
                        || entry.poisoned
                        || !entry.snapshot_pages.is_empty()
                        || entry.slot < 0
                    {
                        continue;
                    }
                    let blocked = if let Some(ref sp) = sparse {
                        sp.is_blocked(entry.slot)
                    } else {
                        scratch.dense_slot_blocked(entry.slot)
                    };
                    if blocked {
                        continue;
                    }
                    let Some(lease) = entry.lease.as_ref() else {
                        continue;
                    };
                    let eligible_pages =
                        lease.host_vmm_pages_in_range(vram_boundary, total_capacity);
                    if eligible_pages == 0 {
                        continue;
                    }
                    let Some(own_offset) = entry.pages.len().checked_sub(lease.len()) else {
                        continue;
                    };

                    let desc_heat = if let Some(ref sp) = sparse {
                        sp.subtree_heat(entry.slot)
                    } else {
                        scratch.dense_subtree_heat(entry.slot)
                    };
                    let (hit_count, last_used, seq, slot) =
                        effective_vmm_entry_rank(entry, desc_heat, now_ms, &evict_ctx);

                    if heap_pages >= remaining_u128 {
                        if let Some(worst) = scratch.promote_heap.peek() {
                            if (Reverse(hit_count), Reverse(last_used), seq, slot, idx)
                                > (
                                    worst.rev_hit_count,
                                    worst.rev_last_used,
                                    worst.seq,
                                    worst.slot,
                                    worst.deque_idx,
                                )
                            {
                                continue;
                            }
                        }
                    }

                    if !aligned_lease_tail(lease.pages(), &entry.pages[own_offset..]) {
                        continue;
                    }

                    let item = PromoteHeapItem {
                        rev_hit_count: Reverse(hit_count),
                        rev_last_used: Reverse(last_used),
                        seq,
                        slot,
                        deque_idx: idx,
                        own_offset,
                        eligible_pages,
                    };
                    scratch.promote_heap.push(item);
                    heap_pages += eligible_pages as u128;
                    while let Some(worst) = scratch.promote_heap.peek() {
                        let wp = worst.eligible_pages as u128;
                        if heap_pages - wp >= remaining_u128 {
                            heap_pages -= wp;
                            scratch.promote_heap.pop();
                        } else {
                            break;
                        }
                    }
                }
                scratch.finalize_selected_actions(PageTier::Vram, remaining_budget);
            }
            if !scratch.selected_actions.is_empty() {
                self.execute_vmm_selected_actions(
                    scratch,
                    sparse.as_ref(),
                    dm.as_deref(),
                    runtime,
                    pool,
                    backend,
                    target_tier,
                    vram_boundary,
                    total_capacity,
                    true,
                    None,
                    &mut report,
                );
            }

            scratch.trim_after_wave(cached_len, used_dense);
        });

        runtime.metrics().record_tier_stats(pool.tier_stats());
        let epoch_after = runtime.migration_epoch();
        if runtime.parked_resync_epoch() != resync_before {
            self.sync_wide_parked_after_vmm_maintenance(runtime, epoch_after);
        }

        report
    }

    /// Select up to `budget` pages from the coldest eligible idle VRAM entries
    /// in `self.cached` into `scratch.selected_actions`, skipping any entry
    /// sharing a slot with the protected chain.
    ///
    /// When `skip_hot_protected` is `true` (non-urgent proactive background
    /// maintenance below `demote_urgent_water_bps`), entries whose subtree-aware
    /// effective priority has `protection_tier >= 2 && active == true`
    /// ([`is_hot_active_vmm_priority`]) are skipped so hot multi-turn sessions
    /// and their active ancestor chains stay resident in GDDR7 VRAM.
    #[allow(clippy::too_many_arguments)]
    fn select_cold_vram_demote_actions(
        &self,
        scratch: &mut VmmLiveScratch,
        mut sparse: Option<&mut SparseSlotGraph>,
        now_ms: u64,
        evict_ctx: &EvictionContext<'_>,
        vram_boundary: u64,
        budget: usize,
        excluded_slots: &[i64],
        skip_hot_protected: bool,
    ) {
        scratch.demote_heap.clear();
        scratch.selected_actions.clear();
        if budget == 0 {
            return;
        }
        // Every protected index contributes its slot, including aliases. Mark
        // those slots once rather than scanning two chain slices per row.
        // Subtree collection starts a fresh visit generation after selection.
        let excluded_gen = scratch.next_visit_gen();
        if let Some(sp) = sparse.as_deref_mut() {
            sp.ensure_subtree_heat(&self.cached, now_ms, evict_ctx);
            sp.mark_pinned_anchor_subtrees(&self.cached, evict_ctx, &mut scratch.subtree_slots);
            scratch.subtree_slots.extend_from_slice(excluded_slots);
            scratch.subtree_slots.sort_unstable();
        } else {
            scratch.ensure_subtree_heat_dense(&self.cached, now_ms, evict_ctx);
            scratch.mark_pinned_anchor_ancestors_dense(&self.cached, evict_ctx, excluded_gen);
            for &slot in excluded_slots {
                if let Ok(idx) = usize::try_from(slot) {
                    if let Some(node) = scratch.nodes.get_mut(idx) {
                        node.visit_gen = excluded_gen;
                    }
                }
            }
        }
        let sparse_ref = sparse.as_deref();
        let remaining_u128 = budget as u128;
        let mut heap_pages = 0u128;
        let (s0, s1) = self.cached.as_slices();
        for (idx, entry) in s0.iter().chain(s1.iter()).enumerate() {
            if entry.in_use
                || entry.shared_readers > 0
                || entry.row_reuse_inflight
                || entry.poisoned
                || !entry.snapshot_pages.is_empty()
                || entry.slot < 0
            {
                continue;
            }
            let blocked = if let Some(sp) = sparse_ref {
                sp.is_demote_blocked(entry.slot)
                    || scratch.subtree_slots.binary_search(&entry.slot).is_ok()
            } else {
                scratch.dense_slot_demote_blocked(entry.slot, excluded_gen)
            };
            if blocked {
                continue;
            }
            let Some(lease) = entry.lease.as_ref() else {
                continue;
            };
            if self.phase1_source_hold_overlaps_lease(lease) {
                continue;
            }
            let eligible_pages = lease.pages_below(vram_boundary);
            if eligible_pages == 0 {
                continue;
            }
            let Some(own_offset) = entry.pages.len().checked_sub(lease.len()) else {
                continue;
            };

            let desc_heat = if let Some(sp) = sparse_ref {
                sp.subtree_heat(entry.slot)
            } else {
                scratch.dense_subtree_heat(entry.slot)
            };
            let (hit_count, last_used, seq, slot) =
                effective_vmm_entry_rank(entry, desc_heat, now_ms, evict_ctx);
            if skip_hot_protected && is_hot_active_vmm_priority(hit_count) {
                continue;
            }

            if heap_pages >= remaining_u128 {
                if let Some(worst) = scratch.demote_heap.peek() {
                    match (hit_count, last_used).cmp(&(worst.hit_count, worst.last_used)) {
                        Ordering::Greater => continue,
                        Ordering::Equal => {
                            let worst_pages = worst.rev_eligible_pages.0;
                            if eligible_pages < worst_pages
                                || (eligible_pages == worst_pages
                                    && (seq, slot, idx) > (worst.seq, worst.slot, worst.deque_idx))
                            {
                                continue;
                            }
                        }
                        Ordering::Less => {}
                    }
                }
            }

            if !aligned_lease_tail(lease.pages(), &entry.pages[own_offset..]) {
                continue;
            }

            let item = DemoteHeapItem {
                hit_count,
                last_used,
                rev_eligible_pages: Reverse(eligible_pages),
                seq,
                slot,
                deque_idx: idx,
                own_offset,
            };
            if heap_pages >= remaining_u128 {
                if let Some(worst) = scratch.demote_heap.peek() {
                    if item >= *worst {
                        continue;
                    }
                }
            }
            scratch.demote_heap.push(item);
            heap_pages += eligible_pages as u128;
            while let Some(worst) = scratch.demote_heap.peek() {
                let wp = worst.rev_eligible_pages.0 as u128;
                if heap_pages - wp >= remaining_u128 {
                    heap_pages -= wp;
                    scratch.demote_heap.pop();
                } else {
                    break;
                }
            }
        }
        scratch.finalize_selected_actions(PageTier::HostVmm, budget);
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_vmm_selected_actions<B: VmmCopyBackend>(
        &mut self,
        scratch: &mut VmmLiveScratch,
        sparse: Option<&SparseSlotGraph>,
        dm: Option<&DualModeWorldState>,
        runtime: &mut VmmTierRuntime,
        pool: &PagePool,
        backend: &mut B,
        target_tier: PageTier,
        vram_boundary: u64,
        total_capacity: u64,
        fence_compute_on_promote: bool,
        hit_promote_touch: Option<(u64, u64)>,
        report: &mut VmmLiveMaintenanceReport,
    ) {
        let epoch_before = runtime.migration_epoch();
        let ring_key_before = (self.cached.ring_id(), self.cached.digest_epoch());
        scratch.invalidated_slots.clear();
        scratch.demoted_slots.clear();
        scratch.unsettled_demoted_slots.clear();
        scratch.promoted_slots.clear();
        let mut promoted_pages = Vec::new();
        let mut promoted_pages_complete = true;
        let mut wave_displaced: Vec<PageLease> = Vec::with_capacity(scratch.selected_actions.len());

        for action_idx in 0..scratch.selected_actions.len() {
            let action = scratch.selected_actions[action_idx];
            let deque_idx = action.deque_idx;
            let own_offset = action.own_offset;
            let Some(entry_slot) = self.cached.get(deque_idx).map(|e| e.slot) else {
                continue;
            };

            // Collect `entry_slot` and every idle descendant slot in its chain so
            // we atomically retire their BAR1 P2P advertisements before mutating
            // any physical page ID (failing closed if any peer acquired a pin
            // concurrently, and forcing a DualMode resync if earlier slots in the
            // subtree were already retired).
            if let Some(sp) = sparse {
                sp.collect_subtree(entry_slot, &mut scratch.subtree_slots);
            } else {
                scratch.collect_subtree_dense(entry_slot as usize);
            }

            let mut retired_any = false;
            if let Some(dm_ref) = dm {
                let mut poller = self.peer_wide_event_poller(dm_ref);
                match retire_subtree_for_vmm_migration_with_poller(
                    dm_ref,
                    self.rank,
                    &scratch.subtree_slots,
                    runtime,
                    &mut poller,
                ) {
                    SubtreeRetireStatus::Pinned {
                        retired_any: partial_retired,
                    } => {
                        if partial_retired {
                            scratch
                                .invalidated_slots
                                .extend_from_slice(&scratch.subtree_slots);
                        }
                        report.skipped_p2p_pinned += 1;
                        continue;
                    }
                    SubtreeRetireStatus::Ready { retired_any: any } => {
                        retired_any = any;
                    }
                }
            }

            let queue_retired_resync =
                |runtime: &mut VmmTierRuntime,
                 subtree_slots: &[i64],
                 invalidated_slots: &mut Vec<i64>| {
                    if retired_any {
                        runtime.note_parked_checkpoint_resync();
                        if dm.is_some() {
                            invalidated_slots.extend_from_slice(subtree_slots);
                        }
                    }
                };

            scratch.positions.clear();
            {
                let Some(entry) = self.cached.get(deque_idx) else {
                    queue_retired_resync(
                        runtime,
                        &scratch.subtree_slots,
                        &mut scratch.invalidated_slots,
                    );
                    continue;
                };
                let Some(lease) = entry.lease.as_ref() else {
                    queue_retired_resync(
                        runtime,
                        &scratch.subtree_slots,
                        &mut scratch.invalidated_slots,
                    );
                    continue;
                };
                for (pos, &pid) in lease.pages().iter().enumerate() {
                    if page_tier_from_bounds(pid, vram_boundary, total_capacity)
                        .is_some_and(|t| t != target_tier)
                    {
                        scratch.positions.push(pos);
                        if scratch.positions.len() == action.pages {
                            break;
                        }
                    }
                }
            }
            if scratch.positions.is_empty() {
                queue_retired_resync(
                    runtime,
                    &scratch.subtree_slots,
                    &mut scratch.invalidated_slots,
                );
                continue;
            }

            // Commit the owner lease and its logical page table in one
            // nonstructural ring mutation. The displaced lease retains the
            // old IDs in position order until the wave event retires.
            scratch.swaps.clear();
            let migration_res = self
                .cached
                .mutate_metadata_at_ret(deque_idx, &mut self.resident_chain_index, |entry| {
                    let lease = entry.lease.as_mut().expect("selected lease");
                    let result = runtime.migrate_lease_wave_queued(
                        pool,
                        lease,
                        &scratch.positions,
                        target_tier,
                        backend,
                    );
                    if let Ok((receipt, displaced)) = &result {
                        if receipt.pages_migrated > 0 {
                            let pages = lease.pages();
                            for (i, &pos) in scratch.positions.iter().enumerate() {
                                let logical_idx = own_offset + pos;
                                let new_pid = pages[pos] as i32;
                                let old_pid =
                                    std::mem::replace(&mut entry.pages[logical_idx], new_pid);
                                if let Some(old) = displaced {
                                    debug_assert_eq!(old.pages()[i] as i32, old_pid);
                                }
                                if logical_idx == 0 {
                                    entry.page_base = i64::from(new_pid);
                                }
                                scratch.swaps.push((logical_idx, old_pid, new_pid));
                            }
                            if let Some((ts, touch_seq)) = hit_promote_touch {
                                entry.last_active_ms = entry.last_active_ms.max(ts);
                                entry.last_used = entry.last_used.max(touch_seq);
                                entry.mark_reused();
                            }
                        }
                    }
                    result
                })
                .expect("selected entry");

            match migration_res {
                Ok((receipt, displaced)) => {
                    if receipt.pages_migrated == 0 {
                        queue_retired_resync(
                            runtime,
                            &scratch.subtree_slots,
                            &mut scratch.invalidated_slots,
                        );
                        continue;
                    }
                    // Ensure strictly interior in-place page-ID swaps (indices
                    // `0 < idx < len - 1`, outside `DigestRelevantFields`'s
                    // endpoint sample) still invalidate `digest_epoch`.
                    self.cached.bump_digest_epoch();

                    // Include the root slot itself: `CachedPrefix.slot` is not
                    // unique (the dense/sparse graphs maintain per-slot entry
                    // lists for duplicate-slot aliases), so a sibling entry
                    // sharing the migrated root slot must receive the same
                    // page-ID swaps as strict descendants. The selected entry
                    // at `deque_idx` was already updated in place, so skip it.
                    if !scratch.subtree_slots.is_empty() {
                        if let Some(sp) = sparse {
                            for desc_idx in 0..scratch.subtree_slots.len() {
                                let desc_slot = scratch.subtree_slots[desc_idx];
                                if let Some(entries) = sp.entries_by_slot.get(&desc_slot) {
                                    for &e_idx in entries {
                                        if e_idx == deque_idx {
                                            continue;
                                        }
                                        if self
                                            .cached
                                            .mutate_metadata_at_ret(
                                                e_idx,
                                                &mut self.resident_chain_index,
                                                |desc| apply_swaps_to_entry(desc, &scratch.swaps),
                                            )
                                            .unwrap_or(false)
                                        {
                                            report.descendants_updated += 1;
                                        }
                                    }
                                }
                            }
                        } else {
                            let g = scratch.gen_cur;
                            for desc_idx in 0..scratch.subtree_slots.len() {
                                let desc_slot = scratch.subtree_slots[desc_idx] as usize;
                                if desc_slot >= scratch.nodes.len()
                                    || scratch.nodes[desc_slot].gen != g
                                {
                                    continue;
                                }
                                let mut e_idx = scratch.nodes[desc_slot].entry_head;
                                while e_idx != LIVE_NONE {
                                    if e_idx as usize != deque_idx
                                        && self
                                            .cached
                                            .mutate_metadata_at_ret(
                                                e_idx as usize,
                                                &mut self.resident_chain_index,
                                                |desc| apply_swaps_to_entry(desc, &scratch.swaps),
                                            )
                                            .unwrap_or(false)
                                    {
                                        report.descendants_updated += 1;
                                    }
                                    e_idx = scratch.next_same_slot[e_idx as usize];
                                }
                            }
                        }
                    }

                    let has_displaced = displaced.is_some();
                    if dm.is_some() {
                        if receipt.target_tier == PageTier::HostVmm {
                            scratch
                                .demoted_slots
                                .extend_from_slice(&scratch.subtree_slots);
                        } else if !has_displaced {
                            scratch
                                .invalidated_slots
                                .extend_from_slice(&scratch.subtree_slots);
                            runtime.note_parked_checkpoint_resync();
                        }
                    }
                    report.entries_migrated += 1;
                    self.host_tier
                        .clear_prepark_watch_if_slot_in(&scratch.subtree_slots);
                    if let Some(d) = displaced {
                        wave_displaced.push(d);
                    }
                    match receipt.target_tier {
                        PageTier::HostVmm => {
                            report.pages_demoted += receipt.pages_migrated;
                            if has_displaced {
                                scratch
                                    .unsettled_demoted_slots
                                    .extend_from_slice(&scratch.subtree_slots);
                            }
                        }
                        PageTier::Vram => {
                            report.pages_promoted += receipt.pages_migrated;
                            if has_displaced {
                                scratch
                                    .promoted_slots
                                    .extend_from_slice(&scratch.subtree_slots);
                                let before = promoted_pages.len();
                                promoted_pages.extend(
                                    scratch
                                        .swaps
                                        .iter()
                                        .filter_map(|&(_, _, new_pid)| u32::try_from(new_pid).ok()),
                                );
                                promoted_pages_complete &= scratch.swaps.len()
                                    == receipt.pages_migrated
                                    && promoted_pages.len() - before == receipt.pages_migrated;
                            }
                        }
                    }
                    report.pcie_bytes = report.pcie_bytes.saturating_add(receipt.pcie_bytes);
                    report.gddr7_d2d_bytes = report
                        .gddr7_d2d_bytes
                        .saturating_add(receipt.gddr7_d2d_bytes);
                }
                Err(err) => {
                    queue_retired_resync(
                        runtime,
                        &scratch.subtree_slots,
                        &mut scratch.invalidated_slots,
                    );
                    serve_err!(
                        "[  warn  ] VMM tier. async migration of cached slot {entry_slot} \
                         to {:?} failed (rolled back cleanly): {err:#}",
                        target_tier
                    );
                    break;
                }
            }
        }

        if report.pages_demoted > 0 || report.pages_promoted > 0 {
            // Advance `prefix_seq` BEFORE capturing `self.cached_head_sig()`
            // for `retire_rank_wide_parked_demoted_slots` so the in-place
            // updated dirty signature matches the next Wide admission check.
            // Idle-only VMM migrations touch zero active decode lane tables
            // (`in_use == false && shared_readers == 0`), so `WaveResident`
            // stays valid across all active lanes (`c144382`).
            self.prefix_seq = self.prefix_seq.saturating_add(1);
        }

        let promoted_slots = if scratch.promoted_slots.is_empty() {
            Vec::new()
        } else {
            scratch.promoted_slots.sort_unstable();
            scratch.promoted_slots.dedup();
            scratch.promoted_slots.clone()
        };
        let demoted_slots = if scratch.unsettled_demoted_slots.is_empty() {
            Vec::new()
        } else {
            scratch.unsettled_demoted_slots.sort_unstable();
            scratch.unsettled_demoted_slots.dedup();
            scratch.unsettled_demoted_slots.clone()
        };
        let promoted_pages = promoted_pages_complete.then_some(promoted_pages);
        let mut unsettled_promotions_recorded = false;
        if !wave_displaced.is_empty() || !promoted_slots.is_empty() || !demoted_slots.is_empty() {
            match runtime.commit_wave_event(
                wave_displaced,
                promoted_slots,
                promoted_pages,
                demoted_slots,
                backend,
            ) {
                Ok(VmmWaveCommitOutcome::Empty) => {}
                Ok(VmmWaveCommitOutcome::Recorded(_)) => {
                    unsettled_promotions_recorded = true;
                    // Promotions write fresh VRAM pages that `compute_stream`
                    // may read immediately; fence `self.stream` right away.
                    // Cold idle demotions touch zero active compute lanes
                    // while displaced VRAM leases stay held in the retirement
                    // queue, so `compute_stream` is fenced lazily on the next
                    // `HostVmm` hit or release/eviction instead of stalling
                    // decode behind background PCIe D2H spills.
                    if target_tier == PageTier::Vram && fence_compute_on_promote {
                        self.fence_compute_stream_for_vmm(runtime, backend, report);
                    }
                }
                Ok(VmmWaveCommitOutcome::SyncedFallback { retired }) => {
                    report.retired_leases = report.retired_leases.saturating_add(retired);
                    report.compute_stream_fenced = true;
                    if !scratch.promoted_slots.is_empty() {
                        // Synchronous drain already settled these promotions;
                        // force a parked-checkpoint resync so they republish.
                        scratch
                            .invalidated_slots
                            .extend_from_slice(&scratch.promoted_slots);
                        runtime.note_parked_checkpoint_resync();
                    }
                    serve_err!(
                        "[  warn  ] VMM tier. wave-end event commit fell back to synchronous \
                         copy-stream drain ({retired} displaced lease(s) retired)"
                    );
                }
                Err(err) => {
                    if !scratch.promoted_slots.is_empty() {
                        scratch
                            .invalidated_slots
                            .extend_from_slice(&scratch.promoted_slots);
                        runtime.note_parked_checkpoint_resync();
                    }
                    serve_err!("[  warn  ] VMM tier. wave-end event commit failed closed: {err:#}");
                }
            }
        }

        // Newly-recorded unsettled promotions stay hidden from Wide P2P until
        // `poll_retirements` / `settle_vmm_promotions_for_peer_read` advances
        // `parked_resync_epoch`, so retiring them in O(k) alongside cold
        // demotions keeps `wide_parked_sync` warm without O(N) scans.
        if unsettled_promotions_recorded && !scratch.promoted_slots.is_empty() && dm.is_some() {
            scratch
                .demoted_slots
                .extend_from_slice(&scratch.promoted_slots);
        }
        if !scratch.demoted_slots.is_empty() {
            if let Some(dm_ref) = dm {
                scratch.demoted_slots.sort_unstable();
                scratch.demoted_slots.dedup();
                let ring_key_after = (self.cached.ring_id(), self.cached.digest_epoch());
                dm_ref.retire_rank_wide_parked_demoted_slots(
                    self.rank,
                    &scratch.demoted_slots,
                    self.cached_head_sig(),
                    ring_key_before,
                    ring_key_after,
                    self.vmm_vram_page_limit(),
                    epoch_before,
                    runtime.migration_epoch(),
                );
            }
        }
        if !scratch.invalidated_slots.is_empty() {
            if let Some(dm_ref) = dm {
                scratch.invalidated_slots.sort_unstable();
                scratch.invalidated_slots.dedup();
                dm_ref.invalidate_rank_wide_parked_slots(self.rank, &scratch.invalidated_slots);
            }
        }
    }
}

/// Retire every parked DualMode advertisement in `subtree_slots` before
/// migrating physical page IDs. If a later slot is `PinnedByPeer` after one or
/// more earlier slots were already retired, advance `runtime`'s resync epoch so
/// `DualModeDigestCache::sync_parked_checkpoints_filtered` re-publishes those
/// untouched earlier slots on the very next wave.
#[cfg_attr(not(test), allow(dead_code))]
fn retire_subtree_for_vmm_migration(
    dm: &DualModeWorldState,
    rank: usize,
    subtree_slots: &[i64],
    runtime: &mut VmmTierRuntime,
) -> SubtreeRetireStatus {
    let status = dm.try_retire_parked_subtree(rank, subtree_slots);
    if matches!(status, SubtreeRetireStatus::Pinned { retired_any: true }) {
        runtime.note_parked_checkpoint_resync();
    }
    status
}

/// Like [`retire_subtree_for_vmm_migration`], polling registered async Wide
/// P2P completion watchers through `poll_event` before deferring on a pin.
fn retire_subtree_for_vmm_migration_with_poller(
    dm: &DualModeWorldState,
    rank: usize,
    subtree_slots: &[i64],
    runtime: &mut VmmTierRuntime,
    poll_event: impl FnMut(usize, u64, u64) -> anyhow::Result<bool>,
) -> SubtreeRetireStatus {
    let status = dm.try_retire_parked_subtree_with_poller(rank, subtree_slots, poll_event);
    if matches!(status, SubtreeRetireStatus::Pinned { retired_any: true }) {
        runtime.note_parked_checkpoint_resync();
    }
    status
}

/// Whether a packed VMM priority denotes an active-window hot checkpoint
/// (`protection_tier >= 2 && active == true`). A plain `>=` threshold over the
/// packed key would also match idle shared/forked entries (`protection_tier =
/// 3`, `active = false`, key `3 << 10`) because the tier outranks the active bit.
#[inline]
const fn is_hot_active_vmm_priority(priority: u32) -> bool {
    let protection_tier = priority >> 10;
    let active = (priority & (1 << 9)) != 0;
    protection_tier >= 2 && active
}

/// Urgent hot-trim cushion (`2.5%` below `demote_urgent_water_bps`, i.e. `95%`
/// on the default `97.5%` urgent watermark) so urgent background trimming of
/// hot active-window sessions restores the live decode-growth buffer without
/// draining active multi-turn sessions all the way down to `demote_low_water_bps`.
const URGENT_HOT_TRIM_CUSHION_BPS: u32 = 250;

/// Pack the discrete priority fields of [`idle_victim_rank_with`] into a
/// monotonic `u32` tier-migration priority key:
/// `(protection_tier, active_window, gdsf_value_band, !is_reply)`.
///
/// Coldness and reuse protection outrank `is_reply` for VMM tiering so fresh
/// active-window `reply` leaves (the exact checkpoint a multi-turn agent hits
/// on its next turn) stay in GDDR7 while stale inactive `exact_boundary`
/// chains from older sessions demote to Host-NUMA VMM first. Within the same
/// protection/activity/GDSF band, reply leaves still demote before exact
/// boundaries.
#[inline]
const fn pack_idle_victim_priority(
    not_reply: bool,
    protection_tier: u8,
    active: bool,
    gdsf_band: u8,
) -> u32 {
    ((protection_tier as u32) << 10)
        | ((active as u32) << 9)
        | ((gdsf_band as u32) << 1)
        | (not_reply as u32)
}

/// Evaluate `entry`'s VMM tier-migration rank `(packed_priority, last_used,
/// seq, slot)`, incorporating any live (`last_active_ms != 0`) descendant heat
/// propagated bottom-up across the prefix chain.
#[inline]
fn effective_vmm_entry_rank(
    entry: &CachedPrefix,
    desc_heat: Option<(u32, u64, u64)>,
    now_ms: u64,
    evict_ctx: &EvictionContext<'_>,
) -> (u32, u64, u64, i64) {
    if let Some((desc_prio, desc_last_used, desc_active_ms)) = desc_heat {
        let eff_active_ms = entry.last_active_ms.max(desc_active_ms);
        let (not_reply, tier, active, gdsf, own_last_used, seq, slot) =
            idle_victim_rank_with_effective_active(entry, eff_active_ms, now_ms, evict_ctx);
        let own_prio = pack_idle_victim_priority(not_reply, tier, active, gdsf);
        let eff_prio = own_prio.max(desc_prio | u32::from(not_reply));
        (eff_prio, own_last_used.max(desc_last_used), seq, slot)
    } else {
        let (not_reply, tier, active, gdsf, last_used, seq, slot) =
            idle_victim_rank_with(entry, now_ms, evict_ctx);
        (
            pack_idle_victim_priority(not_reply, tier, active, gdsf),
            last_used,
            seq,
            slot,
        )
    }
}

/// Append live `ember_vmm_tier_*` Prometheus counter and gauge series onto `out`.
pub(in crate::serve) fn append_vmm_metrics_text(out: &mut String, snap: VmmTierMetricsSnapshot) {
    let _ = write!(
        out,
        "\n# HELP ember_vmm_tier_demoted_pages_total KV pages demoted from GDDR7 VRAM to Host-NUMA VMM.\n\
         # TYPE ember_vmm_tier_demoted_pages_total counter\n\
         ember_vmm_tier_demoted_pages_total {}\n\
         # HELP ember_vmm_tier_promoted_pages_total KV pages promoted from Host-NUMA VMM to GDDR7 VRAM.\n\
         # TYPE ember_vmm_tier_promoted_pages_total counter\n\
         ember_vmm_tier_promoted_pages_total {}\n\
         # HELP ember_vmm_tier_demoted_pcie_bytes_total Latent KV bytes transferred over PCIe during VMM demotion.\n\
         # TYPE ember_vmm_tier_demoted_pcie_bytes_total counter\n\
         ember_vmm_tier_demoted_pcie_bytes_total {}\n\
         # HELP ember_vmm_tier_promoted_pcie_bytes_total Latent KV bytes transferred over PCIe during VMM promotion.\n\
         # TYPE ember_vmm_tier_promoted_pcie_bytes_total counter\n\
         ember_vmm_tier_promoted_pcie_bytes_total {}\n\
         # HELP ember_vmm_tier_gddr7_d2d_bytes_total Pinned DSA index bytes copied locally inside GDDR7 during VMM tier migration.\n\
         # TYPE ember_vmm_tier_gddr7_d2d_bytes_total counter\n\
         ember_vmm_tier_gddr7_d2d_bytes_total {}\n\
         # HELP ember_vmm_tier_async_migrations_total Asynchronous VMM lease tier migrations started.\n\
         # TYPE ember_vmm_tier_async_migrations_total counter\n\
         ember_vmm_tier_async_migrations_total {}\n\
         # HELP ember_vmm_tier_displaced_leases_retired_total Displaced VMM page leases returned to PagePool after GPU event completion.\n\
         # TYPE ember_vmm_tier_displaced_leases_retired_total counter\n\
         ember_vmm_tier_displaced_leases_retired_total {}\n\
         # HELP ember_vmm_tier_migration_failures_total Failed VMM tier migrations rolled back cleanly.\n\
         # TYPE ember_vmm_tier_migration_failures_total counter\n\
         ember_vmm_tier_migration_failures_total {}\n\
         # HELP ember_vmm_tier_vram_capacity_pages Hot GDDR7 VRAM KV page capacity in two-tier VMM mode.\n\
         # TYPE ember_vmm_tier_vram_capacity_pages gauge\n\
         ember_vmm_tier_vram_capacity_pages {}\n\
         # HELP ember_vmm_tier_vram_used_pages Hot GDDR7 VRAM KV pages currently leased in two-tier VMM mode.\n\
         # TYPE ember_vmm_tier_vram_used_pages gauge\n\
         ember_vmm_tier_vram_used_pages {}\n\
         # HELP ember_vmm_tier_host_capacity_pages Warm Host-NUMA VMM KV page capacity in two-tier VMM mode.\n\
         # TYPE ember_vmm_tier_host_capacity_pages gauge\n\
         ember_vmm_tier_host_capacity_pages {}\n\
         # HELP ember_vmm_tier_host_used_pages Warm Host-NUMA VMM KV pages currently leased in two-tier VMM mode.\n\
         # TYPE ember_vmm_tier_host_used_pages gauge\n\
         ember_vmm_tier_host_used_pages {}\n",
        snap.demoted_pages,
        snap.promoted_pages,
        snap.demoted_pcie_bytes,
        snap.promoted_pcie_bytes,
        snap.gddr7_d2d_bytes,
        snap.async_migrations_started,
        snap.displaced_leases_retired,
        snap.migration_failures,
        snap.vram_capacity_pages,
        snap.vram_used_pages,
        snap.host_capacity_pages,
        snap.host_used_pages,
    );
    if snap.has_dsa_activity() {
        let _ = write!(
            out,
            "# HELP ember_vmm_tier_dsa_vram_hits_total DSA sparse prefetch selections already resident in GDDR7 VRAM.\n\
             # TYPE ember_vmm_tier_dsa_vram_hits_total counter\n\
             ember_vmm_tier_dsa_vram_hits_total {}\n\
             # HELP ember_vmm_tier_dsa_staging_ring_hits_total DSA sparse Host-VMM selections served directly from the GDDR7 staging ring.\n\
             # TYPE ember_vmm_tier_dsa_staging_ring_hits_total counter\n\
             ember_vmm_tier_dsa_staging_ring_hits_total {}\n\
             # HELP ember_vmm_tier_dsa_staged_pages_total Host-VMM KV pages staged into the GDDR7 DSA staging ring over PCIe.\n\
             # TYPE ember_vmm_tier_dsa_staged_pages_total counter\n\
             ember_vmm_tier_dsa_staged_pages_total {}\n\
             # HELP ember_vmm_tier_dsa_over_budget_skips_total DSA sparse Host-VMM misses skipped due to per-step PCIe budget cap.\n\
             # TYPE ember_vmm_tier_dsa_over_budget_skips_total counter\n\
             ember_vmm_tier_dsa_over_budget_skips_total {}\n\
             # HELP ember_vmm_tier_dsa_prefetch_pcie_bytes_total Latent KV bytes staged over PCIe by DSA sparse prefetch.\n\
             # TYPE ember_vmm_tier_dsa_prefetch_pcie_bytes_total counter\n\
             ember_vmm_tier_dsa_prefetch_pcie_bytes_total {}\n\
             # HELP ember_vmm_tier_dsa_dense_reload_bytes_avoided_total Full-sequence dense Host-VMM PCIe bytes avoided by DSA sparse staging.\n\
             # TYPE ember_vmm_tier_dsa_dense_reload_bytes_avoided_total counter\n\
             ember_vmm_tier_dsa_dense_reload_bytes_avoided_total {}\n\
             # HELP ember_vmm_tier_dsa_prefetch_failures_total Failed DSA sparse prefetch DMA rounds rolled back cleanly.\n\
             # TYPE ember_vmm_tier_dsa_prefetch_failures_total counter\n\
             ember_vmm_tier_dsa_prefetch_failures_total {}\n",
            snap.dsa_vram_hits,
            snap.dsa_staging_ring_hits,
            snap.dsa_staged_pages,
            snap.dsa_over_budget_skips,
            snap.dsa_prefetch_pcie_bytes,
            snap.dsa_dense_reload_bytes_avoided,
            snap.dsa_prefetch_failures,
        );
    }
}

/// Append live `ember_vmm_tier_*` fields onto a JSON object buffer (before the
/// closing `}`).
pub(in crate::serve) fn append_vmm_metrics_json_fields(
    out: &mut String,
    has_existing: bool,
    snap: VmmTierMetricsSnapshot,
) {
    let prefix = if has_existing { "," } else { "" };
    let _ = write!(
        out,
        "{prefix}\"ember_vmm_tier_demoted_pages_total\":{},\
         \"ember_vmm_tier_promoted_pages_total\":{},\
         \"ember_vmm_tier_demoted_pcie_bytes_total\":{},\
         \"ember_vmm_tier_promoted_pcie_bytes_total\":{},\
         \"ember_vmm_tier_gddr7_d2d_bytes_total\":{},\
         \"ember_vmm_tier_async_migrations_total\":{},\
         \"ember_vmm_tier_displaced_leases_retired_total\":{},\
         \"ember_vmm_tier_migration_failures_total\":{},\
         \"ember_vmm_tier_vram_capacity_pages\":{},\
         \"ember_vmm_tier_vram_used_pages\":{},\
         \"ember_vmm_tier_host_capacity_pages\":{},\
         \"ember_vmm_tier_host_used_pages\":{}",
        snap.demoted_pages,
        snap.promoted_pages,
        snap.demoted_pcie_bytes,
        snap.promoted_pcie_bytes,
        snap.gddr7_d2d_bytes,
        snap.async_migrations_started,
        snap.displaced_leases_retired,
        snap.migration_failures,
        snap.vram_capacity_pages,
        snap.vram_used_pages,
        snap.host_capacity_pages,
        snap.host_used_pages,
    );
    if snap.has_dsa_activity() {
        let _ = write!(
            out,
            ",\"ember_vmm_tier_dsa_vram_hits_total\":{},\
             \"ember_vmm_tier_dsa_staging_ring_hits_total\":{},\
             \"ember_vmm_tier_dsa_staged_pages_total\":{},\
             \"ember_vmm_tier_dsa_over_budget_skips_total\":{},\
             \"ember_vmm_tier_dsa_prefetch_pcie_bytes_total\":{},\
             \"ember_vmm_tier_dsa_dense_reload_bytes_avoided_total\":{},\
             \"ember_vmm_tier_dsa_prefetch_failures_total\":{}",
            snap.dsa_vram_hits,
            snap.dsa_staging_ring_hits,
            snap.dsa_staged_pages,
            snap.dsa_over_budget_skips,
            snap.dsa_prefetch_pcie_bytes,
            snap.dsa_dense_reload_bytes_avoided,
            snap.dsa_prefetch_failures,
        );
    }
}

/// Insert live `ember_vmm_tier_*` fields into a parsed JSON metrics object.
pub(in crate::serve) fn insert_vmm_metrics_json(
    value: &mut serde_json::Value,
    snap: VmmTierMetricsSnapshot,
) {
    let Some(map) = value.as_object_mut() else {
        return;
    };
    map.insert(
        "ember_vmm_tier_demoted_pages_total".to_owned(),
        snap.demoted_pages.into(),
    );
    map.insert(
        "ember_vmm_tier_promoted_pages_total".to_owned(),
        snap.promoted_pages.into(),
    );
    map.insert(
        "ember_vmm_tier_demoted_pcie_bytes_total".to_owned(),
        snap.demoted_pcie_bytes.into(),
    );
    map.insert(
        "ember_vmm_tier_promoted_pcie_bytes_total".to_owned(),
        snap.promoted_pcie_bytes.into(),
    );
    map.insert(
        "ember_vmm_tier_gddr7_d2d_bytes_total".to_owned(),
        snap.gddr7_d2d_bytes.into(),
    );
    map.insert(
        "ember_vmm_tier_async_migrations_total".to_owned(),
        snap.async_migrations_started.into(),
    );
    map.insert(
        "ember_vmm_tier_displaced_leases_retired_total".to_owned(),
        snap.displaced_leases_retired.into(),
    );
    map.insert(
        "ember_vmm_tier_migration_failures_total".to_owned(),
        snap.migration_failures.into(),
    );
    map.insert(
        "ember_vmm_tier_vram_capacity_pages".to_owned(),
        snap.vram_capacity_pages.into(),
    );
    map.insert(
        "ember_vmm_tier_vram_used_pages".to_owned(),
        snap.vram_used_pages.into(),
    );
    map.insert(
        "ember_vmm_tier_host_capacity_pages".to_owned(),
        snap.host_capacity_pages.into(),
    );
    map.insert(
        "ember_vmm_tier_host_used_pages".to_owned(),
        snap.host_used_pages.into(),
    );
    if snap.has_dsa_activity() {
        map.insert(
            "ember_vmm_tier_dsa_vram_hits_total".to_owned(),
            snap.dsa_vram_hits.into(),
        );
        map.insert(
            "ember_vmm_tier_dsa_staging_ring_hits_total".to_owned(),
            snap.dsa_staging_ring_hits.into(),
        );
        map.insert(
            "ember_vmm_tier_dsa_staged_pages_total".to_owned(),
            snap.dsa_staged_pages.into(),
        );
        map.insert(
            "ember_vmm_tier_dsa_over_budget_skips_total".to_owned(),
            snap.dsa_over_budget_skips.into(),
        );
        map.insert(
            "ember_vmm_tier_dsa_prefetch_pcie_bytes_total".to_owned(),
            snap.dsa_prefetch_pcie_bytes.into(),
        );
        map.insert(
            "ember_vmm_tier_dsa_dense_reload_bytes_avoided_total".to_owned(),
            snap.dsa_dense_reload_bytes_avoided.into(),
        );
        map.insert(
            "ember_vmm_tier_dsa_prefetch_failures_total".to_owned(),
            snap.dsa_prefetch_failures.into(),
        );
    }
}

#[cfg(test)]
#[path = "vmm_tier_live_tests.rs"]
mod tests;
