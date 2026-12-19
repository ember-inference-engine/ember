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
//!      anywhere in its subtree (`try_retire_parked_slot_for_eviction`).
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

use crate::dual_mode::checkpoint_index::EvictionRetireOutcome;
use crate::dual_mode::runtime::DualModeWorldState;
use crate::serve::cache::{idle_victim_rank_with, EvictionContext};
use crate::serve::{CachedPrefix, Serving};
use crate::session::vmm_controller::{
    VmmTierMetrics, VmmTierMetricsSnapshot, VmmTierRuntime, VmmWaveCommitOutcome,
};
use crate::session::vmm_migrate::{
    page_tier_from_bounds, vmm_rebalance_page_budget, CudaVmmCopyBackend, SeededU64BuildHasher,
    VmmCopyBackend,
};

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

/// Reusable per-thread scratch eliminating per-wave `BTreeSet`/`HashMap`/`Vec`
/// allocations on live VMM tier maintenance.
struct VmmLiveScratch {
    gen_cur: u32,
    visit_gen_cur: u32,
    dense_small_streak: u32,
    entry_small_streak: u32,
    last_max_dense_slot: usize,
    nodes: Vec<DenseSlotNode>,
    next_child: Vec<u32>,
    next_same_slot: Vec<u32>,
    entry_slot_u16: Vec<u16>,
    active_roots: Vec<u16>,
    demote_heap: BinaryHeap<DemoteHeapItem>,
    promote_heap: BinaryHeap<PromoteHeapItem>,
    selected_actions: Vec<LiveSelectedAction>,
    subtree_slots: Vec<i64>,
    invalidated_slots: Vec<i64>,
    promoted_slots: Vec<i64>,
    positions: Vec<usize>,
    old_pids: Vec<u64>,
    swaps: Vec<(usize, i32, i32)>,
}

impl VmmLiveScratch {
    const fn new() -> Self {
        Self {
            gen_cur: 0,
            visit_gen_cur: 0,
            dense_small_streak: 0,
            entry_small_streak: 0,
            last_max_dense_slot: 0,
            nodes: Vec::new(),
            next_child: Vec::new(),
            next_same_slot: Vec::new(),
            entry_slot_u16: Vec::new(),
            active_roots: Vec::new(),
            demote_heap: BinaryHeap::new(),
            promote_heap: BinaryHeap::new(),
            selected_actions: Vec::new(),
            subtree_slots: Vec::new(),
            invalidated_slots: Vec::new(),
            promoted_slots: Vec::new(),
            positions: Vec::new(),
            old_pids: Vec::new(),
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
    ) -> bool {
        let n = cached.len();
        if n >= u32::MAX as usize {
            return false;
        }

        let g = self.next_gen();
        self.next_child.clear();
        self.next_same_slot.clear();
        self.entry_slot_u16.clear();
        self.active_roots.clear();
        self.next_child.reserve(n);
        self.next_same_slot.reserve(n);
        self.entry_slot_u16.reserve(n);

        let mut max_dense_slot = 0usize;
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

        if let Some(dm_ref) = dm {
            if dm_ref.pinned_parked_checkpoint_count() > 0 {
                for i in 0..self.entry_slot_u16.len() {
                    let slot_u16 = self.entry_slot_u16[i];
                    let slot_idx = slot_u16 as usize;
                    if (self.nodes[slot_idx].flags & LIVE_FLAG_P2P) != 0 {
                        continue;
                    }
                    if !dm_ref.is_parked_slot_p2p_pinned(rank, slot_idx) {
                        continue;
                    }
                    let mut cur = slot_u16;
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
        self.promoted_slots.clear();
        if self.promoted_slots.capacity() > LIVE_ACTION_RETAIN_CAP {
            self.promoted_slots.shrink_to(LIVE_ACTION_RETAIN_CAP);
        }
        self.positions.clear();
        if self.positions.capacity() > LIVE_ACTION_RETAIN_CAP {
            self.positions.shrink_to(LIVE_ACTION_RETAIN_CAP);
        }
        self.old_pids.clear();
        if self.old_pids.capacity() > LIVE_ACTION_RETAIN_CAP {
            self.old_pids.shrink_to(LIVE_ACTION_RETAIN_CAP);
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

/// Sparse fallback slot graph used only when a cached slot or parent slot falls
/// outside `0..LIVE_DENSE_SLOT_LIMIT`.
struct SparseSlotGraph {
    active_subtrees: HashSet<i64, SeededU64BuildHasher>,
    p2p_pinned_subtrees: HashSet<i64, SeededU64BuildHasher>,
    children: HashMap<i64, Vec<i64>, SeededU64BuildHasher>,
    entries_by_slot: HashMap<i64, Vec<usize>, SeededU64BuildHasher>,
}

impl SparseSlotGraph {
    fn build(
        cached: &VecDeque<CachedPrefix>,
        dm: Option<&DualModeWorldState>,
        rank: usize,
        host_prepark_slot: Option<i64>,
    ) -> Self {
        let has_p2p_pins = dm.is_some_and(|dm_ref| dm_ref.pinned_parked_checkpoint_count() > 0);
        let cap = cached.len();
        let mut parent_first: HashMap<i64, Option<i64>, SeededU64BuildHasher> =
            HashMap::with_capacity_and_hasher(cap, SeededU64BuildHasher::default());
        let mut parent_last: HashMap<i64, Option<i64>, SeededU64BuildHasher> = if has_p2p_pins {
            HashMap::with_capacity_and_hasher(cap, SeededU64BuildHasher::default())
        } else {
            HashMap::with_hasher(SeededU64BuildHasher::default())
        };
        let mut children: HashMap<i64, Vec<i64>, SeededU64BuildHasher> =
            HashMap::with_hasher(SeededU64BuildHasher::default());
        let mut entries_by_slot: HashMap<i64, Vec<usize>, SeededU64BuildHasher> =
            HashMap::with_capacity_and_hasher(cap, SeededU64BuildHasher::default());
        let mut active_roots: Vec<i64> = Vec::new();

        let (s0, s1) = cached.as_slices();
        for (idx, entry) in s0.iter().chain(s1.iter()).enumerate() {
            let parent = entry.parent_slot();
            parent_first.entry(entry.slot).or_insert(parent);
            if has_p2p_pins {
                parent_last.insert(entry.slot, parent);
            }
            if let Some(p) = parent {
                children.entry(p).or_default().push(entry.slot);
            }
            entries_by_slot.entry(entry.slot).or_default().push(idx);
            if entry.in_use
                || entry.shared_readers > 0
                || entry.row_reuse_inflight
                || host_prepark_slot == Some(entry.slot)
            {
                active_roots.push(entry.slot);
            }
        }

        let mut active_subtrees: HashSet<i64, SeededU64BuildHasher> =
            HashSet::with_hasher(SeededU64BuildHasher::default());
        for root in active_roots {
            let mut cur = Some(root);
            while let Some(slot) = cur {
                if !active_subtrees.insert(slot) {
                    break;
                }
                cur = parent_first.get(&slot).copied().flatten();
            }
        }

        let mut p2p_pinned_subtrees: HashSet<i64, SeededU64BuildHasher> =
            HashSet::with_hasher(SeededU64BuildHasher::default());
        if has_p2p_pins {
            if let Some(dm_ref) = dm {
                for entry in s0.iter().chain(s1.iter()) {
                    let Ok(row) = usize::try_from(entry.slot) else {
                        continue;
                    };
                    if p2p_pinned_subtrees.contains(&entry.slot)
                        || !dm_ref.is_parked_slot_p2p_pinned(rank, row)
                    {
                        continue;
                    }
                    let mut cur = Some(entry.slot);
                    while let Some(slot) = cur {
                        if !p2p_pinned_subtrees.insert(slot) {
                            break;
                        }
                        cur = parent_last.get(&slot).copied().flatten();
                    }
                }
            }
        }

        Self {
            active_subtrees,
            p2p_pinned_subtrees,
            children,
            entries_by_slot,
        }
    }

    #[inline]
    fn is_blocked(&self, slot: i64) -> bool {
        self.active_subtrees.contains(&slot) || self.p2p_pinned_subtrees.contains(&slot)
    }

    fn collect_subtree(&self, root_slot: i64, out: &mut Vec<i64>) {
        out.clear();
        let mut visited: HashSet<i64, SeededU64BuildHasher> =
            HashSet::with_hasher(SeededU64BuildHasher::default());
        visited.insert(root_slot);
        out.push(root_slot);
        let mut head = 0usize;
        while head < out.len() {
            let slot = out[head];
            head += 1;
            if let Some(kids) = self.children.get(&slot) {
                for &kid in kids {
                    if visited.insert(kid) {
                        out.push(kid);
                    }
                }
            }
        }
    }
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
/// (`256 MiB` covers `~280k` DeepSeek V4.1 tokens in a single async copy while
/// capping extreme multi-million-token prompts).
const HIT_PROMOTE_MAX_BYTES: u64 = 256 * 1024 * 1024;

/// Result of one wave-boundary live VMM tier maintenance turn.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct VmmLiveMaintenanceReport {
    pub(crate) retired_leases: usize,
    pub(crate) entries_migrated: usize,
    pub(crate) pages_demoted: usize,
    pub(crate) pages_promoted: usize,
    pub(crate) descendants_updated: usize,
    pub(crate) skipped_p2p_pinned: usize,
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

    /// Transfer unsettled VMM promotion tracking when `snapshot_overflow`
    /// rekeys physical state-pool row `old_slot` onto virtual slot `new_slot`.
    #[inline]
    pub(in crate::serve) fn rekey_vmm_unsettled_promoted_slot(
        &mut self,
        old_slot: i64,
        new_slot: i64,
    ) {
        if let Some(rt) = self.s.session.as_mut().and_then(|s| s.vmm_runtime.as_mut()) {
            rt.rekey_unsettled_promoted_slot(old_slot, new_slot);
        }
    }

    /// O(1) check whether any async Host-VMM -> VRAM promotion is currently
    /// unsettled on this rank's copy stream (`false` on pure-VRAM boots).
    #[inline]
    #[must_use]
    pub(in crate::serve) fn has_unsettled_vmm_promotions(&self) -> bool {
        self.s
            .session
            .as_ref()
            .and_then(|s| s.vmm_runtime.as_ref())
            .is_some_and(VmmTierRuntime::has_unsettled_promotions)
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
    /// `Wide -> Narrow` mirror), aborting the world cleanly on driver failure.
    pub(in crate::serve) fn settle_vmm_promotions_for_dual_mode_report(
        &mut self,
        report: &crate::dual_mode::live::DualModeRankReport,
        world: &crate::rank_group::RankWorld,
    ) -> anyhow::Result<()> {
        if self.has_unsettled_vmm_promotions()
            && (report
                .new_joins
                .iter()
                .any(|j| !j.owner_local_prefix_pages.is_empty())
                || report.lanes.iter().any(|l| !l.page_ids.is_empty()))
        {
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
    /// never crosses `demote_urgent_water_bps`.
    pub(in crate::serve) fn promote_cached_chain_on_hit(
        &mut self,
        target_deque_idx: usize,
        suffix_pages: usize,
    ) {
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
        let stats = pool.tier_stats();
        if stats.host_vmm_in_use == 0 {
            return;
        }
        let vram_boundary = stats.vram_capacity as u64;
        let total_capacity = stats.vram_capacity.saturating_add(stats.host_vmm_capacity) as u64;
        let Some(target) = self.cached.get(target_deque_idx) else {
            return;
        };
        if target.in_use
            || target.shared_readers > 0
            || target.row_reuse_inflight
            || target.poisoned
            || target.pages.is_empty()
            || !target.pages.iter().any(|&p| {
                u64::try_from(p).is_ok_and(|pid| pid >= vram_boundary && pid < total_capacity)
            })
        {
            return;
        }
        let Some(mut runtime) = self.s.session.as_mut().and_then(|s| s.vmm_runtime.take()) else {
            return;
        };
        if let Some(cuda) = runtime.cuda_handle() {
            let mut backend = CudaVmmCopyBackend::new(&cuda);
            let _ = self.promote_cached_chain_on_hit_with(
                &mut runtime,
                &pool,
                &mut backend,
                target_deque_idx,
                suffix_pages,
            );
        }
        if let Some(session) = self.s.session.as_mut() {
            session.vmm_runtime = Some(runtime);
        }
    }

    /// Backend-generic core of [`Self::promote_cached_chain_on_hit`] so CPU
    /// tests verify exact root-to-leaf promotion, headroom reservation, active
    /// sibling/pre-park blocking, P2P pin fail-closed behavior, and unsettled
    /// promotion tracking.
    pub(crate) fn promote_cached_chain_on_hit_with<B: VmmCopyBackend>(
        &mut self,
        runtime: &mut VmmTierRuntime,
        pool: &PagePool,
        backend: &mut B,
        target_deque_idx: usize,
        suffix_pages: usize,
    ) -> VmmLiveMaintenanceReport {
        let mut report = VmmLiveMaintenanceReport::default();
        if !pool.has_host_vmm_tier() || self.cached.is_empty() {
            return report;
        }
        let epoch_before = runtime.migration_epoch();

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
        if stats.host_vmm_in_use == 0 {
            let epoch_after = runtime.migration_epoch();
            if epoch_after != epoch_before {
                self.sync_wide_parked_after_vmm_maintenance(runtime, epoch_after);
            }
            return report;
        }

        let vram_boundary = stats.vram_capacity as u64;
        let total_capacity = stats.vram_capacity.saturating_add(stats.host_vmm_capacity) as u64;
        let Some(target) = self.cached.get(target_deque_idx) else {
            return report;
        };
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
            let epoch_after = runtime.migration_epoch();
            if epoch_after != epoch_before {
                self.sync_wide_parked_after_vmm_maintenance(runtime, epoch_after);
            }
            return report;
        }

        let policy = runtime.config().policy;
        let usable_vram = stats.vram_capacity.saturating_sub(stats.vram_reserved);
        // Cap on-demand hit promotions strictly below `demote_high_water_bps`
        // (not `demote_urgent_water_bps`) so a hit promotion never pushes VRAM
        // to or above the proactive demotion threshold and triggers a same-step
        // demotion loop, even when `usable_vram * demote_high_water_bps` is
        // evenly divisible by `10_000`.
        let high_used_cap = ((u128::from(usable_vram as u64)
            * u128::from(policy.demote_high_water_bps.min(10_000)))
        .saturating_sub(1)
            / 10_000) as usize;
        let high_free_floor = usable_vram.saturating_sub(high_used_cap);
        let reserve = high_free_floor.saturating_add(suffix_pages);
        // On-demand hit promotion intentionally uses a per-hit burst ceiling
        // floored at `HIT_PROMOTE_MAX_BYTES` (256 MiB, enough for a full
        // long-context chain in one admission) while honoring any larger
        // configured `policy.max_promote_bytes_per_step`.
        let max_bytes = HIT_PROMOTE_MAX_BYTES.max(policy.max_promote_bytes_per_step);
        let byte_cap_pages = if runtime.latent_bytes_per_page() > 0 {
            (max_bytes / runtime.latent_bytes_per_page()) as usize
        } else {
            0
        };
        if byte_cap_pages == 0 {
            let epoch_after = runtime.migration_epoch();
            if epoch_after != epoch_before {
                self.sync_wide_parked_after_vmm_maintenance(runtime, epoch_after);
            }
            return report;
        }

        // Resolve the matched entry's ancestor chain (target -> ... -> root),
        // then reverse to promote root-to-leaf so shared roots benefit first if
        // VRAM headroom only covers part of the chain.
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

        let dm: Option<Arc<DualModeWorldState>> =
            self.rank_world_ref().and_then(|w| w.dual_mode_arc());
        let now_ms = self.cache_now_ms();
        let (preparked_buf, preparked_len) = self.host_tier.preparked_seqs();
        let host_prepark_slot = self.host_tier.active_prepark_slot();

        with_live_scratch(|scratch| {
            let used_dense =
                scratch.try_build_dense(&self.cached, dm.as_deref(), self.rank, host_prepark_slot);
            let sparse = if used_dense {
                None
            } else {
                Some(SparseSlotGraph::build(
                    &self.cached,
                    dm.as_deref(),
                    self.rank,
                    host_prepark_slot,
                ))
            };

            let mut chain_eligible: Vec<(usize, usize, usize)> =
                Vec::with_capacity(chain_indices.len());
            let mut promotable_pages = 0usize;
            for &cand_idx in &chain_indices {
                let Some(entry) = self.cached.get(cand_idx) else {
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
                let lease_pages = lease.pages();
                let own_len = lease_pages.len();
                if own_len == 0 {
                    continue;
                }
                let Some(own_offset) = entry.pages.len().checked_sub(own_len) else {
                    continue;
                };
                let tail_pages = &entry.pages[own_offset..];
                let mut eligible_pages = 0usize;
                let mut aligned = true;
                for (&pid, &entry_pid) in lease_pages.iter().zip(tail_pages.iter()) {
                    if i32::try_from(pid).ok() != Some(entry_pid) {
                        aligned = false;
                        break;
                    }
                    if pid >= vram_boundary && pid < total_capacity {
                        eligible_pages += 1;
                    }
                }
                if !aligned || eligible_pages == 0 {
                    continue;
                }
                chain_eligible.push((cand_idx, own_offset, eligible_pages));
                promotable_pages = promotable_pages.saturating_add(eligible_pages);
            }
            let want_promote = promotable_pages.min(byte_cap_pages);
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
            // `demote_high_water_bps` (so `free_headroom < want_promote`), first
            // drain any already-in-flight demoted VRAM leases, then demote up to
            // `need_swap + suffix_shortfall` coldest idle VRAM pages (excluding
            // this hit's ancestor chain and respecting `phase1_source_hold` and
            // BAR1 P2P pins) so an active hit is never permanently trapped on
            // PCIe behind cold idle history.
            let mut freed_by_swap = 0usize;
            let free_headroom = stats.vram_free.saturating_sub(reserve);
            let need_swap = want_promote.saturating_sub(free_headroom);
            let suffix_shortfall = suffix_pages.saturating_sub(stats.vram_free);
            let mut swap_target = need_swap.saturating_add(suffix_shortfall);
            if swap_target > 0 && self.phase1_source_hold.active_pages.is_empty() {
                if runtime.has_in_flight_displaced_vram() {
                    match runtime.drain_all(backend) {
                        Ok(retired) => {
                            report.retired_leases = report.retired_leases.saturating_add(retired);
                            stats = pool.tier_stats();
                            runtime.metrics().record_tier_stats(stats);
                            let free_after_drain = stats.vram_free.saturating_sub(reserve);
                            let need_after_drain = want_promote.saturating_sub(free_after_drain);
                            let suffix_after_drain = suffix_pages.saturating_sub(stats.vram_free);
                            swap_target = need_after_drain.saturating_add(suffix_after_drain);
                        }
                        Err(err) => {
                            serve_err!(
                                "[  warn  ] VMM tier. hit-promote pre-drain failed closed: {err:#}"
                            );
                            swap_target = 0;
                        }
                    }
                }
                if swap_target > 0 && stats.host_vmm_free > 0 {
                    let swap_budget = swap_target.min(stats.host_vmm_free);
                    let vram_free_before_swap = stats.vram_free;
                    let evict_ctx = EvictionContext::new(
                        &preparked_buf[..preparked_len],
                        Some(&self.host_tier.prefix_hits),
                    );
                    self.select_cold_vram_demote_actions(
                        scratch,
                        sparse.as_ref(),
                        now_ms,
                        &evict_ctx,
                        vram_boundary,
                        swap_budget,
                        &chain_indices,
                        &chain_slots,
                    );
                    if !scratch.selected_actions.is_empty() {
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
                            &mut report,
                        );
                        if report.pages_demoted > demoted_before {
                            match runtime.drain_all(backend) {
                                Ok(retired) => {
                                    report.retired_leases =
                                        report.retired_leases.saturating_add(retired);
                                    stats = pool.tier_stats();
                                    runtime.metrics().record_tier_stats(stats);
                                    freed_by_swap =
                                        stats.vram_free.saturating_sub(vram_free_before_swap);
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

            let post_headroom = stats.vram_free.saturating_sub(reserve);
            let swap_credit = freed_by_swap.min(stats.vram_free.saturating_sub(suffix_pages));
            let mut remaining_budget = post_headroom.max(swap_credit).min(byte_cap_pages);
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
                        &mut report,
                    );
                }
            }

            scratch.trim_after_wave(cached_len, used_dense);
        });

        runtime.metrics().record_tier_stats(pool.tier_stats());
        if report.pages_promoted > 0 || report.pages_demoted > 0 {
            self.host_tier.clear_prepark_watch();
        }
        let epoch_after = runtime.migration_epoch();
        if report.pages_promoted > 0 || report.pages_demoted > 0 || epoch_after != epoch_before {
            self.sync_wide_parked_after_vmm_maintenance(runtime, epoch_after);
        }

        report
    }

    /// Reclaim GDDR7 VRAM pages into Host-NUMA VMM ahead of a live request
    /// admission or decode page growth when `vram_free < want_vram_free` and
    /// `host_vmm_free > 0`, so active prefill/decode pages never spill onto
    /// PCIe `HostVmm` while cold idle checkpoints sit in GDDR7.
    pub(in crate::serve) fn reclaim_vram_to_host_vmm(&mut self, want_vram_free: usize) {
        if self.context_dead || self.abandoned_launch || want_vram_free == 0 {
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
        let stats = pool.tier_stats();
        if stats.vram_free >= want_vram_free || stats.host_vmm_free == 0 {
            return;
        }
        let Some(mut runtime) = self.s.session.as_mut().and_then(|s| s.vmm_runtime.take()) else {
            return;
        };
        if let Some(cuda) = runtime.cuda_handle() {
            let mut backend = CudaVmmCopyBackend::new(&cuda);
            let _ = self.reclaim_vram_to_host_vmm_with(
                &mut runtime,
                &pool,
                &mut backend,
                want_vram_free,
            );
        }
        if let Some(session) = self.s.session.as_mut() {
            session.vmm_runtime = Some(runtime);
        }
    }

    /// Backend-generic core of [`Self::reclaim_vram_to_host_vmm`] for
    /// deterministic CPU tests.
    pub(crate) fn reclaim_vram_to_host_vmm_with<B: VmmCopyBackend>(
        &mut self,
        runtime: &mut VmmTierRuntime,
        pool: &PagePool,
        backend: &mut B,
        want_vram_free: usize,
    ) -> VmmLiveMaintenanceReport {
        let mut report = VmmLiveMaintenanceReport::default();
        if !pool.has_host_vmm_tier()
            || want_vram_free == 0
            || !self.phase1_source_hold.active_pages.is_empty()
        {
            return report;
        }
        let epoch_before = runtime.migration_epoch();
        match runtime.poll_retirements(backend) {
            Ok(retired) => report.retired_leases = retired,
            Err(err) => {
                serve_err!("[  warn  ] VMM tier. live VRAM reclaim poll failed: {err:#}");
                return report;
            }
        }
        let mut stats = pool.tier_stats();
        if stats.vram_free < want_vram_free && runtime.has_in_flight_displaced_vram() {
            match runtime.drain_all(backend) {
                Ok(retired) => {
                    report.retired_leases = report.retired_leases.saturating_add(retired);
                    stats = pool.tier_stats();
                }
                Err(err) => {
                    serve_err!("[  warn  ] VMM tier. live VRAM reclaim drain failed: {err:#}");
                    runtime.metrics().record_tier_stats(stats);
                    return report;
                }
            }
        }
        if stats.vram_free >= want_vram_free || stats.host_vmm_free == 0 || self.cached.is_empty() {
            runtime.metrics().record_tier_stats(stats);
            let epoch_after = runtime.migration_epoch();
            if epoch_after != epoch_before {
                self.sync_wide_parked_after_vmm_maintenance(runtime, epoch_after);
            }
            return report;
        }

        let need = want_vram_free
            .saturating_sub(stats.vram_free)
            .min(stats.host_vmm_free);
        let vram_boundary = stats.vram_capacity as u64;
        let total_capacity = stats.vram_capacity.saturating_add(stats.host_vmm_capacity) as u64;
        let dm: Option<Arc<DualModeWorldState>> =
            self.rank_world_ref().and_then(|w| w.dual_mode_arc());
        let now_ms = self.cache_now_ms();
        let (preparked_buf, preparked_len) = self.host_tier.preparked_seqs();
        let host_prepark_slot = self.host_tier.active_prepark_slot();
        let cached_len = self.cached.len();

        with_live_scratch(|scratch| {
            let used_dense =
                scratch.try_build_dense(&self.cached, dm.as_deref(), self.rank, host_prepark_slot);
            let sparse = if used_dense {
                None
            } else {
                Some(SparseSlotGraph::build(
                    &self.cached,
                    dm.as_deref(),
                    self.rank,
                    host_prepark_slot,
                ))
            };
            let evict_ctx = EvictionContext::new(
                &preparked_buf[..preparked_len],
                Some(&self.host_tier.prefix_hits),
            );
            self.select_cold_vram_demote_actions(
                scratch,
                sparse.as_ref(),
                now_ms,
                &evict_ctx,
                vram_boundary,
                need,
                &[],
                &[],
            );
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
                    &mut report,
                );
                if report.pages_demoted > 0 {
                    match runtime.drain_all(backend) {
                        Ok(retired) => {
                            report.retired_leases = report.retired_leases.saturating_add(retired);
                        }
                        Err(err) => {
                            serve_err!(
                                "[  warn  ] VMM tier. live VRAM reclaim sync drain failed closed: {err:#}"
                            );
                        }
                    }
                }
            }
            scratch.trim_after_wave(cached_len, used_dense);
        });

        runtime.metrics().record_tier_stats(pool.tier_stats());
        if report.pages_demoted > 0 {
            self.host_tier.clear_prepark_watch();
        }
        let epoch_after = runtime.migration_epoch();
        if report.pages_demoted > 0 || epoch_after != epoch_before {
            self.sync_wide_parked_after_vmm_maintenance(runtime, epoch_after);
        }
        report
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
            (self.cached.ring_id(), self.cached.epoch()),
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
        let epoch_before = runtime.migration_epoch();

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
        let Some((target_tier, mut remaining_budget)) =
            vmm_rebalance_page_budget(stats, runtime.latent_bytes_per_page(), policy)
        else {
            let epoch_after = runtime.migration_epoch();
            if epoch_after != epoch_before {
                self.sync_wide_parked_after_vmm_maintenance(runtime, epoch_after);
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
            let epoch_after = runtime.migration_epoch();
            if epoch_after != epoch_before {
                self.sync_wide_parked_after_vmm_maintenance(runtime, epoch_after);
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
        if target_tier == PageTier::HostVmm && !self.peer_block_cache.is_empty() {
            let usable_vram = stats.vram_capacity.saturating_sub(stats.vram_reserved);
            let target_in_use = ((u128::from(usable_vram as u64)
                * u128::from(policy.demote_low_water_bps))
                / 10_000) as usize;
            let need_vram = stats.vram_in_use.saturating_sub(target_in_use);
            if need_vram > 0
                && self
                    .peer_block_cache
                    .evict_unpinned_vram(need_vram, stats.vram_capacity as u64)
                    > 0
            {
                stats = pool.tier_stats();
                runtime.metrics().record_tier_stats(stats);
                match vmm_rebalance_page_budget(stats, runtime.latent_bytes_per_page(), policy) {
                    Some((PageTier::HostVmm, next_budget)) => {
                        remaining_budget = next_budget;
                    }
                    _ => {
                        // Strict hysteresis: reclaiming unpinned follower peer
                        // blocks brought VRAM below `demote_high_water_bps`
                        // with zero PCIe bytes; do not swing into promotion in
                        // the same maintenance step.
                        let epoch_after = runtime.migration_epoch();
                        if epoch_after != epoch_before {
                            self.sync_wide_parked_after_vmm_maintenance(runtime, epoch_after);
                        }
                        return report;
                    }
                }
            }
        }
        if self.cached.is_empty() {
            let epoch_after = runtime.migration_epoch();
            if epoch_after != epoch_before {
                self.sync_wide_parked_after_vmm_maintenance(runtime, epoch_after);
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
            let used_dense =
                scratch.try_build_dense(&self.cached, dm.as_deref(), self.rank, host_prepark_slot);
            let sparse = if used_dense {
                None
            } else {
                Some(SparseSlotGraph::build(
                    &self.cached,
                    dm.as_deref(),
                    self.rank,
                    host_prepark_slot,
                ))
            };

            let evict_ctx = EvictionContext::new(
                &preparked_buf[..preparked_len],
                Some(&self.host_tier.prefix_hits),
            );
            if want_demote {
                self.select_cold_vram_demote_actions(
                    scratch,
                    sparse.as_ref(),
                    now_ms,
                    &evict_ctx,
                    vram_boundary,
                    remaining_budget,
                    &[],
                    &[],
                );
            } else {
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
                    let lease_pages = lease.pages();
                    let own_len = lease_pages.len();
                    if own_len == 0 {
                        continue;
                    }
                    let Some(own_offset) = entry.pages.len().checked_sub(own_len) else {
                        continue;
                    };

                    let (not_reply, protection_tier, active, gdsf_band, last_used, seq, slot) =
                        idle_victim_rank_with(entry, now_ms, &evict_ctx);
                    let hit_count =
                        pack_idle_victim_priority(not_reply, protection_tier, active, gdsf_band);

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

                    let tail_pages = &entry.pages[own_offset..];
                    let mut eligible_pages = 0usize;
                    let mut aligned = true;
                    for (&pid, &entry_pid) in lease_pages.iter().zip(tail_pages.iter()) {
                        if i32::try_from(pid).ok() != Some(entry_pid) {
                            aligned = false;
                            break;
                        }
                        if pid >= vram_boundary && pid < total_capacity {
                            eligible_pages += 1;
                        }
                    }
                    if !aligned || eligible_pages == 0 {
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
                    &mut report,
                );
            }

            scratch.trim_after_wave(cached_len, used_dense);
        });

        runtime.metrics().record_tier_stats(pool.tier_stats());
        if report.pages_demoted > 0 || report.pages_promoted > 0 {
            self.host_tier.clear_prepark_watch();
        }
        let epoch_after = runtime.migration_epoch();
        if report.pages_demoted > 0 || report.pages_promoted > 0 || epoch_after != epoch_before {
            self.sync_wide_parked_after_vmm_maintenance(runtime, epoch_after);
        }

        report
    }

    /// Select up to `budget` pages from the coldest eligible idle VRAM entries
    /// in `self.cached` into `scratch.selected_actions`, skipping any entry
    /// listed in `excluded_indices` or `excluded_slots`.
    #[allow(clippy::too_many_arguments)]
    fn select_cold_vram_demote_actions(
        &self,
        scratch: &mut VmmLiveScratch,
        sparse: Option<&SparseSlotGraph>,
        now_ms: u64,
        evict_ctx: &EvictionContext<'_>,
        vram_boundary: u64,
        budget: usize,
        excluded_indices: &[usize],
        excluded_slots: &[i64],
    ) {
        scratch.demote_heap.clear();
        scratch.selected_actions.clear();
        if budget == 0 {
            return;
        }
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
                || (!excluded_indices.is_empty() && excluded_indices.contains(&idx))
                || (!excluded_slots.is_empty() && excluded_slots.contains(&entry.slot))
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
            let lease_pages = lease.pages();
            let own_len = lease_pages.len();
            if own_len == 0 {
                continue;
            }
            let Some(own_offset) = entry.pages.len().checked_sub(own_len) else {
                continue;
            };

            let (not_reply, protection_tier, active, gdsf_band, last_used, seq, slot) =
                idle_victim_rank_with(entry, now_ms, evict_ctx);
            let hit_count =
                pack_idle_victim_priority(not_reply, protection_tier, active, gdsf_band);

            if heap_pages >= remaining_u128 {
                if let Some(worst) = scratch.demote_heap.peek() {
                    match (hit_count, last_used).cmp(&(worst.hit_count, worst.last_used)) {
                        Ordering::Greater => continue,
                        Ordering::Equal => {
                            let worst_pages = worst.rev_eligible_pages.0;
                            if own_len < worst_pages
                                || (own_len == worst_pages
                                    && (seq, slot, idx) > (worst.seq, worst.slot, worst.deque_idx))
                            {
                                continue;
                            }
                        }
                        Ordering::Less => {}
                    }
                }
            }

            let tail_pages = &entry.pages[own_offset..];
            let mut eligible_pages = 0usize;
            let mut aligned = true;
            for (&pid, &entry_pid) in lease_pages.iter().zip(tail_pages.iter()) {
                if i32::try_from(pid).ok() != Some(entry_pid) {
                    aligned = false;
                    break;
                }
                if pid < vram_boundary {
                    eligible_pages += 1;
                }
            }
            if !aligned || eligible_pages == 0 {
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
        report: &mut VmmLiveMaintenanceReport,
    ) {
        scratch.invalidated_slots.clear();
        scratch.promoted_slots.clear();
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
                match retire_subtree_for_vmm_migration(
                    dm_ref,
                    self.rank,
                    &scratch.subtree_slots,
                    runtime,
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
            scratch.old_pids.clear();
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
                        scratch.old_pids.push(pid);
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

            let migration_res = {
                let Some(entry) = self.cached.get_mut(deque_idx) else {
                    queue_retired_resync(
                        runtime,
                        &scratch.subtree_slots,
                        &mut scratch.invalidated_slots,
                    );
                    continue;
                };
                let Some(lease) = entry.lease.as_mut() else {
                    queue_retired_resync(
                        runtime,
                        &scratch.subtree_slots,
                        &mut scratch.invalidated_slots,
                    );
                    continue;
                };
                runtime.migrate_lease_wave_queued(
                    pool,
                    lease,
                    &scratch.positions,
                    target_tier,
                    backend,
                )
            };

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
                    // Extract exact `(logical_index, old_i32, new_i32)` swaps
                    // from the committed lease and apply them to `entry.pages`
                    // plus every idle descendant in `subtree_slots`.
                    scratch.swaps.clear();
                    {
                        let Some(entry) = self.cached.get_mut(deque_idx) else {
                            if let Some(d) = displaced {
                                wave_displaced.push(d);
                            }
                            continue;
                        };
                        let Some(lease) = entry.lease.as_ref() else {
                            if let Some(d) = displaced {
                                wave_displaced.push(d);
                            }
                            continue;
                        };
                        let lease_pages = lease.pages();
                        for (&pos, &old_pid) in
                            scratch.positions.iter().zip(scratch.old_pids.iter())
                        {
                            let new_pid = lease_pages[pos];
                            let logical_idx = own_offset + pos;
                            let old_i32 = old_pid as i32;
                            let new_i32 = new_pid as i32;
                            debug_assert_eq!(entry.pages[logical_idx], old_i32);
                            entry.pages[logical_idx] = new_i32;
                            if logical_idx == 0 {
                                entry.page_base = i64::from(new_i32);
                            }
                            scratch.swaps.push((logical_idx, old_i32, new_i32));
                        }
                    }

                    if scratch.subtree_slots.len() > 1 {
                        if let Some(sp) = sparse {
                            for desc_idx in 1..scratch.subtree_slots.len() {
                                let desc_slot = scratch.subtree_slots[desc_idx];
                                if let Some(entries) = sp.entries_by_slot.get(&desc_slot) {
                                    for &e_idx in entries {
                                        if let Some(desc) = self.cached.get_mut(e_idx) {
                                            if apply_swaps_to_entry(desc, &scratch.swaps) {
                                                report.descendants_updated += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            let g = scratch.gen_cur;
                            for desc_idx in 1..scratch.subtree_slots.len() {
                                let desc_slot = scratch.subtree_slots[desc_idx] as usize;
                                if desc_slot >= scratch.nodes.len()
                                    || scratch.nodes[desc_slot].gen != g
                                {
                                    continue;
                                }
                                let mut e_idx = scratch.nodes[desc_slot].entry_head;
                                while e_idx != LIVE_NONE {
                                    if let Some(desc) = self.cached.get_mut(e_idx as usize) {
                                        if apply_swaps_to_entry(desc, &scratch.swaps) {
                                            report.descendants_updated += 1;
                                        }
                                    }
                                    e_idx = scratch.next_same_slot[e_idx as usize];
                                }
                            }
                        }
                    }

                    if dm.is_some() {
                        scratch
                            .invalidated_slots
                            .extend_from_slice(&scratch.subtree_slots);
                    }
                    report.entries_migrated += 1;
                    let has_displaced = displaced.is_some();
                    if let Some(d) = displaced {
                        wave_displaced.push(d);
                    }
                    match receipt.target_tier {
                        PageTier::HostVmm => report.pages_demoted += receipt.pages_migrated,
                        PageTier::Vram => {
                            report.pages_promoted += receipt.pages_migrated;
                            if has_displaced {
                                scratch
                                    .promoted_slots
                                    .extend_from_slice(&scratch.subtree_slots);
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

        if !scratch.invalidated_slots.is_empty() {
            if let Some(dm_ref) = dm {
                scratch.invalidated_slots.sort_unstable();
                scratch.invalidated_slots.dedup();
                dm_ref.invalidate_rank_wide_parked_slots(self.rank, &scratch.invalidated_slots);
            }
        }

        let promoted_slots = if scratch.promoted_slots.is_empty() {
            Vec::new()
        } else {
            scratch.promoted_slots.sort_unstable();
            scratch.promoted_slots.dedup();
            scratch.promoted_slots.clone()
        };
        if !wave_displaced.is_empty() || !promoted_slots.is_empty() {
            match runtime.commit_wave_event(wave_displaced, promoted_slots, backend) {
                Ok(VmmWaveCommitOutcome::Empty) => {}
                Ok(VmmWaveCommitOutcome::Recorded(_)) => {
                    match runtime.fence_compute_stream(self.stream, backend) {
                        Ok(Some(_)) => report.compute_stream_fenced = true,
                        Ok(None) => {}
                        Err(err) => {
                            serve_err!(
                                "[  warn  ] VMM tier. compute-stream event fence failed ({err:#}); \
                                 draining copy stream synchronously for safety"
                            );
                            let _ = runtime.drain_all(backend);
                            report.compute_stream_fenced = true;
                        }
                    }
                }
                Ok(VmmWaveCommitOutcome::SyncedFallback { retired }) => {
                    report.retired_leases = report.retired_leases.saturating_add(retired);
                    report.compute_stream_fenced = true;
                    serve_err!(
                        "[  warn  ] VMM tier. wave-end event commit fell back to synchronous \
                         copy-stream drain ({retired} displaced lease(s) retired)"
                    );
                }
                Err(err) => {
                    serve_err!("[  warn  ] VMM tier. wave-end event commit failed closed: {err:#}");
                }
            }
        }

        if report.pages_demoted > 0 || report.pages_promoted > 0 {
            // Idle-only VMM migrations touch zero active decode lane tables
            // (`in_use == false && shared_readers == 0`), so `WaveResident`
            // stays valid across all active lanes (`c144382`).
            self.prefix_seq = self.prefix_seq.saturating_add(1);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SubtreeRetireStatus {
    Ready { retired_any: bool },
    Pinned { retired_any: bool },
}

/// Retire every parked DualMode advertisement in `subtree_slots` before
/// migrating physical page IDs. If a later slot is `PinnedByPeer` after one or
/// more earlier slots were already retired, advance `runtime`'s resync epoch so
/// `DualModeDigestCache::sync_parked_checkpoints_filtered` re-publishes those
/// untouched earlier slots on the very next wave.
fn retire_subtree_for_vmm_migration(
    dm: &DualModeWorldState,
    rank: usize,
    subtree_slots: &[i64],
    runtime: &mut VmmTierRuntime,
) -> SubtreeRetireStatus {
    let mut retired_any = false;
    for &slot in subtree_slots {
        if let Ok(row) = usize::try_from(slot) {
            match dm.try_retire_parked_slot_for_eviction(rank, row) {
                EvictionRetireOutcome::PinnedByPeer => {
                    if retired_any {
                        runtime.note_parked_checkpoint_resync();
                    }
                    return SubtreeRetireStatus::Pinned { retired_any };
                }
                EvictionRetireOutcome::Retired(n) => {
                    if n > 0 {
                        retired_any = true;
                    }
                }
                EvictionRetireOutcome::NotRegistered => {}
            }
        }
    }
    SubtreeRetireStatus::Ready { retired_any }
}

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
fn pack_idle_victim_priority(
    not_reply: bool,
    protection_tier: u8,
    active: bool,
    gdsf_band: u8,
) -> u32 {
    (u32::from(protection_tier) << 10)
        | (u32::from(active) << 9)
        | (u32::from(gdsf_band) << 1)
        | u32::from(not_reply)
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
}

#[cfg(test)]
#[path = "vmm_tier_live_tests.rs"]
mod tests;
