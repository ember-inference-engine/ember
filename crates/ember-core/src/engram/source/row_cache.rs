//! Bounded slab-backed row cache with O(1) SplitMix64 lookup, pinning, and
//! scan-resistant two-segment SLRU (Probation + Protected) for disk-backed
//! Engram tables.
//!
//! Pure LRU (`prot_limit == 0`, [`RowCache::new`]) is preserved for callers and
//! reference tests expecting exact global minimum-stamp eviction. Disk-backed
//! Engram sources (`TableBacking::Disk` / `Backing::Direct`) use
//! [`RowCache::new_slru`], which splits the capacity into a 20% probation
//! scan-filter segment and an 80% protected hot Zipfian segment:
//!
//! * newly fetched rows enter the front of **Probation** (`protected = false`);
//! * a cache hit on a probation row **promotes** it to the front of **Protected**
//!   (`protected = true`), demoting the oldest unpinned protected row back to
//!   the front of Probation when Protected exceeds `prot_limit`;
//! * a cache hit on a protected row moves it to the front of Protected;
//! * eviction trims from the tail of Probation before ever touching Protected,
//!   so a one-shot 128k–164k prefill scan cannot flush hot Zipfian decode rows
//!   out of RAM.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::CACHE_ROWS;

/// Upper bound on automatic SLRU row cache capacity per disk-backed Engram
/// table on large-RAM hosts (`>= 64 GiB` available): `8,388,608` rows (~2.5 GiB
/// per DSV4.1 table, ~5.0 GiB total shared across all local DP ranks).
pub(super) const DISK_CACHE_MAX_ROWS: usize = 8_388_608;

/// Target fraction of available host memory a disk-backed Engram row cache may
/// occupy per table (`2.5%`, i.e., `<= 5%` across a 2-table catalog like DSV4.1)
/// so host RAM stays overwhelmingly free for VMM KV cache tiers.
const DISK_CACHE_AVAIL_DIVISOR: u64 = 40;

/// Approximate per-row memory overhead in [`RowCache`] (HashMap slot + LruNode).
const ROW_META_OVERHEAD_BYTES: u64 = 64;

/// Host available-memory floor (`64 GiB`) above which disk-backed Engram tables
/// expand their shared SLRU cache from [`CACHE_ROWS`] up to
/// [`DISK_CACHE_MAX_ROWS`].
const LARGE_HOST_AVAIL_BYTES: u64 = 64 << 30;

/// Zero-`unsafe` SplitMix64 hasher for internal `u64` Engram row IDs, avoiding
/// SipHash-1-3 overhead on hot [`RowCache`] lookups/inserts (up to 8.39M rows).
#[derive(Default)]
pub(super) struct RowIdHasher(u64);

impl Hasher for RowIdHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        let mut z = self.0.wrapping_add(i).wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.0 = z ^ (z >> 31);
    }
}

pub(super) type RowIdMap<V> = HashMap<u64, V, BuildHasherDefault<RowIdHasher>>;

/// Sentinel slot index indicating no neighbor in [`RowCache`]'s intrusive lists.
pub(super) const LRU_NONE: u32 = u32::MAX;

/// Intrusive doubly-linked list node parallel to `weight_slab`/`scale_slab`.
#[derive(Debug, Clone, Copy)]
pub(super) struct LruNode {
    pub(super) row: u64,
    pub(super) stamp: u64,
    pub(super) prev: u32,
    pub(super) next: u32,
}

/// Metadata for one cached row stored inside [`RowCache`]'s contiguous byte slabs.
#[derive(Debug, Clone, Copy)]
pub(super) struct CachedMeta {
    /// Dense slot index in `weight_slab`, `scale_slab`, and `lru_nodes`.
    pub(super) slot: u32,
    /// Logical clock value of the last hit or insert.
    pub(super) stamp: u64,
    /// How many in-flight gathers still need this row. A pinned row is never
    /// evicted; dropping the last [`RowPins`] makes it evictable again.
    pub(super) pins: u32,
    /// True iff `slot` is linked in its segment's intrusive list (`prob` or
    /// `prot`). Pinned rows and unpinned rows with historical stamps waiting in
    /// `reentered` keep `in_lru == false`.
    pub(super) in_lru: bool,
    /// True iff this row belongs to the Protected hot segment (always `false`
    /// when `prot_limit == 0`).
    pub(super) protected: bool,
}

/// Compute a safe bounded SLRU row limit for a disk-backed Engram table.
///
/// Never exceeds `table_rows` (so synthetic/small tables stay tiny), never
/// exceeds `2.5%` of effective available RAM per table when host memory is
/// known (keeping ~95% of RAM free for VMM `HostTier` and other pools), and
/// expands from [`CACHE_ROWS`] to [`DISK_CACHE_MAX_ROWS`] on `>= 64 GiB` hosts
/// where a single shared cache serves all local DP ranks.
#[must_use]
pub(super) fn disk_cache_row_limit(
    table_rows: u64,
    weight_row: u64,
    scale_row: u64,
    available_bytes: Option<u64>,
) -> usize {
    let table_cap = usize::try_from(table_rows).unwrap_or(usize::MAX).max(1);
    let per_row = weight_row
        .saturating_add(scale_row)
        .saturating_add(ROW_META_OVERHEAD_BYTES)
        .max(1);
    let desired = match available_bytes {
        Some(avail) => {
            let ceiling = if avail >= LARGE_HOST_AVAIL_BYTES {
                DISK_CACHE_MAX_ROWS
            } else {
                CACHE_ROWS
            };
            let budget_bytes = avail / DISK_CACHE_AVAIL_DIVISOR;
            let by_mem = usize::try_from(budget_bytes / per_row)
                .unwrap_or(usize::MAX)
                .max(1);
            ceiling.min(by_mem)
        }
        None => CACHE_ROWS,
    };
    desired.min(table_cap).max(1)
}

/// Bounded row cache with O(1) SplitMix64 lookup, O(1) intrusive doubly-linked
/// Probation/Protected SLRU (or pure LRU when `prot_limit == 0`), pinning, and
/// flat slab storage.
#[derive(Debug)]
pub(super) struct RowCache {
    pub(super) rows: RowIdMap<CachedMeta>,
    pub(super) weight_slab: Vec<u8>,
    pub(super) scale_slab: Vec<u8>,
    pub(super) lru_nodes: Vec<LruNode>,
    /// Probation segment (also the sole LRU list when `prot_limit == 0`).
    pub(super) lru_head: u32,
    pub(super) lru_tail: u32,
    /// Protected hot segment (empty whenever `prot_limit == 0`).
    pub(super) prot_head: u32,
    pub(super) prot_tail: u32,
    /// Total rows currently marked `protected == true` (pinned + unpinned).
    pub(super) prot_count: usize,
    /// Maximum rows allowed in the Protected segment (`0` selects pure LRU).
    pub(super) prot_limit: usize,
    pub(super) weight_row: usize,
    pub(super) scale_row: usize,
    pub(super) free_slots: Vec<u32>,
    /// Auxiliary min-heap of `(stamp, row)` for unpinned Probation rows whose
    /// latest stamp predates `lru_head` (empty on normal unpinned traffic).
    pub(super) reentered: BinaryHeap<Reverse<(u64, u64)>>,
    /// Auxiliary min-heap of `(stamp, row)` for unpinned Protected rows whose
    /// latest stamp predates `prot_head` (kept separate from `reentered` so
    /// Probation entries can never shadow reentered Protected rows during
    /// Protected demotion).
    pub(super) reentered_prot: BinaryHeap<Reverse<(u64, u64)>>,
    pub(super) clock: u64,
    pub(super) limit: usize,
    pub(super) pinned_count: usize,
}

impl Default for RowCache {
    fn default() -> Self {
        Self::new(CACHE_ROWS)
    }
}

impl RowCache {
    /// Construct a pure-LRU bounded row cache (`prot_limit == 0`).
    pub(super) fn new(limit: usize) -> Self {
        Self::with_protected_limit(limit, 0)
    }

    /// Construct a scan-resistant two-segment SLRU row cache (80% Protected
    /// hot Zipfian segment, 20% Probation scan-filter segment).
    ///
    /// For `limit < 2`, `prot_limit` naturally rounds to `0` (pure LRU).
    pub(super) fn new_slru(limit: usize) -> Self {
        let limit = limit.max(1);
        let prot_limit = (limit.saturating_mul(4)) / 5;
        Self::with_protected_limit(limit, prot_limit)
    }

    pub(super) fn with_protected_limit(limit: usize, prot_limit: usize) -> Self {
        let limit = limit.max(1);
        let prot_limit = prot_limit.min(limit.saturating_sub(1));
        Self {
            rows: RowIdMap::default(),
            weight_slab: Vec::new(),
            scale_slab: Vec::new(),
            lru_nodes: Vec::new(),
            lru_head: LRU_NONE,
            lru_tail: LRU_NONE,
            prot_head: LRU_NONE,
            prot_tail: LRU_NONE,
            prot_count: 0,
            prot_limit,
            weight_row: 0,
            scale_row: 0,
            free_slots: Vec::new(),
            reentered: BinaryHeap::new(),
            reentered_prot: BinaryHeap::new(),
            clock: 0,
            limit,
            pinned_count: 0,
        }
    }

    #[inline]
    fn list_push_front(&mut self, protected: bool, slot: u32, row: u64, stamp: u64) {
        let old_head = if protected {
            self.prot_head
        } else {
            self.lru_head
        };
        self.lru_nodes[slot as usize] = LruNode {
            row,
            stamp,
            prev: LRU_NONE,
            next: old_head,
        };
        if old_head != LRU_NONE {
            self.lru_nodes[old_head as usize].prev = slot;
        } else if protected {
            self.prot_tail = slot;
        } else {
            self.lru_tail = slot;
        }
        if protected {
            self.prot_head = slot;
        } else {
            self.lru_head = slot;
        }
    }

    #[inline]
    fn list_unlink(&mut self, protected: bool, slot: u32) {
        let node = self.lru_nodes[slot as usize];
        if node.prev != LRU_NONE {
            self.lru_nodes[node.prev as usize].next = node.next;
        } else if protected {
            self.prot_head = node.next;
        } else {
            self.lru_head = node.next;
        }
        if node.next != LRU_NONE {
            self.lru_nodes[node.next as usize].prev = node.prev;
        } else if protected {
            self.prot_tail = node.prev;
        } else {
            self.lru_tail = node.prev;
        }
        self.lru_nodes[slot as usize].prev = LRU_NONE;
        self.lru_nodes[slot as usize].next = LRU_NONE;
    }

    /// Demote the least-recently-used unpinned Protected row(s) to the front of
    /// Probation until `prot_count <= prot_limit` (or every remaining Protected
    /// row is pinned).
    ///
    /// Giving a demoted hot row a fresh Probation stamp (standard SLRU second
    /// chance) keeps Probation's intrusive list strictly monotonic in O(1)
    /// without pushing to `reentered`.
    fn demote_protected_if_needed(&mut self) {
        while self.prot_count > self.prot_limit {
            let tail_cand = (self.prot_tail != LRU_NONE).then(|| {
                let slot = self.prot_tail;
                let node = self.lru_nodes[slot as usize];
                (node.stamp, node.row, slot)
            });
            let re_cand = self.peek_reentered_prot_live();
            let victim = match (tail_cand, re_cand) {
                (None, None) => break,
                (Some((t_stamp, t_row, t_slot)), Some((r_stamp, _))) if t_stamp <= r_stamp => {
                    self.list_unlink(true, t_slot);
                    (t_row, t_slot)
                }
                (Some((_, t_row, t_slot)), None) => {
                    self.list_unlink(true, t_slot);
                    (t_row, t_slot)
                }
                (_, Some((_, r_row))) => {
                    self.reentered_prot.pop();
                    let slot = self.rows.get(&r_row).expect("live reentered row").slot;
                    (r_row, slot)
                }
            };
            let (demoted_row, demoted_slot) = victim;
            self.clock += 1;
            let stamp = self.clock;
            if let Some(entry) = self.rows.get_mut(&demoted_row) {
                debug_assert!(entry.protected && entry.pins == 0);
                entry.protected = false;
                entry.stamp = stamp;
                entry.in_lru = true;
            }
            self.prot_count -= 1;
            self.list_push_front(false, demoted_slot, demoted_row, stamp);
        }
    }

    /// The row's `(weights, scales)` slices, with its recency stamped now.
    ///
    /// In SLRU mode (`prot_limit > 0`), a hit on a Probation row promotes it
    /// into the Protected hot segment so subsequent cold scans cannot evict it.
    pub(super) fn get(&mut self, row: u64) -> Option<(&[u8], &[u8])> {
        self.clock += 1;
        let clock = self.clock;
        let can_promote = self.prot_limit > 0;
        let (slot, unpinned, was_in_lru, was_protected, now_protected) = {
            let entry = self.rows.get_mut(&row)?;
            entry.stamp = clock;
            let unpinned = entry.pins == 0;
            let was_in_lru = entry.in_lru;
            let was_protected = entry.protected;
            let now_protected = if can_promote && !was_protected {
                entry.protected = true;
                true
            } else {
                was_protected
            };
            if unpinned {
                entry.in_lru = true;
            }
            (
                entry.slot,
                unpinned,
                was_in_lru,
                was_protected,
                now_protected,
            )
        };
        if !was_protected && now_protected {
            self.prot_count += 1;
        }
        if unpinned {
            if was_in_lru {
                let target_head = if now_protected {
                    self.prot_head
                } else {
                    self.lru_head
                };
                if was_protected == now_protected && target_head == slot {
                    self.lru_nodes[slot as usize].stamp = clock;
                } else {
                    self.list_unlink(was_protected, slot);
                    self.list_push_front(now_protected, slot, row, clock);
                }
            } else {
                // Row was waiting in `reentered`; now freshest at `clock` in its
                // target segment. Its superseded heap entry is skipped lazily.
                self.list_push_front(now_protected, slot, row, clock);
            }
        }
        if !was_protected && now_protected && self.prot_count > self.prot_limit {
            self.demote_protected_if_needed();
        }
        let idx = slot as usize;
        let w_start = idx * self.weight_row;
        let s_start = idx * self.scale_row;
        Some((
            &self.weight_slab[w_start..w_start + self.weight_row],
            &self.scale_slab[s_start..s_start + self.scale_row],
        ))
    }

    pub(super) fn insert(&mut self, row: u64, weights: impl AsRef<[u8]>, scales: impl AsRef<[u8]>) {
        let weights = weights.as_ref();
        let scales = scales.as_ref();
        if self.rows.contains_key(&row) {
            return;
        }
        if self.weight_row == 0 && self.scale_row == 0 && self.rows.is_empty() {
            self.weight_row = weights.len();
            self.scale_row = scales.len();
        }
        debug_assert_eq!(weights.len(), self.weight_row);
        debug_assert_eq!(scales.len(), self.scale_row);
        let slot = if let Some(slot) = self.free_slots.pop() {
            let idx = slot as usize;
            let w_start = idx * self.weight_row;
            let s_start = idx * self.scale_row;
            self.weight_slab[w_start..w_start + self.weight_row].copy_from_slice(weights);
            self.scale_slab[s_start..s_start + self.scale_row].copy_from_slice(scales);
            slot
        } else {
            let slot = self.lru_nodes.len() as u32;
            self.weight_slab.extend_from_slice(weights);
            self.scale_slab.extend_from_slice(scales);
            self.lru_nodes.push(LruNode {
                row,
                stamp: 0,
                prev: LRU_NONE,
                next: LRU_NONE,
            });
            slot
        };
        self.clock += 1;
        let stamp = self.clock;
        // New inserts always enter the Probation segment (which is also the
        // sole LRU list when `prot_limit == 0`).
        self.list_push_front(false, slot, row, stamp);
        self.rows.insert(
            row,
            CachedMeta {
                slot,
                stamp,
                pins: 0,
                in_lru: true,
                protected: false,
            },
        );
        self.trim();
    }

    /// Rebuild `reentered` / `reentered_prot` only if stale pin/unpin entries
    /// outnumber live rows.
    fn consolidate_reentered(&mut self) {
        let bound = self.rows.len().saturating_mul(4).max(4096);
        if self.reentered.len() > bound {
            self.reentered = self
                .rows
                .iter()
                .filter(|(_, entry)| entry.pins == 0 && !entry.in_lru && !entry.protected)
                .map(|(&row, entry)| Reverse((entry.stamp, row)))
                .collect();
        }
        if self.reentered_prot.len() > bound {
            self.reentered_prot = self
                .rows
                .iter()
                .filter(|(_, entry)| entry.pins == 0 && !entry.in_lru && entry.protected)
                .map(|(&row, entry)| Reverse((entry.stamp, row)))
                .collect();
        }
    }

    /// Number of rows pinned by in-flight gathers.
    pub(super) fn pinned_rows(&self) -> usize {
        self.pinned_count
    }

    /// Pin rows already present. Returns rows that transitioned from unpinned
    /// to pinned (`pins: 0 -> 1`).
    #[cfg(test)]
    pub(super) fn pin(&mut self, rows: &[u64]) -> Vec<u64> {
        self.pin_inner(rows, false)
    }

    /// Pin rows already present, recording every incremented row when
    /// `record_all_increments` is true so [`RowPins::drop`] balances duplicate
    /// row IDs and overlapping pin guards 1-to-1 without leaking `entry.pins`.
    pub(super) fn pin_inner(&mut self, rows: &[u64], record_all_increments: bool) -> Vec<u64> {
        let mut pinned = Vec::new();
        for &row in rows {
            let unlink = if let Some(entry) = self.rows.get_mut(&row) {
                let was_unpinned = entry.pins == 0;
                let unlink = if was_unpinned {
                    self.pinned_count += 1;
                    let was_in_lru = entry.in_lru;
                    entry.in_lru = false;
                    was_in_lru.then_some((entry.protected, entry.slot))
                } else {
                    None
                };
                entry.pins = entry.pins.saturating_add(1);
                if was_unpinned || record_all_increments {
                    pinned.push(row);
                }
                unlink
            } else {
                None
            };
            if let Some((protected, slot)) = unlink {
                self.list_unlink(protected, slot);
            }
        }
        pinned
    }

    pub(super) fn unpin(&mut self, rows: &[u64]) -> bool {
        let mut pushed = false;
        let mut any_unpinned = false;
        let mut check_demote = false;
        for &row in rows {
            let prob_head_stamp =
                (self.lru_head != LRU_NONE).then(|| self.lru_nodes[self.lru_head as usize].stamp);
            let prot_head_stamp =
                (self.prot_head != LRU_NONE).then(|| self.lru_nodes[self.prot_head as usize].stamp);
            let push_front = if let Some(entry) = self.rows.get_mut(&row) {
                if entry.pins > 0 {
                    entry.pins -= 1;
                    if entry.pins == 0 {
                        self.pinned_count -= 1;
                        any_unpinned = true;
                        let head_stamp = if entry.protected {
                            prot_head_stamp
                        } else {
                            prob_head_stamp
                        };
                        if entry.protected {
                            check_demote = true;
                        }
                        if head_stamp.is_none_or(|hs| entry.stamp > hs) {
                            entry.in_lru = true;
                            Some((entry.protected, entry.slot, entry.stamp))
                        } else {
                            entry.in_lru = false;
                            if entry.protected {
                                self.reentered_prot.push(Reverse((entry.stamp, row)));
                            } else {
                                self.reentered.push(Reverse((entry.stamp, row)));
                            }
                            pushed = true;
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((protected, slot, stamp)) = push_front {
                self.list_push_front(protected, slot, row, stamp);
            }
        }
        if pushed {
            self.consolidate_reentered();
        }
        if check_demote && self.prot_count > self.prot_limit {
            self.demote_protected_if_needed();
        }
        any_unpinned
    }

    /// Drop every unpinned row, returning how many were dropped.
    pub(super) fn clear_unpinned(&mut self) -> usize {
        let before = self.rows.len();
        let free_slots = &mut self.free_slots;
        let prot_count = &mut self.prot_count;
        self.rows.retain(|_, entry| {
            if entry.pins > 0 {
                true
            } else {
                if entry.protected {
                    *prot_count -= 1;
                }
                free_slots.push(entry.slot);
                false
            }
        });
        let dropped = before - self.rows.len();
        if dropped > 0 {
            self.lru_head = LRU_NONE;
            self.lru_tail = LRU_NONE;
            self.prot_head = LRU_NONE;
            self.prot_tail = LRU_NONE;
            self.reentered.clear();
            self.reentered_prot.clear();
            if self.rows.is_empty() {
                self.rows.shrink_to_fit();
                self.weight_slab.clear();
                self.weight_slab.shrink_to_fit();
                self.scale_slab.clear();
                self.scale_slab.shrink_to_fit();
                self.lru_nodes.clear();
                self.lru_nodes.shrink_to_fit();
                self.free_slots.clear();
                self.free_slots.shrink_to_fit();
                self.reentered.shrink_to_fit();
                self.reentered_prot.shrink_to_fit();
            }
        }
        dropped
    }

    /// Pop stale entries from `reentered` and return the live minimum
    /// `(stamp, row)` waiting in Probation, if any.
    #[inline]
    fn peek_reentered_prob_live(&mut self) -> Option<(u64, u64)> {
        while let Some(&Reverse((stamp, row))) = self.reentered.peek() {
            let live = self
                .rows
                .get(&row)
                .is_some_and(|e| e.pins == 0 && !e.in_lru && !e.protected && e.stamp == stamp);
            if live {
                return Some((stamp, row));
            }
            self.reentered.pop();
        }
        None
    }

    /// Pop stale entries from `reentered_prot` and return the live minimum
    /// `(stamp, row)` waiting in Protected, if any.
    #[inline]
    fn peek_reentered_prot_live(&mut self) -> Option<(u64, u64)> {
        while let Some(&Reverse((stamp, row))) = self.reentered_prot.peek() {
            let live = self
                .rows
                .get(&row)
                .is_some_and(|e| e.pins == 0 && !e.in_lru && e.protected && e.stamp == stamp);
            if live {
                return Some((stamp, row));
            }
            self.reentered_prot.pop();
        }
        None
    }

    /// Evict unpinned rows until the bound holds, preferring Probation before
    /// Protected and oldest stamp within each tier.
    fn trim(&mut self) {
        if self.rows.len() <= self.limit {
            return;
        }
        while self.rows.len() > self.limit {
            // Tier 0: Probation (intrusive tail vs Probation reentered heap).
            let prob_list = (self.lru_tail != LRU_NONE).then(|| {
                let slot = self.lru_tail;
                let node = self.lru_nodes[slot as usize];
                (node.stamp, node.row, slot)
            });
            let prob_re = if self.reentered.is_empty() {
                None
            } else {
                self.peek_reentered_prob_live()
            };
            match (prob_list, prob_re) {
                (Some((l_stamp, l_row, l_slot)), Some((r_stamp, _))) if l_stamp <= r_stamp => {
                    self.list_unlink(false, l_slot);
                    if let Some(removed) = self.rows.remove(&l_row) {
                        self.free_slots.push(removed.slot);
                    }
                    continue;
                }
                (Some((_, l_row, l_slot)), None) => {
                    self.list_unlink(false, l_slot);
                    if let Some(removed) = self.rows.remove(&l_row) {
                        self.free_slots.push(removed.slot);
                    }
                    continue;
                }
                (_, Some((_, r_row))) => {
                    self.reentered.pop();
                    if let Some(removed) = self.rows.remove(&r_row) {
                        self.free_slots.push(removed.slot);
                    }
                    continue;
                }
                (None, None) => {}
            }

            // Tier 1: Protected (only when Probation has no unpinned rows).
            let prot_list = (self.prot_tail != LRU_NONE).then(|| {
                let slot = self.prot_tail;
                let node = self.lru_nodes[slot as usize];
                (node.stamp, node.row, slot)
            });
            let prot_re = if self.reentered_prot.is_empty() {
                None
            } else {
                self.peek_reentered_prot_live()
            };
            match (prot_list, prot_re) {
                (None, None) => break,
                (Some((l_stamp, l_row, l_slot)), Some((r_stamp, _))) if l_stamp <= r_stamp => {
                    self.list_unlink(true, l_slot);
                    if let Some(removed) = self.rows.remove(&l_row) {
                        if removed.protected {
                            self.prot_count -= 1;
                        }
                        self.free_slots.push(removed.slot);
                    }
                }
                (Some((_, l_row, l_slot)), None) => {
                    self.list_unlink(true, l_slot);
                    if let Some(removed) = self.rows.remove(&l_row) {
                        if removed.protected {
                            self.prot_count -= 1;
                        }
                        self.free_slots.push(removed.slot);
                    }
                }
                (_, Some((_, r_row))) => {
                    self.reentered_prot.pop();
                    if let Some(removed) = self.rows.remove(&r_row) {
                        if removed.protected {
                            self.prot_count -= 1;
                        }
                        self.free_slots.push(removed.slot);
                    }
                }
            }
        }
    }
}

/// Shared row cache paired with a lock-free dirty flag so populated-mapping
/// direct/parallel gathers reclaim any unpinned rows filled during boot warm
/// overlap in one single-bit `Acquire` check (~0.3 ns steady-state, zero mutex).
#[derive(Debug, Default)]
pub(super) struct SharedRowCache {
    inner: Mutex<RowCache>,
    has_unpinned: AtomicBool,
}

impl SharedRowCache {
    /// Construct a scan-resistant SLRU shared cache for a disk-backed table.
    pub(super) fn new_slru(capacity: usize) -> Self {
        Self {
            inner: Mutex::new(RowCache::new_slru(capacity)),
            has_unpinned: AtomicBool::new(false),
        }
    }

    #[cfg(test)]
    pub(super) fn with_capacity(capacity: usize) -> Self {
        Self {
            inner: Mutex::new(RowCache::new(capacity)),
            has_unpinned: AtomicBool::new(false),
        }
    }

    #[inline]
    pub(super) fn lock(&self) -> MutexGuard<'_, RowCache> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[inline]
    pub(super) fn mark_has_unpinned(&self) {
        if !self.has_unpinned.load(Ordering::Relaxed) {
            self.has_unpinned.store(true, Ordering::Release);
        }
    }

    #[inline]
    pub(super) fn clear_unpinned_if_dirty(&self) {
        if self.has_unpinned.load(Ordering::Acquire) {
            let mut cache = self.lock();
            cache.clear_unpinned();
            self.has_unpinned.store(false, Ordering::Release);
        }
    }
}

/// A set of rows pinned in a [`super::RowSource`]'s cache. The rows cannot be
/// evicted until this guard is dropped, which is when the gather that
/// prefetched them has been consumed.
#[derive(Debug)]
pub struct RowPins {
    pub(super) cache: Arc<SharedRowCache>,
    pub(super) rows: Vec<u64>,
}

impl Drop for RowPins {
    fn drop(&mut self) {
        let mut cache = self.cache.lock();
        if cache.unpin(&self.rows) {
            self.cache.mark_has_unpinned();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slru_hot_zipfian_working_set_survives_10x_cold_prefill_scan() {
        const CAP: usize = 256;
        const HOT: u64 = 160; // fits inside 80% protected budget (204)
        const COLD_SCAN: u64 = (CAP as u64) * 10;

        let mut slru = RowCache::new_slru(CAP);
        let mut lru = RowCache::new(CAP);
        let w = |r: u64| [(r & 0xff) as u8; 16];
        let s = |r: u64| [((r * 7) & 0xff) as u8; 2];

        // 1. Seed the hot Zipfian decode working set and hit each row once
        //    so SLRU promotes all HOT rows into the Protected segment.
        for r in 0..HOT {
            slru.insert(r, w(r), s(r));
            lru.insert(r, w(r), s(r));
        }
        for r in 0..HOT {
            assert!(slru.get(r).is_some());
            assert!(lru.get(r).is_some());
        }

        // 2. Stream a 10x-capacity one-shot cold prefill scan through both caches.
        for r in 10_000..(10_000 + COLD_SCAN) {
            slru.insert(r, w(r), s(r));
            lru.insert(r, w(r), s(r));
        }

        // 3. Plain LRU lost 100% of the hot working set; SLRU kept 100% of it.
        let slru_kept = (0..HOT).filter(|&r| slru.get(r).is_some()).count();
        let lru_kept = (0..HOT).filter(|&r| lru.get(r).is_some()).count();
        assert_eq!(
            lru_kept, 0,
            "plain LRU flushes hot working set on cold scan"
        );
        assert_eq!(
            slru_kept, HOT as usize,
            "SLRU must retain 100% of promoted hot Zipfian rows across cold scan"
        );
        assert_eq!(slru.rows.len(), CAP);
        assert!(slru.prot_count <= slru.prot_limit);

        // 4. Adaptation: when a NEW working set becomes genuinely hot (2 accesses),
        //    it promotes into Protected and demotes the oldest protected rows cleanly.
        let new_hot_base = 50_000u64;
        for r in new_hot_base..(new_hot_base + 180) {
            slru.insert(r, w(r), s(r));
            assert!(slru.get(r).is_some(), "new row must hit in probation");
        }
        let new_kept = (new_hot_base..(new_hot_base + 180))
            .filter(|&r| slru.get(r).is_some())
            .count();
        assert_eq!(
            new_kept, 180,
            "SLRU must smoothly admit a newly-hot working set without lock-in"
        );
        assert!(slru.prot_count <= slru.prot_limit);
    }

    #[test]
    fn slru_matches_reference_oracle_across_10000_random_ops() {
        const CAP: usize = 32;
        const PROT_LIMIT: usize = (CAP * 4) / 5; // 25
        const UNIVERSE: u64 = 96;
        const OPS: usize = 10_000;

        #[derive(Clone, Copy)]
        struct OracleMeta {
            stamp: u64,
            pins: u32,
            protected: bool,
        }

        let mut cache = RowCache::new_slru(CAP);
        assert_eq!(cache.prot_limit, PROT_LIMIT);
        let mut oracle: HashMap<u64, OracleMeta> = HashMap::new();
        let mut oracle_clock = 0u64;
        let mut state = 0x7a2f_93c1_44b0_19d3u64;
        let mut next_u64 = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let mut active_pins: Vec<Vec<u64>> = Vec::new();

        let demote_oracle = |oracle: &mut HashMap<u64, OracleMeta>, clock: &mut u64| {
            while oracle.values().filter(|m| m.protected).count() > PROT_LIMIT {
                let victim = oracle
                    .iter()
                    .filter(|(_, m)| m.protected && m.pins == 0)
                    .min_by_key(|(&r, m)| (m.stamp, r))
                    .map(|(&r, _)| r);
                let Some(v) = victim else { break };
                *clock += 1;
                let entry = oracle.get_mut(&v).unwrap();
                entry.protected = false;
                entry.stamp = *clock;
            }
        };

        for step in 0..OPS {
            let op = next_u64() % 100;
            if op < 40 {
                let row = next_u64() % UNIVERSE;
                let w = [(row & 0xff) as u8; 8];
                let s = [((row * 7) & 0xff) as u8; 2];
                cache.insert(row, w, s);
                if let std::collections::hash_map::Entry::Vacant(slot) = oracle.entry(row) {
                    oracle_clock += 1;
                    slot.insert(OracleMeta {
                        stamp: oracle_clock,
                        pins: 0,
                        protected: false,
                    });
                    while oracle.len() > CAP {
                        let victim = oracle
                            .iter()
                            .filter(|(_, m)| m.pins == 0)
                            .min_by_key(|(&r, m)| (u8::from(m.protected), m.stamp, r))
                            .map(|(&r, _)| r);
                        let Some(v) = victim else { break };
                        oracle.remove(&v);
                    }
                }
            } else if op < 75 {
                let row = next_u64() % UNIVERSE;
                let got = cache.get(row).map(|(w, s)| (w.to_vec(), s.to_vec()));
                oracle_clock += 1;
                if let Some(meta) = oracle.get_mut(&row) {
                    meta.stamp = oracle_clock;
                    let promoted = !meta.protected;
                    meta.protected = true;
                    let want_w = vec![(row & 0xff) as u8; 8];
                    let want_s = vec![((row * 7) & 0xff) as u8; 2];
                    assert_eq!(got, Some((want_w, want_s)), "step {step} hit row {row}");
                    if promoted {
                        demote_oracle(&mut oracle, &mut oracle_clock);
                    }
                } else {
                    assert_eq!(got, None, "step {step} miss row {row}");
                }
            } else if op < 87 {
                let n = ((next_u64() % 4) + 1) as usize;
                let batch: Vec<u64> = (0..n).map(|_| next_u64() % UNIVERSE).collect();
                let pinned = cache.pin(&batch);
                let mut oracle_pinned = Vec::new();
                for &r in &batch {
                    if let Some(meta) = oracle.get_mut(&r) {
                        if meta.pins == 0 {
                            oracle_pinned.push(r);
                        }
                        meta.pins = meta.pins.saturating_add(1);
                    }
                }
                assert_eq!(pinned, oracle_pinned, "step {step} pin");
                if !batch.is_empty() {
                    active_pins.push(batch);
                }
            } else if op < 97 {
                if !active_pins.is_empty() {
                    let idx = (next_u64() as usize) % active_pins.len();
                    let batch = active_pins.swap_remove(idx);
                    cache.unpin(&batch);
                    let mut check_demote = false;
                    for &r in &batch {
                        if let Some(meta) = oracle.get_mut(&r) {
                            if meta.pins > 0 {
                                meta.pins -= 1;
                                if meta.pins == 0 && meta.protected {
                                    check_demote = true;
                                }
                            }
                        }
                    }
                    if check_demote {
                        demote_oracle(&mut oracle, &mut oracle_clock);
                    }
                }
            } else {
                let dropped = cache.clear_unpinned();
                let before = oracle.len();
                oracle.retain(|_, meta| meta.pins > 0);
                assert_eq!(dropped, before - oracle.len(), "step {step} clear_unpinned");
            }

            let oracle_pinned_count = oracle.values().filter(|m| m.pins > 0).count();
            let oracle_prot_count = oracle.values().filter(|m| m.protected).count();
            assert_eq!(cache.pinned_rows(), oracle_pinned_count, "step {step}");
            assert_eq!(cache.prot_count, oracle_prot_count, "step {step}");
            assert_eq!(cache.rows.len(), oracle.len(), "step {step} len");
            for (&r, meta) in &oracle {
                let entry = cache
                    .rows
                    .get(&r)
                    .unwrap_or_else(|| panic!("step {step} missing row {r}"));
                assert_eq!(entry.stamp, meta.stamp, "step {step} row {r} stamp");
                assert_eq!(entry.pins, meta.pins, "step {step} row {r} pins");
                assert_eq!(
                    entry.protected, meta.protected,
                    "step {step} row {r} protected"
                );
            }
        }
    }

    #[test]
    fn disk_cache_row_limit_scales_safely_with_host_ram_and_table_size() {
        const GIB: u64 = 1 << 30;
        const DSV41_ROWS: u64 = 384_000_000;
        // 512 GiB host (e.g. Super, ~400 GiB avail): expands to full 8.39M rows/table.
        assert_eq!(
            disk_cache_row_limit(DSV41_ROWS, 256, 8, Some(400 * GIB)),
            DISK_CACHE_MAX_ROWS
        );
        // 64 GiB host (~48 GiB avail): bounded to <= 2.5% of avail (~1.2 GiB / 328 B ≈ 3.9M).
        let med = disk_cache_row_limit(DSV41_ROWS, 256, 8, Some(48 * GIB));
        assert!(med > 3_500_000 && med <= CACHE_ROWS, "med={med}");
        // Tight 4 GiB container: never overshoots 2.5% (~102 MiB).
        let tiny = disk_cache_row_limit(DSV41_ROWS, 256, 8, Some(4 * GIB));
        assert!((250_000..400_000).contains(&tiny), "tiny={tiny}");
        // Synthetic small test table: clamped to table rows.
        assert_eq!(disk_cache_row_limit(128, 256, 8, Some(400 * GIB)), 128);
        // Unknown host RAM: defaults cleanly to CACHE_ROWS.
        assert_eq!(disk_cache_row_limit(DSV41_ROWS, 256, 8, None), CACHE_ROWS);
    }

    #[test]
    fn slru_demotes_reentered_protected_row_even_when_probation_has_reentered_entries() {
        // Regression test for PR #2684 review note 1: an unpinned Probation row
        // waiting in `reentered` must never shadow an older unpinned Protected
        // row waiting in `reentered_prot` during Protected demotion.
        let mut cache = RowCache::with_protected_limit(5, 2);
        let w = [1u8; 4];
        let s = [2u8; 1];

        // 1. Insert + promote rows 10 and 11 (filling prot_limit = 2), pin row 10.
        cache.insert(10, w, s);
        assert!(cache.get(10).is_some()); // oldest Protected stamp
        let pin_prot = cache.pin(&[10]);

        cache.insert(11, w, s);
        assert!(cache.get(11).is_some()); // newer Protected stamp -> prot_head = 11

        // 2. Insert Probation row 20, pin it, then insert newer Probation row 21
        //    so unpinning 20 puts it in Probation `reentered`.
        cache.insert(20, w, s);
        let pin_prob = cache.pin(&[20]);
        cache.insert(21, w, s); // lru_head = 21 with stamp > row 20

        // Unpin 20 (enters `reentered`) and 10 (enters `reentered_prot`, stamp < 11).
        cache.unpin(&pin_prob);
        cache.unpin(&pin_prot);
        assert!(!cache.reentered.is_empty());
        assert!(!cache.reentered_prot.is_empty());

        // 3. Promote row 21 -> prot_count becomes 3 > prot_limit (2): MUST demote
        //    oldest Protected row 10 (from `reentered_prot`), NOT newer row 11!
        assert!(cache.get(21).is_some());
        assert_eq!(cache.prot_count, 2);
        assert!(
            !cache.rows.get(&10).expect("row 10 demoted").protected,
            "oldest Protected row 10 in reentered_prot must be demoted first"
        );
        assert!(
            cache
                .rows
                .get(&11)
                .expect("row 11 stays protected")
                .protected,
            "newer Protected row 11 must remain protected"
        );
        assert!(cache.rows.get(&21).expect("row 21 promoted").protected);
    }
}
