//! Flat open-addressed BPE pair-merge table with parallel partitioned build,
//! compact 8-byte byte-level representation (`sym = 256 + rank`), 64 KiB
//! ASCII byte-pair lookup, 32 KiB L1 hot-merge filter, and stack-allocated
//! merge reduction.

use super::fast_json::MergeChunk;
use super::worker_pool::{run_parallel, run_parallel_unit, SyncMutPtr};
#[cfg(test)]
use super::PairHashMap;
use super::{
    avalanche_hash, ArenaStrMap, MergeEntry, MergeList, NO_BYTE_DEC, NO_DIRECT, RAW_CHAR_BIT,
    SUPERSEDED_LEN,
};
use crate::{Error, Result};
use std::collections::HashMap;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};

#[inline(always)]
fn prefetch_read<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_prefetch` (`PREFETCHT0`) is baseline SSE on all x86_64 CPUs;
    // it is a non-faulting hint instruction that never mutates memory.
    unsafe {
        std::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = ptr;
}

/// Insert one occupied non-ASCII compact slot into an 8-way top-lowest-rank
/// hot-merge filter bucket.
#[inline(always)]
fn insert_hot_merge_slot(hot_merges: &mut [HotMergeBucket], slot: u64) {
    let key_hi = slot & COMPACT_KEY_MASK;
    let rank = slot & COMPACT_MASK;
    let bucket = &mut hot_merges[hash_compact_pair(key_hi) & HOT_MERGE_MASK].0;
    let mut worst_idx = 0usize;
    let mut worst_rank = 0u64;
    for (j, &cur) in bucket.iter().enumerate() {
        if cur == COMPACT_EMPTY {
            bucket[j] = slot;
            return;
        }
        let cur_rank = cur & COMPACT_MASK;
        if cur_rank > worst_rank {
            worst_rank = cur_rank;
            worst_idx = j;
        }
    }
    if rank < worst_rank {
        bucket[worst_idx] = slot;
    }
}

/// Choose power-of-two partition count yielding L2-resident table slices and
/// balanced dynamic work-stealing across non-power-of-two CPU quotas.
#[inline]
fn merge_partition_count(threads: usize, cap: usize) -> usize {
    threads
        .next_power_of_two()
        .saturating_mul(2)
        .min(cap / 64)
        .clamp(1, 32)
}

/// Sentinel key for an unoccupied slot in [`WideMergeTable::slots`].
///
/// Interned BPE symbol ids are strictly `< RAW_CHAR_BIT` (`1 << 31`), and even
/// raw SentencePiece scalar ids (`RAW_CHAR_BIT | c`) stay below `u32::MAX`, so
/// `(u32::MAX, u32::MAX)` is never a valid pair key.
const EMPTY_KEY: u64 = u64::MAX;

#[derive(Clone, Copy)]
struct MergeSlot {
    key: u64,
    rank: u32,
    merged: u32,
}

const EMPTY_SLOT: MergeSlot = MergeSlot {
    key: EMPTY_KEY,
    rank: u32::MAX,
    merged: 0,
};

/// Compact 8-byte merge slot encoding for byte-level BPE tokenizers with fewer
/// than `2^21 - 1` symbols and merges:
/// - bit `63`: `COMPACT_ALIAS_BIT` (`0` => `merged = 256 + rank`; `1` => lookup `aliases[rank]`)
/// - bits `42..63`: `left` (21 bits)
/// - bits `21..42`: `right` (21 bits)
/// - bits `0..21`: `rank` (21 bits)
const COMPACT_BITS: u32 = 21;
const COMPACT_MASK: u64 = (1u64 << COMPACT_BITS) - 1;
pub(super) const COMPACT_MAX_SYM: usize = COMPACT_MASK as usize;
pub(super) const COMPACT_KEY_MASK: u64 = ((1u64 << (COMPACT_BITS * 2)) - 1) << COMPACT_BITS;
const COMPACT_ALIAS_BIT: u64 = 1u64 << 63;
pub(super) const COMPACT_EMPTY: u64 = u64::MAX;

/// 8-way cache-line-aligned L1/L2 filter for the lowest-rank (highest-frequency)
/// non-ASCII-byte merge rules (`512 * 64 B = 32 KiB`, `4,096` entries).
const HOT_MERGE_BUCKETS: usize = 512;
pub(super) const HOT_MERGE_MASK: usize = HOT_MERGE_BUCKETS - 1;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(super) struct HotMergeBucket(pub(super) [u64; 8]);

const _: () = assert!(std::mem::size_of::<HotMergeBucket>() == 64);

impl HotMergeBucket {
    const EMPTY: Self = Self([COMPACT_EMPTY; 8]);
}

pub(super) const LOW_ASCII_EMPTY: u32 = u32::MAX;
pub(super) const LOW_ASCII_ALIAS_BIT: u32 = 1u32 << 31;

#[inline(always)]
pub(super) fn compact_key_hi(left: u32, right: u32) -> u64 {
    ((u64::from(left) << COMPACT_BITS) | u64::from(right)) << COMPACT_BITS
}

#[inline(always)]
fn pack_compact(left: u32, right: u32, rank: u32, is_alias: bool) -> u64 {
    compact_key_hi(left, right) | u64::from(rank) | if is_alias { COMPACT_ALIAS_BIT } else { 0 }
}

/// Mix both 21-bit operands of a shifted `compact_key_hi` word cleanly.
#[inline(always)]
pub(super) fn hash_compact_pair(key_hi: u64) -> usize {
    let x = key_hi ^ (key_hi >> COMPACT_BITS);
    let mut h = x.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= h >> 32;
    h as usize
}

/// Mix both 32-bit operands of a packed `(left << 32) | right` merge key into
/// the low bucket bits so rules sharing a common right operand spread cleanly.
#[inline(always)]
pub(super) fn hash_merge_pair(key: u64) -> u64 {
    let mut h = (key ^ (key >> 32)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= h >> 32;
    h
}

/// Packed `(pair_key, rank, merged_sym)` merge rule awaiting table scatter.
type MergeRuleEntry = (u64, u32, u32);
type PartitionBuckets = Vec<Vec<MergeRuleEntry>>;
type PartitionScatter = (usize, Vec<MergeRuleEntry>);
type CompactPartitionBuckets = Vec<Vec<u64>>;
type CompactPartitionScatter = (usize, Vec<u64>, Vec<u64>);

/// Rank threshold for fused L2-hot `hot_merges` candidate collection during
/// `build_compact_from_partitions`. Across 512 buckets (8 ways = 4,096 slots),
/// collecting all non-ASCII rules with `rank < 24_576` averages ~46 candidates
/// per bucket (probability of any bucket having `< 8` is `< 10^-11`), so we can
/// prove 100% exactness and skip rescanning the 4 MiB `slots` table.
const HOT_MERGE_RANK_CUTOFF: u64 = 24_576;

pub(super) struct CompactMergeTable {
    pub(super) slots: Vec<u64>,
    pub(super) mask: usize,
    pub(super) hot_merges: Vec<HotMergeBucket>,
    /// Dense `128 * 128` (`64 KiB`) lookup for ASCII byte pairs `(left | right) < 128`.
    pub(super) low_ascii: Vec<u32>,
    /// Rare duplicate-producer / non-canonical merge outputs keyed by `rank`.
    aliases: HashMap<u32, u32>,
}

impl CompactMergeTable {
    #[cold]
    #[inline(never)]
    pub(super) fn alias_merged(&self, rank: u32) -> u32 {
        *self
            .aliases
            .get(&rank)
            .expect("compact alias bit set only for recorded rank")
    }

    #[inline(always)]
    pub(super) fn decode_slot(&self, slot: u64) -> (u32, u32) {
        let rank = (slot & COMPACT_MASK) as u32;
        let merged = if (slot & COMPACT_ALIAS_BIT) == 0 {
            256 + rank
        } else {
            self.alias_merged(rank)
        };
        (rank, merged)
    }

    #[inline(always)]
    fn rule(&self, left: u32, right: u32) -> (u32, u32) {
        if (left | right) < 128 {
            let entry = self.low_ascii[((left << 7) | right) as usize];
            if entry == LOW_ASCII_EMPTY {
                return (u32::MAX, 0);
            }
            let rank = entry & !LOW_ASCII_ALIAS_BIT;
            let merged = if (entry & LOW_ASCII_ALIAS_BIT) == 0 {
                256 + rank
            } else {
                self.alias_merged(rank)
            };
            return (rank, merged);
        }
        if (left | right) >= COMPACT_MAX_SYM as u32 {
            return (u32::MAX, 0);
        }
        let key_hi = compact_key_hi(left, right);
        let h = hash_compact_pair(key_hi);
        let bucket = &self.hot_merges[h & HOT_MERGE_MASK].0;
        for &hs in bucket {
            if (hs & COMPACT_KEY_MASK) == key_hi {
                return self.decode_slot(hs);
            }
        }
        let mut idx = h & self.mask;
        loop {
            let slot = self.slots[idx];
            if (slot & COMPACT_KEY_MASK) == key_hi {
                return self.decode_slot(slot);
            }
            if slot == COMPACT_EMPTY {
                return (u32::MAX, 0);
            }
            idx = (idx + 1) & self.mask;
        }
    }

    /// Direct rank probe at pre-hashed home bucket `idx`, bypassing `hot_merges`
    /// and alias decoding (used by `certify_byte_level_tree` where ~99.9% of
    /// seam checks miss).
    #[inline(always)]
    fn rule_rank_at(&self, key_hi: u64, mut idx: usize) -> u32 {
        loop {
            let slot = self.slots[idx];
            if (slot & COMPACT_KEY_MASK) == key_hi {
                return (slot & COMPACT_MASK) as u32;
            }
            if slot == COMPACT_EMPTY {
                return u32::MAX;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

struct WideMergeTable {
    slots: Vec<MergeSlot>,
    mask: usize,
    low: Vec<(u32, u32)>,
}

impl WideMergeTable {
    #[inline(always)]
    fn rule(&self, left: u32, right: u32) -> (u32, u32) {
        if (left | right) < 256 {
            if let Some(&rule) = self.low.get(((left << 8) | right) as usize) {
                return rule;
            }
        }
        if self.slots.is_empty() {
            return (u32::MAX, 0);
        }
        let key = (u64::from(left) << 32) | u64::from(right);
        let mut idx = (hash_merge_pair(key) as usize) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.key == key {
                return (slot.rank, slot.merged);
            }
            if slot.key == EMPTY_KEY {
                return (u32::MAX, 0);
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

enum MergeStorage {
    Compact(CompactMergeTable),
    Wide(WideMergeTable),
}

/// Byte-level BPE pair-merge rules with compact 8-byte storage (`Compact`)
/// for standard byte-level tokenizers and a general 16-byte fallback (`Wide`)
/// for SentencePiece, tiny tables, or >2M-symbol vocabularies.
pub(super) struct MergeRules {
    storage: MergeStorage,
    len: usize,
}

impl MergeRules {
    /// Required power-of-two slot capacity for `rule_count` merge entries.
    #[inline]
    pub(super) fn table_capacity(rule_count: usize) -> usize {
        if rule_count == 0 {
            0
        } else {
            rule_count.saturating_mul(2).next_power_of_two().max(64)
        }
    }

    fn build_compact_from_partitions(
        cap: usize,
        partitions: usize,
        worker_buckets: &[CompactPartitionBuckets],
        low_ascii_rules: &[Vec<(u32, u32, u32, bool)>],
        aliases: HashMap<u32, u32>,
        threads: usize,
    ) -> Self {
        debug_assert!(cap.is_power_of_two());
        debug_assert!(partitions.is_power_of_two() && partitions <= cap);
        let mask = cap - 1;
        let part_len = cap / partitions;

        let mut total_len = 0usize;
        let mut all_overflow: Vec<u64> = Vec::new();
        let mut hot_candidates: Vec<Vec<u64>> = Vec::new();
        let mut slots: Vec<u64> = if threads > 1 && partitions > 1 && cap >= 8192 {
            let mut slots: Vec<u64> = Vec::with_capacity(cap);
            let slots_ptr = SyncMutPtr::new(slots.as_mut_ptr());
            let results: Vec<CompactPartitionScatter> = run_parallel(partitions, threads, |p| {
                let base = p * part_len;
                // SAFETY: Partitions `0..partitions` cover strictly disjoint
                // slices `[p * part_len .. (p + 1) * part_len]` inside `slots`'s
                // `cap` capacity. `COMPACT_EMPTY == u64::MAX == 0xFFFF_FFFF_FFFF_FFFF`,
                // so `write_bytes(0xFF)` initializes every slot in L2-hot memory
                // before creating `&mut [u64]`.
                let part: &mut [u64] = unsafe {
                    let dst = slots_ptr.as_ptr().add(base);
                    ptr::write_bytes(dst, 0xFF, part_len);
                    std::slice::from_raw_parts_mut(dst, part_len)
                };
                let mut inserted = 0usize;
                let mut overflow = Vec::new();
                for wb in worker_buckets {
                    for &entry in &wb[p] {
                        let key_hi = entry & COMPACT_KEY_MASK;
                        let rank = entry & COMPACT_MASK;
                        let home = hash_compact_pair(key_hi) & mask;
                        let mut rel = home - base;
                        let mut placed = false;
                        while rel < part_len {
                            let slot = part[rel];
                            if slot == COMPACT_EMPTY {
                                part[rel] = entry;
                                inserted += 1;
                                placed = true;
                                break;
                            }
                            if (slot & COMPACT_KEY_MASK) == key_hi {
                                if rank >= (slot & COMPACT_MASK) {
                                    part[rel] = entry;
                                }
                                placed = true;
                                break;
                            }
                            rel += 1;
                        }
                        if !placed {
                            overflow.push(entry);
                        }
                    }
                }
                // While `part` is still L2-hot, harvest low-rank non-ASCII
                // slots so `hot_merges` avoids a second full-table barrier.
                let mut local_hot =
                    Vec::with_capacity((HOT_MERGE_RANK_CUTOFF as usize) / partitions + 64);
                for &slot in part.iter() {
                    if slot == COMPACT_EMPTY || (slot & COMPACT_MASK) >= HOT_MERGE_RANK_CUTOFF {
                        continue;
                    }
                    let key_hi = slot & COMPACT_KEY_MASK;
                    let left = (key_hi >> (COMPACT_BITS * 2)) as u32;
                    let right = ((key_hi >> COMPACT_BITS) & COMPACT_MASK) as u32;
                    if (left | right) >= 128 {
                        local_hot.push(slot);
                    }
                }
                (inserted, overflow, local_hot)
            });
            // SAFETY: Every partition `0..partitions` initialized its disjoint
            // `part_len` slice without panic, covering all `0..cap`.
            unsafe {
                slots.set_len(cap);
            }
            hot_candidates.reserve(results.len());
            for (ins, mut ov, lh) in results {
                total_len += ins;
                all_overflow.append(&mut ov);
                if !lh.is_empty() {
                    hot_candidates.push(lh);
                }
            }
            slots
        } else {
            let mut slots = vec![COMPACT_EMPTY; cap];
            for (p, part) in slots.chunks_mut(part_len).enumerate() {
                let base = p * part_len;
                for wb in worker_buckets {
                    for &entry in &wb[p] {
                        let key_hi = entry & COMPACT_KEY_MASK;
                        let rank = entry & COMPACT_MASK;
                        let home = hash_compact_pair(key_hi) & mask;
                        let mut rel = home - base;
                        let mut placed = false;
                        while rel < part_len {
                            let slot = part[rel];
                            if slot == COMPACT_EMPTY {
                                part[rel] = entry;
                                total_len += 1;
                                placed = true;
                                break;
                            }
                            if (slot & COMPACT_KEY_MASK) == key_hi {
                                if rank >= (slot & COMPACT_MASK) {
                                    part[rel] = entry;
                                }
                                placed = true;
                                break;
                            }
                            rel += 1;
                        }
                        if !placed {
                            all_overflow.push(entry);
                        }
                    }
                }
            }
            slots
        };

        if all_overflow.len() > 1 {
            all_overflow.sort_unstable_by_key(|&entry| entry & COMPACT_MASK);
        }
        let mut overflow_overwrote = false;
        let mut overflow_hot: Vec<u64> = Vec::new();
        for entry in all_overflow {
            let key_hi = entry & COMPACT_KEY_MASK;
            let rank = entry & COMPACT_MASK;
            let mut idx = hash_compact_pair(key_hi) & mask;
            loop {
                let slot = slots[idx];
                if slot == COMPACT_EMPTY {
                    slots[idx] = entry;
                    total_len += 1;
                    if rank < HOT_MERGE_RANK_CUTOFF {
                        let left = (key_hi >> (COMPACT_BITS * 2)) as u32;
                        let right = ((key_hi >> COMPACT_BITS) & COMPACT_MASK) as u32;
                        if (left | right) >= 128 {
                            overflow_hot.push(entry);
                        }
                    }
                    break;
                }
                if (slot & COMPACT_KEY_MASK) == key_hi {
                    if rank >= (slot & COMPACT_MASK) {
                        slots[idx] = entry;
                        overflow_overwrote = true;
                    }
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        if !overflow_hot.is_empty() {
            hot_candidates.push(overflow_hot);
        }

        let mut low_ascii = vec![LOW_ASCII_EMPTY; 128 * 128];
        for batch in low_ascii_rules {
            for &(left, right, rank, is_alias) in batch {
                let cell = &mut low_ascii[((left << 7) | right) as usize];
                let packed = rank | if is_alias { LOW_ASCII_ALIAS_BIT } else { 0 };
                if *cell == LOW_ASCII_EMPTY || rank >= (*cell & !LOW_ASCII_ALIAS_BIT) {
                    *cell = packed;
                }
            }
        }

        // Populate 8-way cache-line-aligned L1/L2 filter with the lowest-rank
        // (highest-frequency) finalized merge rules for non-ASCII-byte pairs.
        // Fast path: assemble directly from L2-hot `< HOT_MERGE_RANK_CUTOFF`
        // candidates; if every bucket reaches 8 entries and no overflow entry
        // overwrote an existing slot, no omitted `rank >= CUTOFF` entry can
        // displace any entry in any bucket (100% bit-exact).
        let mut hot_merges = vec![HotMergeBucket::EMPTY; HOT_MERGE_BUCKETS];
        let mut fast_hot_exact = false;
        if !overflow_overwrote && !hot_candidates.is_empty() {
            for batch in &hot_candidates {
                for &slot in batch {
                    insert_hot_merge_slot(&mut hot_merges, slot);
                }
            }
            if hot_merges.iter().all(|b| b.0[7] != COMPACT_EMPTY) {
                fast_hot_exact = true;
            }
        }
        if !fast_hot_exact {
            hot_merges.fill(HotMergeBucket::EMPTY);
            for &slot in &slots {
                if slot == COMPACT_EMPTY {
                    continue;
                }
                let key_hi = slot & COMPACT_KEY_MASK;
                let left = (key_hi >> (COMPACT_BITS * 2)) as u32;
                let right = ((key_hi >> COMPACT_BITS) & COMPACT_MASK) as u32;
                if (left | right) < 128 {
                    continue;
                }
                insert_hot_merge_slot(&mut hot_merges, slot);
            }
        }
        for bucket in &mut hot_merges {
            bucket.0.sort_unstable_by_key(|&s| {
                if s == COMPACT_EMPTY {
                    u64::MAX
                } else {
                    s & COMPACT_MASK
                }
            });
        }

        Self {
            storage: MergeStorage::Compact(CompactMergeTable {
                slots,
                mask,
                hot_merges,
                low_ascii,
                aliases,
            }),
            len: total_len,
        }
    }

    /// Build wide [`MergeRules`] from pre-partitioned worker buckets.
    pub(super) fn build_from_partitions(
        cap: usize,
        partitions: usize,
        worker_buckets: &[PartitionBuckets],
        low_rules: &[Vec<(u32, u32, u32, u32)>],
        threads: usize,
    ) -> Self {
        if cap == 0 {
            return Self {
                storage: MergeStorage::Wide(WideMergeTable {
                    slots: Vec::new(),
                    mask: 0,
                    low: Vec::new(),
                }),
                len: 0,
            };
        }
        debug_assert!(cap.is_power_of_two());
        debug_assert!(partitions.is_power_of_two() && partitions <= cap);
        let mask = cap - 1;
        let part_len = cap / partitions;
        let mut slots = vec![EMPTY_SLOT; cap];

        let fill_partition = |p: usize, part: &mut [MergeSlot]| -> PartitionScatter {
            let base = p * part_len;
            let mut inserted = 0usize;
            let mut overflow = Vec::new();
            for wb in worker_buckets {
                for &(key, rank, merged) in &wb[p] {
                    if key == EMPTY_KEY {
                        continue;
                    }
                    let home = (hash_merge_pair(key) as usize) & mask;
                    let mut rel = home - base;
                    let mut placed = false;
                    while rel < part_len {
                        let slot = &mut part[rel];
                        if slot.key == EMPTY_KEY {
                            *slot = MergeSlot { key, rank, merged };
                            inserted += 1;
                            placed = true;
                            break;
                        }
                        if slot.key == key {
                            if rank >= slot.rank {
                                slot.rank = rank;
                                slot.merged = merged;
                            }
                            placed = true;
                            break;
                        }
                        rel += 1;
                    }
                    if !placed {
                        overflow.push((key, rank, merged));
                    }
                }
            }
            (inserted, overflow)
        };

        let mut total_len = 0usize;
        let mut all_overflow: Vec<MergeRuleEntry> = Vec::new();
        if threads > 1 && partitions > 1 && cap >= 8192 {
            let slots_ptr = SyncMutPtr::new(slots.as_mut_ptr());
            let results: Vec<PartitionScatter> = run_parallel(partitions, threads, |p| {
                let base = p * part_len;
                // SAFETY: Partitions `0..partitions` address strictly disjoint
                // slices of already-initialized `slots`.
                let part = unsafe {
                    std::slice::from_raw_parts_mut(slots_ptr.as_ptr().add(base), part_len)
                };
                fill_partition(p, part)
            });
            for (ins, mut ov) in results {
                total_len += ins;
                all_overflow.append(&mut ov);
            }
        } else {
            for (p, part) in slots.chunks_mut(part_len).enumerate() {
                let (ins, mut ov) = fill_partition(p, part);
                total_len += ins;
                all_overflow.append(&mut ov);
            }
        }

        if all_overflow.len() > 1 {
            all_overflow.sort_unstable_by_key(|&(_, rank, _)| rank);
        }
        for (key, rank, merged) in all_overflow {
            let mut idx = (hash_merge_pair(key) as usize) & mask;
            loop {
                let slot = &mut slots[idx];
                if slot.key == EMPTY_KEY {
                    *slot = MergeSlot { key, rank, merged };
                    total_len += 1;
                    break;
                }
                if slot.key == key {
                    if rank >= slot.rank {
                        slot.rank = rank;
                        slot.merged = merged;
                    }
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }

        let mut low = Vec::new();
        if total_len >= 4096 {
            low.resize(256 * 256, (u32::MAX, 0));
            for batch in low_rules {
                for &(left, right, rank, merged) in batch {
                    let cell = &mut low[((left << 8) | right) as usize];
                    if cell.0 == u32::MAX || rank >= cell.0 {
                        *cell = (rank, merged);
                    }
                }
            }
        }

        Self {
            storage: MergeStorage::Wide(WideMergeTable { slots, mask, low }),
            len: total_len,
        }
    }

    #[cfg(test)]
    pub(super) fn new(sparse: PairHashMap<u64, (u32, u32)>) -> Self {
        let cap = Self::table_capacity(sparse.len());
        if cap == 0 {
            return Self {
                storage: MergeStorage::Wide(WideMergeTable {
                    slots: Vec::new(),
                    mask: 0,
                    low: Vec::new(),
                }),
                len: 0,
            };
        }
        let mask = cap - 1;
        let mut slots = vec![EMPTY_SLOT; cap];
        let mut len = 0usize;
        let mut low = Vec::new();
        let build_low = sparse.len() >= 4096;
        if build_low {
            low.resize(256 * 256, (u32::MAX, 0));
        }
        for (key, (rank, merged)) in sparse {
            if key == EMPTY_KEY {
                continue;
            }
            if build_low {
                let (left, right) = ((key >> 32) as u32, key as u32);
                if (left | right) < 256 {
                    low[((left << 8) | right) as usize] = (rank, merged);
                }
            }
            let mut idx = (hash_merge_pair(key) as usize) & mask;
            loop {
                let slot = &mut slots[idx];
                if slot.key == EMPTY_KEY {
                    *slot = MergeSlot { key, rank, merged };
                    len += 1;
                    break;
                }
                if slot.key == key {
                    slot.rank = rank;
                    slot.merged = merged;
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        Self {
            storage: MergeStorage::Wide(WideMergeTable { slots, mask, low }),
            len,
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub(super) fn rule(&self, left: u32, right: u32) -> (u32, u32) {
        match &self.storage {
            MergeStorage::Compact(c) => c.rule(left, right),
            MergeStorage::Wide(w) => w.rule(left, right),
        }
    }

    /// Reduce a small stack-resident symbol slice (`len <= 32`) in place,
    /// hoisting the `Compact` vs `Wide` dispatch outside the merge loop.
    #[inline]
    pub(super) fn merge_slice_small(&self, syms: &mut [u32], len: usize) -> usize {
        match &self.storage {
            MergeStorage::Compact(c) => {
                if let Some(new_len) = super::simd::try_merge_small_compact_avx2(c, syms, len) {
                    return new_len;
                }
                merge_small_with(syms, len, |l, r| c.rule(l, r))
            }
            MergeStorage::Wide(w) => merge_small_with(syms, len, |l, r| w.rule(l, r)),
        }
    }

    /// Reduce a `Vec<u32>` of arbitrary length by BPE rank, hoisting the
    /// storage-kind dispatch outside the merge loop.
    #[inline]
    pub(super) fn merge_vec(&self, syms: &mut Vec<u32>) {
        let len = syms.len();
        if len <= 1 {
            return;
        }
        if len <= 32 {
            let new_len = self.merge_slice_small(syms.as_mut_slice(), len);
            syms.truncate(new_len);
            return;
        }
        if len >= (u32::MAX - 1) as usize {
            match &self.storage {
                MergeStorage::Compact(c) => merge_linear_fallback(syms, |l, r| c.rule(l, r)),
                MergeStorage::Wide(w) => merge_linear_fallback(syms, |l, r| w.rule(l, r)),
            }
            return;
        }
        match &self.storage {
            MergeStorage::Compact(c) => {
                if super::simd::try_merge_heap_compact_avx2(c, syms) {
                    return;
                }
                merge_by_rank_heap_with(syms, |l, r| c.rule(l, r))
            }
            MergeStorage::Wide(w) => merge_by_rank_heap_with(syms, |l, r| w.rule(l, r)),
        }
    }

    #[cfg(test)]
    pub(super) fn merge_vec_scalar(&self, syms: &mut Vec<u32>) {
        let len = syms.len();
        if len <= 1 {
            return;
        }
        if len <= 32 {
            let new_len = match &self.storage {
                MergeStorage::Compact(c) => merge_small_with(syms, len, |l, r| c.rule(l, r)),
                MergeStorage::Wide(w) => merge_small_with(syms, len, |l, r| w.rule(l, r)),
            };
            syms.truncate(new_len);
            return;
        }
        match &self.storage {
            MergeStorage::Compact(c) => merge_by_rank_heap_with(syms, |l, r| c.rule(l, r)),
            MergeStorage::Wide(w) => merge_by_rank_heap_with(syms, |l, r| w.rule(l, r)),
        }
    }

    fn is_empty_storage(&self) -> bool {
        match &self.storage {
            MergeStorage::Compact(c) => c.slots.is_empty(),
            MergeStorage::Wide(w) => w.slots.is_empty(),
        }
    }

    fn for_each_rule(&self, mut f: impl FnMut(u32, u32, u32, u32)) {
        match &self.storage {
            MergeStorage::Compact(c) => {
                for &slot in &c.slots {
                    if slot == COMPACT_EMPTY {
                        continue;
                    }
                    let key_hi = slot & COMPACT_KEY_MASK;
                    let left = (key_hi >> (COMPACT_BITS * 2)) as u32;
                    let right = ((key_hi >> COMPACT_BITS) & COMPACT_MASK) as u32;
                    let (rank, merged) = c.decode_slot(slot);
                    f(left, right, rank, merged);
                }
            }
            MergeStorage::Wide(w) => {
                for slot in &w.slots {
                    if slot.key == EMPTY_KEY {
                        continue;
                    }
                    let left = (slot.key >> 32) as u32;
                    let right = slot.key as u32;
                    f(left, right, slot.rank, slot.merged);
                }
            }
        }
    }

    /// Certify byte-level BPE symbols `s` (`0..sym_count`) whose raw byte
    /// sequence is mathematically guaranteed to reduce via `merge_by_rank` to
    /// the single symbol `[s]` without seam interference.
    ///
    /// Returns a bit-exact conservative certificate `Vec<bool>`:
    /// - `true` guarantees `merge_by_rank(raw(s)) == [s]` (zero false positives).
    /// - `false` means the caller must run exact `merge_by_rank` on `raw(s)`
    ///   (zero false negatives).
    pub(super) fn certify_byte_level_tree(
        &self,
        sym_count: usize,
        total_merges: usize,
        threads: usize,
    ) -> Vec<bool> {
        const NO_PRODUCER: u32 = u32::MAX;
        const MULTI_PRODUCER: u32 = u32::MAX - 1;
        const MAX_SPINE: usize = 64;

        #[derive(Clone, Copy)]
        struct TreeNode {
            left: u32,
            right: u32,
            rank: u32,
        }
        // All-0xFF representation enables fast bulk `ptr::write_bytes(0xFF)`.
        const EMPTY_NODE: TreeNode = TreeNode {
            left: u32::MAX,
            right: u32::MAX,
            rank: NO_PRODUCER,
        };

        let mut certified = vec![false; sym_count];
        if sym_count <= 256 || self.is_empty_storage() || total_merges == 0 {
            return certified;
        }
        for flag in &mut certified[..256] {
            *flag = true;
        }

        // Single packed node table puts `(left, right, rank)` in the same cache
        // line, halving L2/L3 misses during spine traversal and replacing three
        // separate allocations with one.
        let mut nodes: Vec<TreeNode>;
        let mut rank_to_sym: Option<Vec<u32>> = None;

        match &self.storage {
            MergeStorage::Compact(c) if threads > 1 && sym_count >= 4096 => {
                nodes = Vec::with_capacity(sym_count);
                let nodes_ptr = SyncMutPtr::new(nodes.as_mut_ptr());
                // SAFETY: `EMPTY_NODE` is three `u32::MAX` words (all `0xFF` bytes),
                // and `nodes` has capacity `sym_count`. Bulk `memset` avoids an
                // extra parallel barrier.
                unsafe {
                    ptr::write_bytes(nodes_ptr.as_ptr(), 0xFF, sym_count);
                    nodes.set_len(sym_count);
                }

                // Every non-alias compact slot has `merged == 256 + rank`, and
                // every occupied rule has a distinct `rank`, so non-alias writes
                // hit strictly disjoint `nodes[256 + rank]` indices in parallel.
                let slots_ref = c.slots.as_slice();
                let scan_chunks = threads.min(8);
                let scan_step = slots_ref.len().div_ceil(scan_chunks);
                let alias_batches: Vec<Vec<(u32, u32, u32, u32)>> =
                    run_parallel(scan_chunks, threads, |t| {
                        let lo = t * scan_step;
                        let hi = (lo + scan_step).min(slots_ref.len());
                        let mut local_aliases = Vec::new();
                        for &slot in &slots_ref[lo..hi] {
                            if slot == COMPACT_EMPTY {
                                continue;
                            }
                            let rank = (slot & COMPACT_MASK) as u32;
                            if rank >= MULTI_PRODUCER {
                                continue;
                            }
                            let key_hi = slot & COMPACT_KEY_MASK;
                            let left = (key_hi >> (COMPACT_BITS * 2)) as u32;
                            let right = ((key_hi >> COMPACT_BITS) & COMPACT_MASK) as u32;
                            if (slot & COMPACT_ALIAS_BIT) == 0 {
                                let s = (256 + rank) as usize;
                                if s < sym_count {
                                    // SAFETY: `rank` is unique across all slots in `c.slots`,
                                    // so `256 + rank` is uniquely owned by this worker.
                                    unsafe {
                                        nodes_ptr.as_ptr().add(s).write(TreeNode {
                                            left,
                                            right,
                                            rank,
                                        });
                                    }
                                }
                            } else {
                                local_aliases.push((left, right, rank, c.alias_merged(rank)));
                            }
                        }
                        local_aliases
                    });

                let has_aliases = alias_batches.iter().any(|b| !b.is_empty());
                if has_aliases {
                    let mut r2s = vec![0u32; total_merges];
                    for (s, node) in nodes.iter().enumerate().take(sym_count).skip(256) {
                        let r = node.rank;
                        if r < MULTI_PRODUCER {
                            if let Some(cell) = r2s.get_mut(r as usize) {
                                *cell = s as u32;
                            }
                        }
                    }
                    for batch in alias_batches {
                        for (left, right, rank, merged) in batch {
                            let s = merged as usize;
                            if s < 256 || s >= sym_count {
                                continue;
                            }
                            if nodes[s].rank == NO_PRODUCER {
                                nodes[s] = TreeNode { left, right, rank };
                                if let Some(cell) = r2s.get_mut(rank as usize) {
                                    *cell = merged;
                                }
                            } else {
                                nodes[s].rank = MULTI_PRODUCER;
                            }
                        }
                    }
                    rank_to_sym = Some(r2s);
                }
            }
            _ => {
                nodes = vec![EMPTY_NODE; sym_count];
                let mut r2s = vec![0u32; total_merges];
                self.for_each_rule(|left, right, rank, merged| {
                    if rank >= MULTI_PRODUCER {
                        return;
                    }
                    let s = merged as usize;
                    if s < 256 || s >= sym_count {
                        return;
                    }
                    if nodes[s].rank == NO_PRODUCER {
                        nodes[s] = TreeNode { left, right, rank };
                        if let Some(cell) = r2s.get_mut(rank as usize) {
                            *cell = merged;
                        }
                    } else {
                        nodes[s].rank = MULTI_PRODUCER;
                    }
                });
                rank_to_sym = Some(r2s);
            }
        }

        let nodes_ref = nodes.as_slice();
        let mut local_ok: Vec<u8> = Vec::with_capacity(sym_count);
        let local_ok_ptr = SyncMutPtr::new(local_ok.as_mut_ptr());

        let check_seam_block = |lo: usize, hi: usize| {
            // SAFETY: Dynamic blocks `[lo..hi]` cover strictly disjoint slices
            // of `local_ok[256..sym_count]`, zero-initialized here in L1/L2
            // before exposing `&mut [u8]`.
            let out = unsafe {
                let dst = local_ok_ptr.as_ptr().add(lo);
                ptr::write_bytes(dst, 0, hi - lo);
                std::slice::from_raw_parts_mut(dst, hi - lo)
            };
            let mut rs = [(0u32, 0u32); MAX_SPINE];
            let mut ls = [(0u32, 0u32); MAX_SPINE];

            match &self.storage {
                MergeStorage::Compact(c) => {
                    // 32-slot software-prefetched ring buffer keeps 16 L3 probes
                    // in flight simultaneously (~150-250 cycles ahead of lookup)
                    // while bypassing `hot_merges` (99.9% of seam probes miss).
                    const RING: usize = 32;
                    const RING_MASK: usize = RING - 1;
                    const PREFETCH_DEPTH: usize = 16;
                    #[derive(Clone, Copy)]
                    struct PendingProbe {
                        rel: u16,
                        key_hi: u64,
                        home: usize,
                        limit: u32,
                    }
                    let mut ring = [PendingProbe {
                        rel: 0,
                        key_hi: 0,
                        home: 0,
                        limit: 0,
                    }; RING];
                    let mut head = 0usize;
                    let mut tail = 0usize;
                    let slots_ptr = c.slots.as_ptr();
                    let mask = c.mask;

                    for (idx, s) in (lo..hi).enumerate() {
                        let node = nodes_ref[s];
                        let rank = node.rank;
                        if rank >= MULTI_PRODUCER {
                            continue;
                        }
                        if node.left < 256 && node.right < 256 {
                            out[idx] = 1;
                            continue;
                        }

                        let mut rs_len = 0usize;
                        let mut cur = node.left;
                        let mut d_rank = rank;
                        let mut valid = true;
                        loop {
                            if rs_len >= MAX_SPINE {
                                valid = false;
                                break;
                            }
                            rs[rs_len] = (cur, d_rank);
                            rs_len += 1;
                            if cur < 256 {
                                break;
                            }
                            let c_idx = cur as usize;
                            if c_idx >= sym_count {
                                valid = false;
                                break;
                            }
                            let cn = nodes_ref[c_idx];
                            if cn.rank >= d_rank || cn.rank >= MULTI_PRODUCER {
                                valid = false;
                                break;
                            }
                            d_rank = cn.rank;
                            cur = cn.right;
                        }
                        if !valid {
                            continue;
                        }

                        let mut ls_len = 0usize;
                        cur = node.right;
                        d_rank = rank;
                        loop {
                            if ls_len >= MAX_SPINE {
                                valid = false;
                                break;
                            }
                            ls[ls_len] = (cur, d_rank);
                            ls_len += 1;
                            if cur < 256 {
                                break;
                            }
                            let c_idx = cur as usize;
                            if c_idx >= sym_count {
                                valid = false;
                                break;
                            }
                            let cn = nodes_ref[c_idx];
                            if cn.rank >= d_rank || cn.rank >= MULTI_PRODUCER {
                                valid = false;
                                break;
                            }
                            d_rank = cn.rank;
                            cur = cn.left;
                        }
                        if !valid {
                            continue;
                        }

                        out[idx] = 1;
                        // Walk spines bottom-up (from `len - 1` down to `0`)
                        // without reversing `rs`/`ls` in memory.
                        let mut i = rs_len - 1;
                        let mut j = ls_len - 1;
                        while !(i == 0 && j == 0) {
                            let (u, du) = rs[i];
                            let (v, dv) = ls[j];
                            let limit = du.min(dv);
                            if (u | v) < 128 {
                                let entry = c.low_ascii[((u << 7) | v) as usize];
                                if entry != LOW_ASCII_EMPTY
                                    && (entry & !LOW_ASCII_ALIAS_BIT) <= limit
                                {
                                    out[idx] = 0;
                                    break;
                                }
                            } else if (u | v) < COMPACT_MAX_SYM as u32 {
                                let key_hi = compact_key_hi(u, v);
                                let home = hash_compact_pair(key_hi) & mask;
                                // SAFETY: `home <= mask < c.slots.len()`.
                                prefetch_read(unsafe { slots_ptr.add(home) });
                                ring[head & RING_MASK] = PendingProbe {
                                    rel: idx as u16,
                                    key_hi,
                                    home,
                                    limit,
                                };
                                head += 1;
                                if head - tail >= PREFETCH_DEPTH {
                                    let p = ring[tail & RING_MASK];
                                    tail += 1;
                                    if out[p.rel as usize] != 0
                                        && c.rule_rank_at(p.key_hi, p.home) <= p.limit
                                    {
                                        out[p.rel as usize] = 0;
                                    }
                                }
                            }
                            if du <= dv {
                                i -= 1;
                            } else {
                                j -= 1;
                            }
                        }
                    }

                    while tail < head {
                        let p = ring[tail & RING_MASK];
                        tail += 1;
                        if out[p.rel as usize] != 0 && c.rule_rank_at(p.key_hi, p.home) <= p.limit {
                            out[p.rel as usize] = 0;
                        }
                    }
                }
                MergeStorage::Wide(w) => {
                    for (idx, s) in (lo..hi).enumerate() {
                        let node = nodes_ref[s];
                        let rank = node.rank;
                        if rank >= MULTI_PRODUCER {
                            continue;
                        }
                        if node.left < 256 && node.right < 256 {
                            out[idx] = 1;
                            continue;
                        }

                        let mut rs_len = 0usize;
                        let mut cur = node.left;
                        let mut d_rank = rank;
                        let mut valid = true;
                        loop {
                            if rs_len >= MAX_SPINE {
                                valid = false;
                                break;
                            }
                            rs[rs_len] = (cur, d_rank);
                            rs_len += 1;
                            if cur < 256 {
                                break;
                            }
                            let c_idx = cur as usize;
                            if c_idx >= sym_count {
                                valid = false;
                                break;
                            }
                            let cn = nodes_ref[c_idx];
                            if cn.rank >= d_rank || cn.rank >= MULTI_PRODUCER {
                                valid = false;
                                break;
                            }
                            d_rank = cn.rank;
                            cur = cn.right;
                        }
                        if !valid {
                            continue;
                        }

                        let mut ls_len = 0usize;
                        cur = node.right;
                        d_rank = rank;
                        loop {
                            if ls_len >= MAX_SPINE {
                                valid = false;
                                break;
                            }
                            ls[ls_len] = (cur, d_rank);
                            ls_len += 1;
                            if cur < 256 {
                                break;
                            }
                            let c_idx = cur as usize;
                            if c_idx >= sym_count {
                                valid = false;
                                break;
                            }
                            let cn = nodes_ref[c_idx];
                            if cn.rank >= d_rank || cn.rank >= MULTI_PRODUCER {
                                valid = false;
                                break;
                            }
                            d_rank = cn.rank;
                            cur = cn.left;
                        }
                        if !valid {
                            continue;
                        }

                        let mut i = rs_len - 1;
                        let mut j = ls_len - 1;
                        let mut seam_ok = true;
                        while !(i == 0 && j == 0) {
                            let (u, du) = rs[i];
                            let (v, dv) = ls[j];
                            let limit = du.min(dv);
                            if w.rule(u, v).0 <= limit {
                                seam_ok = false;
                                break;
                            }
                            if du <= dv {
                                i -= 1;
                            } else {
                                j -= 1;
                            }
                        }
                        out[idx] = u8::from(seam_ok);
                    }
                }
            }
        };

        // Dynamic 1024-symbol blocks balance deep high-rank merge trees evenly
        // across warm worker-pool threads (block size <= u16::MAX for `PendingProbe::rel`).
        const SEAM_BLOCK: usize = 1024;
        let n_non_byte = sym_count - 256;
        let block_count = n_non_byte.div_ceil(SEAM_BLOCK);
        if threads > 1 && n_non_byte >= 4096 {
            run_parallel_unit(block_count, threads, |b| {
                let lo = 256 + b * SEAM_BLOCK;
                let hi = (lo + SEAM_BLOCK).min(sym_count);
                check_seam_block(lo, hi);
            });
        } else {
            for b in 0..block_count {
                let lo = 256 + b * SEAM_BLOCK;
                let hi = (lo + SEAM_BLOCK).min(sym_count);
                check_seam_block(lo, hi);
            }
        }
        // SAFETY: `local_ok[0..256]` is zeroed here and every block in
        // `256..sym_count` was initialized by `check_seam_block` above.
        unsafe {
            ptr::write_bytes(local_ok_ptr.as_ptr(), 0, 256);
            local_ok.set_len(sym_count);
        }

        let mut propagate = |s: usize| {
            if s < 256 || s >= sym_count || local_ok[s] == 0 {
                return;
            }
            let node = nodes[s];
            if node.rank >= MULTI_PRODUCER {
                return;
            }
            let l = node.left as usize;
            let r = node.right as usize;
            if l < sym_count
                && r < sym_count
                && certified[l]
                && certified[r]
                && (l < 256 || nodes[l].rank < node.rank)
                && (r < 256 || nodes[r].rank < node.rank)
            {
                certified[s] = true;
            }
        };

        if let Some(ref r2s) = rank_to_sym {
            for &sym_u32 in r2s {
                propagate(sym_u32 as usize);
            }
        } else {
            let end = 256usize.saturating_add(total_merges).min(sym_count);
            for s in 256..end {
                propagate(s);
            }
        }

        certified
    }
}

#[inline(always)]
pub(super) fn pack_gap((rank, merged): (u32, u32)) -> u64 {
    if rank == u32::MAX {
        u64::MAX
    } else {
        (u64::from(rank) << 32) | u64::from(merged)
    }
}

#[inline(always)]
fn merge_small_with(
    syms: &mut [u32],
    mut len: usize,
    rule: impl Fn(u32, u32) -> (u32, u32),
) -> usize {
    if len <= 1 {
        return len;
    }
    if len == 2 {
        let (rank, merged) = rule(syms[0], syms[1]);
        if rank != u32::MAX {
            syms[0] = merged;
            return 1;
        }
        return 2;
    }
    if len == 3 {
        let (r0, m0) = rule(syms[0], syms[1]);
        let (r1, m1) = rule(syms[1], syms[2]);
        if r0 == u32::MAX && r1 == u32::MAX {
            return 3;
        }
        if r0 <= r1 {
            syms[0] = m0;
            syms[1] = syms[2];
        } else {
            syms[1] = m1;
        }
        let (r2, m2) = rule(syms[0], syms[1]);
        if r2 != u32::MAX {
            syms[0] = m2;
            return 1;
        }
        return 2;
    }
    debug_assert!(len <= 32);
    // Pack `(rank << 32) | merged` into one `u64` per gap (`u64::MAX` = no merge).
    // Every merge rule has a unique `rank`, so `<` on the packed `u64` is exact
    // with leftmost tie-breaking.
    let mut gaps = [u64::MAX; 31];
    let init_gaps = len - 1;
    for i in 0..init_gaps {
        gaps[i] = pack_gap(rule(syms[i], syms[i + 1]));
    }
    while len > 1 {
        let n = len - 1;
        let mut best = 0usize;
        let mut best_gap = gaps[0];
        for (i, &g) in gaps.iter().enumerate().take(n).skip(1) {
            if g < best_gap {
                best_gap = g;
                best = i;
            }
        }
        if best_gap == u64::MAX {
            break;
        }
        let merged = best_gap as u32;
        syms[best] = merged;
        syms.copy_within(best + 2..len, best + 1);
        len -= 1;
        if best > 0 {
            gaps[best - 1] = pack_gap(rule(syms[best - 1], merged));
        }
        if best + 1 < n {
            gaps.copy_within(best + 2..n, best + 1);
            gaps[best] = pack_gap(rule(merged, syms[best + 1]));
        }
    }
    len
}

#[cold]
#[inline(never)]
fn merge_linear_fallback(syms: &mut Vec<u32>, rule: impl Fn(u32, u32) -> (u32, u32)) {
    while syms.len() > 1 {
        let mut best_idx = usize::MAX;
        let mut best_rank = u32::MAX;
        let mut best_merged = 0u32;
        for i in 0..syms.len() - 1 {
            let (rank, merged) = rule(syms[i], syms[i + 1]);
            if rank < best_rank {
                best_rank = rank;
                best_idx = i;
                best_merged = merged;
            }
        }
        if best_idx == usize::MAX {
            break;
        }
        syms[best_idx] = best_merged;
        syms.remove(best_idx + 1);
    }
}

fn merge_by_rank_heap_with(syms: &mut Vec<u32>, rule: impl Fn(u32, u32) -> (u32, u32)) {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    const NONE: u32 = u32::MAX;
    const DEAD: u32 = u32::MAX - 1;

    let n = syms.len();
    let mut prev: Vec<u32> = Vec::with_capacity(n);
    let mut next: Vec<u32> = Vec::with_capacity(n);
    for i in 0..n as u32 {
        prev.push(if i == 0 { NONE } else { i - 1 });
        next.push(if i + 1 == n as u32 { NONE } else { i + 1 });
    }

    let mut heap: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::with_capacity(n);
    for i in 0..n - 1 {
        let (rank, _) = rule(syms[i], syms[i + 1]);
        if rank < u32::MAX {
            heap.push(Reverse((rank, i as u32)));
        }
    }

    while let Some(Reverse((rank, left_u32))) = heap.pop() {
        let left = left_u32 as usize;
        let right_u32 = next[left];
        if right_u32 >= DEAD {
            continue;
        }
        let right = right_u32 as usize;
        let (cur_rank, merged) = rule(syms[left], syms[right]);
        if cur_rank != rank {
            continue;
        }

        syms[left] = merged;
        let after_u32 = next[right];
        next[right] = DEAD;
        next[left] = after_u32;
        if after_u32 != NONE {
            prev[after_u32 as usize] = left_u32;
            let (r, _) = rule(merged, syms[after_u32 as usize]);
            if r < u32::MAX {
                heap.push(Reverse((r, left_u32)));
            }
        }
        let before_u32 = prev[left];
        if before_u32 != NONE {
            let (r, _) = rule(syms[before_u32 as usize], merged);
            if r < u32::MAX {
                heap.push(Reverse((r, before_u32)));
            }
        }
    }

    let mut cur = 0u32;
    let mut out = 0usize;
    while cur != NONE {
        syms[out] = syms[cur as usize];
        out += 1;
        cur = next[cur as usize];
    }
    syms.truncate(out);
}

/// Apply the lowest-ranked adjacent merge, leftmost on ties, until none remains.
#[inline]
pub(super) fn merge_by_rank(syms: &mut Vec<u32>, pair_merges: &MergeRules) {
    pair_merges.merge_vec(syms);
}

#[cfg(test)]
pub(super) fn merge_by_rank_heap(syms: &mut Vec<u32>, pair_merges: &MergeRules) {
    match &pair_merges.storage {
        MergeStorage::Compact(c) => merge_by_rank_heap_with(syms, |l, r| c.rule(l, r)),
        MergeStorage::Wide(w) => merge_by_rank_heap_with(syms, |l, r| w.rule(l, r)),
    }
}

/// Source of parsed merge rules passed to [`build_merge_rules`].
pub(super) enum ParsedMerges<'a> {
    Fast(Vec<MergeChunk<'a>>),
    Serde(MergeList),
}

/// Output of symbol-table construction and merge-rule compilation.
pub(super) struct BuiltMerges {
    pub(super) pair_merges: MergeRules,
    pub(super) byte_sym: [u32; 256],
    pub(super) char_sym: HashMap<char, u32>,
    pub(super) sym_direct: Vec<u32>,
    pub(super) sym_fallback: HashMap<u32, std::result::Result<Vec<u32>, String>>,
    /// `vocab.entries` index -> interned symbol id (for direct-vocab certification).
    pub(super) slot_to_sym: Vec<u32>,
    pub(super) total_merges: usize,
}

/// Fast O(1) resolution for single-character GPT-2 byte-encoder tokens.
#[inline(always)]
fn resolve_byte_level_single(s: &str, byte_dec_fast: &[u16; 324]) -> Option<u32> {
    let b = s.as_bytes();
    match b.len() {
        1 => {
            let dec = byte_dec_fast[b[0] as usize];
            (dec != NO_BYTE_DEC).then_some(u32::from(dec))
        }
        2 if (b[0] & 0xe0) == 0xc0 => {
            let code = (((b[0] & 0x1f) as usize) << 6) | ((b[1] & 0x3f) as usize);
            if code < byte_dec_fast.len() && byte_dec_fast[code] != NO_BYTE_DEC {
                Some(u32::from(byte_dec_fast[code]))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn build_sym_fallback(
    symbol: &str,
    vocab: &ArenaStrMap,
    byte_fallback: bool,
    byte_fallback_ids: &[Option<u32>; 256],
) -> std::result::Result<Vec<u32>, String> {
    if byte_fallback {
        let mut ids = Vec::with_capacity(symbol.len());
        for b in symbol.as_bytes() {
            match byte_fallback_ids[*b as usize] {
                Some(vid) => ids.push(vid),
                None => return Err(format!("tokenizer has no byte token <0x{b:02X}>")),
            }
        }
        Ok(ids)
    } else {
        let mut ids = Vec::with_capacity(symbol.chars().count());
        let mut utf8 = [0u8; 4];
        for c in symbol.chars() {
            let one = c.encode_utf8(&mut utf8);
            match vocab.get(one) {
                Some(vid) => ids.push(vid),
                None => return Err(format!("tokenizer has no id for symbol {one:?}")),
            }
        }
        Ok(ids)
    }
}

/// Resolve all merge rules directly against read-only `vocab` in parallel,
/// falling back to `extra_syms` only for rare non-vocab intermediate merge
/// symbols. Standard byte-level tokenizers (`!sentencepiece`, `>= 4096` merges)
/// renumber unique-producer symbols to `256 + rank` so the merge table packs
/// into 8 bytes per slot with a 64 KiB ASCII pair array and 32 KiB L1 hot filter.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_merge_rules(
    vocab: &ArenaStrMap,
    merges: &ParsedMerges<'_>,
    sentencepiece: bool,
    byte_fallback: bool,
    byte_fallback_ids: &[Option<u32>; 256],
    byte_encoder: &[char],
    byte_dec_fast: &[u16; 324],
    threads: usize,
) -> Result<BuiltMerges> {
    let mut extra_syms = ArenaStrMap::default();
    let mut sym_fallback: HashMap<u32, std::result::Result<Vec<u32>, String>> = HashMap::new();
    let mut byte_sym = [0u32; 256];
    let mut char_sym: HashMap<char, u32> = HashMap::new();

    let base_offset: usize = if sentencepiece { 0 } else { 256 };
    let base_sym_count = base_offset.saturating_add(vocab.entries.len());
    if base_sym_count >= RAW_CHAR_BIT as usize {
        return Err(Error::Container(
            "tokenizer symbol table exceeds u31".into(),
        ));
    }
    let mut slot_to_sym: Vec<u32> = Vec::with_capacity(vocab.entries.len());
    let mut sym_direct: Vec<u32> = Vec::with_capacity(base_sym_count);
    if !sentencepiece {
        sym_direct.resize(256, NO_DIRECT);
    }
    for (slot, &(_, len, vid)) in vocab.entries.iter().enumerate() {
        slot_to_sym.push((base_offset + slot) as u32);
        sym_direct.push(if len == SUPERSEDED_LEN {
            NO_DIRECT
        } else {
            vid
        });
    }

    if sentencepiece {
        for (slot, &(off, len, _)) in vocab.entries.iter().enumerate() {
            if len == SUPERSEDED_LEN {
                continue;
            }
            let tok = vocab.key_at(off, len);
            let mut chars = tok.chars();
            if let (Some(c), None) = (chars.next(), chars.next()) {
                char_sym.insert(c, slot_to_sym[slot]);
            }
        }
    } else {
        let mut buf = [0u8; 4];
        for b in 0..=255usize {
            byte_sym[b] = b as u32;
            let s = byte_encoder[b].encode_utf8(&mut buf);
            if let Some(slot) = vocab.get_slot(s) {
                slot_to_sym[slot] = b as u32;
                sym_direct[b] = vocab.entries[slot].2;
            } else {
                sym_direct[b] = NO_DIRECT;
                extra_syms
                    .insert(s, b as u32)
                    .map_err(|msg| Error::Container(msg.into()))?;
                sym_fallback.insert(
                    b as u32,
                    build_sym_fallback(s, vocab, byte_fallback, byte_fallback_ids),
                );
            }
        }
    }

    let total_merges = match merges {
        ParsedMerges::Fast(chunks) => chunks.iter().map(|c| c.entries.len()).sum(),
        ParsedMerges::Serde(list) => list.entries.len(),
    };
    if total_merges == 0 {
        return Ok(BuiltMerges {
            pair_merges: MergeRules::build_from_partitions(0, 1, &[], &[], 1),
            byte_sym,
            char_sym,
            sym_direct,
            sym_fallback,
            slot_to_sym,
            total_merges: 0,
        });
    }

    let cap = MergeRules::table_capacity(total_merges);
    let mask = cap - 1;
    let partitions = if threads > 1 && cap >= 8192 {
        merge_partition_count(threads, cap)
    } else {
        1
    };
    let shift = (cap / partitions).trailing_zeros();

    let resolve_pair_ro = |left: &str,
                           right: &str,
                           concat: &mut [u8; 128],
                           overflow: &mut Vec<u8>|
     -> Option<(u32, u32, u32)> {
        let lid = if !sentencepiece {
            resolve_byte_level_single(left, byte_dec_fast)
                .or_else(|| vocab.get_slot(left).map(|s| slot_to_sym[s]))
        } else {
            vocab.get_slot(left).map(|s| slot_to_sym[s])
        }?;
        let rid = if !sentencepiece {
            resolve_byte_level_single(right, byte_dec_fast)
                .or_else(|| vocab.get_slot(right).map(|s| slot_to_sym[s]))
        } else {
            vocab.get_slot(right).map(|s| slot_to_sym[s])
        }?;
        let lb = left.as_bytes();
        let rb = right.as_bytes();
        let total = lb.len() + rb.len();
        let merged_bytes: &[u8] = if total <= concat.len() {
            concat[..lb.len()].copy_from_slice(lb);
            concat[lb.len()..total].copy_from_slice(rb);
            &concat[..total]
        } else {
            overflow.clear();
            overflow.extend_from_slice(lb);
            overflow.extend_from_slice(rb);
            overflow.as_slice()
        };
        let mid = vocab.get_slot_bytes(merged_bytes).map(|s| slot_to_sym[s])?;
        Some((lid, rid, mid))
    };

    let want_compact = !sentencepiece
        && (4096..COMPACT_MAX_SYM).contains(&total_merges)
        && sym_direct.len().saturating_add(total_merges) < COMPACT_MAX_SYM;

    if want_compact {
        struct CompactChunkResolved {
            rules: Vec<(u32, u32, u32, u32)>,
            unresolved: Vec<(u32, usize, usize)>,
            first_invalid: Option<(u32, String)>,
        }

        // Track `first_rank[mid_old]` in parallel during rule resolution so we
        // avoid a serial 127k-entry pass afterwards. `AtomicU32` shares exact
        // layout with `u32`, and ~99.99% of `mid_old` symbols are produced once.
        let mut first_rank_atomic: Vec<AtomicU32> = Vec::with_capacity(sym_direct.len());
        // SAFETY: `AtomicU32` has the same size and alignment as `u32`, and
        // `u32::MAX` is all `0xFF` bytes.
        unsafe {
            ptr::write_bytes(first_rank_atomic.as_mut_ptr(), 0xFF, sym_direct.len());
            first_rank_atomic.set_len(sym_direct.len());
        }
        let first_rank_ref = first_rank_atomic.as_slice();

        let chunk_results: Vec<CompactChunkResolved> = match merges {
            ParsedMerges::Fast(chunks) => {
                let mut bases = Vec::with_capacity(chunks.len());
                let mut acc = 0usize;
                for c in chunks {
                    bases.push(acc);
                    acc += c.entries.len();
                }
                let run_fast = |chunk_idx: usize, rank_base: usize, chunk: &MergeChunk<'_>| {
                    let mut rules = Vec::with_capacity(chunk.entries.len());
                    let mut unresolved = Vec::new();
                    let mut first_invalid = None;
                    let mut concat = [0u8; 128];
                    let mut overflow = Vec::new();

                    // 3-stage MLP-prefetched batch resolver (8 merge rules = up
                    // to 24 concurrent `vocab` probes in flight across `buckets`
                    // -> `entries` -> `arena`) with 100% exact byte verification
                    // and scalar fallback on rare collisions. Non-single-byte
                    // keys have `slot_to_sym[slot] == 256 + slot`, avoiding a
                    // separate `slot_to_sym` cache miss.
                    if !vocab.buckets.is_empty() {
                        const BATCH: usize = 8;
                        const MAX_PROBES: usize = BATCH * 3;
                        const TAG_MASK: u64 = 0xffff_ffff_0000_0000;
                        const NO_PROBE: u8 = u8::MAX;

                        let v_buckets = vocab.buckets.as_slice();
                        let v_entries = vocab.entries.as_slice();
                        let v_arena = vocab.arena.as_bytes();
                        let v_mask = vocab.mask;
                        let s2s = slot_to_sym.as_slice();

                        #[derive(Clone, Copy)]
                        struct Probe<'b> {
                            key: &'b [u8],
                            tag: u64,
                            bidx: usize,
                            cand_slot: usize,
                            off: u32,
                            state: u8, // 0=ok_cand, 1=fallback, 2=miss
                        }

                        let mut concat_bufs = [[0u8; 128]; BATCH];
                        let mut concat_lens = [0usize; BATCH];
                        let mut pair_slices: [(&[u8], &[u8]); BATCH] = [(&[], &[]); BATCH];
                        let mut rule_meta: [(u32, usize, u32, u32, u8, u8, u8); BATCH] =
                            [(0, 0, 0, 0, NO_PROBE, NO_PROBE, NO_PROBE); BATCH];

                        let n_entries = chunk.entries.len();
                        let mut pos = 0usize;
                        'batch_loop: while pos < n_entries {
                            let end = (pos + BATCH).min(n_entries);
                            let mut batch_len = 0usize;
                            let mut slow_from = end;
                            for local_idx in pos..end {
                                let rank = (rank_base + local_idx) as u32;
                                match chunk.pair_strs(&chunk.entries[local_idx]) {
                                    Ok((left, right)) => {
                                        let lb = left.as_bytes();
                                        let rb = right.as_bytes();
                                        let total = lb.len() + rb.len();
                                        if lb.is_empty() || rb.is_empty() || total > 128 {
                                            slow_from = local_idx;
                                            break;
                                        }
                                        concat_bufs[batch_len][..lb.len()].copy_from_slice(lb);
                                        concat_bufs[batch_len][lb.len()..total].copy_from_slice(rb);
                                        concat_lens[batch_len] = total;
                                        pair_slices[batch_len] = (lb, rb);
                                        let lid_single =
                                            resolve_byte_level_single(left, byte_dec_fast);
                                        let rid_single =
                                            resolve_byte_level_single(right, byte_dec_fast);
                                        rule_meta[batch_len] = (
                                            rank,
                                            local_idx,
                                            lid_single.unwrap_or(u32::MAX),
                                            rid_single.unwrap_or(u32::MAX),
                                            NO_PROBE,
                                            NO_PROBE,
                                            NO_PROBE,
                                        );
                                        batch_len += 1;
                                    }
                                    Err(bad) => {
                                        if batch_len == 0 {
                                            first_invalid = Some((rank, bad.to_owned()));
                                            break 'batch_loop;
                                        }
                                        slow_from = local_idx;
                                        break;
                                    }
                                }
                            }

                            if batch_len > 0 {
                                // Stage 1: hash all needed keys & prefetch `vocab.buckets`.
                                let mut probes = [Probe {
                                    key: &[],
                                    tag: 0,
                                    bidx: 0,
                                    cand_slot: 0,
                                    off: 0,
                                    state: 2,
                                }; MAX_PROBES];
                                let mut p_len = 0usize;
                                for b in 0..batch_len {
                                    let (lb, rb) = pair_slices[b];
                                    if rule_meta[b].2 == u32::MAX {
                                        let h = avalanche_hash(lb);
                                        let bidx = (h as usize) & v_mask;
                                        // SAFETY: `bidx <= v_mask < v_buckets.len()`.
                                        prefetch_read(unsafe { v_buckets.as_ptr().add(bidx) });
                                        rule_meta[b].4 = p_len as u8;
                                        probes[p_len] = Probe {
                                            key: lb,
                                            tag: h & TAG_MASK,
                                            bidx,
                                            cand_slot: 0,
                                            off: 0,
                                            state: 0,
                                        };
                                        p_len += 1;
                                    }
                                    if rule_meta[b].3 == u32::MAX {
                                        let h = avalanche_hash(rb);
                                        let bidx = (h as usize) & v_mask;
                                        // SAFETY: `bidx <= v_mask < v_buckets.len()`.
                                        prefetch_read(unsafe { v_buckets.as_ptr().add(bidx) });
                                        rule_meta[b].5 = p_len as u8;
                                        probes[p_len] = Probe {
                                            key: rb,
                                            tag: h & TAG_MASK,
                                            bidx,
                                            cand_slot: 0,
                                            off: 0,
                                            state: 0,
                                        };
                                        p_len += 1;
                                    }
                                    let mb = &concat_bufs[b][..concat_lens[b]];
                                    let h = avalanche_hash(mb);
                                    let bidx = (h as usize) & v_mask;
                                    // SAFETY: `bidx <= v_mask < v_buckets.len()`.
                                    prefetch_read(unsafe { v_buckets.as_ptr().add(bidx) });
                                    rule_meta[b].6 = p_len as u8;
                                    probes[p_len] = Probe {
                                        key: mb,
                                        tag: h & TAG_MASK,
                                        bidx,
                                        cand_slot: 0,
                                        off: 0,
                                        state: 0,
                                    };
                                    p_len += 1;
                                }

                                // Stage 2: inspect `vocab.buckets` & prefetch `entries`.
                                for p in &mut probes[..p_len] {
                                    let bucket = v_buckets[p.bidx];
                                    if bucket == 0 {
                                        p.state = 2;
                                    } else if (bucket & TAG_MASK) == p.tag {
                                        let slot = ((bucket & 0xffff_ffff) as usize) - 1;
                                        p.cand_slot = slot;
                                        // SAFETY: `slot < v_entries.len()`.
                                        prefetch_read(unsafe { v_entries.as_ptr().add(slot) });
                                    } else {
                                        p.state = 1;
                                    }
                                }

                                // Stage 3: inspect `vocab.entries` & prefetch `vocab.arena`.
                                for p in &mut probes[..p_len] {
                                    if p.state == 0 {
                                        let (off, elen, _) = v_entries[p.cand_slot];
                                        if elen as usize == p.key.len() {
                                            p.off = off;
                                            if elen > 0 {
                                                // SAFETY: `off < v_arena.len()`.
                                                prefetch_read(unsafe {
                                                    v_arena.as_ptr().add(off as usize)
                                                });
                                            }
                                        } else {
                                            p.state = 1;
                                        }
                                    }
                                }

                                // Stage 4: verify exact key bytes & resolve symbols.
                                // Since every single-char GPT-2 byte token was
                                // already intercepted by `resolve_byte_level_single`
                                // and `left + right` has >= 2 chars, every hit
                                // slot maps directly to `256 + slot`.
                                let mut resolved = [u32::MAX; MAX_PROBES];
                                for (pi, p) in probes[..p_len].iter().enumerate() {
                                    let slot_opt = match p.state {
                                        0 => {
                                            let s = p.off as usize;
                                            if &v_arena[s..s + p.key.len()] == p.key {
                                                Some(p.cand_slot)
                                            } else {
                                                vocab.get_slot_bytes(p.key)
                                            }
                                        }
                                        1 => vocab.get_slot_bytes(p.key),
                                        _ => None,
                                    };
                                    if let Some(sl) = slot_opt {
                                        let id = (256 + sl) as u32;
                                        debug_assert_eq!(s2s[sl], id);
                                        resolved[pi] = id;
                                    }
                                }

                                for &(rank, local_idx, lid0, rid0, lp, rp, mp) in
                                    &rule_meta[..batch_len]
                                {
                                    let lid = if lp == NO_PROBE {
                                        lid0
                                    } else {
                                        resolved[lp as usize]
                                    };
                                    let rid = if rp == NO_PROBE {
                                        rid0
                                    } else {
                                        resolved[rp as usize]
                                    };
                                    let mid = resolved[mp as usize];
                                    if lid != u32::MAX && rid != u32::MAX && mid != u32::MAX {
                                        let fr = &first_rank_ref[mid as usize];
                                        if rank < fr.load(Ordering::Relaxed) {
                                            fr.fetch_min(rank, Ordering::Relaxed);
                                        }
                                        rules.push((rank, lid, rid, mid));
                                    } else {
                                        unresolved.push((rank, chunk_idx, local_idx));
                                    }
                                }
                            }

                            if slow_from < end {
                                let rank = (rank_base + slow_from) as u32;
                                match chunk.pair_strs(&chunk.entries[slow_from]) {
                                    Ok((left, right)) => {
                                        if let Some((lid, rid, mid)) =
                                            resolve_pair_ro(left, right, &mut concat, &mut overflow)
                                        {
                                            let fr = &first_rank_ref[mid as usize];
                                            if rank < fr.load(Ordering::Relaxed) {
                                                fr.fetch_min(rank, Ordering::Relaxed);
                                            }
                                            rules.push((rank, lid, rid, mid));
                                        } else {
                                            unresolved.push((rank, chunk_idx, slow_from));
                                        }
                                        pos = slow_from + 1;
                                    }
                                    Err(bad) => {
                                        first_invalid = Some((rank, bad.to_owned()));
                                        break 'batch_loop;
                                    }
                                }
                            } else {
                                pos = end;
                            }
                        }
                    } else {
                        for (local_idx, entry) in chunk.entries.iter().enumerate() {
                            let rank = (rank_base + local_idx) as u32;
                            let (left, right) = match chunk.pair_strs(entry) {
                                Ok(pair) => pair,
                                Err(bad) => {
                                    first_invalid = Some((rank, bad.to_owned()));
                                    break;
                                }
                            };
                            if let Some((lid, rid, mid)) =
                                resolve_pair_ro(left, right, &mut concat, &mut overflow)
                            {
                                let fr = &first_rank_ref[mid as usize];
                                if rank < fr.load(Ordering::Relaxed) {
                                    fr.fetch_min(rank, Ordering::Relaxed);
                                }
                                rules.push((rank, lid, rid, mid));
                            } else {
                                unresolved.push((rank, chunk_idx, local_idx));
                            }
                        }
                    }
                    CompactChunkResolved {
                        rules,
                        unresolved,
                        first_invalid,
                    }
                };
                if threads > 1 && chunks.len() > 1 {
                    run_parallel(chunks.len(), threads, |idx| {
                        run_fast(idx, bases[idx], &chunks[idx])
                    })
                } else {
                    chunks
                        .iter()
                        .enumerate()
                        .map(|(idx, c)| run_fast(idx, bases[idx], c))
                        .collect()
                }
            }
            ParsedMerges::Serde(list) => {
                let entries = list.entries.as_slice();
                let arena = list.arena.as_str();
                let chunk_count = if threads > 1 { threads } else { 1 };
                let step = entries.len().div_ceil(chunk_count);
                let mut slices = Vec::with_capacity(chunk_count);
                let mut lo = 0;
                while lo < entries.len() {
                    let hi = (lo + step).min(entries.len());
                    slices.push((lo, &entries[lo..hi]));
                    lo = hi;
                }
                let run_serde = |rank_base: usize, slice: &[MergeEntry]| {
                    let mut rules = Vec::with_capacity(slice.len());
                    let mut unresolved = Vec::new();
                    let mut first_invalid = None;
                    let mut concat = [0u8; 128];
                    let mut overflow = Vec::new();
                    for (local_idx, m) in slice.iter().enumerate() {
                        let rank = (rank_base + local_idx) as u32;
                        let (left, right) = match m {
                            MergeEntry::Pair {
                                left_off,
                                left_len,
                                right_off,
                                right_len,
                            } => (
                                &arena[*left_off as usize..*left_off as usize + *left_len as usize],
                                &arena[*right_off as usize
                                    ..*right_off as usize + *right_len as usize],
                            ),
                            MergeEntry::Invalid(bad) => {
                                first_invalid = Some((rank, bad.clone()));
                                break;
                            }
                        };
                        if let Some((lid, rid, mid)) =
                            resolve_pair_ro(left, right, &mut concat, &mut overflow)
                        {
                            let fr = &first_rank_ref[mid as usize];
                            if rank < fr.load(Ordering::Relaxed) {
                                fr.fetch_min(rank, Ordering::Relaxed);
                            }
                            rules.push((rank, lid, rid, mid));
                        } else {
                            unresolved.push((rank, 0, rank_base + local_idx));
                        }
                    }
                    CompactChunkResolved {
                        rules,
                        unresolved,
                        first_invalid,
                    }
                };
                if slices.len() > 1 {
                    let slices_ref = slices.as_slice();
                    run_parallel(slices_ref.len(), threads, |i| {
                        run_serde(slices_ref[i].0, slices_ref[i].1)
                    })
                } else {
                    vec![run_serde(slices[0].0, slices[0].1)]
                }
            }
        };

        if let Some((rank, bad)) = chunk_results
            .iter()
            .filter_map(|r| r.first_invalid.as_ref())
            .min_by_key(|(rank, _)| *rank)
        {
            return Err(Error::Container(format!(
                "merge {rank} is not a pair: {bad:?}"
            )));
        }

        let mut rule_chunks: Vec<Vec<(u32, u32, u32, u32)>> =
            Vec::with_capacity(chunk_results.len() + 1);
        let mut unresolved: Vec<(u32, usize, usize)> = Vec::new();
        for mut res in chunk_results {
            if !res.rules.is_empty() {
                rule_chunks.push(res.rules);
            }
            unresolved.append(&mut res.unresolved);
        }

        if !unresolved.is_empty() {
            let mut extra_rules = Vec::with_capacity(unresolved.len());
            let mut merged_buf = String::new();
            let intern_any = |symbol: &str,
                              extra_syms: &mut ArenaStrMap,
                              sym_direct: &mut Vec<u32>,
                              sym_fallback: &mut HashMap<
                u32,
                std::result::Result<Vec<u32>, String>,
            >|
             -> Result<u32> {
                if let Some(slot) = vocab.get_slot(symbol) {
                    return Ok(slot_to_sym[slot]);
                }
                if let Some(id) = extra_syms.get(symbol) {
                    return Ok(id);
                }
                let id = u32::try_from(sym_direct.len())
                    .ok()
                    .filter(|&n| n < RAW_CHAR_BIT)
                    .ok_or_else(|| Error::Container("tokenizer symbol table exceeds u31".into()))?;
                extra_syms
                    .insert(symbol, id)
                    .map_err(|msg| Error::Container(msg.into()))?;
                sym_direct.push(NO_DIRECT);
                sym_fallback.insert(
                    id,
                    build_sym_fallback(symbol, vocab, byte_fallback, byte_fallback_ids),
                );
                Ok(id)
            };

            for (rank, chunk_idx, local_idx) in unresolved {
                let (left, right) = match merges {
                    ParsedMerges::Fast(chunks) => chunks[chunk_idx]
                        .pair_strs(&chunks[chunk_idx].entries[local_idx])
                        .expect("invalid merges rejected above"),
                    ParsedMerges::Serde(list) => match &list.entries[local_idx] {
                        MergeEntry::Pair {
                            left_off,
                            left_len,
                            right_off,
                            right_len,
                        } => (
                            &list.arena
                                [*left_off as usize..*left_off as usize + *left_len as usize],
                            &list.arena
                                [*right_off as usize..*right_off as usize + *right_len as usize],
                        ),
                        MergeEntry::Invalid(_) => unreachable!("invalid merges rejected above"),
                    },
                };
                let lid = intern_any(left, &mut extra_syms, &mut sym_direct, &mut sym_fallback)?;
                let rid = intern_any(right, &mut extra_syms, &mut sym_direct, &mut sym_fallback)?;
                merged_buf.clear();
                merged_buf.push_str(left);
                merged_buf.push_str(right);
                let mid = intern_any(
                    &merged_buf,
                    &mut extra_syms,
                    &mut sym_direct,
                    &mut sym_fallback,
                )?;
                extra_rules.push((rank, lid, rid, mid));
            }
            if !extra_rules.is_empty() {
                if first_rank_atomic.len() < sym_direct.len() {
                    first_rank_atomic.resize_with(sym_direct.len(), || AtomicU32::new(u32::MAX));
                }
                for &(rank, _, _, mid_old) in &extra_rules {
                    let cell = first_rank_atomic[mid_old as usize].get_mut();
                    if rank < *cell {
                        *cell = rank;
                    }
                }
                rule_chunks.push(extra_rules);
            }
        }

        // Assign `new_sym = 256 + first_rank[old_sym]` in place over
        // `first_rank_atomic` so compact slots reconstruct `merged = 256 + rank`
        // with zero extra memory reads and zero separate `old_to_new` allocation.
        let old_sym_count = sym_direct.len();
        if first_rank_atomic.len() < old_sym_count {
            first_rank_atomic.resize_with(old_sym_count, || AtomicU32::new(u32::MAX));
        }
        let mut old_to_new: Vec<u32> = first_rank_atomic
            .into_iter()
            .map(AtomicU32::into_inner)
            .collect();
        for (b, slot) in old_to_new.iter_mut().enumerate().take(256) {
            *slot = b as u32;
        }
        let mut next_extra = 256u32 + total_merges as u32;
        for slot in &mut old_to_new[256..old_sym_count] {
            let fr = *slot;
            if fr != u32::MAX {
                *slot = 256 + fr;
            } else {
                *slot = next_extra;
                next_extra += 1;
            }
        }

        if (next_extra as usize) < COMPACT_MAX_SYM {
            if !sym_fallback.is_empty() {
                sym_fallback = sym_fallback
                    .into_iter()
                    .map(|(k, v)| (old_to_new[k as usize], v))
                    .collect();
            }

            let map_ref = old_to_new.as_slice();
            let bucket_chunk = |rules: &[(u32, u32, u32, u32)]| {
                let est = rules.len() / partitions + 16;
                let mut buckets: CompactPartitionBuckets =
                    (0..partitions).map(|_| Vec::with_capacity(est)).collect();
                let mut low_ascii: Vec<(u32, u32, u32, bool)> = Vec::new();
                let mut chunk_aliases: Vec<(u32, u32)> = Vec::new();
                for &(rank, lid_old, rid_old, mid_old) in rules {
                    let lid = map_ref[lid_old as usize];
                    let rid = map_ref[rid_old as usize];
                    let mid = map_ref[mid_old as usize];
                    let is_alias = mid != 256 + rank;
                    if is_alias {
                        chunk_aliases.push((rank, mid));
                    }
                    let packed = pack_compact(lid, rid, rank, is_alias);
                    let p = (hash_compact_pair(packed & COMPACT_KEY_MASK) & mask) >> shift;
                    buckets[p].push(packed);
                    if (lid | rid) < 128 {
                        low_ascii.push((lid, rid, rank, is_alias));
                    }
                }
                (buckets, low_ascii, chunk_aliases)
            };

            // Fuse `new_sym_direct` scatter + `slot_to_sym` remap directly into
            // the `bucket_chunk` parallel wave (zero extra worker barrier).
            let mut new_sym_direct = vec![NO_DIRECT; next_extra as usize];
            let bucketed: Vec<_> = if threads > 1 && rule_chunks.len() > 1 {
                let rc_ref = rule_chunks.as_slice();
                let n_chunks = rc_ref.len();
                let old_sd_ref = sym_direct.as_slice();
                let sd_step = old_sd_ref.len().div_ceil(n_chunks);
                let s2s_len = slot_to_sym.len();
                let s2s_step = s2s_len.div_ceil(n_chunks);
                let new_sd_ptr = SyncMutPtr::new(new_sym_direct.as_mut_ptr());
                let s2s_ptr = SyncMutPtr::new(slot_to_sym.as_mut_ptr());

                run_parallel(n_chunks, threads, |i| {
                    let sd_lo = i * sd_step;
                    let sd_hi = (sd_lo + sd_step).min(old_sd_ref.len());
                    for old_s in sd_lo..sd_hi {
                        let dst = map_ref[old_s] as usize;
                        // SAFETY: `old_to_new` is strictly injective across
                        // `0..old_sym_count` (each rank is unique and extras
                        // strictly increment), so every `dst < next_extra` is
                        // uniquely written by one `old_s`.
                        unsafe {
                            *new_sd_ptr.as_ptr().add(dst) = old_sd_ref[old_s];
                        }
                    }
                    let s2s_lo = i * s2s_step;
                    let s2s_hi = (s2s_lo + s2s_step).min(s2s_len);
                    if s2s_lo < s2s_hi {
                        // SAFETY: Ranges `[s2s_lo..s2s_hi]` are strictly disjoint
                        // across `i in 0..n_chunks`.
                        let s2s_slice = unsafe {
                            std::slice::from_raw_parts_mut(
                                s2s_ptr.as_ptr().add(s2s_lo),
                                s2s_hi - s2s_lo,
                            )
                        };
                        for sym in s2s_slice {
                            *sym = map_ref[*sym as usize];
                        }
                    }
                    bucket_chunk(&rc_ref[i])
                })
            } else {
                for (old_s, &vid) in sym_direct.iter().enumerate() {
                    new_sym_direct[old_to_new[old_s] as usize] = vid;
                }
                for sym in &mut slot_to_sym {
                    *sym = old_to_new[*sym as usize];
                }
                rule_chunks.iter().map(|c| bucket_chunk(c)).collect()
            };
            sym_direct = new_sym_direct;

            let mut worker_buckets = Vec::with_capacity(bucketed.len());
            let mut low_ascii_rules = Vec::with_capacity(bucketed.len());
            let mut aliases = HashMap::new();
            for (b, la, al) in bucketed {
                worker_buckets.push(b);
                if !la.is_empty() {
                    low_ascii_rules.push(la);
                }
                for (rank, mid) in al {
                    aliases.insert(rank, mid);
                }
            }

            let pair_merges = MergeRules::build_compact_from_partitions(
                cap,
                partitions,
                &worker_buckets,
                &low_ascii_rules,
                aliases,
                threads,
            );
            return Ok(BuiltMerges {
                pair_merges,
                byte_sym,
                char_sym,
                sym_direct,
                sym_fallback,
                slot_to_sym,
                total_merges,
            });
        }

        // Unlikely overflow past 21-bit symbol space after unresolved extras:
        // build wide table directly from already-resolved chunks.
        let mut wide_buckets: Vec<PartitionBuckets> = Vec::with_capacity(rule_chunks.len());
        let mut wide_low: Vec<Vec<(u32, u32, u32, u32)>> = Vec::with_capacity(rule_chunks.len());
        for chunk in rule_chunks {
            let mut buckets: PartitionBuckets = (0..partitions).map(|_| Vec::new()).collect();
            let mut low = Vec::new();
            for (rank, lid, rid, mid) in chunk {
                let key = (u64::from(lid) << 32) | u64::from(rid);
                let p = ((hash_merge_pair(key) as usize) & mask) >> shift;
                buckets[p].push((key, rank, mid));
                if (lid | rid) < 256 {
                    low.push((lid, rid, rank, mid));
                }
            }
            wide_buckets.push(buckets);
            if !low.is_empty() {
                wide_low.push(low);
            }
        }
        let pair_merges =
            MergeRules::build_from_partitions(cap, partitions, &wide_buckets, &wide_low, threads);
        return Ok(BuiltMerges {
            pair_merges,
            byte_sym,
            char_sym,
            sym_direct,
            sym_fallback,
            slot_to_sym,
            total_merges,
        });
    }

    struct ChunkResolved {
        buckets: Vec<Vec<(u64, u32, u32)>>,
        low: Vec<(u32, u32, u32, u32)>,
        unresolved: Vec<(u32, usize, usize)>,
        first_invalid: Option<(u32, String)>,
    }

    let chunk_results: Vec<ChunkResolved> = match merges {
        ParsedMerges::Fast(chunks) => {
            let mut bases = Vec::with_capacity(chunks.len());
            let mut acc = 0usize;
            for c in chunks {
                bases.push(acc);
                acc += c.entries.len();
            }
            let run_fast_chunk = |chunk_idx: usize, rank_base: usize, chunk: &MergeChunk<'_>| {
                let est = chunk.entries.len() / partitions + 16;
                let mut buckets: Vec<Vec<(u64, u32, u32)>> =
                    (0..partitions).map(|_| Vec::with_capacity(est)).collect();
                let mut low = Vec::new();
                let mut unresolved = Vec::new();
                let mut first_invalid = None;
                let mut concat = [0u8; 128];
                let mut overflow = Vec::new();
                for (local_idx, entry) in chunk.entries.iter().enumerate() {
                    let rank = (rank_base + local_idx) as u32;
                    let (left, right) = match chunk.pair_strs(entry) {
                        Ok(pair) => pair,
                        Err(bad) => {
                            first_invalid = Some((rank, bad.to_owned()));
                            break;
                        }
                    };
                    if let Some((lid, rid, mid)) =
                        resolve_pair_ro(left, right, &mut concat, &mut overflow)
                    {
                        let key = (u64::from(lid) << 32) | u64::from(rid);
                        let p = ((hash_merge_pair(key) as usize) & mask) >> shift;
                        buckets[p].push((key, rank, mid));
                        if (lid | rid) < 256 {
                            low.push((lid, rid, rank, mid));
                        }
                    } else {
                        unresolved.push((rank, chunk_idx, local_idx));
                    }
                }
                ChunkResolved {
                    buckets,
                    low,
                    unresolved,
                    first_invalid,
                }
            };
            if threads > 1 && chunks.len() > 1 && total_merges >= 4096 {
                run_parallel(chunks.len(), threads, |idx| {
                    run_fast_chunk(idx, bases[idx], &chunks[idx])
                })
            } else {
                chunks
                    .iter()
                    .enumerate()
                    .map(|(idx, c)| run_fast_chunk(idx, bases[idx], c))
                    .collect()
            }
        }
        ParsedMerges::Serde(list) => {
            let entries = list.entries.as_slice();
            let arena = list.arena.as_str();
            let chunk_count = if threads > 1 && entries.len() >= 4096 {
                threads
            } else {
                1
            };
            let step = entries.len().div_ceil(chunk_count);
            let mut slices = Vec::with_capacity(chunk_count);
            let mut lo = 0;
            while lo < entries.len() {
                let hi = (lo + step).min(entries.len());
                slices.push((lo, &entries[lo..hi]));
                lo = hi;
            }
            let run_serde_chunk = |rank_base: usize, slice: &[MergeEntry]| {
                let est = slice.len() / partitions + 16;
                let mut buckets: Vec<Vec<(u64, u32, u32)>> =
                    (0..partitions).map(|_| Vec::with_capacity(est)).collect();
                let mut low = Vec::new();
                let mut unresolved = Vec::new();
                let mut first_invalid = None;
                let mut concat = [0u8; 128];
                let mut overflow = Vec::new();
                for (local_idx, m) in slice.iter().enumerate() {
                    let rank = (rank_base + local_idx) as u32;
                    let (left, right) = match m {
                        MergeEntry::Pair {
                            left_off,
                            left_len,
                            right_off,
                            right_len,
                        } => (
                            &arena[*left_off as usize..*left_off as usize + *left_len as usize],
                            &arena[*right_off as usize..*right_off as usize + *right_len as usize],
                        ),
                        MergeEntry::Invalid(bad) => {
                            first_invalid = Some((rank, bad.clone()));
                            break;
                        }
                    };
                    if let Some((lid, rid, mid)) =
                        resolve_pair_ro(left, right, &mut concat, &mut overflow)
                    {
                        let key = (u64::from(lid) << 32) | u64::from(rid);
                        let p = ((hash_merge_pair(key) as usize) & mask) >> shift;
                        buckets[p].push((key, rank, mid));
                        if (lid | rid) < 256 {
                            low.push((lid, rid, rank, mid));
                        }
                    } else {
                        unresolved.push((rank, 0, rank_base + local_idx));
                    }
                }
                ChunkResolved {
                    buckets,
                    low,
                    unresolved,
                    first_invalid,
                }
            };
            if slices.len() > 1 {
                let slices_ref = slices.as_slice();
                run_parallel(slices_ref.len(), threads, |i| {
                    run_serde_chunk(slices_ref[i].0, slices_ref[i].1)
                })
            } else {
                vec![run_serde_chunk(slices[0].0, slices[0].1)]
            }
        }
    };

    if let Some((rank, bad)) = chunk_results
        .iter()
        .filter_map(|r| r.first_invalid.as_ref())
        .min_by_key(|(rank, _)| *rank)
    {
        return Err(Error::Container(format!(
            "merge {rank} is not a pair: {bad:?}"
        )));
    }

    let mut worker_buckets: Vec<PartitionBuckets> = Vec::with_capacity(chunk_results.len() + 1);
    let mut low_rules: Vec<Vec<(u32, u32, u32, u32)>> = Vec::with_capacity(chunk_results.len() + 1);
    let mut unresolved: Vec<(u32, usize, usize)> = Vec::new();
    for mut res in chunk_results {
        worker_buckets.push(res.buckets);
        if !res.low.is_empty() {
            low_rules.push(res.low);
        }
        unresolved.append(&mut res.unresolved);
    }

    if !unresolved.is_empty() {
        let mut extra_buckets: Vec<Vec<(u64, u32, u32)>> =
            (0..partitions).map(|_| Vec::new()).collect();
        let mut extra_low: Vec<(u32, u32, u32, u32)> = Vec::new();
        let mut merged_buf = String::new();

        let intern_any =
            |symbol: &str,
             extra_syms: &mut ArenaStrMap,
             sym_direct: &mut Vec<u32>,
             sym_fallback: &mut HashMap<u32, std::result::Result<Vec<u32>, String>>|
             -> Result<u32> {
                if let Some(slot) = vocab.get_slot(symbol) {
                    return Ok(slot_to_sym[slot]);
                }
                if let Some(id) = extra_syms.get(symbol) {
                    return Ok(id);
                }
                let id = u32::try_from(sym_direct.len())
                    .ok()
                    .filter(|&n| n < RAW_CHAR_BIT)
                    .ok_or_else(|| Error::Container("tokenizer symbol table exceeds u31".into()))?;
                extra_syms
                    .insert(symbol, id)
                    .map_err(|msg| Error::Container(msg.into()))?;
                sym_direct.push(NO_DIRECT);
                sym_fallback.insert(
                    id,
                    build_sym_fallback(symbol, vocab, byte_fallback, byte_fallback_ids),
                );
                Ok(id)
            };

        for (rank, chunk_idx, local_idx) in unresolved {
            let (left, right) = match merges {
                ParsedMerges::Fast(chunks) => chunks[chunk_idx]
                    .pair_strs(&chunks[chunk_idx].entries[local_idx])
                    .expect("invalid merges rejected above"),
                ParsedMerges::Serde(list) => match &list.entries[local_idx] {
                    MergeEntry::Pair {
                        left_off,
                        left_len,
                        right_off,
                        right_len,
                    } => (
                        &list.arena[*left_off as usize..*left_off as usize + *left_len as usize],
                        &list.arena[*right_off as usize..*right_off as usize + *right_len as usize],
                    ),
                    MergeEntry::Invalid(_) => unreachable!("invalid merges rejected above"),
                },
            };
            let lid = intern_any(left, &mut extra_syms, &mut sym_direct, &mut sym_fallback)?;
            let rid = intern_any(right, &mut extra_syms, &mut sym_direct, &mut sym_fallback)?;
            if sentencepiece {
                let mut lc = left.chars();
                if let (Some(c), None) = (lc.next(), lc.next()) {
                    char_sym.insert(c, lid);
                }
                let mut rc = right.chars();
                if let (Some(c), None) = (rc.next(), rc.next()) {
                    char_sym.insert(c, rid);
                }
            }
            merged_buf.clear();
            merged_buf.push_str(left);
            merged_buf.push_str(right);
            let mid = intern_any(
                &merged_buf,
                &mut extra_syms,
                &mut sym_direct,
                &mut sym_fallback,
            )?;
            let key = (u64::from(lid) << 32) | u64::from(rid);
            let p = ((hash_merge_pair(key) as usize) & mask) >> shift;
            extra_buckets[p].push((key, rank, mid));
            if (lid | rid) < 256 {
                extra_low.push((lid, rid, rank, mid));
            }
        }
        worker_buckets.push(extra_buckets);
        if !extra_low.is_empty() {
            low_rules.push(extra_low);
        }
    }

    let pair_merges =
        MergeRules::build_from_partitions(cap, partitions, &worker_buckets, &low_rules, threads);

    Ok(BuiltMerges {
        pair_merges,
        byte_sym,
        char_sym,
        sym_direct,
        sym_fallback,
        slot_to_sym,
        total_merges,
    })
}
