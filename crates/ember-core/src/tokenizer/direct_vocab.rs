//! Index of raw byte sequences already verified to encode to one BPE ID.

use super::avalanche_hash;
use super::worker_pool::{run_parallel, SyncMutPtr};
use std::ptr;

/// ID threshold for fused L2-hot `hot_short` / `hot_mid` candidate collection
/// inside `DirectVocab::from_verified_parts`. Roughly 35% of vocab tokens are
/// `len 3..=5` (`hot_short`, 8 ways) and 25% are `len 6..=8` (`hot_mid`, 5 ways);
/// collecting `id < 49_152` yields ~33 short and ~24 mid candidates per bucket
/// (`P(any bucket unfilled) < 10^-6`), proving 100% exactness without a second
/// full-table scan whenever no overflow entry overwrote an existing slot.
const HOT_DIRECT_ID_CUTOFF: u32 = 49_152;

#[inline]
fn direct_partition_count(threads: usize, cap: usize) -> usize {
    threads
        .next_power_of_two()
        .saturating_mul(2)
        .min(cap / 64)
        .clamp(1, 32)
}

#[inline(always)]
fn insert_hot_short_slot(hot: &mut [HotShortBucket], slot: u64) {
    let key = slot >> DirectVocab::ID_BITS;
    let id = slot & DirectVocab::ID_MASK;
    let bucket = &mut hot[DirectVocab::short_hash(key) & HOT_SHORT_MASK].0;
    let mut worst_idx = 0usize;
    let mut worst_id = 0u64;
    for (j, &cur) in bucket.iter().enumerate() {
        if cur == 0 {
            bucket[j] = slot;
            return;
        }
        let cur_id = cur & DirectVocab::ID_MASK;
        if cur_id > worst_id {
            worst_id = cur_id;
            worst_idx = j;
        }
    }
    if id < worst_id {
        bucket[worst_idx] = slot;
    }
}

#[inline(always)]
fn insert_hot_mid_entry(hot: &mut [MidBucket], key: u64, len_id: u32) {
    let len = (len_id >> DirectVocab::ID_BITS) as usize;
    let id = len_id & DirectVocab::ID_MASK_U32;
    let dst = &mut hot[DirectVocab::mid_hash(key, len) & HOT_MID_MASK];
    let mut worst_idx = 0usize;
    let mut worst_id = 0u32;
    for j in 0..5 {
        let cur = dst.len_ids[j];
        if cur == 0 {
            dst.keys[j] = key;
            dst.len_ids[j] = len_id;
            return;
        }
        let cur_id = cur & DirectVocab::ID_MASK_U32;
        if cur_id > worst_id {
            worst_id = cur_id;
            worst_idx = j;
        }
    }
    if id < worst_id {
        dst.keys[worst_idx] = key;
        dst.len_ids[worst_idx] = len_id;
    }
}

/// One worker's pre-hashed verified direct-vocab entries ready for parallel
/// [`DirectVocab::from_verified_parts`] assembly.
pub(super) struct VerifiedDirectPart {
    /// Inline short-key slots `(short_key << ID_BITS) | id` (lengths `2..=5`).
    pub(super) short_slots: Vec<u64>,
    /// Inline mid-key entries `(key_u64, (len << ID_BITS) | id)` (lengths `6..=8`).
    pub(super) mid_entries: Vec<(u64, u32)>,
    /// Raw bytes for long keys (lengths `9..=MAX_LEN`).
    pub(super) long_arena: Vec<u8>,
    /// `(local_off, len, id, avalanche_hash)` referencing `long_arena`.
    pub(super) long_entries: Vec<(u32, u16, u32, u64)>,
}

impl VerifiedDirectPart {
    pub(super) fn with_capacity(entries_hint: usize) -> Self {
        Self {
            short_slots: Vec::with_capacity(entries_hint / 2),
            mid_entries: Vec::with_capacity(entries_hint / 3),
            long_arena: Vec::with_capacity(entries_hint.saturating_mul(2)),
            long_entries: Vec::with_capacity(entries_hint / 5),
        }
    }

    #[inline]
    pub(super) fn push(&mut self, raw: &[u8], id: u32) {
        let len = raw.len();
        if !(2..=DirectVocab::MAX_LEN).contains(&len) || u64::from(id) > DirectVocab::ID_MASK {
            return;
        }
        if let Some(key) = DirectVocab::short_key(raw) {
            self.short_slots
                .push((key << DirectVocab::ID_BITS) | u64::from(id));
            return;
        }
        if let Some(key) = DirectVocab::mid_key(raw) {
            let len_id = ((len as u32) << DirectVocab::ID_BITS) | id;
            self.mid_entries.push((key, len_id));
            return;
        }
        let off = self.long_arena.len() as u32;
        let h = avalanche_hash(raw);
        self.long_arena.extend_from_slice(raw);
        self.long_entries.push((off, len as u16, id, h));
    }
}

/// 8-way cache-line-aligned L1/L2 filter for the lowest-ID (highest-frequency)
/// `len 3..=5` verified tokens (`512 * 64 B = 32 KiB`, `4,096` entries).
const HOT_SHORT_BUCKETS: usize = 512;
pub(super) const HOT_SHORT_MASK: usize = HOT_SHORT_BUCKETS - 1;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(super) struct HotShortBucket(pub(super) [u64; 8]);

const _: () = assert!(std::mem::size_of::<HotShortBucket>() == 64);

impl HotShortBucket {
    const EMPTY: Self = Self([0; 8]);
}

/// 5-way cache-line-aligned L1/L2 filter for the lowest-ID (highest-frequency)
/// `len 6..=8` verified tokens (`512 * 64 B = 32 KiB`, `2,560` entries).
const HOT_MID_BUCKETS: usize = 512;
pub(super) const HOT_MID_MASK: usize = HOT_MID_BUCKETS - 1;

/// 64-byte cache-line-aligned 5-way bucket storing `len 6..=8` direct tokens
/// completely inline so lookups touch one cache line with zero arena chasing.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(super) struct MidBucket {
    pub(super) keys: [u64; 5],
    /// Packed `((len as u32) << ID_BITS) | id`; `0` means empty.
    pub(super) len_ids: [u32; 5],
    _pad: u32,
}

const _: () = assert!(std::mem::size_of::<MidBucket>() == 64);

impl MidBucket {
    const EMPTY: Self = Self {
        keys: [0; 5],
        len_ids: [0; 5],
        _pad: 0,
    };
}

/// Each slot holds a 20-bit ID plus either a complete short key, or a tag,
/// length and offset into the byte arena. Zero means empty in both formats.
/// Lengths `6..=8` live in 64-byte inline 5-way buckets (`mid_buckets`), and
/// the most frequent `3..=5` and `6..=8` byte tokens are mirrored into 32 KiB
/// set-associative cache-line filters (`hot_short`, `hot_mid`).
#[derive(Default)]
pub(super) struct DirectVocab {
    pub(super) arena: Vec<u8>,
    pub(super) slots: Vec<u64>,
    pub(super) mask: usize,
    pub(super) hot_short: Vec<HotShortBucket>,
    pub(super) hot_mid: Vec<MidBucket>,
    pub(super) mid_buckets: Vec<MidBucket>,
    pub(super) mid_mask: usize,
}

impl DirectVocab {
    pub(super) const ID_BITS: u32 = 20;
    pub(super) const ID_MASK: u64 = (1 << Self::ID_BITS) - 1;
    pub(super) const ID_MASK_U32: u32 = (1 << Self::ID_BITS) - 1;
    pub(super) const OFF_MASK: u64 = (1 << 24) - 1;
    pub(super) const LEN_SHIFT: u32 = Self::ID_BITS + 24;
    const LONG_BIT: u64 = 1 << 63;
    pub(super) const MAX_LEN: usize = (1 << 7) - 1;

    /// Pack a `6..=8` byte token into one little-endian `u64` (zero-padded in
    /// unused high bytes; exact length is carried in `MidBucket::len_ids`).
    #[inline(always)]
    pub(super) fn mid_key(bytes: &[u8]) -> Option<u64> {
        let word = match bytes {
            [a, b, c, d, e, f] => {
                u64::from(u32::from_le_bytes([*a, *b, *c, *d]))
                    | (u64::from(u16::from_le_bytes([*e, *f])) << 32)
            }
            [a, b, c, d, e, f, g] => {
                u64::from(u32::from_le_bytes([*a, *b, *c, *d]))
                    | (u64::from(u16::from_le_bytes([*e, *f])) << 32)
                    | (u64::from(*g) << 48)
            }
            [a, b, c, d, e, f, g, h] => u64::from_le_bytes([*a, *b, *c, *d, *e, *f, *g, *h]),
            _ => return None,
        };
        Some(word)
    }

    #[inline(always)]
    pub(super) fn mid_hash(key: u64, len: usize) -> usize {
        let x = key ^ (key >> 33) ^ (len as u64);
        (x.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as usize
    }

    fn build_mid_buckets(
        parts: &[VerifiedDirectPart],
        threads: usize,
    ) -> (Vec<MidBucket>, usize, Vec<MidBucket>) {
        let mid_total: usize = parts.iter().map(|p| p.mid_entries.len()).sum();
        if mid_total == 0 {
            return (Vec::new(), 0, Vec::new());
        }
        let cap = mid_total
            .saturating_mul(2)
            .div_ceil(5)
            .max(8)
            .next_power_of_two();
        let mask = cap - 1;

        let buckets: Vec<MidBucket> = if threads > 1 && cap >= 1024 && mid_total >= 4096 {
            let partitions = direct_partition_count(threads, cap);
            let part_len = cap / partitions;
            let shift = part_len.trailing_zeros();

            let worker_buckets: Vec<Vec<Vec<(u32, u64, u32)>>> =
                run_parallel(parts.len(), threads, |idx| {
                    let part = &parts[idx];
                    let est = part.mid_entries.len() / partitions + 16;
                    let mut local: Vec<Vec<(u32, u64, u32)>> =
                        (0..partitions).map(|_| Vec::with_capacity(est)).collect();
                    for &(key, len_id) in &part.mid_entries {
                        let len = (len_id >> Self::ID_BITS) as usize;
                        let home = Self::mid_hash(key, len) & mask;
                        local[home >> shift].push((home as u32, key, len_id));
                    }
                    local
                });

            let mut buckets: Vec<MidBucket> = Vec::with_capacity(cap);
            let buckets_ptr = SyncMutPtr::new(buckets.as_mut_ptr());
            let wb_ref = worker_buckets.as_slice();
            let overflows: Vec<Vec<(usize, u32, u64, u32)>> =
                run_parallel(partitions, threads, |p| {
                    let base = p * part_len;
                    // SAFETY: Partitions `0..partitions` cover strictly disjoint
                    // slices of `buckets`'s `cap` allocation, and `MidBucket::EMPTY`
                    // is all-zero bytes.
                    let slice: &mut [MidBucket] = unsafe {
                        let dst = buckets_ptr.as_ptr().add(base);
                        ptr::write_bytes(dst, 0, part_len);
                        std::slice::from_raw_parts_mut(dst, part_len)
                    };
                    let mut overflow = Vec::new();
                    for (w_idx, wb) in wb_ref.iter().enumerate() {
                        for &(home_u32, key, len_id) in &wb[p] {
                            let want_len = len_id & !Self::ID_MASK_U32;
                            let mut rel = home_u32 as usize - base;
                            let mut placed = false;
                            'probe: while rel < part_len {
                                let bucket = &mut slice[rel];
                                for i in 0..5 {
                                    let cur = bucket.len_ids[i];
                                    if cur == 0 {
                                        bucket.keys[i] = key;
                                        bucket.len_ids[i] = len_id;
                                        placed = true;
                                        break 'probe;
                                    }
                                    if bucket.keys[i] == key
                                        && (cur & !Self::ID_MASK_U32) == want_len
                                    {
                                        bucket.len_ids[i] = len_id;
                                        placed = true;
                                        break 'probe;
                                    }
                                }
                                rel += 1;
                            }
                            if !placed {
                                overflow.push((w_idx, home_u32, key, len_id));
                            }
                        }
                    }
                    overflow
                });
            // SAFETY: Every partition `0..partitions` zero-initialized and populated
            // its disjoint `part_len` slice, covering `0..cap`.
            unsafe {
                buckets.set_len(cap);
            }
            let mut all_overflow: Vec<(usize, u32, u64, u32)> =
                overflows.into_iter().flatten().collect();
            if all_overflow.len() > 1 {
                all_overflow.sort_by_key(|&(w_idx, _, _, _)| w_idx);
            }
            for (_, home, key, len_id) in all_overflow {
                let want_len = len_id & !Self::ID_MASK_U32;
                let mut b_idx = home as usize;
                'probe: loop {
                    let bucket = &mut buckets[b_idx];
                    for i in 0..5 {
                        let cur = bucket.len_ids[i];
                        if cur == 0 {
                            bucket.keys[i] = key;
                            bucket.len_ids[i] = len_id;
                            break 'probe;
                        }
                        if bucket.keys[i] == key && (cur & !Self::ID_MASK_U32) == want_len {
                            bucket.len_ids[i] = len_id;
                            break 'probe;
                        }
                    }
                    b_idx = (b_idx + 1) & mask;
                }
            }
            buckets
        } else {
            let mut buckets = vec![MidBucket::EMPTY; cap];
            for part in parts {
                for &(key, len_id) in &part.mid_entries {
                    let len = (len_id >> Self::ID_BITS) as usize;
                    let want_len = len_id & !Self::ID_MASK_U32;
                    let mut b_idx = Self::mid_hash(key, len) & mask;
                    'probe: loop {
                        let bucket = &mut buckets[b_idx];
                        for i in 0..5 {
                            let cur = bucket.len_ids[i];
                            if cur == 0 {
                                bucket.keys[i] = key;
                                bucket.len_ids[i] = len_id;
                                break 'probe;
                            }
                            if bucket.keys[i] == key && (cur & !Self::ID_MASK_U32) == want_len {
                                bucket.len_ids[i] = len_id;
                                break 'probe;
                            }
                        }
                        b_idx = (b_idx + 1) & mask;
                    }
                }
            }
            buckets
        };

        let hot_mid = if cap >= HOT_MID_BUCKETS * 2 {
            let mut hot = if threads > 1 && cap >= 4096 {
                let b_ref = buckets.as_slice();
                let scan_chunks = threads.min(8);
                let step = b_ref.len().div_ceil(scan_chunks);
                let partials: Vec<Vec<MidBucket>> = run_parallel(scan_chunks, threads, |c| {
                    let lo = c * step;
                    let hi = (lo + step).min(b_ref.len());
                    let mut local = vec![MidBucket::EMPTY; HOT_MID_BUCKETS];
                    for bucket in &b_ref[lo..hi] {
                        for i in 0..5 {
                            let len_id = bucket.len_ids[i];
                            if len_id == 0 {
                                break;
                            }
                            insert_hot_mid_entry(&mut local, bucket.keys[i], len_id);
                        }
                    }
                    local
                });
                partials
                    .into_iter()
                    .reduce(|mut acc, part| {
                        for (dst_b, src_b) in acc.iter_mut().zip(part.iter()) {
                            for i in 0..5 {
                                let len_id = src_b.len_ids[i];
                                if len_id == 0 {
                                    break;
                                }
                                let key = src_b.keys[i];
                                let id = len_id & Self::ID_MASK_U32;
                                let mut placed = false;
                                let mut worst_idx = 0usize;
                                let mut worst_id = 0u32;
                                for j in 0..5 {
                                    let cur = dst_b.len_ids[j];
                                    if cur == 0 {
                                        dst_b.keys[j] = key;
                                        dst_b.len_ids[j] = len_id;
                                        placed = true;
                                        break;
                                    }
                                    let cur_id = cur & Self::ID_MASK_U32;
                                    if cur_id > worst_id {
                                        worst_id = cur_id;
                                        worst_idx = j;
                                    }
                                }
                                if !placed && id < worst_id {
                                    dst_b.keys[worst_idx] = key;
                                    dst_b.len_ids[worst_idx] = len_id;
                                }
                            }
                        }
                        acc
                    })
                    .unwrap_or_else(|| vec![MidBucket::EMPTY; HOT_MID_BUCKETS])
            } else {
                let mut hot = vec![MidBucket::EMPTY; HOT_MID_BUCKETS];
                for bucket in &buckets {
                    for i in 0..5 {
                        let len_id = bucket.len_ids[i];
                        if len_id == 0 {
                            break;
                        }
                        insert_hot_mid_entry(&mut hot, bucket.keys[i], len_id);
                    }
                }
                hot
            };
            for bucket in &mut hot {
                let mut pairs =
                    std::array::from_fn::<_, 5, _>(|i| (bucket.keys[i], bucket.len_ids[i]));
                pairs.sort_unstable_by_key(|&(_, li)| {
                    if li == 0 {
                        u32::MAX
                    } else {
                        li & Self::ID_MASK_U32
                    }
                });
                for (i, (k, li)) in pairs.into_iter().enumerate() {
                    bucket.keys[i] = k;
                    bucket.len_ids[i] = li;
                }
            }
            hot
        } else {
            Vec::new()
        };
        (buckets, mask, hot_mid)
    }

    fn build_hot_short(slots: &[u64], threads: usize) -> Vec<HotShortBucket> {
        if slots.len() < 8192 {
            return Vec::new();
        }
        let mut hot = if threads > 1 && slots.len() >= 16_384 {
            let scan_chunks = threads.min(8);
            let step = slots.len().div_ceil(scan_chunks);
            let partials: Vec<Vec<HotShortBucket>> = run_parallel(scan_chunks, threads, |c| {
                let lo = c * step;
                let hi = (lo + step).min(slots.len());
                let mut local = vec![HotShortBucket::EMPTY; HOT_SHORT_BUCKETS];
                for &slot in &slots[lo..hi] {
                    if slot == 0 || (slot & Self::LONG_BIT) != 0 {
                        continue;
                    }
                    let key = slot >> Self::ID_BITS;
                    if (key >> 40) < 3 {
                        continue;
                    }
                    insert_hot_short_slot(&mut local, slot);
                }
                local
            });
            partials
                .into_iter()
                .reduce(|mut acc, part| {
                    for (dst_b, src_b) in acc.iter_mut().zip(part.iter()) {
                        for &slot in &src_b.0 {
                            if slot == 0 {
                                break;
                            }
                            let id = slot & Self::ID_MASK;
                            let mut placed = false;
                            let mut worst_idx = 0usize;
                            let mut worst_id = 0u64;
                            for (j, &cur) in dst_b.0.iter().enumerate() {
                                if cur == 0 {
                                    dst_b.0[j] = slot;
                                    placed = true;
                                    break;
                                }
                                let cur_id = cur & Self::ID_MASK;
                                if cur_id > worst_id {
                                    worst_id = cur_id;
                                    worst_idx = j;
                                }
                            }
                            if !placed && id < worst_id {
                                dst_b.0[worst_idx] = slot;
                            }
                        }
                    }
                    acc
                })
                .unwrap_or_else(|| vec![HotShortBucket::EMPTY; HOT_SHORT_BUCKETS])
        } else {
            let mut hot = vec![HotShortBucket::EMPTY; HOT_SHORT_BUCKETS];
            for &slot in slots {
                if slot == 0 || (slot & Self::LONG_BIT) != 0 {
                    continue;
                }
                let key = slot >> Self::ID_BITS;
                if (key >> 40) < 3 {
                    continue;
                }
                insert_hot_short_slot(&mut hot, slot);
            }
            hot
        };
        for bucket in &mut hot {
            bucket
                .0
                .sort_unstable_by_key(|&s| if s == 0 { u64::MAX } else { s & Self::ID_MASK });
        }
        hot
    }

    /// At most five bytes plus their length fit alongside the ID. Include the
    /// length even for zero-padded words; leave bit 63 clear for inline keys.
    #[inline]
    pub(super) fn short_key(bytes: &[u8]) -> Option<u64> {
        let word = match bytes {
            [a, b] => u64::from(u16::from_le_bytes([*a, *b])),
            [a, b, c] => u64::from(u32::from_le_bytes([*a, *b, *c, 0])),
            [a, b, c, d] => u64::from(u32::from_le_bytes([*a, *b, *c, *d])),
            [a, b, c, d, e] => {
                u64::from(u32::from_le_bytes([*a, *b, *c, *d])) | (u64::from(*e) << 32)
            }
            _ => return None,
        };
        Some(word | ((bytes.len() as u64) << 40))
    }

    #[inline(always)]
    pub(super) fn short_hash(key: u64) -> usize {
        let x = key ^ (key >> 33);
        (x.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as usize
    }

    #[inline]
    fn short_bucket_for_mask(key: u64, mask: usize) -> usize {
        Self::short_hash(key) & mask
    }

    #[inline]
    fn short_bucket(&self, key: u64) -> usize {
        Self::short_bucket_for_mask(key, self.mask)
    }

    /// Set bit 63 for an arena key; the remaining high bits carry 12 hash bits
    /// and the exact length. A tag hit always checks the full bytes.
    #[inline]
    pub(super) fn long_tag(hash: u64, len: usize) -> u64 {
        (1 << 19) | ((hash >> 52) << 7) | len as u64
    }

    #[inline]
    fn insert_packed_slot(slots: &mut [u64], mask: usize, arena: &[u8], home: usize, packed: u64) {
        let is_long = (packed & Self::LONG_BIT) != 0;
        let mut idx = home;
        if !is_long {
            let key = packed >> Self::ID_BITS;
            loop {
                let existing = slots[idx];
                if existing == 0 || (existing >> Self::ID_BITS) == key {
                    slots[idx] = packed;
                    return;
                }
                idx = (idx + 1) & mask;
            }
        }
        let tag = packed >> Self::LEN_SHIFT;
        let len = (tag & Self::MAX_LEN as u64) as usize;
        let new_off = ((packed >> Self::ID_BITS) & Self::OFF_MASK) as usize;
        let bytes = &arena[new_off..new_off + len];
        loop {
            let existing = slots[idx];
            if existing == 0 {
                slots[idx] = packed;
                return;
            }
            if (existing >> Self::LEN_SHIFT) == tag {
                let old_off = ((existing >> Self::ID_BITS) & Self::OFF_MASK) as usize;
                if &arena[old_off..old_off + len] == bytes {
                    slots[idx] = (existing & !Self::ID_MASK) | (packed & Self::ID_MASK);
                    return;
                }
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Build a [`DirectVocab`] from pre-hashed worker parts using fused 2-wave
    /// parallel partitioned linear probing (`mid_buckets` + `slots` + L2-hot
    /// `hot_mid`/`hot_short` candidate harvesting in one pair of worker-pool
    /// barriers instead of six).
    pub(super) fn from_verified_parts(parts: Vec<VerifiedDirectPart>, threads: usize) -> Self {
        let total_entries: usize = parts
            .iter()
            .map(|p| p.short_slots.len() + p.long_entries.len())
            .sum();
        if total_entries == 0 {
            let (mid_buckets, mid_mask, hot_mid) = Self::build_mid_buckets(&parts, threads);
            return Self {
                hot_mid,
                mid_buckets,
                mid_mask,
                ..Self::default()
            };
        }
        let total_long_bytes: usize = parts.iter().map(|p| p.long_arena.len()).sum();
        if total_long_bytes as u64 > Self::OFF_MASK {
            // Arena exceeds 24-bit offset space: fall back to exact sequential
            // insert semantics so the overflow cutoff matches byte-for-byte.
            let (mid_buckets, mid_mask, hot_mid) = Self::build_mid_buckets(&parts, threads);
            let mut out = Self::with_capacity(total_entries);
            for part in parts {
                for packed in part.short_slots {
                    let key = packed >> Self::ID_BITS;
                    let home = out.short_bucket(key);
                    Self::insert_packed_slot(&mut out.slots, out.mask, &out.arena, home, packed);
                }
                for (off, len, id, _) in part.long_entries {
                    let s = off as usize;
                    out.insert(&part.long_arena[s..s + len as usize], id);
                }
            }
            out.hot_short = Self::build_hot_short(&out.slots, threads);
            out.hot_mid = hot_mid;
            out.mid_buckets = mid_buckets;
            out.mid_mask = mid_mask;
            return out;
        }

        let cap = total_entries.saturating_mul(2).max(16).next_power_of_two();
        let mask = cap - 1;
        let mut arena = Vec::with_capacity(total_long_bytes);
        let mut bases = Vec::with_capacity(parts.len());
        for part in &parts {
            bases.push(arena.len() as u64);
            arena.extend_from_slice(&part.long_arena);
        }

        if threads <= 1 || total_entries < 4096 {
            let (mid_buckets, mid_mask, hot_mid) = Self::build_mid_buckets(&parts, threads);
            let mut slots = vec![0u64; cap];
            for (part, base) in parts.into_iter().zip(bases) {
                for packed in part.short_slots {
                    let key = packed >> Self::ID_BITS;
                    let home = Self::short_bucket_for_mask(key, mask);
                    Self::insert_packed_slot(&mut slots, mask, &arena, home, packed);
                }
                for (off, len, id, h) in part.long_entries {
                    let home = (h as usize) & mask;
                    let tag = Self::long_tag(h, len as usize);
                    let offset = base + u64::from(off);
                    let packed =
                        (tag << Self::LEN_SHIFT) | (offset << Self::ID_BITS) | u64::from(id);
                    Self::insert_packed_slot(&mut slots, mask, &arena, home, packed);
                }
            }
            let hot_short = Self::build_hot_short(&slots, threads);
            return Self {
                arena,
                slots,
                mask,
                hot_short,
                hot_mid,
                mid_buckets,
                mid_mask,
            };
        }

        let mid_total: usize = parts.iter().map(|p| p.mid_entries.len()).sum();
        let parallel_mid = mid_total >= 4096;
        let mid_cap = if parallel_mid {
            mid_total
                .saturating_mul(2)
                .div_ceil(5)
                .max(8)
                .next_power_of_two()
        } else {
            0
        };
        let mid_mask = mid_cap.saturating_sub(1);
        let mid_partitions = if parallel_mid {
            direct_partition_count(threads, mid_cap)
        } else {
            0
        };
        let mid_part_len = if parallel_mid {
            mid_cap / mid_partitions
        } else {
            0
        };
        let mid_shift = if parallel_mid {
            mid_part_len.trailing_zeros()
        } else {
            0
        };

        let partitions = direct_partition_count(threads, cap);
        let part_len = cap / partitions;
        let shift = part_len.trailing_zeros();

        // Wave 1 (single barrier): bucket BOTH `mid_entries` and `short`/`long`
        // entries per worker part in one pass.
        type WorkerPartBuckets = (Vec<Vec<(u32, u64)>>, Vec<Vec<(u32, u64, u32)>>);
        let parts_ref = parts.as_slice();
        let bases_ref = bases.as_slice();
        let worker_buckets: Vec<WorkerPartBuckets> =
            run_parallel(parts_ref.len(), threads, |idx| {
                let part = &parts_ref[idx];
                let base = bases_ref[idx];
                let est = (part.short_slots.len() + part.long_entries.len()) / partitions + 16;
                let mut local_slots: Vec<Vec<(u32, u64)>> =
                    (0..partitions).map(|_| Vec::with_capacity(est)).collect();
                for &packed in &part.short_slots {
                    let key = packed >> Self::ID_BITS;
                    let home = Self::short_bucket_for_mask(key, mask);
                    local_slots[home >> shift].push((home as u32, packed));
                }
                for &(off, len, id, h) in &part.long_entries {
                    let home = (h as usize) & mask;
                    let tag = Self::long_tag(h, len as usize);
                    let offset = base + u64::from(off);
                    let packed =
                        (tag << Self::LEN_SHIFT) | (offset << Self::ID_BITS) | u64::from(id);
                    local_slots[home >> shift].push((home as u32, packed));
                }
                let local_mid = if parallel_mid {
                    let mid_est = part.mid_entries.len() / mid_partitions + 16;
                    let mut lm: Vec<Vec<(u32, u64, u32)>> = (0..mid_partitions)
                        .map(|_| Vec::with_capacity(mid_est))
                        .collect();
                    for &(key, len_id) in &part.mid_entries {
                        let len = (len_id >> Self::ID_BITS) as usize;
                        let home = Self::mid_hash(key, len) & mid_mask;
                        lm[home >> mid_shift].push((home as u32, key, len_id));
                    }
                    lm
                } else {
                    Vec::new()
                };
                (local_slots, local_mid)
            });

        // Wave 2 (single barrier): zero + scatter ALL `slots` partitions AND ALL
        // `mid_buckets` partitions concurrently, harvesting `< HOT_DIRECT_ID_CUTOFF`
        // hot-filter candidates while each partition slice is L2-hot.
        let mut slots: Vec<u64> = Vec::with_capacity(cap);
        let slots_ptr = SyncMutPtr::new(slots.as_mut_ptr());
        let mut mid_buckets_vec: Vec<MidBucket> = Vec::with_capacity(mid_cap);
        let mid_ptr = SyncMutPtr::new(mid_buckets_vec.as_mut_ptr());
        let wb_ref = worker_buckets.as_slice();
        let arena_ref = arena.as_slice();
        let want_hot_short = cap >= 8192;
        let want_hot_mid = parallel_mid && mid_cap >= HOT_MID_BUCKETS * 2;

        enum Wave2Out {
            SlotPart(Vec<(usize, u32, u64)>, Vec<u64>),
            MidPart(Vec<(usize, u32, u64, u32)>, Vec<(u64, u32)>),
        }

        let wave2_out: Vec<Wave2Out> = run_parallel(partitions + mid_partitions, threads, |task| {
            if task < partitions {
                let p = task;
                let base = p * part_len;
                // SAFETY: Partitions `0..partitions` cover strictly disjoint
                // slices of `slots`'s `cap` allocation, zeroed here before
                // creating `&mut [u64]`.
                let slice: &mut [u64] = unsafe {
                    let dst = slots_ptr.as_ptr().add(base);
                    ptr::write_bytes(dst, 0, part_len);
                    std::slice::from_raw_parts_mut(dst, part_len)
                };
                let mut overflow = Vec::new();
                for (w_idx, (wb_slots, _)) in wb_ref.iter().enumerate() {
                    for &(home_u32, packed) in &wb_slots[p] {
                        let mut rel = home_u32 as usize - base;
                        let is_long = (packed & Self::LONG_BIT) != 0;
                        let mut placed = false;
                        if !is_long {
                            let key = packed >> Self::ID_BITS;
                            while rel < part_len {
                                let existing = slice[rel];
                                if existing == 0 || (existing >> Self::ID_BITS) == key {
                                    slice[rel] = packed;
                                    placed = true;
                                    break;
                                }
                                rel += 1;
                            }
                        } else {
                            let tag = packed >> Self::LEN_SHIFT;
                            let len = (tag & Self::MAX_LEN as u64) as usize;
                            let new_off = ((packed >> Self::ID_BITS) & Self::OFF_MASK) as usize;
                            let bytes = &arena_ref[new_off..new_off + len];
                            while rel < part_len {
                                let existing = slice[rel];
                                if existing == 0 {
                                    slice[rel] = packed;
                                    placed = true;
                                    break;
                                }
                                if (existing >> Self::LEN_SHIFT) == tag {
                                    let old_off =
                                        ((existing >> Self::ID_BITS) & Self::OFF_MASK) as usize;
                                    if &arena_ref[old_off..old_off + len] == bytes {
                                        slice[rel] =
                                            (existing & !Self::ID_MASK) | (packed & Self::ID_MASK);
                                        placed = true;
                                        break;
                                    }
                                }
                                rel += 1;
                            }
                        }
                        if !placed {
                            overflow.push((w_idx, home_u32, packed));
                        }
                    }
                }
                let mut local_hot = Vec::new();
                if want_hot_short {
                    let cutoff = u64::from(HOT_DIRECT_ID_CUTOFF);
                    for &slot in slice.iter() {
                        if slot == 0 || (slot & Self::LONG_BIT) != 0 {
                            continue;
                        }
                        if (slot & Self::ID_MASK) >= cutoff {
                            continue;
                        }
                        if (slot >> (Self::ID_BITS + 40)) >= 3 {
                            local_hot.push(slot);
                        }
                    }
                }
                Wave2Out::SlotPart(overflow, local_hot)
            } else {
                let p = task - partitions;
                let base = p * mid_part_len;
                // SAFETY: Partitions `0..mid_partitions` cover strictly disjoint
                // slices of `mid_buckets_vec`'s `mid_cap` allocation, and
                // `MidBucket::EMPTY` is all-zero bytes.
                let slice: &mut [MidBucket] = unsafe {
                    let dst = mid_ptr.as_ptr().add(base);
                    ptr::write_bytes(dst, 0, mid_part_len);
                    std::slice::from_raw_parts_mut(dst, mid_part_len)
                };
                let mut overflow = Vec::new();
                for (w_idx, (_, wb_mid)) in wb_ref.iter().enumerate() {
                    for &(home_u32, key, len_id) in &wb_mid[p] {
                        let want_len = len_id & !Self::ID_MASK_U32;
                        let mut rel = home_u32 as usize - base;
                        let mut placed = false;
                        'probe: while rel < mid_part_len {
                            let bucket = &mut slice[rel];
                            for i in 0..5 {
                                let cur = bucket.len_ids[i];
                                if cur == 0 {
                                    bucket.keys[i] = key;
                                    bucket.len_ids[i] = len_id;
                                    placed = true;
                                    break 'probe;
                                }
                                if bucket.keys[i] == key && (cur & !Self::ID_MASK_U32) == want_len {
                                    bucket.len_ids[i] = len_id;
                                    placed = true;
                                    break 'probe;
                                }
                            }
                            rel += 1;
                        }
                        if !placed {
                            overflow.push((w_idx, home_u32, key, len_id));
                        }
                    }
                }
                let mut local_hot = Vec::new();
                if want_hot_mid {
                    for bucket in slice.iter() {
                        for i in 0..5 {
                            let len_id = bucket.len_ids[i];
                            if len_id == 0 {
                                break;
                            }
                            if (len_id & Self::ID_MASK_U32) < HOT_DIRECT_ID_CUTOFF {
                                local_hot.push((bucket.keys[i], len_id));
                            }
                        }
                    }
                }
                Wave2Out::MidPart(overflow, local_hot)
            }
        });
        // SAFETY: Every partition `0..partitions` initialized its disjoint slice
        // of `slots` (`0..cap`), and every partition `0..mid_partitions`
        // initialized its disjoint slice of `mid_buckets_vec` (`0..mid_cap`).
        unsafe {
            slots.set_len(cap);
            mid_buckets_vec.set_len(mid_cap);
        }

        let mut all_slot_overflow: Vec<(usize, u32, u64)> = Vec::new();
        let mut short_hot_cands: Vec<Vec<u64>> = Vec::new();
        let mut all_mid_overflow: Vec<(usize, u32, u64, u32)> = Vec::new();
        let mut mid_hot_cands: Vec<Vec<(u64, u32)>> = Vec::new();
        for item in wave2_out {
            match item {
                Wave2Out::SlotPart(mut ov, lh) => {
                    all_slot_overflow.append(&mut ov);
                    if !lh.is_empty() {
                        short_hot_cands.push(lh);
                    }
                }
                Wave2Out::MidPart(mut ov, lh) => {
                    all_mid_overflow.append(&mut ov);
                    if !lh.is_empty() {
                        mid_hot_cands.push(lh);
                    }
                }
            }
        }

        if all_slot_overflow.len() > 1 {
            all_slot_overflow.sort_by_key(|&(w_idx, _, _)| w_idx);
        }
        let mut slot_overflow_overwrote = false;
        let mut slot_ov_hot: Vec<u64> = Vec::new();
        for (_, home, packed) in all_slot_overflow {
            let is_long = (packed & Self::LONG_BIT) != 0;
            if !is_long {
                let key = packed >> Self::ID_BITS;
                let mut idx = home as usize;
                loop {
                    let existing = slots[idx];
                    if existing == 0 {
                        slots[idx] = packed;
                        if want_hot_short
                            && (packed & Self::ID_MASK) < u64::from(HOT_DIRECT_ID_CUTOFF)
                            && (key >> 40) >= 3
                        {
                            slot_ov_hot.push(packed);
                        }
                        break;
                    }
                    if (existing >> Self::ID_BITS) == key {
                        slots[idx] = packed;
                        slot_overflow_overwrote = true;
                        break;
                    }
                    idx = (idx + 1) & mask;
                }
            } else {
                Self::insert_packed_slot(&mut slots, mask, &arena, home as usize, packed);
            }
        }
        if !slot_ov_hot.is_empty() {
            short_hot_cands.push(slot_ov_hot);
        }

        let hot_short = if want_hot_short {
            let mut hot = vec![HotShortBucket::EMPTY; HOT_SHORT_BUCKETS];
            let mut exact = false;
            if !slot_overflow_overwrote && !short_hot_cands.is_empty() {
                for batch in &short_hot_cands {
                    for &slot in batch {
                        insert_hot_short_slot(&mut hot, slot);
                    }
                }
                if hot.iter().all(|b| b.0[7] != 0) {
                    exact = true;
                }
            }
            if exact {
                for bucket in &mut hot {
                    bucket.0.sort_unstable_by_key(|&s| {
                        if s == 0 {
                            u64::MAX
                        } else {
                            s & Self::ID_MASK
                        }
                    });
                }
                hot
            } else {
                Self::build_hot_short(&slots, threads)
            }
        } else {
            Vec::new()
        };

        let (mid_buckets, mid_mask_out, hot_mid) = if parallel_mid {
            if all_mid_overflow.len() > 1 {
                all_mid_overflow.sort_by_key(|&(w_idx, _, _, _)| w_idx);
            }
            let mut mid_overflow_overwrote = false;
            let mut mid_ov_hot: Vec<(u64, u32)> = Vec::new();
            for (_, home, key, len_id) in all_mid_overflow {
                let want_len = len_id & !Self::ID_MASK_U32;
                let mut b_idx = home as usize;
                'probe: loop {
                    let bucket = &mut mid_buckets_vec[b_idx];
                    for i in 0..5 {
                        let cur = bucket.len_ids[i];
                        if cur == 0 {
                            bucket.keys[i] = key;
                            bucket.len_ids[i] = len_id;
                            if want_hot_mid && (len_id & Self::ID_MASK_U32) < HOT_DIRECT_ID_CUTOFF {
                                mid_ov_hot.push((key, len_id));
                            }
                            break 'probe;
                        }
                        if bucket.keys[i] == key && (cur & !Self::ID_MASK_U32) == want_len {
                            bucket.len_ids[i] = len_id;
                            mid_overflow_overwrote = true;
                            break 'probe;
                        }
                    }
                    b_idx = (b_idx + 1) & mid_mask;
                }
            }
            if !mid_ov_hot.is_empty() {
                mid_hot_cands.push(mid_ov_hot);
            }

            let hot_mid = if want_hot_mid {
                let mut hot = vec![MidBucket::EMPTY; HOT_MID_BUCKETS];
                let mut exact = false;
                if !mid_overflow_overwrote && !mid_hot_cands.is_empty() {
                    for batch in &mid_hot_cands {
                        for &(k, li) in batch {
                            insert_hot_mid_entry(&mut hot, k, li);
                        }
                    }
                    if hot.iter().all(|b| b.len_ids[4] != 0) {
                        exact = true;
                    }
                }
                if !exact {
                    hot.fill(MidBucket::EMPTY);
                    for bucket in &mid_buckets_vec {
                        for i in 0..5 {
                            let len_id = bucket.len_ids[i];
                            if len_id == 0 {
                                break;
                            }
                            insert_hot_mid_entry(&mut hot, bucket.keys[i], len_id);
                        }
                    }
                }
                for bucket in &mut hot {
                    let mut pairs =
                        std::array::from_fn::<_, 5, _>(|i| (bucket.keys[i], bucket.len_ids[i]));
                    pairs.sort_unstable_by_key(|&(_, li)| {
                        if li == 0 {
                            u32::MAX
                        } else {
                            li & Self::ID_MASK_U32
                        }
                    });
                    for (i, (k, li)) in pairs.into_iter().enumerate() {
                        bucket.keys[i] = k;
                        bucket.len_ids[i] = li;
                    }
                }
                hot
            } else {
                Vec::new()
            };
            (mid_buckets_vec, mid_mask, hot_mid)
        } else {
            Self::build_mid_buckets(&parts, 1)
        };

        Self {
            arena,
            slots,
            mask,
            hot_short,
            hot_mid,
            mid_buckets,
            mid_mask: mid_mask_out,
        }
    }

    pub(super) fn with_capacity(entries: usize) -> Self {
        let cap = entries.saturating_mul(2).max(16).next_power_of_two();
        Self {
            arena: Vec::with_capacity(entries.saturating_mul(7)),
            slots: vec![0u64; cap],
            mask: cap - 1,
            hot_short: Vec::new(),
            hot_mid: Vec::new(),
            mid_buckets: Vec::new(),
            mid_mask: 0,
        }
    }

    pub(super) fn insert(&mut self, bytes: &[u8], id: u32) {
        let len = bytes.len();
        if !(2..=Self::MAX_LEN).contains(&len)
            || self.slots.is_empty()
            || u64::from(id) > Self::ID_MASK
        {
            return;
        }
        if let Some(key) = Self::short_key(bytes) {
            let mut idx = self.short_bucket(key);
            while self.slots[idx] != 0 && (self.slots[idx] >> Self::ID_BITS) != key {
                idx = (idx + 1) & self.mask;
            }
            self.slots[idx] = (key << Self::ID_BITS) | u64::from(id);
            return;
        }
        if self.arena.len() as u64 > Self::OFF_MASK {
            return;
        }
        let h = avalanche_hash(bytes);
        let tag = Self::long_tag(h, len);
        let mut idx = (h as usize) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot == 0 {
                let offset = self.arena.len() as u64;
                self.arena.extend_from_slice(bytes);
                self.slots[idx] =
                    (tag << Self::LEN_SHIFT) | (offset << Self::ID_BITS) | u64::from(id);
                return;
            }
            if (slot >> Self::LEN_SHIFT) == tag {
                let offset = ((slot >> Self::ID_BITS) & Self::OFF_MASK) as usize;
                if &self.arena[offset..offset + len] == bytes {
                    self.slots[idx] = (slot & !Self::ID_MASK) | u64::from(id);
                    return;
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }

    /// Look up `bytes` in the verified direct vocabulary, returning `Ok(id)`
    /// on hit or `Err(hash)` on miss so callers can reuse the already-computed
    /// hash to index the thread-local multi-ID cache without hashing twice.
    #[inline(always)]
    pub(super) fn get_or_hash(&self, bytes: &[u8]) -> std::result::Result<u32, usize> {
        let len = bytes.len();
        if !(2..=Self::MAX_LEN).contains(&len) {
            return Err(avalanche_hash(bytes) as usize);
        }
        if let Some(key) = Self::short_key(bytes) {
            let h = Self::short_hash(key);
            let shifted = key << Self::ID_BITS;
            if !self.hot_short.is_empty() {
                let bucket = &self.hot_short[h & HOT_SHORT_MASK].0;
                for &hs in bucket {
                    let diff = hs ^ shifted;
                    if diff <= Self::ID_MASK {
                        return Ok(diff as u32);
                    }
                }
            }
            if self.slots.is_empty() {
                return Err(h);
            }
            let mut idx = h & self.mask;
            loop {
                let slot = self.slots[idx];
                let diff = slot ^ shifted;
                if diff <= Self::ID_MASK {
                    return Ok(diff as u32);
                }
                if slot == 0 {
                    return Err(h);
                }
                idx = (idx + 1) & self.mask;
            }
        }
        if !self.mid_buckets.is_empty() {
            if let Some(key) = Self::mid_key(bytes) {
                let h = Self::mid_hash(key, len);
                let want_len = (len as u32) << Self::ID_BITS;
                if !self.hot_mid.is_empty() {
                    let bucket = &self.hot_mid[h & HOT_MID_MASK];
                    for i in 0..5 {
                        if bucket.keys[i] == key {
                            let diff = bucket.len_ids[i] ^ want_len;
                            if diff <= Self::ID_MASK_U32 {
                                return Ok(diff);
                            }
                        }
                    }
                }
                let mut b_idx = h & self.mid_mask;
                loop {
                    let bucket = &self.mid_buckets[b_idx];
                    for i in 0..5 {
                        let li = bucket.len_ids[i];
                        if li == 0 {
                            return Err(h);
                        }
                        if bucket.keys[i] == key {
                            let diff = li ^ want_len;
                            if diff <= Self::ID_MASK_U32 {
                                return Ok(diff);
                            }
                        }
                    }
                    b_idx = (b_idx + 1) & self.mid_mask;
                }
            }
        }
        let h = avalanche_hash(bytes);
        if self.slots.is_empty() {
            return Err(h as usize);
        }
        let tag = Self::long_tag(h, len);
        let mut idx = (h as usize) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot == 0 {
                return Err(h as usize);
            }
            if (slot >> Self::LEN_SHIFT) == tag {
                let offset = ((slot >> Self::ID_BITS) & Self::OFF_MASK) as usize;
                if &self.arena[offset..offset + len] == bytes {
                    return Ok((slot & Self::ID_MASK) as u32);
                }
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[cfg(test)]
    #[inline(always)]
    pub(super) fn get(&self, bytes: &[u8]) -> Option<u32> {
        self.get_or_hash(bytes).ok()
    }

    #[cfg(test)]
    pub(super) fn clear(&mut self) {
        *self = Self::default();
    }

    #[cfg(test)]
    pub(super) fn has_hot_filters(&self) -> (bool, bool) {
        (!self.hot_short.is_empty(), !self.hot_mid.is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_and_arena_keys_are_exact_and_can_share_a_probe_chain() {
        let mut vocab = DirectVocab::with_capacity(127);
        let mut keys = Vec::new();
        for first in [0, b'a', 255] {
            for len in 2..=7 {
                let mut key = vec![0; len];
                key[0] = first;
                keys.push(key);
            }
        }
        for byte in 1..=100 {
            keys.push(vec![byte; 5]);
        }
        for (id, key) in keys.iter().enumerate() {
            vocab.insert(key, id as u32);
        }
        for (id, key) in keys.iter().enumerate() {
            assert_eq!(vocab.get(key), Some(id as u32));
            vocab.insert(key, id as u32 + 100);
            assert_eq!(vocab.get(key), Some(id as u32 + 100));
        }
        assert_eq!(vocab.arena.len(), 3 * (6 + 7));
        assert_eq!(vocab.get(&[0, 0, 0, 0, 1]), None);
        assert_eq!(vocab.get(&[0; 8]), None);
    }

    #[test]
    fn from_verified_parts_fused_parallel_matches_sequential_exactly() {
        let make_parts = || {
            let mut parts: Vec<VerifiedDirectPart> = (0..6)
                .map(|_| VerifiedDirectPart::with_capacity(4096))
                .collect();
            let mut id = 1u32;
            // Short (len 3..=5), mid (len 6..=8), and long (len 9..=12) entries
            // spanning >20k IDs so both `hot_short` and `hot_mid` fill past cutoff.
            for idx in 0..24_000usize {
                let p = &mut parts[idx % 6];
                let b0 = b'a' + (idx % 26) as u8;
                let b1 = b'a' + ((idx / 26) % 26) as u8;
                let b2 = b'0' + ((idx / 676) % 10) as u8;
                let b3 = b'A' + ((idx / 6760) % 26) as u8;
                match idx % 3 {
                    0 => p.push(&[b0, b1, b2, b3], id),
                    1 => p.push(&[b0, b1, b2, b3, b'x', b'y', b'z'], id),
                    _ => p.push(&[b0, b1, b2, b3, b'_', b'l', b'o', b'n', b'g', b0], id),
                }
                id += 1;
            }
            parts
        };

        let seq = DirectVocab::from_verified_parts(make_parts(), 1);
        let par = DirectVocab::from_verified_parts(make_parts(), 6);
        assert_eq!(par.has_hot_filters(), (true, true));
        assert_eq!(par.has_hot_filters(), seq.has_hot_filters());
        assert_eq!(par.hot_short.len(), seq.hot_short.len());
        for (a, b) in par.hot_short.iter().zip(seq.hot_short.iter()) {
            assert_eq!(a.0, b.0, "hot_short bucket mismatch");
        }
        assert_eq!(par.hot_mid.len(), seq.hot_mid.len());
        for (a, b) in par.hot_mid.iter().zip(seq.hot_mid.iter()) {
            assert_eq!(a.keys, b.keys, "hot_mid keys mismatch");
            assert_eq!(a.len_ids, b.len_ids, "hot_mid len_ids mismatch");
        }
        // Spot-check lookups across short, mid, long, and absent keys.
        for idx in (0..24_000usize).step_by(7) {
            let b0 = b'a' + (idx % 26) as u8;
            let b1 = b'a' + ((idx / 26) % 26) as u8;
            let b2 = b'0' + ((idx / 676) % 10) as u8;
            let b3 = b'A' + ((idx / 6760) % 26) as u8;
            let key: Vec<u8> = match idx % 3 {
                0 => vec![b0, b1, b2, b3],
                1 => vec![b0, b1, b2, b3, b'x', b'y', b'z'],
                _ => vec![b0, b1, b2, b3, b'_', b'l', b'o', b'n', b'g', b0],
            };
            assert_eq!(par.get(&key), seq.get(&key), "idx={idx}");
        }
        assert_eq!(par.get(b"absent_key_xyz"), None);
    }
}
