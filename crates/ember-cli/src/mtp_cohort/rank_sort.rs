//! Cache-friendly exact bucketed ranking for speculative `(lane, depth)` slots.
//!
//! All three MTP cohort planners (`mtp_cohort`, `mtp_cohort::full_wave_choice`,
//! and `mtp_cohort::round`) rank `(lane, depth)` draft slots by descending
//! score in `[0.0, 1.0]` with ties broken by ascending `tie = (depth << 16) | lane`.
//!
//! Emitting candidate slots in **depth-major** order (`depth`, then `lane`)
//! makes `tie` strictly ascending by construction. A single 256-bucket monotone
//! scatter over `[0.0, 1.0]` preserves ascending `tie` within every bucket, so
//! each small bucket sorts with a single-key stable insertion sort on `bits`
//! alone (and already-ordered or uniform buckets require zero swaps).
//!
//! When a caller only needs the top `K` ranked slots (as in wide C512-C2048
//! `full_wave_choice` waves whose tightest-batch row budget `P - live` is a
//! fraction of `live * steps`), [`bucket_sort_unit_prefix_into`] scatters,
//! sorts, and refines only the top buckets covering `K` while certifying
//! exact boundary separation for `alpha != 1.0`.
//!
//! When only the rank order under `p.powf(alpha)` (`alpha > 0`) is needed (as
//! in `full_wave_choice`), sorting by raw clamped `p` first and running
//! [`refine_powered_ties`] invokes `powf` only on adjacent elements whose
//! separation could possibly collapse under IEEE-754 rounding, avoiding 100% of
//! `libm::pow` calls on ordinary waves while remaining bit-exact for every
//! finite `alpha > 0` and every IEEE-754 `f64` input.

/// One ranked `(lane, depth)` slot carrying IEEE-754 `f64` bits in `[0.0, 1.0]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RankSlot {
    /// IEEE-754 bit pattern of a clamped finite non-negative `f64` in `[0.0, 1.0]`.
    /// Because all values are `+0.0..=1.0` (never `-0.0` or `NaN`), unsigned
    /// integer comparison matches `f64::total_cmp` exactly.
    pub(super) bits: u64,
    /// `(depth << 16) | lane` tie-breaker (shallower depth first, then earlier lane).
    pub(super) tie: u32,
}

impl RankSlot {
    pub(super) const ZERO: Self = Self { bits: 0, tie: 0 };
}

const SMALL_BUCKETS: usize = 128;
const WIDE_BUCKETS: usize = 256;
const STACK_LIMIT: usize = 512;
const U16_BUCKET_LIMIT: usize = u16::MAX as usize;
const INSERTION_SORT_MAX: usize = 32;
/// `2^52`: adding to a non-negative `f64` in `[0.0, 255.0]` places the
/// monotonically rounded integer in the low mantissa bits without float-to-int
/// saturation checks (`fptosi.sat`).
const MAGIC_ROUND_F64: f64 = 4_503_599_627_370_496.0;

#[inline(always)]
fn unit_bucket_128_val(val: f64) -> usize {
    debug_assert!(val.is_finite() && (0.0..=1.0).contains(&val));
    ((val * 127.0 + MAGIC_ROUND_F64).to_bits() & 127) as usize
}

#[inline(always)]
fn unit_bucket_128(bits: u64) -> usize {
    unit_bucket_128_val(f64::from_bits(bits))
}

#[inline(always)]
fn unit_bucket_256_val(val: f64) -> usize {
    debug_assert!(val.is_finite() && (0.0..=1.0).contains(&val));
    ((val * 255.0 + MAGIC_ROUND_F64).to_bits() & 255) as usize
}

#[inline(always)]
fn unit_bucket_256(bits: u64) -> usize {
    unit_bucket_256_val(f64::from_bits(bits))
}

/// Secondary 64-bucket monotone bit-span radix pass for large (`> 32`)
/// unordered buckets — handles both exponentially-decaying `p^d` tail slots
/// piled into linear bucket `0` (where IEEE-754 bit patterns are log-spaced)
/// and tightly clustered mid-range buckets in O(k) without `O(k log k)` sorts.
#[inline(never)]
fn sort_large_bucket_asc_tie(slice: &mut [RankSlot]) {
    let len = slice.len();
    if len > STACK_LIMIT {
        slice.sort_unstable_by(|a, b| b.bits.cmp(&a.bits).then_with(|| a.tie.cmp(&b.tie)));
        return;
    }
    let mut min_bits = slice[0].bits;
    let mut max_bits = min_bits;
    for slot in &slice[1..] {
        if slot.bits < min_bits {
            min_bits = slot.bits;
        }
        if slot.bits > max_bits {
            max_bits = slot.bits;
        }
    }
    let span = max_bits - min_bits;
    if span == 0 {
        return;
    }
    let shift = (64 - span.leading_zeros()).saturating_sub(6);
    let mut starts = [0u16; 64];
    for slot in slice.iter() {
        let b = (((slot.bits - min_bits) >> shift) as usize) & 63;
        starts[b] += 1;
    }
    let mut acc = 0u16;
    let mut multi = 0u64;
    for b in (0..64).rev() {
        let count = starts[b];
        starts[b] = acc;
        acc += count;
        if count > 1 {
            multi |= 1u64 << b;
        }
    }
    let mut cursors = starts;
    let mut tmp = [RankSlot::ZERO; STACK_LIMIT];
    for &slot in slice.iter() {
        let b = (((slot.bits - min_bits) >> shift) as usize) & 63;
        let pos = usize::from(cursors[b]);
        tmp[pos] = slot;
        cursors[b] = (pos + 1) as u16;
    }
    while multi != 0 {
        let b = multi.trailing_zeros() as usize;
        multi &= multi - 1;
        let sub = &mut tmp[usize::from(starts[b])..usize::from(cursors[b])];
        let slen = sub.len();
        let mut sub_ordered = true;
        for i in 1..slen {
            if sub[i - 1].bits < sub[i].bits {
                sub_ordered = false;
                break;
            }
        }
        if !sub_ordered {
            if slen <= INSERTION_SORT_MAX {
                for i in 1..slen {
                    let cur = sub[i];
                    let mut j = i;
                    while j > 0 && cur.bits > sub[j - 1].bits {
                        sub[j] = sub[j - 1];
                        j -= 1;
                    }
                    sub[j] = cur;
                }
            } else {
                sub.sort_unstable_by(|a, b| b.bits.cmp(&a.bits).then_with(|| a.tie.cmp(&b.tie)));
            }
        }
    }
    slice.copy_from_slice(&tmp[..len]);
}

/// Sort a single bucket whose input already has strictly ascending `tie` into
/// `(bits DESC, tie ASC)` order.
#[inline]
pub(super) fn sort_bucket_asc_tie(slice: &mut [RankSlot]) {
    let len = slice.len();
    if len <= 1 {
        return;
    }
    if len == 2 {
        if slice[0].bits < slice[1].bits {
            slice.swap(0, 1);
        }
        return;
    }
    if len <= 4 {
        for i in 1..len {
            let cur = slice[i];
            let mut j = i;
            while j > 0 && cur.bits > slice[j - 1].bits {
                slice[j] = slice[j - 1];
                j -= 1;
            }
            slice[j] = cur;
        }
        return;
    }
    // Common uniform / already-ordered bucket (e.g. all 0.0, all 1.0, or
    // identical lanes): because `tie` is already strictly ascending, non-
    // increasing `bits` proves the slice is already sorted with zero swaps.
    let mut ordered = true;
    for i in 1..len {
        if slice[i - 1].bits < slice[i].bits {
            ordered = false;
            break;
        }
    }
    if ordered {
        return;
    }
    if len <= INSERTION_SORT_MAX {
        // Stable insertion sort on `bits` descending: preserves the strictly
        // ascending `tie` invariant on equal `bits` using one comparison.
        for i in 1..len {
            let cur = slice[i];
            let mut j = i;
            while j > 0 && cur.bits > slice[j - 1].bits {
                slice[j] = slice[j - 1];
                j -= 1;
            }
            slice[j] = cur;
        }
    } else {
        sort_large_bucket_asc_tie(slice);
    }
}

/// Sort `src` (whose `tie` values MUST be strictly ascending and whose `bits`
/// MUST encode finite `f64` values in `[0.0, 1.0]`) into `dst` in descending
/// `bits`, ascending `tie` order.
///
/// `src` and `dst` must have equal length.
pub(super) fn bucket_sort_unit_into(src: &[RankSlot], dst: &mut [RankSlot]) {
    debug_assert_eq!(src.len(), dst.len());
    let len = src.len();
    if len == 0 {
        return;
    }
    // Depth-major cold/prior/monotone curves are frequently already sorted in
    // non-increasing `bits` order; because `tie` is strictly ascending, a
    // single linear check avoids bucketing and scattering completely.
    let mut ordered = true;
    let mut prev = src[0].bits;
    for slot in &src[1..] {
        if slot.bits > prev {
            ordered = false;
            break;
        }
        prev = slot.bits;
    }
    if ordered {
        dst.copy_from_slice(src);
        return;
    }
    if len <= INSERTION_SORT_MAX {
        dst.copy_from_slice(src);
        sort_bucket_asc_tie(dst);
        return;
    }

    if len <= STACK_LIMIT {
        let mut starts = [0u16; SMALL_BUCKETS];
        let chunks = src.chunks_exact(4);
        let rem = chunks.remainder();
        for c in chunks {
            let b0 = unit_bucket_128(c[0].bits);
            let b1 = unit_bucket_128(c[1].bits);
            let b2 = unit_bucket_128(c[2].bits);
            let b3 = unit_bucket_128(c[3].bits);
            starts[b0] += 1;
            starts[b1] += 1;
            starts[b2] += 1;
            starts[b3] += 1;
        }
        for slot in rem {
            starts[unit_bucket_128(slot.bits)] += 1;
        }
        let mut acc = 0u16;
        let mut multi_lo = 0u64;
        let mut multi_hi = 0u64;
        for b in (0..SMALL_BUCKETS).rev() {
            let count = starts[b];
            starts[b] = acc;
            acc += count;
            if count > 1 {
                if b < 64 {
                    multi_lo |= 1u64 << b;
                } else {
                    multi_hi |= 1u64 << (b - 64);
                }
            }
        }
        let mut cursors = starts;
        for &slot in src {
            let b = unit_bucket_128(slot.bits);
            let pos = usize::from(cursors[b]);
            dst[pos] = slot;
            cursors[b] = (pos + 1) as u16;
        }
        while multi_lo != 0 {
            let b = multi_lo.trailing_zeros() as usize;
            multi_lo &= multi_lo - 1;
            sort_bucket_asc_tie(&mut dst[usize::from(starts[b])..usize::from(cursors[b])]);
        }
        while multi_hi != 0 {
            let b = 64 + multi_hi.trailing_zeros() as usize;
            multi_hi &= multi_hi - 1;
            sort_bucket_asc_tie(&mut dst[usize::from(starts[b])..usize::from(cursors[b])]);
        }
    } else if len <= U16_BUCKET_LIMIT {
        let mut starts = [0u16; WIDE_BUCKETS];
        let chunks = src.chunks_exact(4);
        let rem = chunks.remainder();
        for c in chunks {
            let b0 = unit_bucket_256(c[0].bits);
            let b1 = unit_bucket_256(c[1].bits);
            let b2 = unit_bucket_256(c[2].bits);
            let b3 = unit_bucket_256(c[3].bits);
            starts[b0] += 1;
            starts[b1] += 1;
            starts[b2] += 1;
            starts[b3] += 1;
        }
        for slot in rem {
            starts[unit_bucket_256(slot.bits)] += 1;
        }
        let mut acc = 0u16;
        let mut multi = [0u64; 4];
        for b in (0..WIDE_BUCKETS).rev() {
            let count = starts[b];
            starts[b] = acc;
            acc += count;
            if count > 1 {
                multi[b >> 6] |= 1u64 << (b & 63);
            }
        }
        let mut cursors = starts;
        for &slot in src {
            let b = unit_bucket_256(slot.bits);
            let pos = usize::from(cursors[b]);
            dst[pos] = slot;
            cursors[b] = (pos + 1) as u16;
        }
        for (word_idx, mut word) in multi.into_iter().enumerate() {
            while word != 0 {
                let b = (word_idx << 6) | (word.trailing_zeros() as usize);
                word &= word - 1;
                sort_bucket_asc_tie(&mut dst[usize::from(starts[b])..usize::from(cursors[b])]);
            }
        }
    } else {
        let mut starts = [0usize; WIDE_BUCKETS];
        for slot in src {
            starts[unit_bucket_256(slot.bits)] += 1;
        }
        let mut acc = 0usize;
        let mut multi = [0u64; 4];
        for b in (0..WIDE_BUCKETS).rev() {
            let count = starts[b];
            starts[b] = acc;
            acc += count;
            if count > 1 {
                multi[b >> 6] |= 1u64 << (b & 63);
            }
        }
        let mut cursors = starts;
        for &slot in src {
            let b = unit_bucket_256(slot.bits);
            let pos = cursors[b];
            dst[pos] = slot;
            cursors[b] = pos + 1;
        }
        for (word_idx, mut word) in multi.into_iter().enumerate() {
            while word != 0 {
                let b = (word_idx << 6) | (word.trailing_zeros() as usize);
                word &= word - 1;
                sort_bucket_asc_tie(&mut dst[starts[b]..cursors[b]]);
            }
        }
    }
}

/// Fused direct histogram + depth-major scatter from `marginals` into `dst`,
/// writing sorted `ranked` ties and cumulative `ranked_prefix` sums without
/// materializing an intermediate `src` `RankSlot` buffer.
#[allow(clippy::too_many_arguments)]
pub(super) fn rank_unit_marginals_direct(
    lane_count: usize,
    max_drafts: usize,
    base_ceilings: &[usize],
    marginals: &[f64],
    dst: &mut [RankSlot],
    ranked: &mut [u32],
    ranked_prefix: &mut [f64],
) -> usize {
    let cap_upper = lane_count.saturating_mul(max_drafts);
    if cap_upper == 0 {
        return 0;
    }
    let all_full = base_ceilings
        .iter()
        .take(lane_count)
        .all(|&bc| bc > max_drafts);

    let total: usize = if cap_upper <= STACK_LIMIT {
        let mut starts = [0u16; SMALL_BUCKETS];
        let total = if all_full {
            let chunks = marginals[..cap_upper].chunks_exact(4);
            let rem = chunks.remainder();
            for c in chunks {
                let b0 = unit_bucket_128_val(c[0]);
                let b1 = unit_bucket_128_val(c[1]);
                let b2 = unit_bucket_128_val(c[2]);
                let b3 = unit_bucket_128_val(c[3]);
                starts[b0] += 1;
                starts[b1] += 1;
                starts[b2] += 1;
                starts[b3] += 1;
            }
            for &val in rem {
                starts[unit_bucket_128_val(val)] += 1;
            }
            cap_upper
        } else {
            let mut total = 0usize;
            for (lane, &bc) in base_ceilings.iter().enumerate().take(lane_count) {
                let limit = bc.saturating_sub(1).min(max_drafts);
                let m_base = lane * max_drafts;
                for &val in &marginals[m_base..m_base + limit] {
                    starts[unit_bucket_128_val(val)] += 1;
                }
                total += limit;
            }
            total
        };
        if total == 0 {
            return 0;
        }
        if total <= INSERTION_SORT_MAX {
            let mut cursor = 0usize;
            for depth in 0..max_drafts {
                let depth_hi = (depth as u32) << 16;
                for (lane, &bc) in base_ceilings.iter().enumerate().take(lane_count) {
                    if depth < bc.saturating_sub(1).min(max_drafts) {
                        let val = marginals[lane * max_drafts + depth];
                        dst[cursor] = RankSlot {
                            bits: (val + 0.0).to_bits(),
                            tie: depth_hi | (lane as u32),
                        };
                        cursor += 1;
                    }
                }
            }
            sort_bucket_asc_tie(&mut dst[..total]);
        } else {
            let mut acc = 0u16;
            let mut multi_lo = 0u64;
            let mut multi_hi = 0u64;
            for b in (0..SMALL_BUCKETS).rev() {
                let count = starts[b];
                starts[b] = acc;
                acc += count;
                if count > 1 {
                    if b < 64 {
                        multi_lo |= 1u64 << b;
                    } else {
                        multi_hi |= 1u64 << (b - 64);
                    }
                }
            }
            let mut cursors = starts;
            if all_full {
                for depth in 0..max_drafts {
                    let depth_hi = (depth as u32) << 16;
                    let mut idx = depth;
                    for lane in 0..lane_count {
                        let val = marginals[idx];
                        idx += max_drafts;
                        let b = unit_bucket_128_val(val);
                        let pos = usize::from(cursors[b]);
                        dst[pos] = RankSlot {
                            bits: (val + 0.0).to_bits(),
                            tie: depth_hi | (lane as u32),
                        };
                        cursors[b] = (pos + 1) as u16;
                    }
                }
            } else {
                for depth in 0..max_drafts {
                    let depth_hi = (depth as u32) << 16;
                    let mut idx = depth;
                    for (lane, &bc) in base_ceilings.iter().enumerate().take(lane_count) {
                        if depth < bc.saturating_sub(1).min(max_drafts) {
                            let val = marginals[idx];
                            let b = unit_bucket_128_val(val);
                            let pos = usize::from(cursors[b]);
                            dst[pos] = RankSlot {
                                bits: (val + 0.0).to_bits(),
                                tie: depth_hi | (lane as u32),
                            };
                            cursors[b] = (pos + 1) as u16;
                        }
                        idx += max_drafts;
                    }
                }
            }
            while multi_lo != 0 {
                let b = multi_lo.trailing_zeros() as usize;
                multi_lo &= multi_lo - 1;
                sort_bucket_asc_tie(&mut dst[usize::from(starts[b])..usize::from(cursors[b])]);
            }
            while multi_hi != 0 {
                let b = 64 + multi_hi.trailing_zeros() as usize;
                multi_hi &= multi_hi - 1;
                sort_bucket_asc_tie(&mut dst[usize::from(starts[b])..usize::from(cursors[b])]);
            }
        }
        total
    } else if cap_upper <= U16_BUCKET_LIMIT {
        let mut starts = [0u16; WIDE_BUCKETS];
        let total = if all_full {
            let chunks = marginals[..cap_upper].chunks_exact(4);
            let rem = chunks.remainder();
            for c in chunks {
                let b0 = unit_bucket_256_val(c[0]);
                let b1 = unit_bucket_256_val(c[1]);
                let b2 = unit_bucket_256_val(c[2]);
                let b3 = unit_bucket_256_val(c[3]);
                starts[b0] += 1;
                starts[b1] += 1;
                starts[b2] += 1;
                starts[b3] += 1;
            }
            for &val in rem {
                starts[unit_bucket_256_val(val)] += 1;
            }
            cap_upper
        } else {
            let mut total = 0usize;
            for (lane, &bc) in base_ceilings.iter().enumerate().take(lane_count) {
                let limit = bc.saturating_sub(1).min(max_drafts);
                let m_base = lane * max_drafts;
                for &val in &marginals[m_base..m_base + limit] {
                    starts[unit_bucket_256_val(val)] += 1;
                }
                total += limit;
            }
            total
        };
        if total == 0 {
            return 0;
        }
        let mut acc = 0u16;
        let mut multi = [0u64; 4];
        for b in (0..WIDE_BUCKETS).rev() {
            let count = starts[b];
            starts[b] = acc;
            acc += count;
            if count > 1 {
                multi[b >> 6] |= 1u64 << (b & 63);
            }
        }
        let mut cursors = starts;
        if all_full {
            for depth in 0..max_drafts {
                let depth_hi = (depth as u32) << 16;
                let mut idx = depth;
                for lane in 0..lane_count {
                    let val = marginals[idx];
                    idx += max_drafts;
                    let b = unit_bucket_256_val(val);
                    let pos = usize::from(cursors[b]);
                    dst[pos] = RankSlot {
                        bits: (val + 0.0).to_bits(),
                        tie: depth_hi | (lane as u32),
                    };
                    cursors[b] = (pos + 1) as u16;
                }
            }
        } else {
            for depth in 0..max_drafts {
                let depth_hi = (depth as u32) << 16;
                let mut idx = depth;
                for (lane, &bc) in base_ceilings.iter().enumerate().take(lane_count) {
                    if depth < bc.saturating_sub(1).min(max_drafts) {
                        let val = marginals[idx];
                        let b = unit_bucket_256_val(val);
                        let pos = usize::from(cursors[b]);
                        dst[pos] = RankSlot {
                            bits: (val + 0.0).to_bits(),
                            tie: depth_hi | (lane as u32),
                        };
                        cursors[b] = (pos + 1) as u16;
                    }
                    idx += max_drafts;
                }
            }
        }
        for (word_idx, mut word) in multi.into_iter().enumerate() {
            while word != 0 {
                let b = (word_idx << 6) | (word.trailing_zeros() as usize);
                word &= word - 1;
                sort_bucket_asc_tie(&mut dst[usize::from(starts[b])..usize::from(cursors[b])]);
            }
        }
        total
    } else {
        let mut starts = [0usize; WIDE_BUCKETS];
        let mut total = 0usize;
        for (lane, &bc) in base_ceilings.iter().enumerate().take(lane_count) {
            let limit = bc.saturating_sub(1).min(max_drafts);
            let m_base = lane * max_drafts;
            for &val in &marginals[m_base..m_base + limit] {
                starts[unit_bucket_256_val(val)] += 1;
            }
            total += limit;
        }
        if total == 0 {
            return 0;
        }
        let mut acc = 0usize;
        let mut multi = [0u64; 4];
        for b in (0..WIDE_BUCKETS).rev() {
            let count = starts[b];
            starts[b] = acc;
            acc += count;
            if count > 1 {
                multi[b >> 6] |= 1u64 << (b & 63);
            }
        }
        let mut cursors = starts;
        for depth in 0..max_drafts {
            let depth_hi = (depth as u32) << 16;
            let mut idx = depth;
            for (lane, &bc) in base_ceilings.iter().enumerate().take(lane_count) {
                if depth < bc.saturating_sub(1).min(max_drafts) {
                    let val = marginals[idx];
                    let b = unit_bucket_256_val(val);
                    let pos = cursors[b];
                    dst[pos] = RankSlot {
                        bits: (val + 0.0).to_bits(),
                        tie: depth_hi | (lane as u32),
                    };
                    cursors[b] = pos + 1;
                }
                idx += max_drafts;
            }
        }
        for (word_idx, mut word) in multi.into_iter().enumerate() {
            while word != 0 {
                let b = (word_idx << 6) | (word.trailing_zeros() as usize);
                word &= word - 1;
                sort_bucket_asc_tie(&mut dst[starts[b]..cursors[b]]);
            }
        }
        total
    };

    let mut acc = 0.0;
    for (i, slot) in dst[..total].iter().enumerate() {
        ranked[i] = slot.tie;
        acc += f64::from_bits(slot.bits);
        ranked_prefix[i + 1] = acc;
    }
    total
}

/// Stable 256-bucket monotone sort for `u64`-keyed offers whose tie-breaker
/// is strictly ascending in input order.
///
/// Maps all non-`inf_key` finite keys in `[min_fin_key, max_fin_key]` into
/// buckets `0..=254` via two integer instructions (`sub` + `shr`) and maps
/// `inf_key` (forced lanes) into bucket `255`. Preserves exact input order on
/// equal keys, matching `sort_unstable_by(|a, b| key(b).cmp(&key(a)).then(tie))`
/// bit-for-bit in O(N).
pub(super) fn bucket_sort_u64_desc_stable<T: Copy>(
    slice: &mut [T],
    scratch: &mut [T],
    min_fin_key: u64,
    max_fin_key: u64,
    inf_key: u64,
    key_of: impl Fn(&T) -> u64,
) {
    let len = slice.len();
    debug_assert_eq!(len, scratch.len());
    if len <= 1 {
        return;
    }
    let fin_span = max_fin_key.saturating_sub(min_fin_key);
    if fin_span == 0 {
        // Only at most two distinct keys (`inf_key` and one finite key): stable
        // two-way partition in one linear pass.
        let mut head = 0usize;
        for item in slice.iter() {
            if key_of(item) == inf_key {
                scratch[head] = *item;
                head += 1;
            }
        }
        for item in slice.iter() {
            if key_of(item) != inf_key {
                scratch[head] = *item;
                head += 1;
            }
        }
        slice.copy_from_slice(scratch);
        return;
    }
    let mut shift = (64 - fin_span.leading_zeros()).saturating_sub(8);
    if (fin_span >> shift) >= 255 {
        shift += 1;
    }
    let bucket_of = |k: u64| -> usize {
        if k == inf_key {
            255
        } else {
            (((k - min_fin_key) >> shift) as usize) & 255
        }
    };

    const OFFER_BUCKETS: usize = 256;
    if len <= U16_BUCKET_LIMIT {
        let mut starts = [0u16; OFFER_BUCKETS];
        for item in slice.iter() {
            starts[bucket_of(key_of(item))] += 1;
        }
        let mut acc = 0u16;
        let mut multi = [0u64; 4];
        for b in (0..OFFER_BUCKETS).rev() {
            let count = starts[b];
            starts[b] = acc;
            acc += count;
            if count > 1 {
                multi[b >> 6] |= 1u64 << (b & 63);
            }
        }
        let mut cursors = starts;
        for &item in slice.iter() {
            let b = bucket_of(key_of(&item));
            let pos = usize::from(cursors[b]);
            scratch[pos] = item;
            cursors[b] = (pos + 1) as u16;
        }
        for (word_idx, mut word) in multi.into_iter().enumerate() {
            while word != 0 {
                let b = (word_idx << 6) | (word.trailing_zeros() as usize);
                word &= word - 1;
                let bucket = &mut scratch[usize::from(starts[b])..usize::from(cursors[b])];
                let blen = bucket.len();
                let mut ordered = true;
                for i in 1..blen {
                    if key_of(&bucket[i - 1]) < key_of(&bucket[i]) {
                        ordered = false;
                        break;
                    }
                }
                if !ordered {
                    if blen <= INSERTION_SORT_MAX {
                        for i in 1..blen {
                            let cur = bucket[i];
                            let ck = key_of(&cur);
                            let mut j = i;
                            while j > 0 && ck > key_of(&bucket[j - 1]) {
                                bucket[j] = bucket[j - 1];
                                j -= 1;
                            }
                            bucket[j] = cur;
                        }
                    } else {
                        bucket.sort_by_key(|b| std::cmp::Reverse(key_of(b)));
                    }
                }
            }
        }
    } else {
        let mut starts = [0usize; OFFER_BUCKETS];
        for item in slice.iter() {
            starts[bucket_of(key_of(item))] += 1;
        }
        let mut acc = 0usize;
        let mut multi = [0u64; 4];
        for b in (0..OFFER_BUCKETS).rev() {
            let count = starts[b];
            starts[b] = acc;
            acc += count;
            if count > 1 {
                multi[b >> 6] |= 1u64 << (b & 63);
            }
        }
        let mut cursors = starts;
        for &item in slice.iter() {
            let b = bucket_of(key_of(&item));
            let pos = cursors[b];
            scratch[pos] = item;
            cursors[b] = pos + 1;
        }
        for (word_idx, mut word) in multi.into_iter().enumerate() {
            while word != 0 {
                let b = (word_idx << 6) | (word.trailing_zeros() as usize);
                word &= word - 1;
                let bucket = &mut scratch[starts[b]..cursors[b]];
                let blen = bucket.len();
                let mut ordered = true;
                for i in 1..blen {
                    if key_of(&bucket[i - 1]) < key_of(&bucket[i]) {
                        ordered = false;
                        break;
                    }
                }
                if !ordered {
                    if blen <= INSERTION_SORT_MAX {
                        for i in 1..blen {
                            let cur = bucket[i];
                            let ck = key_of(&cur);
                            let mut j = i;
                            while j > 0 && ck > key_of(&bucket[j - 1]) {
                                bucket[j] = bucket[j - 1];
                                j -= 1;
                            }
                            bucket[j] = cur;
                        }
                    } else {
                        bucket.sort_by_key(|b| std::cmp::Reverse(key_of(b)));
                    }
                }
            }
        }
    }
    slice.copy_from_slice(scratch);
}

/// Sort enough top buckets of `src` into `dst` so that at least `min_prefix.min(src.len())`
/// leading slots are bit-identical to sorting all of `src` by `(p^alpha DESC, tie ASC)`.
///
/// Returns `written >= min_prefix.min(src.len())`: `dst[..written]` is sorted and
/// power-refined (when `alpha != 1.0`) with zero refinement runs straddling `written`.
#[inline(never)]
pub(super) fn bucket_sort_unit_prefix_into(
    src: &[RankSlot],
    dst: &mut [RankSlot],
    min_prefix: usize,
    alpha: f64,
) -> usize {
    debug_assert_eq!(src.len(), dst.len());
    debug_assert!(alpha.is_finite() && alpha > 0.0);
    let len = src.len();
    let need = min_prefix.min(len);
    if need == 0 {
        return 0;
    }

    // Already non-increasing fast path: copy only the required prefix (extended
    // past any boundary refinement run when `alpha != 1.0`).
    let mut ordered = true;
    let mut prev = src[0].bits;
    for slot in &src[1..] {
        if slot.bits > prev {
            ordered = false;
            break;
        }
        prev = slot.bits;
    }
    if ordered {
        if alpha == 1.0 {
            dst[..need].copy_from_slice(&src[..need]);
            return need;
        }
        let params = PowRefineParams::new(alpha);
        let mut end = need;
        while end < len
            && (src[end - 1].bits == src[end].bits
                || params.needs_refine(src[end - 1].bits, src[end].bits))
        {
            end += 1;
        }
        dst[..end].copy_from_slice(&src[..end]);
        refine_powered_ties_with(&mut dst[..end], alpha, params);
        return end;
    }

    if len <= INSERTION_SORT_MAX || need == len || len > U16_BUCKET_LIMIT {
        bucket_sort_unit_into(src, dst);
        if alpha != 1.0 {
            refine_powered_ties(dst, alpha);
        }
        return len;
    }

    // `starts` initially holds per-bucket counts. As we walk down from bucket
    // `255` to `b_cut`, `starts[b_cut..WIDE_BUCKETS]` is converted in-place to
    // prefix start offsets while `starts[0..b_cut]` keeps its untouched counts
    // for the boundary check and rare fallback.
    let mut starts = [0u16; WIDE_BUCKETS];
    let chunks = src.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        let b0 = unit_bucket_256(c[0].bits);
        let b1 = unit_bucket_256(c[1].bits);
        let b2 = unit_bucket_256(c[2].bits);
        let b3 = unit_bucket_256(c[3].bits);
        starts[b0] += 1;
        starts[b1] += 1;
        starts[b2] += 1;
        starts[b3] += 1;
    }
    for slot in rem {
        starts[unit_bucket_256(slot.bits)] += 1;
    }
    let mut acc = 0u16;
    let mut multi = [0u64; 4];
    let mut b_cut = 0usize;
    for b in (0..WIDE_BUCKETS).rev() {
        let count = starts[b];
        starts[b] = acc;
        acc += count;
        if count > 1 {
            multi[b >> 6] |= 1u64 << (b & 63);
        }
        if usize::from(acc) >= need {
            b_cut = b;
            break;
        }
    }

    let prefix_len = usize::from(acc);
    if b_cut == 0 || prefix_len == len {
        let mut cursors = starts;
        for &slot in src {
            let b = unit_bucket_256(slot.bits);
            let pos = usize::from(cursors[b]);
            dst[pos] = slot;
            cursors[b] = (pos + 1) as u16;
        }
        for (word_idx, mut word) in multi.into_iter().enumerate() {
            while word != 0 {
                let b = (word_idx << 6) | (word.trailing_zeros() as usize);
                word &= word - 1;
                sort_bucket_asc_tie(&mut dst[usize::from(starts[b])..usize::from(cursors[b])]);
            }
        }
        if alpha != 1.0 {
            refine_powered_ties(dst, alpha);
        }
        return len;
    }

    // Strict lower bound on any `bits` that can map to bucket `>= b_cut` under
    // round-to-nearest-even `(val * 255.0 + 2^52)`. Skipped tail slots fail
    // this 1-cycle integer compare without touching FP multiply-add.
    let raw_lo = ((b_cut as f64) - 0.5) / 255.0;
    let min_bits_cut = raw_lo.to_bits().saturating_sub(2);
    let mut cursors = starts;
    for &slot in src {
        if slot.bits >= min_bits_cut {
            let b = unit_bucket_256(slot.bits);
            if b >= b_cut {
                let pos = usize::from(cursors[b]);
                dst[pos] = slot;
                cursors[b] = (pos + 1) as u16;
            }
        }
    }
    for (word_idx, mut word) in multi.into_iter().enumerate() {
        while word != 0 {
            let b = (word_idx << 6) | (word.trailing_zeros() as usize);
            word &= word - 1;
            sort_bucket_asc_tie(&mut dst[usize::from(starts[b])..usize::from(cursors[b])]);
        }
    }
    if alpha == 1.0 {
        return prefix_len;
    }

    // Certify that no `powf` refinement run can cross from the scattered top
    // buckets `[b_cut..=255]` into the highest non-empty skipped bucket
    // `b_below < b_cut`. Because `needs_refine(a, b)` is monotone decreasing in
    // `a` and increasing in `b`, testing the exact minimum element in
    // `dst[..prefix_len]` against a strict upper bound on bucket `b_below` is
    // conservative and exact.
    let mut b_below = b_cut - 1;
    while b_below > 0 && starts[b_below] == 0 {
        b_below -= 1;
    }
    let raw_hi = ((b_below as f64) + 0.5) / 255.0;
    let hi_bound_bits = raw_hi.to_bits().saturating_add(2).min(1.0_f64.to_bits());
    let params = PowRefineParams::new(alpha);
    let cut_min_bits = dst[prefix_len - 1].bits;
    if cut_min_bits > hi_bound_bits && !params.needs_refine(cut_min_bits, hi_bound_bits) {
        refine_powered_ties_with(&mut dst[..prefix_len], alpha, params);
        return prefix_len;
    }

    // Rare boundary/underflow fallback: complete the remaining tail buckets
    // `0..b_cut` into `dst[prefix_len..len]` without redoing the already-sorted
    // top prefix, then run full powered refinement.
    let mut multi_tail = [0u64; 4];
    for b in (0..b_cut).rev() {
        let count = starts[b];
        starts[b] = acc;
        acc += count;
        if count > 1 {
            multi_tail[b >> 6] |= 1u64 << (b & 63);
        }
    }
    cursors[..b_cut].copy_from_slice(&starts[..b_cut]);
    for &slot in src {
        let b = unit_bucket_256(slot.bits);
        if b < b_cut {
            let pos = usize::from(cursors[b]);
            dst[pos] = slot;
            cursors[b] = (pos + 1) as u16;
        }
    }
    for (word_idx, mut word) in multi_tail.into_iter().enumerate() {
        while word != 0 {
            let b = (word_idx << 6) | (word.trailing_zeros() as usize);
            word &= word - 1;
            sort_bucket_asc_tie(&mut dst[usize::from(starts[b])..usize::from(cursors[b])]);
        }
    }
    refine_powered_ties_with(dst, alpha, params);
    len
}

/// Evaluate `p.powf(alpha)` for clamped `p` in `[0.0, 1.0]` and finite
/// `alpha > 0.0`, keeping exact endpoints `0.0 -> 0.0` and `1.0 -> 1.0`.
#[inline]
fn eval_pow_unit(p: f64, alpha: f64) -> f64 {
    if p <= 0.0 {
        0.0
    } else if p >= 1.0 {
        1.0
    } else {
        p.powf(alpha)
    }
}

#[derive(Clone, Copy)]
struct PowRefineParams {
    safe_min_bits: u64,
    use_ulp_fast: bool,
    min_ulp_gap: u64,
    rel_gap: f64,
}

impl PowRefineParams {
    #[inline]
    fn new(alpha: f64) -> Self {
        // Any `p >= safe_min_p` satisfies `p^alpha >= 1e-280`, far above the
        // subnormal threshold (`~2.2e-308`), so `1 ULP(p^alpha) <= EPSILON * p^alpha`.
        let safe_min_p = if alpha <= 1.0 {
            1e-300_f64
        } else {
            1e-280_f64.powf(1.0 / alpha)
        };
        let safe_min_bits = safe_min_p.to_bits();
        // For positive normal IEEE-754 `f64`s `a > b`, every ULP step in the same
        // or adjacent binade has width `>= (EPS / 4) * a`. Thus `a_bits - b_bits >
        // ceil(128 / min(alpha, 1))` guarantees `(a - b) > (32 * EPS / min(alpha, 1)) * a`,
        // i.e., `> 32 ULPs` after `powf`, checked in one integer subtraction with
        // zero floating-point conversion. For extreme `alpha < 1e-12`, fall back to
        // the exact floating-point separation check.
        let ulp_gap_f = (128.0 / alpha.min(1.0)).ceil();
        let use_ulp_fast = ulp_gap_f < ((1u64 << 50) as f64);
        let min_ulp_gap = if use_ulp_fast {
            ulp_gap_f as u64
        } else {
            u64::MAX
        };
        let rel_gap = (32.0 * f64::EPSILON) / alpha.min(1.0);
        Self {
            safe_min_bits,
            use_ulp_fast,
            min_ulp_gap,
            rel_gap,
        }
    }

    // Since `safe_min_p >= 1e-300` has `safe_min_bits > 2^56 >> min_ulp_gap`,
    // `a_bits >= safe_min_bits && b_bits == 0` automatically has
    // `a_bits - b_bits > min_ulp_gap`. Thus the fast check reduces to one
    // branchless bit predicate with zero mispredictions on repeated values.
    #[inline(always)]
    fn needs_refine(self, a_bits: u64, b_bits: u64) -> bool {
        debug_assert!(a_bits >= b_bits);
        let diff = a_bits - b_bits;
        if self.use_ulp_fast {
            (diff != 0) & ((a_bits < self.safe_min_bits) | (diff <= self.min_ulp_gap))
        } else if diff == 0 {
            false
        } else if a_bits < self.safe_min_bits {
            true
        } else if b_bits == 0 {
            false
        } else {
            let p_hi = f64::from_bits(a_bits);
            let p_lo = f64::from_bits(b_bits);
            (p_hi - p_lo) <= p_hi * self.rel_gap
        }
    }
}

/// Refine a slice already sorted by raw clamped `p` (`bits DESC, tie ASC`) so
/// its ordering is bit-identical to sorting by `eval_pow_unit(p, alpha)` for
/// any finite `alpha > 0.0` (`alpha != 1.0`).
///
/// Since `p -> p^alpha` is strictly increasing on `[0, 1]` for `alpha > 0`,
/// raw order can differ from powered order only when two distinct values
/// collapse to the same `f64` (or invert within `libm::pow` rounding noise)
/// after exponentiation. Any adjacent pair separated by more than `32 ULPs`
/// after scaling by `alpha.min(1.0)` above the normal underflow floor is
/// strictly separated under `powf`; only contiguous runs containing a pair
/// that fails this conservative check invoke `powf` and re-sort.
pub(super) fn refine_powered_ties(sorted: &mut [RankSlot], alpha: f64) {
    debug_assert!(alpha.is_finite() && alpha > 0.0 && alpha != 1.0);
    if sorted.len() <= 1 {
        return;
    }
    let params = PowRefineParams::new(alpha);
    refine_powered_ties_with(sorted, alpha, params);
}

fn refine_powered_ties_with(sorted: &mut [RankSlot], alpha: f64, params: PowRefineParams) {
    let len = sorted.len();
    if len <= 1 {
        return;
    }

    let mut min_lo = 0usize;
    let mut i = 0usize;
    while i + 1 < len {
        if !params.needs_refine(sorted[i].bits, sorted[i + 1].bits) {
            i += 1;
            continue;
        }
        // Extend backward over any identical `bits` equal to `sorted[i]`,
        // clamped at `min_lo` so we never cross back into an earlier refined
        // run whose `.bits` already hold powered values rather than raw `p`.
        let mut lo = i;
        while lo > min_lo && sorted[lo - 1].bits == sorted[lo].bits {
            lo -= 1;
        }
        let mut hi = i + 1;
        while hi + 1 < len
            && (sorted[hi].bits == sorted[hi + 1].bits
                || params.needs_refine(sorted[hi].bits, sorted[hi + 1].bits))
        {
            hi += 1;
        }
        for slot in &mut sorted[lo..=hi] {
            slot.bits = eval_pow_unit(f64::from_bits(slot.bits), alpha).to_bits();
        }
        sorted[lo..=hi]
            .sort_unstable_by(|a, b| b.bits.cmp(&a.bits).then_with(|| a.tie.cmp(&b.tie)));
        i = hi + 1;
        min_lo = i;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_sort(probs: &[f64], live: usize, steps: usize, alpha: f64) -> Vec<u32> {
        let mut items = Vec::with_capacity(live * steps);
        for lane in 0..live {
            for depth in 0..steps {
                let p = probs[lane * steps + depth];
                let powered = if alpha == 1.0 {
                    p
                } else {
                    eval_pow_unit(p, alpha)
                };
                items.push(RankSlot {
                    bits: powered.to_bits(),
                    tie: ((depth as u32) << 16) | (lane as u32),
                });
            }
        }
        items.sort_unstable_by(|a, b| b.bits.cmp(&a.bits).then_with(|| a.tie.cmp(&b.tie)));
        items.into_iter().map(|s| s.tie).collect()
    }

    fn fast_sort(probs: &[f64], live: usize, steps: usize, alpha: f64) -> Vec<u32> {
        let total = live * steps;
        let mut src = Vec::with_capacity(total);
        for depth in 0..steps {
            for lane in 0..live {
                src.push(RankSlot {
                    bits: probs[lane * steps + depth].to_bits(),
                    tie: ((depth as u32) << 16) | (lane as u32),
                });
            }
        }
        let mut dst = vec![RankSlot::ZERO; total];
        bucket_sort_unit_into(&src, &mut dst);
        if alpha != 1.0 {
            refine_powered_ties(&mut dst, alpha);
        }
        dst.into_iter().map(|s| s.tie).collect()
    }

    #[test]
    fn bucket_sort_and_refine_match_powf_reference_across_edge_cases() {
        let alphas = [
            1e-12_f64,
            1e-6,
            0.01,
            0.25,
            f64::from(0.6_f32),
            0.999_999,
            1.0,
            1.000_001,
            2.0,
            12.0,
            100.0,
            500.0,
        ];

        // Adversarial 1-ULP near-ties around 1.0, 0.5, bucket boundaries,
        // subnormals, zeros, and identical values.
        let tricky = [
            0.0_f64,
            f64::from_bits(1),
            1e-308,
            1e-290,
            1e-150,
            1e-10,
            1.0 / 63.0,
            f64::from_bits((1.0_f64 / 63.0).to_bits() - 1),
            f64::from_bits((1.0_f64 / 63.0).to_bits() + 1),
            0.5,
            f64::from_bits(0.5_f64.to_bits() - 1),
            f64::from_bits(0.5_f64.to_bits() + 1),
            f64::from_bits(1.0_f64.to_bits() - 3),
            f64::from_bits(1.0_f64.to_bits() - 2),
            f64::from_bits(1.0_f64.to_bits() - 1),
            1.0,
        ];

        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for &(live, steps) in &[(2usize, 7usize), (8, 7), (32, 7), (80, 7)] {
            let total = live * steps;
            // Case 1: adversarial near-ties mixed with ties and subnormals.
            let mut probs = Vec::with_capacity(total);
            for i in 0..total {
                probs.push(tricky[(next_u64() as usize + i) % tricky.len()]);
            }
            for &alpha in &alphas {
                assert_eq!(
                    fast_sort(&probs, live, steps, alpha),
                    reference_sort(&probs, live, steps, alpha),
                    "tricky mismatch for live={live} steps={steps} alpha={alpha}"
                );
            }

            // Case 2: uniform and random non-monotone curves.
            let mut rand_probs = Vec::with_capacity(total);
            for _ in 0..total {
                let u = (next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
                rand_probs.push(u.clamp(0.0, 1.0));
            }
            for &alpha in &alphas {
                assert_eq!(
                    fast_sort(&rand_probs, live, steps, alpha),
                    reference_sort(&rand_probs, live, steps, alpha),
                    "random mismatch for live={live} steps={steps} alpha={alpha}"
                );
            }

            // Case 3: all-identical bucket.
            let same = vec![0.73_f64; total];
            for &alpha in &[0.6_f64, 1.0, 2.0] {
                assert_eq!(
                    fast_sort(&same, live, steps, alpha),
                    reference_sort(&same, live, steps, alpha),
                    "uniform mismatch for live={live} steps={steps} alpha={alpha}"
                );
            }
        }

        // Case 4: consecutive refined runs where the powered value of the first
        // run (`0.5^2 = 0.25`) equals the raw probability of the second run.
        let collision_probs = [
            f64::from_bits(0.5_f64.to_bits() + 1),
            0.5_f64,
            0.25_f64,
            f64::from_bits(0.25_f64.to_bits() - 1),
            0.25_f64,
            0.5_f64,
        ];
        for &alpha in &[0.5_f64, 2.0, 3.0] {
            assert_eq!(
                fast_sort(&collision_probs, 3, 2, alpha),
                reference_sort(&collision_probs, 3, 2, alpha),
                "powered-vs-raw boundary collision mismatch for alpha={alpha}"
            );
        }

        // Case 5: exact 1/127 magic-round bucket boundaries and already-ordered
        // depth-major fast path across both stack (<= 512) and heap (> 512) tiers.
        for total in [33usize, 128, 224, 512, 600] {
            let mut ordered = Vec::with_capacity(total);
            for i in 0..total {
                let b = 127 - (i * 127 / total);
                let p = (b as f64 / 127.0).clamp(0.0, 1.0);
                ordered.push(RankSlot {
                    bits: p.to_bits(),
                    tie: i as u32,
                });
            }
            let mut dst = vec![RankSlot::ZERO; total];
            bucket_sort_unit_into(&ordered, &mut dst);
            assert_eq!(
                dst, ordered,
                "already-ordered fast path mismatch for {total}"
            );

            let mut boundary = Vec::with_capacity(total);
            for i in 0..total {
                let k = (i % 128) as f64;
                let base = (k / 127.0).clamp(0.0, 1.0);
                let p = match i % 3 {
                    0 if base > 0.0 => f64::from_bits(base.to_bits() - 1),
                    1 if base < 1.0 => f64::from_bits(base.to_bits() + 1),
                    _ => base,
                };
                boundary.push(RankSlot {
                    bits: p.to_bits(),
                    tie: i as u32,
                });
            }
            let mut expected = boundary.clone();
            expected.sort_unstable_by(|a, b| b.bits.cmp(&a.bits).then_with(|| a.tie.cmp(&b.tie)));
            bucket_sort_unit_into(&boundary, &mut dst);
            assert_eq!(dst, expected, "1/127 boundary mismatch for {total}");
        }
    }

    #[test]
    fn bucket_sort_prefix_matches_full_reference_across_boundaries_and_extreme_alphas() {
        let alphas = [
            1e-12_f64,
            1e-6,
            0.25,
            f64::from(0.6_f32),
            1.0,
            2.0,
            100.0,
            500.0,
        ];

        // Include exact 255-bucket half-integer boundaries +/- 1 ULP so the
        // `alpha != 1.0` boundary certificate and tail-completion fallback are
        // both exercised.
        let mut seed = 0x517c_c1b7_2722_0a95_u64;
        let mut next_u64 = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            seed
        };

        for &(live, steps) in &[(16usize, 7usize), (64, 7), (128, 7), (256, 7), (512, 7)] {
            let total = live * steps;
            let mut probs = Vec::with_capacity(total);
            for i in 0..total {
                let p = match i % 7 {
                    0 => {
                        let b = (next_u64() % 255) as f64;
                        let edge = ((b + 0.5) / 255.0).clamp(0.0, 1.0);
                        match i % 3 {
                            0 => f64::from_bits(edge.to_bits() - 1),
                            1 => f64::from_bits(edge.to_bits() + 1),
                            _ => edge,
                        }
                    }
                    1 => 0.0,
                    2 => 1.0,
                    3 => 1e-305,
                    _ => ((next_u64() >> 11) as f64 / ((1u64 << 53) as f64)).clamp(0.0, 1.0),
                };
                probs.push(p);
            }
            let mut src = Vec::with_capacity(total);
            for depth in 0..steps {
                for lane in 0..live {
                    src.push(RankSlot {
                        bits: probs[lane * steps + depth].to_bits(),
                        tie: ((depth as u32) << 16) | (lane as u32),
                    });
                }
            }
            let prefixes = [1usize, live / 2, live, (total / 3).max(1), total - 1, total];
            for &alpha in &alphas {
                let expected = reference_sort(&probs, live, steps, alpha);
                for &k in &prefixes {
                    let mut dst = vec![RankSlot::ZERO; total];
                    let written = bucket_sort_unit_prefix_into(&src, &mut dst, k, alpha);
                    assert!(
                        written >= k.min(total) && written <= total,
                        "bad written={written} for k={k} total={total}"
                    );
                    let got: Vec<u32> = dst[..k].iter().map(|s| s.tie).collect();
                    assert_eq!(
                        got,
                        expected[..k],
                        "prefix mismatch live={live} k={k} alpha={alpha}"
                    );
                }
            }
        }

        // Already-ordered slice with 1-ULP powered tie straddling `k`.
        let half = 0.5_f64;
        let ordered = [
            RankSlot {
                bits: half.to_bits() + 2,
                tie: 10,
            },
            RankSlot {
                bits: half.to_bits() + 1,
                tie: 20,
            },
            RankSlot {
                bits: half.to_bits(),
                tie: 30,
            },
            RankSlot {
                bits: half.to_bits() - 1,
                tie: 40,
            },
            RankSlot {
                bits: 0.1_f64.to_bits(),
                tie: 50,
            },
        ];
        for &alpha in &[1e-12_f64, 0.6, 1.0, 500.0] {
            let mut full = ordered.to_vec();
            for slot in &mut full {
                slot.bits = eval_pow_unit(f64::from_bits(slot.bits), alpha).to_bits();
            }
            full.sort_unstable_by(|a, b| b.bits.cmp(&a.bits).then_with(|| a.tie.cmp(&b.tie)));
            for k in 1..=ordered.len() {
                let mut dst = vec![RankSlot::ZERO; ordered.len()];
                let written = bucket_sort_unit_prefix_into(&ordered, &mut dst, k, alpha);
                assert!(written >= k);
                let got: Vec<u32> = dst[..k].iter().map(|s| s.tie).collect();
                let exp: Vec<u32> = full[..k].iter().map(|s| s.tie).collect();
                assert_eq!(got, exp, "ordered boundary mismatch k={k} alpha={alpha}");
            }
        }
    }

    #[test]
    fn secondary_radix_direct_marginals_and_u64_offer_sort_match_reference_bit_for_bit() {
        // 1. Verify `min_bits_cut` lower-bound invariant across all `b_cut = 1..=255`
        //    and secondary 64-bucket radix sort on both exponential tail and dense clusters.
        for b_cut in 1..WIDE_BUCKETS {
            let raw_lo = ((b_cut as f64) - 0.5) / 255.0;
            let min_bits_cut = raw_lo.to_bits().saturating_sub(2);
            assert!(
                unit_bucket_256(min_bits_cut.saturating_sub(1)) < b_cut,
                "min_bits_cut violated for b_cut={b_cut}"
            );
            assert!(
                unit_bucket_256(min_bits_cut) < b_cut,
                "min_bits_cut exact violated for b_cut={b_cut}"
            );
        }

        let mut seed = 0xD15E_A5E5_BEEF_CAFEu64;
        let mut next_u64 = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        // Dense bucket-0 exponential tail (200 slots < 0.002) + dense mid cluster (200 slots).
        for mode in 0..2 {
            let mut slots: Vec<RankSlot> = (0..200u32)
                .map(|tie| {
                    let v = if mode == 0 {
                        let p = 0.05 + ((next_u64() % 35) as f64) / 100.0;
                        p.powi(6 + (next_u64() % 3) as i32)
                    } else {
                        0.800 + ((next_u64() % 1_000) as f64) * 1e-6
                    };
                    RankSlot {
                        bits: (v + 0.0).to_bits(),
                        tie,
                    }
                })
                .collect();
            let mut expected = slots.clone();
            expected.sort_unstable_by(|a, b| b.bits.cmp(&a.bits).then_with(|| a.tie.cmp(&b.tie)));
            sort_bucket_asc_tie(&mut slots);
            assert_eq!(
                slots, expected,
                "large bucket radix sort mismatch mode={mode}"
            );
        }

        // 2. Verify `rank_unit_marginals_direct` matches reference across full & ragged ceilings.
        for &(live, steps, all_full) in &[
            (4usize, 7usize, true),
            (32, 7, false),
            (64, 7, true),
            (128, 7, false),
            (512, 7, true),
        ] {
            let mut marginals = vec![0.0_f64; live * steps];
            let mut base_ceilings = vec![0usize; live];
            for l in 0..live {
                let p = 0.2 + ((next_u64() % 80) as f64) / 100.0;
                base_ceilings[l] = if all_full {
                    steps + 1
                } else {
                    1 + (next_u64() as usize % (steps + 1))
                };
                let mut cur = p;
                for d in 0..steps {
                    marginals[l * steps + d] = if l % 11 == 0 {
                        -0.0
                    } else if l % 13 == 0 {
                        0.0
                    } else {
                        cur
                    };
                    cur *= p;
                }
            }
            let total = live * steps;
            let mut dst = vec![RankSlot::ZERO; total];
            let mut ranked = vec![0u32; total];
            let mut ranked_prefix = vec![0.0_f64; total + 1];
            let n = rank_unit_marginals_direct(
                live,
                steps,
                &base_ceilings,
                &marginals,
                &mut dst,
                &mut ranked,
                &mut ranked_prefix,
            );
            let mut expected: Vec<(u64, u32)> = Vec::new();
            for l in 0..live {
                let lim = base_ceilings[l].saturating_sub(1).min(steps);
                for d in 0..lim {
                    let v = marginals[l * steps + d];
                    let bits = if v == 0.0 { 0u64 } else { v.to_bits() };
                    expected.push((bits, ((d as u32) << 16) | (l as u32)));
                }
            }
            expected.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            assert_eq!(n, expected.len());
            for i in 0..n {
                assert_eq!(ranked[i], expected[i].1, "mismatch at live={live} i={i}");
            }
            let mut acc = 0.0_f64;
            for (i, &(bits, _)) in expected.iter().enumerate() {
                acc += f64::from_bits(bits);
                assert_eq!(ranked_prefix[i + 1].to_bits(), acc.to_bits());
            }
        }

        // 3. Verify `bucket_sort_u64_desc_stable` with ties, forced INF, and all-equal keys.
        const INF: u64 = 0xfff0_0000_0000_0000;
        for case in 0..4usize {
            let n = 512usize;
            let mut items: Vec<(u64, u32)> = (0..n as u32)
                .map(|lane| {
                    let k = match case {
                        0 => {
                            if lane % 17 == 0 {
                                INF
                            } else {
                                0xC050_0000_0000_0000
                            }
                        }
                        1 => {
                            if lane % 23 == 0 {
                                INF
                            } else {
                                0xC050_0000_0000_0000 + ((next_u64() % 100) << 40)
                            }
                        }
                        2 => next_u64() & 0x7FFF_FFFF_FFFF_FFFF,
                        _ => 0x4000_0000_0000_0000 + (next_u64() & 0x00FF_FFFF_FFFF_FFFF),
                    };
                    (k, lane)
                })
                .collect();
            let mut expected = items.clone();
            expected.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut min_fin = u64::MAX;
            let mut max_fin = 0u64;
            for &(k, _) in &items {
                if k != INF {
                    min_fin = min_fin.min(k);
                    max_fin = max_fin.max(k);
                }
            }
            let mut scratch = vec![(0u64, 0u32); n];
            bucket_sort_u64_desc_stable(&mut items, &mut scratch, min_fin, max_fin, INF, |x| x.0);
            assert_eq!(items, expected, "offer sort mismatch case={case}");
        }
    }
}
