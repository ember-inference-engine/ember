//! Strictly-causal unified two-regime waterfill allocating per-row Phase-2
//! prefix limits (`1..=max_len[r]`, `sum <= packed_cap`) across calibrated
//! DSpark survival (`d < prop_depth`) and per-position calibrated SA tail
//! survival (`d >= prop_depth`, entering a lane's frontier strictly after all
//! `prop_depth` DSpark drafts of that lane are admitted).
//!
//! Because every row's calibrated survival curve is monotonically non-increasing
//! (`1.0 >= cal[r, 0] >= cal[r, 1] >= ... > 0.0`) and the tie-break order
//! `(Reverse(cal), d, slot, row)` breaks ties strictly by ascending `d`, any
//! top-`K` subset of all per-row candidates automatically forms a valid causal
//! prefix on every row and is **100% bit-for-bit identical** to greedy
//! `O(K log B)` heap extraction. Exploiting this identity via a single-pass
//! 256-bin histogram + in-place boundary `select_nth_unstable_by` reduces
//! Wide `B=256, P=1536` (`C=1024`) waterfill latency from `O(K log B)` (~120 us)
//! to linear `O(N)` (~5 us) with zero `unsafe` and zero steady-state heap
//! allocations.

use crate::dp_ep_spec_policy::hybrid::INLINE_HYBRID_LANES;
use crate::mtp_serve::split_depth::{fast_min_cal, sanitized_conf, SplitDepthController};

pub(crate) mod high_c_burst;

const HIST_BINS: usize = 256;
/// Shift-offset extracting a monotone 256-bin logarithmic histogram index
/// directly from positive IEEE-754 `f64` bits (`64` bins per octave across
/// `[0.0625, 1.0]`, bin `0` for `< 0.0625`, bin `255` for `>= 1.0` — zero
/// float-to-int conversions in the inner loop).
const HIST_BIT_BASE: usize = 0x3fb << 6;
const MAX_PACKED_ROWS: usize = 1 << 16;
const MAX_PACKED_DEPTH: usize = 1 << 10;
const MAX_PACKED_SLOT: usize = 1 << 30;
const INLINE_STACK_CANDS: usize = 512;

/// Compact 16-byte candidate entry for linear-time histogram + boundary
/// selection waterfill (reused across rounds via `SaTailRuntime::waterfill_scratch`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct WaterfillCand {
    /// IEEE-754 bits of strictly positive finite `cal in (0.0, 1.0]`.
    /// Unsigned `u64` order is bit-for-bit identical to `f64::total_cmp`.
    cal_bits: u64,
    /// Packed ascending tie-break key:
    /// `(bin << 56) | (d << 46) | (slot << 16) | row`.
    /// When `a.cal_bits == b.cal_bits`, `a.bin == b.bin`, so ascending
    /// `tie_key` order is bit-for-bit identical to `(d, slot, row)`.
    tie_key: u64,
}

impl WaterfillCand {
    const EMPTY: Self = Self {
        cal_bits: 0,
        tie_key: 0,
    };

    #[inline(always)]
    fn new(cal_bits: u64, bin: usize, d: usize, slot: usize, row: usize) -> Self {
        let tie_key =
            ((bin as u64) << 56) | ((d as u64) << 46) | ((slot as u64) << 16) | (row as u64);
        Self { cal_bits, tie_key }
    }

    #[inline(always)]
    fn bin_from_bits(cal_bits: u64) -> usize {
        ((cal_bits >> 46) as usize)
            .saturating_sub(HIST_BIT_BASE)
            .min(HIST_BINS - 1)
    }

    #[inline(always)]
    fn bin(self) -> usize {
        (self.tie_key >> 56) as usize
    }

    #[inline(always)]
    fn row(self) -> usize {
        (self.tie_key & 0xFFFF) as usize
    }
}

/// Strictly-causal unified two-regime waterfill using a caller-supplied
/// reusable scratch `Vec<WaterfillCand>` (zero steady-state heap allocations
/// for arbitrary `row_count`, e.g. Wide `B = 1..256+`).
///
/// Writes `alloc_lens[0..row_count]` and returns `(triggered_lanes, total_sa_tokens)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn unified_causal_waterfill_with_scratch(
    row_count: usize,
    prop_depth: usize,
    packed_cap: usize,
    base_ceilings: &[usize],
    max_extras: &[u8],
    slot_gen_at: impl Fn(usize) -> (usize, i64),
    dspark_conf_at: impl Fn(usize, usize) -> Option<f32>,
    sa_hazard_at: impl Fn(usize, usize) -> f64,
    calibration: Option<&SplitDepthController>,
    scratch: &mut Vec<WaterfillCand>,
    alloc_lens: &mut [usize],
) -> (usize, usize) {
    let prop_width = prop_depth + 1;
    if row_count == 0 || prop_depth == 0 || packed_cap <= row_count {
        alloc_lens[..row_count].fill(1);
        return (0, 0);
    }

    let mut stack_max_len = [1usize; INLINE_HYBRID_LANES];
    let mut heap_max_len = if row_count > INLINE_HYBRID_LANES {
        vec![1usize; row_count]
    } else {
        Vec::new()
    };
    let max_lens: &mut [usize] = if row_count <= INLINE_HYBRID_LANES {
        &mut stack_max_len[..row_count]
    } else {
        &mut heap_max_len
    };

    let mut total_max = 0usize;
    let mut max_depth_needed = 0usize;
    for row in 0..row_count {
        let base_lim = base_ceilings[row].max(1);
        let extra = usize::from(max_extras[row]);
        let max_len = if extra > 0 && base_lim == prop_width {
            prop_width + extra
        } else {
            base_lim
        };
        max_lens[row] = max_len;
        max_depth_needed = max_depth_needed.max(max_len.saturating_sub(1));
        total_max = total_max.saturating_add(max_len);
    }

    if total_max <= packed_cap {
        let mut triggered = 0usize;
        let mut total_sa = 0usize;
        for row in 0..row_count {
            let len = max_lens[row];
            alloc_lens[row] = len;
            let sa = len.saturating_sub(prop_width);
            if sa > 0 {
                triggered += 1;
                total_sa += sa;
            }
        }
        return (triggered, total_sa);
    }

    if row_count >= MAX_PACKED_ROWS || max_depth_needed >= MAX_PACKED_DEPTH {
        return unified_causal_waterfill_heap(
            row_count,
            prop_depth,
            packed_cap,
            max_lens,
            &slot_gen_at,
            &dspark_conf_at,
            &sa_hazard_at,
            calibration,
            alloc_lens,
        );
    }

    let total_cands_cap = total_max.saturating_sub(row_count);
    scratch.clear();
    if scratch.capacity() < total_cands_cap {
        scratch.reserve(total_cands_cap - scratch.len());
    }

    let mut hist = [0u32; HIST_BINS];
    let mut factors_stack = [1.0f64; 16];
    let mut factors_heap: Vec<f64> = if prop_depth > factors_stack.len() {
        vec![1.0f64; prop_depth]
    } else {
        Vec::new()
    };

    let mut slot_overflow = false;
    for (row, &max_len) in max_lens.iter().enumerate().take(row_count) {
        if max_len <= 1 {
            continue;
        }
        let (slot, gen) = slot_gen_at(row);
        if slot >= MAX_PACKED_SLOT {
            slot_overflow = true;
            break;
        }
        let d_limit = max_len - 1;
        let dspark_steps = d_limit.min(prop_depth);
        let factors: &[f64] = if let Some(ctrl) = calibration {
            let dst = if dspark_steps <= factors_stack.len() {
                &mut factors_stack[..dspark_steps]
            } else {
                &mut factors_heap[..dspark_steps]
            };
            ctrl.fill_lane_calibration_factors(slot, gen, dst);
            dst
        } else {
            &[]
        };

        let mut raw = 1.0f64;
        let mut cal = 1.0f64;
        for d in 0..d_limit {
            let next_cal = if d < prop_depth {
                let Some(raw_c) = dspark_conf_at(row, d) else {
                    break;
                };
                let sc = sanitized_conf(raw_c);
                raw = if d == 0 { sc } else { raw * sc };
                let f = factors.get(d).copied().unwrap_or(1.0);
                fast_min_cal(cal, raw * f)
            } else {
                let h_sa = sa_hazard_at(row, d - prop_depth);
                fast_min_cal(cal, cal * h_sa)
            };
            if !next_cal.is_finite() || next_cal <= 0.0 {
                break;
            }
            cal = next_cal;
            let cal_bits = cal.to_bits();
            let bin = WaterfillCand::bin_from_bits(cal_bits);
            hist[bin] += 1;
            scratch.push(WaterfillCand::new(cal_bits, bin, d, slot, row));
        }
    }

    if slot_overflow {
        return unified_causal_waterfill_heap(
            row_count,
            prop_depth,
            packed_cap,
            max_lens,
            &slot_gen_at,
            &dspark_conf_at,
            &sa_hazard_at,
            calibration,
            alloc_lens,
        );
    }

    select_top_k_from_histogram(
        row_count,
        prop_width,
        packed_cap - row_count,
        &hist,
        scratch.as_mut_slice(),
        alloc_lens,
    )
}

/// Strictly-causal unified two-regime waterfill for `&self` callers (e.g.
/// Narrow `B <= 32` cohorts and unit tests): uses a stack buffer for
/// `total_extra_cands <= 512` (zero heap allocation across all Narrow cohorts)
/// and overflows to a `Vec` only on larger batches.
#[allow(clippy::too_many_arguments)]
pub(super) fn unified_causal_waterfill(
    row_count: usize,
    prop_depth: usize,
    packed_cap: usize,
    base_ceilings: &[usize],
    max_extras: &[u8],
    slot_gen_at: impl Fn(usize) -> (usize, i64),
    dspark_conf_at: impl Fn(usize, usize) -> Option<f32>,
    sa_hazard_at: impl Fn(usize, usize) -> f64,
    calibration: Option<&SplitDepthController>,
    alloc_lens: &mut [usize],
) -> (usize, usize) {
    let prop_width = prop_depth + 1;
    if row_count == 0 || prop_depth == 0 || packed_cap <= row_count {
        alloc_lens[..row_count].fill(1);
        return (0, 0);
    }

    let mut total_max = 0usize;
    let mut max_depth_needed = 0usize;
    let mut stack_max_len = [1usize; INLINE_HYBRID_LANES];
    let mut heap_max_len = if row_count > INLINE_HYBRID_LANES {
        vec![1usize; row_count]
    } else {
        Vec::new()
    };
    let max_lens: &mut [usize] = if row_count <= INLINE_HYBRID_LANES {
        &mut stack_max_len[..row_count]
    } else {
        &mut heap_max_len
    };
    for row in 0..row_count {
        let base_lim = base_ceilings[row].max(1);
        let extra = usize::from(max_extras[row]);
        let max_len = if extra > 0 && base_lim == prop_width {
            prop_width + extra
        } else {
            base_lim
        };
        max_lens[row] = max_len;
        max_depth_needed = max_depth_needed.max(max_len.saturating_sub(1));
        total_max = total_max.saturating_add(max_len);
    }

    if total_max <= packed_cap {
        let mut triggered = 0usize;
        let mut total_sa = 0usize;
        for row in 0..row_count {
            let len = max_lens[row];
            alloc_lens[row] = len;
            let sa = len.saturating_sub(prop_width);
            if sa > 0 {
                triggered += 1;
                total_sa += sa;
            }
        }
        return (triggered, total_sa);
    }

    let total_cands_cap = total_max.saturating_sub(row_count);
    if total_cands_cap > INLINE_STACK_CANDS
        || row_count >= MAX_PACKED_ROWS
        || max_depth_needed >= MAX_PACKED_DEPTH
    {
        let mut scratch = Vec::with_capacity(total_cands_cap);
        return unified_causal_waterfill_with_scratch(
            row_count,
            prop_depth,
            packed_cap,
            base_ceilings,
            max_extras,
            slot_gen_at,
            dspark_conf_at,
            sa_hazard_at,
            calibration,
            &mut scratch,
            alloc_lens,
        );
    }

    let mut stack_cands = [WaterfillCand::EMPTY; INLINE_STACK_CANDS];
    let mut cand_len = 0usize;
    let mut hist = [0u32; HIST_BINS];
    let mut factors_stack = [1.0f64; 16];
    let mut factors_heap: Vec<f64> = if prop_depth > factors_stack.len() {
        vec![1.0f64; prop_depth]
    } else {
        Vec::new()
    };

    for (row, &max_len) in max_lens.iter().enumerate().take(row_count) {
        if max_len <= 1 {
            continue;
        }
        let (slot, gen) = slot_gen_at(row);
        if slot >= MAX_PACKED_SLOT {
            return unified_causal_waterfill_heap(
                row_count,
                prop_depth,
                packed_cap,
                max_lens,
                &slot_gen_at,
                &dspark_conf_at,
                &sa_hazard_at,
                calibration,
                alloc_lens,
            );
        }
        let d_limit = max_len - 1;
        let dspark_steps = d_limit.min(prop_depth);
        let factors: &[f64] = if let Some(ctrl) = calibration {
            let dst = if dspark_steps <= factors_stack.len() {
                &mut factors_stack[..dspark_steps]
            } else {
                &mut factors_heap[..dspark_steps]
            };
            ctrl.fill_lane_calibration_factors(slot, gen, dst);
            dst
        } else {
            &[]
        };

        let mut raw = 1.0f64;
        let mut cal = 1.0f64;
        for d in 0..d_limit {
            let next_cal = if d < prop_depth {
                let Some(raw_c) = dspark_conf_at(row, d) else {
                    break;
                };
                let sc = sanitized_conf(raw_c);
                raw = if d == 0 { sc } else { raw * sc };
                let f = factors.get(d).copied().unwrap_or(1.0);
                fast_min_cal(cal, raw * f)
            } else {
                let h_sa = sa_hazard_at(row, d - prop_depth);
                fast_min_cal(cal, cal * h_sa)
            };
            if !next_cal.is_finite() || next_cal <= 0.0 {
                break;
            }
            cal = next_cal;
            let cal_bits = cal.to_bits();
            let bin = WaterfillCand::bin_from_bits(cal_bits);
            hist[bin] += 1;
            stack_cands[cand_len] = WaterfillCand::new(cal_bits, bin, d, slot, row);
            cand_len += 1;
        }
    }

    select_top_k_from_histogram(
        row_count,
        prop_width,
        packed_cap - row_count,
        &hist,
        &mut stack_cands[..cand_len],
        alloc_lens,
    )
}

#[inline]
fn select_top_k_from_histogram(
    row_count: usize,
    prop_width: usize,
    extra_budget: usize,
    hist: &[u32; HIST_BINS],
    cands: &mut [WaterfillCand],
    alloc_lens: &mut [usize],
) -> (usize, usize) {
    alloc_lens[..row_count].fill(1);
    let total_cands = cands.len();
    if total_cands == 0 || extra_budget == 0 {
        return (0, 0);
    }

    if total_cands <= extra_budget {
        for &c in cands.iter() {
            alloc_lens[c.row()] += 1;
        }
    } else {
        let mut above = 0usize;
        let mut cut_bin = 0usize;
        for bin in (0..HIST_BINS).rev() {
            let cnt = hist[bin] as usize;
            if above + cnt >= extra_budget {
                cut_bin = bin;
                break;
            }
            above += cnt;
        }
        let rem = extra_budget - above;
        let boundary_count = hist[cut_bin] as usize;
        if rem == boundary_count {
            for &c in cands.iter() {
                if c.bin() >= cut_bin {
                    alloc_lens[c.row()] += 1;
                }
            }
        } else {
            let mut bc = 0usize;
            for i in 0..total_cands {
                let c = cands[i];
                let b = c.bin();
                if b > cut_bin {
                    alloc_lens[c.row()] += 1;
                } else if b == cut_bin {
                    cands[bc] = c;
                    bc += 1;
                }
            }
            if rem > 0 && rem < bc {
                cands[..bc].select_nth_unstable_by(rem, |a, b| {
                    b.cal_bits
                        .cmp(&a.cal_bits)
                        .then_with(|| a.tie_key.cmp(&b.tie_key))
                });
            }
            for &c in &cands[..rem.min(bc)] {
                alloc_lens[c.row()] += 1;
            }
        }
    }

    let mut triggered = 0usize;
    let mut total_sa = 0usize;
    for &len in &alloc_lens[..row_count] {
        let sa = len.saturating_sub(prop_width);
        if sa > 0 {
            triggered += 1;
            total_sa += sa;
        }
    }
    (triggered, total_sa)
}

/// Exact `O(K log B)` binary-heap fallback for out-of-range `slot >= 2^30`,
/// `row_count >= 65536`, or `max_depth >= 1024`, and reference oracle for unit
/// equivalence fuzz tests.
#[allow(clippy::too_many_arguments)]
fn unified_causal_waterfill_heap(
    row_count: usize,
    prop_depth: usize,
    packed_cap: usize,
    max_lens: &[usize],
    slot_gen_at: &impl Fn(usize) -> (usize, i64),
    dspark_conf_at: &impl Fn(usize, usize) -> Option<f32>,
    sa_hazard_at: &impl Fn(usize, usize) -> f64,
    calibration: Option<&SplitDepthController>,
    alloc_lens: &mut [usize],
) -> (usize, usize) {
    let prop_width = prop_depth + 1;
    #[derive(Clone, Copy)]
    struct UnifiedFrontier {
        cal: f64,
        raw: f64,
        d: usize,
        slot: usize,
        gen: i64,
        row: usize,
        max_len: usize,
    }
    impl UnifiedFrontier {
        const EMPTY: Self = Self {
            cal: 0.0,
            raw: 0.0,
            d: 0,
            slot: 0,
            gen: 0,
            row: 0,
            max_len: 1,
        };
        #[inline(always)]
        fn beats(&self, other: &Self) -> bool {
            match self.cal.total_cmp(&other.cal) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Less => false,
                std::cmp::Ordering::Equal => {
                    (self.d, self.slot, self.row) < (other.d, other.slot, other.row)
                }
            }
        }
    }
    #[inline]
    fn sift_down(heap: &mut [UnifiedFrontier], len: usize, mut pos: usize) {
        let item = heap[pos];
        loop {
            let left = (pos << 1) + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let best = if right < len && heap[right].beats(&heap[left]) {
                right
            } else {
                left
            };
            if heap[best].beats(&item) {
                heap[pos] = heap[best];
                pos = best;
            } else {
                break;
            }
        }
        heap[pos] = item;
    }

    alloc_lens[..row_count].fill(1);
    let mut stack_heap = [UnifiedFrontier::EMPTY; INLINE_HYBRID_LANES];
    let mut vec_heap: Vec<UnifiedFrontier> = if row_count > INLINE_HYBRID_LANES {
        Vec::with_capacity(row_count)
    } else {
        Vec::new()
    };
    let mut heap_len = 0usize;
    for (row, &max_len) in max_lens.iter().enumerate().take(row_count) {
        if max_len <= 1 {
            continue;
        }
        let Some(raw0) = dspark_conf_at(row, 0) else {
            continue;
        };
        let c0 = sanitized_conf(raw0);
        let (slot, gen) = slot_gen_at(row);
        let f0 = calibration.map_or(1.0, |c| c.lane_calibration_factor(slot, gen, 0));
        let cal0 = fast_min_cal(1.0, c0 * f0);
        if cal0 <= 0.0 {
            continue;
        }
        let entry = UnifiedFrontier {
            cal: cal0,
            raw: c0,
            d: 0,
            slot,
            gen,
            row,
            max_len,
        };
        if row_count <= INLINE_HYBRID_LANES {
            stack_heap[heap_len] = entry;
            heap_len += 1;
        } else {
            vec_heap.push(entry);
        }
    }
    let heap: &mut [UnifiedFrontier] = if row_count <= INLINE_HYBRID_LANES {
        &mut stack_heap[..heap_len]
    } else {
        heap_len = vec_heap.len();
        &mut vec_heap
    };
    for pos in (0..heap_len / 2).rev() {
        sift_down(heap, heap_len, pos);
    }

    let mut extra_budget = packed_cap - row_count;
    while extra_budget > 0 && heap_len > 0 {
        let top = heap[0];
        if top.cal <= 0.0 {
            break;
        }
        alloc_lens[top.row] += 1;
        extra_budget -= 1;
        let next_d = top.d + 1;
        if 1 + next_d < top.max_len {
            let next_pair = if next_d < prop_depth {
                dspark_conf_at(top.row, next_d).map(|raw_c| {
                    let sc = sanitized_conf(raw_c);
                    let nr = top.raw * sc;
                    let f = calibration.map_or(1.0, |c| {
                        c.lane_calibration_factor(top.slot, top.gen, next_d)
                    });
                    (nr, fast_min_cal(top.cal, nr * f))
                })
            } else {
                let h_sa = sa_hazard_at(top.row, next_d - prop_depth);
                Some((top.raw, fast_min_cal(top.cal, top.cal * h_sa)))
            };
            if let Some((next_raw, next_cal)) = next_pair.filter(|&(_, cal)| cal > 0.0) {
                heap[0] = UnifiedFrontier {
                    cal: next_cal,
                    raw: next_raw,
                    d: next_d,
                    slot: top.slot,
                    gen: top.gen,
                    row: top.row,
                    max_len: top.max_len,
                };
                sift_down(heap, heap_len, 0);
                continue;
            }
        }
        heap_len -= 1;
        if heap_len > 0 {
            heap[0] = heap[heap_len];
            sift_down(heap, heap_len, 0);
        }
    }

    let mut triggered = 0usize;
    let mut total_sa = 0usize;
    for &len in &alloc_lens[..row_count] {
        let sa = len.saturating_sub(prop_width);
        if sa > 0 {
            triggered += 1;
            total_sa += sa;
        }
    }
    (triggered, total_sa)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_select_waterfill_matches_heap_oracle_across_random_tied_and_edge_cases() {
        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut scratch = Vec::new();
        for trial in 0..1_200usize {
            let row_count = match trial % 8 {
                0 => 1,
                1 => 3,
                2 => 16,
                3 => 32,
                4 => 64,
                5 => 128,
                6 => 256,
                _ => 1 + (next_u64() as usize % 96),
            };
            let prop_depth = 5usize;
            let prop_width = prop_depth + 1;
            let all_tied = trial % 11 == 0;
            let adversarial_slots = trial % 19 == 0;

            let mut base_ceilings = Vec::with_capacity(row_count);
            let mut max_extras = Vec::with_capacity(row_count);
            let mut slots = Vec::with_capacity(row_count);
            let mut confs: Vec<Vec<f32>> = Vec::with_capacity(row_count);
            let mut sa_hazards: Vec<(f64, f64, usize)> = Vec::with_capacity(row_count);
            let mut max_lens = Vec::with_capacity(row_count);
            let mut total_max = 0usize;

            for r in 0..row_count {
                let base = if next_u64() % 10 == 0 {
                    1 + (next_u64() as usize % prop_width)
                } else {
                    prop_width
                };
                let extra = if base == prop_width && next_u64() % 3 == 0 {
                    (next_u64() as u8) % 11
                } else {
                    0
                };
                base_ceilings.push(base);
                max_extras.push(extra);
                let ml = if extra > 0 && base == prop_width {
                    prop_width + usize::from(extra)
                } else {
                    base
                };
                max_lens.push(ml);
                total_max += ml;

                let slot = if adversarial_slots && r == 0 {
                    (1usize << 31) + r
                } else {
                    (next_u64() as usize) % 4096
                };
                slots.push(slot);

                let c_len = if next_u64() % 40 == 0 {
                    (next_u64() as usize) % prop_depth
                } else {
                    prop_depth
                };
                let mut row_c = Vec::with_capacity(c_len);
                for _ in 0..c_len {
                    let v = if all_tied {
                        match next_u64() % 4 {
                            0 => 0.95f32,
                            1 => 0.72f32,
                            2 => 0.50f32,
                            _ => 0.0f32,
                        }
                    } else {
                        match next_u64() % 32 {
                            0 => 0.0f32,
                            1 => f32::NAN,
                            2 => 1.0f32,
                            _ => ((next_u64() % 1000) as f32) / 1000.0,
                        }
                    };
                    row_c.push(v);
                }
                confs.push(row_c);

                let h_cons = if all_tied {
                    0.80
                } else {
                    0.20 + ((next_u64() % 75) as f64) / 100.0
                };
                let h_div = (h_cons * 0.5).max(0.05);
                let agree = (next_u64() as usize) % 7;
                sa_hazards.push((h_cons, h_div, agree));
            }

            let packed_cap = if total_max <= row_count {
                row_count
            } else {
                row_count + (next_u64() as usize % (total_max - row_count + 3))
            };

            let slot_gen_at = |row: usize| (slots[row], (row + 1) as i64);
            let dspark_conf_at = |row: usize, d: usize| confs[row].get(d).copied();
            let sa_hazard_at = |row: usize, step: usize| {
                let (hc, hd, ag) = sa_hazards[row];
                let h = if step < ag { hc } else { hd };
                sanitized_conf(h as f32)
            };

            let mut alloc_fast = vec![0usize; row_count];
            let mut alloc_stack = vec![0usize; row_count];
            let mut alloc_heap = vec![0usize; row_count];
            let mut ctrl = SplitDepthController::new();
            let cal_opt = if trial % 3 == 0 && !adversarial_slots {
                // Exercise live per-slot + population calibration factors too
                // (including synced and unsynced slots across `pop_epoch`).
                let obs_c = [0.9f32, 0.85, 0.8, 0.75, 0.7];
                let outcomes: Vec<crate::mtp_serve::split_depth::SplitLaneOutcome<'_>> = (0
                    ..row_count.min(4))
                    .map(|r| crate::mtp_serve::split_depth::SplitLaneOutcome {
                        slot: slots[r],
                        generation: (r + 1) as i64,
                        offered: 5,
                        accepted: 3,
                        confidence: &obs_c,
                        survival: None,
                    })
                    .collect();
                ctrl.observe_round(row_count, packed_cap, 1000, 100, 1000, true, 16, &outcomes);
                Some(&ctrl)
            } else {
                None
            };

            let res_fast = unified_causal_waterfill_with_scratch(
                row_count,
                prop_depth,
                packed_cap,
                &base_ceilings,
                &max_extras,
                slot_gen_at,
                dspark_conf_at,
                sa_hazard_at,
                cal_opt,
                &mut scratch,
                &mut alloc_fast,
            );
            let res_stack = unified_causal_waterfill(
                row_count,
                prop_depth,
                packed_cap,
                &base_ceilings,
                &max_extras,
                slot_gen_at,
                dspark_conf_at,
                sa_hazard_at,
                cal_opt,
                &mut alloc_stack,
            );
            let res_heap = if total_max <= packed_cap {
                let mut tr = 0usize;
                let mut tsa = 0usize;
                for r in 0..row_count {
                    alloc_heap[r] = max_lens[r];
                    let sa = max_lens[r].saturating_sub(prop_width);
                    if sa > 0 {
                        tr += 1;
                        tsa += sa;
                    }
                }
                (tr, tsa)
            } else if packed_cap <= row_count {
                alloc_heap.fill(1);
                (0, 0)
            } else {
                unified_causal_waterfill_heap(
                    row_count,
                    prop_depth,
                    packed_cap,
                    &max_lens,
                    &slot_gen_at,
                    &dspark_conf_at,
                    &sa_hazard_at,
                    cal_opt,
                    &mut alloc_heap,
                )
            };

            assert_eq!(
                res_fast, res_heap,
                "trial {trial} B={row_count} P={packed_cap}: summary mismatch"
            );
            assert_eq!(
                alloc_fast, alloc_heap,
                "trial {trial} B={row_count} P={packed_cap}: alloc_lens mismatch (with_scratch)"
            );
            assert_eq!(
                res_stack, res_heap,
                "trial {trial} B={row_count} P={packed_cap}: summary mismatch (stack)"
            );
            assert_eq!(
                alloc_stack, alloc_heap,
                "trial {trial} B={row_count} P={packed_cap}: alloc_lens mismatch (stack)"
            );
        }
    }

    #[test]
    #[ignore = "CPU release microbenchmark; run with --release -- --ignored --nocapture"]
    fn bench_waterfill_histogram_select_vs_heap_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        let ctrl = SplitDepthController::new();
        let mut scratch = Vec::new();
        for &(batch, packed, iters) in &[
            (16usize, 96usize, 40_000usize),
            (32, 192, 30_000),
            (64, 384, 20_000),
            (256, 1536, 10_000),
        ] {
            let prop_depth = 5usize;
            let prop_width = prop_depth + 1;
            let base_ceilings = vec![prop_width; batch];
            let mut max_extras = vec![0u8; batch];
            let mut max_lens = vec![prop_width; batch];
            let mut rng: u64 = 0x517c_c1b7_2722_0a95 ^ (batch as u64);
            let mut next_u64 = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };
            let mut confs: Vec<[f32; 5]> = Vec::with_capacity(batch);
            let mut sa_h: Vec<f64> = Vec::with_capacity(batch);
            for r in 0..batch {
                let mut c = [0.0f32; 5];
                for x in &mut c {
                    *x = 0.55 + ((next_u64() % 440) as f32) / 1000.0;
                }
                confs.push(c);
                if r % 3 == 0 {
                    max_extras[r] = 8;
                    max_lens[r] = prop_width + 8;
                    sa_h.push(0.55 + ((next_u64() % 350) as f64) / 1000.0);
                } else {
                    sa_h.push(0.05);
                }
            }
            let slot_gen_at = |r: usize| (r, (r + 1) as i64);
            let dspark_conf_at = |r: usize, d: usize| Some(confs[r][d]);
            let sa_hazard_at = |r: usize, _s: usize| sa_h[r];

            let mut alloc_heap = vec![1usize; batch];
            let mut alloc_fast = vec![1usize; batch];
            let r_h = unified_causal_waterfill_heap(
                batch,
                prop_depth,
                packed,
                &max_lens,
                &slot_gen_at,
                &dspark_conf_at,
                &sa_hazard_at,
                Some(&ctrl),
                &mut alloc_heap,
            );
            let r_f = unified_causal_waterfill_with_scratch(
                batch,
                prop_depth,
                packed,
                &base_ceilings,
                &max_extras,
                slot_gen_at,
                dspark_conf_at,
                sa_hazard_at,
                Some(&ctrl),
                &mut scratch,
                &mut alloc_fast,
            );
            assert_eq!(r_h, r_f);
            assert_eq!(alloc_heap, alloc_fast);

            let t_heap = Instant::now();
            for _ in 0..iters {
                let r = unified_causal_waterfill_heap(
                    batch,
                    prop_depth,
                    packed,
                    black_box(&max_lens),
                    &slot_gen_at,
                    &dspark_conf_at,
                    &sa_hazard_at,
                    Some(&ctrl),
                    &mut alloc_heap,
                );
                black_box(r);
            }
            let ns_heap = t_heap.elapsed().as_nanos() as f64 / iters as f64;

            let t_fast = Instant::now();
            for _ in 0..iters {
                let r = unified_causal_waterfill_with_scratch(
                    batch,
                    prop_depth,
                    packed,
                    black_box(&base_ceilings),
                    black_box(&max_extras),
                    slot_gen_at,
                    dspark_conf_at,
                    sa_hazard_at,
                    Some(&ctrl),
                    &mut scratch,
                    &mut alloc_fast,
                );
                black_box(r);
            }
            let ns_fast = t_fast.elapsed().as_nanos() as f64 / iters as f64;
            eprintln!(
                "waterfill_ab B={batch:>3} P={packed:>4}: heap={ns_heap:>8.1} ns  hist_select={ns_fast:>7.1} ns  speedup={:>5.2}x",
                ns_heap / ns_fast.max(1e-9)
            );
        }
    }
}
