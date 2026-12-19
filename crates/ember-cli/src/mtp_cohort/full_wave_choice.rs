//! Pick one full-wave packed launch for the wide cohort family.
//!
//! A full wave covers every live lane in a single packed group. The legal
//! catalogue is restricted to the smallest batch that can hold the cohort;
//! within it the rows of the tightest-batch rungs are allocated by confidence,
//! cold rungs are learned before any of them is priced, and a measured rung
//! must beat the dense cover to keep the wave.
//!
//! This is Ember's production full-wave choice. It is a complete, allocation-
//! free sweep at a fixed wave width: every candidate operates on stack arrays
//! and only the selected plan's two vectors are allocated. The selector ranks
//! a rung by the plain token count its row allocation delivers divided by the
//! fresh median wall of the whole launch, not by a per-lane score.

use std::cell::RefCell;

use super::mask::{LaneMask, INLINE_WAVE_LANES};
use super::rank_sort::{self, RankSlot};
use super::round::{
    Group, GroupKind, WaveInput, WaveLane, WavePlan, WaveShape, MAX_DEPTHS, MAX_WAVE_LANES,
};

/// The most marginal draft slots one lane can offer (`MAX_WIDTH - 1`).
const MAX_STEPS: usize = MAX_DEPTHS;

/// Cumulative clamped plain probabilities (`lane * steps + depth`) and
/// wave-level upper bounds shared across every candidate shape.
struct FlatTables<'a> {
    live: usize,
    steps: usize,
    alpha: f64,
    max_lane_ceiling: usize,
    forecast_plain: &'a [f64],
    survival_plain: &'a [f64],
    forecast_max_plain: f64,
    survival_max_plain: f64,
    forecast_max_prob: f64,
    survival_max_prob: f64,
}

impl<'a> FlatTables<'a> {
    #[inline]
    fn plain(&self, lane: usize, device_prefix: bool) -> &[f64] {
        let base = lane * self.steps;
        let buf = if device_prefix {
            self.forecast_plain
        } else {
            self.survival_plain
        };
        &buf[base..base + self.steps]
    }

    #[inline]
    fn max_plain(&self, device_prefix: bool) -> f64 {
        if device_prefix {
            self.forecast_max_plain
        } else {
            self.survival_max_plain
        }
    }

    #[inline]
    fn max_prob(&self, device_prefix: bool) -> f64 {
        if device_prefix {
            self.forecast_max_prob
        } else {
            self.survival_max_prob
        }
    }
}

/// The two curve-family orders a rung may need. Each is built on the first
/// binding rung that reads it; a nonbinding family never pays for a sort.
struct Ranked<'a> {
    forecast_buf: &'a mut [RankSlot],
    survival_buf: &'a mut [RankSlot],
    src_buf: Option<&'a mut [RankSlot]>,
    shapes: &'a [WaveShape],
    indices: &'a [usize],
    forecast_len: usize,
    survival_len: usize,
    forecast_ready: bool,
    survival_ready: bool,
}

impl<'a> Ranked<'a> {
    fn new(
        forecast_buf: &'a mut [RankSlot],
        survival_buf: &'a mut [RankSlot],
        src_buf: Option<&'a mut [RankSlot]>,
        shapes: &'a [WaveShape],
        indices: &'a [usize],
    ) -> Self {
        Self {
            forecast_buf,
            survival_buf,
            src_buf,
            shapes,
            indices,
            forecast_len: 0,
            survival_len: 0,
            forecast_ready: false,
            survival_ready: false,
        }
    }

    /// Computes an upper bound on how many leading sorted `(lane, depth)` slots
    /// any binding candidate shape in `indices` with `shape.device_prefix ==
    /// device_prefix` can consume during `Layout::fill`.
    ///
    /// Precondition: every matching candidate in `indices` satisfies
    /// `shape.width <= steps + 1` (enforced by `choose`, which sets `steps =
    /// max(shape.width - 1)` across the tightest batch capped at
    /// `MAX_STEPS`). That invariant ensures `sum_cap_all >= max_rows` and
    /// `live * shape.width >= max_rows`, so both non-binding skip checks below
    /// are exact.
    #[inline(never)]
    fn wide_need_prefix(
        lanes: &[WaveLane<'_>],
        shapes: &[WaveShape],
        indices: &[usize],
        steps: usize,
        device_prefix: bool,
    ) -> usize {
        let live = lanes.len();
        let total = live * steps;
        let max_width = steps.saturating_add(1);
        let mut sum_cap_all = 0usize;
        for lane in lanes {
            sum_cap_all = sum_cap_all.saturating_add(lane.ceiling.min(max_width));
        }
        let mut max_extra = 0usize;
        let mut min_cap = usize::MAX;
        for &index in indices {
            let shape = &shapes[index];
            if shape.device_prefix != device_prefix {
                continue;
            }
            debug_assert!(
                shape.width <= max_width,
                "wide_need_prefix requires shape.width ({}) <= steps + 1 ({max_width})",
                shape.width
            );
            if shape.packed >= sum_cap_all || shape.packed >= live.saturating_mul(shape.width) {
                continue;
            }
            max_extra = max_extra.max(shape.packed.saturating_sub(live));
            min_cap = min_cap.min(shape.width.min(shape.packed));
        }
        if max_extra == 0 {
            return total;
        }
        let mut ineligible = 0usize;
        for lane in lanes {
            let legal_depths = lane.ceiling.min(min_cap).saturating_sub(1);
            ineligible += steps.saturating_sub(legal_depths);
        }
        max_extra.saturating_add(ineligible).min(total)
    }

    fn order(
        &mut self,
        lanes: &[WaveLane<'_>],
        tables: &FlatTables<'_>,
        device_prefix: bool,
    ) -> &[RankSlot] {
        let live = tables.live;
        let total = live * tables.steps;
        let (buf, len_slot, ready) = if device_prefix {
            (
                &mut self.forecast_buf[..total],
                &mut self.forecast_len,
                &mut self.forecast_ready,
            )
        } else {
            (
                &mut self.survival_buf[..total],
                &mut self.survival_len,
                &mut self.survival_ready,
            )
        };
        if !*ready {
            if tables.alpha == 0.0 {
                // `alpha == 0` maps `p > 0` to `1.0` and `p <= 0` to `0.0`:
                // a single depth-major two-ended partition produces the exact
                // `(bits DESC, tie ASC)` order in O(N) with zero sorting.
                let mut head = 0usize;
                let mut tail = total;
                for depth in 0..tables.steps {
                    let depth_hi = (depth as u32) << 16;
                    for (lane, entry) in lanes.iter().enumerate() {
                        let src = if device_prefix {
                            entry.forecast
                        } else {
                            entry.survival
                        };
                        let probability = plain_probability(src, depth);
                        let tie = depth_hi | (lane as u32);
                        if probability > 0.0 {
                            buf[head] = RankSlot {
                                bits: 1.0_f64.to_bits(),
                                tie,
                            };
                            head += 1;
                        } else {
                            tail -= 1;
                            buf[tail] = RankSlot { bits: 0, tie };
                        }
                    }
                }
                buf[tail..total].reverse();
                *len_slot = total;
            } else if total <= 32 {
                // Small waves (e.g. live=4, total=28) are already nearly sorted
                // in depth-major order: fill and sort directly in `buf` with
                // zero auxiliary stack arrays.
                let mut cursor = 0usize;
                for depth in 0..tables.steps {
                    let depth_hi = (depth as u32) << 16;
                    for (lane, entry) in lanes.iter().enumerate() {
                        let curve = if device_prefix {
                            entry.forecast
                        } else {
                            entry.survival
                        };
                        let probability = plain_probability(curve, depth);
                        buf[cursor] = RankSlot {
                            bits: probability.to_bits(),
                            tie: depth_hi | (lane as u32),
                        };
                        cursor += 1;
                    }
                }
                rank_sort::sort_bucket_asc_tie(buf);
                if tables.alpha != 1.0 {
                    rank_sort::refine_powered_ties(buf, tables.alpha);
                }
                *len_slot = total;
            } else if total <= 448 {
                // Inline waves (`live <= 64`, `total <= 448`): keep the exact
                // sequential depth-major 128-bucket stack sort with zero extra
                // prefix-bound overhead.
                let fill_and_sort = |src_slots: &mut [RankSlot], dst: &mut [RankSlot]| {
                    let mut cursor = 0usize;
                    for depth in 0..tables.steps {
                        let depth_hi = (depth as u32) << 16;
                        for (lane, entry) in lanes.iter().enumerate() {
                            let curve = if device_prefix {
                                entry.forecast
                            } else {
                                entry.survival
                            };
                            let probability = plain_probability(curve, depth);
                            src_slots[cursor] = RankSlot {
                                bits: probability.to_bits(),
                                tie: depth_hi | (lane as u32),
                            };
                            cursor += 1;
                        }
                    }
                    rank_sort::bucket_sort_unit_into(&src_slots[..total], dst);
                    if tables.alpha != 1.0 {
                        rank_sort::refine_powered_ties(dst, tables.alpha);
                    }
                };
                if total <= 64 {
                    let mut src_slots = [RankSlot::ZERO; 64];
                    fill_and_sort(&mut src_slots, buf);
                } else if total <= 128 {
                    let mut src_slots = [RankSlot::ZERO; 128];
                    fill_and_sort(&mut src_slots, buf);
                } else if total <= 256 {
                    let mut src_slots = [RankSlot::ZERO; 256];
                    fill_and_sort(&mut src_slots, buf);
                } else {
                    let mut src_slots = [RankSlot::ZERO; 448];
                    fill_and_sort(&mut src_slots, buf);
                }
                *len_slot = total;
            } else {
                // Wide waves (`total > 448`, e.g. C512-C2048): reuse TLS
                // `src_buf`, derive the exact tightest-batch prefix bound
                // lazily, and scatter/sort/refine only top buckets covering
                // `need_prefix`.
                let need_prefix = Self::wide_need_prefix(
                    lanes,
                    self.shapes,
                    self.indices,
                    tables.steps,
                    device_prefix,
                );
                let fill_and_sort = |src_slots: &mut [RankSlot], dst: &mut [RankSlot]| -> usize {
                    let mut cursor = 0usize;
                    for depth in 0..tables.steps {
                        let depth_hi = (depth as u32) << 16;
                        for (lane, entry) in lanes.iter().enumerate() {
                            let curve = if device_prefix {
                                entry.forecast
                            } else {
                                entry.survival
                            };
                            let probability = plain_probability(curve, depth);
                            src_slots[cursor] = RankSlot {
                                bits: probability.to_bits(),
                                tie: depth_hi | (lane as u32),
                            };
                            cursor += 1;
                        }
                    }
                    rank_sort::bucket_sort_unit_prefix_into(
                        &src_slots[..total],
                        dst,
                        need_prefix,
                        tables.alpha,
                    )
                };
                *len_slot = if let Some(src_slots) = self.src_buf.as_deref_mut() {
                    fill_and_sort(&mut src_slots[..total], buf)
                } else {
                    let mut src_slots = vec![RankSlot::ZERO; total];
                    fill_and_sort(&mut src_slots, buf)
                };
            }
            *ready = true;
        }
        &buf[..*len_slot]
    }
}

/// The row allocation one shape produces. Every lane starts with one pending
/// token; extra rows are selected globally from the allowable (lane, depth)
/// slots, then counted per lane for the plain-token sum.
struct Layout<'a> {
    counts: &'a mut [usize],
    max_len: &'a mut [usize],
    plain_tokens: f64,
    binding: bool,
    last_index: Option<usize>,
    /// Incremental binding scan state shared across non-decreasing `packed`
    /// rungs of the same `(device_prefix, width)` when `packed` does not cap
    /// any individual lane's ceiling.
    scan_valid: bool,
    scan_dev: bool,
    scan_width: usize,
    scan_all_full: bool,
    scan_max_rows: usize,
    scan_extra: usize,
    scan_cursor: usize,
}

impl<'a> Layout<'a> {
    fn new(counts: &'a mut [usize], max_len: &'a mut [usize]) -> Self {
        Self {
            counts,
            max_len,
            plain_tokens: 0.0,
            binding: false,
            last_index: None,
            scan_valid: false,
            scan_dev: false,
            scan_width: 0,
            scan_all_full: false,
            scan_max_rows: 0,
            scan_extra: 0,
            scan_cursor: 0,
        }
    }

    /// Fill one shape's row allocation. The scan is bounded by the shape's
    /// live lanes and the invariant family order, never by an unbounded graph
    /// extent, and no candidate build allocates or sorts here.
    fn fill(
        &mut self,
        index: usize,
        lanes: &[WaveLane<'_>],
        shape: &WaveShape,
        tables: &FlatTables<'_>,
        ranks: &mut Ranked<'_>,
    ) {
        let live = lanes.len();
        let packed_non_capping = shape.packed >= tables.max_lane_ceiling.min(shape.width);
        let extra = shape.packed.saturating_sub(live);
        let can_resume_meta = self.scan_valid
            && self.scan_dev == shape.device_prefix
            && self.scan_width == shape.width
            && packed_non_capping;

        let (max_rows, all_full_depth) = if can_resume_meta {
            (self.scan_max_rows, self.scan_all_full)
        } else {
            let mut max_rows = 0usize;
            let mut all_full_depth = true;
            for (position, lane) in lanes.iter().enumerate() {
                let max_len = lane.ceiling.min(shape.width).min(shape.packed);
                self.max_len[position] = max_len;
                all_full_depth &= max_len > tables.steps;
                max_rows = max_rows.saturating_add(max_len);
            }
            (max_rows, all_full_depth)
        };
        self.binding = max_rows > shape.packed;

        if self.binding {
            // The contract takes the globally highest `P - live` legal slots.
            // A per-lane frontier is wrong when a curve is not monotone: a
            // deeper slot can outrank a shallower one elsewhere, and the
            // selected depths are counted per lane rather than assumed to be
            // a prefix. Filtering the invariant order by this rung's legal
            // depths yields the same sequence a per-rung sort would.
            let order = ranks.order(lanes, tables, shape.device_prefix);
            let resume_scan = can_resume_meta && extra >= self.scan_extra;
            let (mut need, mut cursor) = if resume_scan {
                (extra - self.scan_extra, self.scan_cursor)
            } else {
                for count in &mut self.counts[..live] {
                    *count = 1;
                }
                (extra, 0usize)
            };
            if need > 0 {
                if all_full_depth {
                    debug_assert!(
                        order.len().saturating_sub(cursor) >= need,
                        "truncated rank prefix exhausted in Layout::fill (all_full_depth): need={need}, remaining={}",
                        order.len().saturating_sub(cursor)
                    );
                    let take = need.min(order.len() - cursor);
                    for slot in &order[cursor..cursor + take] {
                        self.counts[(slot.tie & 0xFFFF) as usize] += 1;
                    }
                    cursor += take;
                    need -= take;
                    debug_assert_eq!(
                        need,
                        0,
                        "truncated rank prefix exhausted in Layout::fill (all_full_depth): remaining need={need}, cursor={cursor}, order_len={}",
                        order.len()
                    );
                } else {
                    while need > 0 && cursor < order.len() {
                        let tie = order[cursor].tie;
                        cursor += 1;
                        let lane = (tie & 0xFFFF) as usize;
                        let depth = (tie >> 16) as usize;
                        let hit = usize::from(depth < self.max_len[lane].saturating_sub(1));
                        self.counts[lane] += hit;
                        need -= hit;
                    }
                    debug_assert_eq!(
                        need,
                        0,
                        "truncated rank prefix exhausted in Layout::fill: remaining need={need}, cursor={cursor}, order_len={}",
                        order.len()
                    );
                }
            }
            if packed_non_capping {
                self.scan_valid = true;
                self.scan_dev = shape.device_prefix;
                self.scan_width = shape.width;
                self.scan_all_full = all_full_depth;
                self.scan_max_rows = max_rows;
                self.scan_extra = extra;
                self.scan_cursor = cursor;
            } else {
                self.scan_valid = false;
            }
        } else {
            self.scan_valid = false;
            self.counts[..live].copy_from_slice(&self.max_len[..live]);
        }

        // Price the first `count - 1` plain marginals in lane order from the
        // precomputed cumulative sums: identical `1 + sum(depths)` association.
        let mut plain_tokens = 0.0;
        for position in 0..live {
            let d = self.counts[position].saturating_sub(1).min(tables.steps);
            let accepted = if d == 0 {
                0.0
            } else {
                tables.plain(position, shape.device_prefix)[d - 1]
            };
            plain_tokens += accepted + 1.0;
        }
        self.plain_tokens = plain_tokens;
        self.last_index = Some(index);
    }
}

/// One cold rung under consideration for the next discovery round.
#[derive(Clone, Copy)]
struct Cold {
    index: usize,
    samples: usize,
    factor: f64,
    expected_tokens: f64,
}

/// One priced rung under consideration for the measured family.
#[derive(Clone, Copy)]
struct Priced {
    index: usize,
    factor: f64,
    expected_tokens: f64,
    serial_us: u64,
    rate: f64,
}

struct ScratchBufs<'a> {
    counts: &'a mut [usize],
    max_len: &'a mut [usize],
    forecast_plain: &'a mut [f64],
    survival_plain: &'a mut [f64],
    forecast_rank: &'a mut [RankSlot],
    survival_rank: &'a mut [RankSlot],
    src_rank: Option<&'a mut [RankSlot]>,
}

/// Reusable thread-local scratch for wide waves (`live > INLINE_WAVE_LANES` or
/// `total > 448`) so C512-C2048 full-wave selection avoids 5-7 heap allocations
/// per wave without enlarging worker stacks.
#[derive(Default)]
struct WideChoiceScratch {
    counts: Vec<usize>,
    max_len: Vec<usize>,
    forecast_plain: Vec<f64>,
    survival_plain: Vec<f64>,
    forecast_rank: Vec<RankSlot>,
    survival_rank: Vec<RankSlot>,
    src_rank: Vec<RankSlot>,
}

thread_local! {
    static WIDE_CHOICE_SCRATCH: RefCell<WideChoiceScratch> =
        RefCell::new(WideChoiceScratch::default());
}

#[inline(never)]
fn choose_wide_tls(
    input: &super::round::WaveInput<'_, '_>,
    indices: &[usize],
    steps: usize,
    total: usize,
    dense_us: Option<u64>,
    need_forecast: bool,
    need_survival: bool,
) -> Option<super::round::WavePlan> {
    let live = input.lanes.len();
    let run_with = |scratch: &mut WideChoiceScratch| {
        if scratch.counts.len() < live {
            scratch.counts.resize(live, 0);
        }
        if scratch.max_len.len() < live {
            scratch.max_len.resize(live, 0);
        }
        if need_forecast {
            if scratch.forecast_plain.len() < total {
                scratch.forecast_plain.resize(total, 0.0);
            }
            if scratch.forecast_rank.len() < total {
                scratch.forecast_rank.resize(total, RankSlot::ZERO);
            }
        }
        if need_survival {
            if scratch.survival_plain.len() < total {
                scratch.survival_plain.resize(total, 0.0);
            }
            if scratch.survival_rank.len() < total {
                scratch.survival_rank.resize(total, RankSlot::ZERO);
            }
        }
        if (need_forecast || need_survival) && total > 32 && scratch.src_rank.len() < total {
            scratch.src_rank.resize(total, RankSlot::ZERO);
        }
        let forecast_plain = if need_forecast {
            &mut scratch.forecast_plain[..total]
        } else {
            &mut [][..]
        };
        let survival_plain = if need_survival {
            &mut scratch.survival_plain[..total]
        } else {
            &mut [][..]
        };
        let forecast_rank = if need_forecast {
            &mut scratch.forecast_rank[..total]
        } else {
            &mut [][..]
        };
        let survival_rank = if need_survival {
            &mut scratch.survival_rank[..total]
        } else {
            &mut [][..]
        };
        let src_rank = ((need_forecast || need_survival) && total > 32)
            .then(|| &mut scratch.src_rank[..total]);
        choose_with_scratch(
            input,
            indices,
            steps,
            dense_us,
            ScratchBufs {
                counts: &mut scratch.counts[..live],
                max_len: &mut scratch.max_len[..live],
                forecast_plain,
                survival_plain,
                forecast_rank,
                survival_rank,
                src_rank,
            },
        )
    };
    WIDE_CHOICE_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            run_with(&mut scratch)
        } else {
            let mut fallback = WideChoiceScratch::default();
            run_with(&mut fallback)
        }
    })
}

pub(crate) fn choose(
    input: &super::round::WaveInput<'_, '_>,
    budget: usize,
) -> Option<super::round::WavePlan> {
    let lanes = input.lanes;
    let live = lanes.len();
    if !(2..=MAX_WAVE_LANES).contains(&live) {
        return None;
    }
    if !input.alpha.is_finite() || input.alpha < 0.0 {
        return None;
    }
    // A full wave has no dense or width-one lane to fall back on inside the
    // packed group, so every lane must be a positive, speculative lane that
    // is not pinned to the width-one graph.
    if lanes
        .iter()
        .any(|lane| lane.ceiling == 0 || !lane.speculable || lane.width_one)
    {
        return None;
    }

    let dense_us = dense_price(input, live);

    // Single pass over `input.shapes`: identify the tightest legal batch,
    // collect its legal shape indices, and determine which curve families are
    // referenced so unused families never pay for stack zeroing or clamping.
    let mut batch: Option<usize> = None;
    let mut steps = 0usize;
    let mut need_forecast = false;
    let mut need_survival = false;
    let mut idx_stack = [0usize; 32];
    let mut idx_len = 0usize;
    let mut idx_heap: Vec<usize> = Vec::new();
    let mut already_sorted = true;
    let mut prev_key = (false, 0usize, 0usize);
    for (index, shape) in input.shapes.iter().enumerate() {
        if !legal_shape(shape, live, budget) {
            continue;
        }
        if batch.is_none_or(|b| shape.batch < b) {
            batch = Some(shape.batch);
            steps = 0;
            need_forecast = false;
            need_survival = false;
            idx_len = 0;
            idx_heap.clear();
            already_sorted = true;
        }
        if batch == Some(shape.batch) {
            steps = steps.max(shape.width.saturating_sub(1));
            if shape.device_prefix {
                need_forecast = true;
            } else {
                need_survival = true;
            }
            let key = (shape.device_prefix, shape.width, shape.packed);
            if (idx_len > 0 || !idx_heap.is_empty()) && key < prev_key {
                already_sorted = false;
            }
            prev_key = key;
            if idx_heap.is_empty() {
                if idx_len < idx_stack.len() {
                    idx_stack[idx_len] = index;
                    idx_len += 1;
                } else {
                    idx_heap.extend_from_slice(&idx_stack);
                    idx_heap.push(index);
                }
            } else {
                idx_heap.push(index);
            }
        }
    }
    let Some(_batch) = batch else {
        return dense_us.map(|serial_us| dense_plan(live, serial_us));
    };
    // Sort the tightest-batch shapes by `(device_prefix, width, packed, index)`
    // so `Layout::fill`'s incremental `resume_scan` advances monotonically even
    // when the caller supplies graphs in lexicographic name order (`tokens108`
    // before `tokens33`). Both cold and priced tie-breakers use original
    // `index`, so selection is order-independent.
    let indices: &mut [usize] = if idx_heap.is_empty() {
        &mut idx_stack[..idx_len]
    } else {
        &mut idx_heap
    };
    if !already_sorted {
        if indices.len() <= 24 {
            for i in 1..indices.len() {
                let cur = indices[i];
                let s = &input.shapes[cur];
                let cur_key = (s.device_prefix, s.width, s.packed, cur);
                let mut j = i;
                while j > 0 {
                    let prev = indices[j - 1];
                    let ps = &input.shapes[prev];
                    let prev_key = (ps.device_prefix, ps.width, ps.packed, prev);
                    if cur_key >= prev_key {
                        break;
                    }
                    indices[j] = prev;
                    j -= 1;
                }
                indices[j] = cur;
            }
        } else {
            indices.sort_unstable_by_key(|&index| {
                let shape = &input.shapes[index];
                (shape.device_prefix, shape.width, shape.packed, index)
            });
        }
    }

    let steps = steps.min(MAX_STEPS);
    let total = live * steps;

    if total == 0 || (!need_forecast && !need_survival) {
        return choose_wide_tls(input, indices, steps, 0, dense_us, false, false);
    }

    if need_forecast != need_survival {
        let dev = need_forecast;
        if live <= 8 && total <= 32 {
            choose_single_family_stack::<32, 8>(input, indices, steps, total, dense_us, dev)
        } else if live <= 16 && total <= 64 {
            choose_single_family_stack::<64, 16>(input, indices, steps, total, dense_us, dev)
        } else if live <= 32 && total <= 128 {
            choose_single_family_stack::<128, 32>(input, indices, steps, total, dense_us, dev)
        } else if live <= 64 && total <= 256 {
            choose_single_family_stack::<256, 64>(input, indices, steps, total, dense_us, dev)
        } else if live <= INLINE_WAVE_LANES && total <= 448 {
            choose_single_family_stack::<448, INLINE_WAVE_LANES>(
                input, indices, steps, total, dense_us, dev,
            )
        } else {
            choose_wide_tls(
                input,
                indices,
                steps,
                total,
                dense_us,
                need_forecast,
                need_survival,
            )
        }
    } else if live <= 8 && total <= 32 {
        choose_dual_family_stack::<32, 8>(input, indices, steps, total, dense_us)
    } else if live <= 16 && total <= 64 {
        choose_dual_family_stack::<64, 16>(input, indices, steps, total, dense_us)
    } else if live <= 32 && total <= 128 {
        choose_dual_family_stack::<128, 32>(input, indices, steps, total, dense_us)
    } else if live <= 64 && total <= 256 {
        choose_dual_family_stack::<256, 64>(input, indices, steps, total, dense_us)
    } else if live <= INLINE_WAVE_LANES && total <= 448 {
        choose_dual_family_stack::<448, INLINE_WAVE_LANES>(input, indices, steps, total, dense_us)
    } else {
        choose_wide_tls(
            input,
            indices,
            steps,
            total,
            dense_us,
            need_forecast,
            need_survival,
        )
    }
}

#[inline(never)]
fn choose_single_family_stack<const N: usize, const L: usize>(
    input: &super::round::WaveInput<'_, '_>,
    indices: &[usize],
    steps: usize,
    total: usize,
    dense_us: Option<u64>,
    device_prefix: bool,
) -> Option<super::round::WavePlan> {
    let live = input.lanes.len();
    let mut counts = [0usize; L];
    let mut max_len = [0usize; L];
    let mut plain = [0.0f64; N];
    let mut rank = [RankSlot::ZERO; N];
    let bufs = if device_prefix {
        ScratchBufs {
            counts: &mut counts[..live],
            max_len: &mut max_len[..live],
            forecast_plain: &mut plain[..total],
            survival_plain: &mut [],
            forecast_rank: &mut rank[..total],
            survival_rank: &mut [],
            src_rank: None,
        }
    } else {
        ScratchBufs {
            counts: &mut counts[..live],
            max_len: &mut max_len[..live],
            forecast_plain: &mut [],
            survival_plain: &mut plain[..total],
            forecast_rank: &mut [],
            survival_rank: &mut rank[..total],
            src_rank: None,
        }
    };
    choose_with_scratch(input, indices, steps, dense_us, bufs)
}

#[inline(never)]
fn choose_dual_family_stack<const N: usize, const L: usize>(
    input: &super::round::WaveInput<'_, '_>,
    indices: &[usize],
    steps: usize,
    total: usize,
    dense_us: Option<u64>,
) -> Option<super::round::WavePlan> {
    let live = input.lanes.len();
    let mut counts = [0usize; L];
    let mut max_len = [0usize; L];
    let mut forecast_plain = [0.0f64; N];
    let mut survival_plain = [0.0f64; N];
    let mut forecast_rank = [RankSlot::ZERO; N];
    let mut survival_rank = [RankSlot::ZERO; N];
    choose_with_scratch(
        input,
        indices,
        steps,
        dense_us,
        ScratchBufs {
            counts: &mut counts[..live],
            max_len: &mut max_len[..live],
            forecast_plain: &mut forecast_plain[..total],
            survival_plain: &mut survival_plain[..total],
            forecast_rank: &mut forecast_rank[..total],
            survival_rank: &mut survival_rank[..total],
            src_rank: None,
        },
    )
}

fn choose_with_scratch(
    input: &super::round::WaveInput<'_, '_>,
    indices: &[usize],
    steps: usize,
    dense_us: Option<u64>,
    bufs: ScratchBufs<'_>,
) -> Option<super::round::WavePlan> {
    let lanes = input.lanes;
    let live = lanes.len();
    let mut max_lane_ceiling = 0usize;
    for lane in lanes {
        max_lane_ceiling = max_lane_ceiling.max(lane.ceiling);
    }
    let mut forecast_max_plain = 0.0;
    let mut forecast_max_prob = 0.0_f64;
    if !bufs.forecast_plain.is_empty() {
        for (position, lane) in lanes.iter().enumerate() {
            let base = position * steps;
            let mut acc = 0.0;
            for depth in 0..steps {
                let p = plain_probability(lane.forecast, depth);
                if p > forecast_max_prob {
                    forecast_max_prob = p;
                }
                acc += p;
                bufs.forecast_plain[base + depth] = acc;
            }
            let d = lane.ceiling.saturating_sub(1).min(steps);
            let accepted = if d == 0 {
                0.0
            } else {
                bufs.forecast_plain[base + (d - 1)]
            };
            forecast_max_plain += accepted + 1.0;
        }
    }
    let mut survival_max_plain = 0.0;
    let mut survival_max_prob = 0.0_f64;
    if !bufs.survival_plain.is_empty() {
        for (position, lane) in lanes.iter().enumerate() {
            let base = position * steps;
            let mut acc = 0.0;
            for depth in 0..steps {
                let p = plain_probability(lane.survival, depth);
                if p > survival_max_prob {
                    survival_max_prob = p;
                }
                acc += p;
                bufs.survival_plain[base + depth] = acc;
            }
            let d = lane.ceiling.saturating_sub(1).min(steps);
            let accepted = if d == 0 {
                0.0
            } else {
                bufs.survival_plain[base + (d - 1)]
            };
            survival_max_plain += accepted + 1.0;
        }
    }
    let tables = FlatTables {
        live,
        steps,
        alpha: input.alpha,
        max_lane_ceiling,
        forecast_plain: bufs.forecast_plain,
        survival_plain: bufs.survival_plain,
        forecast_max_plain,
        survival_max_plain,
        forecast_max_prob,
        survival_max_prob,
    };
    let mut ranks = Ranked::new(
        bufs.forecast_rank,
        bufs.survival_rank,
        bufs.src_rank,
        input.shapes,
        indices,
    );
    let mut layout = Layout::new(bufs.counts, bufs.max_len);
    let mut cold: Option<Cold> = None;
    let mut priced: Option<Priced> = None;
    let dense_rate = dense_us.map_or(0.0, |u| live as f64 * 1_000_000.0 / (u as f64));

    for &index in indices {
        let shape = &input.shapes[index];
        let serial_opt = shape.measured_us.filter(|&micros| micros > 0);
        if let Some(best_cold) = cold {
            // Once any cold rung exists, measured rungs are ignored and a cold
            // rung with strictly more samples cannot displace the incumbent.
            if serial_opt.is_some() || shape.samples > best_cold.samples {
                continue;
            }
        } else if let Some(serial_us) = serial_opt {
            let floor_rate = priced.map_or(dense_rate, |p| p.rate.max(dense_rate));
            if floor_rate > 0.0 && floor_rate.is_finite() {
                let mut upper = shape.packed.min(shape.width.saturating_mul(live)) as f64;
                if !shape.device_prefix || input.pricing.is_none() {
                    let by_extra = live as f64
                        + shape.packed.saturating_sub(live) as f64
                            * tables.max_prob(shape.device_prefix);
                    upper = upper.min(tables.max_plain(shape.device_prefix).min(by_extra) + 1e-6);
                }
                if upper * 1_000_000.0 < floor_rate * (1.0 - 1e-9) * (serial_us as f64) {
                    continue;
                }
            }
        }
        layout.fill(index, lanes, shape, &tables, &mut ranks);
        // The concentration correction prices a cold rung too: exploration
        // compares corrected expected totals when its sample counts tie.
        let (factor, expected_tokens) = priced_yield(input, shape, &layout, live);

        let Some(serial_us) = serial_opt else {
            // `None` and zero both mean "no divisor": the rung is the next
            // exploration probe. Rotate through every cold rung before this
            // family can be priced; a wider corrected yield only breaks a
            // sample tie, and catalogue order breaks a yield tie.
            let better = cold.is_none_or(|best| {
                shape.samples < best.samples
                    || (shape.samples == best.samples
                        && (expected_tokens > best.expected_tokens
                            || (expected_tokens == best.expected_tokens && index < best.index)))
            });
            if better {
                cold = Some(Cold {
                    index,
                    samples: shape.samples,
                    factor,
                    expected_tokens,
                });
            }
            continue;
        };

        let rate = expected_tokens * 1_000_000.0 / serial_us as f64;
        let better = priced.is_none_or(|best| {
            rate > best.rate
                || (rate == best.rate
                    && (expected_tokens > best.expected_tokens
                        || (expected_tokens == best.expected_tokens
                            && (serial_us < best.serial_us
                                || (serial_us == best.serial_us && index < best.index)))))
        });
        if better {
            priced = Some(Priced {
                index,
                factor,
                expected_tokens,
                serial_us,
                rate,
            });
        }
    }

    if let Some(cold) = cold {
        return Some(packed_plan(
            input,
            &tables,
            &mut ranks,
            &mut layout,
            cold.index,
            cold.factor,
            cold.expected_tokens,
            None,
        ));
    }
    let Some(priced) = priced else {
        // The tight-batch filter only yields batches with at least one legal
        // shape, but keep the dense cover rule explicit for empty catalogues.
        return dense_us.map(|serial_us| dense_plan(live, serial_us));
    };
    match dense_us {
        Some(dense_us)
            if priced.expected_tokens * dense_us as f64 > live as f64 * priced.serial_us as f64 =>
        {
            Some(packed_plan(
                input,
                &tables,
                &mut ranks,
                &mut layout,
                priced.index,
                priced.factor,
                priced.expected_tokens,
                Some(priced.serial_us),
            ))
        }
        // A positive dense price wins ties: the packed wave must be strictly
        // cheaper before it displaces the measured cover.
        Some(dense_us) => Some(dense_plan(live, dense_us)),
        None => Some(packed_plan(
            input,
            &tables,
            &mut ranks,
            &mut layout,
            priced.index,
            priced.factor,
            priced.expected_tokens,
            Some(priced.serial_us),
        )),
    }
}

fn plain_probability(curve: &[f64], depth: usize) -> f64 {
    let Some(&probability) = curve.get(depth) else {
        return 0.0;
    };
    if probability.is_nan() {
        0.0
    } else {
        probability.clamp(0.0, 1.0)
    }
}

#[cfg(test)]
fn tightest_batch(shapes: &[WaveShape], live: usize, budget: usize) -> Option<usize> {
    let mut best = None;
    for shape in shapes {
        if !legal_shape(shape, live, budget) {
            continue;
        }
        best = Some(best.map_or(shape.batch, |batch: usize| batch.min(shape.batch)));
    }
    best
}

pub(crate) fn legal_shape(shape: &WaveShape, live: usize, budget: usize) -> bool {
    shape.batch >= live
        && (2..=super::round::MAX_SHAPE_WIDTH).contains(&shape.width)
        && shape.packed >= shape.batch
        && shape.packed > live
        && (budget == 0 || shape.packed <= budget)
}

fn dense_price(input: &WaveInput<'_, '_>, live: usize) -> Option<u64> {
    input
        .dense_us
        .get(live)
        .copied()
        .flatten()
        .filter(|&micros| micros > 0)
}

/// Device-prefix staged ceilings are what the captured program receives; host
/// allocation stages the exact counts instead.
#[allow(clippy::too_many_arguments)]
fn packed_plan(
    input: &WaveInput<'_, '_>,
    tables: &FlatTables<'_>,
    ranks: &mut Ranked<'_>,
    layout: &mut Layout<'_>,
    index: usize,
    factor: f64,
    expected_tokens: f64,
    serial_us: Option<u64>,
) -> WavePlan {
    let shape = &input.shapes[index];
    let lanes = input.lanes;
    let live = lanes.len();
    let mut lengths = Vec::with_capacity(live);
    if shape.device_prefix {
        for lane in lanes {
            lengths.push(lane.ceiling.min(shape.width).min(shape.packed));
        }
    } else {
        if layout.last_index != Some(index) {
            layout.fill(index, lanes, shape, tables, ranks);
        }
        lengths.extend_from_slice(&layout.counts[..live]);
    }

    #[cfg(not(test))]
    let _ = (serial_us, expected_tokens);
    #[cfg(test)]
    let rate = serial_us.map_or(0.0, |micros| expected_tokens * 1_000_000.0 / micros as f64);
    WavePlan {
        groups: vec![Group {
            kind: GroupKind::Packed,
            shape: Some(index),
            mask: lane_mask(live),
            lengths,
            surplus: factor,
            probe: serial_us.is_none(),
            #[cfg(test)]
            expected_tokens,
            #[cfg(test)]
            duration_us: serial_us,
        }],
        #[cfg(test)]
        expected_tokens,
        #[cfg(test)]
        serial_us,
        #[cfg(test)]
        rate,
        #[cfg(test)]
        exploration: serial_us.is_none(),
        #[cfg(test)]
        dense: false,
    }
}

fn dense_plan(live: usize, serial_us: u64) -> WavePlan {
    #[cfg(not(test))]
    let _ = serial_us;
    #[cfg(test)]
    let expected_tokens = live as f64;
    #[cfg(test)]
    let rate = expected_tokens * 1_000_000.0 / serial_us as f64;
    WavePlan {
        groups: vec![Group {
            kind: GroupKind::Dense,
            shape: None,
            mask: lane_mask(live),
            lengths: vec![1; live],
            surplus: 1.0,
            probe: false,
            #[cfg(test)]
            expected_tokens,
            #[cfg(test)]
            duration_us: Some(serial_us),
        }],
        #[cfg(test)]
        expected_tokens,
        #[cfg(test)]
        serial_us: Some(serial_us),
        #[cfg(test)]
        rate,
        #[cfg(test)]
        exploration: false,
        #[cfg(test)]
        dense: true,
    }
}

/// The row cap applies only to a binding device-prefix rung: its staged
/// ceilings may sum past `P`, so the correction scales the expected draft
/// tokens (never the pending token) and the cap keeps the claim inside `P`.
fn priced_yield(
    input: &WaveInput<'_, '_>,
    shape: &WaveShape,
    layout: &Layout<'_>,
    live: usize,
) -> (f64, f64) {
    let binding = shape.device_prefix && layout.binding;
    if !binding {
        return (1.0, layout.plain_tokens);
    }
    let Some(pricing) = input.pricing else {
        return (1.0, layout.plain_tokens);
    };
    let factor = pricing.factor(shape.drafts, live, shape.packed - live, input.alpha);
    let pending = live as f64;
    let expected_tokens =
        pending + ((layout.plain_tokens - pending) * factor).min((shape.packed - live) as f64);
    (factor, expected_tokens)
}

fn lane_mask(live: usize) -> LaneMask {
    LaneMask::all(live)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(
        batch: usize,
        width: usize,
        packed: usize,
        device_prefix: bool,
        measured_us: Option<u64>,
        samples: usize,
    ) -> WaveShape {
        WaveShape {
            batch,
            width,
            packed,
            drafts: width.saturating_sub(1),
            device_prefix,
            measured_us,
            samples,
            seeded_from: None,
        }
    }

    fn flat(probability: f64) -> [f64; MAX_DEPTHS] {
        [probability; MAX_DEPTHS]
    }

    fn decay(probability: f64) -> [f64; MAX_DEPTHS] {
        let mut curve = [0.0; MAX_DEPTHS];
        for (depth, value) in curve.iter_mut().enumerate() {
            *value = probability.powi(depth as i32 + 1);
        }
        curve
    }

    fn lane<'a>(curve: &'a [f64; MAX_DEPTHS]) -> WaveLane<'a> {
        WaveLane {
            ceiling: 8,
            forecast: curve,
            survival: curve,
            skipped: 0,
            width_one: false,
            speculable: true,
        }
    }

    fn input<'a, 'curve>(
        lanes: &'a [WaveLane<'curve>],
        shapes: &'a [WaveShape],
        dense_us: &'a [Option<u64>],
    ) -> WaveInput<'a, 'curve> {
        WaveInput {
            pricing: None,
            lanes,
            shapes,
            dense_us,
            allow_dense_complement: true,
            alpha: 1.0,
            output_token_value: 64.0,
            decode_age_price: 0.1,
            force_after: 2,
        }
    }

    /// A full wave takes every live lane on the tightest captured batch, and
    /// stages each lane's full legal ceiling for a device-prefix graph.
    #[test]
    fn a_full_wave_takes_every_lane_on_the_tightest_batch() {
        let curve = decay(0.5);
        let lanes = [lane(&curve); 4];
        let shapes = [
            shape(4, 8, 32, true, Some(1_000), 8),
            shape(8, 8, 64, true, Some(900), 8),
        ];
        let dense = [None, None, None, None, Some(2_000)];
        let plan = choose(&input(&lanes, &shapes, &dense), 0).expect("a full wave plans");
        assert!(!plan.dense);
        assert_eq!(plan.groups.len(), 1);
        assert_eq!(plan.groups[0].kind, GroupKind::Packed);
        assert_eq!(plan.groups[0].shape, Some(0));
        assert_eq!(plan.groups[0].mask, 0b1111);
        assert_eq!(plan.groups[0].lengths, vec![8; 4]);
        // 1 + sum(0.5^1..=0.5^7) = 1.9921875 tokens per lane.
        assert!((plan.expected_tokens - 4.0 * 1.992_187_5).abs() < 1e-9);
    }

    /// A measured packed wave must be strictly faster than the dense cover.
    /// An exact tie keeps the cover.
    #[test]
    fn a_measured_tie_keeps_the_dense_cover() {
        let curve = flat(0.0);
        let lanes = [lane(&curve); 2];
        let shapes = [shape(2, 8, 3, true, Some(1_000), 8)];
        let dense = [None, None, Some(1_000)];
        let plan = choose(&input(&lanes, &shapes, &dense), 0).expect("the cover plans");
        assert!(plan.dense);
        assert_eq!(plan.groups[0].kind, GroupKind::Dense);
        assert_eq!(plan.expected_tokens, 2.0);
        assert_eq!(plan.serial_us, Some(1_000));
    }

    /// An unmeasured rung is the next discovery probe even when a sibling is
    /// already measured.
    #[test]
    fn a_cold_rung_is_learned_before_a_measured_rung() {
        let curve = flat(0.5);
        let lanes = [lane(&curve); 2];
        let shapes = [
            shape(2, 8, 8, true, Some(1_000), 8),
            shape(2, 8, 8, true, None, 0),
        ];
        let dense = [None, None, Some(1_000)];
        let plan = choose(&input(&lanes, &shapes, &dense), 0).expect("the probe plans");
        assert!(plan.exploration);
        assert_eq!(plan.groups[0].shape, Some(1));
        assert_eq!(plan.serial_us, None);
    }

    /// Discovery rotates to the least-sampled rung before a cold family can be
    /// priced; equal sample counts prefer the larger corrected yield.
    #[test]
    fn cold_discovery_rotates_and_breaks_ties_by_yield() {
        let curve = flat(0.5);
        let lanes = [lane(&curve); 2];
        let shapes = [
            shape(2, 8, 8, true, None, 2),
            shape(2, 8, 8, true, None, 2),
            shape(2, 8, 5, true, None, 0),
        ];
        let dense = [None, None, Some(1_000)];
        let picked = choose(&input(&lanes, &shapes, &dense), 0).expect("the probe plans");
        assert_eq!(picked.groups[0].shape, Some(2), "the unsampled rung runs");

        let equal = [
            shape(2, 8, 8, true, None, 3),
            shape(2, 8, 12, true, None, 3),
        ];
        let picked = choose(&input(&lanes, &equal, &dense), 0).expect("the probe plans");
        assert_eq!(
            picked.groups[0].shape,
            Some(1),
            "at equal samples the rung with more priced rows wins"
        );
    }

    /// A mixed or pinned wave has no single full-wave packed launch; the
    /// caller's sidecar-preserving cover owns it.
    #[test]
    fn a_pinned_or_dense_lane_refuses_the_full_wave() {
        let curve = flat(0.5);
        let mut lanes = [lane(&curve); 2];
        for lane in &mut lanes {
            lane.width_one = true;
        }
        let shapes = [shape(2, 8, 8, true, Some(1_000), 8)];
        let dense = [None, None, Some(1_000)];
        assert!(choose(&input(&lanes, &shapes, &dense), 0).is_none());

        let mut lanes = [lane(&curve); 2];
        lanes[1].speculable = false;
        assert!(choose(&input(&lanes, &shapes, &dense), 0).is_none());
    }

    /// A host-allocated shape stages the allocation itself: the best marginal
    /// rows go to the steeper curve and the total is exactly `P`.
    #[test]
    fn a_host_allocation_stages_the_priced_rows() {
        let flat_curve = flat(0.2);
        let steep_curve = flat(0.8);
        let lanes = [
            WaveLane {
                ceiling: 8,
                forecast: &flat_curve,
                survival: &flat_curve,
                skipped: 0,
                width_one: false,
                speculable: true,
            },
            WaveLane {
                ceiling: 8,
                forecast: &steep_curve,
                survival: &steep_curve,
                skipped: 0,
                width_one: false,
                speculable: true,
            },
        ];
        let shapes = [shape(2, 8, 5, false, Some(1_000), 8)];
        let dense = [None, None, Some(1_000)];
        let plan = choose(&input(&lanes, &shapes, &dense), 0).expect("the allocation plans");
        assert_eq!(plan.groups[0].lengths.iter().sum::<usize>(), 5);
        assert!(plan.groups[0].lengths[1] > plan.groups[0].lengths[0]);
        assert_eq!(plan.groups[0].surplus, 1.0);
    }

    /// A device-prefix shape still stages every ceiling, but prices only the
    /// rows inside `P`; the pending rows are never capped away.
    #[test]
    fn a_device_prefix_shape_prices_inside_its_rows() {
        let curve = flat(0.9);
        let lanes = [lane(&curve); 2];
        let shapes = [shape(2, 8, 3, true, Some(1_000), 8)];
        let dense = [None, None, Some(1_000)];
        let plan = choose(&input(&lanes, &shapes, &dense), 0).expect("the rung plans");
        assert_eq!(plan.groups[0].lengths, vec![3, 3]);
        // Two pending rows plus the best one of the four legal draft slots.
        assert!((plan.expected_tokens - 2.9).abs() < 1e-9);
    }

    /// A captured capacity that cannot hold one pending row per lane is not a
    /// full-wave rung; only the dense cover remains.
    #[test]
    fn a_capacity_below_the_live_count_takes_the_cover() {
        let curve = flat(0.5);
        let lanes = [lane(&curve); 2];
        let shapes = [shape(2, 8, 2, true, Some(1_000), 8)];
        let dense = [None, None, Some(4_000)];
        let plan = choose(&input(&lanes, &shapes, &dense), 0).expect("the cover plans");
        assert!(plan.dense);
        assert_eq!(plan.serial_us, Some(4_000));
    }

    #[test]
    fn single_family_tiers_match_dual_family_across_batch_sizes() {
        for n in [4usize, 16, 32, 64] {
            let forecasts: Vec<[f64; 7]> = (0..n)
                .map(|i| {
                    let mut c = [0.0; 7];
                    let mut p = 0.35 + 0.55 * ((i * 5 + 1) % n) as f64 / n as f64;
                    for slot in &mut c {
                        *slot = p;
                        p *= 0.87;
                    }
                    c
                })
                .collect();
            let survivals: Vec<[f64; 7]> = (0..n)
                .map(|i| {
                    let mut c = [0.0; 7];
                    let mut p = 0.30 + 0.60 * ((i * 9 + 2) % n) as f64 / n as f64;
                    for slot in &mut c {
                        *slot = p;
                        p *= 0.84;
                    }
                    c
                })
                .collect();
            let lanes: Vec<WaveLane<'_>> = (0..n)
                .map(|i| WaveLane {
                    ceiling: 3 + (i % 6),
                    forecast: &forecasts[i],
                    survival: &survivals[i],
                    skipped: (i % 4) as u32,
                    width_one: false,
                    speculable: true,
                })
                .collect();
            let mut dense = vec![None; n + 1];
            dense[n] = Some(6_000);
            for device_prefix in [true, false] {
                let single_shapes = [
                    shape(n, 8, n * 2, device_prefix, Some(7_000), 8),
                    shape(n, 8, n * 4, device_prefix, Some(8_500), 8),
                ];
                let dual_shapes = [
                    single_shapes[0],
                    single_shapes[1],
                    // Legal opposite-family shape priced far slower so it forces dual-family
                    // scratch allocation without altering the winning single-family choice.
                    shape(n, 8, n * 2, !device_prefix, Some(900_000), 8),
                ];
                let got =
                    choose(&input(&lanes, &single_shapes, &dense), 0).expect("single family plans");
                let expected =
                    choose(&input(&lanes, &dual_shapes, &dense), 0).expect("dual family plans");
                assert_eq!(got.dense, expected.dense, "n={n} dev={device_prefix}");
                assert_eq!(
                    got.serial_us, expected.serial_us,
                    "n={n} dev={device_prefix}"
                );
                assert_eq!(
                    got.expected_tokens.to_bits(),
                    expected.expected_tokens.to_bits(),
                    "n={n} dev={device_prefix}"
                );
                assert_eq!(
                    got.groups[0].lengths, expected.groups[0].lengths,
                    "n={n} dev={device_prefix}"
                );
            }
        }
    }

    /// Slice 3 (`docs/history/step-law-roof-998.md`): waves of 128, 256 and
    /// 512 lanes (including lanes >= 256 and wide-horizon W = 16) rank,
    /// tie-break in `Rank::tie` without `u8`/8-bit truncation, and return a
    /// complete 512-lane `LaneMask`.
    #[test]
    fn full_wave_choice_plans_128_256_and_512_lanes_without_tie_truncation() {
        for &(live, width, packed) in &[
            (128usize, 8usize, 512usize),
            (256, 8, 1024),
            (256, 16, 2048),
            (512, 8, 2048),
            (512, 16, 4096),
        ] {
            let curves: Vec<Vec<f64>> = (0..live)
                .map(|lane| {
                    // Make high-index lanes (>= 256) strictly higher confidence
                    // than low-index lanes so any 8-bit lane truncation in
                    // `Rank::tie` would misassign rows to `lane & 0xFF`.
                    let base = if lane >= 256 { 0.92 } else { 0.35 };
                    (0..width - 1)
                        .map(|d| base * 0.96f64.powi(d as i32))
                        .collect()
                })
                .collect();
            let lanes: Vec<WaveLane<'_>> = curves
                .iter()
                .map(|curve| WaveLane {
                    forecast: curve.as_slice(),
                    survival: curve.as_slice(),
                    ceiling: width,
                    skipped: 0,
                    width_one: false,
                    speculable: true,
                })
                .collect();
            let shapes = [
                shape(live, width, packed, false, Some(25_000), 8),
                shape(live, width, packed / 2, false, Some(20_000), 8),
            ];
            let mut dense = vec![None; live + 1];
            dense[live] = Some(15_000);
            let plan =
                choose(&input(&lanes, &shapes, &dense), 0).expect("wide 128..512 wave plans");
            assert!(!plan.dense);
            assert_eq!(plan.groups.len(), 1);
            let group = &plan.groups[0];
            assert_eq!(group.mask, LaneMask::all(live));
            assert_eq!(group.mask.count_ones() as usize, live);
            assert_eq!(group.lengths.len(), live);
            assert_eq!(group.lengths.iter().sum::<usize>(), packed);
            if live > 256 {
                let high_mean: f64 =
                    group.lengths[256..].iter().sum::<usize>() as f64 / (live - 256) as f64;
                let low_mean: f64 = group.lengths[..256].iter().sum::<usize>() as f64 / 256.0;
                assert!(
                    high_mean > low_mean + 1.0,
                    "lanes >= 256 must receive the extra draft rows (high={high_mean:.2}, low={low_mean:.2})"
                );
            }
        }
    }

    fn oracle_choose(input: &WaveInput<'_, '_>, budget: usize) -> Option<WavePlan> {
        let lanes = input.lanes;
        let live = lanes.len();
        if !(2..=MAX_WAVE_LANES).contains(&live)
            || !input.alpha.is_finite()
            || input.alpha < 0.0
            || lanes
                .iter()
                .any(|l| l.ceiling == 0 || !l.speculable || l.width_one)
        {
            return None;
        }
        let dense_us = dense_price(input, live);
        let Some(batch) = tightest_batch(input.shapes, live, budget) else {
            return dense_us.map(|serial_us| dense_plan(live, serial_us));
        };
        let eval_shape = |shape: &WaveShape| -> (Vec<usize>, f64, f64) {
            let steps = shape.width.saturating_sub(1).min(MAX_STEPS);
            let max_lens: Vec<usize> = lanes
                .iter()
                .map(|l| l.ceiling.min(shape.width).min(shape.packed))
                .collect();
            let max_rows: usize = max_lens.iter().sum();
            let binding = max_rows > shape.packed;
            let mut counts = if binding {
                vec![1usize; live]
            } else {
                max_lens.clone()
            };
            if binding {
                let mut slots: Vec<(u64, u32)> = Vec::new();
                for (pos, lane) in lanes.iter().enumerate() {
                    let src = if shape.device_prefix {
                        lane.forecast
                    } else {
                        lane.survival
                    };
                    for depth in 0..max_lens[pos].saturating_sub(1).min(steps) {
                        let p = plain_probability(src, depth);
                        let powered = if input.alpha == 1.0 {
                            p
                        } else if p <= 0.0 {
                            0.0
                        } else {
                            p.powf(input.alpha)
                        };
                        slots.push((powered.to_bits(), ((depth as u32) << 16) | (pos as u32)));
                    }
                }
                slots.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let extra = shape.packed.saturating_sub(live).min(slots.len());
                for &(_, tie) in &slots[..extra] {
                    counts[(tie & 0xFFFF) as usize] += 1;
                }
            }
            let mut plain_tokens = 0.0;
            for (pos, lane) in lanes.iter().enumerate() {
                let src = if shape.device_prefix {
                    lane.forecast
                } else {
                    lane.survival
                };
                let mut acc = 0.0;
                for depth in 0..counts[pos].saturating_sub(1).min(steps) {
                    acc += plain_probability(src, depth);
                }
                plain_tokens += acc + 1.0;
            }
            let (factor, expected_tokens) = if shape.device_prefix && binding {
                if let Some(pricing) = input.pricing {
                    let f = pricing.factor(shape.drafts, live, shape.packed - live, input.alpha);
                    let pending = live as f64;
                    let exp =
                        pending + ((plain_tokens - pending) * f).min((shape.packed - live) as f64);
                    (f, exp)
                } else {
                    (1.0, plain_tokens)
                }
            } else {
                (1.0, plain_tokens)
            };
            let lengths = if shape.device_prefix {
                max_lens
            } else {
                counts
            };
            (lengths, factor, expected_tokens)
        };
        let mut cold: Option<(usize, usize, f64)> = None;
        let mut priced: Option<(usize, f64, u64, f64)> = None;
        for (index, shape) in input.shapes.iter().enumerate() {
            if shape.batch != batch || !legal_shape(shape, live, budget) {
                continue;
            }
            let (_, _, expected_tokens) = eval_shape(shape);
            let Some(serial_us) = shape.measured_us.filter(|&m| m > 0) else {
                if cold.is_none_or(|(bi, bs, be)| {
                    shape.samples < bs
                        || (shape.samples == bs
                            && (expected_tokens > be || (expected_tokens == be && index < bi)))
                }) {
                    cold = Some((index, shape.samples, expected_tokens));
                }
                continue;
            };
            let rate = expected_tokens * 1_000_000.0 / serial_us as f64;
            if priced.is_none_or(|(bi, be, bs, br)| {
                rate > br
                    || (rate == br
                        && (expected_tokens > be
                            || (expected_tokens == be
                                && (serial_us < bs || (serial_us == bs && index < bi)))))
            }) {
                priced = Some((index, expected_tokens, serial_us, rate));
            }
        }
        let make_packed = |index: usize, serial_us: Option<u64>| {
            let (lengths, factor, expected_tokens) = eval_shape(&input.shapes[index]);
            let rate = serial_us.map_or(0.0, |m| expected_tokens * 1_000_000.0 / m as f64);
            WavePlan {
                groups: vec![Group {
                    kind: GroupKind::Packed,
                    shape: Some(index),
                    mask: lane_mask(live),
                    lengths,
                    surplus: factor,
                    probe: serial_us.is_none(),
                    expected_tokens,
                    duration_us: serial_us,
                }],
                expected_tokens,
                serial_us,
                rate,
                exploration: serial_us.is_none(),
                dense: false,
            }
        };
        if let Some((index, _, _)) = cold {
            return Some(make_packed(index, None));
        }
        let Some((index, expected_tokens, serial_us, _)) = priced else {
            return dense_us.map(|s| dense_plan(live, s));
        };
        match dense_us {
            Some(du) if expected_tokens * du as f64 > live as f64 * serial_us as f64 => {
                Some(make_packed(index, Some(serial_us)))
            }
            Some(du) => Some(dense_plan(live, du)),
            None => Some(make_packed(index, Some(serial_us))),
        }
    }

    #[test]
    fn choose_matches_unpruned_oracle_bit_exact_across_mixed_rungs_and_ceilings() {
        let mut rng: u64 = 0xA076_1D64_78BD_642F;
        let mut next_u64 = || {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            rng
        };
        for &(live, alpha, device_prefix, has_cold) in &[
            (2usize, 1.0f64, true, false),
            (4, 0.0, false, false),
            (8, 0.6, true, true),
            (16, 1.0, false, false),
            (32, 0.6, true, false),
            (32, 1.5, false, true),
            (64, 0.6, true, false),
            (72, 1.0, false, false),
            (128, 0.6, true, false),
            (128, 1.0, false, true),
            (256, 0.6, true, false),
            (256, 0.0, false, false),
            (256, 2.5, true, true),
            (512, 0.6, true, false),
            (512, 1.0, false, false),
            (512, 100.0, true, false),
        ] {
            let f_curves: Vec<[f64; 7]> = (0..live)
                .map(|_| {
                    std::array::from_fn(|_| match next_u64() % 11 {
                        0 => 0.0,
                        1 => 1.0,
                        v => (v as f64) * 0.09,
                    })
                })
                .collect();
            let s_curves: Vec<[f64; 7]> = (0..live)
                .map(|_| {
                    std::array::from_fn(|_| match next_u64() % 11 {
                        0 => 0.0,
                        1 => 1.0,
                        v => (v as f64) * 0.085,
                    })
                })
                .collect();
            let lanes: Vec<WaveLane<'_>> = (0..live)
                .map(|i| WaveLane {
                    ceiling: 1 + (i % 8),
                    forecast: &f_curves[i],
                    survival: &s_curves[i],
                    skipped: 0,
                    width_one: false,
                    speculable: true,
                })
                .collect();
            // Include non-monotone P order (like lexicographic catalogue names),
            // both small P < 8 (when live <= 4) and large P, plus a cold mix.
            let mut shapes = Vec::new();
            for (idx, &mult_num) in [4usize, 6, 1, 2, 3, 5, 8, 2].iter().enumerate() {
                let packed = (live + (live * mult_num) / 2).max(live + 1);
                let us = if has_cold && (idx == 2 || idx == 5) {
                    None
                } else {
                    Some(4_000 + (packed as u64) * 60 + (idx as u64) * 19)
                };
                let samples = if us.is_some() { 8 } else { idx % 2 };
                shapes.push(shape(
                    live,
                    if idx == 6 { 6 } else { 8 },
                    packed,
                    device_prefix,
                    us,
                    samples,
                ));
            }
            let mut dense = vec![None; live + 1];
            dense[live] = Some(5_500 + (live as u64) * 140);
            let wave_in = WaveInput {
                alpha,
                ..input(&lanes, &shapes, &dense)
            };
            let got = choose(&wave_in, 0);
            let exp = oracle_choose(&wave_in, 0);
            match (got, exp) {
                (Some(g), Some(e)) => {
                    assert_eq!(g.groups.len(), e.groups.len());
                    assert_eq!(g.groups[0].kind, e.groups[0].kind);
                    assert_eq!(g.groups[0].shape, e.groups[0].shape);
                    assert_eq!(g.groups[0].mask, e.groups[0].mask);
                    assert_eq!(g.groups[0].lengths, e.groups[0].lengths);
                    assert_eq!(g.groups[0].probe, e.groups[0].probe);
                    assert_eq!(g.expected_tokens.to_bits(), e.expected_tokens.to_bits());
                    assert_eq!(g.serial_us, e.serial_us);
                    assert_eq!(g.rate.to_bits(), e.rate.to_bits());
                    assert_eq!(g.exploration, e.exploration);
                    assert_eq!(g.dense, e.dense);
                }
                (None, None) => {}
                _ => panic!("presence mismatch live={live} alpha={alpha}"),
            }
        }
    }

    #[test]
    #[ignore = "CPU A/B microbenchmark for C64-C2048 full_wave_choice::choose"]
    fn bench_full_wave_choice_c64_to_c2048() {
        use std::hint::black_box;
        use std::time::Instant;

        for live in [64usize, 128, 256, 512] {
            let curves: Vec<[f64; 7]> = (0..live)
                .map(|i| {
                    let p = 0.40 + (i % 29) as f64 * 0.02;
                    std::array::from_fn(|d| (p * 0.90f64.powi(d as i32)).clamp(0.05, 0.99))
                })
                .collect();
            let lanes: Vec<WaveLane<'_>> = curves
                .iter()
                .map(|c| WaveLane {
                    ceiling: 8,
                    forecast: c,
                    survival: c,
                    skipped: 0,
                    width_one: false,
                    speculable: true,
                })
                .collect();
            // Realistic wide rungs: P = 1.5x, 2x, 3x live (binding top-K prefix < total).
            let shapes = [
                shape(
                    live,
                    8,
                    live + live / 2,
                    true,
                    Some(5_000 + live as u64 * 50),
                    8,
                ),
                shape(live, 8, live * 2, true, Some(5_800 + live as u64 * 60), 8),
                shape(live, 8, live * 3, true, Some(6_900 + live as u64 * 72), 8),
                shape(live, 8, live * 8, true, Some(14_000 + live as u64 * 120), 8),
            ];
            let mut dense = vec![None; live + 1];
            dense[live] = Some(10_000 + live as u64 * 120);
            for alpha in [1.0_f64, f64::from(0.6_f32)] {
                let wave_in = WaveInput {
                    alpha,
                    ..input(&lanes, &shapes, &dense)
                };
                for _ in 0..64 {
                    black_box(choose(&wave_in, 0));
                }
                let iters = match live {
                    64 => 20_000u32,
                    128 => 10_000,
                    256 => 5_000,
                    _ => 2_500,
                };
                let t0 = Instant::now();
                let mut sink = 0usize;
                for _ in 0..iters {
                    let plan = choose(&wave_in, 0).unwrap();
                    sink += plan.groups[0].shape.unwrap_or(0);
                    black_box(plan);
                }
                let ns = t0.elapsed().as_secs_f64() * 1e9 / f64::from(iters);
                eprintln!(
                    "full_wave_choice_only live={live} alpha={alpha:.1} ns={ns:.1} iters={iters} sink={sink}"
                );
            }
        }
    }
}
