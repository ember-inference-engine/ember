//! Lazy sorted mass curves for the packed-surplus correction.
//!
//! A packed wave can leave some of its physical rows unspent. Whether the
//! remaining rows are worth taking depends on how concentrated the device and
//! host confidence curves are: the top slice of lanes absorbs more device mass
//! than host mass when the drafter is under-priced. Each queried depth keeps
//! the two descending cumulative curves until new evidence invalidates them.

use super::{Pair, Pricing, D};
use std::cmp::Ordering;

/// Cap on queued incremental ring updates before falling back to a single
/// rebuild on next query. Strictly below `HISTORY` (256), so a pair cannot be
/// both added and evicted before `apply_curve_delta` consumes its delta, and
/// unqueried tables keep bounded memory.
const MAX_INCREMENTAL_OPS: usize = 64;

/// One depth's descending cumulative mass curves.
///
/// Both prefix curves start with a zero at index zero. A deeper table appends
/// the first `depth` entries of every pair that reached that depth, so the flat
/// population has `samples * depth` entries. The pair count (not the flat
/// length) is the sample count used to locate the top slice.
#[derive(Debug, Default)]
pub(super) struct Table {
    pub(super) ready: bool,
    initialized: bool,
    samples: usize,
    actual_sorted: Vec<f64>,
    host_sorted: Vec<f64>,
    actual_prefix: Vec<f64>,
    host_prefix: Vec<f64>,
    pending_ops: usize,
    add_actual: Vec<f64>,
    del_actual: Vec<f64>,
    add_host: Vec<f64>,
    del_host: Vec<f64>,
    merge_scratch: Vec<f64>,
}

impl Table {
    fn invalidate_full(&mut self) {
        self.ready = false;
        self.initialized = false;
        self.pending_ops = 0;
        self.add_actual.clear();
        self.del_actual.clear();
        self.add_host.clear();
        self.del_host.clear();
    }

    pub(super) fn record_one(&mut self, added: (f64, f64), evicted: Option<(f64, f64)>) {
        if !self.initialized {
            self.ready = false;
            return;
        }
        if self.pending_ops >= MAX_INCREMENTAL_OPS {
            self.invalidate_full();
            return;
        }
        self.ready = false;
        self.pending_ops += 1;
        self.add_actual.push(added.0);
        self.add_host.push(added.1);
        if let Some((ev_actual, ev_host)) = evicted {
            self.del_actual.push(ev_actual);
            self.del_host.push(ev_host);
        }
    }

    pub(super) fn record_deep(
        &mut self,
        added: Option<(&[f32], &[f32])>,
        evicted: Option<(&[f32], &[f32])>,
    ) {
        if added.is_none() && evicted.is_none() {
            return;
        }
        if !self.initialized {
            self.ready = false;
            return;
        }
        if self.pending_ops >= MAX_INCREMENTAL_OPS {
            self.invalidate_full();
            return;
        }
        self.ready = false;
        self.pending_ops += 1;
        if let Some((add_actual, add_host)) = added {
            self.add_actual
                .extend(add_actual.iter().copied().map(f64::from));
            self.add_host
                .extend(add_host.iter().copied().map(f64::from));
        }
        if let Some((ev_actual, ev_host)) = evicted {
            self.del_actual
                .extend(ev_actual.iter().copied().map(f64::from));
            self.del_host.extend(ev_host.iter().copied().map(f64::from));
        }
    }

    /// Bring this depth's descending curves up to date, either by merging the
    /// small delta from recent `observe()` calls or by rebuilding cold from the
    /// bounded histories.
    fn prepare(&mut self, depth: usize, one: &[(f32, f32)], deep: &[Pair]) {
        if self.initialized {
            let ok_actual = apply_curve_delta(
                &mut self.actual_sorted,
                &mut self.actual_prefix,
                &mut self.add_actual,
                &mut self.del_actual,
                &mut self.merge_scratch,
            );
            let ok_host = ok_actual
                && apply_curve_delta(
                    &mut self.host_sorted,
                    &mut self.host_prefix,
                    &mut self.add_host,
                    &mut self.del_host,
                    &mut self.merge_scratch,
                );
            self.pending_ops = 0;
            if ok_host {
                self.samples = self.actual_sorted.len() / depth;
                self.ready = true;
                return;
            }
            self.invalidate_full();
        }
        self.rebuild(depth, one, deep);
    }

    /// Cold rebuild from the bounded histories.
    ///
    /// The allocations are retained across invalidations: the curves are
    /// cleared and refilled in place, then sorted only when at least four rows
    /// contribute. An under-supported table is still marked ready so repeated
    /// queries return neutral without rescanning the rings.
    fn rebuild(&mut self, depth: usize, one: &[(f32, f32)], deep: &[Pair]) {
        self.actual_sorted.clear();
        self.host_sorted.clear();
        self.add_actual.clear();
        self.del_actual.clear();
        self.add_host.clear();
        self.del_host.clear();
        self.pending_ops = 0;
        if depth == 1 {
            self.actual_sorted.reserve(one.len());
            self.host_sorted.reserve(one.len());
            for &(actual, host) in one {
                self.actual_sorted.push(f64::from(actual));
                self.host_sorted.push(f64::from(host));
            }
        } else {
            for pair in deep.iter().filter(|pair| pair.depth >= depth) {
                self.actual_sorted
                    .extend(pair.actual[..depth].iter().copied().map(f64::from));
                self.host_sorted
                    .extend(pair.host[..depth].iter().copied().map(f64::from));
            }
        }
        self.samples = self.actual_sorted.len() / depth;
        if self.samples >= 4 {
            sort_and_prefix(&mut self.actual_sorted, &mut self.actual_prefix);
            sort_and_prefix(&mut self.host_sorted, &mut self.host_prefix);
            self.initialized = true;
        } else {
            self.initialized = false;
        }
        self.ready = true;
    }

    /// Apply lane smoothing to this depth's cached curves.
    fn factor(&self, lanes: usize, budget: usize, alpha: f64) -> f64 {
        let position = budget as f64 * self.samples as f64 / lanes as f64;
        let index = position as usize;
        // A position at or past the total mass has no partial slice to
        // interpolate; a larger query is never extrapolated from this depth.
        if index >= self.actual_prefix.len() - 1 {
            return 1.0;
        }
        let fraction = position.fract();
        let top_host = mass(&self.host_prefix, index, fraction);
        let total_actual = self.actual_prefix[self.actual_prefix.len() - 1];
        let total_host = self.host_prefix[self.host_prefix.len() - 1];
        if total_actual <= 1e-9 || total_host <= 1e-9 || top_host <= 1e-9 {
            return 1.0;
        }
        let top_actual = mass(&self.actual_prefix, index, fraction);
        let ratio = top_actual * total_host / (top_host * total_actual);
        (1.0 + (1.0 - 1.0 / lanes as f64) * alpha.min(1.0) * (ratio - 1.0)).clamp(1.0, 2.0)
    }
}

/// Sort one flat population descending and build its zero-anchored prefix sums.
fn sort_and_prefix(sorted: &mut [f64], prefix: &mut Vec<f64>) {
    sorted.sort_unstable_by(|left, right| right.total_cmp(left));
    prefix.clear();
    prefix.reserve(sorted.len() + 1);
    prefix.push(0.0);
    let mut running = 0.0;
    for &value in sorted.iter() {
        running += value;
        prefix.push(running);
    }
}

/// Merge `add` and `del` into descending `sorted` and refresh `prefix` from the
/// earliest touched index onward in exact left-to-right IEEE-754 order.
fn apply_curve_delta(
    sorted: &mut Vec<f64>,
    prefix: &mut Vec<f64>,
    add: &mut Vec<f64>,
    del: &mut Vec<f64>,
    scratch: &mut Vec<f64>,
) -> bool {
    if add.is_empty() && del.is_empty() {
        return true;
    }
    add.sort_unstable_by(|left, right| right.total_cmp(left));
    del.sort_unstable_by(|left, right| right.total_cmp(left));

    // Cancel identical bit patterns between added and deleted entries so
    // repeated values (e.g. clamped 1.0s) shrink the touched suffix.
    let (mut aw, mut dw, mut ai, mut di) = (0usize, 0usize, 0usize, 0usize);
    while ai < add.len() && di < del.len() {
        match del[di].total_cmp(&add[ai]) {
            Ordering::Equal => {
                ai += 1;
                di += 1;
            }
            Ordering::Less => {
                add[aw] = add[ai];
                aw += 1;
                ai += 1;
            }
            Ordering::Greater => {
                del[dw] = del[di];
                dw += 1;
                di += 1;
            }
        }
    }
    while ai < add.len() {
        add[aw] = add[ai];
        aw += 1;
        ai += 1;
    }
    while di < del.len() {
        del[dw] = del[di];
        dw += 1;
        di += 1;
    }
    add.truncate(aw);
    del.truncate(dw);
    if add.is_empty() && del.is_empty() {
        return true;
    }

    let max_changed = match (add.first().copied(), del.first().copied()) {
        (Some(a), Some(d)) => {
            if a.total_cmp(&d).is_ge() {
                a
            } else {
                d
            }
        }
        (Some(a), None) => a,
        (None, Some(d)) => d,
        (None, None) => return true,
    };
    let lo = sorted.partition_point(|x| x.total_cmp(&max_changed).is_gt());

    scratch.clear();
    let mut si = lo;
    let mut ai = 0usize;
    let mut di = 0usize;
    while ai < add.len() || di < del.len() {
        if di < del.len() && si < sorted.len() && sorted[si].to_bits() == del[di].to_bits() {
            si += 1;
            di += 1;
        } else if ai < add.len() && (si >= sorted.len() || add[ai].total_cmp(&sorted[si]).is_gt()) {
            scratch.push(add[ai]);
            ai += 1;
        } else if si < sorted.len() {
            scratch.push(sorted[si]);
            si += 1;
        } else {
            return false;
        }
    }

    let old_span = si - lo;
    let new_span = scratch.len();
    if new_span == old_span {
        sorted[lo..si].copy_from_slice(scratch);
    } else if new_span < old_span {
        let tail_len = sorted.len() - si;
        sorted[lo..lo + new_span].copy_from_slice(scratch);
        sorted.copy_within(si..si + tail_len, lo + new_span);
        sorted.truncate(lo + new_span + tail_len);
    } else {
        let grow = new_span - old_span;
        let old_len = sorted.len();
        sorted.resize(old_len + grow, 0.0);
        sorted.copy_within(si..old_len, si + grow);
        sorted[lo..lo + new_span].copy_from_slice(scratch);
    }
    add.clear();
    del.clear();

    prefix.resize(sorted.len() + 1, 0.0);
    let mut running = prefix[lo];
    for (dst, &val) in prefix[lo + 1..].iter_mut().zip(&sorted[lo..]) {
        running += val;
        *dst = running;
    }
    true
}

/// Interpolate the cumulative mass between sample `index` and the next.
fn mass(curve: &[f64], index: usize, fraction: f64) -> f64 {
    curve[index] + fraction * (curve[index + 1] - curve[index])
}

impl Pricing {
    /// The packed-surplus multiplier at one queried depth, lane count, row
    /// budget and confidence exponent.
    pub(crate) fn factor(&self, depth: usize, lanes: usize, budget: usize, alpha: f64) -> f64 {
        let max_depth = depth.min(D);
        if lanes < 2 || budget == 0 || max_depth == 0 {
            return 1.0;
        }
        // Only a binding budget has concentration value. Use the deepest
        // eligible distribution with four observations, not the first depth
        // that could consume the budget.
        let binding_depth = budget / lanes + 1;
        let mut tables = self.tables.borrow_mut();
        if tables.len() < max_depth {
            tables.resize_with(max_depth, Table::default);
        }
        for d in (binding_depth..=max_depth).rev() {
            let table = &mut tables[d - 1];
            if !table.ready {
                table.prepare(d, &self.one.entries, &self.deep.entries);
            }
            if table.samples >= 4 {
                return table.factor(lanes, budget, alpha);
            }
        }
        1.0
    }
}
