//! Lazy sorted mass curves for the packed-surplus correction.
//!
//! A packed wave can leave some of its physical rows unspent. Whether the
//! remaining rows are worth taking depends on how concentrated the device and
//! host confidence curves are: the top slice of lanes absorbs more device mass
//! than host mass when the drafter is under-priced. Each queried depth keeps
//! the two descending cumulative curves until new evidence invalidates them.

use super::{Pair, Pricing, D};
use std::cmp::Reverse;

/// Cap on queued incremental ring updates before falling back to a single
/// rebuild on next query. Strictly below `HISTORY` (256), so a pair cannot be
/// both added and evicted before `apply_curve_delta` consumes its delta, and
/// unqueried tables keep bounded memory.
const MAX_INCREMENTAL_OPS: usize = 64;

/// Store the key used by `f64::total_cmp` once, rather than reconstructing it
/// on every comparison in both sorts and the incremental history merge. The
/// sign-dependent flip is its own inverse (it leaves the sign bit alone).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Mass(i64);

impl Mass {
    fn flip(bits: i64) -> i64 {
        bits ^ ((bits >> 63) as u64 >> 1) as i64
    }

    fn new(value: f64) -> Self {
        Self(Self::flip(value.to_bits() as i64))
    }

    fn value(self) -> f64 {
        f64::from_bits(Self::flip(self.0) as u64)
    }

    fn from_sample(value: f32) -> Self {
        Self::new(f64::from(value))
    }
}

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
    actual_sorted: Vec<Mass>,
    host_sorted: Vec<Mass>,
    actual_prefix: Vec<f64>,
    host_prefix: Vec<f64>,
    pending_ops: usize,
    add_actual: Vec<Mass>,
    del_actual: Vec<Mass>,
    add_host: Vec<Mass>,
    del_host: Vec<Mass>,
    merge_scratch: Vec<Mass>,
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
        self.add_actual.push(Mass::new(added.0));
        self.add_host.push(Mass::new(added.1));
        if let Some((ev_actual, ev_host)) = evicted {
            self.del_actual.push(Mass::new(ev_actual));
            self.del_host.push(Mass::new(ev_host));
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
                .extend(add_actual.iter().copied().map(Mass::from_sample));
            self.add_host
                .extend(add_host.iter().copied().map(Mass::from_sample));
        }
        if let Some((ev_actual, ev_host)) = evicted {
            self.del_actual
                .extend(ev_actual.iter().copied().map(Mass::from_sample));
            self.del_host
                .extend(ev_host.iter().copied().map(Mass::from_sample));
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
                self.actual_sorted.push(Mass::from_sample(actual));
                self.host_sorted.push(Mass::from_sample(host));
            }
        } else {
            for pair in deep.iter().filter(|pair| pair.depth >= depth) {
                self.actual_sorted
                    .extend(pair.actual[..depth].iter().copied().map(Mass::from_sample));
                self.host_sorted
                    .extend(pair.host[..depth].iter().copied().map(Mass::from_sample));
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
fn sort_and_prefix(sorted: &mut [Mass], prefix: &mut Vec<f64>) {
    sorted.sort_unstable_by_key(|&mass| Reverse(mass));
    prefix.clear();
    prefix.reserve(sorted.len() + 1);
    prefix.push(0.0);
    let mut running = 0.0;
    for &value in sorted.iter() {
        running += value.value();
        prefix.push(running);
    }
}

/// Merge `add` and `del` into descending `sorted` and refresh `prefix` from the
/// earliest touched index onward in exact left-to-right IEEE-754 order.
fn apply_curve_delta(
    sorted: &mut Vec<Mass>,
    prefix: &mut Vec<f64>,
    add: &mut Vec<Mass>,
    del: &mut Vec<Mass>,
    scratch: &mut Vec<Mass>,
) -> bool {
    if add.is_empty() && del.is_empty() {
        return true;
    }
    add.sort_unstable_by_key(|&mass| Reverse(mass));
    del.sort_unstable_by_key(|&mass| Reverse(mass));

    // Leading cancellations leave the prefix sums above the first real
    // change intact. Cancel later equal keys as we merge, without a
    // separate pass that compacts both ordered queues.
    let common = add
        .iter()
        .zip(del.iter())
        .take_while(|(a, d)| a == d)
        .count();
    let (adds, dels) = (&add[common..], &del[common..]);
    let Some(&max_changed) = adds.first().max(dels.first()) else {
        add.clear();
        del.clear();
        return true;
    };
    let lo = sorted.partition_point(|x| *x > max_changed);

    scratch.clear();
    scratch.extend_from_slice(&sorted[..lo]);
    let mut si = lo;
    let mut ai = 0usize;
    let mut di = 0usize;
    loop {
        let (change, deleting) = match (adds.get(ai), dels.get(di)) {
            (Some(a), Some(d)) if a == d => {
                ai += 1;
                di += 1;
                continue;
            }
            (Some(a), Some(d)) if a > d => (*a, false),
            (_, Some(d)) => (*d, true),
            (Some(a), None) => (*a, false),
            (None, None) => break,
        };
        let start = si;
        while si < sorted.len() && sorted[si] > change {
            si += 1;
        }
        scratch.extend_from_slice(&sorted[start..si]);
        if deleting {
            if si == sorted.len() || sorted[si] != change {
                return false;
            }
            si += 1;
            di += 1;
        } else {
            scratch.push(change);
            ai += 1;
        }
    }

    scratch.extend_from_slice(&sorted[si..]);
    std::mem::swap(sorted, scratch);
    add.clear();
    del.clear();

    prefix.resize(sorted.len() + 1, 0.0);
    let mut running = prefix[lo];
    for (dst, &val) in prefix[lo + 1..].iter_mut().zip(&sorted[lo..]) {
        running += val.value();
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
        if binding_depth > max_depth {
            return 1.0;
        }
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

#[cfg(test)]
mod mass_tests {
    use super::Mass;

    #[test]
    fn ordered_mass_preserves_total_order_and_exact_value_bits() {
        let values = [
            f64::from_bits(0xfff8_0000_0000_0001),
            f64::NEG_INFINITY,
            -1.0,
            -0.0,
            0.0,
            f64::from_bits(1),
            1.0,
            f64::INFINITY,
            f64::from_bits(0x7ff0_0000_0000_0001),
            f64::NAN,
        ];
        for &left in &values {
            assert_eq!(Mass::new(left).value().to_bits(), left.to_bits());
            for &right in &values {
                assert_eq!(
                    Mass::new(left).cmp(&Mass::new(right)),
                    left.total_cmp(&right)
                );
            }
        }
    }

    #[test]
    fn merged_changes_cancel_duplicates_without_losing_retained_runs() {
        let masses = |values: &[f64]| values.iter().copied().map(Mass::new).collect::<Vec<_>>();
        let mut sorted = masses(&[1., 0.9, 0.8, 0.7, 0.6, 0.6, 0.5, 0.4, 0.3, 0., -0.]);
        let mut prefix = Vec::new();
        super::sort_and_prefix(&mut sorted, &mut prefix);
        let mut add = masses(&[0.7, 0.3, 0.6, 0.45, 0.7, 0.9, 0.3, 0.2, 0.]);
        let mut del = masses(&[0.9, 0.8, 0.7, 0.6, 0.6, 0.3, 0., -0.]);
        let mut scratch = Vec::new();
        assert!(super::apply_curve_delta(
            &mut sorted,
            &mut prefix,
            &mut add,
            &mut del,
            &mut scratch
        ));
        let mut expected = masses(&[1., 0.9, 0.7, 0.7, 0.6, 0.5, 0.45, 0.4, 0.3, 0.3, 0.2, 0.]);
        let mut sums = Vec::new();
        super::sort_and_prefix(&mut expected, &mut sums);
        assert_eq!(sorted, expected);
        assert!(prefix
            .iter()
            .map(|p| p.to_bits())
            .eq(sums.iter().map(|p| p.to_bits())));

        // The absent deletion below the leading pair must still request a
        // cold rebuild; do not install a partially merged population.
        add.push(Mass::new(0.9));
        del.extend(masses(&[0.9, -0.]));
        assert!(!super::apply_curve_delta(
            &mut sorted,
            &mut prefix,
            &mut add,
            &mut del,
            &mut scratch
        ));
        assert_eq!(sorted, expected);
    }

    #[test]
    fn non_binding_factor_avoids_table_allocation_and_slot_turnover_reuses_request_buffers() {
        use super::super::{Feedback, RoundCalibration};
        use super::Pricing;
        use crate::mtp_serve::AcceptanceProfile;

        let mut pricing = Pricing::default();
        let mut forecast = AcceptanceProfile::default();
        forecast.observe_round(7, 4, true, 1, None);
        let wide_conf = [
            0.95f32, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30,
            0.25,
        ];

        for step in 0..8u32 {
            let mut round = RoundCalibration::default();
            for slot in 0..4usize {
                let conf_scale = 1.0 - (slot as f32) * 0.08;
                let row_conf: Vec<f32> = wide_conf.iter().map(|&c| c * conf_scale).collect();
                pricing.observe(
                    &mut round,
                    slot,
                    1,
                    &forecast,
                    Feedback {
                        confidence: &row_conf,
                        survival: None,
                        observed: 10,
                        accepted: 3 + (slot % 4),
                        generated_before: step * 4,
                    },
                );
            }
            pricing.finish(round);
        }

        // Non-binding query (`binding_depth = 64 / 4 + 1 = 17 > 15`) must return
        // `1.0` without borrowing or populating `self.tables`.
        assert_eq!(pricing.factor(15, 4, 64, 1.0), 1.0);
        assert!(
            pricing.tables.borrow().is_empty(),
            "non-binding factor query must not allocate surplus tables"
        );

        // Slot generation turnover reuses the existing `estimates` and `at` Vec
        // allocations when the new depth fits within existing capacity, while
        // resetting all per-depth estimates cleanly.
        let (est_ptr, at_ptr) = {
            let req = pricing.requests[0].as_ref().unwrap();
            (req.estimates.as_ptr(), req.at.as_ptr())
        };
        let mut turnover_round = RoundCalibration::default();
        pricing.observe(
            &mut turnover_round,
            0,
            2,
            &forecast,
            Feedback {
                confidence: &wide_conf[..10],
                survival: None,
                observed: 4,
                accepted: 2,
                generated_before: 100,
            },
        );
        pricing.finish(turnover_round);
        {
            let req = pricing.requests[0].as_ref().unwrap();
            assert_eq!(req.generation, 2);
            assert_eq!(req.first_at, 100);
            assert_eq!(req.estimates.len(), 10);
            assert_eq!(req.at.len(), 10);
            assert_eq!(req.estimates.as_ptr(), est_ptr);
            assert_eq!(req.at.as_ptr(), at_ptr);
            // Unobserved depths 4..10 stay cold (`weight == 0.0`) after turnover.
            assert_eq!(req.estimates[4].weight, 0.0);
        }

        // Binding query matches a cold snapshot rebuild bit-for-bit.
        let live_factor = pricing.factor(15, 8, 16, 1.0);
        let cold = Pricing::from_snapshot(&pricing.snapshot());
        let cold_factor = cold.factor(15, 8, 16, 1.0);
        assert_eq!(live_factor.to_bits(), cold_factor.to_bits());
    }
}
