//! Price an unmeasured rung from its nearest measured neighbour.
//!
//! A package that adds or renames graphs (#542's B6/B12/B24 rungs) leaves
//! every new rung cold while the boot's cost table still holds the rungs it
//! has served. [`super::round`]'s exploration rule sorts a cold rung above
//! every measured plan (`utility.rs:94-121`), so a whole family of new rungs
//! is explored back-to-back before any of them can be priced. The reference
//! does not pay that: a captured shape is one point on a known wall curve, and
//! the neighbouring rungs' walls bound it.
//!
//! [`seed_unmeasured`] copies a measured neighbour's fresh median onto the
//! cold rung's [`WaveShape::measured_us`] and records the receipt in
//! [`WaveShape::seeded_from`]. The planners then rank it by that estimate like
//! any other wall, except that a seeded price never unlocks the optional dense
//! complement (`round::consider_packed_shape`); the safety invariant stays "a
//! measured packed graph may demote a sidecar".
//!
//! The neighbour rules, in order:
//! 1. **Same batch, adjacent budget.** Among the measured rungs of the same
//!    batch and the same width class (width one, or draft-bearing), the
//!    nearest `packed` extent. Equal distance takes the larger extent: a
//!    larger `P` is the more expensive neighbour, so the seed errs high and a
//!    cold rung cannot win on an under-priced wall. An exact catalogue tie
//!    keeps the earlier shape.
//! 2. **Adjacent batch, same budget.** The nearest measured batch below and
//!    the nearest measured batch above that have a measured rung of the same
//!    width class. Each side offers its nearest `packed` extent (equal
//!    distance takes the larger extent, as above); between the two sides the
//!    nearest extent wins, then the larger extent, then the nearer batch,
//!    then the lower batch. The lower batch is the last tie-break because the
//!    ladder's incumbent side is the cheaper one to defend.
//! 3. **Width one.** A `speculative{B}x1` continuation has no draft rows, so
//!    it only seeds from another width-one shape (rules 1-2 over width-one
//!    shapes). A packed neighbour would price a different kind of round.
//!
//! A rung with no measured neighbour in its own width class stays
//! unmeasured and keeps today's exploration behaviour exactly.
//!
//! A **probe** round ([`crate::mtp_serve::ROUND_COST_PROBE_PERIOD`] on
//! [`RoundCosts::rounds`]) skips every seed: the seeded rungs revert to
//! unmeasured, so the existing least-sampled-first exploration measures one of
//! them. That is the same clock and period the one-lane width chooser uses
//! (`mtp_serve/spec.rs::plan_one_lane`), and it is the only round on which a
//! rung whose neighbours are measured is explored.
//!
//! [`wave_shapes`] is the serving boundary's whole shape construction: one
//! entry per captured graph in catalogue order, the policy's launchability
//! filter, the fresh cost window, and then the seeds. It is a free function so
//! the CPU tests drive the same code the boot does.
use std::cmp::Reverse;
use std::time::Instant;

use ember_core::mtp::SpecGraph;

use crate::mtp_cohort::round::WaveShape;
use crate::mtp_serve::{RoundCosts, VerificationPolicy, ROUND_COST_MIN_SAMPLES};
use crate::planner_ledger::wave::ShapeEligibility;

/// Inline stack capacity for shape arrays and seeding indices on typical
/// speculative catalogues without heap allocation.
pub(crate) const INLINE_SHAPES: usize = 128;

/// Policy width ceiling including the catalogue's validated SA split-verifier
/// extension depth, mirroring `SelectionCatalog::policy_max_width` and
/// `cohort_defaults::policy_max_width`.
#[inline]
pub(crate) fn policy_max_width(policy: &VerificationPolicy, sa_extension_depth: usize) -> usize {
    if policy.draft_tokens == 0 {
        1
    } else {
        policy
            .draft_tokens
            .saturating_add(1)
            .saturating_add(sa_extension_depth)
            .min(crate::mtp_serve::MAX_SPECULATIVE_WIDTH)
    }
}

/// Zero placeholder for an unlaunchable catalogue entry.
pub(crate) const EMPTY_WAVE_SHAPE: WaveShape = WaveShape {
    batch: 0,
    width: 0,
    packed: 0,
    drafts: 0,
    device_prefix: false,
    measured_us: None,
    samples: 0,
    seeded_from: None,
};

#[inline]
#[allow(clippy::too_many_arguments)]
fn build_wave_shape(
    name: &str,
    graph: &SpecGraph,
    device_prefix: bool,
    host_staged_engram: bool,
    policy: &VerificationPolicy,
    max_width: usize,
    costs: &RoundCosts,
    clock: crate::mtp_serve::FreshClock,
    cost_cursor: &mut usize,
) -> WaveShape {
    let launchable = ShapeEligibility::of(
        graph,
        device_prefix,
        policy.max_verification_tokens,
        max_width,
        host_staged_engram,
    )
    .launchable;
    if !launchable {
        return EMPTY_WAVE_SHAPE;
    }
    let (samples, median) = costs
        .fresh_window_and_median_cursor_clock(clock, name, cost_cursor)
        .unwrap_or((0, None));
    let measured_us = if samples >= ROUND_COST_MIN_SAMPLES {
        median
    } else {
        None
    };
    WaveShape {
        batch: graph.batch,
        width: graph.width,
        packed: graph.packed,
        drafts: graph.drafts,
        device_prefix,
        measured_us,
        samples,
        seeded_from: None,
    }
}

/// Build the wave's shapes in catalogue order and seed the cold rungs.
///
/// `graphs` yields `(name, captured shape, device_prefix)` in the catalogue's
/// order; the returned slice keeps that order because `Group::shape` indexes
/// it. A rejected graph ([`ShapeEligibility::of`]: outside the policy's width,
/// rows or budget, or a host-staged Engram package's multi-lane round) is a
/// zero placeholder, not a removed entry, for the same reason.
/// `sa_extension_depth` is the catalogue's validated SA split-verifier tail
/// extension depth; it widens the policy ceiling so those verifiers stay
/// launchable.
pub(crate) fn wave_shapes<'a>(
    graphs: impl Iterator<Item = (&'a str, &'a SpecGraph, bool)>,
    host_staged_engram: bool,
    policy: &VerificationPolicy,
    sa_extension_depth: usize,
    costs: &RoundCosts,
    now: Instant,
    probe: bool,
) -> Vec<WaveShape> {
    let mut shapes = Vec::with_capacity(graphs.size_hint().0);
    wave_shapes_into(
        graphs,
        host_staged_engram,
        policy,
        sa_extension_depth,
        costs,
        now,
        probe,
        &mut shapes,
    );
    shapes
}

/// Populate `out` with catalogue-ordered wave shapes and seed the cold rungs.
pub(crate) fn wave_shapes_into<'a>(
    graphs: impl Iterator<Item = (&'a str, &'a SpecGraph, bool)>,
    host_staged_engram: bool,
    policy: &VerificationPolicy,
    sa_extension_depth: usize,
    costs: &RoundCosts,
    now: Instant,
    probe: bool,
    out: &mut Vec<WaveShape>,
) {
    out.clear();
    let max_width = policy_max_width(policy, sa_extension_depth);
    let clock = costs.fresh_clock(now);
    let mut cost_cursor = 0usize;
    for (name, graph, device_prefix) in graphs {
        out.push(build_wave_shape(
            name,
            graph,
            device_prefix,
            host_staged_engram,
            policy,
            max_width,
            costs,
            clock,
            &mut cost_cursor,
        ));
    }
    seed_unmeasured(out, probe);
}

/// Populate a caller-owned slice with catalogue-ordered wave shapes and seed
/// the cold rungs without heap allocation. Returns `Some(count)` when every
/// graph fits in `buf`, or `None` if the iterator exceeds `buf.len()`.
pub(crate) fn wave_shapes_slice<'a>(
    graphs: impl ExactSizeIterator<Item = (&'a str, &'a SpecGraph, bool)>,
    host_staged_engram: bool,
    policy: &VerificationPolicy,
    sa_extension_depth: usize,
    costs: &RoundCosts,
    now: Instant,
    probe: bool,
    buf: &mut [WaveShape],
) -> Option<usize> {
    let len = graphs.len();
    if len > buf.len() {
        return None;
    }
    let max_width = policy_max_width(policy, sa_extension_depth);
    let clock = costs.fresh_clock(now);
    let mut cost_cursor = 0usize;
    for (dst, (name, graph, device_prefix)) in buf[..len].iter_mut().zip(graphs) {
        *dst = build_wave_shape(
            name,
            graph,
            device_prefix,
            host_staged_engram,
            policy,
            max_width,
            costs,
            clock,
            &mut cost_cursor,
        );
    }
    seed_unmeasured(&mut buf[..len], probe);
    Some(len)
}

/// Copy a measured neighbour's wall onto every cold rung, unless `probe`.
///
/// Pure over the shape slice: no clock, no cost table, no catalogue. A seeded
/// rung keeps `samples == 0`, so the next round's cost window still reports it
/// as unmeasured; only a real committed round raises the count. The two-pass
/// form matters: a seed never feeds another seed, so an estimate cannot walk
/// along the ladder.
pub(crate) fn seed_unmeasured(shapes: &mut [WaveShape], probe: bool) {
    let mut has_cold = false;
    for shape in shapes.iter_mut() {
        shape.seeded_from = None;
        has_cold |= shape.batch != 0 && shape.measured_us.is_none();
    }
    if probe || !has_cold {
        return;
    }
    if shapes.len() <= INLINE_SHAPES {
        let mut w1 = [0usize; INLINE_SHAPES];
        let mut wide = [0usize; INLINE_SHAPES];
        let mut w1_len = 0usize;
        let mut wide_len = 0usize;
        for (index, shape) in shapes.iter().enumerate() {
            if shape.batch > 0 && shape.measured_us.is_some_and(|micros| micros > 0) {
                if shape.width == 1 {
                    w1[w1_len] = index;
                    w1_len += 1;
                } else {
                    wide[wide_len] = index;
                    wide_len += 1;
                }
            }
        }
        seed_class(shapes, &mut w1[..w1_len], true);
        seed_class(shapes, &mut wide[..wide_len], false);
    } else {
        let mut w1 = Vec::new();
        let mut wide = Vec::new();
        for (index, shape) in shapes.iter().enumerate() {
            if shape.batch > 0 && shape.measured_us.is_some_and(|micros| micros > 0) {
                if shape.width == 1 {
                    w1.push(index);
                } else {
                    wide.push(index);
                }
            }
        }
        seed_class(shapes, &mut w1, true);
        seed_class(shapes, &mut wide, false);
    }
}

/// Index only original measurements: a seed never becomes another rung's donor.
fn seed_class(shapes: &mut [WaveShape], measured: &mut [usize], width_one: bool) {
    if measured.is_empty() {
        return;
    }
    if let &[from] = &*measured {
        let price = shapes[from].measured_us;
        for shape in shapes {
            if shape.batch != 0 && shape.measured_us.is_none() && (shape.width == 1) == width_one {
                shape.measured_us = price;
                shape.seeded_from = Some(from);
            }
        }
        return;
    }
    // Serving catalogues are already in batch order.
    if !measured.is_sorted_by_key(|&i| shapes[i].batch) {
        measured.sort_unstable_by_key(|&i| shapes[i].batch);
    }

    let mut batch = 0;
    let mut candidates: &[usize] = &[];
    for i in 0..shapes.len() {
        let shape = &shapes[i];
        if shape.batch == 0 || shape.measured_us.is_some() || (shape.width == 1) != width_one {
            continue;
        }
        if batch != shape.batch {
            batch = shape.batch;
            candidates = neighbouring_batches(shapes, measured, batch);
        }
        if let Some(&from) = candidates.iter().min_by_key(|&&j| {
            let donor = &shapes[j];
            (
                donor.packed.abs_diff(shape.packed),
                Reverse(donor.packed),
                donor.batch.abs_diff(batch),
                donor.batch,
                j,
            )
        }) {
            shapes[i].measured_us = shapes[from].measured_us;
            shapes[i].seeded_from = Some(from);
        }
    }
}

/// The exact batch if present; otherwise the closest batch on each side.
fn neighbouring_batches<'a>(
    shapes: &[WaveShape],
    measured: &'a [usize],
    batch: usize,
) -> &'a [usize] {
    let split = measured.partition_point(|&i| shapes[i].batch < batch);
    let (lower, upper) = measured.split_at(split);
    let end = upper.first().map_or(0, |&first| {
        upper.partition_point(|&i| shapes[i].batch == shapes[first].batch)
    });
    if upper.first().is_some_and(|&i| shapes[i].batch == batch) {
        return &upper[..end];
    }
    let start = lower.last().map_or(0, |&last| {
        lower.partition_point(|&i| shapes[i].batch < shapes[last].batch)
    });
    &measured[start..split + end]
}

#[cfg(test)]
#[path = "seed_tests.rs"]
mod seed_tests;
