//! Price an unmeasured rung from its nearest measured neighbour.
//!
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
use std::cmp::{Ordering, Reverse};
use std::time::Instant;

use ember_core::mtp::SpecGraph;

use crate::mtp_cohort::round::WaveShape;
use crate::mtp_serve::{RoundCosts, VerificationPolicy, ROUND_COST_MIN_SAMPLES};
use crate::planner_ledger::wave::ShapeEligibility;

/// Inline stack capacity for shape arrays and seeding indices on typical
/// speculative catalogues without heap allocation.
pub(crate) const INLINE_SHAPES: usize = 128;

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
fn build_wave_shape(
    name: &str,
    graph: &SpecGraph,
    device_prefix: bool,
    host_staged_engram: bool,
    policy: &VerificationPolicy,
    max_width: usize,
    costs: &RoundCosts,
    now: Instant,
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
        .fresh_window_and_median_at(now, name)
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
pub(crate) fn wave_shapes<'a>(
    graphs: impl Iterator<Item = (&'a str, &'a SpecGraph, bool)>,
    host_staged_engram: bool,
    policy: &VerificationPolicy,
    costs: &RoundCosts,
    now: Instant,
    probe: bool,
) -> Vec<WaveShape> {
    let mut shapes = Vec::with_capacity(graphs.size_hint().0);
    wave_shapes_into(
        graphs,
        host_staged_engram,
        policy,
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
    costs: &RoundCosts,
    now: Instant,
    probe: bool,
    out: &mut Vec<WaveShape>,
) {
    out.clear();
    let max_width = policy.draft_tokens.saturating_add(1);
    for (name, graph, device_prefix) in graphs {
        out.push(build_wave_shape(
            name,
            graph,
            device_prefix,
            host_staged_engram,
            policy,
            max_width,
            costs,
            now,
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
    costs: &RoundCosts,
    now: Instant,
    probe: bool,
    buf: &mut [WaveShape],
) -> Option<usize> {
    let len = graphs.len();
    if len > buf.len() {
        return None;
    }
    let max_width = policy.draft_tokens.saturating_add(1);
    for (dst, (name, graph, device_prefix)) in buf[..len].iter_mut().zip(graphs) {
        *dst = build_wave_shape(
            name,
            graph,
            device_prefix,
            host_staged_engram,
            policy,
            max_width,
            costs,
            now,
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
    for shape in shapes.iter_mut() {
        shape.seeded_from = None;
    }
    if probe {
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
        apply_seeds(shapes, &w1[..w1_len], &wide[..wide_len]);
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
        apply_seeds(shapes, &w1, &wide);
    }
}

/// Seed cold shapes strictly from the pre-collected `measured_w1` /
/// `measured_wide` indices. Because every cold shape has `measured_us.is_none()`
/// before this loop, its index is disjoint from both measured lists and a
/// seeded shape can never feed another seed.
fn apply_seeds(shapes: &mut [WaveShape], measured_w1: &[usize], measured_wide: &[usize]) {
    if measured_w1.is_empty() && measured_wide.is_empty() {
        return;
    }
    for index in 0..shapes.len() {
        let shape = shapes[index];
        if shape.batch == 0 || shape.measured_us.is_some() {
            continue;
        }
        let class = if shape.width == 1 {
            measured_w1
        } else {
            measured_wide
        };
        if let Some(from) = neighbour_in_class(shapes, class, &shape) {
            if let Some(micros) = shapes[from].measured_us {
                shapes[index].measured_us = Some(micros);
                shapes[index].seeded_from = Some(from);
            }
        }
    }
}

/// The documented neighbour of one cold shape within its pre-filtered width
/// class: same batch first, then the nearest measured batch on either side,
/// computed in a single pass over `measured`.
fn neighbour_in_class(
    shapes: &[WaveShape],
    measured: &[usize],
    shape: &WaveShape,
) -> Option<usize> {
    let mut same: Option<(usize, (usize, Reverse<usize>, usize))> = None;
    let mut below_batch: Option<usize> = None;
    let mut below_best: Option<(usize, (usize, Reverse<usize>, usize))> = None;
    let mut above_batch: Option<usize> = None;
    let mut above_best: Option<(usize, (usize, Reverse<usize>, usize))> = None;

    for &index in measured {
        let candidate = &shapes[index];
        let key = (
            candidate.packed.abs_diff(shape.packed),
            Reverse(candidate.packed),
            index,
        );
        match candidate.batch.cmp(&shape.batch) {
            Ordering::Equal => {
                if same.is_none_or(|(_, best)| key < best) {
                    same = Some((index, key));
                }
            }
            Ordering::Less => {
                if same.is_some() {
                    continue;
                }
                match below_batch {
                    None => {
                        below_batch = Some(candidate.batch);
                        below_best = Some((index, key));
                    }
                    Some(b) if candidate.batch > b => {
                        below_batch = Some(candidate.batch);
                        below_best = Some((index, key));
                    }
                    Some(b) if candidate.batch == b => {
                        if below_best.is_none_or(|(_, best)| key < best) {
                            below_best = Some((index, key));
                        }
                    }
                    Some(_) => {}
                }
            }
            Ordering::Greater => {
                if same.is_some() {
                    continue;
                }
                match above_batch {
                    None => {
                        above_batch = Some(candidate.batch);
                        above_best = Some((index, key));
                    }
                    Some(b) if candidate.batch < b => {
                        above_batch = Some(candidate.batch);
                        above_best = Some((index, key));
                    }
                    Some(b) if candidate.batch == b => {
                        if above_best.is_none_or(|(_, best)| key < best) {
                            above_best = Some((index, key));
                        }
                    }
                    Some(_) => {}
                }
            }
        }
    }

    if let Some((index, _)) = same {
        return Some(index);
    }
    match (below_best, above_best) {
        (Some((below, _)), Some((above, _))) => {
            if adjacent_key(&shapes[below], shape) <= adjacent_key(&shapes[above], shape) {
                Some(below)
            } else {
                Some(above)
            }
        }
        (Some((below, _)), None) => Some(below),
        (None, Some((above, _))) => Some(above),
        (None, None) => None,
    }
}

/// Order two cross-batch candidates: nearest extent, then larger extent, then
/// nearer batch, then lower batch.
fn adjacent_key(candidate: &WaveShape, shape: &WaveShape) -> (usize, Reverse<usize>, usize, usize) {
    (
        candidate.packed.abs_diff(shape.packed),
        Reverse(candidate.packed),
        candidate.batch.abs_diff(shape.batch),
        candidate.batch,
    )
}

#[cfg(test)]
#[path = "seed_tests.rs"]
mod seed_tests;
