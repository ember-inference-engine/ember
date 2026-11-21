//! Bounded whole-wave per-round shape partition.
//!
//! [`super::choose`] prices one shape's cohort (the reference's `best_cohort`,
//! `helios/src/scheduler/utility.rs:123-144`): it keeps the lanes with the best
//! own yield and leaves the rest to a later round. That is the right local
//! decision but not a wave decision: the round's serial wall is the sum of every
//! launch, so a cohort that is fast per lane can lose to a wider one that
//! advances more lanes per launch.
//!
//! This module prices a **complete** partition of every live lane into ordered
//! launch groups — packed verification, width-one continuation and dense steps —
//! and ranks them by all-lane expected tokens over total serial microseconds.
//! The complete partition is the anti-starvation rule: every lane advances once
//! per round. Packed priority keeps the reference's decode-age term; width-one
//! groups carry the lanes a shape did not take, and lanes without a sidecar are
//! carried by the dense group the wave physically needs.
//!
//! # Objective
//!
//! Maximize `rate(G) = sum(E_plain[g]) * 1e6 / sum(wall_us[g])`, where
//! `E_plain` is the **plain** expected emitted-token count
//! `1 + sum(curve[..length - 1])` (`alpha = 1`) and `wall_us` is the
//! caller-supplied serial wall for the launch: a fresh measured median, or for
//! a dense step the identified legal dense fallback. Every lane contributes at
//! least its pending token. A group without a wall makes the plan an
//! **exploration** candidate: it is ranked by tokens, sorts above every measured
//! plan (the reference's zero-duration `ValueRate` rule, `utility.rs:94-121`),
//! and reports `serial_us = None`, `rate = 0`.
//!
//! `alpha` is applied once per lane and depth in [`Scratch`] and ranks only
//! (a) which lanes a packed cohort takes and (b) the packed rows inside `P`. It
//! is never part of `expected_tokens` or `rate`: the powered sum over-priced
//! the cohort by 14-21 %.
//! `output_token_value` and `decode_age_price` also order packed lanes only.
//!
//! # Bounded search, not a global optimum
//!
//! The family: the whole-wave dense step, the sidecar-preserving continuation
//! (mandatory dense lanes plus one width-one decomposition of the rest), and
//! every packed prefix of every captured graph (full cohorts plus at most one
//! final partial cohort) with the cheapest legal dense/width-one residual. The
//! returned plan is the best in that family, not a proof of wave optimality. It
//! does not consider:
//! - a non-prefix subset of a shape's packed order (a lower-valued lane can win
//!   when the shared `P` rows make the union better;
//! - mixing two or more packed graphs in one round, or more than one final
//!   partial cohort per shape;
//! - a lane-by-lane dense complement (it takes the lowest packed-priority
//!   lanes, which all emit the same one token;
//! - a width-one chunking other than the cheapest whole-count decomposition, or
//!   a width-one graph other than the cheapest measured graph that fits.
//!
//! The exhaustive dimensions are the packed count, the residual mix and the
//! dense baseline; everything else is the reference's greedy ranking.
//!
//! # Safety
//!
//! A dense complement that demotes a packable lane's sidecar is only offered
//! for a measured packed graph, so a cold probe never silently demotes
//! sidecars. Pinned lanes run width one and lanes without a sidecar run dense.
//! A lane at the wait bound is ordered first and never enters the optional
//! dense complement, so a short packed prefix leaves it on the width-one
//! continuation. Zero measurements are unmeasured; probabilities outside
//! `[0, 1]` are clamped.
use std::cmp::Ordering;

#[cfg(test)]
use super::MAX_COHORT_SKIP_ROUNDS;

/// The widest wave this planner prices. Group masks are `u64`.
pub(crate) const MAX_WAVE_LANES: usize = 64;

/// The ABI's widest captured verification width (`SpecGraph::from_name`).
const MAX_SHAPE_WIDTH: usize = 8;
pub(crate) const MAX_DEPTHS: usize = MAX_SHAPE_WIDTH - 1;
const MAX_SLOTS: usize = MAX_WAVE_LANES * MAX_DEPTHS;

/// Which kind of launch a group runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GroupKind {
    /// The ordinary dense decode step: one token per masked lane. Demotes the
    /// sidecar of every lane it carries.
    Dense,
    /// A speculative continuation with no drafts: one token per masked lane,
    /// keeps every sidecar current.
    WidthOne,
    /// A packed verification round. A device-prefix shape stages ceilings and
    /// trims inside its own rows; a host-allocated shape stages the allocation.
    Packed,
}

/// One live lane's forecast and fairness state.
///
/// The slice order is the admission order and the mask bit order. A lane that
/// is `width_one` (grammar, host stop, suppressed retry) only ever lands in a
/// [`GroupKind::WidthOne`] group. A lane that is not `speculable` has no
/// sidecar: it only ever lands in a [`GroupKind::Dense`] group.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WaveLane<'a> {
    /// Legal transitions this lane can verify: `min(remaining output, context
    /// slot, requested drafts + 1)`. The shape's width and packed extent are
    /// applied by the planner, not by the caller.
    pub ceiling: usize,
    /// The device's `proposal_confidence` profile, depth 0 first. A
    /// device-prefix packed shape prices and ranks from this curve. Values
    /// outside `[0, 1]`, and NaN, are clamped; a missing depth prices zero.
    pub forecast: &'a [f64],
    /// The completion record's accepted-survival profile, depth 0 first. A
    /// host-allocated packed shape prices and ranks from this curve. Values
    /// outside `[0, 1]`, and NaN, are clamped; a missing depth prices zero.
    pub survival: &'a [f64],
    /// Consecutive rounds this lane was not in a packed cohort. Used as the
    /// reference's decode-age rank term and forced prefix; the complete
    /// partition is the hard liveness rule.
    pub skipped: u32,
    /// Structurally pinned to the width-one continuation.
    pub width_one: bool,
    /// The lane has a speculative sidecar. A wave containing a live lane
    /// without one runs that lane dense.
    pub speculable: bool,
}

/// One captured shape the planner may launch.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WaveShape {
    /// Captured request rows; a group's mask is at most this wide.
    pub batch: usize,
    /// Verification width; a lane's ceiling is capped by it. Packed shapes use
    /// `2..=8`; a width-one shape is exactly `1`.
    pub width: usize,
    /// Packed token capacity `P`; the host allocation and the priced rows fit
    /// inside it.
    pub packed: usize,
    /// The captured program allocates its own prefix from confidence, so the
    /// host stages the immutable ceiling instead of a host allocation.
    pub device_prefix: bool,
    /// Fresh median whole-round time. `None` is the reference's unmeasured
    /// exploration candidate; `Some(0)` is normalized to `None` because a
    /// zero-duration round has no divisor.
    pub measured_us: Option<u64>,
}

/// The wave being planned.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WaveInput<'a, 'curve> {
    pub lanes: &'a [WaveLane<'curve>],
    /// Captured shapes in the caller's graph order. [`Group::shape`] indexes
    /// this slice.
    pub shapes: &'a [WaveShape],
    /// Caller-supplied serial cover wall for a whole-wave dense decode of
    /// exactly `k` lanes, indexed by lane count (`k = 0` is unused). It is a
    /// measured median when the local dense window is warm, else the
    /// identified legal dense fallback; it is not necessarily a fresh
    /// measurement on every input. `None` is unmeasured and `Some(0)` is
    /// normalized to `None`. This is the dense family's cover for the wave,
    /// not a per-graph estimate.
    pub dense_us: &'a [Option<u64>],
    /// Whether an optional dense complement may demote packable lanes. A
    /// physically required dense complement (lanes with no sidecar) is always
    /// priced; a whole-wave dense plan is always a candidate.
    pub allow_dense_complement: bool,
    /// The reference's adaptive verification exponent for lane and row
    /// ranking. Must be finite and non-negative, else [`plan_round`] refuses.
    pub alpha: f64,
    /// Rank-only price of one expected output token. Must be finite and
    /// non-negative.
    pub output_token_value: f64,
    /// Rank-only price of one millisecond a lane has waited. Must be finite and
    /// non-negative.
    pub decode_age_price: f64,
    /// Consecutive skipped packed rounds at which a lane is forced to the front
    /// of the packed priority order.
    pub force_after: u32,
}

/// One launch in a complete round plan.
#[derive(Clone, Debug)]
pub(crate) struct Group {
    pub kind: GroupKind,
    /// Index into [`WaveInput::shapes`]; `None` for [`GroupKind::Dense`].
    pub shape: Option<usize>,
    /// Bit `i` is set when `lanes[i]` is in this launch.
    pub mask: u64,
    /// Staged host length per lane, indexed like [`WaveInput::lanes`]; zero
    /// outside the mask. For a device-prefix packed shape this is the ceiling
    /// (the captured program trims inside `P`); for a host allocation it is
    /// the priced length.
    pub lengths: Vec<usize>,
    /// Priced emitted tokens (plain survival sum, `alpha = 1`).
    #[cfg(test)]
    pub expected_tokens: f64,
    /// Caller-supplied serial wall for this launch: a fresh measured median for
    /// a captured packed or width-one shape, or the identified legal dense
    /// fallback for a dense step. `None` when no wall is known.
    #[cfg(test)]
    pub duration_us: Option<u64>,
}

/// The selected complete round plan.
#[derive(Clone, Debug)]
pub(crate) struct WavePlan {
    /// Execution order: dense groups first, then packed groups, then width-one
    /// groups. The serial wall is the sum of the group durations, so the order
    /// does not change the price.
    pub groups: Vec<Group>,
    /// Expected emitted tokens across **all** live lanes: every lane is in
    /// exactly one group and contributes at least one token.
    #[cfg(test)]
    pub expected_tokens: f64,
    /// Sum of the groups' supplied serial walls. `None` when any group has no
    /// wall.
    #[cfg(test)]
    pub serial_us: Option<u64>,
    /// `expected_tokens * 1e6 / serial_us`; zero when `serial_us` is `None`.
    #[cfg(test)]
    pub rate: f64,
    /// At least one group has no supplied serial wall.
    #[cfg(test)]
    pub exploration: bool,
    /// The plan is the single whole-wave dense step.
    #[cfg(test)]
    pub dense: bool,
}

#[derive(Clone, Copy, Default)]
struct Slot {
    score: f64,
    depth: u8,
    lane: u8,
}

/// Per-wave precomputation. The powered and plain curve values are computed
/// once per lane and depth, so no candidate loop calls `powf` and no candidate
/// loop re-sums a curve.
struct Scratch {
    priced: [usize; MAX_WAVE_LANES],
    order: [usize; MAX_WAVE_LANES],
    value: [f64; MAX_WAVE_LANES],
    forecast_power: [[f64; MAX_DEPTHS]; MAX_WAVE_LANES],
    survival_power: [[f64; MAX_DEPTHS]; MAX_WAVE_LANES],
    forecast_plain: [[f64; MAX_DEPTHS]; MAX_WAVE_LANES],
    survival_plain: [[f64; MAX_DEPTHS]; MAX_WAVE_LANES],
    slots: [Slot; MAX_SLOTS],
}

impl Scratch {
    fn new(input: &WaveInput<'_, '_>) -> Self {
        let mut scratch = Self {
            priced: [0; MAX_WAVE_LANES],
            order: [0; MAX_WAVE_LANES],
            value: [0.0; MAX_WAVE_LANES],
            forecast_power: [[0.0; MAX_DEPTHS]; MAX_WAVE_LANES],
            survival_power: [[0.0; MAX_DEPTHS]; MAX_WAVE_LANES],
            forecast_plain: [[0.0; MAX_DEPTHS]; MAX_WAVE_LANES],
            survival_plain: [[0.0; MAX_DEPTHS]; MAX_WAVE_LANES],
            slots: [Slot::default(); MAX_SLOTS],
        };
        for (position, lane) in input.lanes.iter().enumerate() {
            for depth in 0..MAX_DEPTHS {
                let forecast = clamp_probability(lane.forecast.get(depth).copied().unwrap_or(0.0));
                let survival = clamp_probability(lane.survival.get(depth).copied().unwrap_or(0.0));
                scratch.forecast_plain[position][depth] = forecast;
                scratch.survival_plain[position][depth] = survival;
                scratch.forecast_power[position][depth] = power(forecast, input.alpha);
                scratch.survival_power[position][depth] = power(survival, input.alpha);
            }
        }
        scratch
    }
}

/// A probability contributes nothing when it is non-positive or not a number.
/// Values above one are not legal survival and are clamped.
fn clamp_probability(probability: f64) -> f64 {
    if probability.is_nan() || probability <= 0.0 {
        0.0
    } else if probability >= 1.0 {
        1.0
    } else {
        probability
    }
}

/// `probability ** alpha` for a clamped probability in `[0, 1]` and a finite
/// non-negative exponent. `0 ** 0` is defined as zero: a slot with no survival
/// is not made equal to a certain one when `alpha = 0`.
fn power(probability: f64, alpha: f64) -> f64 {
    if probability <= 0.0 {
        0.0
    } else if probability >= 1.0 {
        1.0
    } else {
        probability.powf(alpha)
    }
}

fn powered(scratch: &Scratch, lane: usize, device_prefix: bool) -> &[f64; MAX_DEPTHS] {
    if device_prefix {
        &scratch.forecast_power[lane]
    } else {
        &scratch.survival_power[lane]
    }
}

/// `1 + sum(clamped curve[..length - 1])`; the plain token count the plan
/// reports. `length` is bounded by [`MAX_DEPTHS`] + 1 for a valid shape, and a
/// missing depth prices zero.
fn plain_tokens(scratch: &Scratch, lane: usize, device_prefix: bool, length: usize) -> f64 {
    if length == 0 {
        return 0.0;
    }
    let curve = if device_prefix {
        &scratch.forecast_plain[lane]
    } else {
        &scratch.survival_plain[lane]
    };
    1.0 + curve.iter().take(length - 1).sum::<f64>()
}

/// The lane's ceiling under `shape`: the caller's legal ceiling capped by the
/// shape's declared width and packed extent. The ABI's widest verification
/// width bounds the curve arrays, so an outsized caller ceiling is capped here
/// rather than trusted.
fn effective_ceiling(lane: &WaveLane<'_>, shape: &WaveShape) -> usize {
    lane.ceiling
        .min(shape.width)
        .min(shape.packed.max(1))
        .min(MAX_DEPTHS + 1)
}

/// A captured shape's fresh measured wall. Zero is not a divisor; it is the
/// reference's unmeasured exploration candidate.
fn measured(shape: &WaveShape) -> Option<u64> {
    shape.measured_us.filter(|micros| *micros > 0)
}

fn dense_us(input: &WaveInput<'_, '_>, lanes: usize) -> Option<u64> {
    input
        .dense_us
        .get(lanes)
        .copied()
        .flatten()
        .filter(|micros| *micros > 0)
}

/// A captured packed graph is a candidate only when it can give every one of
/// its captured rows a pending token and its width fits the ABI curve arrays.
/// A graph with `packed < batch` is refused: the caller already filters it, and
/// a cohort wider than `P` cannot stage a pending row per lane.
fn valid_packed_shape(shape: &WaveShape) -> bool {
    shape.batch > 0 && (2..=MAX_SHAPE_WIDTH).contains(&shape.width) && shape.packed >= shape.batch
}

/// Price one packed group and leave `scratch.priced[lane]` holding the rows
/// that lane verifies.
fn fill_group(
    shape: &WaveShape,
    lanes: &[WaveLane<'_>],
    selected: &[usize],
    scratch: &mut Scratch,
) -> Option<f64> {
    if selected.is_empty()
        || selected.len() > shape.batch
        || selected.len() > shape.packed
        || shape.width == 0
        || shape.width > MAX_SHAPE_WIDTH
    {
        return None;
    }
    let mut full_rows = 0usize;
    for &lane in selected {
        let ceiling = effective_ceiling(&lanes[lane], shape);
        if ceiling == 0 {
            return None;
        }
        scratch.priced[lane] = ceiling;
        full_rows = full_rows.checked_add(ceiling)?;
    }
    if full_rows > shape.packed {
        // `rounds.rs:133-151`: every lane owns its pending row; the remaining
        // `P - lanes` rows go to the highest marginal `survival ** alpha`
        // positions. Equal scores prefer the shallower position, then the
        // earlier lane. The comparator is a total order on (lane, depth), so an
        // unstable sort is deterministic and allocates nothing.
        let mut slot_count = 0usize;
        for &lane in selected {
            let ceiling = effective_ceiling(&lanes[lane], shape);
            for depth in 0..ceiling.saturating_sub(1) {
                if slot_count == MAX_SLOTS {
                    return None;
                }
                scratch.slots[slot_count] = Slot {
                    score: powered(scratch, lane, shape.device_prefix)[depth],
                    depth: depth as u8,
                    lane: lane as u8,
                };
                slot_count += 1;
            }
        }
        let slots = &mut scratch.slots[..slot_count];
        slots.sort_unstable_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| left.depth.cmp(&right.depth))
                .then_with(|| left.lane.cmp(&right.lane))
        });
        for &lane in selected {
            scratch.priced[lane] = 1;
        }
        let remaining = shape.packed - selected.len();
        for slot in slots.iter().take(remaining) {
            scratch.priced[slot.lane as usize] += 1;
        }
    }
    let mut total = 0.0;
    for &lane in selected {
        total += plain_tokens(scratch, lane, shape.device_prefix, scratch.priced[lane]);
    }
    Some(total)
}

/// The reference's per-lane `LaneValue`: expected output-token value plus the
/// decode-age term. A lane at the wait bound outranks every forecast.
fn lane_value(
    lane: &WaveLane<'_>,
    powered: &[f64; MAX_DEPTHS],
    shape: &WaveShape,
    input: &WaveInput<'_, '_>,
) -> f64 {
    if lane.skipped >= input.force_after {
        return f64::INFINITY;
    }
    let ceiling = effective_ceiling(lane, shape);
    let tokens = 1.0 + powered[..ceiling.saturating_sub(1)].iter().sum::<f64>();
    let duration_ms = measured(shape).map_or(0.0, |micros| micros as f64 / 1e3);
    input.output_token_value * tokens
        + input.decode_age_price * duration_ms * f64::from(lane.skipped)
}

/// Sort the packable lanes for `shape` into `scratch.order`; return how many
/// there are. Forced lanes first, then the shape's own expected yield, then
/// admission order.
fn packed_order(shape: &WaveShape, input: &WaveInput<'_, '_>, scratch: &mut Scratch) -> usize {
    let Scratch {
        order,
        value,
        forecast_power,
        survival_power,
        ..
    } = scratch;
    let mut count = 0usize;
    for (position, lane) in input.lanes.iter().enumerate() {
        if lane.width_one || !lane.speculable {
            continue;
        }
        let curve = if shape.device_prefix {
            &forecast_power[position]
        } else {
            &survival_power[position]
        };
        value[position] = lane_value(lane, curve, shape, input);
        order[count] = position;
        count += 1;
    }
    order[..count].sort_unstable_by(|&left, &right| {
        value[right]
            .total_cmp(&value[left])
            .then_with(|| left.cmp(&right))
    });
    count
}

#[derive(Clone, Copy)]
struct WidthOnePrice {
    micros: u64,
    shape: usize,
}

/// The cheapest measured width-one decomposition for every lane count.
///
/// `single[k]` is the cheapest measured width-one graph that can carry a chunk
/// of `k` lanes in one launch. The dynamic program then finds the cheapest
/// partition of a count into chunks. Greedily taking full largest-batch chunks
/// is not optimal: with a 5-row graph at 6 ms and an 8-row graph at 10 ms, nine
/// lanes cost 16 ms greedily (8 + 1) but 12 ms as 5 + 4.
struct WidthOne {
    single: [Option<WidthOnePrice>; MAX_WAVE_LANES + 1],
    wall: [Option<u64>; MAX_WAVE_LANES + 1],
    groups: [usize; MAX_WAVE_LANES + 1],
    /// The first chunk size the cheapest decomposition of this count takes.
    step: [u8; MAX_WAVE_LANES + 1],
}

impl WidthOne {
    fn new(input: &WaveInput<'_, '_>, n: usize) -> Self {
        let mut single = [None::<WidthOnePrice>; MAX_WAVE_LANES + 1];
        for (index, shape) in input.shapes.iter().enumerate() {
            if shape.width != 1 || shape.batch == 0 {
                continue;
            }
            let Some(micros) = measured(shape) else {
                continue;
            };
            let limit = shape.batch.min(shape.packed).min(n).min(MAX_WAVE_LANES);
            let candidate = WidthOnePrice {
                micros,
                shape: index,
            };
            for slot in &mut single[1..limit + 1] {
                let replace = match *slot {
                    None => true,
                    Some(current) => {
                        width_one_rank(input, candidate) < width_one_rank(input, current)
                    }
                };
                if replace {
                    *slot = Some(candidate);
                }
            }
        }
        let mut wall = [None::<u64>; MAX_WAVE_LANES + 1];
        let mut groups = [0usize; MAX_WAVE_LANES + 1];
        let mut step = [0u8; MAX_WAVE_LANES + 1];
        wall[0] = Some(0);
        for count in 1..=n {
            let mut best: Option<(u64, usize, u8)> = None;
            for chunk in 1..=count.min(MAX_WAVE_LANES) {
                let Some(price) = single[chunk] else {
                    continue;
                };
                let Some(previous) = wall[count - chunk] else {
                    continue;
                };
                let candidate = (
                    previous.saturating_add(price.micros),
                    groups[count - chunk] + 1,
                    chunk as u8,
                );
                let better = match best {
                    None => true,
                    Some((best_wall, best_groups, best_step)) => {
                        candidate.0 < best_wall
                            || (candidate.0 == best_wall
                                && (candidate.1 < best_groups
                                    || (candidate.1 == best_groups && candidate.2 > best_step)))
                    }
                };
                if better {
                    best = Some(candidate);
                }
            }
            if let Some((micros, count_groups, chunk)) = best {
                wall[count] = Some(micros);
                groups[count] = count_groups;
                step[count] = chunk;
            }
        }
        Self {
            single,
            wall,
            groups,
            step,
        }
    }
}

/// Deterministic choice among width-one graphs that all fit a chunk: cheapest
/// measured wall, then the tightest captured batch, then catalogue order.
fn width_one_rank(input: &WaveInput<'_, '_>, price: WidthOnePrice) -> (u64, usize, usize) {
    (price.micros, input.shapes[price.shape].batch, price.shape)
}

/// Cheap residual table: for every unpacked packable lane count `u`, the
/// cheapest legal mix of a dense complement and a width-one continuation,
/// together with the dense extras it takes beyond the physically required
/// no-sidecar lanes. `pinned` lanes are always part of the width-one
/// continuation, so they are priced here even though they can never join a
/// packed cohort. Variant 1 covers only the mandatory dense lanes; variant 0
/// allows an optional demotion of unpacked speculable lanes.
struct Remainder {
    wall: [[Option<u64>; MAX_WAVE_LANES + 1]; 2],
    extra: [[usize; MAX_WAVE_LANES + 1]; 2],
    groups: [[usize; MAX_WAVE_LANES + 1]; 2],
}

impl Remainder {
    fn new(input: &WaveInput<'_, '_>, stats: Stats, width_one: &WidthOne) -> Self {
        let mut table = Self {
            wall: [[None; MAX_WAVE_LANES + 1]; 2],
            extra: [[0; MAX_WAVE_LANES + 1]; 2],
            groups: [[0; MAX_WAVE_LANES + 1]; 2],
        };
        let mandatory = stats.dense_only;
        // A demoted lane is a sidecar lane outside the packed prefix. The tail
        // starts at `spec_wide - max_extra`, which is at or past the forced
        // count, so the optional complement never demotes a forced lane.
        let max_extra = stats.spec_wide.saturating_sub(stats.forced);
        for unpacked in 0..=stats.spec_wide {
            let continuation = stats.pinned + unpacked;
            let dense = if mandatory == 0 {
                Some(0)
            } else {
                dense_us(input, mandatory)
            };
            let base = match (dense, width_one.wall[continuation]) {
                (Some(dense), Some(rest)) => Some(dense.saturating_add(rest)),
                _ => None,
            };
            table.wall[1][unpacked] = base;
            table.extra[1][unpacked] = 0;
            table.groups[1][unpacked] = usize::from(mandatory > 0) + width_one.groups[continuation];

            let mut best_wall = base;
            let mut best_extra = 0usize;
            let mut best_groups = table.groups[1][unpacked];
            if input.allow_dense_complement {
                for extra in 1..=unpacked.min(max_extra) {
                    let Some(dense) = dense_us(input, mandatory + extra) else {
                        continue;
                    };
                    let Some(rest) = width_one.wall[continuation - extra] else {
                        continue;
                    };
                    let wall = dense.saturating_add(rest);
                    if best_wall.is_none_or(|current| wall < current) {
                        best_wall = Some(wall);
                        best_extra = extra;
                        best_groups = 1 + width_one.groups[continuation - extra];
                    }
                }
            }
            table.wall[0][unpacked] = best_wall;
            table.extra[0][unpacked] = best_extra;
            table.groups[0][unpacked] = best_groups;
        }
        table
    }
}

/// Counts that define the complete partition's mandatory lanes.
#[derive(Clone, Copy)]
struct Stats {
    /// Width-one pinned lanes.
    pinned: usize,
    /// Live lanes with no sidecar (they can only run dense).
    dense_only: usize,
    /// Lanes that may join a packed cohort (not pinned, speculable).
    spec_wide: usize,
    /// Packable lanes at or past the wait bound. The optional dense complement
    /// may not demote one, and the packed order puts them first.
    forced: usize,
}

impl Stats {
    fn of(input: &WaveInput<'_, '_>) -> Self {
        let mut stats = Self {
            pinned: 0,
            dense_only: 0,
            spec_wide: 0,
            forced: 0,
        };
        for lane in input.lanes {
            if lane.width_one {
                stats.pinned += 1;
            } else if lane.speculable {
                stats.spec_wide += 1;
                if lane.skipped >= input.force_after {
                    stats.forced += 1;
                }
            } else {
                stats.dense_only += 1;
            }
        }
        stats
    }
}

#[derive(Clone, Copy, Debug)]
struct Score {
    tokens: f64,
    duration_us: Option<u64>,
    groups: usize,
}

impl Score {
    fn exploration(self) -> bool {
        self.duration_us.is_none()
    }

    fn rate(self) -> f64 {
        match self.duration_us {
            Some(micros) if micros > 0 => self.tokens * 1_000_000.0 / micros as f64,
            _ => 0.0,
        }
    }
}

/// The reference's zero-duration exploration candidate sorts above a measured
/// plan; otherwise the plan with the higher all-lane tokens per serial second
/// wins. Ties keep the earlier candidate, which is why the candidate order is
/// fixed and the sidecar-preserving continuation is enumerated before the
/// packed sweeps.
fn better(candidate: &Score, current: &Score) -> bool {
    if candidate.exploration() != current.exploration() {
        return candidate.exploration();
    }
    if candidate.exploration() {
        let ordering = candidate.tokens.total_cmp(&current.tokens);
        if ordering != Ordering::Equal {
            return ordering.is_gt();
        }
        return candidate.groups < current.groups;
    }
    let ordering = candidate.rate().total_cmp(&current.rate());
    if ordering != Ordering::Equal {
        return ordering.is_gt();
    }
    let ordering = candidate.tokens.total_cmp(&current.tokens);
    if ordering != Ordering::Equal {
        return ordering.is_gt();
    }
    if candidate.groups != current.groups {
        return candidate.groups < current.groups;
    }
    candidate.duration_us < current.duration_us
}

fn keep(best: &mut Option<(Score, Candidate)>, score: Score, candidate: Candidate) {
    if best
        .as_ref()
        .is_none_or(|(current, _)| better(&score, current))
    {
        *best = Some((score, candidate));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Candidate {
    /// The deliberate whole-wave dense step.
    Dense,
    /// The mandatory dense lanes plus a width-one continuation for every other
    /// lane; the sidecar-preserving fallback.
    Residual,
    Packed {
        primary: usize,
        count: usize,
        /// Speculable lanes in the dense complement beyond the physically
        /// required (no-sidecar) ones.
        extra_dense: usize,
    },
}

/// Sweep one captured packed graph: every prefix size, its full cohorts plus at
/// most one final partial cohort of the same graph, and a precomputed cheapest
/// residual. The shape is validated before the first candidate is kept, so a
/// refused shape leaves no partial state.
fn consider_packed_shape(
    input: &WaveInput<'_, '_>,
    remainder: &Remainder,
    primary: usize,
    shape: &WaveShape,
    scratch: &mut Scratch,
    best: &mut Option<(Score, Candidate)>,
) {
    if !valid_packed_shape(shape) {
        return;
    }
    let spec_wide = packed_order(shape, input, scratch);
    if spec_wide == 0 {
        return;
    }
    let batch = shape.batch;
    let mut selected = [0usize; MAX_WAVE_LANES];
    let mut prefix = [0.0f64; MAX_WAVE_LANES + 1];
    let mut full = 0usize;
    // A demotion is only offered for a measured graph; a cold probe keeps every
    // sidecar on the width-one continuation.
    let variant = usize::from(!(measured(shape).is_some() && input.allow_dense_complement));
    // An exploration candidate outranks every measured plan, so once one is
    // kept a measured shape cannot win; an unmeasured shape still competes on
    // tokens.
    if measured(shape).is_some() && best.as_ref().is_some_and(|(score, _)| score.exploration()) {
        return;
    }
    for count in 1..=spec_wide {
        let groups = count.div_ceil(batch);
        let packed_wall = measured(shape).map(|micros| micros.saturating_mul(groups as u64));
        let unpacked = spec_wide - count;
        let Some(rest) = remainder.wall[variant][unpacked] else {
            continue;
        };
        let duration_us = packed_wall.map(|packed| packed.saturating_add(rest));
        // Every packed lane prices at most `MAX_DEPTHS + 1` tokens, so a
        // candidate whose best possible rate is already below the kept plan
        // cannot win. The bound is strict: an equal rate still competes on
        // tokens and group count.
        if let (Some((current, _)), Some(duration)) = (best.as_ref(), duration_us) {
            if !current.exploration() && duration > 0 {
                let upper = input.lanes.len() as f64 + MAX_DEPTHS as f64 * count as f64;
                if upper * 1_000_000.0 / (duration as f64) < current.rate() {
                    continue;
                }
            }
        }
        // Full cohorts are priced only when a surviving count needs them.
        let needed = count / batch;
        while full < needed {
            let start = full * batch;
            selected[..batch].copy_from_slice(&scratch.order[start..start + batch]);
            let Some(tokens) = fill_group(shape, input.lanes, &selected[..batch], scratch) else {
                return;
            };
            prefix[full + 1] = prefix[full] + tokens;
            full += 1;
        }
        let remainder_lanes = count % batch;
        let partial = if remainder_lanes == 0 {
            0.0
        } else {
            let start = count - remainder_lanes;
            selected[..remainder_lanes].copy_from_slice(&scratch.order[start..count]);
            let Some(tokens) =
                fill_group(shape, input.lanes, &selected[..remainder_lanes], scratch)
            else {
                return;
            };
            tokens
        };
        let packed_tokens = prefix[count / batch] + partial;
        let score = Score {
            tokens: packed_tokens + (input.lanes.len() - count) as f64,
            duration_us,
            groups: groups + remainder.groups[variant][unpacked],
        };
        keep(
            best,
            score,
            Candidate::Packed {
                primary,
                count,
                extra_dense: remainder.extra[variant][unpacked],
            },
        );
    }
}

/// Plan the round: a complete partition of every live lane, ranked by all-lane
/// expected tokens over the sum of the groups' supplied serial walls.
///
/// The family is finite and bounded: the whole-wave dense step, the
/// sidecar-preserving continuation, and every packed prefix of every captured
/// packed graph (full cohorts plus one final partial cohort of the same graph)
/// with the cheapest legal width-one/dense residual for its unpacked lanes. A
/// dense complement that demotes a packable lane is only offered when its
/// packed graph is measured. The best plan in this family is returned; see the
/// module documentation for what the family does not contain.
///
/// `None` means no legal complete partition: an empty or oversized wave, a
/// lane with no legal transition, a pinned lane without a sidecar, an invalid
/// ranking parameter, or a wave whose every group lacks a supplied wall (the
/// caller's deterministic fallback owns that case).
pub(crate) fn plan_round(input: &WaveInput<'_, '_>) -> Option<WavePlan> {
    let lanes = input.lanes;
    let n = lanes.len();
    if n == 0 || n > MAX_WAVE_LANES {
        return None;
    }
    if !input.alpha.is_finite() || input.alpha < 0.0 {
        return None;
    }
    if !input.output_token_value.is_finite() || input.output_token_value < 0.0 {
        return None;
    }
    if !input.decode_age_price.is_finite() || input.decode_age_price < 0.0 {
        return None;
    }
    if lanes.iter().any(|lane| lane.ceiling == 0) {
        return None;
    }
    // A pinned lane can only run the width-one continuation, which needs its
    // sidecar. A wave that cannot stage it is not a planner choice.
    if lanes.iter().any(|lane| lane.width_one && !lane.speculable) {
        return None;
    }
    let stats = Stats::of(input);
    let width_one = WidthOne::new(input, n);
    let remainder = Remainder::new(input, stats, &width_one);
    let mut best: Option<(Score, Candidate)> = None;

    // The deliberate whole-wave dense decision. It is a supplied-cover
    // baseline, not an exploration candidate: an unmeasured dense step never
    // outranks a measured speculative plan and never silently demotes
    // sidecars.
    if stats.pinned == 0 {
        if let Some(micros) = dense_us(input, n) {
            keep(
                &mut best,
                Score {
                    tokens: n as f64,
                    duration_us: Some(micros),
                    groups: 1,
                },
                Candidate::Dense,
            );
        }
    }

    // The sidecar-preserving cover: the mandatory dense lanes, then a width-one
    // continuation for every other lane. This is the fallback when no packed
    // shape prices above it, and it is the only candidate for a pinned plus
    // dense-only wave.
    if let Some(wall) = remainder.wall[1][stats.spec_wide] {
        keep(
            &mut best,
            Score {
                tokens: n as f64,
                duration_us: Some(wall),
                groups: remainder.groups[1][stats.spec_wide],
            },
            Candidate::Residual,
        );
    }

    let mut scratch = Scratch::new(input);
    for (primary, shape) in input.shapes.iter().enumerate() {
        consider_packed_shape(input, &remainder, primary, shape, &mut scratch, &mut best);
    }

    let (_score, candidate) = best?;
    let groups = build_groups(input, stats, &width_one, candidate, &mut scratch)?;
    Some(WavePlan {
        groups,
        #[cfg(test)]
        expected_tokens: _score.tokens,
        #[cfg(test)]
        serial_us: _score.duration_us,
        #[cfg(test)]
        rate: _score.rate(),
        #[cfg(test)]
        exploration: _score.exploration(),
        #[cfg(test)]
        dense: matches!(candidate, Candidate::Dense),
    })
}

fn lane_mask(lane: usize) -> u64 {
    1u64 << lane
}

fn push_dense_group(
    lanes: &[usize],
    _duration_us: Option<u64>,
    groups: &mut Vec<Group>,
    width: usize,
) {
    let mut lengths = vec![0usize; width];
    let mut mask = 0u64;
    for &lane in lanes {
        lengths[lane] = 1;
        mask |= lane_mask(lane);
    }
    groups.push(Group {
        kind: GroupKind::Dense,
        shape: None,
        mask,
        lengths,
        #[cfg(test)]
        expected_tokens: lanes.len() as f64,
        #[cfg(test)]
        duration_us: _duration_us,
    });
}

fn push_packed_group(
    shape_index: usize,
    shape: &WaveShape,
    input: &WaveInput<'_, '_>,
    selected: &[usize],
    scratch: &mut Scratch,
    groups: &mut Vec<Group>,
) -> Option<()> {
    let _tokens = fill_group(shape, input.lanes, selected, scratch)?;
    let mut lengths = vec![0usize; input.lanes.len()];
    let mut mask = 0u64;
    for &lane in selected {
        lengths[lane] = if shape.device_prefix {
            effective_ceiling(&input.lanes[lane], shape)
        } else {
            scratch.priced[lane]
        };
        mask |= lane_mask(lane);
    }
    groups.push(Group {
        kind: GroupKind::Packed,
        shape: Some(shape_index),
        mask,
        lengths,
        #[cfg(test)]
        expected_tokens: _tokens,
        #[cfg(test)]
        duration_us: measured(shape),
    });
    Some(())
}

/// Push the cheapest measured width-one decomposition for `lanes`. The table
/// was priced once for the wave, so the sum of these groups is exactly the
/// residual the candidate score used.
fn push_width_one_groups(
    input: &WaveInput<'_, '_>,
    width_one: &WidthOne,
    lanes: &[usize],
    groups: &mut Vec<Group>,
) -> Option<()> {
    let mut at = 0usize;
    while at < lanes.len() {
        let remaining = lanes.len() - at;
        let step = usize::from(width_one.step[remaining]);
        if step == 0 || step > remaining {
            return None;
        }
        let price = width_one.single[step]?;
        let chunk = &lanes[at..at + step];
        let mut lengths = vec![0usize; input.lanes.len()];
        let mut mask = 0u64;
        for &lane in chunk {
            lengths[lane] = 1;
            mask |= lane_mask(lane);
        }
        groups.push(Group {
            kind: GroupKind::WidthOne,
            shape: Some(price.shape),
            mask,
            lengths,
            #[cfg(test)]
            expected_tokens: chunk.len() as f64,
            #[cfg(test)]
            duration_us: Some(price.micros),
        });
        at += step;
    }
    Some(())
}

fn build_groups(
    input: &WaveInput<'_, '_>,
    stats: Stats,
    width_one: &WidthOne,
    candidate: Candidate,
    scratch: &mut Scratch,
) -> Option<Vec<Group>> {
    let n = input.lanes.len();
    let mut groups = Vec::new();
    let mut assigned = [false; MAX_WAVE_LANES];
    match candidate {
        Candidate::Dense => {
            let micros = dense_us(input, n)?;
            let lanes: Vec<usize> = (0..n).collect();
            push_dense_group(&lanes, Some(micros), &mut groups, n);
            for lane in lanes {
                assigned[lane] = true;
            }
        }
        Candidate::Residual => {
            let dense = stats.dense_only;
            if dense > 0 {
                let dense_lanes: Vec<usize> = (0..n)
                    .filter(|&position| {
                        !input.lanes[position].width_one && !input.lanes[position].speculable
                    })
                    .collect();
                if dense_lanes.len() != dense {
                    return None;
                }
                push_dense_group(&dense_lanes, Some(dense_us(input, dense)?), &mut groups, n);
                for &lane in &dense_lanes {
                    assigned[lane] = true;
                }
            }
            let continuation: Vec<usize> = (0..n).filter(|&position| !assigned[position]).collect();
            if continuation.len() != stats.pinned + stats.spec_wide {
                return None;
            }
            push_width_one_groups(input, width_one, &continuation, &mut groups)?;
            for lane in continuation {
                assigned[lane] = true;
            }
        }
        Candidate::Packed {
            primary,
            count,
            extra_dense,
        } => {
            let shape = input.shapes.get(primary)?;
            if !valid_packed_shape(shape) {
                return None;
            }
            let spec_wide = packed_order(shape, input, scratch);
            if count > spec_wide {
                return None;
            }
            if extra_dense > spec_wide - count {
                return None;
            }
            // The remainder caps an optional complement below the forced
            // count; keep the invariant even for a directly constructed
            // candidate.
            if extra_dense > spec_wide - stats.forced {
                return None;
            }
            // Dense complement first: the no-sidecar lanes plus the lowest
            // packed-priority speculable lanes the plan chose to demote. The
            // remainder caps the complement at `spec_wide - forced`, so the
            // tail never demotes a forced lane.
            let dense = stats.dense_only + extra_dense;
            if dense > 0 {
                let mut dense_lanes = Vec::with_capacity(dense);
                for (position, lane) in input.lanes.iter().enumerate() {
                    if !lane.width_one && !lane.speculable {
                        dense_lanes.push(position);
                        assigned[position] = true;
                    }
                }
                for &lane in &scratch.order[spec_wide - extra_dense..spec_wide] {
                    dense_lanes.push(lane);
                    assigned[lane] = true;
                }
                if dense_lanes.len() != dense {
                    return None;
                }
                push_dense_group(&dense_lanes, Some(dense_us(input, dense)?), &mut groups, n);
            }
            let full = count / shape.batch;
            let remainder = count % shape.batch;
            let mut selected = [0usize; MAX_WAVE_LANES];
            for chunk in 0..full {
                let start = chunk * shape.batch;
                selected[..shape.batch].copy_from_slice(&scratch.order[start..start + shape.batch]);
                push_packed_group(
                    primary,
                    shape,
                    input,
                    &selected[..shape.batch],
                    scratch,
                    &mut groups,
                )?;
                for lane in &selected[..shape.batch] {
                    assigned[*lane] = true;
                }
            }
            if remainder > 0 {
                let start = full * shape.batch;
                selected[..remainder].copy_from_slice(&scratch.order[start..count]);
                push_packed_group(
                    primary,
                    shape,
                    input,
                    &selected[..remainder],
                    scratch,
                    &mut groups,
                )?;
                for lane in &selected[..remainder] {
                    assigned[*lane] = true;
                }
            }
            // Every lane the round did not pack continues at width one.
            let continuation: Vec<usize> = (0..n).filter(|&position| !assigned[position]).collect();
            let expected = stats.pinned + (spec_wide - count - extra_dense);
            if continuation.len() != expected {
                return None;
            }
            push_width_one_groups(input, width_one, &continuation, &mut groups)?;
            for lane in continuation {
                assigned[lane] = true;
            }
        }
    }

    let mut covered = [0u8; MAX_WAVE_LANES];
    for group in &groups {
        for (lane, count) in covered[..n].iter_mut().enumerate() {
            if group.mask & lane_mask(lane) != 0 {
                *count += 1;
            }
        }
    }
    if covered[..n].iter().any(|&count| count != 1) {
        return None;
    }

    Some(groups)
}

pub(crate) mod measured;
pub(crate) mod online;

#[cfg(test)]
#[path = "round_tests.rs"]
mod round_tests;
