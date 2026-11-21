//! The reference scheduler's per-round cohort mask.
//!
//! `helios` chooses, per round, **which** live lanes take the speculative
//! round. `scheduler/rounds.rs:296-436` enumerates every measured packed shape,
//! and for each shape `scheduler/utility.rs:123-144` keeps the best subset of
//! up to `shape.batch` lanes by their expected yield; `policy.rs:1055` uses the
//! same `best_cohort` for its mixed shapes. A lane whose expected yield is low
//! stays out of the mask and is planned again in a later round.
//!
//! The per-lane ceiling is the reference's `speculative_tokens`
//! (`scheduler.rs:2109-2123`): the requested width bounded by the remaining
//! context, the remaining output budget and the pending-round state. Ember
//! already has all three through `ember_core::mtp::lane_ceiling`, and it has
//! the two acceptance curves (`ServingLane::forecast` from the device's
//! `proposal_confidence` frame, `ServingLane::survival` from the completion
//! record) that the reference keeps per request (`rounds.rs:206-224`).
//!
//! One input has no exact Ember counterpart: the reference's proportional-fair
//! service price (`policy.rs:366-430`, `utility.rs:1-61`). Ember ranks lanes by
//! their own expected tokens and uses the rounds a lane has been left out of
//! (`ServingLane::skipped`) as the decode-age term, so a starved lane rises in
//! the order instead of being pinned out forever. This is a ranking input, not
//! a second throughput model.
//!
//! The packed prefix allocation is the reference's `prefix_lengths_with_values`
//! (`rounds.rs:133-151`): a lane starts at its pending row, and the remaining
//! `P - lanes` rows go to the highest marginal `survival ** alpha` prefix
//! positions. A device-prefix graph receives the full legal ceiling because its
//! captured program trims the actual prefix from its own confidence
//! (`rounds.rs:104-115`); a host-allocated graph receives the host allocation.
//! Both are priced by the allocation, so a shape never expects more tokens
//! than its `P` rows can verify.
use anyhow::{bail, Result};
use ember_core::mtp;

use crate::mtp_serve::{NamedSpecGraph, ServingLane, SpeculativeCatalog, VerificationPolicy};

/// The whole-wave round planner: complete partitions over packed, width-one
/// and dense groups, priced by all-lane tokens over the serial wall.
pub(crate) mod round;

#[cfg(test)]
mod oracle_tests;

/// A lane left out of the mask for this many committed boundaries is forced
/// into the next one. The reference lets the decode-age price grow until the
/// starved lane outranks its siblings (`utility.rs:78-92`); Ember's age price is
/// the fixed official 0.1, which is too weak to lift a lane whose forecast is
/// far below a sibling's. The cap is the same rule stated as a bound: no live
/// lane waits more than this many rounds, which is what keeps a masked cohort's
/// p95 near the dense plan's. `plan_cohort` also refuses a shape too narrow to
/// hold every forced lane.
pub(crate) const MAX_COHORT_SKIP_ROUNDS: u32 = 2;

/// One live lane's inputs for a mask decision.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LaneInput<'a> {
    /// Position in the caller's lane slice; this is the bit `mask` sets.
    /// Equal values break ties by this position. The reference breaks them by
    /// physical request slot (`utility.rs:132`); Ember's lane slice is already
    /// in admission order, its stable order for the wave.
    pub position: usize,
    /// The lane's legal ceiling before the graph's width is applied:
    /// `min(requested drafts + 1, context, remaining output, pending state)`.
    pub ceiling: usize,
    /// Cumulative per-depth survival, depth 0 first. `curve[0]` is the first
    /// draft position after the pending token.
    pub survival: &'a [f64],
    /// Completed rounds this lane was left out of. Reset by a committed round.
    pub skipped: u32,
}

/// One captured packed shape the scheduler may launch.
#[derive(Clone, Debug)]
pub(crate) struct ShapeInput {
    /// Physical rows the graph captured; the mask is at most this wide.
    pub batch: usize,
    /// Verification width; a lane's ceiling is also capped by it.
    pub width: usize,
    /// Packed token capacity `P`.
    pub packed: usize,
    /// The captured program allocates its own prefix from confidence, so the
    /// host stages the immutable ceiling instead of a host allocation.
    pub device_prefix: bool,
    /// Fresh median round time, microseconds. `None` is the reference's
    /// zero-duration exploration candidate (`utility.rs:100-118`).
    pub duration_us: Option<u64>,
}

/// One shape's selected mask and the price that ranks it.
#[derive(Clone, Debug)]
pub(crate) struct Choice {
    /// Bit `i` is set when `lanes[i]` is in the mask.
    pub mask: u64,
    /// Per-lane input length; zero outside the mask. Indexed by position, not
    /// by compact submission row.
    pub lengths: Vec<usize>,
    /// Expected emitted tokens across the mask, the token yield the guard
    /// prices against a measured step and the replay reports. It is the plain
    /// survival sum (`alpha = 1`): `alpha` only ranks lanes and rows, and a
    /// powered sum is a score, not a token count. This excludes the age term.
    pub expected_tokens: f64,
    /// The reference's `ValueRate`: scored value per millisecond minus half the
    /// decode-age price for the round, or the raw value when the shape is
    /// unmeasured.
    pub rate: ValueRate,
}

/// The reference's expected emitted tokens for a prefix of `length` inputs:
/// `1 + sum(curve[..length - 1] ** alpha)` (`rounds.rs:439-442`).
#[must_use]
pub(crate) fn expected_tokens(survival: &[f64], length: usize, alpha: f64) -> f64 {
    if length == 0 {
        return 0.0;
    }
    let powered = survival
        .iter()
        .take(length.saturating_sub(1))
        .map(|probability| probability.powf(alpha))
        .sum::<f64>();
    1.0 + powered
}

/// Choose one shape's cohort mask and per-lane lengths.
///
/// This is `rounds.rs:296-436` for one measured shape: rank the lanes by their
/// own expected yield, keep the best `min(shape.batch, lanes.len())`, then
/// allocate the packed rows across that mask. A lane at
/// [`MAX_COHORT_SKIP_ROUNDS`] is forced ahead of the yield order, and
/// `plan_cohort` refuses a shape too narrow to hold every forced lane. `None`
/// means no lane can take this shape (every ceiling is zero), which the caller
/// treats as a refusal, not a silent dense step.
#[must_use]
pub(crate) fn choose(
    shape: &ShapeInput,
    lanes: &[LaneInput<'_>],
    alpha: f64,
    output_token_value: f64,
    decode_age_price: f64,
) -> Option<Choice> {
    if lanes.is_empty() || shape.batch == 0 || shape.width == 0 {
        return None;
    }
    let duration_ms = shape.duration_us.map_or(0.0, |micros| micros as f64 / 1e3);
    let mut ceiling = Vec::with_capacity(lanes.len());
    let mut value = Vec::with_capacity(lanes.len());
    for lane in lanes {
        let length = lane.ceiling.min(shape.width);
        ceiling.push(length);
        // `LaneValue::decode` (`utility.rs:78-81`) is the output-token value
        // plus the delivery and decode-age terms. The delivery term has no
        // Ember input; the skipped-round count is the age term, priced at the
        // round's own duration so it grows only across rounds the lane missed.
        let tokens = expected_tokens(lane.survival, length, alpha);
        let age_ms = duration_ms * f64::from(lane.skipped);
        // A lane at the wait bound outranks every forecast: the mask must take
        // it, or the starved lane's p95 has no bound.
        value.push(if lane.skipped >= MAX_COHORT_SKIP_ROUNDS {
            f64::INFINITY
        } else {
            output_token_value * tokens + decode_age_price * age_ms
        });
    }
    // The reference's capacity is the shape's batch, not the live count: a
    // four-row graph may run a two-lane cohort.
    let capacity = shape.batch.min(lanes.len());
    let mut order: Vec<usize> = (0..lanes.len()).filter(|&i| ceiling[i] > 0).collect();
    if order.is_empty() {
        return None;
    }
    order.sort_by(|&left, &right| {
        value[right]
            .total_cmp(&value[left])
            .then_with(|| lanes[left].position.cmp(&lanes[right].position))
    });
    order.truncate(capacity);
    let mut mask = 0u64;
    let mut selected = Vec::with_capacity(order.len());
    for &position in &order {
        mask |= 1 << position;
        selected.push(position);
    }
    if mask == 0 {
        return None;
    }
    // `rounds.rs:104-115`: a device-prefix graph stages the immutable ceiling
    // and its captured program trims the prefix inside `P`; a host-allocated
    // graph stages the allocation. Both are priced by the allocation
    // (`rounds.rs:296-436`): a mask never verifies more than `P` rows, so a
    // ceiling past them is not an expected token.
    let mut priced: Vec<usize> = ceiling.clone();
    let full_rows: usize = selected.iter().map(|&position| ceiling[position]).sum();
    if full_rows > shape.packed {
        let mut positions = Vec::new();
        for &lane in &selected {
            for depth in 0..ceiling[lane].saturating_sub(1) {
                let score = lanes[lane]
                    .survival
                    .get(depth)
                    .copied()
                    .unwrap_or(0.0)
                    .powf(alpha);
                positions.push((score, depth, lane));
            }
        }
        // `rounds.rs:139-151`: highest marginal survival first; equal scores
        // prefer the shallower position, then the earlier lane. Every lane
        // already owns its pending row, so the allocation starts at one.
        positions.sort_by(|left, right| {
            right
                .0
                .total_cmp(&left.0)
                .then_with(|| left.1.cmp(&right.1))
                .then_with(|| left.2.cmp(&right.2))
        });
        for &lane in &selected {
            priced[lane] = 1;
        }
        let remaining = shape.packed.saturating_sub(selected.len());
        for (_, _, lane) in positions.into_iter().take(remaining) {
            priced[lane] += 1;
        }
    }
    let mut lengths = vec![0usize; lanes.len()];
    for &position in &selected {
        lengths[position] = if shape.device_prefix {
            ceiling[position]
        } else {
            priced[position]
        };
    }
    // The guard divides this by a measured round time and compares it with a
    // measured token rate, so it must be a token count. `survival ** alpha`
    // with the served `alpha = 0.6` lifts every depth (0.5 -> 0.66) and
    // over-priced the recording by 14-21 % per cohort. The allocation
    // still ranks with `alpha`, and the reference's `ValueRate` below keeps it.
    let expected = selected
        .iter()
        .map(|&lane| expected_tokens(lanes[lane].survival, priced[lane], 1.0))
        .sum::<f64>();
    let expected_value = selected
        .iter()
        .map(|&lane| {
            if value[lane].is_infinite() {
                value[lane]
            } else {
                output_token_value * expected_tokens(lanes[lane].survival, priced[lane], alpha)
                    + decode_age_price * duration_ms * f64::from(lanes[lane].skipped)
            }
        })
        .sum::<f64>();
    Some(Choice {
        mask,
        lengths,
        expected_tokens: expected,
        rate: ValueRate::new(
            shape
                .duration_us
                .map_or(0, |micros| micros.saturating_mul(1_000)),
            expected_value,
            decode_age_price,
        ),
    })
}

/// Whether a packed cohort plan beats the step it replaces at the same boundary.
///
/// `expected` is the mask's expected emitted tokens, `duration` its fresh
/// median whole-round time, and `alternative_rate` the replaced step's measured
/// tokens per second for the same cohort: the width-one round's own window,
/// else the dense window ([`crate::serve::Serving::cohort_step`]). An
/// unmeasured shape is the reference's optimistic exploration candidate: it has
/// no divisor and no age penalty yet (`utility.rs:94-121`), so it takes the
/// exploration rounds until the three-sample gate is met. A measured shape must
/// beat the alternative strictly; a tie keeps the alternative. A measured shape
/// with no alternative price cannot outprice a step that was never measured, so
/// the next boundary runs the alternative and fills that window.
#[must_use]
pub(crate) fn packed_cohort_wins(
    expected: f64,
    duration_us: Option<u64>,
    alternative_rate: Option<f64>,
) -> bool {
    match (duration_us, alternative_rate) {
        (None, _) => true,
        (Some(_), None) => false,
        (Some(micros), Some(alternative)) => {
            micros > 0 && expected * 1_000_000.0 / micros as f64 > alternative
        }
    }
}

/// The reference's `ValueRate` (`helios/src/scheduler/utility.rs:94-119`):
/// expected value per millisecond minus half the decode-age price for the
/// round's duration. A zero duration marks an optimistic exploration
/// candidate, not a divisor.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueRate {
    pub(crate) duration_ns: u64,
    pub(crate) score: f64,
}

impl ValueRate {
    pub(crate) fn new(duration_ns: u64, expected_value: f64, decode_age_price: f64) -> Self {
        let duration_ms = duration_ns as f64 / 1e6;
        Self {
            duration_ns,
            score: if duration_ns == 0 {
                expected_value
            } else {
                expected_value / duration_ms - decode_age_price * duration_ms / 2.0
            },
        }
    }

    pub(crate) fn compare(self, other: Self) -> std::cmp::Ordering {
        (self.duration_ns == 0)
            .cmp(&(other.duration_ns == 0))
            .then_with(|| self.score.total_cmp(&other.score))
            .then_with(|| other.duration_ns.cmp(&self.duration_ns))
    }
}

/// The host ceiling one lane stages on `graph` under the measured-cost plan.
///
/// The reference's packed candidate stages `min(width, context, remaining,
/// packed)` rows for its lane (`scheduler.rs:2109-2123`, `rounds.rs:96-115`),
/// and prices the round with the per-depth curve at that width
/// (`rounds.rs:439-442`). A device-prefix graph uses the confidence forecast
/// (`rounds.rs:75-89`); a host-allocated graph uses the accepted-survival
/// profile. A device-prefix graph still receives its host ceiling; its
/// captured allocator may trim further inside `P`.
pub(crate) fn cost_width(
    named: &NamedSpecGraph,
    lane: &ServingLane,
    policy: &VerificationPolicy,
) -> Result<(Vec<Option<usize>>, f64)> {
    let ceiling = mtp::lane_ceiling(&lane.lane, &lane.limits, &named.graph)
        .min(policy.draft_tokens.saturating_add(1))
        .min(named.graph.width)
        .min(named.graph.packed.max(1));
    if ceiling == 0 {
        bail!(
            "live lane has no legal transition in {} (budget, context or pending state)",
            named.name
        );
    }
    let profile = if named.device_prefix {
        &lane.forecast
    } else {
        &lane.survival
    };
    let expected = profile.expected_tokens(ceiling, policy.alpha);
    Ok((vec![Some(ceiling)], expected))
}

/// Reserve each live lane's full legal prefix, capped by the requested draft
/// limit. `None` means this graph cannot hold the wave; a zero length is a
/// refusal because a live lane may never be silently dropped.
pub(crate) fn fixed_lengths(
    named: &NamedSpecGraph,
    lanes: &[ServingLane],
    policy: &VerificationPolicy,
) -> Result<Option<(Vec<Option<usize>>, f64)>> {
    let mut lengths = vec![None; lanes.len()];
    let mut total_rows = 0usize;
    let mut live = 0usize;
    for (index, lane) in lanes.iter().enumerate() {
        if lane.lane.is_finished() {
            continue;
        }
        let length = mtp::lane_ceiling(&lane.lane, &lane.limits, &named.graph)
            .min(policy.draft_tokens.saturating_add(1))
            .min(named.graph.width);
        if length == 0 {
            bail!(
                "live lane {index} has no legal transition in {} (budget, context or pending state)",
                named.name
            );
        }
        total_rows = total_rows
            .checked_add(length)
            .ok_or_else(|| anyhow::anyhow!("speculative query length total overflowed"))?;
        lengths[index] = Some(length);
        live += 1;
    }
    if !named.device_prefix && total_rows > named.graph.packed {
        return Ok(None);
    }
    Ok(Some((lengths, live as f64)))
}

/// Allocate the best contiguous draft prefixes under one packed graph.
///
/// Every lane already owns one pending row; the remaining `P - live` rows are
/// draft slots. A slot at depth `i` is ranked by `survival(i) ** alpha`, so
/// `alpha < 1` keeps more low-survival tail slots and `alpha > 1` trims them.
/// A lane's positions are allocated only in order: position `i + 1` competes
/// only after position `i` won, which is what makes the result a prefix.
/// A device-prefix graph is priced from the confidence forecast
/// (`rounds.rs:133-139`); a host-allocated graph is priced from the accepted
/// survival profile.
pub(crate) fn adaptive_lengths(
    named: &NamedSpecGraph,
    lanes: &[ServingLane],
    policy: &VerificationPolicy,
) -> Result<Option<(Vec<Option<usize>>, f64)>> {
    let live: Vec<usize> = lanes
        .iter()
        .enumerate()
        .filter_map(|(index, lane)| (!lane.lane.is_finished()).then_some(index))
        .collect();
    let Some(slot_budget) = named.graph.packed.checked_sub(live.len()) else {
        return Ok(None);
    };
    let mut lengths = vec![None; lanes.len()];
    let mut ceilings = vec![0usize; lanes.len()];
    let mut slots: Vec<(f64, usize, usize)> = Vec::new();
    for &index in &live {
        let lane = &lanes[index];
        let ceiling = mtp::lane_ceiling(&lane.lane, &lane.limits, &named.graph)
            .min(policy.draft_tokens.saturating_add(1))
            .min(named.graph.width);
        if ceiling == 0 {
            bail!(
                "live lane {index} has no legal transition in {} (budget, context or pending state)",
                named.name
            );
        }
        ceilings[index] = ceiling;
        let depth = ceiling
            .saturating_sub(1)
            .min(policy.draft_tokens)
            .min(named.graph.drafts);
        let profile = if named.device_prefix {
            &lane.forecast
        } else {
            &lane.survival
        };
        let survival = profile.curve();
        for (offset, probability) in survival.into_iter().take(depth).enumerate() {
            slots.push((probability.powf(f64::from(policy.alpha)), index, offset + 1));
        }
    }
    slots.sort_by(|left, right| {
        right
            .0
            .total_cmp(&left.0)
            .then_with(|| left.2.cmp(&right.2))
            .then_with(|| left.1.cmp(&right.1))
    });
    let mut allocated = vec![0usize; lanes.len()];
    let mut used = 0usize;
    let mut value = live.len() as f64;
    for (score, index, position) in slots {
        if used >= slot_budget {
            break;
        }
        if allocated[index] + 1 != position {
            continue;
        }
        allocated[index] += 1;
        used += 1;
        value += score;
    }
    for &index in &live {
        // The allocation above prices the physical `P` rows. A device-prefix
        // program still receives the immutable ceiling and trims the actual
        // prefix from its own confidence, so stage the full legal ceiling.
        lengths[index] = Some(if named.device_prefix {
            ceilings[index]
        } else {
            allocated[index] + 1
        });
    }
    Ok(Some((lengths, value)))
}

/// Highest live width enabled by the paired device result.
/// This bounds a complete decode wave, not the row count of each split launch.
pub(crate) const DEFAULT_COHORT_MASK_LIMIT: usize = 4;

/// An unset switch enables the bounded mask; invalid values fail closed.
#[must_use]
pub fn cohort_mask_enabled() -> bool {
    match std::env::var("EMBER_MTP_COHORT_MASK") {
        Ok(value) => cohort_mask_from(Some(&value)),
        Err(std::env::VarError::NotPresent) => cohort_mask_from(None),
        Err(std::env::VarError::NotUnicode(_)) => false,
    }
}

fn cohort_mask_from(raw: Option<&str>) -> bool {
    raw.is_none_or(|value| {
        let value = value.trim();
        ["1", "on", "true", "yes"]
            .iter()
            .any(|word| value.eq_ignore_ascii_case(word))
    })
}

/// Partition live speculative lanes into launch groups.
///
/// Input order is admission order; the returned groups hold indices into that
/// slice, never copies. Wide lanes are grouped at
/// [`SpeculativeCatalog::wave_batch`] and grammar/host-stop lanes at the
/// largest captured width-one batch. Pinned lanes go last so a stop or grammar
/// request never shrinks a sibling's draft prefix. A wave with no wide lane is
/// one or more width-one groups; a wave with no pinned lane is wide only.
///
/// A group is a partition only: the round's cohort mask is chosen inside the
/// group's plan (`mtp_cohort`), and widths 5-8 never reach the known-bad
/// `speculative8x1` shape.
pub fn spec_wave_groups(
    width_one: &[bool],
    catalog: &SpeculativeCatalog,
    policy: &VerificationPolicy,
) -> Vec<Vec<usize>> {
    let wide_chunk = catalog.wave_batch(policy).max(1);
    // A pinned group must still have a width-one graph at or above its size.
    // `max_batch` may be a packed graph whose batch has no width-one sibling;
    // use the largest captured width-one batch instead.
    let pinned_chunk = catalog
        .graphs
        .iter()
        .filter(|named| named.graph.width == 1)
        .map(|named| named.graph.batch)
        .max()
        .unwrap_or_else(|| catalog.max_batch())
        .max(1);
    let mut wide = Vec::with_capacity(width_one.len());
    let mut pinned = Vec::new();
    for (index, &pinned_lane) in width_one.iter().enumerate() {
        if pinned_lane {
            pinned.push(index);
        } else {
            wide.push(index);
        }
    }
    wide.chunks(wide_chunk)
        .chain(pinned.chunks(pinned_chunk))
        .map(<[usize]>::to_vec)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn curve(probability: f64, depth: usize) -> Vec<f64> {
        (0..depth)
            .map(|position| probability.powi(position as i32 + 1))
            .collect()
    }

    fn lane(ceiling: usize, probability: f64) -> Vec<f64> {
        curve(probability, ceiling)
    }

    fn shape(batch: usize, width: usize, packed: usize, device_prefix: bool) -> ShapeInput {
        ShapeInput {
            batch,
            width,
            packed,
            device_prefix,
            duration_us: Some(29_430),
        }
    }

    /// The reference keeps the higher-yield lane; a lower slot wins an exact
    /// tie (`utility.rs:132`).
    #[test]
    fn the_mask_keeps_the_higher_yield_lane() {
        let low = lane(8, 0.125);
        let high = lane(8, 0.75);
        let inputs = [
            LaneInput {
                position: 0,
                ceiling: 8,
                survival: &low,
                skipped: 0,
            },
            LaneInput {
                position: 1,
                ceiling: 8,
                survival: &high,
                skipped: 0,
            },
        ];
        let choice = choose(&shape(1, 8, 8, true), &inputs, 1.0, 64.0, 0.1).unwrap();
        assert_eq!(choice.mask, 0b10, "the high-yield lane is the cohort");
        assert_eq!(choice.lengths, vec![0, 8]);
    }

    /// A lane at the wait bound outranks a much better forecast, so a narrow
    /// shape cannot pin it out; `plan_cohort` additionally refuses a shape too
    /// narrow to hold every forced lane.
    #[test]
    fn a_lane_at_the_skip_bound_is_forced_into_the_mask() {
        let low = lane(8, 0.05);
        let high = lane(8, 0.90);
        let inputs = [
            LaneInput {
                position: 0,
                ceiling: 8,
                survival: &low,
                skipped: MAX_COHORT_SKIP_ROUNDS,
            },
            LaneInput {
                position: 1,
                ceiling: 8,
                survival: &high,
                skipped: 0,
            },
        ];
        let narrow = choose(&shape(1, 8, 8, true), &inputs, 1.0, 64.0, 0.1).unwrap();
        assert_eq!(
            narrow.mask, 0b01,
            "the starved lane takes the one-row shape"
        );
        let wide = choose(&shape(2, 8, 16, true), &inputs, 1.0, 64.0, 0.1).unwrap();
        assert_eq!(wide.mask, 0b11, "a shape that can hold both keeps both");
    }

    /// A lane left out for enough rounds rises above a slightly better lane;
    /// this is the anti-starvation term, not a second yield model.
    #[test]
    fn a_skipped_lane_overtakes_a_near_tie() {
        let first = curve(0.60, 8);
        let second = curve(0.55, 8);
        let inputs = [
            LaneInput {
                position: 0,
                ceiling: 8,
                survival: &first,
                skipped: 0,
            },
            LaneInput {
                position: 1,
                ceiling: 8,
                survival: &second,
                skipped: 40,
            },
        ];
        let choice = choose(&shape(1, 8, 8, true), &inputs, 1.0, 64.0, 0.1).unwrap();
        assert_eq!(choice.mask, 0b10);
    }

    /// A device-prefix graph stages the full legal ceiling even when the
    /// ceilings overflow `P`; the captured program trims by confidence.
    #[test]
    fn a_device_prefix_shape_stages_the_ceiling() {
        let first = curve(0.5, 8);
        let second = curve(0.5, 8);
        let inputs = [
            LaneInput {
                position: 0,
                ceiling: 8,
                survival: &first,
                skipped: 0,
            },
            LaneInput {
                position: 1,
                ceiling: 8,
                survival: &second,
                skipped: 0,
            },
        ];
        let choice = choose(&shape(2, 8, 8, true), &inputs, 1.0, 64.0, 0.1).unwrap();
        assert_eq!(choice.lengths, vec![8, 8]);
    }

    /// A device-prefix shape is priced by the `P` rows it verifies, not by the
    /// staged ceilings: four lanes at ceiling 8 on a seven-row graph expect at
    /// most seven tokens. Before this the boundaries priced
    /// `packed-speculative4x8-drafts7-tokens7` at 11.79 expected tokens.
    #[test]
    fn a_device_prefix_shape_is_priced_inside_its_rows() {
        let curves: Vec<Vec<f64>> = (0..4).map(|_| curve(0.9, 8)).collect();
        let inputs: Vec<LaneInput<'_>> = curves
            .iter()
            .enumerate()
            .map(|(position, survival)| LaneInput {
                position,
                ceiling: 8,
                survival,
                skipped: 0,
            })
            .collect();
        let narrow = choose(&shape(4, 8, 7, true), &inputs, 1.0, 64.0, 0.1).unwrap();
        assert_eq!(
            narrow.lengths,
            vec![8, 8, 8, 8],
            "the ceiling is still staged"
        );
        // four pending rows plus the three best draft positions (0.9 each)
        assert!(
            (narrow.expected_tokens - 6.7).abs() < 1e-9,
            "expected {}",
            narrow.expected_tokens
        );
        let wide = choose(&shape(4, 8, 32, true), &inputs, 1.0, 64.0, 0.1).unwrap();
        assert!(
            wide.rate.compare(narrow.rate).is_gt(),
            "at equal cost the shape that verifies more rows is worth more"
        );
    }

    /// A host-allocated shape distributes the free rows by marginal survival,
    /// not by lane order.
    #[test]
    fn a_host_allocation_prefers_the_steeper_curve() {
        let flat = curve(0.25, 8);
        let steep = curve(0.75, 8);
        let inputs = [
            LaneInput {
                position: 0,
                ceiling: 8,
                survival: &flat,
                skipped: 0,
            },
            LaneInput {
                position: 1,
                ceiling: 8,
                survival: &steep,
                skipped: 0,
            },
        ];
        let choice = choose(&shape(2, 8, 10, false), &inputs, 1.0, 64.0, 0.1).unwrap();
        assert!(
            choice.lengths[1] > choice.lengths[0],
            "the steeper curve gets the larger prefix: {:?}",
            choice.lengths
        );
        assert_eq!(choice.lengths.iter().sum::<usize>(), 10);
    }

    /// A shape smaller than the live cohort keeps a mask of its own size; the
    /// caller submits that mask and leaves the others to the next round.
    #[test]
    fn a_narrow_shape_masks_a_subset_of_the_wave() {
        let curves: Vec<Vec<f64>> = (0..4).map(|_| curve(0.5, 8)).collect();
        let inputs: Vec<LaneInput<'_>> = curves
            .iter()
            .enumerate()
            .map(|(position, survival)| LaneInput {
                position,
                ceiling: 8,
                survival,
                skipped: 0,
            })
            .collect();
        let choice = choose(&shape(3, 8, 24, true), &inputs, 1.0, 64.0, 0.1).unwrap();
        assert_eq!(choice.mask.count_ones(), 3);
        assert_eq!(
            choice.lengths.iter().filter(|length| **length > 0).count(),
            3
        );
    }

    /// One fixture row's four physical slots, in slot order.
    #[derive(Clone, Copy, Debug)]
    struct FixtureLane {
        ceiling: usize,
        emitted: usize,
        offered: usize,
        accepted: usize,
    }

    fn fixture_rounds() -> Vec<(u64, u64, [FixtureLane; 4])> {
        let fixture = include_str!("../../../fixtures/multilane-lanes4.tsv");
        let mut rounds = Vec::new();
        for line in fixture.lines() {
            if line.starts_with('#') || line.starts_with("round\t") || line.is_empty() {
                continue;
            }
            let fields: Vec<&str> = line.split('\t').collect();
            assert_eq!(fields.len(), 19, "fixture row: {line}");
            let round = fields[0].parse().expect("round id");
            let us = fields[1].parse().expect("round time");
            let lanes: usize = fields[2].parse().expect("lane count");
            assert_eq!(lanes, 4, "the fixture is the four-lane table");
            let mut slots = [FixtureLane {
                ceiling: 0,
                emitted: 0,
                offered: 0,
                accepted: 0,
            }; 4];
            for (slot, value) in slots.iter_mut().enumerate() {
                let base = 3 + 4 * slot;
                *value = FixtureLane {
                    ceiling: fields[base].parse().expect("ceiling"),
                    emitted: fields[base + 1].parse().expect("emitted"),
                    offered: fields[base + 2].parse().expect("offered"),
                    accepted: fields[base + 3].parse().expect("accepted"),
                };
            }
            rounds.push((round, us, slots));
        }
        rounds
    }

    /// The CPU replay of the 14 per-slot rounds posted
    /// . The policy consumes only the rounds **before** the one it
    /// prices: each lane's `AcceptanceProfile` is observed after the round it
    /// committed, exactly as serving does (`serve/mtp.rs` commit loop). The
    /// table and the aggregate are the receipt; the assertions pin the
    /// population the mask actually selected.
    ///
    /// Emitted per masked lane is the like-for-like figure against the
    /// 2.68 and hyperflare's 4.45 (both are `emitted`). Accepted per masked
    /// lane is reported separately because it is a different denominator.
    #[test]
    fn the_c33726_replay_prices_the_four_lane_population() {
        let mut profiles: [crate::mtp_serve::AcceptanceProfile; 4] =
            std::array::from_fn(|_| crate::mtp_serve::AcceptanceProfile::default());
        let mut generated = [0u32; 4];
        let mut masked = 0usize;
        let mut emitted = 0usize;
        let mut accepted = 0usize;
        let mut expected = 0.0f64;
        let mut masks = [0usize; 5];
        // Measured whole-round medians for the smaller shapes,.
        const MEDIANS: [u64; 5] = [0, 12_578, 19_959, 27_509, 29_430];
        for (round, us, slots) in fixture_rounds() {
            let curves: Vec<Vec<f64>> = profiles.iter().map(|profile| profile.curve()).collect();
            let inputs: Vec<LaneInput<'_>> = slots
                .iter()
                .enumerate()
                .map(|(position, lane)| LaneInput {
                    position,
                    ceiling: lane.ceiling,
                    survival: curves[position].as_slice(),
                    skipped: 0,
                })
                .collect();
            let mut best: Option<Choice> = None;
            for (batch, &median) in MEDIANS.iter().enumerate().skip(1) {
                let shape = ShapeInput {
                    batch,
                    width: 8,
                    packed: batch * 8,
                    device_prefix: true,
                    duration_us: Some(if batch == 4 { us } else { median }),
                };
                let Some(choice) = choose(&shape, &inputs, 1.0, 64.0, 0.1) else {
                    continue;
                };
                let better = best.as_ref().is_none_or(|current| {
                    let ordering = choice.rate.compare(current.rate);
                    ordering.is_gt()
                        || (ordering.is_eq()
                            && choice.mask.count_ones() > current.mask.count_ones())
                });
                if better {
                    best = Some(choice);
                }
            }
            let chosen = best.expect("a shape prices the fixture round");
            masks[chosen.mask.count_ones() as usize] += 1;
            expected += chosen.expected_tokens;
            for (slot, lane) in slots.iter().enumerate() {
                if chosen.mask & (1 << slot) == 0 {
                    continue;
                }
                masked += 1;
                emitted += lane.emitted;
                accepted += lane.accepted;
                // The lane ran this round, so it observes it; a masked-out
                // lane did not run and learns nothing from the record.
                let generated_after = generated[slot] + lane.emitted as u32;
                profiles[slot].observe_round(
                    lane.offered,
                    lane.accepted,
                    lane.emitted > lane.accepted,
                    generated_after,
                    None,
                );
                generated[slot] = generated_after;
            }
            let _ = round;
        }
        assert_eq!(masked, 56, "four lanes over fourteen rounds");
        assert_eq!(masks, [0, 0, 0, 0, 14], "the mask kept all four lanes");
        let expected_per_lane = expected / masked as f64;
        let emitted_per_lane = emitted as f64 / masked as f64;
        let accepted_per_lane = accepted as f64 / masked as f64;
        assert!(
            expected_per_lane > 3.8,
            "expected {expected_per_lane:.3} tokens per masked lane"
        );
        assert!(
            (expected_per_lane - 4.124).abs() < 0.02,
            "the replay's expected yield is pinned: {expected_per_lane:.3}"
        );
        assert!(
            emitted_per_lane > 3.8,
            "emitted {emitted_per_lane:.3} tokens per masked lane"
        );
        assert!(
            (accepted_per_lane - 3.732).abs() < 0.01,
            "accepted {accepted_per_lane:.3} tokens per masked lane"
        );
        assert!(
            (emitted_per_lane - 4.732).abs() < 0.01,
            "emitted {emitted_per_lane:.3} tokens per masked lane"
        );
    }

    #[test]
    fn the_default_mask_accepts_explicit_opt_out() {
        for raw in [
            Some("disabled"),
            Some(""),
            Some("0"),
            Some("off"),
            Some("false"),
            Some("no"),
            Some("typo"),
        ] {
            assert!(!cohort_mask_from(raw), "{raw:?} must stay off");
        }
        for raw in [
            None,
            Some("1"),
            Some("on"),
            Some("true"),
            Some("yes"),
            Some(" ON "),
        ] {
            assert!(cohort_mask_from(raw), "{raw:?} must enable the mask");
        }
    }
    #[test]
    fn an_unmeasured_shape_is_the_exploration_round() {
        assert!(
            packed_cohort_wins(5.0, None, Some(400.0)),
            "a shape with no measured round is the optimistic candidate"
        );
        assert!(
            packed_cohort_wins(500.0, Some(1_000), Some(400.0)),
            "a measured shape above the dense rate packs"
        );
        assert!(
            !packed_cohort_wins(300.0, Some(1_000_000), Some(400.0)),
            "a measured shape below the dense rate keeps main's plan"
        );
        assert!(
            !packed_cohort_wins(900.0, Some(1_000), None),
            "no measured dense step cannot be outbid"
        );
    }

    /// The full `MULTI-LANE PER-SLOT` recording,
    /// `partb/lane-rounds-B.json` on `multilane-traces-603`), replayed through
    /// the price the guard applies. The fixture carries every round's actual
    /// graph, wall time and per-slot emitted/offered/accepted rows; the replay
    /// observes a lane only after its round committed, exactly as serving does.
    ///
    /// The dense step is the A arm's 90.9 tok/s per lane at C4 (11,000 µs);
    /// using that one step for every cohort is the conservative choice for a
    /// packed win. The price must pack each cohort on at least 90 % of its
    /// boundaries, and on the packed steady rounds its predicted tokens per
    /// measured microsecond must sit within 15 % of the tokens those rounds
    /// actually emitted. The `alpha = 0.6`
    /// score priced them 14-21 % high.
    #[test]
    fn the_per_slot_replay_packs_each_cohort_within_15_percent_of_its_yield() {
        use crate::mtp_serve::{AcceptanceProfile, RoundCosts, RoundKind};

        /// The A arm's C4 dense step: 90.9 tok/s per lane = 11,000 µs
        /// .
        const DENSE_US: u64 = 11_000;
        let fixture = include_str!("../../../fixtures/multilane-per-slot-B.tsv");
        let mut profiles: [AcceptanceProfile; 4] =
            std::array::from_fn(|_| AcceptanceProfile::default());
        let mut generated = [0u32; 4];
        let mut costs = RoundCosts::new();
        let mut boundaries = [0usize; 5];
        let mut packed = [0usize; 5];
        let mut expected_sum = [0.0f64; 5];
        let mut emitted_sum = [0usize; 5];
        let mut packed_micros = [0u64; 5];
        for line in fixture.lines() {
            if line.starts_with('#') || line.starts_with("round\t") || line.is_empty() {
                continue;
            }
            let fields: Vec<&str> = line.split('\t').collect();
            assert_eq!(fields.len(), 21, "fixture row: {line}");
            let lanes: usize = fields[1].parse().expect("lane count");
            let micros = fields[2].parse::<f64>().expect("round time").round() as u64;
            let kind = if fields[3] == "build" {
                RoundKind::Build
            } else {
                RoundKind::Steady
            };
            let graph = fields[4];
            let mut rows = Vec::new();
            for lane in 0..4 {
                let base = 5 + 4 * lane;
                if fields[base] == "-" {
                    continue;
                }
                rows.push((
                    fields[base].parse::<usize>().expect("slot"),
                    fields[base + 1].parse::<usize>().expect("length"),
                    fields[base + 2].parse::<usize>().expect("emitted"),
                    fields[base + 3].parse::<usize>().expect("accepted"),
                ));
            }
            assert_eq!(rows.len(), lanes, "fixture lane rows: {line}");
            if lanes > 1 {
                let curves: Vec<Vec<f64>> = rows
                    .iter()
                    .map(|(slot, _, _, _)| profiles[*slot].curve())
                    .collect();
                let inputs: Vec<LaneInput<'_>> = rows
                    .iter()
                    .enumerate()
                    .map(|(position, (_, length, _, _))| LaneInput {
                        position,
                        ceiling: *length,
                        survival: curves[position].as_slice(),
                        skipped: 0,
                    })
                    .collect();
                let shape = ShapeInput {
                    batch: graph
                        .strip_prefix("packed-speculative")
                        .and_then(|rest| rest.split('x').next())
                        .and_then(|batch| batch.parse().ok())
                        .expect("a packed graph names its batch"),
                    width: 8,
                    packed: graph
                        .rsplit("-tokens")
                        .next()
                        .and_then(|packed| packed.parse().ok())
                        .expect("a packed graph names its packed extent"),
                    device_prefix: true,
                    duration_us: costs
                        .fresh_window(graph)
                        .filter(|window| window.samples >= crate::mtp_serve::ROUND_COST_MIN_SAMPLES)
                        .and_then(|_| costs.median(graph)),
                };
                let choice =
                    choose(&shape, &inputs, 0.6, 64.0, 0.1).expect("the recorded shape plans");
                assert_eq!(
                    choice.mask.count_ones() as usize,
                    lanes,
                    "the recorded round's mask kept every lane"
                );
                let dense_rate = lanes as f64 * 1_000_000.0 / DENSE_US as f64;
                boundaries[lanes] += 1;
                if packed_cohort_wins(choice.expected_tokens, shape.duration_us, Some(dense_rate)) {
                    packed[lanes] += 1;
                    // A graph-capture round is not a steady rate sample: the
                    // guard still packs it (the shape is unmeasured), but the
                    // replay's per-lane prediction must not price the capture.
                    if kind != RoundKind::Build {
                        expected_sum[lanes] += choice.expected_tokens;
                        emitted_sum[lanes] += rows.iter().map(|row| row.2).sum::<usize>();
                        packed_micros[lanes] += micros;
                    }
                }
            }
            // The recorded round committed on every lane it names.
            let mut emitted = 0usize;
            for (slot, length, lane_emitted, accepted) in rows {
                emitted += lane_emitted;
                let generated_after = generated[slot] + lane_emitted as u32;
                profiles[slot].observe_round(
                    length.saturating_sub(1),
                    accepted,
                    lane_emitted > accepted,
                    generated_after,
                    None,
                );
                generated[slot] = generated_after;
            }
            costs.observe(graph, micros, emitted, kind);
        }
        for lanes in 2..=4 {
            assert!(boundaries[lanes] > 0, "cohort {lanes} has boundaries");
            assert!(
                packed[lanes] * 100 >= boundaries[lanes] * 90,
                "cohort {lanes} packs {}/{} boundaries",
                packed[lanes],
                boundaries[lanes]
            );
            let predicted =
                expected_sum[lanes] / packed_micros[lanes] as f64 * 1_000_000.0 / lanes as f64;
            let measured = emitted_sum[lanes] as f64 / packed_micros[lanes] as f64 * 1_000_000.0
                / lanes as f64;
            let dense_per_lane = 1_000_000.0 / DENSE_US as f64;
            eprintln!(
                "C{lanes}: packed {}/{}; predicted {predicted:.1}, recorded {measured:.1} tok/s/lane",
                packed[lanes], boundaries[lanes]
            );
            assert!(
                predicted > dense_per_lane,
                "cohort {lanes}: {predicted:.1} tok/s/lane predicted against \
                 {dense_per_lane:.1} dense"
            );
            assert!(
                (predicted - measured).abs() <= 0.15 * measured,
                "cohort {lanes}: {predicted:.1} tok/s/lane predicted against {measured:.1} \
                 measured on the same rounds"
            );
        }
    }
}
