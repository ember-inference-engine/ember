//! Speculative cohort masks, packed-row allocation and measured round prices.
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

pub(crate) mod full_wave_choice;
#[cfg(test)]
mod full_wave_fingerprint;

/// The wave's shape construction and the unmeasured-rung seed prices.
pub(crate) mod seed;

#[cfg(test)]
mod wide_proof;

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
    /// The candidate's measured value rate: what the round delivers per
    /// millisecond of the boundary it occupies, less the decode-age charge for
    /// that time. An unmeasured shape has no divisor and is ranked by value.
    pub rate: ValueRate,
}

/// Expected committed tokens from a lane that verifies `length` positions.
///
/// A lane always owns its pending row. A draft at depth `d` commits only when
/// every earlier draft did, so the measured marginal at that depth is already
/// the unconditional probability the row is delivered; the expectation is the
/// pending token plus those marginals over the draft rows the shape can
/// verify. `alpha` is a ranking-only concentration exponent, so the reported
/// token count uses `alpha = 1` even when a caller ranks with another value.
///
/// A missing depth contributes zero; a zero-row request contributes nothing.
#[must_use]
pub(crate) fn expected_tokens(survival: &[f64], length: usize, alpha: f64) -> f64 {
    if length == 0 {
        return 0.0;
    }
    let mut marginals = 0.0;
    if alpha == 1.0 {
        for &probability in survival.iter().take(length - 1) {
            marginals += probability;
        }
    } else {
        for &probability in survival.iter().take(length - 1) {
            marginals += probability.powf(alpha);
        }
    }
    1.0 + marginals
}

/// Choose one shape's cohort mask and per-lane lengths.
///
/// Ember ranks the lanes that can take this shape by the output value and
/// fairness credit they would earn, keeps the best `min(shape.batch,
/// lanes.len())`, then distributes the shape's packed rows over that mask. A
/// lane at [`MAX_COHORT_SKIP_ROUNDS`] is forced ahead of the value order, and
/// the caller refuses a shape too narrow to hold every forced lane. `None`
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
    #[derive(Clone, Copy)]
    struct Offer {
        lane: usize,
        ceiling: usize,
        verified: usize,
        wait: f64,
        priority: f64,
    }
    const ZERO_OFFER: Offer = Offer {
        lane: 0,
        ceiling: 0,
        verified: 0,
        wait: 0.0,
        priority: 0.0,
    };
    const INLINE_OFFERS: usize = 64;
    const INLINE_DRAFTS: usize = 256;

    let wall_ms = shape.duration_us.unwrap_or(0) as f64 / 1_000.0;
    let age_price_per_wait = decode_age_price * wall_ms;
    let unit_alpha = alpha == 1.0;

    let mut offers_inline = [ZERO_OFFER; INLINE_OFFERS];
    let mut offers_inline_len = 0usize;
    let mut offers_heap = if lanes.len() > INLINE_OFFERS {
        Vec::with_capacity(lanes.len())
    } else {
        Vec::new()
    };
    let use_inline_offers = lanes.len() <= INLINE_OFFERS;
    for (i, lane) in lanes.iter().enumerate() {
        let ceiling = lane.ceiling.min(shape.width);
        if ceiling == 0 {
            continue;
        }
        let wait = f64::from(lane.skipped);
        let priority = if lane.skipped < MAX_COHORT_SKIP_ROUNDS {
            let yield_at_ceiling = expected_tokens(lane.survival, ceiling, alpha);
            output_token_value * yield_at_ceiling + decode_age_price * (wall_ms * wait)
        } else {
            f64::INFINITY
        };
        let offer = Offer {
            lane: i,
            ceiling,
            verified: ceiling,
            wait,
            priority,
        };
        if use_inline_offers {
            offers_inline[offers_inline_len] = offer;
            offers_inline_len += 1;
        } else {
            offers_heap.push(offer);
        }
    }
    let offers: &mut [Offer] = if use_inline_offers {
        if offers_inline_len == 0 {
            return None;
        }
        &mut offers_inline[..offers_inline_len]
    } else {
        if offers_heap.is_empty() {
            return None;
        }
        offers_heap.as_mut_slice()
    };
    offers.sort_unstable_by(|a, b| {
        b.priority
            .total_cmp(&a.priority)
            .then_with(|| lanes[a.lane].position.cmp(&lanes[b.lane].position))
            .then_with(|| a.lane.cmp(&b.lane))
    });
    let active_len = offers.len().min(shape.batch);
    let offers = &mut offers[..active_len];

    // A pending token belongs to every selected lane. Buy additional rows by
    // marginal value; a deeper equal-valued draft never displaces a shallower
    // one. Keep offer order intact for the final floating-point reductions.
    let rows = offers.iter().map(|o| o.ceiling).sum::<usize>();
    if shape.packed <= offers.len() {
        for o in offers.iter_mut() {
            o.verified = 1;
        }
    } else if rows > shape.packed {
        let draft_cap = rows - offers.len();
        let mut drafts_inline = [(0.0f64, 0usize, 0usize, 0usize); INLINE_DRAFTS];
        let mut drafts_inline_len = 0usize;
        let mut drafts_heap = if draft_cap > INLINE_DRAFTS {
            Vec::with_capacity(draft_cap)
        } else {
            Vec::new()
        };
        let use_inline_drafts = draft_cap <= INLINE_DRAFTS;
        for (offer, o) in offers.iter_mut().enumerate() {
            o.verified = 1;
            let curve = lanes[o.lane].survival;
            for depth in 0..o.ceiling - 1 {
                let raw = curve.get(depth).copied().unwrap_or(0.0);
                let marginal = if unit_alpha { raw } else { raw.powf(alpha) };
                let item = (marginal, depth, o.lane, offer);
                if use_inline_drafts {
                    drafts_inline[drafts_inline_len] = item;
                    drafts_inline_len += 1;
                } else {
                    drafts_heap.push(item);
                }
            }
        }
        let drafts: &mut [(f64, usize, usize, usize)] = if use_inline_drafts {
            &mut drafts_inline[..drafts_inline_len]
        } else {
            drafts_heap.as_mut_slice()
        };
        let available = shape.packed.saturating_sub(offers.len());
        let by_value = |a: &(f64, usize, usize, usize), b: &(f64, usize, usize, usize)| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        };
        // Only membership matters; no need to sort the chosen slots.
        let chosen = if available < drafts.len() {
            drafts.select_nth_unstable_by(available, by_value);
            &drafts[..available]
        } else {
            &drafts[..]
        };
        for &(_, _, _, offer) in chosen {
            offers[offer].verified += 1;
        }
    }

    let mut lengths = vec![0; lanes.len()];
    let mut mask = 0;
    let mut expected_tokens_sum = 0.0;
    let mut value = 0.0;
    for o in offers.iter() {
        mask |= 1 << o.lane;
        lengths[o.lane] = if shape.device_prefix {
            o.ceiling
        } else {
            o.verified
        };
        let curve = lanes[o.lane].survival;
        let expected_one = expected_tokens(curve, o.verified, 1.0);
        expected_tokens_sum += expected_one;
        value += if o.priority.is_infinite() {
            o.priority
        } else {
            let ranked = if unit_alpha {
                expected_one
            } else {
                expected_tokens(curve, o.verified, alpha)
            };
            output_token_value * ranked + age_price_per_wait * o.wait
        };
    }
    Some(Choice {
        mask,
        lengths,
        expected_tokens: expected_tokens_sum,
        rate: ValueRate::new(
            shape.duration_us.unwrap_or(0).saturating_mul(1_000),
            value,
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
/// unmeasured shape is the optimistic discovery probe: it has no divisor and
/// no age penalty yet, so it takes the exploration rounds until the three-
/// sample gate is met. A measured shape must beat the alternative strictly; a
/// tie keeps the alternative. A measured shape with no alternative price
/// cannot outprice a step that was never measured, so the next boundary runs
/// the alternative and fills that window.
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

/// A candidate's measured value rate.
///
/// A boundary buys output tokens with its own wall time: the delivery rate is
/// the expected value divided by the round's duration. The round also holds
/// every lane that did not get a turn until the next boundary, so the score
/// charges half of the round's own duration at the configured decode-age
/// price. An unmeasured shape has no divisor and no wait charge yet; it
/// carries its raw value and the comparison ranks it ahead of measured
/// candidates as the exploration probe. Among measured candidates the higher
/// score wins, and an exact score tie prefers the shorter round.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueRate {
    pub(crate) duration_ns: u64,
    pub(crate) score: f64,
}

impl ValueRate {
    const NANOS_PER_MILLI: f64 = 1e6;

    pub(crate) fn new(duration_ns: u64, expected_value: f64, decode_age_price: f64) -> Self {
        if duration_ns == 0 {
            return Self {
                duration_ns,
                score: expected_value,
            };
        }
        let duration_ms = duration_ns as f64 / Self::NANOS_PER_MILLI;
        let delivery = expected_value / duration_ms;
        let age_charge = decode_age_price * duration_ms * 0.5;
        Self {
            duration_ns,
            score: delivery - age_charge,
        }
    }

    pub(crate) fn compare(self, other: Self) -> std::cmp::Ordering {
        let self_explores = self.duration_ns == 0;
        let other_explores = other.duration_ns == 0;
        match (self_explores, other_explores) {
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            _ => self
                .score
                .total_cmp(&other.score)
                .then_with(|| other.duration_ns.cmp(&self.duration_ns)),
        }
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

pub(crate) const DEFAULT_COHORT_MASK_LIMIT: usize = 4;

/// The most live lanes the wide-cohort planner can serve. The package cap is
/// the largest draft-bearing captured batch, bounded by this runtime limit.
pub(crate) const MAX_WIDE_COHORT_LANES: usize = round::MAX_WAVE_LANES;

/// Partition live speculative lanes into launch groups.
///
/// Input order is admission order; the returned groups hold indices into that
/// slice, never copies. Wide lanes are grouped at
/// [`SpeculativeCatalog::wave_batch`] and grammar/host-stop lanes at the
/// largest captured width-one batch. Pinned lanes go last so a stop or grammar
/// request never shrinks a sibling's draft prefix. A wave with no wide lane is
/// one or more width-one groups; a wave with no pinned lane is wide only.
///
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

    #[test]
    fn expected_tokens_and_choose_unit_alpha_and_heap_fallback_parity() {
        // Bit-exact `powf(1.0)` equivalence across edge f64 values.
        let edge_curve = [0.0f64, -0.0, 0.25, 0.5, 0.999999, 1.0];
        let mut ref_sum = 0.0f64;
        for &p in &edge_curve {
            ref_sum += p.powf(1.0);
        }
        assert_eq!(
            expected_tokens(&edge_curve, edge_curve.len() + 1, 1.0).to_bits(),
            (1.0 + ref_sum).to_bits()
        );
        assert!(expected_tokens(&[f64::NAN], 2, 1.0).is_nan());

        // Exercise both inline (`<= 64` lanes, `<= 256` drafts) and heap fallback
        // (`70` lane slots > 64 with lanes `64..70` inactive so `u64` mask bits stay
        // in `0..64`, plus `448` drafts > 256) at alpha = 1.0 and alpha = 0.75.
        for &(n_lanes, alpha) in &[
            (32usize, 1.0f64),
            (32, 0.75),
            (64, 1.0),
            (70, 1.0),
            (70, 0.75),
        ] {
            let curves: Vec<Vec<f64>> = (0..n_lanes)
                .map(|i| {
                    let base = (0.95 - (i as f64) * 0.008).max(0.05);
                    (1..=7).map(|d| base.powi(d)).collect()
                })
                .collect();
            let lanes: Vec<LaneInput<'_>> = curves
                .iter()
                .enumerate()
                .map(|(i, c)| LaneInput {
                    position: i,
                    ceiling: if i < 64 { 8 } else { 0 },
                    survival: c.as_slice(),
                    skipped: (i % 4) as u32,
                })
                .collect();
            let shape = ShapeInput {
                batch: 64.min(n_lanes),
                width: 8,
                packed: 96,
                device_prefix: false,
                duration_us: Some(15_000),
            };
            let choice = choose(&shape, &lanes, alpha, 1.0, 0.001).expect("choice");
            assert_eq!(choice.lengths.len(), n_lanes);
            let total_rows: usize = choice.lengths.iter().sum();
            assert_eq!(total_rows, shape.packed);
            assert!(choice.expected_tokens > 0.0);
        }
    }
}
