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
use std::cell::RefCell;

use anyhow::{bail, Result};
use ember_core::mtp;

use crate::mtp_serve::{NamedSpecGraph, ServingLane, SpeculativeCatalog, VerificationPolicy};

/// The whole-wave round planner: complete partitions over packed, width-one
/// and dense groups, priced by all-lane tokens over the serial wall.
pub(crate) mod round;

pub(crate) mod full_wave_choice;
#[cfg(test)]
mod full_wave_fingerprint;
pub(crate) mod mask;
mod rank_sort;
pub(crate) use mask::{InlineBuf, LaneMask, INLINE_WAVE_LANES};

/// The wave's shape construction and the unmeasured-rung seed prices.
pub(crate) mod seed;

#[cfg(test)]
mod oracle_tests;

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
    pub mask: LaneMask,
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

#[derive(Clone, Copy)]
struct ChooseOffer {
    key: u64,
    position: usize,
    lane: usize,
    ceiling: usize,
    verified: usize,
    wait: f64,
    priority: f64,
}

impl ChooseOffer {
    const ZERO: Self = Self {
        key: 0,
        position: 0,
        lane: 0,
        ceiling: 0,
        verified: 0,
        wait: 0.0,
        priority: 0.0,
    };
}

#[derive(Clone, Copy)]
struct ChooseDraft {
    key: u64,
    depth: usize,
    lane: usize,
    offer: usize,
}

impl ChooseDraft {
    const ZERO: Self = Self {
        key: 0,
        depth: 0,
        lane: 0,
        offer: 0,
    };
}

#[derive(Default)]
struct WideChooseScratch {
    offers: Vec<ChooseOffer>,
    offers_tmp: Vec<ChooseOffer>,
    drafts: Vec<ChooseDraft>,
    rank_src: Vec<rank_sort::RankSlot>,
    rank_dst: Vec<rank_sort::RankSlot>,
    offer_of_lane: Vec<u32>,
    plain_prefix: Vec<f64>,
    power_prefix: Vec<f64>,
}

thread_local! {
    static WIDE_CHOOSE_SCRATCH: RefCell<WideChooseScratch> =
        RefCell::new(WideChooseScratch::default());
}

const POW_CACHE_SETS: usize = 1024;

/// Persistent thread-local bit-exact `(raw_bits, raw.powf(alpha))` 2-way LRU
/// set-associative cache (1,024 sets × 2 ways = 2,048 entries, 32 KiB) keyed
/// by `alpha.to_bits()`. Both ways of a set share one half-cache-line, cutting
/// birthday-paradox collision misses on 500+ distinct curve entries near zero.
struct PowCache {
    initialized: bool,
    alpha_bits: u64,
    zero_marginal: f64,
    one_marginal: f64,
    table: [[(u64, f64); 2]; POW_CACHE_SETS],
}

impl PowCache {
    const EMPTY: Self = Self {
        initialized: false,
        alpha_bits: 0,
        zero_marginal: 0.0,
        one_marginal: 1.0,
        table: [[(u64::MAX, 0.0); 2]; POW_CACHE_SETS],
    };

    #[inline]
    fn prepare(&mut self, alpha: f64) {
        let bits = alpha.to_bits();
        if !self.initialized || self.alpha_bits != bits {
            self.initialized = true;
            self.alpha_bits = bits;
            self.zero_marginal = 0.0_f64.powf(alpha);
            self.one_marginal = 1.0_f64.powf(alpha);
            self.table.fill([(u64::MAX, 0.0); 2]);
        }
    }

    #[inline(always)]
    fn eval(&mut self, raw: f64, alpha: f64) -> f64 {
        let bits = raw.to_bits();
        if bits == 0 {
            self.zero_marginal
        } else if bits == 1.0_f64.to_bits() {
            self.one_marginal
        } else {
            let set = (bits.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54) as usize;
            let ways = &mut self.table[set];
            if ways[0].0 == bits {
                ways[0].1
            } else if ways[1].0 == bits {
                ways.swap(0, 1);
                ways[0].1
            } else {
                let computed = raw.powf(alpha);
                ways[1] = ways[0];
                ways[0] = (bits, computed);
                computed
            }
        }
    }
}

thread_local! {
    static POW_CACHE: RefCell<PowCache> = const { RefCell::new(PowCache::EMPTY) };
}

fn with_pow_cache<R>(alpha: f64, f: impl FnOnce(&mut PowCache) -> R) -> R {
    POW_CACHE.with(|cell| {
        if let Ok(mut cache) = cell.try_borrow_mut() {
            cache.prepare(alpha);
            f(&mut cache)
        } else {
            let mut fallback = Box::new(PowCache::EMPTY);
            fallback.prepare(alpha);
            f(&mut fallback)
        }
    })
}

#[inline(always)]
fn expected_tokens_cached(
    survival: &[f64],
    length: usize,
    alpha: f64,
    pow_cache: &mut PowCache,
) -> f64 {
    if length == 0 {
        return 0.0;
    }
    let mut marginals = 0.0;
    for &probability in survival.iter().take(length - 1) {
        marginals += pow_cache.eval(probability, alpha);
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
    const INLINE_OFFERS: usize = 64;
    const INLINE_DRAFTS: usize = 256;

    let wall_ms = shape.duration_us.unwrap_or(0) as f64 / 1_000.0;
    let age_price_per_wait = decode_age_price * wall_ms;
    let unit_alpha = alpha == 1.0;

    let run_with = |offers: &mut [ChooseOffer],
                    mut scratch: Option<&mut WideChooseScratch>,
                    pow_cache: Option<&mut PowCache>|
     -> Option<Choice> {
        let mut pow_cache = pow_cache;
        let stride = shape.width;
        let cache_prefixes = scratch.is_some() && stride > 1 && stride <= 32 && lanes.len() > 32;
        if cache_prefixes {
            let prefix_total = lanes.len() * stride;
            let sc = scratch.as_deref_mut().expect("checked is_some");
            if sc.plain_prefix.len() < prefix_total {
                sc.plain_prefix.resize(prefix_total, 0.0);
            }
            if !unit_alpha && sc.power_prefix.len() < prefix_total {
                sc.power_prefix.resize(prefix_total, 0.0);
            }
        }
        let mut offers_len = 0usize;
        let mut ordered = true;
        let mut pos_ordered = true;
        let mut prev_key = u64::MAX;
        let mut prev_pos = 0usize;
        let mut min_fin_key = u64::MAX;
        let mut max_fin_key = 0u64;
        for (i, lane) in lanes.iter().enumerate() {
            let ceiling = lane.ceiling.min(shape.width);
            if ceiling == 0 {
                continue;
            }
            let wait = f64::from(lane.skipped);
            let priority = if cache_prefixes {
                let sc = scratch.as_deref_mut().expect("checked is_some");
                let base = i * stride;
                let max_d = ceiling - 1;
                let written = lane.survival.len().min(max_d);
                sc.plain_prefix[base] = 0.0;
                if lane.skipped < MAX_COHORT_SKIP_ROUNDS {
                    if unit_alpha {
                        let mut plain_acc = 0.0;
                        for (d, &raw) in lane.survival.iter().take(written).enumerate() {
                            plain_acc += raw;
                            sc.plain_prefix[base + d + 1] = plain_acc;
                        }
                        if written < max_d {
                            sc.plain_prefix[base + 1 + written..base + ceiling].fill(plain_acc);
                        }
                        output_token_value * (1.0 + plain_acc) + decode_age_price * (wall_ms * wait)
                    } else {
                        sc.power_prefix[base] = 0.0;
                        let pc = pow_cache
                            .as_deref_mut()
                            .expect("pow_cache when !unit_alpha");
                        let mut plain_acc = 0.0;
                        let mut power_acc = 0.0;
                        for (d, &raw) in lane.survival.iter().take(written).enumerate() {
                            plain_acc += raw;
                            sc.plain_prefix[base + d + 1] = plain_acc;
                            power_acc += pc.eval(raw, alpha);
                            sc.power_prefix[base + d + 1] = power_acc;
                        }
                        if written < max_d {
                            sc.plain_prefix[base + 1 + written..base + ceiling].fill(plain_acc);
                            sc.power_prefix[base + 1 + written..base + ceiling].fill(power_acc);
                        }
                        output_token_value * (1.0 + power_acc) + decode_age_price * (wall_ms * wait)
                    }
                } else {
                    let mut plain_acc = 0.0;
                    for (d, &raw) in lane.survival.iter().take(written).enumerate() {
                        plain_acc += raw;
                        sc.plain_prefix[base + d + 1] = plain_acc;
                    }
                    if written < max_d {
                        sc.plain_prefix[base + 1 + written..base + ceiling].fill(plain_acc);
                    }
                    f64::INFINITY
                }
            } else if lane.skipped < MAX_COHORT_SKIP_ROUNDS {
                let yield_at_ceiling = if unit_alpha {
                    expected_tokens(lane.survival, ceiling, 1.0)
                } else {
                    expected_tokens_cached(
                        lane.survival,
                        ceiling,
                        alpha,
                        pow_cache
                            .as_deref_mut()
                            .expect("pow_cache when !unit_alpha"),
                    )
                };
                output_token_value * yield_at_ceiling + decode_age_price * (wall_ms * wait)
            } else {
                f64::INFINITY
            };
            let key = f64_total_key(priority);
            if key != POS_INF_TOTAL_KEY {
                if key < min_fin_key {
                    min_fin_key = key;
                }
                if key > max_fin_key {
                    max_fin_key = key;
                }
            }
            if offers_len > 0 {
                if lane.position < prev_pos {
                    pos_ordered = false;
                }
                if key > prev_key || (key == prev_key && lane.position < prev_pos) {
                    ordered = false;
                }
            }
            prev_key = key;
            prev_pos = lane.position;
            offers[offers_len] = ChooseOffer {
                key,
                position: lane.position,
                lane: i,
                ceiling,
                verified: ceiling,
                wait,
                priority,
            };
            offers_len += 1;
        }
        if offers_len == 0 {
            return None;
        }
        let offers = &mut offers[..offers_len];
        if !ordered {
            if shape.batch == 1 {
                let mut best_idx = 0usize;
                for idx in 1..offers.len() {
                    let a = offers[idx];
                    let b = offers[best_idx];
                    if a.key > b.key
                        || (a.key == b.key
                            && (a.position < b.position
                                || (a.position == b.position && a.lane < b.lane)))
                    {
                        best_idx = idx;
                    }
                }
                offers.swap(0, best_idx);
            } else if offers_len > 32 && pos_ordered {
                if offers_len <= INLINE_OFFERS {
                    let mut tmp = [ChooseOffer::ZERO; INLINE_OFFERS];
                    rank_sort::bucket_sort_u64_desc_stable(
                        offers,
                        &mut tmp[..offers_len],
                        min_fin_key,
                        max_fin_key,
                        POS_INF_TOTAL_KEY,
                        |o| o.key,
                    );
                } else if let Some(sc) = scratch.as_deref_mut() {
                    if sc.offers_tmp.len() < offers_len {
                        sc.offers_tmp.resize(offers_len, ChooseOffer::ZERO);
                    }
                    rank_sort::bucket_sort_u64_desc_stable(
                        offers,
                        &mut sc.offers_tmp[..offers_len],
                        min_fin_key,
                        max_fin_key,
                        POS_INF_TOTAL_KEY,
                        |o| o.key,
                    );
                } else {
                    offers.sort_unstable_by(|a, b| {
                        b.key
                            .cmp(&a.key)
                            .then_with(|| a.position.cmp(&b.position))
                            .then_with(|| a.lane.cmp(&b.lane))
                    });
                }
            } else {
                offers.sort_unstable_by(|a, b| {
                    b.key
                        .cmp(&a.key)
                        .then_with(|| a.position.cmp(&b.position))
                        .then_with(|| a.lane.cmp(&b.lane))
                });
            }
        }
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
            let available = shape.packed.saturating_sub(offers.len());
            let max_d = shape.width.saturating_sub(1);
            let can_bucket_unit = alpha.is_finite()
                && alpha > 0.0
                && draft_cap > 32
                && lanes.len() <= u16::MAX as usize
                && max_d <= u16::MAX as usize
                && scratch.is_some();

            let mut bucketed_done = false;
            if can_bucket_unit {
                const ONE_BITS: u64 = 1.0_f64.to_bits();
                let sc = scratch.as_deref_mut().expect("checked is_some");
                if sc.offer_of_lane.len() < lanes.len() {
                    sc.offer_of_lane.resize(lanes.len(), u32::MAX);
                }
                let offer_of_lane = &mut sc.offer_of_lane[..lanes.len()];
                if active_len < lanes.len() {
                    offer_of_lane.fill(u32::MAX);
                }
                for (offer_idx, o) in offers.iter_mut().enumerate() {
                    o.verified = 1;
                    offer_of_lane[o.lane] = offer_idx as u32;
                }
                if sc.rank_src.len() < draft_cap {
                    sc.rank_src.resize(draft_cap, rank_sort::RankSlot::ZERO);
                }
                if sc.rank_dst.len() < draft_cap {
                    sc.rank_dst.resize(draft_cap, rank_sort::RankSlot::ZERO);
                }
                let mut cursor = 0usize;
                let mut all_unit = true;
                'fill_unit: for depth in 0..max_d {
                    let depth_hi = (depth as u32) << 16;
                    for (lane_idx, lane) in lanes.iter().enumerate() {
                        let oidx = offer_of_lane[lane_idx];
                        if oidx == u32::MAX {
                            continue;
                        }
                        if depth >= offers[oidx as usize].ceiling.saturating_sub(1) {
                            continue;
                        }
                        let raw = lane.survival.get(depth).copied().unwrap_or(0.0);
                        let bits = raw.to_bits();
                        if bits > ONE_BITS {
                            all_unit = false;
                            break 'fill_unit;
                        }
                        sc.rank_src[cursor] = rank_sort::RankSlot {
                            bits,
                            tie: depth_hi | (lane_idx as u32),
                        };
                        cursor += 1;
                    }
                }
                if all_unit {
                    if available < cursor {
                        let written = rank_sort::bucket_sort_unit_prefix_into(
                            &sc.rank_src[..cursor],
                            &mut sc.rank_dst[..cursor],
                            available,
                            alpha,
                        );
                        debug_assert!(written >= available);
                        for s in &sc.rank_dst[..available] {
                            let lane_idx = (s.tie & 0xFFFF) as usize;
                            let oidx = offer_of_lane[lane_idx] as usize;
                            offers[oidx].verified += 1;
                        }
                    } else {
                        for o in offers.iter_mut() {
                            o.verified = o.ceiling;
                        }
                    }
                    bucketed_done = true;
                }
            }

            if !bucketed_done {
                let mut drafts_inline = [ChooseDraft::ZERO; INLINE_DRAFTS];
                let mut local_drafts = Vec::new();
                let drafts: &mut [ChooseDraft] = if draft_cap <= INLINE_DRAFTS {
                    &mut drafts_inline[..draft_cap]
                } else if let Some(sc) = scratch.as_deref_mut() {
                    if sc.drafts.len() < draft_cap {
                        sc.drafts.resize(draft_cap, ChooseDraft::ZERO);
                    }
                    &mut sc.drafts[..draft_cap]
                } else {
                    local_drafts.resize(draft_cap, ChooseDraft::ZERO);
                    &mut local_drafts[..draft_cap]
                };
                let mut cursor = 0usize;
                for (offer, o) in offers.iter_mut().enumerate() {
                    o.verified = 1;
                    let curve = lanes[o.lane].survival;
                    for depth in 0..o.ceiling - 1 {
                        let raw = curve.get(depth).copied().unwrap_or(0.0);
                        let marginal = if unit_alpha {
                            raw
                        } else {
                            pow_cache
                                .as_deref_mut()
                                .expect("pow_cache when !unit_alpha")
                                .eval(raw, alpha)
                        };
                        drafts[cursor] = ChooseDraft {
                            key: f64_total_key(marginal),
                            depth,
                            lane: o.lane,
                            offer,
                        };
                        cursor += 1;
                    }
                }
                let drafts = &mut drafts[..cursor];
                let by_value = |a: &ChooseDraft, b: &ChooseDraft| {
                    b.key
                        .cmp(&a.key)
                        .then_with(|| a.depth.cmp(&b.depth))
                        .then_with(|| a.lane.cmp(&b.lane))
                };
                // Only membership matters; no need to sort the chosen slots.
                let chosen = if available < drafts.len() {
                    drafts.select_nth_unstable_by(available, by_value);
                    &drafts[..available]
                } else {
                    &drafts[..]
                };
                for d in chosen {
                    offers[d.offer].verified += 1;
                }
            }
        }

        let mut lengths = vec![0; lanes.len()];
        let mut mask = LaneMask::EMPTY;
        let mut expected_tokens_sum = 0.0;
        let mut value = 0.0;
        if cache_prefixes {
            let sc = scratch.as_deref().expect("checked is_some");
            for o in offers.iter() {
                mask.set(o.lane);
                lengths[o.lane] = if shape.device_prefix {
                    o.ceiling
                } else {
                    o.verified
                };
                let idx = o.lane * stride + (o.verified - 1);
                let expected_one = 1.0 + sc.plain_prefix[idx];
                expected_tokens_sum += expected_one;
                value += if o.priority.is_infinite() {
                    o.priority
                } else {
                    let ranked = if unit_alpha {
                        expected_one
                    } else {
                        1.0 + sc.power_prefix[idx]
                    };
                    output_token_value * ranked + age_price_per_wait * o.wait
                };
            }
        } else {
            for o in offers.iter() {
                mask.set(o.lane);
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
                        expected_tokens_cached(
                            curve,
                            o.verified,
                            alpha,
                            pow_cache
                                .as_deref_mut()
                                .expect("pow_cache when !unit_alpha"),
                        )
                    };
                    output_token_value * ranked + age_price_per_wait * o.wait
                };
            }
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
    };

    let run_with_pow =
        |offers: &mut [ChooseOffer], scratch: Option<&mut WideChooseScratch>| -> Option<Choice> {
            if unit_alpha {
                run_with(offers, scratch, None)
            } else {
                with_pow_cache(alpha, |pc| run_with(offers, scratch, Some(pc)))
            }
        };

    if lanes.len() <= INLINE_OFFERS {
        let mut offers_inline = [ChooseOffer::ZERO; INLINE_OFFERS];
        if lanes.len().saturating_mul(shape.width.saturating_sub(1)) <= INLINE_DRAFTS {
            return run_with_pow(&mut offers_inline[..lanes.len()], None);
        }
        WIDE_CHOOSE_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                run_with_pow(&mut offers_inline[..lanes.len()], Some(&mut scratch))
            } else {
                let mut fallback = WideChooseScratch::default();
                run_with_pow(&mut offers_inline[..lanes.len()], Some(&mut fallback))
            }
        })
    } else {
        WIDE_CHOOSE_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                let scratch = &mut *scratch;
                let mut offers = std::mem::take(&mut scratch.offers);
                if offers.len() < lanes.len() {
                    offers.resize(lanes.len(), ChooseOffer::ZERO);
                }
                let out = run_with_pow(&mut offers[..lanes.len()], Some(scratch));
                scratch.offers = offers;
                out
            } else {
                let mut offers = vec![ChooseOffer::ZERO; lanes.len()];
                let mut fallback = WideChooseScratch::default();
                run_with_pow(&mut offers[..lanes.len()], Some(&mut fallback))
            }
        })
    }
}

/// Compact summary of one candidate shape evaluated by [`CohortFamily`].
///
/// Carrying only the scalar price and mask avoids allocating a `Vec<usize>` per
/// candidate graph during catalogue sweeps; the caller materializes lengths
/// into a reusable buffer only when a candidate beats the incumbent.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ChoiceSummary {
    #[cfg(test)]
    pub(crate) mask: LaneMask,
    pub(crate) active_count: u32,
    pub(crate) expected_tokens: f64,
    pub(crate) rate: ValueRate,
}

#[derive(Clone, Copy)]
struct CohortOffer {
    key: u64,
    lane: u32,
    ceiling: u32,
}

impl CohortOffer {
    const ZERO: Self = Self {
        key: 0,
        lane: 0,
        ceiling: 0,
    };

    #[inline(always)]
    fn priority(self) -> f64 {
        f64_from_total_key(self.key)
    }
}

#[derive(Clone, Copy)]
struct DraftSlot {
    key: u64,
    tie: u32,
}

impl DraftSlot {
    const ZERO: Self = Self { key: 0, tie: 0 };
}

/// Order-preserving `u64` bijection matching `f64::total_cmp` across all IEEE-754
/// values (including `-0.0`, subnormals, infinities and NaNs).
#[inline(always)]
fn f64_total_key(v: f64) -> u64 {
    let bits = v.to_bits();
    let mask = ((bits as i64) >> 63) as u64 | (1u64 << 63);
    bits ^ mask
}

/// Exact inverse of [`f64_total_key`] across all `2^64` IEEE-754 bit patterns.
#[inline(always)]
fn f64_from_total_key(key: u64) -> f64 {
    let mask = ((!(key as i64)) >> 63) as u64 | (1u64 << 63);
    f64::from_bits(key ^ mask)
}

const POS_INF_TOTAL_KEY: u64 = 0xfff0_0000_0000_0000;

#[derive(Default)]
struct WideRankScratch {
    dst: Vec<rank_sort::RankSlot>,
    general: Vec<DraftSlot>,
    offer_scratch: Vec<CohortOffer>,
}

thread_local! {
    static WIDE_RANK_SCRATCH: RefCell<WideRankScratch> =
        RefCell::new(WideRankScratch::default());
}

#[inline(never)]
fn rank_unit_bucketed_stack<const N: usize>(
    lane_count: usize,
    max_drafts: usize,
    base_ceilings: &[usize],
    marginals: &[f64],
    ranked: &mut [u32],
    ranked_prefix: &mut [f64],
) -> usize {
    let mut dst = [rank_sort::RankSlot::ZERO; N];
    rank_sort::rank_unit_marginals_direct(
        lane_count,
        max_drafts,
        base_ceilings,
        marginals,
        &mut dst,
        ranked,
        ranked_prefix,
    )
}

#[inline(never)]
fn rank_general_stack<const N: usize>(
    lane_count: usize,
    max_drafts: usize,
    base_ceilings: &[usize],
    marginals: &[f64],
    ranked: &mut [u32],
    ranked_prefix: &mut [f64],
) -> usize {
    let mut slots = [DraftSlot::ZERO; N];
    rank_general_into(
        lane_count,
        max_drafts,
        base_ceilings,
        marginals,
        &mut slots,
        ranked,
        ranked_prefix,
    )
}

fn rank_general_into(
    lane_count: usize,
    max_drafts: usize,
    base_ceilings: &[usize],
    marginals: &[f64],
    slots: &mut [DraftSlot],
    ranked: &mut [u32],
    ranked_prefix: &mut [f64],
) -> usize {
    let mut cursor = 0usize;
    for (lane, &base_ceiling) in base_ceilings.iter().enumerate().take(lane_count) {
        let limit = base_ceiling.saturating_sub(1).min(max_drafts);
        let m_base = lane * max_drafts;
        for depth in 0..limit {
            slots[cursor] = DraftSlot {
                key: f64_total_key(marginals[m_base + depth]),
                tie: ((depth as u32) << 16) | (lane as u32),
            };
            cursor += 1;
        }
    }
    slots[..cursor].sort_unstable_by(|a, b| b.key.cmp(&a.key).then_with(|| a.tie.cmp(&b.tie)));
    let mut acc = 0.0;
    for (i, slot) in slots[..cursor].iter().enumerate() {
        ranked[i] = slot.tie;
        let lane = (slot.tie & 0xFFFF) as usize;
        let depth = (slot.tie >> 16) as usize;
        acc += marginals[lane * max_drafts + depth];
        ranked_prefix[i + 1] = acc;
    }
    cursor
}

#[derive(Clone, Copy)]
enum LastEvalMode {
    None,
    Single {
        lane: usize,
        ceiling: usize,
        verified: usize,
    },
    SmallCap {
        len: usize,
        lanes: [usize; 4],
        ceilings: [usize; 4],
        verified: [usize; 4],
    },
    AllOne {
        active_len: usize,
    },
    AtCeiling {
        active_len: usize,
    },
    Scanned {
        active_len: usize,
    },
}

/// Reusable per-curve-family state shared across every graph of one
/// [`crate::mtp_serve::SelectionCatalog::select_cohort`] sweep.
///
/// Precomputes per-lane prefix sums (`plain_prefix`, and `power_prefix` when
/// `alpha != 1.0`) and marginal scores once per curve family, lazily sorts the
/// global draft ranking once on the first binding graph, caches sorted offers
/// across graphs sharing `(cap, duration_key)`, and resumes incremental
/// binding scans across non-decreasing `packed` budgets.
pub(crate) struct CohortFamily<'a> {
    lane_count: usize,
    max_drafts: usize,
    stride: usize,
    unit_alpha: bool,
    output_token_value: f64,
    decode_age_price: f64,
    has_waiting_unforced: bool,
    has_forced: bool,
    eligible_lanes: usize,
    all_marginals_non_neg: bool,
    all_unit_marginals: bool,
    max_marginal: f64,
    max_lane_power_yield: f64,
    max_wait: f64,
    total_wait_sum: f64,
    base_ceilings: &'a [usize],
    skipped: &'a [u32],
    max_base_ceiling: usize,
    plain_prefix: &'a mut [f64],
    power_prefix: &'a mut [f64],
    marginals: &'a mut [f64],
    ranked: &'a mut [u32],
    ranked_prefix: &'a mut [f64],
    ranked_len: usize,
    ranked_ready: bool,
    max_cap_power_prefix: &'a mut [f64],
    max_cap_power_prefix_ready: bool,
    offers: &'a mut [CohortOffer],
    offers_len: usize,
    offers_key: Option<(usize, u64)>,
    offers_gen: u64,
    /// Cached active-prefix aggregates for `(offers_gen, active_len)`.
    prefix_gen: u64,
    prefix_active_len: usize,
    prefix_rows: usize,
    prefix_mask: LaneMask,
    prefix_low_mask: u64,
    /// Cached incremental binding scan state for `(offers_gen, active_len)`.
    scan_gen: u64,
    scan_active_len: usize,
    scan_available: usize,
    scan_cursor: usize,
    scan_verified: &'a mut [usize],
    last_mode: LastEvalMode,
}

impl<'a> CohortFamily<'a> {
    #[allow(clippy::too_many_arguments)]
    fn init_unit(
        lane_count: usize,
        max_drafts: usize,
        output_token_value: f64,
        decode_age_price: f64,
        base_ceilings: &'a [usize],
        skipped: &'a [u32],
        has_waiting_unforced: bool,
        plain_prefix: &'a mut [f64],
        marginals: &'a mut [f64],
        ranked: &'a mut [u32],
        ranked_prefix: &'a mut [f64],
        max_cap_power_prefix: &'a mut [f64],
        offers: &'a mut [CohortOffer],
        scan_verified: &'a mut [usize],
        mut fill_curve: impl FnMut(usize, &mut [f64]) -> usize,
    ) -> Self {
        let stride = max_drafts + 1;
        let mut max_base_ceiling = 0usize;
        let mut has_forced = false;
        let mut eligible_lanes = 0usize;
        let mut all_marginals_non_neg = true;
        let mut all_unit_marginals = true;
        let mut max_marginal = 0.0f64;
        let mut max_lane_power_yield = 0.0f64;
        let mut max_wait = 0.0f64;
        let mut total_wait_sum = 0.0f64;
        for (pos, &base_ceiling) in base_ceilings.iter().enumerate().take(lane_count) {
            max_base_ceiling = max_base_ceiling.max(base_ceiling);
            if base_ceiling > 0 {
                eligible_lanes += 1;
                let skip = skipped[pos];
                if skip >= MAX_COHORT_SKIP_ROUNDS {
                    has_forced = true;
                } else if has_waiting_unforced {
                    let w = f64::from(skip);
                    if w > max_wait {
                        max_wait = w;
                    }
                    total_wait_sum += w;
                }
            }
            let active_drafts = base_ceiling.saturating_sub(1).min(max_drafts);
            let p_base = pos * stride;
            plain_prefix[p_base] = 0.0;
            let mut plain_acc = 0.0;
            if active_drafts > 0 {
                let m_base = pos * max_drafts;
                let m_slice = &mut marginals[m_base..m_base + active_drafts];
                let written = fill_curve(pos, m_slice).min(active_drafts);
                let p_slice = &mut plain_prefix[p_base + 1..p_base + 1 + active_drafts];
                for (&raw, p_slot) in m_slice[..written].iter().zip(&mut p_slice[..written]) {
                    plain_acc += raw;
                    *p_slot = plain_acc;
                    if !(raw.is_finite() && raw >= 0.0) {
                        all_marginals_non_neg = false;
                        all_unit_marginals = false;
                    } else {
                        if raw > 1.0 {
                            all_unit_marginals = false;
                        }
                        if raw > max_marginal {
                            max_marginal = raw;
                        }
                    }
                }
                if written < active_drafts {
                    m_slice[written..].fill(0.0);
                    p_slice[written..].fill(plain_acc);
                }
            }
            if active_drafts < max_drafts {
                plain_prefix[p_base + 1 + active_drafts..p_base + stride].fill(plain_acc);
            }
            if base_ceiling > 0 {
                let lane_yield = 1.0 + plain_acc;
                if lane_yield > max_lane_power_yield {
                    max_lane_power_yield = lane_yield;
                }
            }
        }
        Self {
            lane_count,
            max_drafts,
            stride,
            unit_alpha: true,
            output_token_value,
            decode_age_price,
            has_waiting_unforced,
            has_forced,
            eligible_lanes,
            all_marginals_non_neg,
            all_unit_marginals,
            max_marginal,
            max_lane_power_yield,
            max_wait,
            total_wait_sum,
            base_ceilings,
            skipped,
            max_base_ceiling,
            plain_prefix,
            power_prefix: &mut [],
            marginals,
            ranked,
            ranked_prefix,
            ranked_len: 0,
            ranked_ready: false,
            max_cap_power_prefix,
            max_cap_power_prefix_ready: false,
            offers,
            offers_len: 0,
            offers_key: None,
            offers_gen: 0,
            prefix_gen: 0,
            prefix_active_len: 0,
            prefix_rows: 0,
            prefix_mask: LaneMask::EMPTY,
            prefix_low_mask: 0,
            scan_gen: 0,
            scan_active_len: 0,
            scan_available: 0,
            scan_cursor: 0,
            scan_verified,
            last_mode: LastEvalMode::None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn init_pow(
        lane_count: usize,
        max_drafts: usize,
        alpha: f64,
        output_token_value: f64,
        decode_age_price: f64,
        base_ceilings: &'a [usize],
        skipped: &'a [u32],
        has_waiting_unforced: bool,
        plain_prefix: &'a mut [f64],
        power_prefix: &'a mut [f64],
        marginals: &'a mut [f64],
        ranked: &'a mut [u32],
        ranked_prefix: &'a mut [f64],
        max_cap_power_prefix: &'a mut [f64],
        offers: &'a mut [CohortOffer],
        scan_verified: &'a mut [usize],
        mut fill_curve: impl FnMut(usize, &mut [f64]) -> usize,
    ) -> Self {
        let stride = max_drafts + 1;
        let mut max_base_ceiling = 0usize;
        let mut has_forced = false;
        let mut eligible_lanes = 0usize;
        let mut all_marginals_non_neg = true;
        let mut all_unit_marginals = true;
        let mut max_marginal = 0.0f64;
        let mut max_lane_power_yield = 0.0f64;
        let mut max_wait = 0.0f64;
        let mut total_wait_sum = 0.0f64;
        with_pow_cache(alpha, |pow_cache| {
            let zero_marginal = pow_cache.zero_marginal;
            for (pos, &base_ceiling) in base_ceilings.iter().enumerate().take(lane_count) {
                max_base_ceiling = max_base_ceiling.max(base_ceiling);
                if base_ceiling > 0 {
                    eligible_lanes += 1;
                    let skip = skipped[pos];
                    if skip >= MAX_COHORT_SKIP_ROUNDS {
                        has_forced = true;
                    } else if has_waiting_unforced {
                        let w = f64::from(skip);
                        if w > max_wait {
                            max_wait = w;
                        }
                        total_wait_sum += w;
                    }
                }
                let active_drafts = base_ceiling.saturating_sub(1).min(max_drafts);
                let p_base = pos * stride;
                plain_prefix[p_base] = 0.0;
                power_prefix[p_base] = 0.0;
                let mut plain_acc = 0.0;
                let mut power_acc = 0.0;
                if active_drafts > 0 {
                    let m_base = pos * max_drafts;
                    let m_slice = &mut marginals[m_base..m_base + active_drafts];
                    let written = fill_curve(pos, m_slice).min(active_drafts);
                    for depth in 0..written {
                        let raw = m_slice[depth];
                        plain_acc += raw;
                        plain_prefix[p_base + depth + 1] = plain_acc;
                        let marginal = pow_cache.eval(raw, alpha);
                        power_acc += marginal;
                        power_prefix[p_base + depth + 1] = power_acc;
                        if !(marginal.is_finite() && marginal >= 0.0) {
                            all_marginals_non_neg = false;
                            all_unit_marginals = false;
                        } else {
                            if marginal > 1.0 {
                                all_unit_marginals = false;
                            }
                            if marginal > max_marginal {
                                max_marginal = marginal;
                            }
                        }
                        m_slice[depth] = marginal;
                    }
                    for depth in written..active_drafts {
                        plain_prefix[p_base + depth + 1] = plain_acc;
                        power_prefix[p_base + depth + 1] = power_acc;
                        if !(zero_marginal.is_finite() && zero_marginal >= 0.0) {
                            all_marginals_non_neg = false;
                            all_unit_marginals = false;
                        } else {
                            if zero_marginal > 1.0 {
                                all_unit_marginals = false;
                            }
                            if zero_marginal > max_marginal {
                                max_marginal = zero_marginal;
                            }
                        }
                        m_slice[depth] = zero_marginal;
                    }
                }
                if active_drafts < max_drafts {
                    plain_prefix[p_base + 1 + active_drafts..p_base + stride].fill(plain_acc);
                    power_prefix[p_base + 1 + active_drafts..p_base + stride].fill(power_acc);
                }
                if base_ceiling > 0 {
                    let lane_yield = 1.0 + power_acc;
                    if lane_yield > max_lane_power_yield {
                        max_lane_power_yield = lane_yield;
                    }
                }
            }
        });
        Self {
            lane_count,
            max_drafts,
            stride,
            unit_alpha: false,
            output_token_value,
            decode_age_price,
            has_waiting_unforced,
            has_forced,
            eligible_lanes,
            all_marginals_non_neg,
            all_unit_marginals,
            max_marginal,
            max_lane_power_yield,
            max_wait,
            total_wait_sum,
            base_ceilings,
            skipped,
            max_base_ceiling,
            plain_prefix,
            power_prefix,
            marginals,
            ranked,
            ranked_prefix,
            ranked_len: 0,
            ranked_ready: false,
            max_cap_power_prefix,
            max_cap_power_prefix_ready: false,
            offers,
            offers_len: 0,
            offers_key: None,
            offers_gen: 0,
            prefix_gen: 0,
            prefix_active_len: 0,
            prefix_rows: 0,
            prefix_mask: LaneMask::EMPTY,
            prefix_low_mask: 0,
            scan_gen: 0,
            scan_active_len: 0,
            scan_available: 0,
            scan_cursor: 0,
            scan_verified,
            last_mode: LastEvalMode::None,
        }
    }

    /// Exact O(1) upper-bound rejection: returns `true` only when no cohort
    /// selection for `(batch, cap, packed, duration_us)` can beat or tie
    /// `incumbent`.
    #[inline(always)]
    pub(crate) fn upper_bound_cannot_beat(
        &self,
        batch: usize,
        cap: usize,
        packed: usize,
        duration_us: u64,
        incumbent: ValueRate,
    ) -> bool {
        if duration_us == 0
            || duration_us > u64::MAX / 1_000
            || incumbent.duration_ns == 0
            || !incumbent.score.is_finite()
            || self.has_forced
            || !self.all_marginals_non_neg
            || self.output_token_value < 0.0
            || self.decode_age_price < 0.0
            || self.eligible_lanes == 0
            || batch == 0
            || cap == 0
        {
            return false;
        }
        let active_len = batch.min(self.eligible_lanes);
        let extra = packed
            .saturating_sub(active_len)
            .min(active_len.saturating_mul(cap.saturating_sub(1)));
        let extra_bound = if extra == 0 {
            0.0
        } else if self.ranked_ready {
            self.ranked_prefix[extra.min(self.ranked_len)]
        } else {
            extra as f64 * self.max_marginal
        };
        let lane_bound = if self.max_cap_power_prefix_ready {
            self.max_cap_power_prefix[active_len]
        } else {
            active_len as f64 * self.max_lane_power_yield
        };
        let upper_ranked = (active_len as f64 + extra_bound).min(lane_bound);
        let wall_ms = duration_us as f64 * 1e-3;
        let wait_bound = if self.has_waiting_unforced {
            (active_len as f64 * self.max_wait).min(self.total_wait_sum)
        } else {
            0.0
        };
        let upper_value =
            self.output_token_value * upper_ranked + (self.decode_age_price * wall_ms) * wait_bound;
        if !upper_value.is_finite() {
            return false;
        }
        // Division-free conservative test for:
        //   `upper_value / wall_ms - decode_age_price * wall_ms * 0.5 < incumbent.score`
        // Multiplying by `wall_ms > 0` avoids `divsd`; the 1e-10 / 1e-11 slack
        // covers both 512-lane summation rounding and the `1e-3` multiply.
        let safe_upper = upper_value * (1.0 + 1e-10) + 1e-10;
        let threshold = (incumbent.score + (self.decode_age_price * 0.5) * wall_ms) * wall_ms;
        let safe_rhs = threshold - threshold.abs() * 1e-11 - 1e-11;
        safe_rhs.is_finite() && safe_upper < safe_rhs
    }

    #[inline]
    fn plain_prefix_at(&self, lane: usize, draft_count: usize) -> f64 {
        self.plain_prefix[lane * self.stride + draft_count.min(self.max_drafts)]
    }

    #[inline]
    fn power_prefix_at(&self, lane: usize, draft_count: usize) -> f64 {
        let idx = lane * self.stride + draft_count.min(self.max_drafts);
        if self.unit_alpha {
            self.plain_prefix[idx]
        } else {
            self.power_prefix[idx]
        }
    }

    fn ensure_ranked(&mut self) {
        if self.ranked_ready {
            return;
        }
        let max_drafts = self.max_drafts;
        let draft_total = self.lane_count * max_drafts;
        self.ranked_prefix[0] = 0.0;
        if self.all_unit_marginals {
            self.ranked_len = if draft_total <= 64 {
                rank_unit_bucketed_stack::<64>(
                    self.lane_count,
                    max_drafts,
                    self.base_ceilings,
                    self.marginals,
                    self.ranked,
                    self.ranked_prefix,
                )
            } else if draft_total <= 128 {
                rank_unit_bucketed_stack::<128>(
                    self.lane_count,
                    max_drafts,
                    self.base_ceilings,
                    self.marginals,
                    self.ranked,
                    self.ranked_prefix,
                )
            } else {
                WIDE_RANK_SCRATCH.with(|cell| {
                    if let Ok(mut scratch) = cell.try_borrow_mut() {
                        let scratch = &mut *scratch;
                        if scratch.dst.len() < draft_total {
                            scratch.dst.resize(draft_total, rank_sort::RankSlot::ZERO);
                        }
                        rank_sort::rank_unit_marginals_direct(
                            self.lane_count,
                            max_drafts,
                            self.base_ceilings,
                            self.marginals,
                            &mut scratch.dst[..draft_total],
                            self.ranked,
                            self.ranked_prefix,
                        )
                    } else {
                        let mut dst = vec![rank_sort::RankSlot::ZERO; draft_total];
                        rank_sort::rank_unit_marginals_direct(
                            self.lane_count,
                            max_drafts,
                            self.base_ceilings,
                            self.marginals,
                            &mut dst,
                            self.ranked,
                            self.ranked_prefix,
                        )
                    }
                })
            };
        } else {
            self.ranked_len = if draft_total <= 64 {
                rank_general_stack::<64>(
                    self.lane_count,
                    max_drafts,
                    self.base_ceilings,
                    self.marginals,
                    self.ranked,
                    self.ranked_prefix,
                )
            } else if draft_total <= 128 {
                rank_general_stack::<128>(
                    self.lane_count,
                    max_drafts,
                    self.base_ceilings,
                    self.marginals,
                    self.ranked,
                    self.ranked_prefix,
                )
            } else if draft_total <= 256 {
                rank_general_stack::<256>(
                    self.lane_count,
                    max_drafts,
                    self.base_ceilings,
                    self.marginals,
                    self.ranked,
                    self.ranked_prefix,
                )
            } else if draft_total <= 512 {
                rank_general_stack::<512>(
                    self.lane_count,
                    max_drafts,
                    self.base_ceilings,
                    self.marginals,
                    self.ranked,
                    self.ranked_prefix,
                )
            } else {
                WIDE_RANK_SCRATCH.with(|cell| {
                    if let Ok(mut scratch) = cell.try_borrow_mut() {
                        if scratch.general.len() < draft_total {
                            scratch.general.resize(draft_total, DraftSlot::ZERO);
                        }
                        rank_general_into(
                            self.lane_count,
                            max_drafts,
                            self.base_ceilings,
                            self.marginals,
                            &mut scratch.general[..draft_total],
                            self.ranked,
                            self.ranked_prefix,
                        )
                    } else {
                        let mut slots = vec![DraftSlot::ZERO; draft_total];
                        rank_general_into(
                            self.lane_count,
                            max_drafts,
                            self.base_ceilings,
                            self.marginals,
                            &mut slots,
                            self.ranked,
                            self.ranked_prefix,
                        )
                    }
                })
            };
        }
        self.ranked_ready = true;
    }

    #[inline(never)]
    fn fill_local_cohort_verified<const CAP: usize>(
        &mut self,
        active_len: usize,
        available: usize,
        cap_limit: usize,
    ) {
        let max_drafts = self.max_drafts;
        if self.all_unit_marginals && active_len <= 64 {
            let mut lane_limits = [(0u32, 0u8); 64];
            let mut max_lim = 0usize;
            for (i, o) in self.offers[..active_len].iter().enumerate() {
                let lane = o.lane as usize;
                self.scan_verified[lane] = 1;
                let limit = (o.ceiling as usize)
                    .saturating_sub(1)
                    .min(cap_limit)
                    .min(max_drafts);
                max_lim = max_lim.max(limit);
                lane_limits[i] = (o.lane, limit as u8);
            }
            lane_limits[..active_len].sort_unstable_by_key(|&(lane, _)| lane);
            let mut src = [rank_sort::RankSlot::ZERO; CAP];
            let mut dst = [rank_sort::RankSlot::ZERO; CAP];
            let mut slot_count = 0usize;
            for depth in 0..max_lim {
                let depth_hi = (depth as u32) << 16;
                for &(lane_u32, lim) in &lane_limits[..active_len] {
                    if depth < usize::from(lim) {
                        let raw = self.marginals[(lane_u32 as usize) * max_drafts + depth];
                        let bits = if raw == 0.0 { 0u64 } else { raw.to_bits() };
                        src[slot_count] = rank_sort::RankSlot {
                            bits,
                            tie: depth_hi | lane_u32,
                        };
                        slot_count += 1;
                    }
                }
            }
            if available < slot_count {
                let written = rank_sort::bucket_sort_unit_prefix_into(
                    &src[..slot_count],
                    &mut dst[..slot_count],
                    available,
                    1.0,
                );
                debug_assert!(written >= available);
                for s in &dst[..available] {
                    self.scan_verified[(s.tie & 0xFFFF) as usize] += 1;
                }
            } else {
                for &(lane_u32, lim) in &lane_limits[..active_len] {
                    self.scan_verified[lane_u32 as usize] += usize::from(lim);
                }
            }
            self.scan_gen = 0;
            return;
        }
        let mut slots = [DraftSlot::ZERO; CAP];
        let mut slot_count = 0usize;
        let unit = self.all_unit_marginals;
        for o in &self.offers[..active_len] {
            let lane = o.lane as usize;
            self.scan_verified[lane] = 1;
            let limit = (o.ceiling as usize)
                .saturating_sub(1)
                .min(cap_limit)
                .min(max_drafts);
            let m_base = lane * max_drafts;
            for depth in 0..limit {
                let raw = self.marginals[m_base + depth];
                let key = if unit {
                    if raw == 0.0 {
                        0u64
                    } else {
                        raw.to_bits()
                    }
                } else {
                    f64_total_key(raw)
                };
                slots[slot_count] = DraftSlot {
                    key,
                    tie: ((depth as u32) << 16) | (lane as u32),
                };
                slot_count += 1;
            }
        }
        if available < slot_count {
            slots[..slot_count].select_nth_unstable_by(available, |a, b| {
                b.key.cmp(&a.key).then_with(|| a.tie.cmp(&b.tie))
            });
            for s in &slots[..available] {
                self.scan_verified[(s.tie & 0xFFFF) as usize] += 1;
            }
        } else {
            for s in &slots[..slot_count] {
                self.scan_verified[(s.tie & 0xFFFF) as usize] += 1;
            }
        }
        self.scan_gen = 0;
    }

    /// Evaluate one eligible graph with zero heap allocation.
    ///
    /// `cap` is `graph.lane_limit().min(graph.packed.max(1))` (pre-bounded by
    /// `policy.draft_tokens + 1` and `graph.width`).
    pub(crate) fn eval_shape(
        &mut self,
        batch: usize,
        cap: usize,
        packed: usize,
        duration_us: Option<u64>,
    ) -> Option<ChoiceSummary> {
        if self.lane_count == 0 || batch == 0 || cap == 0 {
            self.last_mode = LastEvalMode::None;
            return None;
        }
        let wall_ms = duration_us.unwrap_or(0) as f64 / 1_000.0;
        let age_price_per_wait = self.decode_age_price * wall_ms;

        // Fast path for `batch == 1`: pick the single highest-priority lane in
        // O(L) without sorting or disturbing the cached multi-lane offer order.
        if batch == 1 {
            let mut best: Option<CohortOffer> = None;
            for pos in 0..self.lane_count {
                let ceiling = self.base_ceilings[pos].min(cap);
                if ceiling == 0 {
                    continue;
                }
                let skip = self.skipped[pos];
                let key = if skip < MAX_COHORT_SKIP_ROUNDS {
                    let yield_at_ceiling = 1.0 + self.power_prefix_at(pos, ceiling - 1);
                    let priority = self.output_token_value * yield_at_ceiling
                        + self.decode_age_price * (wall_ms * f64::from(skip));
                    f64_total_key(priority)
                } else {
                    POS_INF_TOTAL_KEY
                };
                // `pos` strictly ascends, so equal keys keep the earlier lane.
                if best.is_none_or(|cur| key > cur.key) {
                    best = Some(CohortOffer {
                        key,
                        lane: pos as u32,
                        ceiling: ceiling as u32,
                    });
                }
            }
            let o = best?;
            let lane = o.lane as usize;
            let ceiling = o.ceiling as usize;
            let verified = if packed <= 1 { 1 } else { ceiling };
            #[cfg(test)]
            let mask = LaneMask::bit(lane);
            let expected_one = 1.0 + self.plain_prefix_at(lane, verified - 1);
            let priority = o.priority();
            let value = if priority.is_infinite() {
                priority
            } else {
                let ranked = if self.unit_alpha {
                    expected_one
                } else {
                    1.0 + self.power_prefix_at(lane, verified - 1)
                };
                self.output_token_value * ranked
                    + age_price_per_wait * f64::from(self.skipped[lane])
            };
            self.last_mode = LastEvalMode::Single {
                lane,
                ceiling,
                verified,
            };
            return Some(ChoiceSummary {
                #[cfg(test)]
                mask,
                active_count: 1,
                expected_tokens: expected_one,
                rate: ValueRate::new(
                    duration_us.unwrap_or(0).saturating_mul(1_000),
                    value,
                    self.decode_age_price,
                ),
            });
        }

        let eff_cap = cap.min(self.max_base_ceiling);
        if eff_cap == 0 {
            self.last_mode = LastEvalMode::None;
            return None;
        }
        // Non-evicting top-k fast path for narrow-budget small batches
        // (`batch <= 4`, `eff_cap < max_base_ceiling`, e.g. `2x8-tokens3..7`
        // and `4x8-tokens5..7`): selects the top `batch` lanes in one O(L)
        // pass without sorting all `L` lanes or evicting the cached full-cap
        // offer order and binding scan state.
        if eff_cap < self.max_base_ceiling && batch <= 4 && self.lane_count > 4 {
            let mut top = [CohortOffer::ZERO; 4];
            let mut top_len = 0usize;
            for pos in 0..self.lane_count {
                let ceiling = self.base_ceilings[pos].min(eff_cap);
                if ceiling == 0 {
                    continue;
                }
                let skip = self.skipped[pos];
                let key = if skip < MAX_COHORT_SKIP_ROUNDS {
                    let yield_at_ceiling = 1.0 + self.power_prefix_at(pos, ceiling - 1);
                    let priority = self.output_token_value * yield_at_ceiling
                        + self.decode_age_price * (wall_ms * f64::from(skip));
                    f64_total_key(priority)
                } else {
                    POS_INF_TOTAL_KEY
                };
                // `pos` strictly ascends, so equal keys never displace earlier lanes.
                if top_len == batch && key <= top[batch - 1].key {
                    continue;
                }
                let candidate = CohortOffer {
                    key,
                    lane: pos as u32,
                    ceiling: ceiling as u32,
                };
                let mut insert = top_len.min(batch - 1);
                if top_len < batch {
                    top_len += 1;
                }
                while insert > 0 && key > top[insert - 1].key {
                    top[insert] = top[insert - 1];
                    insert -= 1;
                }
                top[insert] = candidate;
            }
            if top_len == 0 {
                self.last_mode = LastEvalMode::None;
                return None;
            }
            let mut rows = 0usize;
            #[cfg(test)]
            let mut mask = LaneMask::EMPTY;
            let mut lanes_arr = [0usize; 4];
            let mut ceilings_arr = [0usize; 4];
            let mut verified_arr = [1usize; 4];
            for i in 0..top_len {
                let o = top[i];
                let lane = o.lane as usize;
                let ceiling = o.ceiling as usize;
                rows += ceiling;
                #[cfg(test)]
                mask.set(lane);
                lanes_arr[i] = lane;
                ceilings_arr[i] = ceiling;
            }
            if packed <= top_len {
                // `verified_arr` already holds `1` for every active lane.
            } else if rows <= packed {
                verified_arr[..top_len].copy_from_slice(&ceilings_arr[..top_len]);
            } else if self.max_drafts <= 7 {
                // Select the top `need` draft slots directly across the `<= 4`
                // selected lanes (`<= 28` slots) without sorting/scanning the
                // entire wave's `ranked` array.
                let need = packed - top_len;
                let cap_limit = eff_cap.saturating_sub(1).min(self.max_drafts);
                let mut slots = [DraftSlot::ZERO; 28];
                let mut slot_count = 0usize;
                for i in 0..top_len {
                    let lane = lanes_arr[i];
                    let limit = ceilings_arr[i].saturating_sub(1).min(cap_limit);
                    let m_base = lane * self.max_drafts;
                    for depth in 0..limit {
                        slots[slot_count] = DraftSlot {
                            key: f64_total_key(self.marginals[m_base + depth]),
                            tie: ((depth as u32) << 16) | (lane as u32),
                        };
                        slot_count += 1;
                    }
                }
                if slot_count <= need {
                    verified_arr[..top_len].copy_from_slice(&ceilings_arr[..top_len]);
                } else {
                    slots[..slot_count].select_nth_unstable_by(need, |a, b| {
                        b.key.cmp(&a.key).then_with(|| a.tie.cmp(&b.tie))
                    });
                    for s in &slots[..need] {
                        let lane = (s.tie & 0xFFFF) as usize;
                        for i in 0..top_len {
                            if lanes_arr[i] == lane {
                                verified_arr[i] += 1;
                                break;
                            }
                        }
                    }
                }
            } else {
                let mut need = packed - top_len;
                self.ensure_ranked();
                let cap_limit = eff_cap.saturating_sub(1);
                let ranked = &self.ranked[..self.ranked_len];
                for &slot in ranked {
                    if need == 0 {
                        break;
                    }
                    if ((slot >> 16) as usize) >= cap_limit {
                        continue;
                    }
                    let lane = (slot & 0xFFFF) as usize;
                    for i in 0..top_len {
                        if lanes_arr[i] == lane {
                            verified_arr[i] += 1;
                            need -= 1;
                            break;
                        }
                    }
                }
            }
            let mut expected_tokens_sum = 0.0;
            let mut value = 0.0;
            for i in 0..top_len {
                let o = top[i];
                let lane = o.lane as usize;
                let verified = verified_arr[i];
                let expected_one = 1.0 + self.plain_prefix_at(lane, verified - 1);
                expected_tokens_sum += expected_one;
                let priority = o.priority();
                value += if priority.is_infinite() {
                    priority
                } else {
                    let ranked = if self.unit_alpha {
                        expected_one
                    } else {
                        1.0 + self.power_prefix_at(lane, verified - 1)
                    };
                    self.output_token_value * ranked
                        + age_price_per_wait * f64::from(self.skipped[lane])
                };
            }
            self.last_mode = LastEvalMode::SmallCap {
                len: top_len,
                lanes: lanes_arr,
                ceilings: ceilings_arr,
                verified: verified_arr,
            };
            return Some(ChoiceSummary {
                #[cfg(test)]
                mask,
                active_count: top_len as u32,
                expected_tokens: expected_tokens_sum,
                rate: ValueRate::new(
                    duration_us.unwrap_or(0).saturating_mul(1_000),
                    value,
                    self.decode_age_price,
                ),
            });
        }

        let duration_key = if self.has_waiting_unforced {
            duration_us.unwrap_or(0)
        } else {
            0
        };
        if self.offers_key != Some((eff_cap, duration_key)) {
            let mut count = 0usize;
            let mut ordered = true;
            let mut prev_key = u64::MAX;
            let mut min_fin_key = u64::MAX;
            let mut max_fin_key = 0u64;
            for pos in 0..self.lane_count {
                let ceiling = self.base_ceilings[pos].min(eff_cap);
                if ceiling == 0 {
                    continue;
                }
                let skip = self.skipped[pos];
                let key = if skip < MAX_COHORT_SKIP_ROUNDS {
                    let yield_at_ceiling = 1.0 + self.power_prefix_at(pos, ceiling - 1);
                    let priority = self.output_token_value * yield_at_ceiling
                        + self.decode_age_price * (wall_ms * f64::from(skip));
                    f64_total_key(priority)
                } else {
                    POS_INF_TOTAL_KEY
                };
                if key != POS_INF_TOTAL_KEY {
                    if key < min_fin_key {
                        min_fin_key = key;
                    }
                    if key > max_fin_key {
                        max_fin_key = key;
                    }
                }
                if key > prev_key {
                    ordered = false;
                }
                prev_key = key;
                self.offers[count] = CohortOffer {
                    key,
                    lane: pos as u32,
                    ceiling: ceiling as u32,
                };
                count += 1;
            }
            if !ordered {
                let slice = &mut self.offers[..count];
                if count <= 32 {
                    // Lanes were emitted in strictly ascending order; stable
                    // insertion sort on `key` descending preserves lane ties
                    // with a single integer comparison.
                    for i in 1..count {
                        let cur = slice[i];
                        let mut j = i;
                        while j > 0 && cur.key > slice[j - 1].key {
                            slice[j] = slice[j - 1];
                            j -= 1;
                        }
                        slice[j] = cur;
                    }
                } else if count <= INLINE_WAVE_LANES {
                    let mut tmp = [CohortOffer::ZERO; INLINE_WAVE_LANES];
                    rank_sort::bucket_sort_u64_desc_stable(
                        slice,
                        &mut tmp[..count],
                        min_fin_key,
                        max_fin_key,
                        POS_INF_TOTAL_KEY,
                        |o| o.key,
                    );
                } else {
                    WIDE_RANK_SCRATCH.with(|cell| {
                        if let Ok(mut scratch) = cell.try_borrow_mut() {
                            if scratch.offer_scratch.len() < count {
                                scratch.offer_scratch.resize(count, CohortOffer::ZERO);
                            }
                            rank_sort::bucket_sort_u64_desc_stable(
                                slice,
                                &mut scratch.offer_scratch[..count],
                                min_fin_key,
                                max_fin_key,
                                POS_INF_TOTAL_KEY,
                                |o| o.key,
                            );
                        } else {
                            slice.sort_unstable_by(|a, b| {
                                b.key.cmp(&a.key).then_with(|| a.lane.cmp(&b.lane))
                            });
                        }
                    });
                }
            }
            self.offers_len = count;
            self.offers_key = Some((eff_cap, duration_key));
            self.offers_gen = self.offers_gen.wrapping_add(1).max(1);
            self.prefix_gen = 0;
            self.scan_gen = 0;
            if eff_cap == self.max_base_ceiling
                && !self.has_waiting_unforced
                && !self.has_forced
                && self.output_token_value > 0.0
                && !self.max_cap_power_prefix_ready
            {
                self.max_cap_power_prefix[0] = 0.0;
                let mut acc = 0.0;
                for i in 0..count {
                    let o = self.offers[i];
                    acc += 1.0 + self.power_prefix_at(o.lane as usize, o.ceiling as usize - 1);
                    self.max_cap_power_prefix[i + 1] = acc;
                }
                self.max_cap_power_prefix_ready = true;
            }
        }
        if self.offers_len == 0 {
            self.last_mode = LastEvalMode::None;
            return None;
        }
        let active_len = self.offers_len.min(batch);
        if self.prefix_gen != self.offers_gen || self.prefix_active_len != active_len {
            let mut rows = 0usize;
            let small_wave = self.lane_count <= INLINE_WAVE_LANES;
            let (mask, low_mask) = if small_wave {
                let mut low_mask = 0u64;
                for o in &self.offers[..active_len] {
                    rows += o.ceiling as usize;
                    low_mask |= 1u64 << o.lane;
                }
                (LaneMask::from_u64(low_mask), low_mask)
            } else {
                let mut mask = LaneMask::EMPTY;
                for o in &self.offers[..active_len] {
                    rows += o.ceiling as usize;
                    mask.set(o.lane as usize);
                }
                (mask, 0u64)
            };
            self.prefix_gen = self.offers_gen;
            self.prefix_active_len = active_len;
            self.prefix_rows = rows;
            self.prefix_mask = mask;
            self.prefix_low_mask = low_mask;
        }
        let rows = self.prefix_rows;
        let mask = self.prefix_mask;
        let low_mask = self.prefix_low_mask;

        let mode = if packed <= active_len {
            LastEvalMode::AllOne { active_len }
        } else if rows <= packed {
            LastEvalMode::AtCeiling { active_len }
        } else {
            let available = packed - active_len;
            let local_slots = rows - active_len;
            let total_wave_slots = self.lane_count.saturating_mul(self.max_drafts);
            let cap_limit = cap.saturating_sub(1);
            if !self.ranked_ready
                && active_len < self.lane_count
                && local_slots <= 448
                && local_slots.saturating_mul(2) < total_wave_slots
            {
                if local_slots <= 64 {
                    self.fill_local_cohort_verified::<64>(active_len, available, cap_limit);
                } else if local_slots <= 128 {
                    self.fill_local_cohort_verified::<128>(active_len, available, cap_limit);
                } else if local_slots <= 256 {
                    self.fill_local_cohort_verified::<256>(active_len, available, cap_limit);
                } else {
                    self.fill_local_cohort_verified::<448>(active_len, available, cap_limit);
                }
                LastEvalMode::Scanned { active_len }
            } else {
                self.ensure_ranked();
                let resume = self.scan_gen == self.offers_gen
                    && self.scan_active_len == active_len
                    && available >= self.scan_available;
                if !resume {
                    for o in &self.offers[..active_len] {
                        self.scan_verified[o.lane as usize] = 1;
                    }
                    self.scan_gen = self.offers_gen;
                    self.scan_active_len = active_len;
                    self.scan_available = 0;
                    self.scan_cursor = 0;
                }
                let mut need = available - self.scan_available;
                let mut cursor = self.scan_cursor;
                let ranked = &self.ranked[..self.ranked_len];
                let all_full_depth = cap >= self.max_base_ceiling;
                let small_wave = self.lane_count <= INLINE_WAVE_LANES;
                if need > 0 {
                    if all_full_depth && active_len == self.lane_count {
                        let take = need.min(ranked.len() - cursor);
                        for &slot in &ranked[cursor..cursor + take] {
                            self.scan_verified[(slot & 0xFFFF) as usize] += 1;
                        }
                        cursor += take;
                    } else if all_full_depth && small_wave {
                        while need > 0 && cursor < ranked.len() {
                            let slot = ranked[cursor];
                            cursor += 1;
                            let lane = (slot & 0xFFFF) as usize;
                            let hit = ((low_mask >> lane) & 1) as usize;
                            self.scan_verified[lane] += hit;
                            need -= hit;
                        }
                    } else if all_full_depth {
                        while need > 0 && cursor < ranked.len() {
                            let slot = ranked[cursor];
                            cursor += 1;
                            let lane = (slot & 0xFFFF) as usize;
                            let hit = usize::from(mask.contains(lane));
                            self.scan_verified[lane] += hit;
                            need -= hit;
                        }
                    } else if small_wave {
                        while need > 0 && cursor < ranked.len() {
                            let slot = ranked[cursor];
                            cursor += 1;
                            let lane = (slot & 0xFFFF) as usize;
                            let hit = usize::from(
                                ((low_mask >> lane) & 1) != 0
                                    && ((slot >> 16) as usize) < cap_limit,
                            );
                            self.scan_verified[lane] += hit;
                            need -= hit;
                        }
                    } else {
                        while need > 0 && cursor < ranked.len() {
                            let slot = ranked[cursor];
                            cursor += 1;
                            let lane = (slot & 0xFFFF) as usize;
                            let hit = usize::from(
                                mask.contains(lane) && ((slot >> 16) as usize) < cap_limit,
                            );
                            self.scan_verified[lane] += hit;
                            need -= hit;
                        }
                    }
                }
                self.scan_cursor = cursor;
                self.scan_available = available;
                LastEvalMode::Scanned { active_len }
            }
        };
        self.last_mode = mode;

        let mut expected_tokens_sum = 0.0;
        let mut value = 0.0;
        let offers = &self.offers[..active_len];
        let stride = self.stride;
        let max_drafts = self.max_drafts;
        let plain_prefix = &*self.plain_prefix;
        let power_prefix = if self.unit_alpha {
            plain_prefix
        } else {
            &*self.power_prefix
        };
        let output_token_value = self.output_token_value;
        let unit_alpha = self.unit_alpha;
        let scan_verified = &*self.scan_verified;
        let fast_unit = unit_alpha
            && !self.has_forced
            && !self.has_waiting_unforced
            && self.all_unit_marginals
            && (0.0..=1e100).contains(&output_token_value);
        let pow2_value = output_token_value == 64.0;
        match mode {
            LastEvalMode::AllOne { .. } => {
                if fast_unit && pow2_value {
                    expected_tokens_sum = active_len as f64;
                    value = 64.0 * expected_tokens_sum;
                } else if fast_unit {
                    expected_tokens_sum = active_len as f64;
                    for _ in offers {
                        value += output_token_value;
                    }
                } else {
                    for o in offers {
                        expected_tokens_sum += 1.0;
                        let priority = o.priority();
                        value += if priority.is_infinite() {
                            priority
                        } else {
                            output_token_value * 1.0
                                + age_price_per_wait * f64::from(self.skipped[o.lane as usize])
                        };
                    }
                }
            }
            LastEvalMode::AtCeiling { .. } => {
                if fast_unit && pow2_value {
                    for o in offers {
                        let idx =
                            (o.lane as usize) * stride + (o.ceiling as usize - 1).min(max_drafts);
                        expected_tokens_sum += 1.0 + plain_prefix[idx];
                    }
                    value = 64.0 * expected_tokens_sum;
                } else if fast_unit {
                    for o in offers {
                        let idx =
                            (o.lane as usize) * stride + (o.ceiling as usize - 1).min(max_drafts);
                        let expected_one = 1.0 + plain_prefix[idx];
                        expected_tokens_sum += expected_one;
                        value += output_token_value * expected_one;
                    }
                } else {
                    for o in offers {
                        let lane = o.lane as usize;
                        let idx = lane * stride + (o.ceiling as usize - 1).min(max_drafts);
                        let expected_one = 1.0 + plain_prefix[idx];
                        expected_tokens_sum += expected_one;
                        let priority = o.priority();
                        value += if priority.is_infinite() {
                            priority
                        } else {
                            let ranked = if unit_alpha {
                                expected_one
                            } else {
                                1.0 + power_prefix[idx]
                            };
                            output_token_value * ranked
                                + age_price_per_wait * f64::from(self.skipped[lane])
                        };
                    }
                }
            }
            LastEvalMode::Scanned { .. } => {
                if fast_unit && pow2_value {
                    for o in offers {
                        let lane = o.lane as usize;
                        let verified = scan_verified[lane];
                        let idx = lane * stride + (verified - 1).min(max_drafts);
                        expected_tokens_sum += 1.0 + plain_prefix[idx];
                    }
                    value = 64.0 * expected_tokens_sum;
                } else if fast_unit {
                    for o in offers {
                        let lane = o.lane as usize;
                        let verified = scan_verified[lane];
                        let idx = lane * stride + (verified - 1).min(max_drafts);
                        let expected_one = 1.0 + plain_prefix[idx];
                        expected_tokens_sum += expected_one;
                        value += output_token_value * expected_one;
                    }
                } else {
                    for o in offers {
                        let lane = o.lane as usize;
                        let verified = scan_verified[lane];
                        let idx = lane * stride + (verified - 1).min(max_drafts);
                        let expected_one = 1.0 + plain_prefix[idx];
                        expected_tokens_sum += expected_one;
                        let priority = o.priority();
                        value += if priority.is_infinite() {
                            priority
                        } else {
                            let ranked = if unit_alpha {
                                expected_one
                            } else {
                                1.0 + power_prefix[idx]
                            };
                            output_token_value * ranked
                                + age_price_per_wait * f64::from(self.skipped[lane])
                        };
                    }
                }
            }
            LastEvalMode::None | LastEvalMode::Single { .. } | LastEvalMode::SmallCap { .. } => {
                unreachable!()
            }
        }

        Some(ChoiceSummary {
            #[cfg(test)]
            mask,
            active_count: active_len as u32,
            expected_tokens: expected_tokens_sum,
            rate: ValueRate::new(
                duration_us.unwrap_or(0).saturating_mul(1_000),
                value,
                self.decode_age_price,
            ),
        })
    }

    /// Materialize the winning per-lane lengths from the most recent
    /// [`Self::eval_shape`] call into `dst[..lane_count]`.
    pub(crate) fn write_last_lengths(&self, device_prefix: bool, dst: &mut [usize]) {
        dst[..self.lane_count].fill(0);
        match self.last_mode {
            LastEvalMode::None => {}
            LastEvalMode::Single {
                lane,
                ceiling,
                verified,
            } => {
                dst[lane] = if device_prefix { ceiling } else { verified };
            }
            LastEvalMode::SmallCap {
                len,
                lanes,
                ceilings,
                verified,
            } => {
                for i in 0..len {
                    dst[lanes[i]] = if device_prefix {
                        ceilings[i]
                    } else {
                        verified[i]
                    };
                }
            }
            LastEvalMode::AllOne { active_len } => {
                for o in &self.offers[..active_len] {
                    dst[o.lane as usize] = if device_prefix { o.ceiling as usize } else { 1 };
                }
            }
            LastEvalMode::AtCeiling { active_len } => {
                for o in &self.offers[..active_len] {
                    dst[o.lane as usize] = o.ceiling as usize;
                }
            }
            LastEvalMode::Scanned { active_len } => {
                for o in &self.offers[..active_len] {
                    let lane = o.lane as usize;
                    dst[lane] = if device_prefix {
                        o.ceiling as usize
                    } else {
                        self.scan_verified[lane]
                    };
                }
            }
        }
    }
}

#[derive(Default)]
struct FamilyScratch {
    plain_prefix: Vec<f64>,
    power_prefix: Vec<f64>,
    marginals: Vec<f64>,
    ranked: Vec<u32>,
    ranked_prefix: Vec<f64>,
    max_cap_power_prefix: Vec<f64>,
    offers: Vec<CohortOffer>,
    scan_verified: Vec<usize>,
}

impl FamilyScratch {
    fn ensure(
        &mut self,
        lane_count: usize,
        prefix_total: usize,
        draft_total: usize,
        need_power: bool,
    ) {
        if self.plain_prefix.len() < prefix_total {
            self.plain_prefix.resize(prefix_total, 0.0);
        }
        if need_power && self.power_prefix.len() < prefix_total {
            self.power_prefix.resize(prefix_total, 0.0);
        }
        if self.marginals.len() < draft_total {
            self.marginals.resize(draft_total, 0.0);
        }
        if self.ranked.len() < draft_total {
            self.ranked.resize(draft_total, 0);
        }
        let rp_len = draft_total + 1;
        if self.ranked_prefix.len() < rp_len {
            self.ranked_prefix.resize(rp_len, 0.0);
        }
        let mcp_len = lane_count + 1;
        if self.max_cap_power_prefix.len() < mcp_len {
            self.max_cap_power_prefix.resize(mcp_len, 0.0);
        }
        if self.offers.len() < lane_count {
            self.offers.resize(lane_count, CohortOffer::ZERO);
        }
        if self.scan_verified.len() < lane_count {
            self.scan_verified.resize(lane_count, 0);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build<'a>(
        &'a mut self,
        lane_count: usize,
        max_drafts: usize,
        prefix_total: usize,
        draft_total: usize,
        need_power: bool,
        alpha: f64,
        output_token_value: f64,
        decode_age_price: f64,
        base_ceilings: &'a [usize],
        skipped: &'a [u32],
        has_waiting_unforced: bool,
        curve: impl FnMut(usize, &mut [f64]) -> usize,
    ) -> CohortFamily<'a> {
        self.ensure(lane_count, prefix_total, draft_total, need_power);
        if need_power {
            CohortFamily::init_pow(
                lane_count,
                max_drafts,
                alpha,
                output_token_value,
                decode_age_price,
                base_ceilings,
                skipped,
                has_waiting_unforced,
                &mut self.plain_prefix[..prefix_total],
                &mut self.power_prefix[..prefix_total],
                &mut self.marginals[..draft_total],
                &mut self.ranked[..draft_total],
                &mut self.ranked_prefix[..draft_total + 1],
                &mut self.max_cap_power_prefix[..lane_count + 1],
                &mut self.offers[..lane_count],
                &mut self.scan_verified[..lane_count],
                curve,
            )
        } else {
            CohortFamily::init_unit(
                lane_count,
                max_drafts,
                output_token_value,
                decode_age_price,
                base_ceilings,
                skipped,
                has_waiting_unforced,
                &mut self.plain_prefix[..prefix_total],
                &mut self.marginals[..draft_total],
                &mut self.ranked[..draft_total],
                &mut self.ranked_prefix[..draft_total + 1],
                &mut self.max_cap_power_prefix[..lane_count + 1],
                &mut self.offers[..lane_count],
                &mut self.scan_verified[..lane_count],
                curve,
            )
        }
    }
}

#[derive(Default)]
struct WideCohortScratch {
    forecast: FamilyScratch,
    survival: FamilyScratch,
}

thread_local! {
    static WIDE_COHORT_SCRATCH: RefCell<WideCohortScratch> =
        RefCell::new(WideCohortScratch::default());
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn with_cohort_families_wide_tls<R>(
    lane_count: usize,
    max_drafts: usize,
    prefix_total: usize,
    draft_total: usize,
    need_power: bool,
    alpha: f64,
    output_token_value: f64,
    decode_age_price: f64,
    base_ceilings: &[usize],
    skipped: &[u32],
    has_waiting_unforced: bool,
    need_forecast: bool,
    need_survival: bool,
    forecast_curve: impl FnMut(usize, &mut [f64]) -> usize,
    survival_curve: impl FnMut(usize, &mut [f64]) -> usize,
    run: impl for<'a> FnOnce(Option<&mut CohortFamily<'a>>, Option<&mut CohortFamily<'a>>) -> R,
) -> R {
    let run_with = |scratch: &mut WideCohortScratch| -> R {
        let mut forecast = need_forecast.then(|| {
            scratch.forecast.build(
                lane_count,
                max_drafts,
                prefix_total,
                draft_total,
                need_power,
                alpha,
                output_token_value,
                decode_age_price,
                base_ceilings,
                skipped,
                has_waiting_unforced,
                forecast_curve,
            )
        });
        let mut survival = need_survival.then(|| {
            scratch.survival.build(
                lane_count,
                max_drafts,
                prefix_total,
                draft_total,
                need_power,
                alpha,
                output_token_value,
                decode_age_price,
                base_ceilings,
                skipped,
                has_waiting_unforced,
                survival_curve,
            )
        });
        run(forecast.as_mut(), survival.as_mut())
    };
    WIDE_COHORT_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            run_with(&mut scratch)
        } else {
            let mut fallback = WideCohortScratch::default();
            run_with(&mut fallback)
        }
    })
}

/// Run a multi-graph cohort sweep using stack-allocated per-family caches for
/// waves up to `INLINE_WAVE_LANES` (64) and recycled thread-local scratch for
/// wider waves (C512-C2048), eliminating per-wave heap allocations.
#[allow(clippy::too_many_arguments)]
pub(crate) fn with_cohort_families<R>(
    lane_count: usize,
    max_drafts: usize,
    alpha: f64,
    output_token_value: f64,
    decode_age_price: f64,
    base_ceilings: &[usize],
    skipped: &[u32],
    need_forecast: bool,
    need_survival: bool,
    forecast_curve: impl FnMut(usize, &mut [f64]) -> usize,
    survival_curve: impl FnMut(usize, &mut [f64]) -> usize,
    run: impl for<'a> FnOnce(Option<&mut CohortFamily<'a>>, Option<&mut CohortFamily<'a>>) -> R,
) -> R {
    let has_waiting_unforced =
        decode_age_price != 0.0 && skipped.iter().any(|&s| s > 0 && s < MAX_COHORT_SKIP_ROUNDS);
    let stride = max_drafts + 1;
    let prefix_total = lane_count * stride;
    let draft_total = lane_count * max_drafts;
    let need_power = alpha != 1.0;

    if need_forecast != need_survival {
        let is_forecast = need_forecast;
        if lane_count <= 4 && prefix_total <= 32 {
            with_single_cohort_stack::<32, 4, 5, R>(
                lane_count,
                max_drafts,
                prefix_total,
                draft_total,
                need_power,
                alpha,
                output_token_value,
                decode_age_price,
                base_ceilings,
                skipped,
                has_waiting_unforced,
                is_forecast,
                forecast_curve,
                survival_curve,
                run,
            )
        } else if lane_count <= 8 && prefix_total <= 64 {
            with_single_cohort_stack::<64, 8, 9, R>(
                lane_count,
                max_drafts,
                prefix_total,
                draft_total,
                need_power,
                alpha,
                output_token_value,
                decode_age_price,
                base_ceilings,
                skipped,
                has_waiting_unforced,
                is_forecast,
                forecast_curve,
                survival_curve,
                run,
            )
        } else if lane_count <= 16 && prefix_total <= 128 {
            with_single_cohort_stack::<128, 16, 17, R>(
                lane_count,
                max_drafts,
                prefix_total,
                draft_total,
                need_power,
                alpha,
                output_token_value,
                decode_age_price,
                base_ceilings,
                skipped,
                has_waiting_unforced,
                is_forecast,
                forecast_curve,
                survival_curve,
                run,
            )
        } else {
            with_cohort_families_wide_tls(
                lane_count,
                max_drafts,
                prefix_total,
                draft_total,
                need_power,
                alpha,
                output_token_value,
                decode_age_price,
                base_ceilings,
                skipped,
                has_waiting_unforced,
                need_forecast,
                need_survival,
                forecast_curve,
                survival_curve,
                run,
            )
        }
    } else if !need_forecast && !need_survival {
        run(None, None)
    } else if lane_count <= 4 && prefix_total <= 32 {
        with_dual_cohort_stack::<32, 4, 5, R>(
            lane_count,
            max_drafts,
            prefix_total,
            draft_total,
            need_power,
            alpha,
            output_token_value,
            decode_age_price,
            base_ceilings,
            skipped,
            has_waiting_unforced,
            forecast_curve,
            survival_curve,
            run,
        )
    } else if lane_count <= 8 && prefix_total <= 64 {
        with_dual_cohort_stack::<64, 8, 9, R>(
            lane_count,
            max_drafts,
            prefix_total,
            draft_total,
            need_power,
            alpha,
            output_token_value,
            decode_age_price,
            base_ceilings,
            skipped,
            has_waiting_unforced,
            forecast_curve,
            survival_curve,
            run,
        )
    } else if lane_count <= 16 && prefix_total <= 128 {
        with_dual_cohort_stack::<128, 16, 17, R>(
            lane_count,
            max_drafts,
            prefix_total,
            draft_total,
            need_power,
            alpha,
            output_token_value,
            decode_age_price,
            base_ceilings,
            skipped,
            has_waiting_unforced,
            forecast_curve,
            survival_curve,
            run,
        )
    } else {
        with_cohort_families_wide_tls(
            lane_count,
            max_drafts,
            prefix_total,
            draft_total,
            need_power,
            alpha,
            output_token_value,
            decode_age_price,
            base_ceilings,
            skipped,
            has_waiting_unforced,
            true,
            true,
            forecast_curve,
            survival_curve,
            run,
        )
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn with_dual_cohort_stack<const N: usize, const L: usize, const LP1: usize, R>(
    lane_count: usize,
    max_drafts: usize,
    prefix_total: usize,
    draft_total: usize,
    need_power: bool,
    alpha: f64,
    output_token_value: f64,
    decode_age_price: f64,
    base_ceilings: &[usize],
    skipped: &[u32],
    has_waiting_unforced: bool,
    forecast_curve: impl FnMut(usize, &mut [f64]) -> usize,
    survival_curve: impl FnMut(usize, &mut [f64]) -> usize,
    run: impl for<'a> FnOnce(Option<&mut CohortFamily<'a>>, Option<&mut CohortFamily<'a>>) -> R,
) -> R {
    if need_power {
        with_dual_cohort_stack_pow::<N, L, LP1, R>(
            lane_count,
            max_drafts,
            prefix_total,
            draft_total,
            alpha,
            output_token_value,
            decode_age_price,
            base_ceilings,
            skipped,
            has_waiting_unforced,
            forecast_curve,
            survival_curve,
            run,
        )
    } else {
        with_dual_cohort_stack_unit::<N, L, LP1, R>(
            lane_count,
            max_drafts,
            prefix_total,
            draft_total,
            output_token_value,
            decode_age_price,
            base_ceilings,
            skipped,
            has_waiting_unforced,
            forecast_curve,
            survival_curve,
            run,
        )
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn with_dual_cohort_stack_unit<const N: usize, const L: usize, const LP1: usize, R>(
    lane_count: usize,
    max_drafts: usize,
    prefix_total: usize,
    draft_total: usize,
    output_token_value: f64,
    decode_age_price: f64,
    base_ceilings: &[usize],
    skipped: &[u32],
    has_waiting_unforced: bool,
    forecast_curve: impl FnMut(usize, &mut [f64]) -> usize,
    survival_curve: impl FnMut(usize, &mut [f64]) -> usize,
    run: impl for<'a> FnOnce(Option<&mut CohortFamily<'a>>, Option<&mut CohortFamily<'a>>) -> R,
) -> R {
    let mut f_plain = [0.0f64; N];
    let mut f_marginals = [0.0f64; N];
    let mut f_ranked = [0u32; N];
    let mut f_ranked_prefix = [0.0f64; N];
    let mut f_max_cap_prefix = [0.0f64; LP1];
    let mut f_offers = [CohortOffer::ZERO; L];
    let mut f_verified = [0usize; L];
    let mut s_plain = [0.0f64; N];
    let mut s_marginals = [0.0f64; N];
    let mut s_ranked = [0u32; N];
    let mut s_ranked_prefix = [0.0f64; N];
    let mut s_max_cap_prefix = [0.0f64; LP1];
    let mut s_offers = [CohortOffer::ZERO; L];
    let mut s_verified = [0usize; L];
    let mut forecast = CohortFamily::init_unit(
        lane_count,
        max_drafts,
        output_token_value,
        decode_age_price,
        base_ceilings,
        skipped,
        has_waiting_unforced,
        &mut f_plain[..prefix_total],
        &mut f_marginals[..draft_total],
        &mut f_ranked[..draft_total],
        &mut f_ranked_prefix[..draft_total + 1],
        &mut f_max_cap_prefix[..lane_count + 1],
        &mut f_offers[..lane_count],
        &mut f_verified[..lane_count],
        forecast_curve,
    );
    let mut survival = CohortFamily::init_unit(
        lane_count,
        max_drafts,
        output_token_value,
        decode_age_price,
        base_ceilings,
        skipped,
        has_waiting_unforced,
        &mut s_plain[..prefix_total],
        &mut s_marginals[..draft_total],
        &mut s_ranked[..draft_total],
        &mut s_ranked_prefix[..draft_total + 1],
        &mut s_max_cap_prefix[..lane_count + 1],
        &mut s_offers[..lane_count],
        &mut s_verified[..lane_count],
        survival_curve,
    );
    run(Some(&mut forecast), Some(&mut survival))
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn with_dual_cohort_stack_pow<const N: usize, const L: usize, const LP1: usize, R>(
    lane_count: usize,
    max_drafts: usize,
    prefix_total: usize,
    draft_total: usize,
    alpha: f64,
    output_token_value: f64,
    decode_age_price: f64,
    base_ceilings: &[usize],
    skipped: &[u32],
    has_waiting_unforced: bool,
    forecast_curve: impl FnMut(usize, &mut [f64]) -> usize,
    survival_curve: impl FnMut(usize, &mut [f64]) -> usize,
    run: impl for<'a> FnOnce(Option<&mut CohortFamily<'a>>, Option<&mut CohortFamily<'a>>) -> R,
) -> R {
    let mut f_plain = [0.0f64; N];
    let mut f_power = [0.0f64; N];
    let mut f_marginals = [0.0f64; N];
    let mut f_ranked = [0u32; N];
    let mut f_ranked_prefix = [0.0f64; N];
    let mut f_max_cap_prefix = [0.0f64; LP1];
    let mut f_offers = [CohortOffer::ZERO; L];
    let mut f_verified = [0usize; L];
    let mut s_plain = [0.0f64; N];
    let mut s_power = [0.0f64; N];
    let mut s_marginals = [0.0f64; N];
    let mut s_ranked = [0u32; N];
    let mut s_ranked_prefix = [0.0f64; N];
    let mut s_max_cap_prefix = [0.0f64; LP1];
    let mut s_offers = [CohortOffer::ZERO; L];
    let mut s_verified = [0usize; L];
    let mut forecast = CohortFamily::init_pow(
        lane_count,
        max_drafts,
        alpha,
        output_token_value,
        decode_age_price,
        base_ceilings,
        skipped,
        has_waiting_unforced,
        &mut f_plain[..prefix_total],
        &mut f_power[..prefix_total],
        &mut f_marginals[..draft_total],
        &mut f_ranked[..draft_total],
        &mut f_ranked_prefix[..draft_total + 1],
        &mut f_max_cap_prefix[..lane_count + 1],
        &mut f_offers[..lane_count],
        &mut f_verified[..lane_count],
        forecast_curve,
    );
    let mut survival = CohortFamily::init_pow(
        lane_count,
        max_drafts,
        alpha,
        output_token_value,
        decode_age_price,
        base_ceilings,
        skipped,
        has_waiting_unforced,
        &mut s_plain[..prefix_total],
        &mut s_power[..prefix_total],
        &mut s_marginals[..draft_total],
        &mut s_ranked[..draft_total],
        &mut s_ranked_prefix[..draft_total + 1],
        &mut s_max_cap_prefix[..lane_count + 1],
        &mut s_offers[..lane_count],
        &mut s_verified[..lane_count],
        survival_curve,
    );
    run(Some(&mut forecast), Some(&mut survival))
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn with_single_cohort_stack<const N: usize, const L: usize, const LP1: usize, R>(
    lane_count: usize,
    max_drafts: usize,
    prefix_total: usize,
    draft_total: usize,
    need_power: bool,
    alpha: f64,
    output_token_value: f64,
    decode_age_price: f64,
    base_ceilings: &[usize],
    skipped: &[u32],
    has_waiting_unforced: bool,
    is_forecast: bool,
    forecast_curve: impl FnMut(usize, &mut [f64]) -> usize,
    survival_curve: impl FnMut(usize, &mut [f64]) -> usize,
    run: impl for<'a> FnOnce(Option<&mut CohortFamily<'a>>, Option<&mut CohortFamily<'a>>) -> R,
) -> R {
    if need_power {
        with_single_cohort_stack_pow::<N, L, LP1, R>(
            lane_count,
            max_drafts,
            prefix_total,
            draft_total,
            alpha,
            output_token_value,
            decode_age_price,
            base_ceilings,
            skipped,
            has_waiting_unforced,
            is_forecast,
            forecast_curve,
            survival_curve,
            run,
        )
    } else {
        with_single_cohort_stack_unit::<N, L, LP1, R>(
            lane_count,
            max_drafts,
            prefix_total,
            draft_total,
            output_token_value,
            decode_age_price,
            base_ceilings,
            skipped,
            has_waiting_unforced,
            is_forecast,
            forecast_curve,
            survival_curve,
            run,
        )
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn with_single_cohort_stack_unit<const N: usize, const L: usize, const LP1: usize, R>(
    lane_count: usize,
    max_drafts: usize,
    prefix_total: usize,
    draft_total: usize,
    output_token_value: f64,
    decode_age_price: f64,
    base_ceilings: &[usize],
    skipped: &[u32],
    has_waiting_unforced: bool,
    is_forecast: bool,
    forecast_curve: impl FnMut(usize, &mut [f64]) -> usize,
    survival_curve: impl FnMut(usize, &mut [f64]) -> usize,
    run: impl for<'a> FnOnce(Option<&mut CohortFamily<'a>>, Option<&mut CohortFamily<'a>>) -> R,
) -> R {
    let mut plain_prefix = [0.0f64; N];
    let mut marginals = [0.0f64; N];
    let mut ranked = [0u32; N];
    let mut ranked_prefix = [0.0f64; N];
    let mut max_cap_power_prefix = [0.0f64; LP1];
    let mut offers = [CohortOffer::ZERO; L];
    let mut scan_verified = [0usize; L];
    if is_forecast {
        let mut family = CohortFamily::init_unit(
            lane_count,
            max_drafts,
            output_token_value,
            decode_age_price,
            base_ceilings,
            skipped,
            has_waiting_unforced,
            &mut plain_prefix[..prefix_total],
            &mut marginals[..draft_total],
            &mut ranked[..draft_total],
            &mut ranked_prefix[..draft_total + 1],
            &mut max_cap_power_prefix[..lane_count + 1],
            &mut offers[..lane_count],
            &mut scan_verified[..lane_count],
            forecast_curve,
        );
        run(Some(&mut family), None)
    } else {
        let mut family = CohortFamily::init_unit(
            lane_count,
            max_drafts,
            output_token_value,
            decode_age_price,
            base_ceilings,
            skipped,
            has_waiting_unforced,
            &mut plain_prefix[..prefix_total],
            &mut marginals[..draft_total],
            &mut ranked[..draft_total],
            &mut ranked_prefix[..draft_total + 1],
            &mut max_cap_power_prefix[..lane_count + 1],
            &mut offers[..lane_count],
            &mut scan_verified[..lane_count],
            survival_curve,
        );
        run(None, Some(&mut family))
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn with_single_cohort_stack_pow<const N: usize, const L: usize, const LP1: usize, R>(
    lane_count: usize,
    max_drafts: usize,
    prefix_total: usize,
    draft_total: usize,
    alpha: f64,
    output_token_value: f64,
    decode_age_price: f64,
    base_ceilings: &[usize],
    skipped: &[u32],
    has_waiting_unforced: bool,
    is_forecast: bool,
    forecast_curve: impl FnMut(usize, &mut [f64]) -> usize,
    survival_curve: impl FnMut(usize, &mut [f64]) -> usize,
    run: impl for<'a> FnOnce(Option<&mut CohortFamily<'a>>, Option<&mut CohortFamily<'a>>) -> R,
) -> R {
    let mut plain_prefix = [0.0f64; N];
    let mut power_prefix = [0.0f64; N];
    let mut marginals = [0.0f64; N];
    let mut ranked = [0u32; N];
    let mut ranked_prefix = [0.0f64; N];
    let mut max_cap_power_prefix = [0.0f64; LP1];
    let mut offers = [CohortOffer::ZERO; L];
    let mut scan_verified = [0usize; L];
    if is_forecast {
        let mut family = CohortFamily::init_pow(
            lane_count,
            max_drafts,
            alpha,
            output_token_value,
            decode_age_price,
            base_ceilings,
            skipped,
            has_waiting_unforced,
            &mut plain_prefix[..prefix_total],
            &mut power_prefix[..prefix_total],
            &mut marginals[..draft_total],
            &mut ranked[..draft_total],
            &mut ranked_prefix[..draft_total + 1],
            &mut max_cap_power_prefix[..lane_count + 1],
            &mut offers[..lane_count],
            &mut scan_verified[..lane_count],
            forecast_curve,
        );
        run(Some(&mut family), None)
    } else {
        let mut family = CohortFamily::init_pow(
            lane_count,
            max_drafts,
            alpha,
            output_token_value,
            decode_age_price,
            base_ceilings,
            skipped,
            has_waiting_unforced,
            &mut plain_prefix[..prefix_total],
            &mut power_prefix[..prefix_total],
            &mut marginals[..draft_total],
            &mut ranked[..draft_total],
            &mut ranked_prefix[..draft_total + 1],
            &mut max_cap_power_prefix[..lane_count + 1],
            &mut offers[..lane_count],
            &mut scan_verified[..lane_count],
            survival_curve,
        );
        run(None, Some(&mut family))
    }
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

/// Highest live width enabled by the paired device result (#603 c37670).
/// This bounds a complete decode wave, not the row count of each split launch.
/// It is the narrow default; the package-gated wide family can raise it to the
/// signed package's eligible batch width, up to [`MAX_WIDE_COHORT_LANES`].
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
/// A group is a partition only: the round's cohort mask is chosen inside the
/// group's plan (`mtp_cohort`), and widths 5-8 never reach the known-bad
/// `speculative8x1` shape (13/64 correct at C8, `david/ember#297`).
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
mod tests;
