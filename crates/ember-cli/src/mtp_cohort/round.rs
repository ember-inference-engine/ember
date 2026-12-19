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
//! [`plan_wide_round`] is the package-gated wide family: one full-wave packed
//! launch of the tightest captured draft-bearing batch, or the actual dense
//! cover. Its body is the independently derived
//! [`super::full_wave_choice::choose`], so the serving route, the planner
//! ledger replay and the proof run the same selector. Serving admits the
//! measured graph family and verifier; other packages keep the narrow cap.
//! The complete search is not used there because a cold catalogue attributes
//! the same zero duration to every shape and its exploration rule would then
//! prefer many small launches over the one wide capture the package provides.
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
//! The serving boundary ([`super::seed`]) prices an unmeasured rung from its
//! nearest measured neighbour off a probe round, so this rule fires exactly
//! where the reference means it to: on the one probe round in
//! [`crate::mtp_serve::ROUND_COST_PROBE_PERIOD`], and for a rung with no
//! measured neighbour. The planners below never decide that themselves; they
//! price the shapes the caller hands them.
//!
//! `alpha` is applied once per lane and depth in [`Scratch`] and ranks only
//! (a) which lanes a packed cohort takes and (b) the packed rows inside `P`. It
//! is never part of `expected_tokens` or `rate`: the powered sum over-priced
//! the c34432 cohort by 14-21 % (`docs/622-mtp-arm-policy.md` §8).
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
//!   when the shared `P` rows make the union better);
//! - mixing two or more packed graphs in one round, or more than one final
//!   partial cohort per shape;
//! - a lane-by-lane dense complement (it takes the lowest packed-priority
//!   lanes, which all emit the same one token);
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
//! sidecars. A price seeded from a measured neighbour is an estimate, not a
//! measurement: it competes on price but does not unlock that complement.
//! Pinned lanes run width one and lanes without a sidecar run dense.
//! A lane at the wait bound is ordered first and never enters the optional
//! dense complement, so a short packed prefix leaves it on the width-one
//! continuation. Zero measurements are unmeasured; probabilities outside
//! `[0, 1]` are clamped.
use std::cell::RefCell;
use std::cmp::Ordering;

use super::mask::{LaneMask, INLINE_WAVE_LANES};
use super::rank_sort::{self, RankSlot};
#[cfg(test)]
use super::MAX_COHORT_SKIP_ROUNDS;

/// The widest wave this planner prices (`LaneMask::CAPACITY`, 512 lanes;
/// Slice 3 of `docs/history/step-law-roof-998.md`). Waves up to
/// [`INLINE_WAVE_LANES`] (64) remain 100% stack-allocated.
pub(crate) const MAX_WAVE_LANES: usize = LaneMask::CAPACITY;

/// The ABI's widest captured verification width (`SpecGraph::from_name`).
pub(crate) const MAX_SHAPE_WIDTH: usize = ember_core::mtp::MAX_RECORD_TOKENS;
pub(crate) const MAX_DEPTHS: usize = MAX_SHAPE_WIDTH - 1;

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
/// is `width_one` (grammar, suppressed retry) only ever lands in a
/// [`GroupKind::WidthOne`] group. A host-stop lane is not `width_one`: its
/// `ceiling` is one, so a packed group gives it only its mandatory row. A lane
/// that is not `speculable` has no sidecar: it only ever lands in a
/// [`GroupKind::Dense`] group.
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
    /// Structurally pinned to a width-one graph
    /// (`ServingLane::width_one_graph`).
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
    /// Drafts the captured program proposes (`D` in `drafts{D}`). The surplus
    /// pricing queries this depth: a `packed-speculative{B}x8-drafts{D}` rung
    /// with `D < 7` never offers past `D`, whatever its width.
    pub drafts: usize,
    /// The captured program allocates its own prefix from confidence, so the
    /// host stages the immutable ceiling instead of a host allocation.
    pub device_prefix: bool,
    /// Fresh median whole-round time. `None` is the reference's unmeasured
    /// exploration candidate; `Some(0)` is normalized to `None` because a
    /// zero-duration round has no divisor. A price copied from a measured
    /// neighbour ([`seeded_from`](Self::seeded_from)) is an estimate, not a
    /// fresh median: it competes on price and never unlocks the optional dense
    /// complement.
    pub measured_us: Option<u64>,
    /// Fresh rounds in this shape's measured window. A rung below
    /// [`crate::mtp_serve::ROUND_COST_MIN_SAMPLES`] has no priced median yet;
    /// the wide planner rotates its exploration over the least-sampled cold
    /// rungs so one lucky wall cannot price the family forever.
    pub samples: usize,
    /// Index of the measured neighbour whose fresh median priced this rung, or
    /// `None` when the price is the shape's own measurement, the rung has no
    /// measured neighbour, or this is a probe round. Indexes the shape slice
    /// the caller passed, so it also names the catalogue entry.
    pub seeded_from: Option<usize>,
}

/// The wave being planned.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WaveInput<'a, 'curve> {
    pub pricing: Option<&'a crate::mtp_serve::crowded::Pricing>,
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
    pub mask: LaneMask,
    /// Staged host length per lane, indexed like [`WaveInput::lanes`]; zero
    /// outside the mask. For a device-prefix packed shape this is the ceiling
    /// (the captured program trims inside `P`); for a host allocation it is
    /// the priced length.
    pub lengths: Vec<usize>,
    /// Applied concentration factor, before capping the draft value at P-B.
    pub surplus: f64,
    /// The planner selected this group's shape as an exploration/probe: the
    /// shape had no fresh measured wall at the frozen decision instant (a
    /// cold rung, or a callee that priced it with `duration = None`). Carried
    /// to the executed [`crate::mtp_serve::RoundPlan`] so the always-on
    /// summary can count probe rounds without re-reading a cost table after
    /// the launch.
    pub probe: bool,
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

struct LaneBufs<'a> {
    priced: &'a mut [usize],
    order: &'a mut [usize],
    value: &'a mut [f64],
    limits: &'a mut [u8],
    prefix: &'a mut [f64],
    plain_upper: &'a mut [f64],
    top_plain_forecast: &'a mut [f64],
    top_plain_survival: &'a mut [f64],
}

struct ScratchBufs<'a> {
    lanes: LaneBufs<'a>,
    forecast_power: &'a mut [f64],
    survival_power: &'a mut [f64],
    forecast_plain: &'a mut [f64],
    survival_plain: &'a mut [f64],
    forecast_ranked: &'a mut [u32],
    survival_ranked: &'a mut [u32],
    forecast_ranked_prefix: &'a mut [f64],
    survival_ranked_prefix: &'a mut [f64],
    rank_scratch: Option<(&'a mut [RankSlot], &'a mut [RankSlot])>,
}

/// Thread-local reusable buffers for `plan_round` waves exceeding stack
/// inline thresholds (`n > INLINE_WAVE_LANES` or `n * depths > 448`),
/// eliminating ~25 per-wave heap allocations across C512/C1024/C2048 mixed
/// cohorts while keeping `n <= 64` strictly on the stack.
#[derive(Default)]
struct WideRoundScratch {
    w1_single: Vec<Option<WidthOnePrice>>,
    w1_wall: Vec<u64>,
    w1_groups: Vec<u16>,
    w1_step: Vec<u16>,
    w1_plateau_right: Vec<usize>,
    w1_boundaries: Vec<(usize, u64)>,
    w1_plateaus: Vec<(usize, usize, u64)>,
    rem_wall0: Vec<u64>,
    rem_wall1: Vec<u64>,
    rem_extra0: Vec<u16>,
    rem_extra1: Vec<u16>,
    rem_groups0: Vec<u16>,
    rem_groups1: Vec<u16>,
    dense_flat: Vec<u64>,
    dense_plateaus: Vec<(usize, usize, u64)>,
    priced: Vec<usize>,
    order: Vec<usize>,
    value: Vec<f64>,
    limits: Vec<u8>,
    prefix: Vec<f64>,
    plain_upper: Vec<f64>,
    top_plain_forecast: Vec<f64>,
    top_plain_survival: Vec<f64>,
    forecast_power: Vec<f64>,
    survival_power: Vec<f64>,
    forecast_plain: Vec<f64>,
    survival_plain: Vec<f64>,
    forecast_ranked: Vec<u32>,
    survival_ranked: Vec<u32>,
    forecast_ranked_prefix: Vec<f64>,
    survival_ranked_prefix: Vec<f64>,
    rank_src: Vec<RankSlot>,
    rank_dst: Vec<RankSlot>,
    shape_order: Vec<(f64, usize)>,
    selected: Vec<usize>,
    assigned: Vec<bool>,
    covered: Vec<u8>,
}

thread_local! {
    static WIDE_ROUND_SCRATCH: RefCell<WideRoundScratch> = RefCell::new(WideRoundScratch::default());
}

fn max_depths(input: &WaveInput<'_, '_>) -> usize {
    input
        .shapes
        .iter()
        .filter(|shape| shape.width <= MAX_SHAPE_WIDTH)
        .map(|shape| shape.width.saturating_sub(1))
        .max()
        .unwrap_or(0)
        .min(MAX_DEPTHS)
}

fn needed_families(input: &WaveInput<'_, '_>) -> (bool, bool) {
    let mut need_forecast = false;
    let mut need_survival = false;
    for shape in input.shapes {
        if valid_packed_shape(shape) {
            if shape.device_prefix {
                need_forecast = true;
            } else {
                need_survival = true;
            }
            if need_forecast && need_survival {
                break;
            }
        }
    }
    (need_forecast, need_survival)
}

#[inline(never)]
fn with_single_family_stack<const N: usize, R>(
    input: &WaveInput<'_, '_>,
    lanes: LaneBufs<'_>,
    depths: usize,
    total: usize,
    device_prefix: bool,
    f: impl FnOnce(&mut Scratch<'_>) -> R,
) -> R {
    let mut power_buf = [0.0f64; N];
    let mut plain_buf = [0.0f64; N];
    let mut ranked_buf = [0u32; N];
    let mut ranked_prefix_buf = [0.0f64; N];
    let bufs = if device_prefix {
        ScratchBufs {
            lanes,
            forecast_power: &mut power_buf[..total],
            survival_power: &mut [],
            forecast_plain: &mut plain_buf[..total],
            survival_plain: &mut [],
            forecast_ranked: &mut ranked_buf[..total],
            survival_ranked: &mut [],
            forecast_ranked_prefix: &mut ranked_prefix_buf[..total],
            survival_ranked_prefix: &mut [],
            rank_scratch: None,
        }
    } else {
        ScratchBufs {
            lanes,
            forecast_power: &mut [],
            survival_power: &mut power_buf[..total],
            forecast_plain: &mut [],
            survival_plain: &mut plain_buf[..total],
            forecast_ranked: &mut [],
            survival_ranked: &mut ranked_buf[..total],
            forecast_ranked_prefix: &mut [],
            survival_ranked_prefix: &mut ranked_prefix_buf[..total],
            rank_scratch: None,
        }
    };
    let mut scratch = Scratch::from_bufs(input, depths, bufs);
    f(&mut scratch)
}

#[inline(never)]
fn with_dual_family_stack<const N: usize, R>(
    input: &WaveInput<'_, '_>,
    lanes: LaneBufs<'_>,
    depths: usize,
    total: usize,
    f: impl FnOnce(&mut Scratch<'_>) -> R,
) -> R {
    let mut forecast_power = [0.0f64; N];
    let mut survival_power = [0.0f64; N];
    let mut forecast_plain = [0.0f64; N];
    let mut survival_plain = [0.0f64; N];
    let mut forecast_ranked = [0u32; N];
    let mut survival_ranked = [0u32; N];
    let mut forecast_ranked_prefix = [0.0f64; N];
    let mut survival_ranked_prefix = [0.0f64; N];
    let mut scratch = Scratch::from_bufs(
        input,
        depths,
        ScratchBufs {
            lanes,
            forecast_power: &mut forecast_power[..total],
            survival_power: &mut survival_power[..total],
            forecast_plain: &mut forecast_plain[..total],
            survival_plain: &mut survival_plain[..total],
            forecast_ranked: &mut forecast_ranked[..total],
            survival_ranked: &mut survival_ranked[..total],
            forecast_ranked_prefix: &mut forecast_ranked_prefix[..total],
            survival_ranked_prefix: &mut survival_ranked_prefix[..total],
            rank_scratch: None,
        },
    );
    f(&mut scratch)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn with_lane_bufs_stack<const L: usize, const LP1: usize, R>(
    input: &WaveInput<'_, '_>,
    lane_count: usize,
    need_forecast: bool,
    need_survival: bool,
    depths: usize,
    f: impl FnOnce(&mut Scratch<'_>) -> R,
) -> R {
    let count_slots = lane_count + 1;
    let mut priced_stack = [0usize; L];
    let mut order_stack = [0usize; L];
    let mut value_stack = [0.0f64; L];
    let mut limits_stack = [0u8; L];
    let mut prefix_stack = [0.0f64; LP1];
    let mut plain_upper_stack = [0.0f64; LP1];
    let mut top_f_stack = [0.0f64; LP1];
    let mut top_s_stack = [0.0f64; LP1];
    let lanes = LaneBufs {
        priced: &mut priced_stack[..lane_count],
        order: &mut order_stack[..lane_count],
        value: &mut value_stack[..lane_count],
        limits: &mut limits_stack[..lane_count],
        prefix: &mut prefix_stack[..count_slots],
        plain_upper: &mut plain_upper_stack[..count_slots],
        top_plain_forecast: &mut top_f_stack[..count_slots],
        top_plain_survival: &mut top_s_stack[..count_slots],
    };
    with_scratch_with_lanes(
        input,
        lane_count,
        lanes,
        need_forecast,
        need_survival,
        depths,
        f,
    )
}

fn with_scratch_prepared<R>(
    input: &WaveInput<'_, '_>,
    need_forecast: bool,
    need_survival: bool,
    depths: usize,
    f: impl FnOnce(&mut Scratch<'_>) -> R,
) -> R {
    let lane_count = input.lanes.len().min(MAX_WAVE_LANES);
    if lane_count <= 16 {
        with_lane_bufs_stack::<16, 17, R>(
            input,
            lane_count,
            need_forecast,
            need_survival,
            depths,
            f,
        )
    } else if lane_count <= 32 {
        with_lane_bufs_stack::<32, 33, R>(
            input,
            lane_count,
            need_forecast,
            need_survival,
            depths,
            f,
        )
    } else if lane_count <= INLINE_WAVE_LANES {
        with_lane_bufs_stack::<INLINE_WAVE_LANES, INLINE_WAVE_COUNTS, R>(
            input,
            lane_count,
            need_forecast,
            need_survival,
            depths,
            f,
        )
    } else {
        let count_slots = lane_count + 1;
        let mut priced_heap = vec![0usize; lane_count];
        let mut order_heap = vec![0usize; lane_count];
        let mut value_heap = vec![0.0f64; lane_count];
        let mut limits_heap = vec![0u8; lane_count];
        let mut prefix_heap = vec![0.0f64; count_slots];
        let mut plain_upper_heap = vec![0.0f64; count_slots];
        let mut top_f_heap = vec![0.0f64; count_slots];
        let mut top_s_heap = vec![0.0f64; count_slots];
        let lanes = LaneBufs {
            priced: &mut priced_heap,
            order: &mut order_heap,
            value: &mut value_heap,
            limits: &mut limits_heap,
            prefix: &mut prefix_heap,
            plain_upper: &mut plain_upper_heap,
            top_plain_forecast: &mut top_f_heap,
            top_plain_survival: &mut top_s_heap,
        };
        with_scratch_with_lanes(
            input,
            lane_count,
            lanes,
            need_forecast,
            need_survival,
            depths,
            f,
        )
    }
}

fn with_scratch<R>(input: &WaveInput<'_, '_>, f: impl FnOnce(&mut Scratch<'_>) -> R) -> R {
    let (need_forecast, need_survival) = needed_families(input);
    let depths = if need_forecast || need_survival {
        max_depths(input)
    } else {
        0
    };
    with_scratch_prepared(input, need_forecast, need_survival, depths, f)
}

#[allow(clippy::too_many_arguments)]
fn with_scratch_with_lanes<R>(
    input: &WaveInput<'_, '_>,
    lane_count: usize,
    lanes: LaneBufs<'_>,
    need_forecast: bool,
    need_survival: bool,
    depths: usize,
    f: impl FnOnce(&mut Scratch<'_>) -> R,
) -> R {
    let total = lane_count * depths;
    if total == 0 {
        let mut scratch = Scratch::from_bufs(
            input,
            depths,
            ScratchBufs {
                lanes,
                forecast_power: &mut [],
                survival_power: &mut [],
                forecast_plain: &mut [],
                survival_plain: &mut [],
                forecast_ranked: &mut [],
                survival_ranked: &mut [],
                forecast_ranked_prefix: &mut [],
                survival_ranked_prefix: &mut [],
                rank_scratch: None,
            },
        );
        return f(&mut scratch);
    }
    if need_forecast != need_survival {
        let dev = need_forecast;
        if total <= 64 {
            with_single_family_stack::<64, R>(input, lanes, depths, total, dev, f)
        } else if total <= 128 {
            with_single_family_stack::<128, R>(input, lanes, depths, total, dev, f)
        } else if total <= 256 {
            with_single_family_stack::<256, R>(input, lanes, depths, total, dev, f)
        } else if total <= 448 {
            with_single_family_stack::<448, R>(input, lanes, depths, total, dev, f)
        } else {
            let mut power_buf = vec![0.0f64; total];
            let mut plain_buf = vec![0.0f64; total];
            let mut ranked_buf = vec![0u32; total];
            let mut ranked_prefix_buf = vec![0.0f64; total];
            let bufs = if dev {
                ScratchBufs {
                    lanes,
                    forecast_power: &mut power_buf,
                    survival_power: &mut [],
                    forecast_plain: &mut plain_buf,
                    survival_plain: &mut [],
                    forecast_ranked: &mut ranked_buf,
                    survival_ranked: &mut [],
                    forecast_ranked_prefix: &mut ranked_prefix_buf,
                    survival_ranked_prefix: &mut [],
                    rank_scratch: None,
                }
            } else {
                ScratchBufs {
                    lanes,
                    forecast_power: &mut [],
                    survival_power: &mut power_buf,
                    forecast_plain: &mut [],
                    survival_plain: &mut plain_buf,
                    forecast_ranked: &mut [],
                    survival_ranked: &mut ranked_buf,
                    forecast_ranked_prefix: &mut [],
                    survival_ranked_prefix: &mut ranked_prefix_buf,
                    rank_scratch: None,
                }
            };
            let mut scratch = Scratch::from_bufs(input, depths, bufs);
            f(&mut scratch)
        }
    } else if total <= 64 {
        with_dual_family_stack::<64, R>(input, lanes, depths, total, f)
    } else if total <= 128 {
        with_dual_family_stack::<128, R>(input, lanes, depths, total, f)
    } else if total <= 256 {
        with_dual_family_stack::<256, R>(input, lanes, depths, total, f)
    } else if total <= 448 {
        with_dual_family_stack::<448, R>(input, lanes, depths, total, f)
    } else {
        let mut forecast_power = vec![0.0f64; total];
        let mut survival_power = vec![0.0f64; total];
        let mut forecast_plain = vec![0.0f64; total];
        let mut survival_plain = vec![0.0f64; total];
        let mut forecast_ranked = vec![0u32; total];
        let mut survival_ranked = vec![0u32; total];
        let mut forecast_ranked_prefix = vec![0.0f64; total];
        let mut survival_ranked_prefix = vec![0.0f64; total];
        let mut scratch = Scratch::from_bufs(
            input,
            depths,
            ScratchBufs {
                lanes,
                forecast_power: &mut forecast_power,
                survival_power: &mut survival_power,
                forecast_plain: &mut forecast_plain,
                survival_plain: &mut survival_plain,
                forecast_ranked: &mut forecast_ranked,
                survival_ranked: &mut survival_ranked,
                forecast_ranked_prefix: &mut forecast_ranked_prefix,
                survival_ranked_prefix: &mut survival_ranked_prefix,
                rank_scratch: None,
            },
        );
        f(&mut scratch)
    }
}

/// Per-wave precomputation. Plain prefix sums and descending top-k plain
/// upper bounds are built upfront (no `powf`); powered values, sorted packed
/// lane order and `(lane, depth)` rankings are computed lazily on demand and
/// cached across shapes sharing `(device_prefix, cap, duration_key)`.
struct Scratch<'a> {
    surplus: f64,
    lane_count: usize,
    depths: usize,
    priced: &'a mut [usize],
    order: &'a mut [usize],
    value: &'a mut [f64],
    limits: &'a mut [u8],
    prefix: &'a mut [f64],
    plain_upper: &'a mut [f64],
    top_plain_forecast: &'a mut [f64],
    top_plain_survival: &'a mut [f64],
    forecast_power: &'a mut [f64],
    survival_power: &'a mut [f64],
    /// Cumulative left-to-right sums of clamped plain probabilities per lane.
    forecast_plain: &'a mut [f64],
    survival_plain: &'a mut [f64],
    /// Lazily sorted `(lane | (depth << 16))` order for each curve family.
    forecast_ranked: &'a mut [u32],
    survival_ranked: &'a mut [u32],
    /// Cumulative sum of the top-`k` packable plain probabilities in ranked
    /// order (populated when `0.05 <= alpha <= 20.0`) for O(1) upper-bound
    /// pruning across counts and shapes.
    forecast_ranked_prefix: &'a mut [f64],
    survival_ranked_prefix: &'a mut [f64],
    rank_scratch: Option<(&'a mut [RankSlot], &'a mut [RankSlot])>,
    forecast_ranked_len: usize,
    survival_ranked_len: usize,
    forecast_ranked_prefix_len: usize,
    survival_ranked_prefix_len: usize,
    forecast_ranked_prefix_valid: bool,
    survival_ranked_prefix_valid: bool,
    max_prob_forecast: f64,
    max_prob_survival: f64,
    forecast_power_ready: bool,
    survival_power_ready: bool,
    forecast_ranked_ready: bool,
    survival_ranked_ready: bool,
    order_key: Option<(bool, usize, u64)>,
    order_len: usize,
    plain_upper_ready: bool,
}

impl<'a> Scratch<'a> {
    fn from_bufs(input: &WaveInput<'_, '_>, depths: usize, bufs: ScratchBufs<'a>) -> Self {
        let lane_count = input.lanes.len().min(MAX_WAVE_LANES);
        let mut scratch = Self {
            surplus: 1.,
            lane_count,
            depths,
            priced: bufs.lanes.priced,
            order: bufs.lanes.order,
            value: bufs.lanes.value,
            limits: bufs.lanes.limits,
            prefix: bufs.lanes.prefix,
            plain_upper: bufs.lanes.plain_upper,
            top_plain_forecast: bufs.lanes.top_plain_forecast,
            top_plain_survival: bufs.lanes.top_plain_survival,
            forecast_power: bufs.forecast_power,
            survival_power: bufs.survival_power,
            forecast_plain: bufs.forecast_plain,
            survival_plain: bufs.survival_plain,
            forecast_ranked: bufs.forecast_ranked,
            survival_ranked: bufs.survival_ranked,
            forecast_ranked_prefix: bufs.forecast_ranked_prefix,
            survival_ranked_prefix: bufs.survival_ranked_prefix,
            rank_scratch: bufs.rank_scratch,
            forecast_ranked_len: 0,
            survival_ranked_len: 0,
            forecast_ranked_prefix_len: 0,
            survival_ranked_prefix_len: 0,
            forecast_ranked_prefix_valid: false,
            survival_ranked_prefix_valid: false,
            max_prob_forecast: 0.0,
            max_prob_survival: 0.0,
            forecast_power_ready: false,
            survival_power_ready: false,
            forecast_ranked_ready: false,
            survival_ranked_ready: false,
            order_key: None,
            order_len: 0,
            plain_upper_ready: false,
        };
        fn fill_plain_and_top(
            lanes: &[WaveLane<'_>],
            depths: usize,
            device_prefix: bool,
            plain_out: &mut [f64],
            top_out: &mut [f64],
            sort_buf: &mut [f64],
        ) -> f64 {
            let mut packable = 0usize;
            let mut max_prob = 0.0_f64;
            for (position, lane) in lanes.iter().enumerate() {
                let src = if device_prefix {
                    lane.forecast
                } else {
                    lane.survival
                };
                let base = position * depths;
                let is_packable = !lane.width_one && lane.speculable;
                let take = lane
                    .ceiling
                    .min(MAX_DEPTHS + 1)
                    .saturating_sub(1)
                    .min(depths);
                let mut sum = 0.0;
                for depth in 0..depths {
                    let prob = clamp_probability(src.get(depth).copied().unwrap_or(0.0));
                    if is_packable && depth < take && prob > max_prob {
                        max_prob = prob;
                    }
                    sum += prob;
                    plain_out[base + depth] = sum;
                }
                if is_packable {
                    sort_buf[packable] = if take == 0 {
                        1.0
                    } else {
                        1.0 + plain_out[base + (take - 1)]
                    };
                    packable += 1;
                }
            }
            sort_buf[..packable].sort_unstable_by(|a, b| b.total_cmp(a));
            top_out[0] = 0.0;
            let mut acc = 0.0;
            for (i, &val) in sort_buf[..packable].iter().enumerate() {
                acc += val;
                top_out[i + 1] = acc;
            }
            max_prob
        }
        let active_lanes = &input.lanes[..lane_count];
        if !scratch.forecast_plain.is_empty() {
            scratch.max_prob_forecast = fill_plain_and_top(
                active_lanes,
                depths,
                true,
                scratch.forecast_plain,
                scratch.top_plain_forecast,
                scratch.value,
            );
        }
        if !scratch.survival_plain.is_empty() {
            scratch.max_prob_survival = fill_plain_and_top(
                active_lanes,
                depths,
                false,
                scratch.survival_plain,
                scratch.top_plain_survival,
                scratch.value,
            );
        }
        scratch
    }

    #[inline]
    fn top_plain(&self, device_prefix: bool) -> &[f64] {
        if device_prefix {
            self.top_plain_forecast
        } else {
            self.top_plain_survival
        }
    }

    #[inline]
    fn max_prob(&self, device_prefix: bool) -> f64 {
        if device_prefix {
            self.max_prob_forecast
        } else {
            self.max_prob_survival
        }
    }

    /// Exact sum of the top `extra_rows` packable draft probabilities for this
    /// family when the ranked prefix table is populated (`0.05 <= alpha <= 20.0`).
    #[inline]
    fn ranked_extra_upper(&self, device_prefix: bool, extra_rows: usize) -> Option<f64> {
        let (valid, prefix, len) = if device_prefix {
            (
                self.forecast_ranked_prefix_valid,
                &*self.forecast_ranked_prefix,
                self.forecast_ranked_prefix_len,
            )
        } else {
            (
                self.survival_ranked_prefix_valid,
                &*self.survival_ranked_prefix,
                self.survival_ranked_prefix_len,
            )
        };
        if !valid {
            return None;
        }
        if extra_rows == 0 || len == 0 {
            Some(0.0)
        } else {
            Some(prefix[extra_rows.min(len) - 1])
        }
    }

    fn ensure_power(&mut self, input: &WaveInput<'_, '_>, device_prefix: bool) {
        if if device_prefix {
            self.forecast_power_ready
        } else {
            self.survival_power_ready
        } {
            return;
        }
        let depths = self.depths;
        let alpha = input.alpha;
        let active_lanes = &input.lanes[..self.lane_count];
        let power_out = if device_prefix {
            &mut *self.forecast_power
        } else {
            &mut *self.survival_power
        };
        if alpha == 1.0 {
            for (position, lane) in active_lanes.iter().enumerate() {
                let take = lane.ceiling.saturating_sub(1).min(depths);
                if take == 0 {
                    continue;
                }
                let src = if device_prefix {
                    lane.forecast
                } else {
                    lane.survival
                };
                let base = position * depths;
                for depth in 0..take {
                    power_out[base + depth] =
                        clamp_probability(src.get(depth).copied().unwrap_or(0.0));
                }
            }
        } else if alpha == 0.0 {
            for (position, lane) in active_lanes.iter().enumerate() {
                let take = lane.ceiling.saturating_sub(1).min(depths);
                if take == 0 {
                    continue;
                }
                let src = if device_prefix {
                    lane.forecast
                } else {
                    lane.survival
                };
                let base = position * depths;
                for depth in 0..take {
                    let prob = clamp_probability(src.get(depth).copied().unwrap_or(0.0));
                    power_out[base + depth] = if prob <= 0.0 { 0.0 } else { 1.0 };
                }
            }
        } else {
            let mut pow_cache = [(u64::MAX, 0.0_f64); 32];
            for (position, lane) in active_lanes.iter().enumerate() {
                let take = lane.ceiling.saturating_sub(1).min(depths);
                if take == 0 {
                    continue;
                }
                let src = if device_prefix {
                    lane.forecast
                } else {
                    lane.survival
                };
                let base = position * depths;
                for depth in 0..take {
                    let prob = clamp_probability(src.get(depth).copied().unwrap_or(0.0));
                    power_out[base + depth] = if prob <= 0.0 {
                        0.0
                    } else if prob >= 1.0 {
                        1.0
                    } else {
                        let bits = prob.to_bits();
                        let slot = (bits.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 59) as usize;
                        if pow_cache[slot].0 == bits {
                            pow_cache[slot].1
                        } else {
                            let computed = prob.powf(alpha);
                            pow_cache[slot] = (bits, computed);
                            computed
                        }
                    };
                }
            }
        }
        if device_prefix {
            self.forecast_power_ready = true;
        } else {
            self.survival_power_ready = true;
        }
    }

    fn ensure_ranked(&mut self, input: &WaveInput<'_, '_>, device_prefix: bool) {
        if if device_prefix {
            self.forecast_ranked_ready
        } else {
            self.survival_ranked_ready
        } {
            return;
        }
        let depths = self.depths;
        let alpha = input.alpha;
        let active_lanes = &input.lanes[..self.lane_count];
        let mut count = 0usize;
        for lane in active_lanes {
            count += lane.ceiling.saturating_sub(1).min(depths);
        }
        let power_ready = if device_prefix {
            self.forecast_power_ready
        } else {
            self.survival_power_ready
        };
        let power_buf: &[f64] = if device_prefix {
            self.forecast_power
        } else {
            self.survival_power
        };
        let dest = if device_prefix {
            &mut self.forecast_ranked[..count]
        } else {
            &mut self.survival_ranked[..count]
        };
        if count > 0 {
            if alpha == 0.0 {
                // O(N) depth-major two-ended partition: positives first in
                // ascending `tie`, zeros second in ascending `tie`.
                let mut head = 0usize;
                let mut tail = count;
                for depth in 0..depths {
                    let depth_hi = (depth as u32) << 16;
                    for (lane_idx, lane) in active_lanes.iter().enumerate() {
                        if depth >= lane.ceiling.saturating_sub(1).min(depths) {
                            continue;
                        }
                        let src = if device_prefix {
                            lane.forecast
                        } else {
                            lane.survival
                        };
                        let prob = clamp_probability(src.get(depth).copied().unwrap_or(0.0));
                        let tie = depth_hi | (lane_idx as u32);
                        if prob > 0.0 {
                            dest[head] = tie;
                            head += 1;
                        } else {
                            tail -= 1;
                            dest[tail] = tie;
                        }
                    }
                }
                dest[tail..count].reverse();
            } else {
                // Depth-major fill guarantees strictly ascending `tie` so the
                // 64-bucket monotone scatter sorts in O(N). When `power_buf`
                // has not been materialized yet, sort raw probabilities and
                // refine only near-ties under `powf`.
                let need_refine = alpha != 1.0 && !power_ready;
                let fill_and_sort =
                    |src_slots: &mut [RankSlot], dst_slots: &mut [RankSlot], out: &mut [u32]| {
                        let mut cursor = 0usize;
                        for depth in 0..depths {
                            let depth_hi = (depth as u32) << 16;
                            for (lane_idx, lane) in active_lanes.iter().enumerate() {
                                if depth >= lane.ceiling.saturating_sub(1).min(depths) {
                                    continue;
                                }
                                let score = if power_ready {
                                    power_buf[lane_idx * depths + depth]
                                } else {
                                    let curve = if device_prefix {
                                        lane.forecast
                                    } else {
                                        lane.survival
                                    };
                                    clamp_probability(curve.get(depth).copied().unwrap_or(0.0))
                                };
                                src_slots[cursor] = RankSlot {
                                    bits: score.to_bits(),
                                    tie: depth_hi | (lane_idx as u32),
                                };
                                cursor += 1;
                            }
                        }
                        rank_sort::bucket_sort_unit_into(
                            &src_slots[..cursor],
                            &mut dst_slots[..cursor],
                        );
                        if need_refine {
                            rank_sort::refine_powered_ties(&mut dst_slots[..cursor], alpha);
                        }
                        for (slot_out, slot) in out[..cursor].iter_mut().zip(&dst_slots[..cursor]) {
                            *slot_out = slot.tie;
                        }
                    };
                if count <= 64 {
                    let mut src_slots = [RankSlot::ZERO; 64];
                    let mut dst_slots = [RankSlot::ZERO; 64];
                    fill_and_sort(&mut src_slots, &mut dst_slots, dest);
                } else if count <= 128 {
                    let mut src_slots = [RankSlot::ZERO; 128];
                    let mut dst_slots = [RankSlot::ZERO; 128];
                    fill_and_sort(&mut src_slots, &mut dst_slots, dest);
                } else if count <= 256 {
                    let mut src_slots = [RankSlot::ZERO; 256];
                    let mut dst_slots = [RankSlot::ZERO; 256];
                    fill_and_sort(&mut src_slots, &mut dst_slots, dest);
                } else if count <= 448 {
                    let mut src_slots = [RankSlot::ZERO; 448];
                    let mut dst_slots = [RankSlot::ZERO; 448];
                    fill_and_sort(&mut src_slots, &mut dst_slots, dest);
                } else if let Some((src_slots, dst_slots)) = self.rank_scratch.as_mut() {
                    debug_assert!(src_slots.len() >= count && dst_slots.len() >= count);
                    fill_and_sort(&mut src_slots[..count], &mut dst_slots[..count], dest);
                } else {
                    let mut src_slots = vec![RankSlot::ZERO; count];
                    let mut dst_slots = vec![RankSlot::ZERO; count];
                    fill_and_sort(&mut src_slots, &mut dst_slots, dest);
                }
            }
        }
        let prefix_valid = (0.05..=20.0).contains(&alpha);
        let mut prefix_len = 0usize;
        if prefix_valid {
            let prefix_out = if device_prefix {
                &mut *self.forecast_ranked_prefix
            } else {
                &mut *self.survival_ranked_prefix
            };
            if prefix_out.len() >= count {
                let mut acc = 0.0;
                for &packed in &dest[..count] {
                    let lane_idx = (packed & 0xFFFF) as usize;
                    let lane = &active_lanes[lane_idx];
                    if lane.width_one || !lane.speculable {
                        continue;
                    }
                    let depth = (packed >> 16) as usize;
                    let src = if device_prefix {
                        lane.forecast
                    } else {
                        lane.survival
                    };
                    acc += clamp_probability(src.get(depth).copied().unwrap_or(0.0));
                    prefix_out[prefix_len] = acc;
                    prefix_len += 1;
                }
            }
        }
        if device_prefix {
            self.forecast_ranked_len = count;
            self.forecast_ranked_ready = true;
            self.forecast_ranked_prefix_len = prefix_len;
            self.forecast_ranked_prefix_valid =
                prefix_valid && self.forecast_ranked_prefix.len() >= count;
        } else {
            self.survival_ranked_len = count;
            self.survival_ranked_ready = true;
            self.survival_ranked_prefix_len = prefix_len;
            self.survival_ranked_prefix_valid =
                prefix_valid && self.survival_ranked_prefix.len() >= count;
        }
    }

    fn curve_slice(buf: &[f64], lane: usize, depths: usize) -> &[f64] {
        let base = lane * depths;
        &buf[base..base + depths]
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

/// `1 + sum(clamped curve[..length - 1])`; the plain token count the plan
/// reports. `length` is bounded by [`MAX_DEPTHS`] + 1 for a valid shape, and a
/// missing depth prices zero.
fn plain_tokens(scratch: &Scratch<'_>, lane: usize, device_prefix: bool, length: usize) -> f64 {
    if length == 0 {
        return 0.0;
    }
    let take = (length - 1).min(scratch.depths);
    if take == 0 {
        return 1.0;
    }
    let buf: &[f64] = if device_prefix {
        scratch.forecast_plain
    } else {
        scratch.survival_plain
    };
    1.0 + buf[lane * scratch.depths + (take - 1)]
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

/// Exact small-cohort top-`remaining` slot selection on stack `[RankSlot; CAP]`,
/// avoiding wave-wide `ranked` scans (`O(n * depths)`) when `selected.len()` is
/// a small fraction of a wide (`C128..C512`) wave.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fill_local_ranked<const CAP: usize>(
    shape: &WaveShape,
    input: &WaveInput<'_, '_>,
    selected: &[usize],
    remaining: usize,
    depths: usize,
    power_buf: &[f64],
    limits: &[u8],
    priced: &mut [usize],
) {
    let lanes = input.lanes;
    let alpha = input.alpha;
    let mut slots = [RankSlot::ZERO; CAP];
    let mut count = 0usize;
    if alpha == 1.0 {
        for &lane in selected {
            let limit = usize::from(limits[lane]);
            let src = if shape.device_prefix {
                lanes[lane].forecast
            } else {
                lanes[lane].survival
            };
            for depth in 0..limit {
                let prob = clamp_probability(src.get(depth).copied().unwrap_or(0.0));
                slots[count] = RankSlot {
                    bits: prob.to_bits(),
                    tie: ((depth as u32) << 16) | (lane as u32),
                };
                count += 1;
            }
        }
    } else if alpha == 0.0 {
        for &lane in selected {
            let limit = usize::from(limits[lane]);
            let src = if shape.device_prefix {
                lanes[lane].forecast
            } else {
                lanes[lane].survival
            };
            for depth in 0..limit {
                let prob = clamp_probability(src.get(depth).copied().unwrap_or(0.0));
                slots[count] = RankSlot {
                    bits: u64::from(prob > 0.0),
                    tie: ((depth as u32) << 16) | (lane as u32),
                };
                count += 1;
            }
        }
    } else {
        for &lane in selected {
            let limit = usize::from(limits[lane]);
            let base = lane * depths;
            for depth in 0..limit {
                slots[count] = RankSlot {
                    bits: power_buf[base + depth].to_bits(),
                    tie: ((depth as u32) << 16) | (lane as u32),
                };
                count += 1;
            }
        }
    }
    let take = remaining.min(count);
    if take > 0 && take < count {
        slots[..count].select_nth_unstable_by(take, |a, b| {
            b.bits.cmp(&a.bits).then_with(|| a.tie.cmp(&b.tie))
        });
    }
    for slot in &slots[..take] {
        priced[(slot.tie & 0xFFFF) as usize] += 1;
    }
}

struct GroupInit {
    full_rows: usize,
    low_mask: u64,
    wide_mask: LaneMask,
    all_full_depth: bool,
}

fn init_group_selected(
    shape: &WaveShape,
    input: &WaveInput<'_, '_>,
    selected: &[usize],
    depths: usize,
    lane_count: usize,
    priced: &mut [usize],
    limits: &mut [u8],
) -> Option<GroupInit> {
    let lanes = input.lanes;
    if selected.is_empty()
        || selected.len() > shape.batch
        || selected.len() > shape.packed
        || shape.width == 0
        || shape.width > MAX_SHAPE_WIDTH
    {
        return None;
    }
    let mut full_rows = 0usize;
    let small_wave = lane_count <= INLINE_WAVE_LANES;
    let mut low_mask = 0u64;
    let mut wide_mask = LaneMask::EMPTY;
    let mut all_full_depth = true;
    for &lane in selected {
        let ceiling = effective_ceiling(&lanes[lane], shape);
        if ceiling == 0 {
            return None;
        }
        priced[lane] = ceiling;
        let limit = ceiling.saturating_sub(1).min(depths);
        limits[lane] = limit as u8;
        all_full_depth &= limit >= depths;
        if small_wave {
            low_mask |= 1u64 << lane;
        } else {
            wide_mask.set(lane);
        }
        full_rows = full_rows.checked_add(ceiling)?;
    }
    Some(GroupInit {
        full_rows,
        low_mask,
        wide_mask,
        all_full_depth,
    })
}

#[allow(clippy::too_many_arguments)]
fn allocate_ranked_rows(
    selected: &[usize],
    packed: usize,
    lane_count: usize,
    init: &GroupInit,
    ranked: &[u32],
    limits: &[u8],
    priced: &mut [usize],
) {
    for &lane in selected {
        priced[lane] = 1;
    }
    let mut remaining = packed - selected.len();
    let small_wave = lane_count <= INLINE_WAVE_LANES;
    let selected_count = if small_wave {
        init.low_mask.count_ones() as usize
    } else {
        init.wide_mask.count_ones() as usize
    };
    if init.all_full_depth && selected_count == lane_count {
        let take = remaining.min(ranked.len());
        for &entry in &ranked[..take] {
            priced[(entry & 0xFFFF) as usize] += 1;
        }
    } else if init.all_full_depth {
        if small_wave {
            for &entry in ranked {
                if remaining == 0 {
                    break;
                }
                let lane = (entry & 0xFFFF) as usize;
                // Branchless update eliminates ~50% data-dependent branch
                // mispredictions across partial cohorts of `ranked`.
                let hit = ((init.low_mask >> lane) & 1) as usize;
                priced[lane] += hit;
                remaining -= hit;
            }
        } else {
            for &entry in ranked {
                if remaining == 0 {
                    break;
                }
                let lane = (entry & 0xFFFF) as usize;
                let hit = usize::from(init.wide_mask.contains(lane));
                priced[lane] += hit;
                remaining -= hit;
            }
        }
    } else if small_wave {
        for &entry in ranked {
            if remaining == 0 {
                break;
            }
            let lane = (entry & 0xFFFF) as usize;
            let hit = usize::from(
                ((init.low_mask >> lane) & 1) != 0 && ((entry >> 16) as u8) < limits[lane],
            );
            priced[lane] += hit;
            remaining -= hit;
        }
    } else {
        for &entry in ranked {
            if remaining == 0 {
                break;
            }
            let lane = (entry & 0xFFFF) as usize;
            let hit =
                usize::from(init.wide_mask.contains(lane) && ((entry >> 16) as u8) < limits[lane]);
            priced[lane] += hit;
            remaining -= hit;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn allocate_local_rows(
    shape: &WaveShape,
    input: &WaveInput<'_, '_>,
    selected: &[usize],
    depths: usize,
    power_buf: &[f64],
    limits: &[u8],
    priced: &mut [usize],
) {
    for &lane in selected {
        priced[lane] = 1;
    }
    let remaining = shape.packed - selected.len();
    let local_cap = selected.len().saturating_mul(depths);
    if local_cap <= 64 {
        fill_local_ranked::<64>(
            shape, input, selected, remaining, depths, power_buf, limits, priced,
        );
    } else if local_cap <= 128 {
        fill_local_ranked::<128>(
            shape, input, selected, remaining, depths, power_buf, limits, priced,
        );
    } else if local_cap <= 256 {
        fill_local_ranked::<256>(
            shape, input, selected, remaining, depths, power_buf, limits, priced,
        );
    } else {
        fill_local_ranked::<448>(
            shape, input, selected, remaining, depths, power_buf, limits, priced,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_group_tokens(
    shape: &WaveShape,
    input: &WaveInput<'_, '_>,
    selected: &[usize],
    depths: usize,
    full_rows: usize,
    plain_buf: &[f64],
    priced: &[usize],
    surplus_out: &mut f64,
) -> f64 {
    let mut total = 0.0;
    for &lane in selected {
        let length = priced[lane];
        total += if length == 0 {
            0.0
        } else {
            let take = (length - 1).min(depths);
            if take == 0 {
                1.0
            } else {
                1.0 + plain_buf[lane * depths + (take - 1)]
            }
        };
    }
    *surplus_out = 1.;
    if shape.device_prefix && full_rows > shape.packed {
        if let Some(pricing) = input.pricing {
            let n = selected.len();
            let budget = shape.packed - n;
            *surplus_out = pricing.factor(shape.drafts, n, budget, input.alpha);
            total = n as f64 + ((total - n as f64) * *surplus_out).min(budget as f64);
        }
    }
    total
}

/// Price one packed group and leave `scratch.priced[lane]` holding the rows
/// that lane verifies.
fn fill_group(
    shape: &WaveShape,
    input: &WaveInput<'_, '_>,
    selected: &[usize],
    scratch: &mut Scratch<'_>,
) -> Option<f64> {
    let depths = scratch.depths;
    let lane_count = scratch.lane_count;
    let init = init_group_selected(
        shape,
        input,
        selected,
        depths,
        lane_count,
        scratch.priced,
        scratch.limits,
    )?;
    if init.full_rows > shape.packed {
        let local_cap = selected.len().saturating_mul(depths);
        let power_ready = if shape.device_prefix {
            scratch.forecast_power_ready
        } else {
            scratch.survival_power_ready
        };
        let use_local = depths > 0
            && local_cap <= 448
            && lane_count > selected.len().saturating_mul(2)
            && (input.alpha == 1.0 || input.alpha == 0.0 || power_ready);
        if use_local {
            let power_buf: &[f64] = if shape.device_prefix {
                scratch.forecast_power
            } else {
                scratch.survival_power
            };
            allocate_local_rows(
                shape,
                input,
                selected,
                depths,
                power_buf,
                scratch.limits,
                scratch.priced,
            );
        } else {
            scratch.ensure_ranked(input, shape.device_prefix);
            let ranked = if shape.device_prefix {
                &scratch.forecast_ranked[..scratch.forecast_ranked_len]
            } else {
                &scratch.survival_ranked[..scratch.survival_ranked_len]
            };
            allocate_ranked_rows(
                selected,
                shape.packed,
                lane_count,
                &init,
                ranked,
                scratch.limits,
                scratch.priced,
            );
        }
    }
    let plain_buf: &[f64] = if shape.device_prefix {
        scratch.forecast_plain
    } else {
        scratch.survival_plain
    };
    Some(finish_group_tokens(
        shape,
        input,
        selected,
        depths,
        init.full_rows,
        plain_buf,
        scratch.priced,
        &mut scratch.surplus,
    ))
}

/// Zero-copy equivalent of [`fill_group`] reading `selected` directly from
/// `&scratch.order[range]`, avoiding per-count `copy_from_slice` copies inside
/// [`consider_packed_shape`] and [`build_groups_into`].
fn fill_group_order_range(
    shape: &WaveShape,
    input: &WaveInput<'_, '_>,
    range: std::ops::Range<usize>,
    scratch: &mut Scratch<'_>,
) -> Option<f64> {
    let depths = scratch.depths;
    let lane_count = scratch.lane_count;
    let init = init_group_selected(
        shape,
        input,
        &scratch.order[range.clone()],
        depths,
        lane_count,
        scratch.priced,
        scratch.limits,
    )?;
    if init.full_rows > shape.packed {
        let selected_len = range.len();
        let local_cap = selected_len.saturating_mul(depths);
        let power_ready = if shape.device_prefix {
            scratch.forecast_power_ready
        } else {
            scratch.survival_power_ready
        };
        let use_local = depths > 0
            && local_cap <= 448
            && lane_count > selected_len.saturating_mul(2)
            && (input.alpha == 1.0 || input.alpha == 0.0 || power_ready);
        if use_local {
            let power_buf: &[f64] = if shape.device_prefix {
                scratch.forecast_power
            } else {
                scratch.survival_power
            };
            allocate_local_rows(
                shape,
                input,
                &scratch.order[range.clone()],
                depths,
                power_buf,
                scratch.limits,
                scratch.priced,
            );
        } else {
            scratch.ensure_ranked(input, shape.device_prefix);
            let ranked = if shape.device_prefix {
                &scratch.forecast_ranked[..scratch.forecast_ranked_len]
            } else {
                &scratch.survival_ranked[..scratch.survival_ranked_len]
            };
            allocate_ranked_rows(
                &scratch.order[range.clone()],
                shape.packed,
                lane_count,
                &init,
                ranked,
                scratch.limits,
                scratch.priced,
            );
        }
    }
    let plain_buf: &[f64] = if shape.device_prefix {
        scratch.forecast_plain
    } else {
        scratch.survival_plain
    };
    Some(finish_group_tokens(
        shape,
        input,
        &scratch.order[range],
        depths,
        init.full_rows,
        plain_buf,
        scratch.priced,
        &mut scratch.surplus,
    ))
}

/// Sort the packable lanes for `shape` into `scratch.order`; return how many
/// there are. Forced lanes first, then the shape's own expected yield, then
/// admission order. Results are cached in `scratch` by
/// `(device_prefix, cap, duration_key)` so shapes sharing an effective lane
/// ceiling and wait term do not re-sum or re-sort.
fn ensure_packed_order(
    shape: &WaveShape,
    input: &WaveInput<'_, '_>,
    has_waiting_unforced: bool,
    scratch: &mut Scratch<'_>,
) -> usize {
    let cap = shape.width.min(shape.packed.max(1)).min(MAX_DEPTHS + 1);
    let duration_key = if has_waiting_unforced {
        measured(shape).unwrap_or(0)
    } else {
        0
    };
    let key = (shape.device_prefix, cap, duration_key);
    if scratch.order_key == Some(key) {
        return scratch.order_len;
    }
    let alpha_one = input.alpha == 1.0;
    if !alpha_one {
        scratch.ensure_power(input, shape.device_prefix);
    }
    let Scratch {
        depths,
        order,
        value,
        forecast_power,
        survival_power,
        forecast_plain,
        survival_plain,
        ..
    } = scratch;
    let depths = *depths;
    let power_buf: &[f64] = if shape.device_prefix {
        forecast_power
    } else {
        survival_power
    };
    let plain_buf: &[f64] = if shape.device_prefix {
        forecast_plain
    } else {
        survival_plain
    };
    let duration_ms = measured(shape).map_or(0.0, |micros| micros as f64 / 1e3);
    let age_unit = input.decode_age_price * duration_ms;
    let mut count = 0usize;
    for (position, lane) in input.lanes.iter().enumerate() {
        if lane.width_one || !lane.speculable {
            continue;
        }
        value[position] = if lane.skipped >= input.force_after {
            f64::INFINITY
        } else {
            let ceiling = lane.ceiling.min(cap);
            let take = ceiling.saturating_sub(1);
            let tokens = if take == 0 {
                1.0
            } else if alpha_one {
                // For `alpha == 1.0`, `plain_buf` already holds the exact
                // left-to-right cumulative sums of clamped probabilities.
                1.0 + plain_buf[position * depths + (take - 1)]
            } else {
                let curve = Scratch::curve_slice(power_buf, position, depths);
                1.0 + curve[..take].iter().sum::<f64>()
            };
            input.output_token_value * tokens + age_unit * f64::from(lane.skipped)
        };
        order[count] = position;
        count += 1;
    }
    order[..count].sort_unstable_by(|&left, &right| {
        value[right]
            .total_cmp(&value[left])
            .then_with(|| left.cmp(&right))
    });
    scratch.order_key = Some(key);
    scratch.order_len = count;
    scratch.plain_upper_ready = false;
    count
}

#[cfg(test)]
fn packed_order(shape: &WaveShape, input: &WaveInput<'_, '_>, scratch: &mut Scratch<'_>) -> usize {
    scratch.order_key = None;
    ensure_packed_order(shape, input, true, scratch)
}

fn ensure_plain_upper(shape: &WaveShape, input: &WaveInput<'_, '_>, scratch: &mut Scratch<'_>) {
    if scratch.plain_upper_ready {
        return;
    }
    let spec_wide = scratch.order_len;
    scratch.plain_upper[0] = 0.0;
    let mut acc = 0.0;
    for i in 0..spec_wide {
        let lane = scratch.order[i];
        let ceiling = effective_ceiling(&input.lanes[lane], shape);
        acc += plain_tokens(scratch, lane, shape.device_prefix, ceiling);
        scratch.plain_upper[i + 1] = acc;
    }
    scratch.plain_upper_ready = true;
}

#[derive(Clone, Copy)]
struct WidthOnePrice {
    micros: std::num::NonZeroU64,
    shape: u32,
}

/// The cheapest measured width-one decomposition for every lane count.
///
/// `single[k]` is the cheapest measured width-one graph that can carry a chunk
/// of `k` lanes in one launch. The dynamic program then finds the cheapest
/// partition of a count into chunks. Greedily taking full largest-batch chunks
/// is not optimal: with a 5-row graph at 6 ms and an 8-row graph at 10 ms, nine
/// lanes cost 16 ms greedily (8 + 1) but 12 ms as 5 + 4.
const INLINE_WAVE_COUNTS: usize = INLINE_WAVE_LANES + 1;

struct WidthOneView<'a> {
    max_single: usize,
    single: &'a [Option<WidthOnePrice>],
    /// `wall_raw[0] == 0` is valid (`Some(0)`); for `k >= 1`, `0` means `None`
    /// because every measured width-one graph has `micros > 0`.
    wall_raw: &'a [u64],
    groups: &'a [u16],
    /// The first chunk size the cheapest decomposition of this count takes.
    step: &'a [u16],
    /// Rightmost index `r' >= r` in `0..=n` sharing `wall_raw[r'] == wall_raw[r]`.
    plateau_right: &'a [usize],
}

impl<'a> WidthOneView<'a> {
    #[inline]
    fn wall(&self, count: usize) -> Option<u64> {
        if count == 0 {
            Some(0)
        } else {
            let w = self.wall_raw[count];
            (w > 0).then_some(w)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fill(
        input: &WaveInput<'_, '_>,
        n: usize,
        single: &'a mut [Option<WidthOnePrice>],
        wall_raw: &'a mut [u64],
        groups: &'a mut [u16],
        step: &'a mut [u16],
        plateau_right: &'a mut [usize],
        boundaries_buf: &mut [(usize, u64)],
    ) -> Self {
        let slots = n + 1;
        debug_assert!(
            single.len() >= slots
                && wall_raw.len() >= slots
                && groups.len() >= slots
                && step.len() >= slots
                && plateau_right.len() >= slots
        );
        let single = &mut single[..slots];
        let wall_raw = &mut wall_raw[..slots];
        let groups = &mut groups[..slots];
        let step = &mut step[..slots];
        let plateau_right = &mut plateau_right[..slots];
        single.fill(None);
        wall_raw.fill(0);
        groups.fill(0);
        step.fill(0);

        let mut max_single = 0usize;
        // Record the best shape at each `limit`, then sweep downward once in O(N)
        // since every shape covering `c + 1` also covers `c`.
        for (index, shape) in input.shapes.iter().enumerate() {
            if shape.width != 1 || shape.batch == 0 {
                continue;
            }
            let Some(micros) = measured(shape).and_then(std::num::NonZeroU64::new) else {
                continue;
            };
            let limit = shape.batch.min(shape.packed).min(n).min(MAX_WAVE_LANES);
            if limit == 0 {
                continue;
            }
            max_single = max_single.max(limit);
            let candidate = WidthOnePrice {
                micros,
                shape: index as u32,
            };
            let cand_rank = (micros.get(), shape.batch, index);
            if single[limit].is_none_or(|current| cand_rank < width_one_rank(input, current)) {
                single[limit] = Some(candidate);
            }
        }
        if max_single > 1 {
            for c in (1..max_single).rev() {
                if let Some(next) = single[c + 1] {
                    let replace = single[c]
                        .is_none_or(|cur| width_one_rank(input, next) < width_one_rank(input, cur));
                    if replace {
                        single[c] = Some(next);
                    }
                }
            }
        }
        if max_single > 0 {
            // `single[c]` is non-decreasing in `c` because every shape covering
            // `c + 1` also covers `c`. Within any flat plateau where
            // `single[c].micros == single[c + 1].micros`, taking `c + 1` (when
            // `c + 1 <= count`) leaves a smaller remainder (never higher wall
            // or group count) and strictly beats `c` on the larger-step tie
            // breaker. Thus each `count` only needs to test the plateau right
            // endpoints plus `chunk == count`.
            let mut boundaries_len = 0usize;
            for c in 1..=max_single {
                let Some(p) = single[c] else {
                    continue;
                };
                let m = p.micros.get();
                let is_boundary =
                    c == max_single || single[c + 1].is_none_or(|next| next.micros.get() != m);
                if is_boundary {
                    boundaries_buf[boundaries_len] = (c, m);
                    boundaries_len += 1;
                }
            }
            let boundaries = &boundaries_buf[..boundaries_len];

            for count in 1..=n {
                let mut best_wall = 0u64;
                let mut best_groups = 0u16;
                let mut best_step = 0u16;
                if count <= max_single {
                    if let Some(p) = single[count] {
                        best_wall = p.micros.get();
                        best_groups = 1;
                        best_step = count as u16;
                    }
                }
                for &(chunk, price_micros) in boundaries {
                    if chunk >= count {
                        break;
                    }
                    let rem = count - chunk;
                    let prev_wall = wall_raw[rem];
                    if prev_wall == 0 {
                        continue;
                    }
                    let cand_wall = prev_wall.saturating_add(price_micros);
                    let cand_groups = groups[rem] + 1;
                    let cand_step = chunk as u16;
                    if best_step == 0
                        || cand_wall < best_wall
                        || (cand_wall == best_wall
                            && (cand_groups < best_groups
                                || (cand_groups == best_groups && cand_step > best_step)))
                    {
                        best_wall = cand_wall;
                        best_groups = cand_groups;
                        best_step = cand_step;
                    }
                }
                if best_step > 0 {
                    wall_raw[count] = best_wall;
                    groups[count] = best_groups;
                    step[count] = best_step;
                }
            }
            plateau_right[n] = n;
            for r in (0..n).rev() {
                debug_assert!(
                    wall_raw[r] <= wall_raw[r + 1],
                    "WidthOne wall_raw must be monotonically non-decreasing when max_single > 0"
                );
                plateau_right[r] = if wall_raw[r] == wall_raw[r + 1] {
                    plateau_right[r + 1]
                } else {
                    r
                };
            }
        }
        Self {
            max_single,
            single,
            wall_raw,
            groups,
            step,
            plateau_right,
        }
    }
}

/// Deterministic choice among width-one graphs that all fit a chunk: cheapest
/// measured wall, then the tightest captured batch, then catalogue order.
#[inline]
fn width_one_rank(input: &WaveInput<'_, '_>, price: WidthOnePrice) -> (u64, usize, usize) {
    let shape = price.shape as usize;
    (price.micros.get(), input.shapes[shape].batch, shape)
}

/// Cheap residual table: for every unpacked packable lane count `u`, the
/// cheapest legal mix of a dense complement and a width-one continuation,
/// together with the dense extras it takes beyond the physically required
/// no-sidecar lanes. `pinned` lanes are always part of the width-one
/// continuation, so they are priced here even though they can never join a
/// packed cohort. Variant 1 covers only the mandatory dense lanes; variant 0
/// allows an optional demotion of unpacked speculable lanes.
struct RemainderView<'a> {
    /// `0` means `None`, except at `unpacked == 0` when `zero_is_valid` is true
    /// (`dense_only == 0 && pinned == 0`), where `0` represents `Some(0)`.
    wall_raw: [&'a [u64]; 2],
    extra: [&'a [u16]; 2],
    groups: [&'a [u16]; 2],
    zero_is_valid: bool,
    /// Whether any packed prefix (`unpacked in 0..spec_wide`) has a valid
    /// residual for variant `v`.
    has_any: [bool; 2],
    /// Maximum `(rem_lanes * 1e6) / rem_wall` across all positive-wall
    /// residuals reachable by a packed prefix (`unpacked in 0..spec_wide`).
    max_rem_rate_strict: [f64; 2],
}

impl<'a> RemainderView<'a> {
    #[inline]
    fn wall(&self, variant: usize, unpacked: usize) -> Option<u64> {
        if unpacked == 0 && self.zero_is_valid {
            Some(0)
        } else {
            let w = self.wall_raw[variant][unpacked];
            (w > 0).then_some(w)
        }
    }

    /// Populate both residual variants in `O(N * min(|dense_plateaus|, |w1_plateaus|))`
    /// while preserving bit-exact smallest-`extra` tie-breaking against the
    /// exhaustive `O(N^2)` complement scan across arbitrary/non-monotone and
    /// saturating `dense_us` tables.
    #[allow(clippy::too_many_arguments)]
    fn fill(
        input: &WaveInput<'_, '_>,
        stats: Stats,
        width_one: &WidthOneView<'_>,
        wall0: &'a mut [u64],
        wall1: &'a mut [u64],
        extra0: &'a mut [u16],
        extra1: &'a mut [u16],
        groups0: &'a mut [u16],
        groups1: &'a mut [u16],
        dense_flat_buf: &mut [u64],
        dense_plateaus_buf: &mut [(usize, usize, u64)],
        w1_plateaus_buf: &mut [(usize, usize, u64)],
        deque_buf: &mut [(usize, u64)],
    ) -> Self {
        let slots = stats.spec_wide + 1;
        let mandatory = stats.dense_only;
        let zero_is_valid = mandatory == 0 && stats.pinned == 0;
        let wall0 = &mut wall0[..slots];
        let wall1 = &mut wall1[..slots];
        let extra0 = &mut extra0[..slots];
        let extra1 = &mut extra1[..slots];
        let groups0 = &mut groups0[..slots];
        let groups1 = &mut groups1[..slots];
        let mut has_any = [false; 2];
        let mut max_rem_rate_strict = [0.0f64; 2];

        // A demoted lane is a sidecar lane outside the packed prefix. The tail
        // starts at `spec_wide - max_extra`, which is at or past the forced
        // count, so the optional complement never demotes a forced lane.
        let max_extra = stats.spec_wide.saturating_sub(stats.forced);
        let mandatory_dense = if mandatory == 0 {
            Some(0)
        } else {
            dense_us(input, mandatory)
        };
        let mandatory_group = u16::from(mandatory > 0);

        let mut dense_plateaus_len = 0usize;
        let mut all_pos_monotone = true;
        let dense_flat: &[u64] = if input.allow_dense_complement && max_extra > 0 {
            dense_flat_buf[0] = 0;
            let mut prev_d = 0u64;
            for (extra, slot) in dense_flat_buf
                .iter_mut()
                .enumerate()
                .take(max_extra + 1)
                .skip(1)
            {
                let d = dense_us(input, mandatory + extra).unwrap_or(0);
                *slot = d;
                if d == 0 || d < prev_d {
                    all_pos_monotone = false;
                }
                prev_d = d;
                if d > 0 {
                    if dense_plateaus_len > 0
                        && dense_plateaus_buf[dense_plateaus_len - 1].1 + 1 == extra
                        && dense_plateaus_buf[dense_plateaus_len - 1].2 == d
                    {
                        dense_plateaus_buf[dense_plateaus_len - 1].1 = extra;
                    } else {
                        dense_plateaus_buf[dense_plateaus_len] = (extra, extra, d);
                        dense_plateaus_len += 1;
                    }
                }
            }
            &dense_flat_buf[..=max_extra]
        } else {
            &[]
        };
        let dense_plateaus = &dense_plateaus_buf[..dense_plateaus_len];

        let mut w1_plateaus_len = 0usize;
        if width_one.max_single > 0 && !dense_plateaus.is_empty() && dense_plateaus_len > 1 {
            let max_cont = stats.pinned + stats.spec_wide;
            let mut r = 0usize;
            while r <= max_cont {
                let r_hi = width_one.plateau_right[r].min(max_cont);
                w1_plateaus_buf[w1_plateaus_len] = (r, r_hi, width_one.wall_raw[r]);
                w1_plateaus_len += 1;
                r = r_hi + 1;
            }
        }
        let w1_plateaus = &w1_plateaus_buf[..w1_plateaus_len];
        let w1_smaller = width_one.max_single > 0
            && !dense_plateaus.is_empty()
            && w1_plateaus_len > 0
            && w1_plateaus_len < dense_plateaus_len;
        let use_w1_plateaus = w1_smaller && all_pos_monotone;
        let use_w1_deque = w1_smaller && !all_pos_monotone && deque_buf.len() >= max_extra;

        let w1_wall = width_one.wall_raw;
        let w1_groups = width_one.groups;
        let w1_plateau_right = width_one.plateau_right;

        if use_w1_deque {
            for unpacked in 0..=stats.spec_wide {
                let continuation = stats.pinned + unpacked;
                let w1_base = width_one.wall(continuation);
                let base = match (mandatory_dense, w1_base) {
                    (Some(dense), Some(rest)) => Some(dense.saturating_add(rest)),
                    _ => None,
                };
                let base_groups = mandatory_group + w1_groups[continuation];
                let base_raw = base.unwrap_or(0);
                wall1[unpacked] = base_raw;
                extra1[unpacked] = 0;
                groups1[unpacked] = base_groups;
                wall0[unpacked] = base_raw;
                extra0[unpacked] = 0;
                groups0[unpacked] = base_groups;
            }
            // Visit width-one plateaus in descending `r` (strictly ascending `e`)
            // and maintain a sliding-window monotone deque per plateau over
            // `dense_flat[e].saturating_add(w)`. Popping strictly on `>` keeps
            // exact smallest-`e` tie-breaking across non-monotone, gapped, and
            // `u64::MAX`-saturating `dense_us` tables in `O(N * |w1_plateaus|)`.
            for &(r_lo, r_hi, w) in w1_plateaus.iter().rev() {
                let mut head = 0usize;
                let mut tail = 0usize;
                let mut next_e = 1usize;
                for unpacked in 1..=stats.spec_wide {
                    let continuation = stats.pinned + unpacked;
                    if r_lo >= continuation {
                        continue;
                    }
                    let limit = unpacked.min(max_extra);
                    let e_lo = continuation.saturating_sub(r_hi).max(1);
                    let e_hi = (continuation - r_lo).min(limit);
                    if e_lo > e_hi {
                        continue;
                    }
                    if next_e < e_lo {
                        next_e = e_lo;
                        head = tail;
                    }
                    while next_e <= e_hi {
                        let d = dense_flat[next_e];
                        if d > 0 {
                            let val = d.saturating_add(w);
                            while tail > head && deque_buf[tail - 1].1 > val {
                                tail -= 1;
                            }
                            deque_buf[tail] = (next_e, val);
                            tail += 1;
                        }
                        next_e += 1;
                    }
                    while head < tail && deque_buf[head].0 < e_lo {
                        head += 1;
                    }
                    if head < tail {
                        let (e_best, val) = deque_buf[head];
                        let cur = wall0[unpacked];
                        if cur == 0 || val < cur {
                            wall0[unpacked] = val;
                            extra0[unpacked] = e_best as u16;
                            groups0[unpacked] = 1 + w1_groups[continuation - e_best];
                        }
                    }
                }
            }
            for unpacked in 0..stats.spec_wide {
                let rem_lanes = (mandatory + stats.pinned + unpacked) as f64;
                let w0 = if unpacked == 0 && zero_is_valid {
                    Some(0)
                } else {
                    (wall0[unpacked] > 0).then_some(wall0[unpacked])
                };
                if let Some(w) = w0 {
                    has_any[0] = true;
                    if w > 0 {
                        let r = rem_lanes * 1_000_000.0 / (w as f64);
                        if r > max_rem_rate_strict[0] {
                            max_rem_rate_strict[0] = r;
                        }
                    }
                }
                let w1 = if unpacked == 0 && zero_is_valid {
                    Some(0)
                } else {
                    (wall1[unpacked] > 0).then_some(wall1[unpacked])
                };
                if let Some(w) = w1 {
                    has_any[1] = true;
                    if w > 0 {
                        let r = rem_lanes * 1_000_000.0 / (w as f64);
                        if r > max_rem_rate_strict[1] {
                            max_rem_rate_strict[1] = r;
                        }
                    }
                }
            }
        } else {
            for unpacked in 0..=stats.spec_wide {
                let continuation = stats.pinned + unpacked;
                let w1_base = width_one.wall(continuation);
                let base = match (mandatory_dense, w1_base) {
                    (Some(dense), Some(rest)) => Some(dense.saturating_add(rest)),
                    _ => None,
                };
                let base_groups = mandatory_group + w1_groups[continuation];
                wall1[unpacked] = base.unwrap_or(0);
                extra1[unpacked] = 0;
                groups1[unpacked] = base_groups;

                let mut best_wall = base;
                let mut best_extra = 0u16;
                let mut best_groups = base_groups;
                if !dense_plateaus.is_empty() && unpacked > 0 {
                    let limit = unpacked.min(max_extra);
                    if width_one.max_single == 0 {
                        // Only `rem_cont == 0` (`extra == continuation`) has a legal width-one tail.
                        if continuation >= 1 && continuation <= limit {
                            let d = dense_flat[continuation];
                            if d > 0 && best_wall.is_none_or(|current| d < current) {
                                best_wall = Some(d);
                                best_extra = continuation as u16;
                                best_groups = 1 + w1_groups[0];
                            }
                        }
                    } else if use_w1_plateaus {
                        // Reverse plateau order visits `e_min` in strictly ascending `extra` order,
                        // preserving exact smallest-`extra` tie-breaking while evaluating one point
                        // per width-one plateau.
                        for &(r_lo, r_hi, w) in w1_plateaus.iter().rev() {
                            if r_lo >= continuation {
                                continue;
                            }
                            let e_min = continuation.saturating_sub(r_hi).max(1);
                            if e_min > limit {
                                break;
                            }
                            let wall = dense_flat[e_min].saturating_add(w);
                            if best_wall.is_none_or(|current| wall < current) {
                                best_wall = Some(wall);
                                best_extra = e_min as u16;
                                best_groups = 1 + w1_groups[continuation - e_min];
                            }
                        }
                    } else {
                        // `w1_wall` is non-decreasing, so inside any constant dense plateau
                        // `[e_lo..=hi]` the minimum wall occurs at `hi` and the smallest tying
                        // `extra` lies at `max(e_lo, continuation - plateau_right[continuation - hi])`.
                        for &(e_lo, e_hi, d) in dense_plateaus {
                            if e_lo > limit {
                                break;
                            }
                            let hi = e_hi.min(limit);
                            let r_min = continuation - hi;
                            let wall = d.saturating_add(w1_wall[r_min]);
                            if best_wall.is_none_or(|current| wall < current) {
                                let e_best = if wall < u64::MAX {
                                    let r_hi = w1_plateau_right[r_min];
                                    continuation.saturating_sub(r_hi).max(e_lo)
                                } else {
                                    let mut first = hi;
                                    for e in e_lo..hi {
                                        if d.saturating_add(w1_wall[continuation - e]) == u64::MAX {
                                            first = e;
                                            break;
                                        }
                                    }
                                    first
                                };
                                best_wall = Some(wall);
                                best_extra = e_best as u16;
                                best_groups = 1 + w1_groups[continuation - e_best];
                            }
                        }
                    }
                }
                wall0[unpacked] = best_wall.unwrap_or(0);
                extra0[unpacked] = best_extra;
                groups0[unpacked] = best_groups;

                if unpacked < stats.spec_wide {
                    let rem_lanes = (mandatory + stats.pinned + unpacked) as f64;
                    if let Some(w) = best_wall {
                        has_any[0] = true;
                        if w > 0 {
                            let r = rem_lanes * 1_000_000.0 / (w as f64);
                            if r > max_rem_rate_strict[0] {
                                max_rem_rate_strict[0] = r;
                            }
                        }
                    }
                    if let Some(w) = base {
                        has_any[1] = true;
                        if w > 0 {
                            let r = rem_lanes * 1_000_000.0 / (w as f64);
                            if r > max_rem_rate_strict[1] {
                                max_rem_rate_strict[1] = r;
                            }
                        }
                    }
                }
            }
        }

        Self {
            wall_raw: [wall0, wall1],
            extra: [extra0, extra1],
            groups: [groups0, groups1],
            zero_is_valid,
            has_any,
            max_rem_rate_strict,
        }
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
    /// Whether any packable lane carries a nonzero, unforced decode-age wait
    /// term whose packed priority depends on the shape's measured duration.
    has_waiting_unforced: bool,
}

impl Stats {
    fn of(input: &WaveInput<'_, '_>) -> Self {
        let mut stats = Self {
            pinned: 0,
            dense_only: 0,
            spec_wide: 0,
            forced: 0,
            has_waiting_unforced: false,
        };
        let age_active = input.decode_age_price > 0.0;
        for lane in input.lanes {
            if lane.width_one {
                stats.pinned += 1;
            } else if lane.speculable {
                stats.spec_wide += 1;
                if lane.skipped >= input.force_after {
                    stats.forced += 1;
                } else if age_active && lane.skipped > 0 {
                    stats.has_waiting_unforced = true;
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
/// packed sweeps. A caller that seeds an unmeasured rung's price from a
/// measured neighbour hands this function a priced shape instead; only a probe
/// round (or a rung with no measured neighbour) reaches the exploration arm.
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

/// Deterministic tie-break key matching the canonical enumeration order:
/// `Dense` first, then `Residual`, then `Packed` in ascending `(primary, count)`.
#[inline]
fn candidate_rank(candidate: Candidate) -> (u8, usize, usize) {
    match candidate {
        Candidate::Dense => (0, 0, 0),
        Candidate::Residual => (1, 0, 0),
        Candidate::Packed { primary, count, .. } => (2, primary, count),
    }
}

/// Like [`keep`], but order-independent across shapes: an exact [`Score`] tie
/// always keeps the candidate with the smaller [`candidate_rank`], allowing
/// measured shapes to be swept in descending optimistic-rate order for O(1)
/// cross-shape pruning without altering tie-breaking.
fn keep_ordered(best: &mut Option<(Score, Candidate)>, score: Score, candidate: Candidate) {
    let replace = match best.as_ref() {
        None => true,
        Some((current, cur_cand)) => {
            if better(&score, current) {
                true
            } else if better(current, &score) {
                false
            } else {
                candidate_rank(candidate) < candidate_rank(*cur_cand)
            }
        }
    };
    if replace {
        *best = Some((score, candidate));
    }
}

#[inline]
fn optimistic_shape_rate(
    input: &WaveInput<'_, '_>,
    stats: Stats,
    shape: &WaveShape,
    micros: u64,
    scratch: &Scratch<'_>,
) -> f64 {
    let k = shape.batch.min(stats.spec_wide);
    let wave_full_cap = shape.packed.min(shape.width.saturating_mul(k));
    let top = scratch.top_plain(shape.device_prefix);
    let group_upper = if !shape.device_prefix || input.pricing.is_none() {
        let extra = wave_full_cap.saturating_sub(k);
        let by_extra = k as f64
            + scratch
                .ranked_extra_upper(shape.device_prefix, extra)
                .unwrap_or(extra as f64 * scratch.max_prob(shape.device_prefix));
        (wave_full_cap as f64).min(top[k].min(by_extra))
    } else {
        // `Pricing::factor` is clamped to `[1.0, 2.0]` (`crowded/surplus.rs`),
        // and for any cohort size `m <= k` the draft slot budget
        // `min(P, W * m) - m` is bounded by `min(P - ceil(P / W), (W - 1) * k)`.
        let max_extra = shape
            .packed
            .saturating_sub(shape.packed.div_ceil(shape.width))
            .min((shape.width - 1).saturating_mul(k));
        let extra_drafts = scratch
            .ranked_extra_upper(true, max_extra)
            .unwrap_or(max_extra as f64 * scratch.max_prob(true));
        let plain_drafts = (top[k] - k as f64).max(0.0).min(extra_drafts);
        (wave_full_cap as f64).min(k as f64 + 2.0 * plain_drafts)
    };
    group_upper / (micros as f64)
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
#[allow(clippy::too_many_arguments)]
fn consider_packed_shape(
    input: &WaveInput<'_, '_>,
    stats: Stats,
    remainder: &RemainderView<'_>,
    primary: usize,
    shape: &WaveShape,
    scratch: &mut Scratch<'_>,
    best: &mut Option<(Score, Candidate)>,
) {
    if !valid_packed_shape(shape) || stats.spec_wide == 0 {
        return;
    }
    let micros_opt = measured(shape);
    // An exploration candidate outranks every measured plan, so once one is
    // kept a measured shape cannot win; an unmeasured shape still competes on
    // tokens.
    if micros_opt.is_some() && best.as_ref().is_some_and(|(score, _)| score.exploration()) {
        return;
    }
    // A demotion is only offered for a graph the caller measured; a cold probe
    // and a price seeded from a neighbour keep every sidecar on the width-one
    // continuation. A seeded wall is an estimate, not evidence this shape's
    // own rows are cheaper than a sidecar.
    let variant = usize::from(
        !(micros_opt.is_some() && shape.seeded_from.is_none() && input.allow_dense_complement),
    );
    if !remainder.has_any[variant] {
        return;
    }
    let batch = shape.batch;
    let full_cap = shape.packed.min(shape.width.saturating_mul(batch));
    let priced_dev = shape.device_prefix && input.pricing.is_some();

    // Exact O(1) shape-level pruning before sorting lanes or computing `powf`:
    // every packed launch yields at most `group_upper` tokens in `micros` us,
    // and every positive-wall residual reachable by `count in 1..=spec_wide`
    // has rate `<= max_rem_rate_strict[variant]`. When both parts are strictly
    // below `best_rate`, their weighted combination `(A + C) / (B + D)` is
    // strictly below `best_rate` for every `count`.
    if let (Some((current, _)), Some(micros)) = (best.as_ref(), micros_opt) {
        if !current.exploration() {
            let best_rate = current.rate();
            if best_rate.is_finite()
                && best_rate > 0.0
                && remainder.max_rem_rate_strict[variant] < best_rate * (1.0 - 1e-12)
            {
                let k = batch.min(stats.spec_wide);
                let wave_full_cap = shape.packed.min(shape.width.saturating_mul(k));
                let top = scratch.top_plain(shape.device_prefix);
                let group_upper = if !priced_dev {
                    let extra = wave_full_cap.saturating_sub(k);
                    let by_extra = k as f64
                        + scratch
                            .ranked_extra_upper(shape.device_prefix, extra)
                            .unwrap_or(extra as f64 * scratch.max_prob(shape.device_prefix));
                    (wave_full_cap as f64).min(top[k].min(by_extra) + 1e-6)
                } else {
                    let max_extra = shape
                        .packed
                        .saturating_sub(shape.packed.div_ceil(shape.width))
                        .min((shape.width - 1).saturating_mul(k));
                    let extra_drafts = scratch
                        .ranked_extra_upper(true, max_extra)
                        .unwrap_or(max_extra as f64 * scratch.max_prob(true));
                    let plain_drafts = (top[k] - k as f64).max(0.0).min(extra_drafts);
                    (wave_full_cap as f64).min(k as f64 + 2.0 * plain_drafts + 1e-6)
                };
                if group_upper * 1_000_000.0 < best_rate * (1.0 - 1e-9) * (micros as f64) {
                    return;
                }
            }
        }
    }

    let spec_wide = ensure_packed_order(shape, input, stats.has_waiting_unforced, scratch);
    if spec_wide == 0 {
        return;
    }
    ensure_plain_upper(shape, input, scratch);
    scratch.prefix[0] = 0.0;
    let mut full = 0usize;
    let rem_groups: &[u16] = remainder.groups[variant];
    let rem_extra: &[u16] = remainder.extra[variant];
    let mut shape_best: Option<(Score, usize, usize)> = None;
    let rate_guard_of = |global: Option<Score>, local: Option<Score>| -> Option<(f64, f64)> {
        let mut max_rate = 0.0f64;
        for s in [global, local].into_iter().flatten() {
            if !s.exploration() {
                let r = s.rate();
                if r.is_finite() && r > max_rate {
                    max_rate = r;
                }
            }
        }
        (max_rate > 0.0).then_some((max_rate, max_rate * (1.0 - 1e-12)))
    };
    let exp_guard_of = |global: Option<Score>, local: Option<Score>| -> Option<f64> {
        let mut max_tokens: Option<f64> = None;
        for s in [global, local].into_iter().flatten() {
            if s.exploration() {
                max_tokens = Some(match max_tokens {
                    Some(cur) => cur.max(s.tokens),
                    None => s.tokens,
                });
            }
        }
        max_tokens
    };
    let global_score = best.map(|(s, _)| s);
    let mut best_rate_guard = rate_guard_of(global_score, None);
    let mut best_exp_tokens = exp_guard_of(global_score, None);
    let s_full = if priced_dev && spec_wide >= batch {
        input.pricing.map_or(1.0, |p| {
            p.factor(
                shape.drafts,
                batch,
                shape.packed.saturating_sub(batch),
                input.alpha,
            )
        })
    } else {
        1.0
    };

    // Sweep `count` descending so the widest packed cohorts immediately lift
    // `best_rate_guard` / `best_exp_tokens` and prune low-count prefixes in
    // O(1) without calling `fill_group_order_range`. Exact score ties within
    // this shape prefer smaller `count` (bit-identical to an ascending sweep),
    // while cross-shape ties keep the earlier `primary` via `keep_ordered`.
    for count in (1..=spec_wide).rev() {
        let groups = count.div_ceil(batch);
        let packed_wall = micros_opt.map(|micros| micros.saturating_mul(groups as u64));
        let unpacked = spec_wide - count;
        let Some(rest) = remainder.wall(variant, unpacked) else {
            continue;
        };
        let duration_us = packed_wall.map(|packed| packed.saturating_add(rest));
        let can_check_bound = match duration_us {
            Some(duration) => duration > 0 && best_rate_guard.is_some(),
            None => best_exp_tokens.is_some(),
        };
        if can_check_bound {
            let unpacked_tokens = (input.lanes.len() - count) as f64;
            let prunes = |packed_upper: f64| -> bool {
                let upper = unpacked_tokens + packed_upper;
                if let Some(duration) = duration_us {
                    let Some((exact_rate, guard_rate)) = best_rate_guard else {
                        return false;
                    };
                    let dur_f = duration as f64;
                    upper * 1_000_000.0 < guard_rate * dur_f
                        || upper * 1_000_000.0 / dur_f < exact_rate
                } else {
                    best_exp_tokens.is_some_and(|exp_tokens| upper < exp_tokens)
                }
            };
            let full_groups = count / batch;
            let rem_lanes = count % batch;
            let rem_cap = if rem_lanes == 0 {
                0
            } else {
                shape.packed.min(shape.width.saturating_mul(rem_lanes))
            };
            if full >= full_groups {
                // Full cohorts are already priced in `scratch.prefix[full_groups]`;
                // only the trailing partial cohort needs an upper bound.
                let base_full = scratch.prefix[full_groups];
                if rem_lanes == 0 {
                    if prunes(base_full + 1e-6) {
                        continue;
                    }
                } else {
                    let rem_extra = rem_cap.saturating_sub(rem_lanes);
                    let rem_by_lanes = (scratch.plain_upper[count]
                        - scratch.plain_upper[full_groups * batch]
                        - rem_lanes as f64)
                        .max(0.0);
                    let rem_by_extra = scratch
                        .ranked_extra_upper(shape.device_prefix, rem_extra)
                        .unwrap_or(rem_extra as f64 * scratch.max_prob(shape.device_prefix));
                    let rem_plain_drafts = rem_by_lanes.min(rem_by_extra);
                    if !priced_dev {
                        let rem_upper =
                            (rem_cap as f64).min(rem_lanes as f64 + rem_plain_drafts) + 1e-6;
                        if prunes(base_full + rem_upper) {
                            continue;
                        }
                    } else {
                        // Stage 1: zero-lookup bound using `Pricing::factor <= 2.0`.
                        let rem_upper_2 =
                            (rem_cap as f64).min(rem_lanes as f64 + 2.0 * rem_plain_drafts) + 1e-6;
                        if prunes(base_full + rem_upper_2) {
                            continue;
                        }
                        // Stage 2: exact partial-cohort surplus factor only when Stage 1 survives.
                        let s_rem = input.pricing.map_or(1.0, |p| {
                            p.factor(
                                shape.drafts,
                                rem_lanes,
                                shape.packed.saturating_sub(rem_lanes),
                                input.alpha,
                            )
                        });
                        let rem_upper = (rem_cap as f64)
                            .min(rem_lanes as f64 + s_rem * rem_plain_drafts)
                            + 1e-6;
                        if prunes(base_full + rem_upper) {
                            continue;
                        }
                    }
                }
            } else {
                let total_cap = full_groups.saturating_mul(full_cap).saturating_add(rem_cap);
                let extra = total_cap.saturating_sub(count);
                let by_lanes = (scratch.plain_upper[count] - count as f64).max(0.0);
                let by_extra = scratch
                    .ranked_extra_upper(shape.device_prefix, extra)
                    .unwrap_or(extra as f64 * scratch.max_prob(shape.device_prefix));
                let plain_drafts = by_lanes.min(by_extra);
                if !priced_dev {
                    let packed_upper = (total_cap as f64).min(count as f64 + plain_drafts) + 1e-6;
                    if prunes(packed_upper) {
                        continue;
                    }
                } else {
                    let max_s_fast = if rem_lanes == 0 { s_full } else { 2.0 };
                    let packed_upper_fast =
                        (total_cap as f64).min(count as f64 + max_s_fast * plain_drafts) + 1e-6;
                    if prunes(packed_upper_fast) {
                        continue;
                    }
                    if rem_lanes > 0 {
                        let s_rem = input.pricing.map_or(1.0, |p| {
                            p.factor(
                                shape.drafts,
                                rem_lanes,
                                shape.packed.saturating_sub(rem_lanes),
                                input.alpha,
                            )
                        });
                        let max_s = if full_groups == 0 {
                            s_rem
                        } else {
                            s_full.max(s_rem)
                        };
                        let packed_upper =
                            (total_cap as f64).min(count as f64 + max_s * plain_drafts) + 1e-6;
                        if prunes(packed_upper) {
                            continue;
                        }
                    }
                }
            }
        }
        // Full cohorts are priced only when a surviving count needs them.
        let needed = count / batch;
        while full < needed {
            let start = full * batch;
            let Some(tokens) = fill_group_order_range(shape, input, start..start + batch, scratch)
            else {
                return;
            };
            scratch.prefix[full + 1] = scratch.prefix[full] + tokens;
            full += 1;
        }
        let remainder_lanes = count % batch;
        let partial = if remainder_lanes == 0 {
            0.0
        } else {
            let start = count - remainder_lanes;
            let Some(tokens) = fill_group_order_range(shape, input, start..count, scratch) else {
                return;
            };
            tokens
        };
        let packed_tokens = scratch.prefix[count / batch] + partial;
        let score = Score {
            tokens: packed_tokens + (input.lanes.len() - count) as f64,
            duration_us,
            groups: groups + usize::from(rem_groups[unpacked]),
        };
        let replace_local = shape_best
            .as_ref()
            .is_none_or(|(current, _, _)| better(&score, current) || !better(current, &score));
        if replace_local {
            shape_best = Some((score, count, usize::from(rem_extra[unpacked])));
            best_rate_guard = rate_guard_of(global_score, Some(score));
            best_exp_tokens = exp_guard_of(global_score, Some(score));
        }
    }
    if let Some((score, count, extra_dense)) = shape_best {
        keep_ordered(
            best,
            score,
            Candidate::Packed {
                primary,
                count,
                extra_dense,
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
    let (need_forecast, need_survival) = needed_families(input);
    let depths = if need_forecast || need_survival {
        max_depths(input)
    } else {
        0
    };
    let total = n * depths;
    if n <= INLINE_WAVE_LANES && total <= 448 {
        plan_round_inline(input, stats, need_forecast, need_survival, depths)
    } else {
        plan_round_wide_tls(input, stats, need_forecast, need_survival, depths, total)
    }
}

#[inline(never)]
fn plan_round_inline(
    input: &WaveInput<'_, '_>,
    stats: Stats,
    need_forecast: bool,
    need_survival: bool,
    depths: usize,
) -> Option<WavePlan> {
    let n = input.lanes.len();
    let mut w1_single = [None; INLINE_WAVE_COUNTS];
    let mut w1_wall = [0u64; INLINE_WAVE_COUNTS];
    let mut w1_groups = [0u16; INLINE_WAVE_COUNTS];
    let mut w1_step = [0u16; INLINE_WAVE_COUNTS];
    let mut w1_plateau_right = [0usize; INLINE_WAVE_COUNTS];
    let mut w1_boundaries = [(0usize, 0u64); INLINE_WAVE_COUNTS];
    let width_one = WidthOneView::fill(
        input,
        n,
        &mut w1_single,
        &mut w1_wall,
        &mut w1_groups,
        &mut w1_step,
        &mut w1_plateau_right,
        &mut w1_boundaries,
    );

    let mut rem_wall0 = [0u64; INLINE_WAVE_COUNTS];
    let mut rem_wall1 = [0u64; INLINE_WAVE_COUNTS];
    let mut rem_extra0 = [0u16; INLINE_WAVE_COUNTS];
    let mut rem_extra1 = [0u16; INLINE_WAVE_COUNTS];
    let mut rem_groups0 = [0u16; INLINE_WAVE_COUNTS];
    let mut rem_groups1 = [0u16; INLINE_WAVE_COUNTS];
    let mut dense_flat = [0u64; INLINE_WAVE_COUNTS];
    let mut dense_plateaus = [(0usize, 0usize, 0u64); INLINE_WAVE_COUNTS];
    let mut w1_plateaus = [(0usize, 0usize, 0u64); INLINE_WAVE_COUNTS];
    let remainder = RemainderView::fill(
        input,
        stats,
        &width_one,
        &mut rem_wall0,
        &mut rem_wall1,
        &mut rem_extra0,
        &mut rem_extra1,
        &mut rem_groups0,
        &mut rem_groups1,
        &mut dense_flat,
        &mut dense_plateaus,
        &mut w1_plateaus,
        &mut w1_boundaries,
    );

    let mut lane_scratch = [0usize; INLINE_WAVE_LANES];
    let mut assigned = [false; INLINE_WAVE_LANES];
    let mut covered = [0u8; INLINE_WAVE_LANES];
    let mut best = initial_best(input, stats, &remainder);
    if stats.spec_wide == 0 || (!remainder.has_any[0] && !remainder.has_any[1]) {
        let (score, candidate) = best?;
        let groups = build_non_packed_groups(
            input,
            stats,
            &width_one,
            candidate,
            &mut lane_scratch[..n],
            &mut assigned[..n],
            &mut covered[..n],
        )?;
        return Some(wave_plan(
            groups,
            score,
            matches!(candidate, Candidate::Dense),
        ));
    }

    let has_exploration_packed = remainder.has_any[1]
        && input
            .shapes
            .iter()
            .any(|shape| valid_packed_shape(shape) && measured(shape).is_none());

    with_scratch_prepared(input, need_forecast, need_survival, depths, |scratch| {
        if has_exploration_packed || input.shapes.len() > 64 {
            for (primary, shape) in input.shapes.iter().enumerate() {
                if has_exploration_packed && measured(shape).is_some() {
                    continue;
                }
                consider_packed_shape(input, stats, &remainder, primary, shape, scratch, &mut best);
            }
        } else {
            let mut order = [(0.0f64, 0usize); 64];
            let mut order_len = 0usize;
            for (primary, shape) in input.shapes.iter().enumerate() {
                if !valid_packed_shape(shape) {
                    continue;
                }
                if let Some(micros) = measured(shape) {
                    let rate = optimistic_shape_rate(input, stats, shape, micros, scratch);
                    order[order_len] = (rate, primary);
                    order_len += 1;
                }
            }
            order[..order_len]
                .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for &(_, primary) in &order[..order_len] {
                consider_packed_shape(
                    input,
                    stats,
                    &remainder,
                    primary,
                    &input.shapes[primary],
                    scratch,
                    &mut best,
                );
            }
        }
        let (score, candidate) = best?;
        let groups = build_groups_into(
            input,
            stats,
            &width_one,
            candidate,
            scratch,
            &mut lane_scratch[..n],
            &mut assigned[..n],
            &mut covered[..n],
        )?;
        Some(wave_plan(
            groups,
            score,
            matches!(candidate, Candidate::Dense),
        ))
    })
}

#[inline(never)]
fn plan_round_wide_tls(
    input: &WaveInput<'_, '_>,
    stats: Stats,
    need_forecast: bool,
    need_survival: bool,
    depths: usize,
    total: usize,
) -> Option<WavePlan> {
    let run_with = |s: &mut WideRoundScratch| -> Option<WavePlan> {
        let n = input.lanes.len();
        let slots = n + 1;
        if s.w1_single.len() < slots {
            s.w1_single.resize(slots, None);
            s.w1_wall.resize(slots, 0);
            s.w1_groups.resize(slots, 0);
            s.w1_step.resize(slots, 0);
            s.w1_plateau_right.resize(slots, 0);
            s.w1_boundaries.resize(slots, (0, 0));
            s.w1_plateaus.resize(slots, (0, 0, 0));
            s.rem_wall0.resize(slots, 0);
            s.rem_wall1.resize(slots, 0);
            s.rem_extra0.resize(slots, 0);
            s.rem_extra1.resize(slots, 0);
            s.rem_groups0.resize(slots, 0);
            s.rem_groups1.resize(slots, 0);
            s.dense_flat.resize(slots, 0);
            s.dense_plateaus.resize(slots, (0, 0, 0));
            s.prefix.resize(slots, 0.0);
            s.plain_upper.resize(slots, 0.0);
            s.top_plain_forecast.resize(slots, 0.0);
            s.top_plain_survival.resize(slots, 0.0);
        }
        if s.priced.len() < n {
            s.priced.resize(n, 0);
            s.order.resize(n, 0);
            s.value.resize(n, 0.0);
            s.limits.resize(n, 0);
            s.selected.resize(n, 0);
            s.assigned.resize(n, false);
            s.covered.resize(n, 0);
        }

        let width_one = WidthOneView::fill(
            input,
            n,
            &mut s.w1_single,
            &mut s.w1_wall,
            &mut s.w1_groups,
            &mut s.w1_step,
            &mut s.w1_plateau_right,
            &mut s.w1_boundaries,
        );
        let remainder = RemainderView::fill(
            input,
            stats,
            &width_one,
            &mut s.rem_wall0,
            &mut s.rem_wall1,
            &mut s.rem_extra0,
            &mut s.rem_extra1,
            &mut s.rem_groups0,
            &mut s.rem_groups1,
            &mut s.dense_flat,
            &mut s.dense_plateaus,
            &mut s.w1_plateaus,
            &mut s.w1_boundaries,
        );

        let mut best = initial_best(input, stats, &remainder);
        if stats.spec_wide == 0 || (!remainder.has_any[0] && !remainder.has_any[1]) {
            let (score, candidate) = best?;
            let groups = build_non_packed_groups(
                input,
                stats,
                &width_one,
                candidate,
                &mut s.selected[..n],
                &mut s.assigned[..n],
                &mut s.covered[..n],
            )?;
            return Some(wave_plan(
                groups,
                score,
                matches!(candidate, Candidate::Dense),
            ));
        }

        let has_exploration_packed = remainder.has_any[1]
            && input
                .shapes
                .iter()
                .any(|shape| valid_packed_shape(shape) && measured(shape).is_none());

        if need_forecast && s.forecast_plain.len() < total {
            s.forecast_power.resize(total, 0.0);
            s.forecast_plain.resize(total, 0.0);
            s.forecast_ranked.resize(total, 0);
            s.forecast_ranked_prefix.resize(total, 0.0);
        }
        if need_survival && s.survival_plain.len() < total {
            s.survival_power.resize(total, 0.0);
            s.survival_plain.resize(total, 0.0);
            s.survival_ranked.resize(total, 0);
            s.survival_ranked_prefix.resize(total, 0.0);
        }
        if total > 448 && s.rank_src.len() < total {
            s.rank_src.resize(total, RankSlot::ZERO);
            s.rank_dst.resize(total, RankSlot::ZERO);
        }

        let lanes = LaneBufs {
            priced: &mut s.priced[..n],
            order: &mut s.order[..n],
            value: &mut s.value[..n],
            limits: &mut s.limits[..n],
            prefix: &mut s.prefix[..slots],
            plain_upper: &mut s.plain_upper[..slots],
            top_plain_forecast: &mut s.top_plain_forecast[..slots],
            top_plain_survival: &mut s.top_plain_survival[..slots],
        };
        let bufs = ScratchBufs {
            lanes,
            forecast_power: if need_forecast {
                &mut s.forecast_power[..total]
            } else {
                &mut []
            },
            survival_power: if need_survival {
                &mut s.survival_power[..total]
            } else {
                &mut []
            },
            forecast_plain: if need_forecast {
                &mut s.forecast_plain[..total]
            } else {
                &mut []
            },
            survival_plain: if need_survival {
                &mut s.survival_plain[..total]
            } else {
                &mut []
            },
            forecast_ranked: if need_forecast {
                &mut s.forecast_ranked[..total]
            } else {
                &mut []
            },
            survival_ranked: if need_survival {
                &mut s.survival_ranked[..total]
            } else {
                &mut []
            },
            forecast_ranked_prefix: if need_forecast {
                &mut s.forecast_ranked_prefix[..total]
            } else {
                &mut []
            },
            survival_ranked_prefix: if need_survival {
                &mut s.survival_ranked_prefix[..total]
            } else {
                &mut []
            },
            rank_scratch: (total > 448)
                .then(|| (&mut s.rank_src[..total], &mut s.rank_dst[..total])),
        };
        let mut scratch = Scratch::from_bufs(input, depths, bufs);
        if has_exploration_packed {
            for (primary, shape) in input.shapes.iter().enumerate() {
                if measured(shape).is_some() {
                    continue;
                }
                consider_packed_shape(
                    input,
                    stats,
                    &remainder,
                    primary,
                    shape,
                    &mut scratch,
                    &mut best,
                );
            }
        } else {
            s.shape_order.clear();
            for (primary, shape) in input.shapes.iter().enumerate() {
                if !valid_packed_shape(shape) {
                    continue;
                }
                if let Some(micros) = measured(shape) {
                    let rate = optimistic_shape_rate(input, stats, shape, micros, &scratch);
                    s.shape_order.push((rate, primary));
                }
            }
            s.shape_order
                .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for idx in 0..s.shape_order.len() {
                let primary = s.shape_order[idx].1;
                consider_packed_shape(
                    input,
                    stats,
                    &remainder,
                    primary,
                    &input.shapes[primary],
                    &mut scratch,
                    &mut best,
                );
            }
        }
        let (score, candidate) = best?;
        let groups = build_groups_into(
            input,
            stats,
            &width_one,
            candidate,
            &mut scratch,
            &mut s.selected[..n],
            &mut s.assigned[..n],
            &mut s.covered[..n],
        )?;
        Some(wave_plan(
            groups,
            score,
            matches!(candidate, Candidate::Dense),
        ))
    };

    WIDE_ROUND_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            run_with(&mut scratch)
        } else {
            let mut fallback = WideRoundScratch::default();
            run_with(&mut fallback)
        }
    })
}

fn initial_best(
    input: &WaveInput<'_, '_>,
    stats: Stats,
    remainder: &RemainderView<'_>,
) -> Option<(Score, Candidate)> {
    let n = input.lanes.len();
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
    if let Some(wall) = remainder.wall(1, stats.spec_wide) {
        keep(
            &mut best,
            Score {
                tokens: n as f64,
                duration_us: Some(wall),
                groups: usize::from(remainder.groups[1][stats.spec_wide]),
            },
            Candidate::Residual,
        );
    }
    best
}

fn build_non_packed_groups(
    input: &WaveInput<'_, '_>,
    stats: Stats,
    width_one: &WidthOneView<'_>,
    candidate: Candidate,
    lane_scratch: &mut [usize],
    assigned: &mut [bool],
    covered: &mut [u8],
) -> Option<Vec<Group>> {
    let n = input.lanes.len();
    let mut groups = Vec::new();
    assigned[..n].fill(false);
    match candidate {
        Candidate::Dense => {
            let micros = dense_us(input, n)?;
            for (idx, slot) in lane_scratch[..n].iter_mut().enumerate() {
                *slot = idx;
            }
            push_dense_group(&lane_scratch[..n], Some(micros), &mut groups, n);
            assigned[..n].fill(true);
        }
        Candidate::Residual => {
            let dense = stats.dense_only;
            if dense > 0 {
                let mut dense_len = 0usize;
                for (position, lane) in input.lanes.iter().enumerate() {
                    if !lane.width_one && !lane.speculable {
                        lane_scratch[dense_len] = position;
                        dense_len += 1;
                        assigned[position] = true;
                    }
                }
                if dense_len != dense {
                    return None;
                }
                push_dense_group(
                    &lane_scratch[..dense_len],
                    Some(dense_us(input, dense)?),
                    &mut groups,
                    n,
                );
            }
            let mut cont_len = 0usize;
            for (position, &is_assigned) in assigned[..n].iter().enumerate() {
                if !is_assigned {
                    lane_scratch[cont_len] = position;
                    cont_len += 1;
                }
            }
            if cont_len != stats.pinned + stats.spec_wide {
                return None;
            }
            push_width_one_groups(input, width_one, &lane_scratch[..cont_len], &mut groups)?;
        }
        Candidate::Packed { .. } => return None,
    }
    covered[..n].fill(0);
    for group in &groups {
        for lane in group.mask.iter_ones() {
            if let Some(count) = covered.get_mut(lane) {
                *count += 1;
            } else {
                return None;
            }
        }
    }
    if covered[..n].iter().any(|&count| count != 1) {
        return None;
    }
    Some(groups)
}

/// Construct a plan from its groups and ranking score.
fn wave_plan(groups: Vec<Group>, _score: Score, _dense: bool) -> WavePlan {
    WavePlan {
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
        dense: _dense,
    }
}

/// The official C4 policy's wave width: exactly four lawful speculative lanes.
pub(crate) const C4_POLICY_LANES: usize = 4;

/// Minimum captured verification width eligible for wide-cohort admission and
/// the C4 policy, including each lane's pending token: admits Export 2+
/// `W = 6 / D = 5` alongside `W = 8 / D = 7` and wider horizons (`W > 8`)
/// while keeping narrower `W = 4` captures excluded. Shared with
/// `mtp_serve::cohort_defaults` and `serve::mtp::c4`.
pub(crate) const C4_POLICY_MIN_WIDTH: usize = 6;

/// Further verification rows the C4 policy reserves, as a multiple of the live
/// lane count: four at a four-lane wave. This is budget arithmetic for `P`,
/// not a per-lane cap; `fill_group` allocates a host shape's rows by forecast.
const C4_POLICY_EXTRA_ROWS_PER_LANE: usize = 1;

/// Physical packed-row floor the C4 policy prefers to reserve for a
/// [`C4_POLICY_LANES`]-lane wave (`4 + 4 * 1 = 8` rows). Single source of
/// truth shared with `mtp_serve::cohort_defaults` and `serve::mtp::c4`.
pub(crate) const C4_POLICY_MIN_PACKED_ROWS: usize =
    C4_POLICY_LANES + C4_POLICY_LANES * C4_POLICY_EXTRA_ROWS_PER_LANE;

const _: () = assert!(C4_POLICY_MIN_PACKED_ROWS == 8);

/// Minimum packed row count for any draft-bearing C4 rung (at least one
/// verification row beyond the [`C4_POLICY_LANES`] pending rows, matching
/// `wide_shape_legal` when [`plan_c4_round`] falls back to a short rung).
pub(crate) const C4_POLICY_MIN_LAUNCH_PACKED_ROWS: usize = C4_POLICY_LANES + 1;

/// Whether a captured graph satisfies the per-wave C4 launch eligibility
/// checked by `serve::mtp::c4::c4_rung_available` (exact four-row batch,
/// draft-bearing rung with `C4_POLICY_MIN_WIDTH <= width <= max_width`, at
/// least [`C4_POLICY_MIN_LAUNCH_PACKED_ROWS`] packed rows, and within
/// `budget`). [`plan_c4_round`] intentionally uses the separate
/// [`c4_shape_legal`] / `wide_shape_legal` predicate, which also admits
/// host-allocated and `drafts == 0` shapes.
#[inline]
pub(crate) const fn c4_rung_launchable(
    batch: usize,
    width: usize,
    drafts: usize,
    packed: usize,
    max_width: usize,
    budget: usize,
) -> bool {
    batch == C4_POLICY_LANES
        && width >= C4_POLICY_MIN_WIDTH
        && width <= max_width
        && drafts > 0
        && packed >= C4_POLICY_MIN_LAUNCH_PACKED_ROWS
        && (budget == 0 || packed <= budget)
}

/// Plan the capacity-based C4 fallback or trace baseline: a single full-wave
/// packed launch on an exact four-row capture with
/// `width >= C4_POLICY_MIN_WIDTH` (`W = 6 / D = 5` Export 2+, `W = 8 / D = 7`,
/// or wider `W > 8`; narrower `W = 4` captures remain excluded).
///
/// Select by capacity, not by a timing estimate (see `docs/c4-graph-policy.md`):
/// - only an exact four-row batch at `width >= C4_POLICY_MIN_WIDTH`, never a
///   padded wider capture and never a narrower width (`W < 6`);
/// - prefer the smallest legal `P >= 8`: four pending rows plus four further
///   verification rows in aggregate. `P = 8` is a physical budget, not a
///   per-lane draft quota, so a host-allocated shape's four extra rows go to
///   the highest forecast positions; a device-prefix shape stages the legal
///   ceiling and trims inside its own `P`;
/// - if no captured rung reserves those eight rows, prefer the largest legal
///   `P < 8` (the smallest shortfall);
/// - because selection prioritizes tightest physical row budget `P` first, at
///   equal `P` a wider verification width wins (e.g. `W = 8` over `W = 6`),
///   whereas on a hypothetical mixed catalogue a tighter reserving `W6/P8`
///   beats `W8/P9`; the earlier catalogue entry wins an exact `(P, W)` tie.
///
/// Returns `None` for a wave that is not exactly four lawful speculative
/// lanes, has no exact four-row capture, or has no legal rung at that batch.
/// The caller keeps its existing plan; this policy never invents a padded
/// batch, a partial mask or a dense demotion.
pub(crate) fn plan_c4_round(
    input: &WaveInput<'_, '_>,
    max_verification_tokens: usize,
) -> Option<WavePlan> {
    let lanes = input.lanes;
    let n = lanes.len();
    if n != C4_POLICY_LANES
        || !input.alpha.is_finite()
        || input.alpha < 0.0
        || lanes
            .iter()
            .any(|lane| lane.ceiling == 0 || lane.width_one || !lane.speculable)
    {
        return None;
    }
    let target = C4_POLICY_MIN_PACKED_ROWS;
    let mut chosen: Option<(usize, &WaveShape)> = None;
    for (index, shape) in input.shapes.iter().enumerate() {
        if !c4_shape_legal(shape, n, max_verification_tokens) {
            continue;
        }
        if chosen
            .as_ref()
            .is_none_or(|(_, current)| compare_c4_rungs(shape, current, target).is_gt())
        {
            chosen = Some((index, shape));
        }
    }
    let (index, shape) = chosen?;
    let selected: [usize; C4_POLICY_LANES] = [0, 1, 2, 3];
    with_scratch(input, |scratch| {
        let mut groups = Vec::with_capacity(1);
        let tokens = push_packed_group(index, shape, input, &selected, scratch, &mut groups)?;
        let score = Score {
            tokens,
            duration_us: measured(shape),
            groups: 1,
        };
        Some(wave_plan(groups, score, false))
    })
}

/// Whether a captured shape is an exact four-row C4 capture at width `>= 6`.
/// A wider batch is padding for four lanes; narrower widths (`< 6`, such as
/// `W = 4`) are not eligible for the C4 arm.
fn c4_shape_legal(shape: &WaveShape, live: usize, max_verification_tokens: usize) -> bool {
    shape.batch == C4_POLICY_LANES
        && shape.width >= C4_POLICY_MIN_WIDTH
        && wide_shape_legal(shape, live, max_verification_tokens)
}

/// Order two legal C4 rungs. A rung that reserves at least `target` rows wins;
/// among those the smaller physical budget `P` wins, among short rungs the
/// larger `P` wins, and at equal `P` a wider verification width wins (e.g.
/// `W = 8` over `W = 6` on a mixed catalogue; because physical budget `P`
/// orders first, a tighter `W6/P8` still beats `W8/P9` on a hypothetical mixed
/// catalogue). The caller keeps the incumbent on an exact `(P, W)` tie, so the
/// earlier catalogue entry wins.
fn compare_c4_rungs(left: &WaveShape, right: &WaveShape, target: usize) -> Ordering {
    let left_reserved = left.packed >= target;
    let right_reserved = right.packed >= target;
    left_reserved
        .cmp(&right_reserved)
        .then_with(|| {
            if left_reserved {
                right.packed.cmp(&left.packed)
            } else {
                left.packed.cmp(&right.packed)
            }
        })
        .then_with(|| left.width.cmp(&right.width))
}

/// The package-gated wide family: one full-wave packed launch, or the actual
/// dense cover.
///
/// On the measured graph family and verifier, this deliberately does **not**
/// run [`plan_round`]'s complete-partition search: an unmeasured partition can
/// buy extra yield by spending the verification budget once per launch instead
/// of once for the wave.
///
/// The family lives in [`super::full_wave_choice::choose`], which is also the
/// body the planner ledger's replay and proof run. It keeps the tightest
/// captured batch, rotates exploration over the least-sampled rung, and keeps
/// the measured dense cover on an equal rate. A mixed wave, an unmeasured
/// cover with no legal rung, or a budget that cannot give every lane its
/// pending row takes the deterministic dense cover or no plan, never an
/// invented shape. The caller ([`super::seed`]) removes seeded prices on a
/// probe round, so a cold rung is an exploration round there and a
/// neighbour-priced rung competes on that estimate otherwise.
///
/// A device-prefix graph stages lane ceilings and trims inside its own `P`.
pub(crate) fn plan_wide_round(
    input: &WaveInput<'_, '_>,
    max_verification_tokens: usize,
) -> Option<WavePlan> {
    super::full_wave_choice::choose(input, max_verification_tokens)
}

/// Whether one captured shape belongs to the wide family for `live` lanes: it
/// covers the wave with one full-batch launch, has at least one spare
/// verification row, and fits the boot's row budget (`0` keeps the captured
/// capacity).
fn wide_shape_legal(shape: &WaveShape, live: usize, max_verification_tokens: usize) -> bool {
    shape.batch >= live
        && valid_packed_shape(shape)
        && shape.packed > live
        && (max_verification_tokens == 0 || shape.packed <= max_verification_tokens)
}

fn push_dense_group(
    lanes: &[usize],
    _duration_us: Option<u64>,
    groups: &mut Vec<Group>,
    width: usize,
) {
    let mut lengths = vec![0usize; width];
    let mut mask = LaneMask::EMPTY;
    for &lane in lanes {
        lengths[lane] = 1;
        mask.set(lane);
    }
    groups.push(Group {
        kind: GroupKind::Dense,
        shape: None,
        mask,
        surplus: 1.,
        lengths,
        probe: false,
        #[cfg(test)]
        expected_tokens: lanes.len() as f64,
        #[cfg(test)]
        duration_us: _duration_us,
    });
}

#[allow(clippy::too_many_arguments)]
fn push_packed_group_inner(
    shape_index: usize,
    shape: &WaveShape,
    input: &WaveInput<'_, '_>,
    selected: &[usize],
    _tokens: f64,
    surplus: f64,
    priced: &[usize],
    groups: &mut Vec<Group>,
) {
    let mut lengths = vec![0usize; input.lanes.len()];
    let mut mask = LaneMask::EMPTY;
    for &lane in selected {
        lengths[lane] = if shape.device_prefix {
            effective_ceiling(&input.lanes[lane], shape)
        } else {
            priced[lane]
        };
        mask.set(lane);
    }
    groups.push(Group {
        kind: GroupKind::Packed,
        surplus,
        shape: Some(shape_index),
        mask,
        lengths,
        probe: measured(shape).is_none(),
        #[cfg(test)]
        expected_tokens: _tokens,
        #[cfg(test)]
        duration_us: measured(shape),
    });
}

fn push_packed_group(
    shape_index: usize,
    shape: &WaveShape,
    input: &WaveInput<'_, '_>,
    selected: &[usize],
    scratch: &mut Scratch<'_>,
    groups: &mut Vec<Group>,
) -> Option<f64> {
    let tokens = fill_group(shape, input, selected, scratch)?;
    push_packed_group_inner(
        shape_index,
        shape,
        input,
        selected,
        tokens,
        scratch.surplus,
        scratch.priced,
        groups,
    );
    Some(tokens)
}

fn push_packed_group_order_range(
    shape_index: usize,
    shape: &WaveShape,
    input: &WaveInput<'_, '_>,
    range: std::ops::Range<usize>,
    scratch: &mut Scratch<'_>,
    groups: &mut Vec<Group>,
) -> Option<f64> {
    let tokens = fill_group_order_range(shape, input, range.clone(), scratch)?;
    push_packed_group_inner(
        shape_index,
        shape,
        input,
        &scratch.order[range],
        tokens,
        scratch.surplus,
        scratch.priced,
        groups,
    );
    Some(tokens)
}

/// Push the cheapest measured width-one decomposition for `lanes`. The table
/// was priced once for the wave, so the sum of these groups is exactly the
/// residual the candidate score used.
fn push_width_one_groups(
    input: &WaveInput<'_, '_>,
    width_one: &WidthOneView<'_>,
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
        let mut mask = LaneMask::EMPTY;
        for &lane in chunk {
            lengths[lane] = 1;
            mask.set(lane);
        }
        groups.push(Group {
            kind: GroupKind::WidthOne,
            surplus: 1.,
            shape: Some(price.shape as usize),
            mask,
            lengths,
            probe: false,
            #[cfg(test)]
            expected_tokens: chunk.len() as f64,
            #[cfg(test)]
            duration_us: Some(price.micros.get()),
        });
        at += step;
    }
    Some(())
}

#[allow(clippy::too_many_arguments)]
fn build_groups_into(
    input: &WaveInput<'_, '_>,
    stats: Stats,
    width_one: &WidthOneView<'_>,
    candidate: Candidate,
    scratch: &mut Scratch<'_>,
    lane_scratch: &mut [usize],
    assigned: &mut [bool],
    covered: &mut [u8],
) -> Option<Vec<Group>> {
    let n = input.lanes.len();
    let mut groups = Vec::new();
    assigned[..n].fill(false);
    match candidate {
        Candidate::Dense => {
            let micros = dense_us(input, n)?;
            for (idx, slot) in lane_scratch[..n].iter_mut().enumerate() {
                *slot = idx;
            }
            push_dense_group(&lane_scratch[..n], Some(micros), &mut groups, n);
            assigned[..n].fill(true);
        }
        Candidate::Residual => {
            let dense = stats.dense_only;
            if dense > 0 {
                let mut dense_len = 0usize;
                for (position, lane) in input.lanes.iter().enumerate() {
                    if !lane.width_one && !lane.speculable {
                        lane_scratch[dense_len] = position;
                        dense_len += 1;
                        assigned[position] = true;
                    }
                }
                if dense_len != dense {
                    return None;
                }
                push_dense_group(
                    &lane_scratch[..dense_len],
                    Some(dense_us(input, dense)?),
                    &mut groups,
                    n,
                );
            }
            let mut cont_len = 0usize;
            for (position, &is_assigned) in assigned[..n].iter().enumerate() {
                if !is_assigned {
                    lane_scratch[cont_len] = position;
                    cont_len += 1;
                }
            }
            if cont_len != stats.pinned + stats.spec_wide {
                return None;
            }
            push_width_one_groups(input, width_one, &lane_scratch[..cont_len], &mut groups)?;
            for &lane in &lane_scratch[..cont_len] {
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
            let spec_wide = ensure_packed_order(shape, input, stats.has_waiting_unforced, scratch);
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
                let mut dense_len = 0usize;
                for (position, lane) in input.lanes.iter().enumerate() {
                    if !lane.width_one && !lane.speculable {
                        lane_scratch[dense_len] = position;
                        dense_len += 1;
                        assigned[position] = true;
                    }
                }
                for &lane in &scratch.order[spec_wide - extra_dense..spec_wide] {
                    lane_scratch[dense_len] = lane;
                    dense_len += 1;
                    assigned[lane] = true;
                }
                if dense_len != dense {
                    return None;
                }
                push_dense_group(
                    &lane_scratch[..dense_len],
                    Some(dense_us(input, dense)?),
                    &mut groups,
                    n,
                );
            }
            let full = count / shape.batch;
            let remainder = count % shape.batch;
            for chunk in 0..full {
                let start = chunk * shape.batch;
                let end = start + shape.batch;
                push_packed_group_order_range(
                    primary,
                    shape,
                    input,
                    start..end,
                    scratch,
                    &mut groups,
                )?;
                for &lane in &scratch.order[start..end] {
                    assigned[lane] = true;
                }
            }
            if remainder > 0 {
                let start = full * shape.batch;
                push_packed_group_order_range(
                    primary,
                    shape,
                    input,
                    start..count,
                    scratch,
                    &mut groups,
                )?;
                for &lane in &scratch.order[start..count] {
                    assigned[lane] = true;
                }
            }
            // Every lane the round did not pack continues at width one.
            let mut cont_len = 0usize;
            for (position, &is_assigned) in assigned[..n].iter().enumerate() {
                if !is_assigned {
                    lane_scratch[cont_len] = position;
                    cont_len += 1;
                }
            }
            let expected = stats.pinned + (spec_wide - count - extra_dense);
            if cont_len != expected {
                return None;
            }
            push_width_one_groups(input, width_one, &lane_scratch[..cont_len], &mut groups)?;
            for &lane in &lane_scratch[..cont_len] {
                assigned[lane] = true;
            }
        }
    }

    covered[..n].fill(0);
    for group in &groups {
        for lane in group.mask.iter_ones() {
            if let Some(count) = covered.get_mut(lane) {
                *count += 1;
            } else {
                return None;
            }
        }
    }
    if covered[..n].iter().any(|&count| count != 1) {
        return None;
    }

    Some(groups)
}

#[cfg(test)]
struct WidthOne {
    max_single: usize,
    single: Vec<Option<WidthOnePrice>>,
    wall_raw: Vec<u64>,
    groups: Vec<u16>,
    step: Vec<u16>,
    plateau_right: Vec<usize>,
}

#[cfg(test)]
impl WidthOne {
    fn new(input: &WaveInput<'_, '_>, n: usize) -> Self {
        let slots = n + 1;
        let mut single = vec![None; slots];
        let mut wall_raw = vec![0u64; slots];
        let mut groups = vec![0u16; slots];
        let mut step = vec![0u16; slots];
        let mut plateau_right = vec![0usize; slots];
        let mut boundaries = vec![(0usize, 0u64); slots];
        let max_single = WidthOneView::fill(
            input,
            n,
            &mut single,
            &mut wall_raw,
            &mut groups,
            &mut step,
            &mut plateau_right,
            &mut boundaries,
        )
        .max_single;
        Self {
            max_single,
            single,
            wall_raw,
            groups,
            step,
            plateau_right,
        }
    }

    fn as_view(&self) -> WidthOneView<'_> {
        WidthOneView {
            max_single: self.max_single,
            single: &self.single,
            wall_raw: &self.wall_raw,
            groups: &self.groups,
            step: &self.step,
            plateau_right: &self.plateau_right,
        }
    }

    fn wall(&self, count: usize) -> Option<u64> {
        self.as_view().wall(count)
    }
}

#[cfg(test)]
fn build_groups(
    input: &WaveInput<'_, '_>,
    stats: Stats,
    width_one: &WidthOne,
    candidate: Candidate,
    scratch: &mut Scratch<'_>,
) -> Option<Vec<Group>> {
    let n = input.lanes.len();
    let mut lane_scratch = vec![0usize; n];
    let mut assigned = vec![false; n];
    let mut covered = vec![0u8; n];
    build_groups_into(
        input,
        stats,
        &width_one.as_view(),
        candidate,
        scratch,
        &mut lane_scratch,
        &mut assigned,
        &mut covered,
    )
}

#[cfg(test)]
#[path = "round_tests.rs"]
mod round_tests;

#[cfg(test)]
#[path = "round_ranked_tests.rs"]
mod ranked_parity_tests;
