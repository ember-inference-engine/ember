//! Bounded whole-wave per-round shape partition.
//!
//!
//! This module prices a **complete** partition of every live lane into ordered
//! launch groups — packed verification, width-one continuation and dense steps —
//! and ranks them by all-lane expected tokens over total serial microseconds.
//! The complete partition is the anti-starvation rule: every lane advances once
//! per round. Packed priority keeps the reference's decode-age term; width-one
//! groups carry the lanes a shape did not take, and lanes without a sidecar are
//! carried by the dense group the wave physically needs.
//!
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
//!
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
use std::cmp::Ordering;

#[cfg(test)]
use super::MAX_COHORT_SKIP_ROUNDS;

/// The widest wave this planner prices. Group masks are `u64`.
pub(crate) const MAX_WAVE_LANES: usize = 64;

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
    pub mask: u64,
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

#[derive(Clone, Copy, Default)]
struct Slot {
    /// IEEE-754 bit pattern of a clamped non-negative finite score in `[0.0, 1.0]`.
    /// For non-negative finite `f64` values (+0.0 included, never -0.0 or NaN),
    /// unsigned integer ordering matches `f64::total_cmp` exactly.
    score_bits: u64,
    /// `(depth << 8) | lane` tie-breaker (shallower depth first, then earlier lane).
    tie: u16,
}

impl Slot {
    const ZERO: Self = Self {
        score_bits: 0,
        tie: 0,
    };
}

struct ScratchBufs<'a> {
    forecast_power: &'a mut [f64],
    survival_power: &'a mut [f64],
    forecast_plain: &'a mut [f64],
    survival_plain: &'a mut [f64],
    slots: &'a mut [Slot],
    forecast_ranked: &'a mut [u16],
    survival_ranked: &'a mut [u16],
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
    depths: usize,
    total: usize,
    device_prefix: bool,
    f: impl FnOnce(&mut Scratch<'_>) -> R,
) -> R {
    let mut power_buf = [0.0f64; N];
    let mut plain_buf = [0.0f64; N];
    let mut slots = [Slot::ZERO; N];
    let mut ranked_buf = [0u16; N];
    let bufs = if device_prefix {
        ScratchBufs {
            forecast_power: &mut power_buf[..total],
            survival_power: &mut [],
            forecast_plain: &mut plain_buf[..total],
            survival_plain: &mut [],
            slots: &mut slots[..total],
            forecast_ranked: &mut ranked_buf[..total],
            survival_ranked: &mut [],
        }
    } else {
        ScratchBufs {
            forecast_power: &mut [],
            survival_power: &mut power_buf[..total],
            forecast_plain: &mut [],
            survival_plain: &mut plain_buf[..total],
            slots: &mut slots[..total],
            forecast_ranked: &mut [],
            survival_ranked: &mut ranked_buf[..total],
        }
    };
    let mut scratch = Scratch::from_bufs(input, depths, bufs);
    f(&mut scratch)
}

#[inline(never)]
fn with_dual_family_stack<const N: usize, R>(
    input: &WaveInput<'_, '_>,
    depths: usize,
    total: usize,
    f: impl FnOnce(&mut Scratch<'_>) -> R,
) -> R {
    let mut forecast_power = [0.0f64; N];
    let mut survival_power = [0.0f64; N];
    let mut forecast_plain = [0.0f64; N];
    let mut survival_plain = [0.0f64; N];
    let mut slots = [Slot::ZERO; N];
    let mut forecast_ranked = [0u16; N];
    let mut survival_ranked = [0u16; N];
    let mut scratch = Scratch::from_bufs(
        input,
        depths,
        ScratchBufs {
            forecast_power: &mut forecast_power[..total],
            survival_power: &mut survival_power[..total],
            forecast_plain: &mut forecast_plain[..total],
            survival_plain: &mut survival_plain[..total],
            slots: &mut slots[..total],
            forecast_ranked: &mut forecast_ranked[..total],
            survival_ranked: &mut survival_ranked[..total],
        },
    );
    f(&mut scratch)
}

fn with_scratch<R>(input: &WaveInput<'_, '_>, f: impl FnOnce(&mut Scratch<'_>) -> R) -> R {
    let (need_forecast, need_survival) = needed_families(input);
    let depths = if need_forecast || need_survival {
        max_depths(input)
    } else {
        0
    };
    let total = input.lanes.len().min(MAX_WAVE_LANES) * depths;
    if total == 0 {
        let mut scratch = Scratch::from_bufs(
            input,
            depths,
            ScratchBufs {
                forecast_power: &mut [],
                survival_power: &mut [],
                forecast_plain: &mut [],
                survival_plain: &mut [],
                slots: &mut [],
                forecast_ranked: &mut [],
                survival_ranked: &mut [],
            },
        );
        return f(&mut scratch);
    }
    if need_forecast != need_survival {
        let dev = need_forecast;
        if total <= 64 {
            with_single_family_stack::<64, R>(input, depths, total, dev, f)
        } else if total <= 128 {
            with_single_family_stack::<128, R>(input, depths, total, dev, f)
        } else if total <= 256 {
            with_single_family_stack::<256, R>(input, depths, total, dev, f)
        } else if total <= 448 {
            with_single_family_stack::<448, R>(input, depths, total, dev, f)
        } else {
            let mut power_buf = vec![0.0f64; total];
            let mut plain_buf = vec![0.0f64; total];
            let mut slots = vec![Slot::ZERO; total];
            let mut ranked_buf = vec![0u16; total];
            let bufs = if dev {
                ScratchBufs {
                    forecast_power: &mut power_buf,
                    survival_power: &mut [],
                    forecast_plain: &mut plain_buf,
                    survival_plain: &mut [],
                    slots: &mut slots,
                    forecast_ranked: &mut ranked_buf,
                    survival_ranked: &mut [],
                }
            } else {
                ScratchBufs {
                    forecast_power: &mut [],
                    survival_power: &mut power_buf,
                    forecast_plain: &mut [],
                    survival_plain: &mut plain_buf,
                    slots: &mut slots,
                    forecast_ranked: &mut [],
                    survival_ranked: &mut ranked_buf,
                }
            };
            let mut scratch = Scratch::from_bufs(input, depths, bufs);
            f(&mut scratch)
        }
    } else if total <= 64 {
        with_dual_family_stack::<64, R>(input, depths, total, f)
    } else if total <= 128 {
        with_dual_family_stack::<128, R>(input, depths, total, f)
    } else if total <= 256 {
        with_dual_family_stack::<256, R>(input, depths, total, f)
    } else if total <= 448 {
        with_dual_family_stack::<448, R>(input, depths, total, f)
    } else {
        let mut forecast_power = vec![0.0f64; total];
        let mut survival_power = vec![0.0f64; total];
        let mut forecast_plain = vec![0.0f64; total];
        let mut survival_plain = vec![0.0f64; total];
        let mut slots = vec![Slot::ZERO; total];
        let mut forecast_ranked = vec![0u16; total];
        let mut survival_ranked = vec![0u16; total];
        let mut scratch = Scratch::from_bufs(
            input,
            depths,
            ScratchBufs {
                forecast_power: &mut forecast_power,
                survival_power: &mut survival_power,
                forecast_plain: &mut forecast_plain,
                survival_plain: &mut survival_plain,
                slots: &mut slots,
                forecast_ranked: &mut forecast_ranked,
                survival_ranked: &mut survival_ranked,
            },
        );
        f(&mut scratch)
    }
}

/// Per-wave precomputation. Powered values, plain prefix sums and lazy
/// per-family sorted `(lane, depth)` rankings are computed once per wave, so
/// no candidate loop calls `powf`, re-sums a plain curve, or re-sorts slots.
struct Scratch<'a> {
    surplus: f64,
    lane_count: usize,
    depths: usize,
    priced: [usize; MAX_WAVE_LANES],
    order: [usize; MAX_WAVE_LANES],
    value: [f64; MAX_WAVE_LANES],
    forecast_power: &'a mut [f64],
    survival_power: &'a mut [f64],
    /// Cumulative left-to-right sums of clamped plain probabilities per lane.
    forecast_plain: &'a mut [f64],
    survival_plain: &'a mut [f64],
    slots: &'a mut [Slot],
    /// Lazily sorted `(lane | (depth << 8))` order for each curve family.
    forecast_ranked: &'a mut [u16],
    survival_ranked: &'a mut [u16],
    forecast_ranked_ready: bool,
    survival_ranked_ready: bool,
}

impl<'a> Scratch<'a> {
    fn from_bufs(input: &WaveInput<'_, '_>, depths: usize, bufs: ScratchBufs<'a>) -> Self {
        let lane_count = input.lanes.len().min(MAX_WAVE_LANES);
        let scratch = Self {
            surplus: 1.,
            lane_count,
            depths,
            priced: [0; MAX_WAVE_LANES],
            order: [0; MAX_WAVE_LANES],
            value: [0.0; MAX_WAVE_LANES],
            forecast_power: bufs.forecast_power,
            survival_power: bufs.survival_power,
            forecast_plain: bufs.forecast_plain,
            survival_plain: bufs.survival_plain,
            slots: bufs.slots,
            forecast_ranked: bufs.forecast_ranked,
            survival_ranked: bufs.survival_ranked,
            forecast_ranked_ready: false,
            survival_ranked_ready: false,
        };
        fn fill_family(
            lanes: &[WaveLane<'_>],
            depths: usize,
            alpha: f64,
            device_prefix: bool,
            plain_out: &mut [f64],
            power_out: &mut [f64],
        ) {
            if alpha == 1.0 {
                for (position, lane) in lanes.iter().enumerate() {
                    let src = if device_prefix {
                        lane.forecast
                    } else {
                        lane.survival
                    };
                    let base = position * depths;
                    let mut sum = 0.0;
                    for depth in 0..depths {
                        let prob = clamp_probability(src.get(depth).copied().unwrap_or(0.0));
                        sum += prob;
                        plain_out[base + depth] = sum;
                        power_out[base + depth] = prob;
                    }
                }
            } else if alpha == 0.0 {
                for (position, lane) in lanes.iter().enumerate() {
                    let src = if device_prefix {
                        lane.forecast
                    } else {
                        lane.survival
                    };
                    let base = position * depths;
                    let mut sum = 0.0;
                    for depth in 0..depths {
                        let prob = clamp_probability(src.get(depth).copied().unwrap_or(0.0));
                        sum += prob;
                        plain_out[base + depth] = sum;
                        power_out[base + depth] = if prob <= 0.0 { 0.0 } else { 1.0 };
                    }
                }
            } else {
                for (position, lane) in lanes.iter().enumerate() {
                    let src = if device_prefix {
                        lane.forecast
                    } else {
                        lane.survival
                    };
                    let base = position * depths;
                    let mut sum = 0.0;
                    for depth in 0..depths {
                        let prob = clamp_probability(src.get(depth).copied().unwrap_or(0.0));
                        sum += prob;
                        plain_out[base + depth] = sum;
                        power_out[base + depth] = power(prob, alpha);
                    }
                }
            }
        }
        let active_lanes = &input.lanes[..lane_count];
        if !scratch.forecast_plain.is_empty() {
            fill_family(
                active_lanes,
                depths,
                input.alpha,
                true,
                scratch.forecast_plain,
                scratch.forecast_power,
            );
        }
        if !scratch.survival_plain.is_empty() {
            fill_family(
                active_lanes,
                depths,
                input.alpha,
                false,
                scratch.survival_plain,
                scratch.survival_power,
            );
        }
        scratch
    }

    fn ensure_ranked(&mut self, device_prefix: bool) {
        if if device_prefix {
            self.forecast_ranked_ready
        } else {
            self.survival_ranked_ready
        } {
            return;
        }
        let depths = self.depths;
        let total = self.lane_count * depths;
        let power_buf: &[f64] = if device_prefix {
            self.forecast_power
        } else {
            self.survival_power
        };
        let mut cursor = 0usize;
        for lane in 0..self.lane_count {
            let base = lane * depths;
            for depth in 0..depths {
                self.slots[cursor] = Slot {
                    score_bits: power_buf[base + depth].to_bits(),
                    tie: ((depth as u16) << 8) | (lane as u16),
                };
                cursor += 1;
            }
        }
        self.slots[..total].sort_unstable_by(|left, right| {
            right
                .score_bits
                .cmp(&left.score_bits)
                .then_with(|| left.tie.cmp(&right.tie))
        });
        let dest = if device_prefix {
            &mut self.forecast_ranked[..total]
        } else {
            &mut self.survival_ranked[..total]
        };
        for (dst, slot) in dest.iter_mut().zip(&self.slots[..total]) {
            *dst = slot.tie;
        }
        if device_prefix {
            self.forecast_ranked_ready = true;
        } else {
            self.survival_ranked_ready = true;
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

/// `probability ** alpha` for a clamped probability in `[0, 1]` and a finite
/// non-negative exponent. `0 ** 0` is defined as zero: a slot with no survival
/// is not made equal to a certain one when `alpha = 0`.
fn power(probability: f64, alpha: f64) -> f64 {
    if probability <= 0.0 {
        0.0
    } else if probability >= 1.0 || alpha == 0.0 {
        1.0
    } else if alpha == 1.0 {
        probability
    } else {
        probability.powf(alpha)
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

/// Price one packed group and leave `scratch.priced[lane]` holding the rows
/// that lane verifies.
fn fill_group(
    shape: &WaveShape,
    input: &WaveInput<'_, '_>,
    selected: &[usize],
    scratch: &mut Scratch<'_>,
) -> Option<f64> {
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
    let mut selected_mask = 0u64;
    let mut limits = [0u8; MAX_WAVE_LANES];
    let mut all_full_depth = true;
    let depths = scratch.depths;
    for &lane in selected {
        let ceiling = effective_ceiling(&lanes[lane], shape);
        if ceiling == 0 {
            return None;
        }
        scratch.priced[lane] = ceiling;
        let limit = ceiling.saturating_sub(1).min(depths);
        limits[lane] = limit as u8;
        all_full_depth &= limit >= depths;
        selected_mask |= 1u64 << lane;
        full_rows = full_rows.checked_add(ceiling)?;
    }
    if full_rows > shape.packed {
        // `rounds.rs:133-151`: every lane owns its pending row; the remaining
        // `P - lanes` rows go to the highest marginal `survival ** alpha`
        // positions. Equal scores prefer the shallower position, then the
        // earlier lane. Because that total order depends only on the wave's
        // curve family, filtering the pre-sorted family order by
        // `(selected_mask, limits)` produces the exact same sequence as
        // sorting `selected`'s slots from scratch.
        scratch.ensure_ranked(shape.device_prefix);
        for &lane in selected {
            scratch.priced[lane] = 1;
        }
        let mut remaining = shape.packed - selected.len();
        let ranked = if shape.device_prefix {
            &*scratch.forecast_ranked
        } else {
            &*scratch.survival_ranked
        };
        if all_full_depth && selected_mask.count_ones() as usize == scratch.lane_count {
            let take = remaining.min(ranked.len());
            for &packed in &ranked[..take] {
                scratch.priced[(packed & 0xFF) as usize] += 1;
            }
        } else if all_full_depth {
            for &packed in ranked {
                if remaining == 0 {
                    break;
                }
                let lane = (packed & 0xFF) as usize;
                // Branchless update eliminates ~50% data-dependent branch
                // mispredictions across partial cohorts of `ranked`.
                let hit = ((selected_mask >> lane) & 1) as usize;
                scratch.priced[lane] += hit;
                remaining -= hit;
            }
        } else {
            for &packed in ranked {
                if remaining == 0 {
                    break;
                }
                let lane = (packed & 0xFF) as usize;
                let hit = usize::from(
                    ((selected_mask >> lane) & 1) != 0 && ((packed >> 8) as u8) < limits[lane],
                );
                scratch.priced[lane] += hit;
                remaining -= hit;
            }
        }
    }
    let mut total = 0.0;
    for &lane in selected {
        total += plain_tokens(scratch, lane, shape.device_prefix, scratch.priced[lane]);
    }
    scratch.surplus = 1.;
    if shape.device_prefix && full_rows > shape.packed {
        if let Some(pricing) = input.pricing {
            let n = selected.len();
            let budget = shape.packed - n;
            scratch.surplus = pricing.factor(shape.drafts, n, budget, input.alpha);
            total = n as f64 + ((total - n as f64) * scratch.surplus).min(budget as f64);
        }
    }
    Some(total)
}

/// Sort the packable lanes for `shape` into `scratch.order`; return how many
/// there are. Forced lanes first, then the shape's own expected yield, then
/// admission order.
fn packed_order(shape: &WaveShape, input: &WaveInput<'_, '_>, scratch: &mut Scratch<'_>) -> usize {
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
    let alpha_one = input.alpha == 1.0;
    let mut count = 0usize;
    for (position, lane) in input.lanes.iter().enumerate() {
        if lane.width_one || !lane.speculable {
            continue;
        }
        value[position] = if lane.skipped >= input.force_after {
            f64::INFINITY
        } else {
            let ceiling = effective_ceiling(lane, shape);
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
    scratch: &mut Scratch<'_>,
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
    // A demotion is only offered for a graph the caller measured; a cold probe
    // and a price seeded from a neighbour keep every sidecar on the width-one
    // continuation. A seeded wall is an estimate, not evidence this shape's
    // own rows are cheaper than a sidecar.
    let variant = usize::from(
        !(measured(shape).is_some() && shape.seeded_from.is_none() && input.allow_dense_complement),
    );
    // An exploration candidate outranks every measured plan, so once one is
    // kept a measured shape cannot win; an unmeasured shape still competes on
    // tokens.
    if measured(shape).is_some() && best.as_ref().is_some_and(|(score, _)| score.exploration()) {
        return;
    }
    let full_cap = shape.packed.min(shape.width.saturating_mul(batch));
    let use_plain_upper = !shape.device_prefix || input.pricing.is_none();
    let mut plain_upper = [0.0f64; MAX_WAVE_LANES + 1];
    if use_plain_upper {
        let mut acc = 0.0;
        for i in 0..spec_wide {
            let lane = scratch.order[i];
            let ceiling = effective_ceiling(&input.lanes[lane], shape);
            acc += plain_tokens(scratch, lane, shape.device_prefix, ceiling);
            plain_upper[i + 1] = acc;
        }
    }
    for count in 1..=spec_wide {
        let groups = count.div_ceil(batch);
        let packed_wall = measured(shape).map(|micros| micros.saturating_mul(groups as u64));
        let unpacked = spec_wide - count;
        let Some(rest) = remainder.wall[variant][unpacked] else {
            continue;
        };
        let duration_us = packed_wall.map(|packed| packed.saturating_add(rest));
        // Each full packed launch yields at most `min(shape.packed, shape.width * batch)`
        // tokens (even with device-prefix surplus pricing, which clamps draft yield
        // to `shape.packed - g`), and without surplus pricing the sum of the
        // selected lanes' uncapped plain yields is also an exact upper bound. A
        // candidate whose strict upper-bound rate is already below the kept plan
        // cannot win.
        if let (Some((current, _)), Some(duration)) = (best.as_ref(), duration_us) {
            if !current.exploration() && duration > 0 {
                let full_groups = count / batch;
                let rem_lanes = count % batch;
                let rem_cap = if rem_lanes == 0 {
                    0
                } else {
                    shape.packed.min(shape.width.saturating_mul(rem_lanes))
                };
                let mut packed_upper =
                    (full_groups.saturating_mul(full_cap).saturating_add(rem_cap)) as f64;
                if use_plain_upper {
                    // +1e-6 guards against <1e-12 floating-point addition-order rounding.
                    packed_upper = packed_upper.min(plain_upper[count] + 1e-6);
                }
                let upper = (input.lanes.len() - count) as f64 + packed_upper;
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
            let Some(tokens) = fill_group(shape, input, &selected[..batch], scratch) else {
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
            let Some(tokens) = fill_group(shape, input, &selected[..remainder_lanes], scratch)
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

    with_scratch(input, |scratch| {
        for (primary, shape) in input.shapes.iter().enumerate() {
            consider_packed_shape(input, &remainder, primary, shape, scratch, &mut best);
        }

        let (_score, candidate) = best?;
        let groups = build_groups(input, stats, &width_one, candidate, scratch)?;
        Some(wave_plan(
            groups,
            _score,
            matches!(candidate, Candidate::Dense),
        ))
    })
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

/// Captured verification width, including each lane's pending token.
pub(crate) const C4_POLICY_WIDTH: usize = 8;

/// Further verification rows the C4 policy reserves, as a multiple of the live
/// lane count: four at a four-lane wave. This is budget arithmetic for `P`,
/// not a per-lane cap; `fill_group` allocates a host shape's rows by forecast.
const C4_POLICY_EXTRA_ROWS_PER_LANE: usize = 1;

/// Plan the capacity-based C4 fallback or trace baseline: a single full-wave
/// packed launch on the exact four-row, width-8 capture.
///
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
    let target = n + n * C4_POLICY_EXTRA_ROWS_PER_LANE;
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

/// Whether a captured shape is the exact four-row, width-8 C4 capture the
/// policy owns. A wider batch is padding for four lanes; another width is not
/// the observed C4 arm.
fn c4_shape_legal(shape: &WaveShape, live: usize, max_verification_tokens: usize) -> bool {
    shape.batch == C4_POLICY_LANES
        && shape.width == C4_POLICY_WIDTH
        && wide_shape_legal(shape, live, max_verification_tokens)
}

/// Order two legal C4 rungs. A rung that reserves at least `target` rows wins;
/// among those the smaller `P` wins, among short rungs the larger `P`. The
/// caller keeps the incumbent on an exact tie, so the earlier catalogue entry
/// wins.
fn compare_c4_rungs(left: &WaveShape, right: &WaveShape, target: usize) -> Ordering {
    let left_reserved = left.packed >= target;
    let right_reserved = right.packed >= target;
    left_reserved.cmp(&right_reserved).then_with(|| {
        if left_reserved {
            right.packed.cmp(&left.packed)
        } else {
            left.packed.cmp(&right.packed)
        }
    })
}

/// The package-gated wide family: one full-wave packed launch, or the actual
/// dense cover.
///
/// On the measured graph family and verifier, this deliberately does **not**
/// run [`plan_round`]'s complete-partition search: an unmeasured partition can
/// buy extra yield by spending the verification budget once per launch instead
/// of once for the wave.
///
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
        surplus: 1.,
        lengths,
        probe: false,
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
    scratch: &mut Scratch<'_>,
    groups: &mut Vec<Group>,
) -> Option<f64> {
    let tokens = fill_group(shape, input, selected, scratch)?;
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
        surplus: scratch.surplus,
        shape: Some(shape_index),
        mask,
        lengths,
        probe: measured(shape).is_none(),
        #[cfg(test)]
        expected_tokens: tokens,
        #[cfg(test)]
        duration_us: measured(shape),
    });
    Some(tokens)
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
            surplus: 1.,
            shape: Some(price.shape),
            mask,
            lengths,
            probe: false,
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
    scratch: &mut Scratch<'_>,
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

#[cfg(test)]
#[path = "round_tests.rs"]
mod round_tests;

#[cfg(test)]
mod ranked_parity_tests {
    use super::*;

    fn oracle_fill_group(
        shape: &WaveShape,
        input: &WaveInput<'_, '_>,
        selected: &[usize],
    ) -> Option<(Vec<usize>, f64)> {
        let depths = max_depths(input);
        let mut priced = vec![0usize; input.lanes.len()];
        let mut full_rows = 0usize;
        for &lane in selected {
            let ceiling = effective_ceiling(&input.lanes[lane], shape);
            if ceiling == 0 {
                return None;
            }
            priced[lane] = ceiling;
            full_rows += ceiling;
        }
        if full_rows > shape.packed {
            let mut slots = Vec::new();
            for &lane in selected {
                let ceiling = effective_ceiling(&input.lanes[lane], shape);
                let curve = if shape.device_prefix {
                    input.lanes[lane].forecast
                } else {
                    input.lanes[lane].survival
                };
                for depth in 0..ceiling.saturating_sub(1).min(depths) {
                    let p = clamp_probability(curve.get(depth).copied().unwrap_or(0.0));
                    let score = if p <= 0.0 {
                        0.0
                    } else if p >= 1.0 {
                        1.0
                    } else {
                        p.powf(input.alpha)
                    };
                    slots.push((score, depth as u8, lane as u8));
                }
            }
            slots.sort_unstable_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            for &lane in selected {
                priced[lane] = 1;
            }
            let remaining = (shape.packed - selected.len()).min(slots.len());
            for &(_, _, lane) in &slots[..remaining] {
                priced[lane as usize] += 1;
            }
        }
        let mut total = 0.0;
        for &lane in selected {
            let len = priced[lane];
            if len > 0 {
                let curve = if shape.device_prefix {
                    input.lanes[lane].forecast
                } else {
                    input.lanes[lane].survival
                };
                let sum: f64 = (0..len.saturating_sub(1).min(depths))
                    .map(|d| clamp_probability(curve.get(d).copied().unwrap_or(0.0)))
                    .sum();
                total += 1.0 + sum;
            }
        }
        Some((priced, total))
    }

    #[test]
    fn pre_sorted_fill_group_matches_per_group_sort_oracle_bit_exact() {
        let mut rng: u64 = 0x517C_C1B7_2722_0A95;
        let mut next_u64 = || {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            rng
        };

        for seed in 0..32usize {
            let n = 2 + (seed % 20);
            let mut f_curves = Vec::with_capacity(n);
            let mut s_curves = Vec::with_capacity(n);
            for _ in 0..n {
                // Intentionally include non-monotone entries, 0.0, 1.0, and ties.
                let mut fc = [0.0f64; 7];
                let mut sc = [0.0f64; 7];
                for d in 0..7 {
                    let pick = next_u64() % 10;
                    fc[d] = match pick {
                        0 => 0.0,
                        1 => 1.0,
                        2 | 3 => 0.5,
                        _ => (pick as f64) * 0.1,
                    };
                    let pick2 = next_u64() % 10;
                    sc[d] = match pick2 {
                        0 => 0.0,
                        1 => 1.0,
                        2 | 3 => 0.4,
                        _ => (pick2 as f64) * 0.1,
                    };
                }
                f_curves.push(fc);
                s_curves.push(sc);
            }
            let wave_lanes: Vec<WaveLane<'_>> = (0..n)
                .map(|i| WaveLane {
                    ceiling: 1 + (i % 8),
                    forecast: &f_curves[i],
                    survival: &s_curves[i],
                    skipped: 0,
                    width_one: false,
                    speculable: true,
                })
                .collect();
            let shapes = [
                WaveShape {
                    batch: n,
                    width: 8,
                    drafts: 7,
                    packed: n + (n / 2).max(1),
                    device_prefix: true,
                    measured_us: Some(1000),
                    samples: 8,
                    seeded_from: None,
                },
                WaveShape {
                    batch: n,
                    width: 6,
                    drafts: 5,
                    packed: n + n,
                    device_prefix: false,
                    measured_us: Some(1200),
                    samples: 8,
                    seeded_from: None,
                },
            ];
            let dense_us = vec![None; n + 1];
            for alpha in [0.0, 0.7, 1.0, 1.5] {
                let input = WaveInput {
                    pricing: None,
                    lanes: &wave_lanes,
                    shapes: &shapes,
                    dense_us: &dense_us,
                    allow_dense_complement: false,
                    alpha,
                    output_token_value: 64.0,
                    decode_age_price: 0.1,
                    force_after: 4,
                };
                with_scratch(&input, |scratch| {
                    for shape in &shapes {
                        for count in 1..=n {
                            let selected: Vec<usize> = (0..count).collect();
                            let got = fill_group(shape, &input, &selected, scratch);
                            let exp = oracle_fill_group(shape, &input, &selected);
                            match (got, exp) {
                                (Some(got_tok), Some((exp_priced, exp_tok))) => {
                                    for &lane in &selected {
                                        assert_eq!(
                                            scratch.priced[lane], exp_priced[lane],
                                            "seed={seed} alpha={alpha} dev={} count={count} lane={lane}",
                                            shape.device_prefix
                                        );
                                    }
                                    assert_eq!(
                                        got_tok.to_bits(),
                                        exp_tok.to_bits(),
                                        "seed={seed} alpha={alpha} dev={} count={count}",
                                        shape.device_prefix
                                    );
                                }
                                (None, None) => {}
                                _ => panic!("presence mismatch at seed={seed} alpha={alpha}"),
                            }
                        }
                    }
                });
            }
        }
    }

    #[test]
    fn single_family_scratch_matches_oracle_across_batch_tiers() {
        for n in [8usize, 16, 32, 64] {
            let curves: Vec<[f64; 7]> = (0..n)
                .map(|i| {
                    let base = 0.25 + 0.65 * ((i * 7 + 3) % n) as f64 / n as f64;
                    let mut c = [0.0; 7];
                    let mut p = base;
                    for slot in &mut c {
                        *slot = p;
                        p *= 0.88;
                    }
                    c
                })
                .collect();
            let survs: Vec<[f64; 7]> = (0..n)
                .map(|i| {
                    let base = 0.20 + 0.70 * ((i * 11 + 5) % n) as f64 / n as f64;
                    let mut c = [0.0; 7];
                    let mut p = base;
                    for slot in &mut c {
                        *slot = p;
                        p *= 0.85;
                    }
                    c
                })
                .collect();
            let wave_lanes: Vec<WaveLane<'_>> = (0..n)
                .map(|i| WaveLane {
                    ceiling: 2 + (i % 7),
                    forecast: &curves[i],
                    survival: &survs[i],
                    skipped: (i % 3) as u32,
                    width_one: false,
                    speculable: true,
                })
                .collect();
            let dense_us = vec![None; n + 1];
            let selected: Vec<usize> = (0..n).collect();
            for device_prefix in [true, false] {
                let shapes = [WaveShape {
                    batch: n,
                    width: 8,
                    drafts: 7,
                    packed: n * 3,
                    device_prefix,
                    measured_us: Some(1500),
                    samples: 8,
                    seeded_from: None,
                }];
                for alpha in [0.0, 0.7, 1.0, 1.5] {
                    let input = WaveInput {
                        pricing: None,
                        lanes: &wave_lanes,
                        shapes: &shapes,
                        dense_us: &dense_us,
                        allow_dense_complement: false,
                        alpha,
                        output_token_value: 64.0,
                        decode_age_price: 0.1,
                        force_after: 4,
                    };
                    with_scratch(&input, |scratch| {
                        let got = fill_group(&shapes[0], &input, &selected, scratch);
                        let exp = oracle_fill_group(&shapes[0], &input, &selected);
                        match (got, exp) {
                            (Some(got_tok), Some((exp_priced, exp_tok))) => {
                                for &lane in &selected {
                                    assert_eq!(scratch.priced[lane], exp_priced[lane]);
                                }
                                assert_eq!(got_tok.to_bits(), exp_tok.to_bits());
                            }
                            (None, None) => {}
                            _ => panic!("mismatch n={n} dev={device_prefix} alpha={alpha}"),
                        }
                    });
                }
            }
        }
    }
}
