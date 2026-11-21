//! Acceptance-adaptive verification width for the one-lane MTP chooser.
//!
//! At depth `k`, a round is a trial only if it offered at least `k` drafts
//! and accepted the preceding `k - 1`. A rejection is a failure at that depth;
//! depths after it were not tried. An entirely accepted short offer stops
//! without a failure. Multiplying the conditional probabilities estimates
//! prefix survival without treating a censored tail as rejected.
//!
//! The chooser is a model over that curve and the boot's measured round time
//! per width, not a per-rung rate sample:
//!
//! ```text
//! E[emitted | w] = 1 + sum_{k=1..w-1} P(accepted >= k)
//! score(w) = E[emitted | w] / T(w)
//! ```
//!
//! Each conditional starts at one success in two trials. Both that prior and
//! the observations decay on subsequent trials at that depth. `T(w)` is the
//! mean wall per steady launch at the physical rung: long rounds cost client
//! time too. A budget-trimmed round still pays that graph's wall.
//!
//! Both directions use the same near-tie margin. Exploration is explicit:
//! the incumbent is the rung the score chose, not the last round served.
//! When the depth above the incumbent has not
//! been observed for [`WIDTH_RECENSOR_ROUNDS`], one probe round at the widest
//! built width re-measures every censored depth at once; that is one round per
//! period, so a narrow cell keeps the narrow rung on eight of every nine
//! rounds instead of walking the ladder.

/// ABI 5/6's largest verification width.
pub const MAX_WIDTH: usize = 8;

/// Sixteen reached trials at equilibrium. A run of 40 rejections at the
/// first draft leaves <8% of the old evidence, so a high-acceptance boot
/// can still move narrow within a request.
const SURVIVAL_DECAY: f32 = 15.0 / 16.0;

/// Require the same small advantage in either direction. Wide probes
/// already refresh the tail; a permanent extra hurdle for narrowing can
/// retain a slower graph even with arbitrarily good measurements.
const WIDTH_SWITCH_MARGIN: f32 = 0.005;

/// Rounds after which a depth above the incumbent is re-observed by one probe
/// round at the widest built width. A narrow incumbent only observes the
/// depths it offers; the depths above it are censored, and a regime change can
/// raise them while the narrow round still accepts everything it sees. A wide
/// probe updates every censored depth in one round, so a narrow cell pays one
/// wide round per period and keeps its narrow rung on the other seven; the
/// period bounds the recovery after a content switch without walking the
/// ladder one rung at a time.
pub const WIDTH_RECENSOR_ROUNDS: u64 = 8;

/// Rounds each built width is given before its mean prices a decision. This
/// is the old chooser's three-round probe, kept for **cost only**: a single
/// sample is one noisy round, and a two-point fit mis-prices the middle rungs
/// by more than the score gaps (the DSV41 ladder's w3/w4 are 5.6 % apart, and a
/// line through w3 and w8 puts w4 2.2 % high). The acceptance estimate still
/// updates from every round; no rung is re-sampled per request.
///
/// The sweep is bounded at `3 * built widths` rounds — 21 for the seven-rung
/// DSV41 ladder — and runs once per boot, not once per request. It spends
/// three rounds at the widest rung before it prices the others. At the P8
/// arm's post-sweep per-rung p50 those
/// rounds cost 228.6 ms and emit 71.3 tokens on the same comment's acceptance
/// table: 311.9 tok/s, against 259.6 tok/s at a width-3 steady cell and 350.5
/// tok/s at width 8. On a 512-token reply that is 2.3 % **faster** than
/// serving the whole cell at width 3 (the sweep's wide rounds emit more per
/// millisecond) and 1.7 % slower than serving it at width 8, so the boot does
/// not seed this table from the plan's rung costs: the sweep is inside a few
/// percent, and its rounds are the measurement the controller needs.
pub const WIDTH_COST_CALIBRATION_SAMPLES: usize = 3;

/// Why the controller chose a width, for the trace line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WidthReason {
    /// The first round after the boot's cost calibration: measure the whole
    /// acceptance curve at the widest built width.
    StartWide,
    /// One of the boot's three cost samples per built width.
    CostCalibration,
    /// The depth above the incumbent was stale; probe the widest built rung.
    Recensor,
    /// The incumbent's score is within the hysteresis margin of the best.
    Hysteresis,
    /// The incumbent is still the highest-scoring width.
    Incumbent,
    /// A different width scored above the incumbent by the margin.
    Score,
}

impl WidthReason {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::StartWide => "start-wide",
            Self::CostCalibration => "cost-calibration",
            Self::Recensor => "recensor",
            Self::Hysteresis => "hysteresis",
            Self::Incumbent => "incumbent",
            Self::Score => "score",
        }
    }
}

/// One chosen width and the estimate that produced it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WidthChoice {
    /// Verification width in target tokens (`offered + 1`).
    pub width: usize,
    /// Expected emitted tokens for this round.
    pub expected: f32,
    /// `expected / T(width)` in tokens per microsecond, scaled to tok/s.
    pub score: f32,
    pub reason: WidthReason,
}

/// Decayed successes and trials conditional on reaching this draft.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Survival {
    survived: f32,
    observed: f32,
}

/// All steady one-lane wall time at one physical rung since boot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CostWindow {
    micros: u64,
    samples: usize,
}

impl CostWindow {
    fn push(&mut self, micros: u64) {
        self.micros = self.micros.saturating_add(micros.max(1));
        self.samples = self.samples.saturating_add(1);
    }

    fn mean(&self) -> Option<f64> {
        (self.samples != 0).then(|| self.micros as f64 / self.samples as f64)
    }
}

/// The one-lane chooser's acceptance estimate and width choice.
///
/// The state is per serving lane/session: at C1 the whole process is one
/// speculating lane, and the struct rides the leader's [`RoundCosts`] table
/// into every step plan. A cohort of two or more lanes stays on the row-priced
/// allocation and never updates this state.
///
/// [`RoundCosts`]: crate::mtp_serve::RoundCosts
#[derive(Clone, Debug, PartialEq)]
pub struct WidthController {
    /// `survival[k]` is depth `k`, the `k`-th draft after the pending token.
    survival: [Survival; MAX_WIDTH + 1],
    /// The round index at which depth `k` was last observed; `None` until one
    /// round offered it. Index 0 is unused.
    last_observed: [Option<u64>; MAX_WIDTH + 1],
    /// Whole-round wall time per width, index 0 unused.
    costs: [CostWindow; MAX_WIDTH + 1],
    rounds: u64,
    /// The width the score chose and the hysteresis holds. It is not the last
    /// served width: a calibration or recensor probe must not take the cell
    /// from the rung the model is actually choosing.
    incumbent: Option<usize>,
}

impl Default for WidthController {
    fn default() -> Self {
        Self::new()
    }
}

impl WidthController {
    #[must_use]
    pub fn new() -> Self {
        Self {
            survival: [Survival {
                survived: 1.0,
                observed: 2.0,
            }; MAX_WIDTH + 1],
            last_observed: [None; MAX_WIDTH + 1],
            costs: [CostWindow::default(); MAX_WIDTH + 1],
            rounds: 0,
            incumbent: None,
        }
    }

    /// Book the launch to its paid width and the acceptance to the actual offer.
    ///
    /// A round that lands a width's first
    /// [`WIDTH_COST_CALIBRATION_SAMPLES`] samples is exploration, so its
    /// best score becomes the incumbent outright. A steady round only moves
    /// the incumbent through the same margin [`Self::choose_extents`]
    /// applies, which is what keeps a recensor probe from taking the cell.
    pub fn observe(&mut self, width: usize, offered: usize, accepted: usize, micros: u64) {
        if !(1..=MAX_WIDTH).contains(&width) {
            return;
        }
        let calibrating = self.cost_samples(width) < WIDTH_COST_CALIBRATION_SAMPLES;
        self.rounds = self.rounds.saturating_add(1);
        self.costs[width].push(micros);
        let offered = offered.min(width - 1);
        let accepted = accepted.min(offered);
        self.last_observed[1..1 + offered].fill(Some(self.rounds));
        for depth in 1..=offered.min(accepted + 1) {
            let estimate = &mut self.survival[depth];
            estimate.survived = estimate.survived * SURVIVAL_DECAY + f32::from(depth <= accepted);
            estimate.observed = estimate.observed * SURVIVAL_DECAY + 1.0;
        }
        self.settle_incumbent(calibrating);
    }

    /// Follow the measured score with the hysteresis margin, or take the
    /// sweep's winner outright while a width is still being calibrated.
    fn settle_incumbent(&mut self, calibrating: bool) {
        let Some(best) = self.best_measured() else {
            return;
        };
        let Some(current) = self.incumbent.filter(|width| self.cost(*width).is_some()) else {
            self.incumbent = Some(best.width);
            return;
        };
        if calibrating || best.width == current {
            self.incumbent = Some(best.width);
            return;
        }
        let Some(current_choice) = self.choice(current, WidthReason::Incumbent) else {
            return;
        };
        if best.score > current_choice.score * (1.0 + WIDTH_SWITCH_MARGIN) {
            self.incumbent = Some(best.width);
        }
    }

    /// The best measured width, ignoring the start/calibration/probe policy.
    /// A width needs at least one cost sample to be a candidate; a fitted price
    /// is a fallback for scoring, not evidence that the width ran.
    fn best_measured(&self) -> Option<WidthChoice> {
        (1..=MAX_WIDTH)
            .filter(|width| self.cost_samples(*width) > 0)
            .filter_map(|width| self.choice(width, WidthReason::Score))
            .max_by(|left, right| {
                left.score
                    .total_cmp(&right.score)
                    .then_with(|| left.expected.total_cmp(&right.expected))
                    .then_with(|| left.width.cmp(&right.width))
            })
    }

    /// Committed rounds this controller has observed.
    #[must_use]
    pub fn rounds(&self) -> u64 {
        self.rounds
    }

    /// The width the score chose and the hysteresis holds.
    ///
    /// This is the rung the model would serve next, not the last width a
    /// probe ran: calibration, start-wide and recensor rounds deliberately run
    /// other widths and must not move the cell. `None` until the first round
    /// has priced a width.
    #[must_use]
    pub fn chosen(&self) -> Option<usize> {
        self.incumbent
    }

    #[cfg(test)]
    pub fn probability(&self, depth: usize) -> f32 {
        self.curve().get(depth).copied().unwrap_or(0.0)
    }

    /// The monotone cumulative survival curve, index 0 = 1.0.
    #[must_use]
    pub fn curve(&self) -> [f32; MAX_WIDTH + 1] {
        let mut curve = [0.0f32; MAX_WIDTH + 1];
        curve[0] = 1.0;
        let mut bound = 1.0f32;
        for (depth, slot) in curve.iter_mut().enumerate().skip(1) {
            bound *= self.survival[depth].survived / self.survival[depth].observed;
            *slot = bound;
        }
        curve
    }

    /// Expected emitted tokens from a `width`-token round:
    /// `1 + sum_{k=1..width-1} P(accepted >= k)`. The first token is the
    /// pending target input, which the round always emits.
    #[must_use]
    pub fn expected(&self, width: usize) -> f32 {
        if width == 0 {
            return 0.0;
        }
        let curve = self.curve();
        1.0 + curve.iter().take(width).skip(1).sum::<f32>()
    }

    /// The mean round time at `width`, or `None` before that width
    /// has run.
    #[must_use]
    pub fn measured_cost(&self, width: usize) -> Option<f64> {
        self.costs.get(width)?.mean()
    }

    /// Steady launch samples at this physical rung.
    #[must_use]
    pub fn cost_samples(&self, width: usize) -> usize {
        self.costs.get(width).map_or(0, |window| window.samples)
    }

    /// Widths with at least one measured round.
    #[cfg(test)]
    #[must_use]
    pub fn measured_widths(&self) -> usize {
        self.costs
            .iter()
            .skip(1)
            .filter(|window| window.samples != 0)
            .count()
    }

    /// `T(width)`: the measured mean, or the straight-line fit through the
    /// measured widths when this one has not run.
    #[must_use]
    pub fn cost(&self, width: usize) -> Option<f64> {
        if let Some(measured) = self.measured_cost(width) {
            return Some(measured);
        }
        let (intercept, slope) = self.cost_fit()?;
        Some((intercept + slope * width as f64).max(1.0))
    }

    /// Least-squares `T(w) = a + b*w` over the measured widths. A negative
    /// slope is noise (a wider round cannot be cheaper than a narrower one),
    /// so it is clamped flat at the mean.
    fn cost_fit(&self) -> Option<(f64, f64)> {
        let (mut count, mut sum_x, mut sum_y, mut sum_xy, mut sum_xx) = (0., 0., 0., 0., 0.);
        for (width, cost) in self.costs.iter().enumerate().skip(1) {
            if let Some(y) = cost.mean() {
                let x = width as f64;
                count += 1.;
                sum_x += x;
                sum_y += y;
                sum_xy += x * y;
                sum_xx += x * x;
            }
        }
        if count < 2. {
            return None;
        }
        let denominator = count * sum_xx - sum_x * sum_x;
        if denominator.abs() < f64::EPSILON {
            return None;
        }
        let slope = (count * sum_xy - sum_x * sum_y) / denominator;
        let intercept = (sum_y - slope * sum_x) / count;
        if slope < 0.0 {
            return Some((sum_y / count, 0.0));
        }
        Some((intercept, slope))
    }

    /// Full-offer fixture for the width-only tests.
    #[cfg(test)]
    #[must_use]
    pub fn choose(&self, candidates: &[usize], fresh_request: bool) -> Option<WidthChoice> {
        let mut extents = [0; MAX_WIDTH + 1];
        for &width in candidates {
            if (1..=MAX_WIDTH).contains(&width) {
                extents[width] = width;
            }
        }
        self.choose_extents(&extents, fresh_request)
    }

    /// `extents[p]` is the available prefix including the pending position
    /// on physical graph `p`; zero means absent. A clipped prefix changes
    /// expected emissions, not the wall-time denominator.
    pub fn choose_extents(
        &self,
        extents: &[usize; MAX_WIDTH + 1],
        fresh_request: bool,
    ) -> Option<WidthChoice> {
        let widths = || (1..=MAX_WIDTH).filter(|&p| extents[p] != 0);
        let widest = widths().max_by_key(|&p| (extents[p], std::cmp::Reverse(p)))?;
        let choice_at = |p, reason| self.choice_at(p, extents[p], reason);

        // Calibrate the cost table once per boot: three rounds on every built
        // width, widest first. A wide round also observes the whole acceptance
        // curve, so the first three rounds are the cheapest information in the
        // cell. After this, a width's mean is a measured price and the chooser
        // never re-samples a rung just to price it.
        if let Some(width) = widths()
            .filter(|&p| extents[p] == p && self.cost_samples(p) < WIDTH_COST_CALIBRATION_SAMPLES)
            .max_by_key(|width| (std::cmp::Reverse(self.cost_samples(*width)), *width))
        {
            return choice_at(width, WidthReason::CostCalibration);
        }
        if fresh_request || self.rounds == 0 {
            return choice_at(widest, WidthReason::StartWide);
        }

        let incumbent = self
            .incumbent
            .filter(|&p| extents[p] != 0 && extents[p] == p)
            .or(Some(widest));
        if let Some(incumbent) = incumbent {
            // The first depth above the incumbent is the one a narrow round
            // cannot observe. One wide probe re-measures it and every deeper
            // depth together; `settle_incumbent` refuses the probe as the
            // incumbent, so this spends one round per period, not a walk.
            let stale = self.last_observed[incumbent]
                .is_none_or(|round| self.rounds.saturating_sub(round) >= WIDTH_RECENSOR_ROUNDS);
            if stale && extents[incumbent] < extents[widest] {
                return choice_at(widest, WidthReason::Recensor);
            }
        }

        let mut best: Option<WidthChoice> = None;
        for width in widths() {
            let Some(choice) = choice_at(width, WidthReason::Score) else {
                continue;
            };
            let better = best.as_ref().is_none_or(|current| {
                choice
                    .score
                    .total_cmp(&current.score)
                    .then_with(|| choice.expected.total_cmp(&current.expected))
                    .then_with(|| choice.width.cmp(&current.width))
                    .is_gt()
            });
            if better {
                best = Some(choice);
            }
        }
        let best = best?;
        if Some(best.width) == incumbent {
            return Some(WidthChoice {
                reason: WidthReason::Incumbent,
                ..best
            });
        }
        if let Some(incumbent) = incumbent {
            if best.width != incumbent {
                if let Some(current) = choice_at(incumbent, WidthReason::Incumbent) {
                    if best.score <= current.score * (1.0 + WIDTH_SWITCH_MARGIN) {
                        return Some(WidthChoice {
                            reason: WidthReason::Hysteresis,
                            ..current
                        });
                    }
                }
            }
        }
        Some(best)
    }

    fn choice(&self, width: usize, reason: WidthReason) -> Option<WidthChoice> {
        self.choice_at(width, width, reason)
    }

    fn choice_at(&self, width: usize, extent: usize, reason: WidthReason) -> Option<WidthChoice> {
        if width == 0 || width > MAX_WIDTH {
            return None;
        }
        let expected = self.expected(extent);
        // A start-wide or calibration choice deliberately runs a width whose
        // cost this boot has not measured yet; its score is not used for the
        // decision, only the round that follows prices it.
        let score = self
            .cost(width)
            .map_or(0.0, |cost| f64::from(expected) * 1e6 / cost) as f32;
        Some(WidthChoice {
            width,
            expected,
            score,
            reason,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mtp_serve::{
        AcceptanceEstimate, ArmReason, DenseFallbackPolicy, RoundCosts, RoundKind, SpecArm,
        ARM_SPEC_MIN_ROUNDS, RATE_WINDOW, ROUND_COST_MIN_SAMPLES,
    };

    /// The P8 arm's own round p50 per rung:
    /// `AGENT WIDTH`, P8 arm post-sweep), microseconds.
    const AGENT_COSTS: [u64; 9] = [0, 0, 8_620, 9_412, 9_938, 11_024, 11_537, 12_515, 13_143];

    /// Seed the controller's cost windows from the P8 per-rung medians: the
    /// tests below exercise the score, not the boot calibration.
    fn seed_agent_costs(controller: &mut WidthController) {
        for (width, cost) in AGENT_COSTS.iter().enumerate().skip(2) {
            for _ in 0..WIDTH_COST_CALIBRATION_SAMPLES {
                controller.costs[width].push(*cost);
            }
        }
    }

    fn geometric_successes(rng: &mut u64, probability: f32, offered: usize) -> usize {
        let mut accepted = 0;
        for _ in 0..offered {
            *rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let draw = ((*rng >> 33) as f32) / (u32::MAX as f32 / 2.0);
            if draw < probability {
                accepted += 1;
            } else {
                break;
            }
        }
        accepted
    }

    fn run(
        controller: &mut WidthController,
        rng: &mut u64,
        rounds: usize,
        probability: impl Fn(usize) -> f32,
    ) -> Vec<(usize, usize)> {
        let mut served = Vec::new();
        for round in 0..rounds {
            let candidates: Vec<usize> = (2..=MAX_WIDTH).collect();
            let choice = controller
                .choose(&candidates, round == 0)
                .expect("the built widths are priceable");
            let accepted = geometric_successes(rng, probability(round), choice.width - 1);
            controller.observe(
                choice.width,
                choice.width - 1,
                accepted,
                AGENT_COSTS[choice.width],
            );
            served.push((choice.width, accepted));
        }
        served
    }

    #[test]
    fn a_cold_controller_starts_at_the_widest_built_width() {
        let controller = WidthController::new();
        let choice = controller.choose(&[2, 3, 4, 5, 6, 7, 8], true).unwrap();
        assert_eq!(choice.width, 8);
        assert_eq!(choice.reason, WidthReason::CostCalibration);
    }

    #[test]
    fn an_uncalibrated_lane_learns_the_paid_rung_and_prices_clipped_offers() {
        // Same prefix process on both boots: the seventh draft always fails.
        // A more expensive wide family moves the rate optimum from P7 to P5.
        for (surcharge, optimum) in [(0, 7), (12_000, 5)] {
            let mut c = WidthController::new();
            for round in 0..200 {
                let p = c.choose(&[3, 5, 7, 8], round == 0).unwrap().width;
                let wall = 8_000 + 500 * p as u64 + if p > 5 { surcharge } else { 0 };
                c.observe(p, p - 1, (p - 1).min(6), wall);
            }
            assert_eq!(c.chosen(), Some(optimum));
            let mut tail = [0; MAX_WIDTH + 1];
            tail[3] = 3;
            tail[7] = 3;
            let choice = c.choose_extents(&tail, false).unwrap();
            assert_eq!(
                choice.width, 3,
                "same available prefix: buy the cheaper graph"
            );
        }
    }

    #[test]
    fn the_boot_prices_every_width_once_widest_first() {
        let mut controller = WidthController::new();
        let candidates = [2, 3, 4, 5, 6, 7, 8];
        let mut order = Vec::new();
        for round in 0..WIDTH_COST_CALIBRATION_SAMPLES * candidates.len() {
            let choice = controller.choose(&candidates, round == 0).unwrap();
            assert_eq!(choice.reason, WidthReason::CostCalibration);
            order.push(choice.width);
            // Seven drafts accepted: every depth survives, so every width
            // prices its full extent.
            let offered = choice.width - 1;
            controller.observe(choice.width, offered, offered, AGENT_COSTS[choice.width]);
        }
        assert_eq!(
            order,
            vec![8, 7, 6, 5, 4, 3, 2, 8, 7, 6, 5, 4, 3, 2, 8, 7, 6, 5, 4, 3, 2]
        );
        for width in 2..=MAX_WIDTH {
            assert_eq!(
                controller.cost_samples(width),
                WIDTH_COST_CALIBRATION_SAMPLES
            );
            assert!(controller.measured_cost(width).is_some());
        }
    }

    #[test]
    fn a_geometric_process_settles_near_the_fixed_width_oracle() {
        let mut controller = WidthController::new();
        seed_agent_costs(&mut controller);
        let mut rng = 0x5eed_u64;
        let served = run(&mut controller, &mut rng, 400, |_| 0.6);
        // Expected emitted at p=0.6: width 4 is the best price at these costs.
        let late: Vec<usize> = served[100..].iter().map(|(width, _)| *width).collect();
        let mean = late.iter().sum::<usize>() as f64 / late.len() as f64;
        assert!(
            (3.0..=5.0).contains(&mean),
            "a p=0.6 geometric process should settle at 3-5, got {mean}"
        );
        let best = (2..=MAX_WIDTH)
            .max_by(|left, right| {
                let score = |width: usize| {
                    let expected: f64 =
                        1.0 + (1..width).map(|k| 0.6f64.powi(k as i32)).sum::<f64>();
                    expected / AGENT_COSTS[width] as f64
                };
                score(*left).total_cmp(&score(*right))
            })
            .unwrap();
        assert!(
            mean <= best as f64 + 1.0,
            "the settled width should be within one rung of the oracle {best}"
        );
        // Regret over the oracle width, in tok/s, is small.
        let rate = |width: usize| {
            let expected: f64 = 1.0 + (1..width).map(|k| 0.6f64.powi(k as i32)).sum::<f64>();
            expected * 1e6 / AGENT_COSTS[width] as f64
        };
        let oracle = rate(best);
        let served_rate = late.iter().map(|width| rate(*width)).sum::<f64>() / late.len() as f64;
        // The recensor probes are information the oracle does not pay for;
        // the geometric process is also the least favorable shape for the
        // fit-first cost model. The pin is that the controller stays in the
        // oracle's neighborhood, not that exploration is free.
        assert!(
            served_rate >= oracle * 0.93,
            "rate {served_rate} vs oracle {oracle}"
        );
    }

    #[test]
    fn a_bimodal_process_keeps_the_wide_round() {
        let mut controller = WidthController::new();
        seed_agent_costs(&mut controller);
        let mut rng = 0x1a2b_u64;
        let mut served = Vec::new();
        for round in 0..400 {
            let choice = controller
                .choose(&[2, 3, 4, 5, 6, 7, 8], round == 0)
                .unwrap();
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let draw = ((rng >> 33) as f32) / (u32::MAX as f32 / 2.0);
            // 55 % of rounds accept all seven drafts, 45 % accept none: the
            // P8 arm's bimodal histogram, sharpened.
            let accepted = if draw < 0.55 { 7 } else { 0 };
            controller.observe(
                choice.width,
                choice.width - 1,
                accepted.min(choice.width - 1),
                AGENT_COSTS[choice.width],
            );
            served.push(choice.width);
        }
        let wide = served[100..].iter().filter(|width| **width == 8).count();
        assert!(
            wide * 2 > served[100..].len(),
            "a bimodal high-acceptance process should stay wide, got {served:?}"
        );
    }

    #[test]
    fn a_regime_switch_falls_and_recovers_within_a_few_rounds() {
        let mut controller = WidthController::new();
        seed_agent_costs(&mut controller);
        let mut rng = 0x77aa_u64;
        let served = run(&mut controller, &mut rng, 300, |round| {
            if (100..200).contains(&round) {
                0.05
            } else {
                0.9
            }
        });
        // At p=0.9 geometric the fixed-width oracle is 6 (the last rung whose
        // expected tokens still pay its round time): "wide" means the oracle's
        // neighborhood, not necessarily 8.
        let high = &served[60..100];
        let high_mean =
            high.iter().map(|(width, _)| *width).sum::<usize>() as f64 / high.len() as f64;
        assert!(
            high_mean >= 5.0,
            "high acceptance should serve a wide rung, got mean {high_mean}: {high:?}"
        );
        let low = &served[100..200];
        let first_narrow = low.iter().position(|(width, _)| *width <= 4);
        assert!(
            first_narrow.is_some_and(|round| round <= 80),
            "the controller should fall to <=4 within 80 rounds, got {low:?}"
        );
        let recovered = &served[200..];
        let first_wide = recovered.iter().position(|(width, _)| *width >= 6);
        assert!(
            first_wide.is_some_and(|round| round <= 32),
            "the controller should recover to a wide rung within 32 rounds, got {recovered:?}"
        );
    }

    #[test]
    fn a_stale_depth_above_a_narrow_incumbent_forces_one_wide_round() {
        let mut controller = WidthController::new();
        seed_agent_costs(&mut controller);
        // Serve width 2 for exactly the staleness window, accepting one of
        // one: the narrow estimate is good, but depths 2..7 were last
        // observed at round 0 and are now stale.
        for _ in 0..WIDTH_RECENSOR_ROUNDS {
            controller.observe(2, 1, 1, AGENT_COSTS[2]);
        }
        let choice = controller.choose(&[2, 3, 4, 5, 6, 7, 8], false).unwrap();
        assert_eq!(
            choice.width, 8,
            "one wide probe re-measures every censored depth at once"
        );
        assert_eq!(choice.reason, WidthReason::Recensor);
        // The probe is not the incumbent: the next steady choice returns to
        // the narrow rung, and the refreshed depth 2 keeps it there for the
        // whole window. A next-rung walk would spend five rounds of every
        // thirteen wide instead of one of nine.
        controller.observe(8, 7, 1, AGENT_COSTS[8]);
        assert_eq!(
            controller.incumbent,
            Some(4),
            "the wide probe must not take the cell from the narrow rung"
        );
    }

    #[test]
    fn hysteresis_keeps_a_near_tie() {
        let mut controller = WidthController::new();
        seed_agent_costs(&mut controller);
        // One wide round establishes the depths above 2, then ten narrow
        // rounds stay inside the recensor window and leave a near tie.
        controller.observe(8, 7, 7, AGENT_COSTS[8]);
        for _ in 0..5 {
            controller.observe(3, 2, 1, AGENT_COSTS[3]);
        }
        let choice = controller.choose(&[2, 3, 4, 5, 6, 7, 8], false).unwrap();
        let best = (2..=8)
            .filter_map(|width| {
                controller
                    .cost(width)
                    .map(|cost| (width, f64::from(controller.expected(width)) * 1e6 / cost))
            })
            .max_by(|left, right| left.1.total_cmp(&right.1))
            .expect("the seeded ladder is priceable");
        // The margin can only keep the incumbent
        // (with the hysteresis reason) or name the exact best-scoring width;
        // it cannot return a third width on noise.
        assert!(
            choice.width == best.0
                || (Some(choice.width) == controller.incumbent
                    && choice.reason == WidthReason::Hysteresis),
            "kept the incumbent or named the best score; got {choice:?}, \
             incumbent {:?}, best {best:?}",
            controller.incumbent
        );
    }

    #[test]
    fn a_narrow_candidate_set_still_has_a_choice() {
        let controller = WidthController::new();
        let choice = controller.choose(&[4], true).unwrap();
        assert_eq!(choice.width, 4);
        assert_eq!(controller.choose(&[], true), None);
        assert_eq!(controller.choose(&[0, 9], true), None);
    }

    // The dense arm's speculative price is this controller's chosen-width
    // window, so its tests live beside the controller; `mtp_serve.rs` is at
    // its file-size ceiling.

    /// The arm prices the controller's post-calibration window at its chosen
    /// width, not the sweep that calibrated the ladder.
    #[test]
    fn the_arm_prices_the_controller_post_calibration_window() {
        let now = std::time::Instant::now();
        let mut costs = RoundCosts::new().with_width_controller(true);
        // The boot's three-round cost sweep at width 8: calibration, excluded.
        for _ in 0..WIDTH_COST_CALIBRATION_SAMPLES {
            costs.observe_committed_at(
                now,
                "packed-speculative1x8-drafts7-tokens8",
                13_143,
                1,
                7,
                7,
                RoundKind::Steady,
                1,
            );
        }
        assert_eq!(costs.width_estimate().chosen(), Some(8));
        assert!(
            costs.arm_spec_rate_at(now).is_none(),
            "the sweep's three rounds are not arm evidence"
        );
        // The real window at the chosen width.
        for _ in 0..ARM_SPEC_MIN_ROUNDS {
            costs.observe_committed_at(
                now,
                "packed-speculative1x8-drafts7-tokens8",
                13_143,
                7,
                7,
                7,
                RoundKind::Steady,
                1,
            );
        }
        let rate = costs
            .arm_spec_rate_at(now)
            .expect("the post-calibration window is measured");
        assert!(
            (f64::from(rate) - 7_000.0 / 13.143).abs() < 1.0,
            "{rate} tok/s"
        );
        // A probe at another width updates the width choice, not the arm
        // window.
        costs.observe_committed_at(
            now,
            "packed-speculative1x8-drafts7-tokens2",
            8_620,
            1,
            1,
            0,
            RoundKind::Steady,
            1,
        );
        assert_eq!(costs.width_estimate().chosen(), Some(8));
        assert!(
            (costs.arm_spec_rate_at(now).expect("still measured") - rate).abs() < 0.01,
            "a probe round at another width must not join the chosen window"
        );

        // A trimmed offer samples the paid graph, not a narrower graph.
        let mut trimmed = RoundCosts::new().with_width_controller(true);
        trimmed.observe_acceptance("packed-speculative1x8-drafts7-tokens8", 9_000, 2, 2);
        let estimate = trimmed.width_estimate();
        assert_eq!(estimate.measured_cost(8), Some(9_000.0));
        assert_eq!(estimate.measured_cost(3), None);
        assert_eq!(estimate.probability(3), estimate.probability(2) * 0.5);
    }

    /// The one-lane prior is the recorded C1 arm test's expected value.
    fn c1_expected() -> f32 {
        DenseFallbackPolicy::expected_emitted_for(1, 7, AcceptanceEstimate::official_prior())
            .expect("the official prior prices a seven-draft round")
    }

    /// Calibrate and then serve a full offer at the same physical rung.
    fn window_costs_at(
        now: std::time::Instant,
        width: usize,
        micros: u64,
        tokens: usize,
    ) -> RoundCosts {
        let mut costs = RoundCosts::new().with_width_controller(true);
        let graph = format!("packed-speculative1x8-drafts7-tokens{width}");
        for _ in 0..WIDTH_COST_CALIBRATION_SAMPLES {
            costs.observe_committed_at(now, &graph, micros, 1, width - 1, 0, RoundKind::Steady, 1);
        }
        for _ in 0..ARM_SPEC_MIN_ROUNDS {
            costs.observe_committed_at(
                now,
                &graph,
                micros,
                tokens,
                width - 1,
                0,
                RoundKind::Steady,
                1,
            );
        }
        costs
    }

    /// The sequence boot B of `SPLIT WAVE 0 GPU` comment
    /// 32084) admitted on a cold boot, in the case where the dense arm reads
    /// only the warm-up's sweep:
    ///
    /// 1. the discarded first C1 request chose `calibration-dense` and filled
    ///    the 149 tok/s dense window;
    /// 2. the C1 warm-up ran `probe-speculative`; its early rounds were the
    ///    boot's 21-round cost sweep, three rounds at each built width, one
    ///    token each. Those three rounds per width are the only speculative
    ///    samples this sequence gives the next admission;
    /// 3. the measured C1 request priced that sweep as "the speculative arm"
    ///    and served the whole request dense (`widths 1-1`, 149 tok/s).
    ///
    /// The `tokens3ab` boot was 4
    /// tokens / 32.748 ms = **122.1 tok/s**, below the 149
    /// tok/s dense step's 164.2 tok/s threshold. The pre-gate
    /// `best_spec_rate` can read the prior's three-round window and choose
    /// `MeasuredDense`. With the post-calibration gate the sweep is not arm
    /// evidence: the next request is served speculatively.
    ///
    /// This is the `EMBER_MTP_WIDTH_CONTROLLER=0` arm; boot B predates the
    /// controller default. The controller-on arm refuses the same sample for
    /// the same reason (only post-calibration rounds at the chosen width
    /// count). The receipt has no `[mtp] arm` reason, so a full warm-up window
    /// that genuinely served below the margin is the other possible price;
    /// the next test covers it and this one covers the sweep-only price.
    #[test]
    fn the_split_wave0_sweep_does_not_send_the_next_c1_request_dense() {
        let now = std::time::Instant::now();
        let expected = c1_expected();

        // 1. The first one-lane request is the dense calibration sample.
        let mut policy = DenseFallbackPolicy::default();
        assert_eq!(
            policy.arm(1, Some(expected)),
            (SpecArm::Dense, ArmReason::CalibrateDense)
        );
        for _ in 0..RATE_WINDOW {
            policy.observe_dense(1, 6_700, RoundKind::Steady);
        }

        // 2. The C1 warm-up's 21-round sweep. `AGENT_COSTS` is the recorded
        //    P8 per-rung round p50; each round emitted the single pending
        //    token except `tokens3`, whose recorded three-round draw was 4
        //    tokens in 32.748 ms.
        let mut costs = RoundCosts::new().with_width_controller(false);
        for width in [8usize, 7, 6, 5, 4, 3, 2] {
            let graph = format!("packed-speculative1x8-drafts7-tokens{width}");
            for round in 0..ROUND_COST_MIN_SAMPLES {
                let (micros, tokens) = if width == 3 {
                    (10_916, if round == 2 { 2 } else { 1 })
                } else {
                    (AGENT_COSTS[width], 1)
                };
                costs.observe_committed_at(
                    now,
                    &graph,
                    micros,
                    tokens,
                    width - 1,
                    0,
                    RoundKind::Steady,
                    1,
                );
                policy.observe_spec(1, tokens, micros, RoundKind::Steady);
            }
        }

        // 3. The measured C1 request. Before the gate this was
        //    `(Dense, MeasuredDense)` from `tokens3`'s 122.1 tok/s draw.
        assert_eq!(
            policy.with_width_model(&costs).arm(1, Some(expected)),
            (SpecArm::Speculative, ArmReason::ProbeSpeculative)
        );
    }

    /// A genuinely slower speculative arm still sends the next request dense,
    /// but only after the post-calibration window has really served it.
    #[test]
    fn a_slow_post_calibration_window_still_sends_the_next_c1_request_dense() {
        let now = std::time::Instant::now();
        let expected = c1_expected();
        // Width 3 served one token per 20 ms for the whole window: 50 tok/s,
        // a third of the 149 tok/s dense step.
        let costs = window_costs_at(now, 3, 20_000, 1);
        let mut policy = DenseFallbackPolicy::default();
        for _ in 0..RATE_WINDOW {
            policy.observe_dense(1, 6_700, RoundKind::Steady);
        }
        policy.observe_spec(1, 1, 20_000, RoundKind::Steady);
        assert_eq!(
            policy.with_width_model(&costs).arm(1, Some(expected)),
            (SpecArm::Dense, ArmReason::MeasuredDense)
        );
    }

    /// A dense-pinned boot is re-probed when the window ages out, and one
    /// recovered request returns the arm.
    #[test]
    fn a_stale_dense_window_is_reprobed_and_recovers() {
        let now = std::time::Instant::now();
        let expected = c1_expected();
        let mut costs = window_costs_at(now, 3, 20_000, 1);
        let mut policy = DenseFallbackPolicy::default();
        for _ in 0..RATE_WINDOW {
            policy.observe_dense(1, 6_700, RoundKind::Steady);
        }
        policy.observe_spec(1, 1, 20_000, RoundKind::Steady);
        assert_eq!(
            policy.with_width_model(&costs).arm(1, Some(expected)),
            (SpecArm::Dense, ArmReason::MeasuredDense),
            "the slow window is dense evidence while it is fresh"
        );

        // 31 s without a speculative round: the window is no longer evidence,
        // so the next one-lane request is the bounded speculative re-probe.
        let probe_at = now + std::time::Duration::from_secs(31);
        assert_eq!(
            policy
                .with_width_model_at(probe_at, &costs)
                .arm(1, Some(expected)),
            (SpecArm::Speculative, ArmReason::ProbeSpeculative)
        );

        // The re-probe request serves the recovered rung: three tokens per
        // 12 ms = 250 tok/s, above the dense step's 1.10 margin.
        for _ in 0..ARM_SPEC_MIN_ROUNDS {
            costs.observe_committed_at(
                probe_at,
                "packed-speculative1x8-drafts7-tokens3",
                12_000,
                3,
                2,
                2,
                RoundKind::Steady,
                1,
            );
        }
        assert_eq!(
            policy
                .with_width_model_at(probe_at, &costs)
                .arm(1, Some(expected)),
            (SpecArm::Speculative, ArmReason::MeasuredSpeculative)
        );
    }

    /// Off the controller the arm prices the leader's **post-probe** window,
    /// not the three-round sweep that started it.
    #[test]
    fn the_arm_prices_the_legacy_rungs_post_probe_window() {
        let now = std::time::Instant::now();
        let mut costs = RoundCosts::new().with_width_controller(false);
        for _ in 0..ROUND_COST_MIN_SAMPLES {
            costs.observe_at(
                now,
                "packed-speculative1x8-drafts7-tokens8",
                13_000,
                1,
                RoundKind::Steady,
            );
        }
        for _ in 0..ARM_SPEC_MIN_ROUNDS {
            costs.observe_at(
                now,
                "packed-speculative1x8-drafts7-tokens8",
                13_000,
                7,
                RoundKind::Steady,
            );
        }
        costs.observe_acceptance("packed-speculative1x8-drafts7-tokens8", 13_000, 7, 7);
        let rate = costs
            .arm_spec_rate_at(now)
            .expect("the leader's post-probe window is measured");
        assert!(
            (f64::from(rate) - 7_000.0 / 13.0).abs() < 1.0,
            "the sweep's one-token rounds must not price the arm: {rate} tok/s"
        );
    }

    /// The dense arm keeps the 10 % hysteresis even when the speculative
    /// window is only slightly faster, and a policy that requires the
    /// post-calibration window cannot choose dense without one.
    #[test]
    fn the_dense_arm_uses_the_ten_percent_margin() {
        let expected =
            DenseFallbackPolicy::expected_emitted_for(1, 7, AcceptanceEstimate::observed(7, 7))
                .unwrap();
        // Spec 105 tok/s (21 tokens / 200 ms), dense 100 tok/s (1 / 10 ms).
        let policy = DenseFallbackPolicy::seeded(1, 200_000, 21, 10_000);
        assert!(
            policy.prefer_dense(1, Some(expected)),
            "the 10 % hedge keeps 105 against 100 dense"
        );
        let window = DenseFallbackPolicy {
            require_arm_window: true,
            measured_spec_rate: Some(105.0),
            ..policy
        };
        assert!(
            window.prefer_dense(1, Some(expected)),
            "105 is inside the 100 tok/s dense step's 10 % hedge"
        );
        let faster = DenseFallbackPolicy {
            measured_spec_rate: Some(115.0),
            ..window
        };
        assert!(
            !faster.prefer_dense(1, Some(expected)),
            "115 clears 100 * 1.10 and takes the arm back"
        );
        let cold = DenseFallbackPolicy {
            measured_spec_rate: None,
            ..window
        };
        assert!(
            !cold.prefer_dense(1, Some(expected)),
            "no post-calibration window cannot choose dense"
        );
        assert_eq!(crate::mtp_serve::DEFAULT_SPECULATION_MARGIN, 1.10);
    }

    #[test]
    fn force_dense_and_the_margin_are_honoured() {
        let faster = DenseFallbackPolicy::seeded(1, 6_000, 3, 6_500);
        assert!(!faster.force_dense);
        let expected =
            DenseFallbackPolicy::expected_emitted_for(1, 4, AcceptanceEstimate::observed(4, 3))
                .unwrap();
        assert_eq!(
            faster.arm(1, Some(expected)),
            (SpecArm::Speculative, ArmReason::MeasuredSpeculative)
        );
        let forced = DenseFallbackPolicy {
            force_dense: true,
            ..faster
        };
        assert_eq!(
            forced.arm(1, Some(expected)),
            (SpecArm::Dense, ArmReason::Forced)
        );
        // ~163 tok/s is only 2 % above the 158.7 tok/s dense step; the 10 %
        // margin keeps it dense.
        let marginal = DenseFallbackPolicy {
            margin: 1.10,
            ..DenseFallbackPolicy::seeded(1, 16_000, 1, 6_300)
        };
        let expected =
            DenseFallbackPolicy::expected_emitted_for(1, 4, AcceptanceEstimate::observed(4, 0))
                .unwrap();
        assert_eq!(
            marginal.arm(1, Some(expected)),
            (SpecArm::Dense, ArmReason::MeasuredDense)
        );
        assert_eq!(crate::mtp_serve::DEFAULT_SPECULATION_MARGIN, 1.10);
    }

    /// A chosen-width switch retires the arm window before the new width has
    /// served a post-calibration round.
    #[test]
    fn a_chosen_width_switch_retires_the_arm_window() {
        let now = std::time::Instant::now();
        let mut costs = window_costs_at(now, 3, 20_000, 1);
        assert!(costs.arm_spec_rate_at(now).is_some());
        // One wide round moves the incumbent while width 8 is still
        // calibrating, so it does not join the arm window.
        costs.observe_committed_at(
            now,
            "packed-speculative1x8-drafts7-tokens8",
            5_000,
            8,
            7,
            7,
            RoundKind::Steady,
            1,
        );
        assert_eq!(costs.width_estimate().chosen(), Some(8));
        assert!(
            costs.arm_spec_rate_at(now).is_none(),
            "the retired width's window is not evidence"
        );
    }
}
