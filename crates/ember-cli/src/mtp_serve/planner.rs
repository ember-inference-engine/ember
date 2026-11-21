//! Planning estimates: acceptance curves, round costs, widths and cohort rates.
use super::*;

pub(crate) const MAX_SPECULATIVE_WIDTH: usize = 8;

/// Whether a candidate's captured batch is a padded shape once a narrower
/// captured batch has already produced a plan for this cohort.
pub(crate) fn batch_is_padded(batch: usize, narrowest: Option<usize>) -> bool {
    narrowest.is_some_and(|narrowest| batch > narrowest)
}

/// One graph candidate under the serving policy, kept until the best one is
/// known. `value` is expected emitted tokens for the one-lane measured plan;
/// `cost` is the captured row count plus the draft pass that every live
/// request pays.
pub(crate) struct Candidate {
    pub(crate) plan: RoundPlan,
    pub(crate) value: f64,
    pub(crate) cost: f32,
    pub(crate) width: usize,
    pub(crate) packed: usize,
    pub(crate) device_prefix: bool,
    pub(crate) name: String,
    /// Fresh median round time, when this shape has one. `None` is the
    /// reference's exploration candidate. The median is over the nine-sample
    /// cost ring, not the served-rate window.
    pub(crate) duration: Option<u64>,
    /// Fresh rounds in the whole window behind `rate`. Below
    /// [`ROUND_COST_MIN_SAMPLES`] the candidate stays an exploration
    /// candidate whatever a raw median would say.
    pub(crate) samples: usize,
    /// The served rate of the whole fresh window, tokens per second. `Some`
    /// only for a measured candidate: the fallback ranking and the within-class
    /// tie-breaks use what the rung served over every fresh round, not a
    /// forecast divided by one round's median or by a low-acceptance stretch of
    /// the nine-round cost ring.
    pub(crate) rate: Option<f64>,
    /// The served rate of the post-probe ranking window
    /// ([`RoundCosts::rank_window`]), tokens per second: the rounds served
    /// after the [`ROUND_COST_MIN_SAMPLES`] probes (`Some` only at
    /// [`ROUND_COST_FULL_SAMPLES`] or more of them). `None` until the rung has
    /// [`ROUND_COST_RANK_SAMPLES`] fresh rounds, and always `None` off the
    /// measured one-lane path.
    pub(crate) rank_rate: Option<f64>,
    /// Precedence class under the one-lane switch rule
    /// ([`Candidate::switch_class`]), lower wins. Zero off the measured
    /// one-lane path, where [`Candidate::better_than`] ranks instead.
    pub(crate) class: u8,
}

/// The one-lane switch decision's companion context:
/// which rung is the incumbent, its post-probe price, and what the probe
/// schedule says.
///
/// Run `ab`'s first 24 C1 rounds were three round-robin passes over the eight
/// rungs, and the chooser ranked them on those three rounds. That draw priced
/// `tokens5` at 242.8 tok/s against `tokens3`'s 122.1, then the argmax rule
/// served `tokens5` and `tokens7` alternately for 86/103 rounds as its
/// cumulative window decayed, while `tokens3` — never re-sampled — stayed
/// frozen. Run `ab-ba`'s draw ranked `tokens3` first and it served 196 rounds
/// at +20.35 %, so the boot was a three-draw lottery.
///
/// This context replaces the lottery with service:
///
/// * the incumbent is the rung that ran after it had a full post-probe window,
///   or the prior rung ([`ROUND_COST_PRIOR_PACKED`] by default) before that;
/// * a challenger must be **wider** than the prior and its own post-probe
///   window must beat the incumbent's by [`RUNG_SWITCH_MARGIN`];
/// * one round in [`ROUND_COST_PROBE_PERIOD`] probes the least-sampled wider
///   rung without a ranking window, so retired rungs stay live but cannot
///   switch the cell on one round;
/// * a rung below [`ROUND_COST_MIN_SAMPLES`] is still explored first, which
///   keeps the three-pass sweep.
pub(crate) struct SwitchContext {
    /// The incumbent's graph name.
    pub(crate) incumbent: String,
    /// The incumbent's post-probe served rate, tokens per second; zero while it
    /// has no ranking window.
    pub(crate) incumbent_rate: f64,
    /// Whether the incumbent has a post-probe ranking window yet. Until it
    /// does, only it can take the cell.
    pub(crate) incumbent_rankable: bool,
    /// Whether this round is a probe round.
    pub(crate) probe_due: bool,
    /// The wider rung this probe round serves, if any.
    pub(crate) probe_target: Option<String>,
}

impl Candidate {
    /// The candidate's official `ValueRate` score: expected value per
    /// millisecond minus half the decode-age price for its round. An
    /// unmeasured shape has no duration, which the official ordering sorts as
    /// zero-duration exploration.
    fn value_rate(&self) -> ValueRate {
        ValueRate::new(
            self.duration.unwrap_or(0).saturating_mul(1_000),
            self.value * OUTPUT_TOKEN_VALUE,
            DECODE_AGE_PRICE,
        )
    }

    /// Whether this rung is wide enough to displace the prior: wider than the
    /// prior rung in both positions and rows.
    ///
    /// `speculative1x1` and `tokens2` can never take the cell from the prior
    /// rung (`tokens3` by default): while the incumbent bootstraps its
    /// class 2 outranks every challenger's class 3, and once it is rankable
    /// they fail this predicate. A low-acceptance stretch can therefore only
    /// hand the cell to a rung that serves more tokens per round, not to the
    /// one-token continuation.
    fn displaces_prior(&self) -> bool {
        self.packed > prior_packed() && self.width > 1
    }

    /// The precedence class of this candidate under the one-lane switch rule,
    /// lower wins.
    ///
    /// * `0` — exploration: fewer than [`ROUND_COST_MIN_SAMPLES`] fresh
    ///   rounds, the three-pass sweep (the probe rounds are its seed);
    /// * `1` — this probe round's target, a wider rung below its ranking
    ///   window;
    /// * `2` — the incumbent before it has [`ROUND_COST_FULL_SAMPLES`]
    ///   post-probe rounds, so it fills its window;
    /// * `3` — a challenger whose post-probe window beats the incumbent's by
    ///   [`RUNG_SWITCH_MARGIN`]; while the incumbent is still bootstrapping
    ///   every non-incumbent takes this class, which class 2 outranks;
    /// * `4` — the incumbent with a ranking window;
    /// * `5` — any other candidate, which cannot win.
    ///
    /// Within classes 0 and 1 the least-sampled rung goes first; every class
    /// then ranks by the higher post-probe rate, the higher whole-window rate,
    /// the official `ValueRate`, and the name.
    pub(crate) fn switch_class(&self, switch: &SwitchContext) -> u8 {
        let incumbent = self.name == switch.incumbent;
        if self.samples < ROUND_COST_MIN_SAMPLES {
            0
        } else if switch.probe_due && switch.probe_target.as_deref() == Some(self.name.as_str()) {
            1
        } else if incumbent {
            if switch.incumbent_rankable {
                4
            } else {
                2
            }
        } else if !switch.incumbent_rankable
            || (self.displaces_prior()
                && self
                    .rank_rate
                    .is_some_and(|rate| rate > switch.incumbent_rate * (1.0 + RUNG_SWITCH_MARGIN)))
        {
            3
        } else {
            5
        }
    }

    /// Whether this candidate outranks `other` under the one-lane switch rule.
    ///
    /// The classes come from [`Candidate::switch_class`]; the price is the
    /// post-probe ranking window, so the three probe rounds cannot carry a
    /// rung the way `ab`'s 242.8 tok/s `tokens5` draw did.
    pub(crate) fn outranks_switch(&self, other: &Candidate) -> bool {
        let ordering = other
            .class
            .cmp(&self.class)
            .then_with(|| match self.class {
                0 | 1 => other.samples.cmp(&self.samples),
                _ => std::cmp::Ordering::Equal,
            })
            .then_with(|| match (self.rank_rate, other.rank_rate) {
                (Some(mine), Some(theirs)) => mine.total_cmp(&theirs),
                _ => std::cmp::Ordering::Equal,
            })
            .then_with(|| match (self.rate, other.rate) {
                (Some(mine), Some(theirs)) => mine.total_cmp(&theirs),
                _ => std::cmp::Ordering::Equal,
            })
            .then_with(|| self.value_rate().compare(other.value_rate()));
        ordering.is_gt()
            || (ordering.is_eq()
                && self
                    .value
                    .total_cmp(&other.value)
                    .then_with(|| self.width.cmp(&other.width))
                    .then_with(|| self.packed.cmp(&other.packed))
                    .then_with(|| other.name.cmp(&self.name))
                    .is_gt())
    }

    /// The argmax fallback for the one-lane width choice, used when the
    /// measured path has no incumbent: no rung has run after a full post-probe
    /// window (no leader) and the catalog captures no prior rung
    /// ([`ROUND_COST_PRIOR_PACKED`] by default). The switch rule
    /// ([`Candidate::outranks_switch`]) ranks with an incumbent; without one
    /// the chooser keeps the rule.
    ///
    /// Ember keeps the official balanced `PolicyConfig::default()` shape
    /// (`utility.rs:100-118`, `policy.rs:1092-1114`): exploration candidates
    /// ahead of measured ones, then `ValueRate` — `output_token_value *
    /// expected_tokens / duration_ms - decode_age_price * duration_ms / 2` —
    /// then the shorter measurement. The one-lane serving loop is synchronous,
    /// so the request's queue age is zero and its positive `age_price * age_ms`
    /// term is common to every candidate.
    ///
    /// Two Ember rules sit on top, and both come from the same receipt
    /// the post-merge A/B that flipped C1
    /// between two boots of one binary):
    ///
    /// * a rung is **measured** only at [`ROUND_COST_MIN_SAMPLES`] fresh
    ///   rounds, and among under-sampled rungs the one with the **fewest**
    ///   rounds explores first (class 0 of the switch rule, which outranks an
    ///   incumbent's bootstrap). That is what keeps the sweep interleaving the
    ///   widths instead of ending after one round each, which priced every
    ///   rung the chooser did not take on a single round of one boot (recorded:
    ///   `tokens8/7/6/2` and `speculative1x1` held 1 sample each, while the
    ///   rung it took owned 94–202);
    /// * a measured rung is ranked by the rate a **served window** served
    ///   ([`RoundWindow::rate`]), not by the forecast's expected tokens over
    ///   one round's median. This fallback's window is the whole fresh one;
    ///   the switch rule prices the post-probe window
    ///   ([`RoundCosts::rank_window`]). At this operating point
    ///   `tokens3..tokens6` differ by 1–3 % of round time, under the run-to-run
    ///   spread of the median itself (1.7–2.8 % on the recorded windows), while
    ///   the tokens they served differ by 10–30 %: the served rate is the
    ///   quantity the cell is scored on, and it is the arm policy's own rule
    ///   . The nine-round ring is the **median cost**
    ///   window, not the rate window: in run `ab-ba` of the post-merge A/B
    ///    a low-acceptance stretch priced
    ///   `tokens5` at 78.1 tok/s over nine rounds while its whole fresh window
    ///   served 184.5, and the chooser spent 127 of 285 C1 rounds on
    ///   `speculative1x1` at 131.5. `ValueRate` stays as the tie-break, so a
    ///   window that served the same rate keeps the official ordering.
    pub(crate) fn better_than_cost(&self, other: &Candidate) -> bool {
        let under_sampled = |candidate: &Candidate| candidate.samples < ROUND_COST_MIN_SAMPLES;
        let ordering = under_sampled(self)
            .cmp(&under_sampled(other))
            .then_with(|| match (under_sampled(self), under_sampled(other)) {
                (true, true) => other.samples.cmp(&self.samples),
                _ => std::cmp::Ordering::Equal,
            })
            .then_with(|| match (self.rate, other.rate) {
                (Some(mine), Some(theirs)) => mine.total_cmp(&theirs),
                _ => std::cmp::Ordering::Equal,
            })
            .then_with(|| self.value_rate().compare(other.value_rate()));
        ordering.is_gt()
            || (ordering.is_eq()
                && self
                    .value
                    .total_cmp(&other.value)
                    .then_with(|| self.width.cmp(&other.width))
                    .then_with(|| self.packed.cmp(&other.packed))
                    .then_with(|| other.name.cmp(&self.name))
                    .is_gt())
    }

    pub(crate) fn better_than(&self, other: &Candidate, adaptive: bool, width_one: bool) -> bool {
        // A device-allocated graph with more physical rows can verify more of
        // the same per-lane ceiling; a host-allocated graph with the same
        // width prefers the smaller captured batch that fits the wave.
        let packed_order = |a: &Candidate, b: &Candidate| {
            if a.device_prefix || b.device_prefix {
                a.packed.cmp(&b.packed)
            } else {
                b.packed.cmp(&a.packed)
            }
        };
        if adaptive && !width_one {
            let left = self.value / f64::from(self.cost);
            let right = other.value / f64::from(other.cost);
            return left
                .total_cmp(&right)
                .then_with(|| self.value.total_cmp(&other.value))
                .then_with(|| packed_order(self, other))
                .then_with(|| other.width.cmp(&self.width))
                .then_with(|| other.name.cmp(&self.name))
                .is_gt();
        }
        self.width
            .cmp(&other.width)
            .then_with(|| packed_order(self, other))
            .then_with(|| {
                other
                    .plan
                    .named
                    .graph
                    .batch
                    .cmp(&self.plan.named.graph.batch)
            })
            .then_with(|| other.name.cmp(&self.name))
            .is_gt()
    }
}

/// A per-request acceptance observation used by the adaptive policy.
///
/// The device reports `offered` and `accepted` draft counts in each committed
/// record. They are the host's only acceptance estimate: a packed graph may
/// allocate a prefix from confidence on device, but the next host plan can
/// still trim the upper bound from what this lane actually accepted. A failed
/// commit leaves the estimate untouched, exactly like the lane state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AcceptanceEstimate {
    pub offered: u32,
    pub accepted: u32,
    /// This estimate is the official cold-start prior, not an observation.
    /// `helios` seeds every new request with the cumulative survival
    /// `0.5^(depth+1)` and a pseudo-count of two
    /// (`speculation.rs:102-106,66-70`); a boot with no round yet must price
    /// the same curve or the one-lane arm abstains instead of speculating.
    /// [`Self::observe`] clears it on the first real round.
    pub prior: bool,
}

impl AcceptanceEstimate {
    /// The official scheduler's cold-start profile: cumulative prefix survival
    /// `0.5, 0.25, 0.125, …` at draft depths `0..`. The weight of two lives in
    /// [`AcceptanceProfile::from_prior_at`]; this type only needs the curve.
    #[must_use]
    pub const fn official_prior() -> Self {
        Self {
            offered: 0,
            accepted: 0,
            prior: true,
        }
    }

    /// The recorded agent-text block. The device observed 76 offered / 69
    /// accepted over 18 packed one-lane rounds — 4.2 offered / 3.8 accepted
    /// per round — so a 4/3 block is the nearest whole-draft observation; by
    /// [`DenseFallbackPolicy::expected_emitted_for`] it prices 4.48 tokens
    /// per lane.
    #[must_use]
    pub const fn multi_lane_agent_text() -> Self {
        Self {
            offered: 4,
            accepted: 3,
            prior: false,
        }
    }

    #[cfg(test)]
    #[must_use]
    pub fn observed(offered: usize, accepted: usize) -> Self {
        let mut estimate = Self::default();
        estimate.observe(offered, accepted);
        estimate
    }

    /// Record one committed round. A width-one round offers no drafts and is
    /// not evidence about the draft policy, so it leaves the estimate alone
    /// (including an unobserved prior).
    pub fn observe(&mut self, offered: usize, accepted: usize) {
        if offered == 0 {
            return;
        }
        self.offered = u32::try_from(offered).unwrap_or(u32::MAX);
        self.accepted = u32::try_from(accepted.min(offered)).unwrap_or(u32::MAX);
        self.prior = false;
    }

    /// Cumulative survival for draft positions `1..=depth`.
    ///
    /// Before any round this is the official prior `0.5^(depth+1)`. After one,
    /// a round that accepted `a` of `o` drafts estimates the block acceptance
    /// probability as `(a + 1) / (o + 1)` (add-one smoothing keeps a fully
    /// rejected block from permanently pinning every tail slot to zero). The
    /// per-position probability is that estimate's `o`-th root, so the
    /// cumulative product at depth `o` equals the observed block acceptance.
    #[must_use]
    pub fn survival(&self, depth: usize) -> Vec<f32> {
        if depth == 0 {
            return Vec::new();
        }
        if self.prior {
            return (0..depth)
                .map(|position| 0.5f32.powi(position as i32 + 1))
                .collect();
        }
        let per_position = if self.offered == 0 {
            1.0f32
        } else {
            let offered = self.offered as f32;
            let accepted = self.accepted as f32;
            ((accepted + 1.0) / (offered + 1.0)).powf(1.0 / offered)
        };
        let mut cumulative = 1.0f32;
        (0..depth)
            .map(|_| {
                cumulative *= per_position;
                cumulative
            })
            .collect()
    }
}

/// One bounded per-depth mean of cumulative prefix survival.
///
/// This is the reference scheduler's `PrefixEstimate`
/// (`helios/src/scheduler/speculation.rs:59-87`): an f64 mean with a weight
/// that decays as the request generates, so an old round cannot pin a depth
/// forever. `mean` is cumulative survival through that depth, not a marginal
/// probability; [`AcceptanceProfile::curve`] enforces monotonicity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrefixEstimate {
    mean: f64,
    weight: f64,
    observed_at: u32,
}

impl PrefixEstimate {
    /// The reference prior is `0.5^(depth+1)` with weight two
    /// (`speculation.rs:66-70`).
    #[must_use]
    pub fn new(mean: f64, observed_at: u32) -> Self {
        Self {
            mean,
            weight: 2.0,
            observed_at,
        }
    }

    /// Weight after `generated` tokens; half-life 128 tokens
    /// (`speculation.rs:71-73`).
    fn weight_at(&self, generated: u32) -> f64 {
        let age = generated.saturating_sub(self.observed_at) as f64;
        self.weight * (-age / PREFIX_WEIGHT_HALF_LIFE).exp2()
    }

    /// The optimistic upper bound used by the reference's acceptance probe
    /// (`speculation.rs:77-79`); Ember uses it only in tests and receipts.
    #[allow(dead_code)]
    #[must_use]
    pub fn upper(&self, generated: u32) -> f64 {
        (self.mean + (20.0f64.ln() / (2.0 * self.weight_at(generated))).sqrt()).min(1.0)
    }

    /// Observe one cumulative prefix value at `generated`
    /// (`speculation.rs:81-86`).
    pub fn observe(&mut self, value: f64, generated: u32) {
        debug_assert!(value.is_finite() && (0.0..=1.0).contains(&value));
        self.weight = (self.weight_at(generated) + 1.0).min(PREFIX_WEIGHT_CAP);
        self.mean += (value - self.mean) / self.weight;
        self.observed_at = generated;
    }

    #[must_use]
    pub fn mean(&self) -> f64 {
        self.mean
    }
}

/// The reference's bounded EWMA parameters (`speculation.rs:9,66-86`).
pub(crate) const PREFIX_WEIGHT_HALF_LIFE: f64 = 128.0;
pub(crate) const PREFIX_WEIGHT_CAP: f64 = 128.0;
/// Upstream's population prior moves by `1/64` per observation
/// (`helios/src/scheduler/rounds.rs:10,220-221`).
pub const POPULATION_WEIGHT: f32 = 1.0 / 64.0;
/// The official balanced policy's decode-age price
/// (`helios/src/scheduler/policy.rs:27-35`). The official `ValueRate` subtracts
/// `decode_age_price * duration_ms / 2`; `PolicyConfig::throughput()` sets it
/// to zero (`policy.rs:46-48`). The one-lane loop has no queued-request age,
/// so this is the complete age term for its shape choice.
pub const DECODE_AGE_PRICE: f64 = 0.1;
/// The official output-token value (`helios/src/scheduler/policy.rs:30`).
pub(crate) const OUTPUT_TOKEN_VALUE: f64 = 64.0;

/// Per-depth survival for a multi-lane packed round on agent text.
///
/// The recorded yield is 87 emitted tokens over 18 packed one-lane P32 rounds
/// (76 offered / 69 accepted / 87 emitted), 4.8333 emitted tokens at 7 drafts.
/// A flat per-position `p` solving `1 + sum(p^k, k=1..=7) = 4.8333` is
/// `p = 0.8488995`; each value is `p^depth` at draft depths 1..=7. Receipt:
///  the main arm of `receipts/gpu-multi-lane-5`.
pub const MULTI_LANE_AGENT_TEXT_PRIOR: [f32; 7] = [
    0.8488995, 0.72063037, 0.61174276, 0.5193081, 0.44084042, 0.3742292, 0.31768298,
];

/// Per-lane, per-depth prefix survival used to price verification widths.
///
/// The reference keeps two profiles per request: `Forecasts.requests` updated
/// from the `proposal_confidence` frame (`rounds.rs:206-224`) and
/// `LiveRequest.acceptance` updated from the completion record and
/// `completion_speculative_survival` (`scheduler.rs:2469-2528`,
/// `speculation.rs:135-155`). Ember keeps both in [`ServingLane`]: `forecast`
/// is the confidence profile and `survival` is the acceptance profile. The
/// values are cumulative survival through each draft position: depth 0 is the
/// first draft after the pending target token.
#[derive(Clone, Debug, PartialEq)]
pub struct AcceptanceProfile {
    prefixes: Vec<PrefixEstimate>,
    rounds: u64,
}

impl Default for AcceptanceProfile {
    fn default() -> Self {
        Self::new(MAX_SPECULATIVE_DRAFTS + 1)
    }
}

impl AcceptanceProfile {
    /// The reference `AcceptanceProfile::new(token_capacity)`: `T - 1`
    /// cumulative depths with the `0.5^(depth+1)` prior
    /// (`speculation.rs:102-106`).
    #[must_use]
    pub fn new(token_capacity: usize) -> Self {
        Self::from_prior_at(
            &(0..token_capacity.saturating_sub(1))
                .map(|depth| 0.5f32.powi(depth as i32 + 1))
                .collect::<Vec<_>>(),
            0,
        )
    }

    /// Build from a population prior and the request's current generated
    /// count. The reference creates a forecast at the first observation with
    /// `PrefixEstimate::new(prior, generated)` (`rounds.rs:18-22,
    /// 213-216`), so a fresh request does not start its estimate already aged.
    #[must_use]
    pub fn from_prior_at(prior: &[f32], generated: u32) -> Self {
        let prefixes = prior
            .iter()
            .map(|value| PrefixEstimate::new(f64::from(*value), generated))
            .collect();
        Self {
            prefixes,
            rounds: 0,
        }
    }

    #[must_use]
    pub fn rounds(&self) -> u64 {
        self.rounds
    }

    /// The monotone cumulative survival curve: each depth is the minimum of
    /// its own mean and every shallower mean (`speculation.rs:115-121`).
    #[must_use]
    pub fn curve(&self) -> Vec<f64> {
        self.curve_iter().collect()
    }

    pub(crate) fn curve_iter(&self) -> impl Iterator<Item = f64> + '_ {
        let mut bound = 1.0f64;
        self.prefixes.iter().map(move |estimate| {
            bound = bound.min(estimate.mean());
            bound
        })
    }

    /// Expected emitted tokens from a `width`-token round:
    /// `1 + sum(curve[..width-1]^alpha)` (`rounds.rs:439-442`). The first
    /// token is the pending target input, which the round always emits.
    #[must_use]
    pub fn expected_tokens(&self, width: usize, alpha: f32) -> f64 {
        if width == 0 {
            return 0.0;
        }
        let alpha = f64::from(alpha);
        let powered = self
            .curve_iter()
            .take(width.saturating_sub(1))
            .map(|probability| probability.powf(alpha))
            .sum::<f64>();
        1.0 + powered
    }

    /// The optimistic cumulative curve the reference uses for its acceptance
    /// probe (`speculation.rs:115-121`), kept for the ported unit tests.
    #[cfg(test)]
    #[must_use]
    pub fn optimistic_curve(&self, generated: u32) -> Vec<f64> {
        let mut bound = 1.0f64;
        self.prefixes
            .iter()
            .map(|estimate| {
                bound = bound.min(estimate.upper(generated));
                bound
            })
            .collect()
    }

    /// The amount of information a depth still carries, for the reference's
    /// adaptive-verification probe (`speculation.rs:131-133`).
    #[allow(dead_code)]
    #[must_use]
    pub fn information(&self, depth: usize, generated: u32) -> f64 {
        self.prefixes
            .get(depth)
            .map_or(0.0, |estimate| estimate.weight_at(generated))
    }

    /// Observe one round's `proposal_confidence`: the buffer holds one
    /// marginal confidence per draft position, and the reference accumulates
    /// its product for `depth < min(tokens - 1, drafts)`
    /// (`rounds.rs:217-222`). `generated` is the count *before* the round:
    /// the reference subtracts the record's emitted count
    /// (`rounds.rs:213`).
    pub fn observe_confidence(&mut self, confidence: &[f32], planned: usize, generated: u32) {
        let depths = planned
            .saturating_sub(1)
            .min(confidence.len())
            .min(self.prefixes.len());
        let mut prefix = 1.0f32;
        for (depth, value) in confidence.iter().take(depths).enumerate() {
            prefix *= *value;
            self.prefixes[depth].observe(f64::from(prefix), generated);
        }
        self.rounds = self.rounds.saturating_add(1);
    }

    /// Observe one committed round from the completion record and, when the
    /// package declares it, the validated `completion_speculative_survival`
    /// row (`speculation.rs:135-155`, `scheduler.rs:2519-2528`).
    ///
    /// A rejection (`emitted > accepted`) falsifies every offered depth; a
    /// non-rejecting run censors the suffix at the accepted count. With a
    /// survival row the observed value is the row's cumulative probability
    /// instead of the binary `depth < accepted`.
    pub fn observe_round(
        &mut self,
        offered: usize,
        accepted: usize,
        rejected: bool,
        generated: u32,
        survival: Option<&[f32]>,
    ) {
        if offered == 0 {
            return;
        }
        let offered = offered.min(self.prefixes.len());
        let accepted = accepted.min(offered);
        let observed = if rejected { offered } else { accepted };
        for depth in 0..observed.min(self.prefixes.len()) {
            let value = survival
                .and_then(|row| row.get(depth).copied())
                .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
                .map_or(f64::from(depth < accepted), f64::from);
            self.prefixes[depth].observe(value, generated);
        }
        self.rounds = self.rounds.saturating_add(1);
    }

    /// The population prior a completed confidence frame should teach
    /// (`rounds.rs:18-23,220-221`). A new request starts from this prior.
    /// The reference stores the population as `f32`, so the accumulation is
    /// deliberately in `f32`.
    pub fn observe_population(prior: &mut [f32], confidence: &[f32], planned: usize) {
        let depths = planned
            .saturating_sub(1)
            .min(confidence.len())
            .min(prior.len());
        let mut prefix = 1.0f32;
        for (depth, value) in confidence.iter().take(depths).enumerate() {
            prefix *= *value;
            prior[depth] += POPULATION_WEIGHT * (prefix - prior[depth]);
        }
    }
}

/// The observed extent a survival row must cover: a rejected round observed
/// every offered depth, otherwise only the accepted prefix
/// (`transport.rs:194-198`).
#[must_use]
pub fn survival_extent(offered: usize, accepted: usize, rejected: bool) -> usize {
    if rejected {
        offered
    } else {
        accepted.min(offered)
    }
}

/// Validate one `completion_speculative_survival` row against the official
/// shape rule (`transport.rs:185-210`): every observed depth is a finite,
/// nonincreasing probability in `0..=1`; after the observed extent the row is
/// `-1`. The caller passes the extent from [`survival_extent`].
pub fn validate_survival(row: &[f32], extent: usize) -> std::result::Result<(), String> {
    let extent = extent.min(row.len());
    let mut bound = 1.0f32;
    let mut missing = false;
    for (depth, &value) in row.iter().enumerate() {
        missing |= value == -1.0;
        if value == -1.0 && depth < extent {
            return Err(format!(
                "survival depth {depth} is -1 inside the observed extent {extent}"
            ));
        }
        if value != -1.0
            && (missing || depth >= extent || !value.is_finite() || !(0.0..=bound).contains(&value))
        {
            return Err(format!(
                "invalid survival at depth {depth}: value {value}, preceding bound {bound}, \
                 observed extent {extent}"
            ));
        }
        bound = value;
    }
    Ok(())
}

/// Samples kept per captured graph shape for the median cost.
///
/// The reference keeps the median of the last nine GPU replay intervals with
/// a 30 s TTL (`helios/src/scheduler/cost.rs:58-86,162-186,247-270`). Ember
/// measures each whole round and keys it by the captured graph name; the name
/// carries `(batch, width, drafts, packed)`, so it is the same shape key.
/// The ring is the **median's** window, not the served-rate window: nine
/// rounds of low draft acceptance can price a wide rung below a one-token rung
/// while the wide rung served more over the cell comment
/// 28133), so [`RoundWindow::rate`] sums every fresh round and the ring only
/// supplies [`RoundCosts::median`].
pub const ROUND_COST_SAMPLES: usize = 9;
/// Fresh steady samples a shape needs before the one-lane chooser ranks it as
/// measured.
///
/// The gpu-609 post-merge A/B is the receipt:
/// the same binary settled run 1's C1 cell on one rung and run 2's on
/// another, −3.01 % after +19.35 %. The recorded sample counts name the
/// mechanism — every rung the chooser did **not** take was priced by exactly
/// **one** sample for the whole cell (`tokens8/7/6/2` and `speculative1x1`
/// hold 1 sample each in both boots), while the rung it took owned 94–202.
/// A one-sample median is one round: the widest rung's read 15305 µs in run 1
/// and 17054 µs in run 2 (+11 %), and the rival rungs' score gap at this
/// operating point is 1–3 %, so the boot's first noisy round — not the
/// shape's steady cost — decided the cell. The reference sorts *unmeasured*
/// candidates ahead of measured ones (`utility.rs:100-118`); Ember had made
/// "one sample" mean measured, so the exploration pass ended after one round
/// per rung.
///
/// Three is the smallest median with a majority: one cold or noisy round can
/// no longer price a shape, and one-lane selection keeps the sweep going
/// least-sampled-first ([`Candidate::switch_class`]) so every rung's three
/// probes come from the same stretch of the cell. Those three rounds are the
/// **probe**: the switch rule prices a rung by the
/// [`ROUND_COST_FULL_SAMPLES`] rounds after them ([`RoundCosts::rank_window`]).
pub const ROUND_COST_MIN_SAMPLES: usize = 3;

/// Fresh rounds **after** the [`ROUND_COST_MIN_SAMPLES`] probe rounds that
/// price a one-lane switch decision.
///
/// The probe draw is only a seed. Run `ab` of the rerun
///  is the receipt: its first 24 C1 rounds were three round-robin
/// passes over the eight rungs, and that draw priced `tokens5` at 242.8 tok/s
/// against `tokens3`'s 122.1. Neither price is the rung's service — `tokens5`
/// serves 166.8 tok/s over all its rounds, and `tokens3` is the
/// rung run `ab-ba` served for 196 rounds at +20.35 %
/// .
/// An eight-round window over the *whole* accumulation keeps the probe draw:
/// with `tokens5`'s three probes plus five steady rounds it still prices
/// `tokens5` at ~196 tok/s, far above `tokens3`'s 122.1, and the cell would
/// switch to a rung that serves less. So the probe rounds are dropped: a rung
/// is priced by the rounds after its probe (eight are required before it can
/// rank), and the incumbent keeps the cell until a challenger's post-probe
/// window beats it by [`RUNG_SWITCH_MARGIN`].
pub const ROUND_COST_FULL_SAMPLES: usize = 8;

/// Fresh rounds a shape needs before it has a post-probe ranking window: the
/// [`ROUND_COST_MIN_SAMPLES`] probes plus [`ROUND_COST_FULL_SAMPLES`] rounds.
///
/// A rung below this count is a probe candidate, not a price: it may not take
/// the cell and it may not take the lead (see [`RoundCosts`]).
pub const ROUND_COST_RANK_SAMPLES: usize = ROUND_COST_MIN_SAMPLES + ROUND_COST_FULL_SAMPLES;

/// The margin a challenger's post-probe window must clear over the incumbent's
/// before the one-lane chooser switches.
///
/// The rerun's steady rung rates are `tokens3` 170.2 tok/s run `ab-ba`'s
/// cell), `tokens5` 166.8, `tokens7` 149.9, `tokens6` 150.2, `tokens4` 140.9
/// and `tokens8` 138.4: the spread among the
/// plausible rungs is −2 % to −19 %, while one three-round draw put `tokens5`
/// 99 % above `tokens3`. Eight post-probe rounds shrink that draw, not to zero:
/// the recorded `tokens5` probes (4, 2, 3 tokens) swing 27 % about their mean,
/// so an eight-round token sum still drifts ~10 % (one over root eight). A gate
/// at that drift admits noise; fifteen per cent sits above it, and a 166.8
/// tok/s rung must draw +17.3 % over the 170.2 incumbent to switch.
pub const RUNG_SWITCH_MARGIN: f64 = 0.15;

/// Observed spec rounds between probes of a rung the chooser retired.
///
/// Run `abtokens3` after its three-round
/// sweep and kept it frozen for the whole cell, while run `ab-ba` drew it first
/// and served it for 196 rounds at +20.35 % ([`ROUND_COST_PRIOR_PACKED`]). One
/// probe in sixteen keeps a retired rung's evidence current: in the 231-round
/// `ab` cell that is ~13 probes over the five wider rungs the filter leaves
/// (`tokens4`–`tokens8`), so no rung fills its eight post-probe rounds and the
/// incumbent keeps the cell. The C1 cost of that probing is ~1 %, and the rule
/// still adapts in a longer cell — a probe only keeps a challenger's window
/// alive; it cannot hand the cell over on one fresh round.
///
/// The cadence is per plan, and a rung leaves the pool once it has a ranking
/// window ([`RoundCosts::rank_window`]), so a frozen window is refreshed only
/// by the [`ROUND_COST_TTL`] reset.
pub const ROUND_COST_PROBE_PERIOD: u64 = 16;

/// The prior rung's packed extent, `batch 1 && width > 1 && packed == 3`: the
/// `tokens3` rung.
///
/// Run `ab-ba` of the rerun drew
/// `tokens3` first and served it for 196 of the cell's rounds at +20.35 %,
/// while run `ab` never re-sampled it. With no full window measured yet, the
/// one-lane chooser keeps this rung as its incumbent, so the arm is not decided
/// by whichever rung the sweep's first three-round draw priced high.
///
/// `EMBER_MTP_RUNG_PRIOR=<P>` replaces the prior with packed extent `P` for one
/// boot (`2..=MAX_SPECULATIVE_WIDTH`); unset, an unparseable value, or a value
/// outside that range keeps this default. It is the A/B lever for the rung
/// policy, not a serving default.
pub const ROUND_COST_PRIOR_PACKED: usize = 3;

/// The prior rung's packed extent for this boot, read once.
pub(crate) fn prior_packed() -> usize {
    static PRIOR: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
        prior_packed_from(std::env::var("EMBER_MTP_RUNG_PRIOR").ok().as_deref())
    });
    *PRIOR
}

/// `EMBER_MTP_RUNG_PRIOR` when it names a packed width for this boot.
///
/// A set value is the A/B control: the one-lane chooser serves that rung and
/// neither the legacy switch rule nor the width controller may move it. Unset
/// (or unparseable) leaves the choice to the boot's policy.
pub(crate) fn prior_override() -> Option<usize> {
    static PRIOR: std::sync::LazyLock<Option<usize>> = std::sync::LazyLock::new(|| {
        prior_override_from(std::env::var("EMBER_MTP_RUNG_PRIOR").ok().as_deref())
    });
    *PRIOR
}

/// Parse an explicit prior extent: a packed width in `2..=MAX_SPECULATIVE_WIDTH`.
pub(crate) fn prior_override_from(value: Option<&str>) -> Option<usize> {
    value
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|packed| (2..=MAX_SPECULATIVE_WIDTH).contains(packed))
}

/// Parse a prior extent: a packed width in `2..=MAX_SPECULATIVE_WIDTH`, else
/// [`ROUND_COST_PRIOR_PACKED`]. Packed width 1 is the width-one continuation,
/// not a packed prior.
pub(crate) fn prior_packed_from(value: Option<&str>) -> usize {
    prior_override_from(value).unwrap_or(ROUND_COST_PRIOR_PACKED)
}

/// Resolve `EMBER_MTP_WIDTH_CONTROLLER`: the acceptance-adaptive one-lane
/// width chooser is the default, and `0` (also `off`, `false`, `no`) restores
/// the fixed-prior measured-rung switch rule for an A/B on one binary.
///
/// A set value that is not a boolean is an operator error, refused at boot: an
/// unrecognised word names neither arm, and silently keeping the default would
/// run a policy the operator did not ask for. Empty is set, not unset, and is
/// refused for the same reason.
///
/// Owner: `dev-cell`. Removal condition: delete the `=0` arm and the
/// fixed-prior chooser after two scoreboard runs with the controller as the
/// default show no column regress.
pub(crate) fn width_controller_enabled() -> bool {
    static ENABLED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        let raw = std::env::var("EMBER_MTP_WIDTH_CONTROLLER").ok();
        width_controller_resolved(raw.as_deref())
    });
    *ENABLED
}

/// Resolve one switch value, refusing a set value that is not a boolean.
pub(crate) fn width_controller_resolved(value: Option<&str>) -> bool {
    width_controller_from(value).unwrap_or_else(|value| {
        panic!(
            "EMBER_MTP_WIDTH_CONTROLLER={value} is not a boolean: unset runs the \
             acceptance-adaptive width controller (the default); 0, off, false or no \
             restores the fixed-prior chooser"
        )
    })
}

/// Parse the switch: unset is the controller (the default), the boolean off
/// spellings restore the fixed-prior chooser, and any other set value is
/// returned for the caller to refuse.
pub(crate) fn width_controller_from(value: Option<&str>) -> Result<bool, String> {
    let Some(raw) = value else {
        return Ok(true);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Ok(true),
        "0" | "off" | "false" | "no" => Ok(false),
        _ => Err(raw.to_string()),
    }
}

/// The one-line width trace: the chosen rung, the estimate that produced it,
/// and the per-depth curve the next round will price. Behind
/// `EMBER_TRACE_TOKENS`, like the round trace.
pub fn width_trace_line(graph: &str, choice: &WidthChoice, estimate: &WidthController) -> String {
    let curve = estimate.curve();
    format!(
        "[mtp] width graph={graph} chosen={} expected={:.3} score={:.2} rounds={} \
         p1={:.3} p2={:.3} p3={:.3} p4={:.3} p5={:.3} p6={:.3} p7={:.3} reason={}",
        choice.width,
        choice.expected,
        choice.score,
        estimate.rounds(),
        curve[1],
        curve[2],
        curve[3],
        curve[4],
        curve[5],
        curve[6],
        curve[7],
        choice.reason.as_str()
    )
}

#[cfg(test)]
thread_local! {
    /// The planner test forces the trace path without touching the process
    /// environment (tests share it).
    pub(crate) static FORCE_WIDTH_TRACE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static LAST_WIDTH_TRACE: std::cell::RefCell<Option<String>> =
        const { std::cell::RefCell::new(None) };
}

pub(crate) fn width_trace_enabled() -> bool {
    if std::env::var("EMBER_TRACE_TOKENS").is_ok() {
        return true;
    }
    #[cfg(test)]
    {
        FORCE_WIDTH_TRACE.with(|flag| flag.get())
    }
    #[cfg(not(test))]
    {
        false
    }
}

pub(crate) fn emit_width_trace(line: String) {
    #[cfg(test)]
    LAST_WIDTH_TRACE.with(|slot| *slot.borrow_mut() = Some(line.clone()));
    crate::serve_log::out(format_args!("{line}"));
}

#[cfg(test)]
pub(crate) fn take_width_trace() -> Option<String> {
    LAST_WIDTH_TRACE.with(|slot| slot.borrow_mut().take())
}

/// Whether a captured graph is the prior rung the one-lane chooser keeps until
/// a rung's full post-probe window clears [`RUNG_SWITCH_MARGIN`]: `batch 1`,
/// wider than one position, and the prior packed extent —
/// [`ROUND_COST_PRIOR_PACKED`] (3, `tokens3`) by default,
/// `EMBER_MTP_RUNG_PRIOR` when set.
pub(crate) fn is_prior_rung(graph: &SpecGraph) -> bool {
    is_prior_rung_at(graph, prior_packed())
}

/// [`is_prior_rung`] against an explicit prior extent.
pub(crate) fn is_prior_rung_at(graph: &SpecGraph, prior: usize) -> bool {
    graph.batch == 1 && graph.width > 1 && graph.packed == prior
}

/// A sample older than this is not evidence about the current configuration.
pub const ROUND_COST_TTL: std::time::Duration = std::time::Duration::from_secs(30);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ShapeCost {
    /// Whole-round wall times, one per committed round, for the median.
    micros: [u32; ROUND_COST_SAMPLES],
    /// The tokens those rounds served, aligned with `micros`. The ring only
    /// prices the median cost; the served rate ([`RoundWindow::rate`]) is
    /// summed over the whole fresh window below.
    tokens: [u32; ROUND_COST_SAMPLES],
    len: u8,
    next: u8,
    /// Every fresh round's wall time since the entry's last TTL reset. This is
    /// the served-rate window: a nine-round ring can be a low-acceptance
    /// stretch of a variable-emission rung, not its rate
    /// .
    total_micros: u64,
    /// Every fresh round's served tokens, aligned with `total_micros`.
    total_tokens: u64,
    /// Fresh rounds in `total_micros`/`total_tokens`.
    count: u32,
    /// Wall time of the rounds served **after** the first
    /// [`ROUND_COST_MIN_SAMPLES`] probe rounds: the ranking window of the
    /// one-lane switch decision. The probes are a seed,
    /// so they are excluded: including them would price `tokens5` ~196 tok/s
    /// after five steady rounds instead of its steady service.
    post_micros: u64,
    /// Tokens those post-probe rounds served.
    post_tokens: u64,
    /// Post-probe rounds in `post_micros`/`post_tokens`.
    post_count: u32,
    observed_at: Option<std::time::Instant>,
}

/// One shape's fresh measured rounds, summed: the window the one-lane chooser
/// prices a rung with.
///
/// The window is every round since the shape's last TTL reset, not the
/// nine-sample ring that prices its median cost. Sums, not per-round averages:
/// a round that committed 4 tokens is worth four times one that committed 1 in
/// the same wall time, and that is exactly what the served rate
/// ([`Self::rate`]) says.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoundWindow {
    /// Fresh committed rounds in the window.
    pub samples: usize,
    /// Their summed wall time, microseconds.
    pub micros: u64,
    /// The tokens they served.
    pub tokens: u64,
}

impl RoundWindow {
    /// Emitted tokens per second over the whole fresh window: what the rung
    /// actually served. This is the arm policy's rule (`RateWindow::rate`,
    ///  applied to the width choice. It is not the nine-round median
    /// window: a low-acceptance stretch must not price a wider rung below a
    /// one-token rung that served less over the cell
    /// .
    #[must_use]
    pub fn rate(&self) -> f64 {
        if self.micros == 0 {
            return 0.0;
        }
        self.tokens as f64 * 1e6 / self.micros as f64
    }
}

/// Measured whole-round windows per captured graph.
///
/// Selection prices a graph by the fresh window it served, not by its row
/// count. A graph with fewer than [`ROUND_COST_MIN_SAMPLES`] fresh rounds is
/// an exploration candidate: the reference sorts zero-duration candidates
/// ahead of measured ones (`utility.rs:100-118`), so the planner samples every
/// captured width before it ranks any winner — and the one-lane chooser tries
/// the least-sampled shape first, so one rung's cold or noisy round cannot
/// price it: the rungs the chooser did not take kept
/// exactly one sample each, and the cell's arm flipped between boots).
///
/// Those [`ROUND_COST_MIN_SAMPLES`] rounds are the **probe**: once a rung has
/// them it is measured, and the one-lane switch decision
/// prices it by the rounds that follow its probe — [`Self::rank_window`], which
/// accumulates rather than rotating — while the incumbent keeps the cell until
/// a challenger's post-probe window beats it by [`RUNG_SWITCH_MARGIN`]. The
/// nine-sample ring only supplies the median cost.
///
/// The dense arm prices the speculative arm with [`Self::arm_spec_rate_at`]: the
/// steady one-lane rounds this boot served **after** the chosen width's cost
/// calibration, summed to a served rate. The calibration sweep's three rounds
/// per width are information for the width choice, not evidence about the arm:
/// a sweep that spent its rounds at widths 2-8 on sampled prose reported a
/// served rate far below the rung the request then held, and a boot that let
/// that sample price the arm served the whole next request dense (boot B of
/// `SPLIT WAVE 0 GPU`,.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RoundCosts {
    shapes: std::collections::HashMap<String, ShapeCost>,
    ttl: std::time::Duration,
    /// Committed non-build rounds observed, the probe schedule's clock
    /// ([`ROUND_COST_PROBE_PERIOD`]).
    pub(crate) rounds: u64,
    /// The graph of the last observation whose entry already held
    /// [`ROUND_COST_FULL_SAMPLES`] post-probe rounds before it — the rung that
    /// actually served after it had a ranking window. A probe adds a round to
    /// a rung below that window, so a probe never takes the lead. `None` until
    /// a window qualifies; the one-lane chooser keeps the prior rung
    /// ([`ROUND_COST_PRIOR_PACKED`] by default) until then
    /// .
    pub(crate) leader: Option<String>,
    /// The acceptance-adaptive one-lane width controller. It rides the
    /// leader's table into every step plan, so the estimate a round learns is
    /// the estimate the next round plans from.
    width: WidthController,
    /// Whether this boot runs the controller: unset
    /// `EMBER_MTP_WIDTH_CONTROLLER` (the default) is on, and `0` keeps the
    /// legacy measured-rung switch rule and leaves [`WidthController`] at its
    /// cold prior.
    width_controller: bool,
    /// Physical rows selected by matched client windows, carried in the leader's table.
    pub(super) calibrated_one_lane: Option<u8>,
    /// The controller's chosen width when [`Self::arm_rounds`] was started.
    /// A change of chosen width resets the window: rounds at a rung the model
    /// no longer serves are not evidence about the arm a new request takes.
    arm_width: Option<usize>,
    /// One-lane steady speculative rounds at [`Self::arm_width`], counted only
    /// after that width's three-round cost calibration.
    arm_rounds: u64,
    /// Tokens those rounds emitted.
    arm_tokens: u64,
    /// Wall time those rounds took, microseconds.
    arm_micros: u64,
    /// When the last arm-window round committed. A window older than the
    /// table's TTL is not evidence: the arm is then served speculatively
    /// again, which is the bounded re-probe after a dense run.
    arm_observed_at: Option<std::time::Instant>,
}

impl RoundCosts {
    #[must_use]
    pub fn new() -> Self {
        Self {
            shapes: std::collections::HashMap::new(),
            ttl: ROUND_COST_TTL,
            rounds: 0,
            leader: None,
            width: WidthController::new(),
            width_controller: width_controller_enabled(),
            calibrated_one_lane: None,
            arm_width: None,
            arm_rounds: 0,
            arm_tokens: 0,
            arm_micros: 0,
            arm_observed_at: None,
        }
    }

    pub(crate) fn calibrate_one_lane(
        &mut self,
        package: &ember_core::Payload2,
        card: &str,
        ranks: usize,
        publisher: &[u8; 32],
    ) -> Result<()> {
        self.calibrated_one_lane = one_lane_calibration(package, card, ranks, publisher)?;
        Ok(())
    }

    /// A test's explicit controller switch, without touching the process
    /// environment (unit tests run in parallel).
    #[cfg(test)]
    #[must_use]
    pub fn with_width_controller(mut self, enabled: bool) -> Self {
        self.width_controller = enabled;
        self
    }

    /// Whether this table's owner runs the acceptance-adaptive width chooser.
    #[must_use]
    pub fn width_controller(&self) -> bool {
        self.width_controller
    }

    /// The controller's current estimate and choice state.
    #[must_use]
    pub fn width_estimate(&self) -> &WidthController {
        &self.width
    }

    /// Feed the controller from the graph that ran, not the length left by a
    /// request's budget. Only a one-lane speculative graph prices a C1 rung.
    /// Return its paid width if the cost sweep had already priced it.
    pub fn observe_acceptance(
        &mut self,
        graph: &str,
        micros: u64,
        offered: usize,
        accepted: usize,
    ) -> Option<usize> {
        if !self.width_controller {
            return None;
        }
        let shape = SpecGraph::from_name(graph)?;
        if shape.batch != 1 || shape.packed <= 1 {
            return None;
        }
        let width = shape.packed;
        let priced = self.width.cost_samples(width) >= WIDTH_COST_CALIBRATION_SAMPLES;
        self.width.observe(width, offered, accepted, micros);
        priced.then_some(width)
    }

    /// A shorter TTL for a receipt or a test that needs a stale sample.
    #[allow(dead_code)]
    #[must_use]
    pub fn with_ttl(mut self, ttl: std::time::Duration) -> Self {
        self.ttl = ttl;
        self
    }

    /// Record one committed round for `graph`: its wall time and the tokens it
    /// served.
    ///
    /// A round that built its graph is not a cost sample: capture is one-time
    /// per boot and 12-24x the steady round, so recording it would price that
    /// shape at its capture and the planner would never choose it again (see
    /// [`RoundKind`]). Every other committed round is recorded, including one
    /// that emitted nothing: the served rate is a ratio over the window, so a
    /// round that spent wall time and served no token is part of its rung's
    /// price, not something to hide from it. The round accumulates into the
    /// shape's whole fresh window; the nine-sample ring only prices the median
    /// cost.
    #[cfg(test)]
    pub fn observe(&mut self, graph: &str, micros: u64, tokens: usize, kind: RoundKind) {
        self.observe_at(std::time::Instant::now(), graph, micros, tokens, kind);
    }

    /// [`Self::observe`] with an explicit clock, for tests and receipts.
    pub fn observe_at(
        &mut self,
        now: std::time::Instant,
        graph: &str,
        micros: u64,
        tokens: usize,
        kind: RoundKind,
    ) {
        if kind == RoundKind::Build {
            return;
        }
        let micros = u32::try_from(micros.max(1)).unwrap_or(u32::MAX);
        let tokens = u32::try_from(tokens).unwrap_or(u32::MAX);
        self.rounds = self.rounds.saturating_add(1);
        let leads = {
            let entry = self.shapes.entry(graph.to_string()).or_default();
            let fresh = entry
                .observed_at
                .is_none_or(|observed| now.saturating_duration_since(observed) <= self.ttl);
            if !fresh {
                *entry = ShapeCost::default();
            }
            // The leader is the rung that actually ran *after* it had a full
            // post-probe window. A probe adds a round to a rung below that
            // window, so a probe never takes the lead:
            // `tokens3` must not be displaced by the three-round draw's
            // favourite while it is still bootstrapping).
            let leads = entry.post_count >= ROUND_COST_FULL_SAMPLES as u32;
            let slot = usize::from(entry.next);
            entry.micros[slot] = micros;
            entry.tokens[slot] = tokens;
            entry.next = (entry.next + 1) % ROUND_COST_SAMPLES as u8;
            entry.len = entry.len.saturating_add(1).min(ROUND_COST_SAMPLES as u8);
            entry.total_micros = entry.total_micros.saturating_add(u64::from(micros));
            entry.total_tokens = entry.total_tokens.saturating_add(u64::from(tokens));
            if entry.count >= ROUND_COST_MIN_SAMPLES as u32 {
                entry.post_micros = entry.post_micros.saturating_add(u64::from(micros));
                entry.post_tokens = entry.post_tokens.saturating_add(u64::from(tokens));
                entry.post_count = entry.post_count.saturating_add(1);
            }
            entry.count = entry.count.saturating_add(1);
            entry.observed_at = Some(now);
            leads
        };
        if leads {
            self.leader = Some(graph.to_string());
        }
    }

    /// Record one committed speculative round: its whole-round cost and, on
    /// the one-lane steady path, its acceptance.
    ///
    /// This is the only feed a speculative commit needs. Every serving path
    /// that commits a round — the per-request loop and the serial group round —
    /// calls it, so a new path cannot price the cost table while leaving the
    /// width controller cold. That split is
    /// exactly the GPU failure: the serial group round
    /// served a one-lane C1 cell and called `observe` only, so `rounds()` stayed
    /// 0 and every choice stayed in `CostCalibration`.
    ///
    /// `offered` is the drafts the round actually offered and `accepted` the
    /// prefix it accepted; `lanes` is the wave's lane count. A multi-lane
    /// wave's aggregate offered/accepted is not one draft prefix, so it prices
    /// the cost table only. A build round is not a cost sample and a non-steady
    /// round is not acceptance evidence; both gates live here rather than at
    /// the call sites.
    ///
    /// On the one-lane steady path a round also feeds [`Self::arm_spec_rate_at`]
    /// when it is a real post-calibration round at the controller's chosen
    /// width. The three rounds that calibrate a width's cost and every round
    /// at a width the controller is not serving are excluded: they measure the
    /// width choice, not the arm the next request takes.
    pub fn observe_committed(
        &mut self,
        graph: &str,
        micros: u64,
        tokens: usize,
        offered: usize,
        accepted: usize,
        kind: RoundKind,
        lanes: usize,
    ) {
        self.observe_committed_at(
            std::time::Instant::now(),
            graph,
            micros,
            tokens,
            offered,
            accepted,
            kind,
            lanes,
        );
    }

    /// [`Self::observe_committed`] with an explicit clock, for tests and
    /// receipts.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_committed_at(
        &mut self,
        now: std::time::Instant,
        graph: &str,
        micros: u64,
        tokens: usize,
        offered: usize,
        accepted: usize,
        kind: RoundKind,
        lanes: usize,
    ) {
        self.observe_at(now, graph, micros, tokens, kind);
        if kind != RoundKind::Steady || lanes != 1 {
            return;
        }
        let Some(width) = self.observe_acceptance(graph, micros, offered, accepted) else {
            return;
        };
        if offered != width - 1 || self.width.chosen() != Some(width) {
            return;
        }
        // A chosen-width change or a window older than the TTL starts a new
        // window: the rounds before it priced a rung the model no longer
        // serves, or are too old to be evidence about this configuration.
        let stale = self
            .arm_observed_at
            .is_none_or(|at| now.saturating_duration_since(at) > self.ttl);
        if self.arm_width != Some(width) || stale {
            self.arm_width = Some(width);
            self.arm_rounds = 0;
            self.arm_tokens = 0;
            self.arm_micros = 0;
        }
        self.arm_rounds = self.arm_rounds.saturating_add(1);
        self.arm_tokens = self.arm_tokens.saturating_add(tokens as u64);
        self.arm_micros = self.arm_micros.saturating_add(micros.max(1));
        self.arm_observed_at = Some(now);
    }

    /// The median of the fresh round times for `graph`, or `None` when it is
    /// unmeasured (or every sample is stale).
    #[cfg(test)]
    #[must_use]
    pub fn median(&self, graph: &str) -> Option<u64> {
        self.median_at(std::time::Instant::now(), graph)
    }

    /// [`Self::median`] with an explicit clock.
    #[must_use]
    pub fn median_at(&self, now: std::time::Instant, graph: &str) -> Option<u64> {
        let entry = self.shapes.get(graph)?;
        let observed = entry.observed_at?;
        if now.saturating_duration_since(observed) > self.ttl || entry.len == 0 {
            return None;
        }
        let mut samples = [0u32; ROUND_COST_SAMPLES];
        let len = usize::from(entry.len);
        samples[..len].copy_from_slice(&entry.micros[..len]);
        samples[..len].sort_unstable();
        let middle = len / 2;
        let median = if len % 2 == 0 {
            (u64::from(samples[middle - 1]) + u64::from(samples[middle])).div_ceil(2)
        } else {
            u64::from(samples[middle])
        };
        Some(median)
    }

    /// The whole fresh measured window for `graph`, `None` when the shape is
    /// absent or every sample is stale. This is what the one-lane argmax
    /// fallback ranks at [`ROUND_COST_MIN_SAMPLES`] rounds: every round since
    /// the window's TTL reset, not the nine-round median ring, whose
    /// low-acceptance stretch can price a wide rung below a one-token rung
    /// . The switch decision prices
    /// [`Self::rank_window`], and the dense arm prices the post-calibration
    /// window ([`Self::arm_spec_rate_at`]), not this one.
    #[must_use]
    #[cfg(test)]
    pub fn fresh_window(&self, graph: &str) -> Option<RoundWindow> {
        self.fresh_window_at(std::time::Instant::now(), graph)
    }

    /// [`Self::fresh_window`] with an explicit clock.
    #[must_use]
    pub fn fresh_window_at(&self, now: std::time::Instant, graph: &str) -> Option<RoundWindow> {
        let entry = self.shapes.get(graph)?;
        let observed = entry.observed_at?;
        if now.saturating_duration_since(observed) > self.ttl || entry.count == 0 {
            return None;
        }
        Some(RoundWindow {
            samples: usize::try_from(entry.count).unwrap_or(usize::MAX),
            micros: entry.total_micros,
            tokens: entry.total_tokens,
        })
    }

    /// The post-probe ranking window for `graph`: the rounds served after its
    /// first [`ROUND_COST_MIN_SAMPLES`] probes, `None` until it has
    /// [`ROUND_COST_FULL_SAMPLES`] of them (or the shape is absent/stale).
    ///
    /// This is the one-lane switch decision's price. The
    /// three probe rounds are a seed, not evidence of service: including them
    /// priced `tokens5` at 242.8 tok/s from its draw and ~196 tok/s after five
    /// steady rounds, against its 166.8 steady rate. The window grows with the
    /// rung's own rounds, so the incumbent's price is stable while it serves.
    #[must_use]
    #[cfg(test)]
    pub fn rank_window(&self, graph: &str) -> Option<RoundWindow> {
        self.rank_window_at(std::time::Instant::now(), graph)
    }

    /// [`Self::rank_window`] with an explicit clock.
    #[must_use]
    pub fn rank_window_at(&self, now: std::time::Instant, graph: &str) -> Option<RoundWindow> {
        let entry = self.shapes.get(graph)?;
        let observed = entry.observed_at?;
        // A rung is rankable only at its three probes plus the eight post-probe
        // rounds; below that it is a probe candidate, not a price.
        if now.saturating_duration_since(observed) > self.ttl
            || entry.count < ROUND_COST_RANK_SAMPLES as u32
        {
            return None;
        }
        Some(RoundWindow {
            samples: usize::try_from(entry.post_count).unwrap_or(usize::MAX),
            micros: entry.post_micros,
            tokens: entry.post_tokens,
        })
    }

    /// The served one-lane speculative rate the dense arm may price.
    ///
    /// The dense fallback may take a whole request only against a speculative
    /// rate this boot measured over a **real post-calibration window**, never
    /// against a calibration or sweep sample. The window is:
    ///
    /// * with the width controller on (the default): the steady one-lane
    ///   rounds served at the controller's chosen width after that width's
    ///   three-round cost calibration ([`Self::arm_rounds`]);
    /// * with the controller off (`EMBER_MTP_WIDTH_CONTROLLER=0`): the
    ///   post-probe ranking window of the rung the legacy switch rule serves
    ///   ([`Self::rank_window`] at [`Self::leader`]), whose first three probe
    ///   rounds are excluded.
    ///
    /// Both windows require [`ARM_SPEC_MIN_ROUNDS`] rounds and are `None` when
    /// their last round is older than [`ROUND_COST_TTL`]. The TTL is the
    /// re-probe: a boot that chose dense cannot serve longer than that without
    /// one speculative request, whose rounds start a fresh window and can
    /// return the arm when the costs recover. The controller's window is also
    /// `None` once [`WidthController::chosen`] has moved off [`Self::arm_width`]:
    /// the rounds were served at a rung the model no longer holds.
    #[must_use]
    pub fn arm_spec_rate_at(&self, now: std::time::Instant) -> Option<f32> {
        let window = if self.width_controller {
            if self.arm_width != self.width.chosen()
                || self
                    .arm_observed_at
                    .is_none_or(|at| now.saturating_duration_since(at) > self.ttl)
            {
                return None;
            }
            RoundWindow {
                samples: usize::try_from(self.arm_rounds).unwrap_or(usize::MAX),
                micros: self.arm_micros,
                tokens: self.arm_tokens,
            }
        } else {
            let leader = self.leader.as_deref()?;
            if SpecGraph::from_name(leader).is_none_or(|graph| graph.batch != 1) {
                return None;
            }
            self.rank_window_at(now, leader)?
        };
        if window.samples < ARM_SPEC_MIN_ROUNDS {
            return None;
        }
        let rate = window.rate() as f32;
        (rate.is_finite() && rate > 0.0).then_some(rate)
    }
}

/// Most request rows one cohort observation can name.
pub const MAX_COHORT_LANES: usize = 64;

/// Whether a round's wall time is a steady-state rate sample.
///
/// A round that builds or instantiates its graph pays a one-time capture. The
/// measured cost is 12-24x a steady round — 185-201 ms against the 15.7 ms
/// `tokens8` round — and it happens once per boot
/// per graph. Recording it as a rate made a four-round cold probe price
/// speculation at ~5 tok/s and sent the next seven one-lane requests dense
/// and the same capture sample priced its shape at 24x
/// its steady round in the width chooser. Both consumers ignore it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundKind {
    /// The launch hit an executable that was already built.
    Steady,
    /// The round built or instantiated its graph.
    Build,
}

impl RoundKind {
    /// Classify a round by how many graph builds ran inside it.
    #[must_use]
    pub fn from_builds(builds: u64) -> Self {
        if builds == 0 {
            Self::Steady
        } else {
            Self::Build
        }
    }
}

/// One measured speculative or dense round for a cohort of `lanes` requests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CohortSample {
    /// Requests in the round.
    pub lanes: usize,
    /// Tokens the round emitted across the cohort.
    pub tokens: usize,
    /// Wall time from the first staged byte to the committed outcome.
    pub micros: u64,
}

impl CohortSample {
    #[must_use]
    pub fn new(lanes: usize, tokens: usize, micros: u64) -> Self {
        Self {
            lanes,
            tokens,
            micros,
        }
    }
}

/// Samples kept per arm and cohort width. Nine is the reference's replay
/// window (`helios/src/scheduler/cost.rs:58-86`); the bound is what keeps one
/// transient round from pricing the arm forever.
pub const RATE_WINDOW: usize = 9;

/// A bounded window of measured rounds for one arm.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RateWindow {
    pub(crate) samples: [Option<CohortSample>; RATE_WINDOW],
    next: u8,
    len: u8,
}

impl RateWindow {
    /// Record one steady round; the oldest sample drops when the window is full.
    pub fn push(&mut self, sample: CohortSample) {
        self.samples[usize::from(self.next)] = Some(sample);
        self.next = (self.next + 1) % RATE_WINDOW as u8;
        self.len = self.len.saturating_add(1).min(RATE_WINDOW as u8);
    }

    #[allow(dead_code)]
    #[must_use]
    pub fn len(&self) -> usize {
        usize::from(self.len)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The window's emitted tokens per second: `sum(tokens) / sum(micros)`.
    ///
    /// This is the rate the arm decision compares, and it is the throughput the
    /// arm actually served across the window. It is deliberately **not** the
    /// median of each round's own `tokens / micros`. A speculative round's
    /// emitted count is variable — the 7-draft C1 round emitted 1 token on 27 %
    /// of rounds and 2 on another 27 % — so the
    /// median of per-round rates prices the arm at its *median round*
    /// (2 tokens / 15.769 ms = 126.8 tok/s), not at its 173.5 tok/s, and a
    /// speculative arm that is 17 % faster than the dense step loses by
    /// construction while a dense step (always one token) is priced exactly.
    /// The nine-sample window bounds how far one transient round can move the
    /// rate; a round that built its graph never enters ([`RoundKind`]).
    #[must_use]
    pub fn rate(&self) -> Option<f32> {
        let mut tokens = 0usize;
        let mut micros = 0u64;
        for sample in self.samples.iter().flatten() {
            tokens += sample.tokens;
            micros += sample.micros;
        }
        if micros == 0 {
            return None;
        }
        Some(tokens as f32 * 1_000_000.0 / micros as f32)
    }

    /// The fastest single sample's rate, tokens per second.
    ///
    /// The probe cadence uses this bound. The window's aggregate
    /// [`Self::rate`] is never above its best sample, so while the speculative
    /// rate clears this sample by the margin the *current* window cannot win
    /// the decision, and re-sampling the arm would spend a whole request to
    /// confirm it. The bound is not a promise about a future sample: the
    /// window that replaces this one contains it, so one fast dense step can
    /// still lift the aggregate over the margin. The cadence therefore treats
    /// it as a cost test and caps how many probes it suppresses (see
    /// [`DENSE_PROBE_SKIP_LIMIT`]). A slow sample does not hide a fast one,
    /// which keeps the probe alive for a close race.
    #[must_use]
    pub fn best_rate(&self) -> Option<f32> {
        self.samples
            .iter()
            .flatten()
            .filter(|sample| sample.micros > 0)
            .map(|sample| sample.tokens as f32 * 1_000_000.0 / sample.micros as f32)
            .reduce(f32::max)
    }

    /// The most recent sample, for a trace line that names the current round.
    #[allow(dead_code)]
    #[must_use]
    pub fn latest(&self) -> Option<CohortSample> {
        if self.len == 0 {
            return None;
        }
        let latest = (usize::from(self.next) + RATE_WINDOW - 1) % RATE_WINDOW;
        self.samples[latest]
    }
}
