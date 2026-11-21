//! The dense/speculative arm policy and the per-request verification surface.
use super::*;

/// The measured dense-versus-speculative admission policy.
///
/// The switch is off by default. When enabled, it needs a measured
/// speculative round and a measured dense step for the **same cohort width**
/// before it will move a request. Each arm keeps a nine-sample window of steady
/// rounds and is priced by `sum(tokens) / sum(micros)` over that window: the
/// throughput it actually served ([`RateWindow::rate`]).
///
/// A one-lane request with a planned speculative catalogue is never sent dense
/// on the strength of a calibration or sweep sample. [`Self::with_width_model`]
/// replaces the aggregate speculative window with the post-calibration window
/// at the controller's chosen width ([`RoundCosts::arm_spec_rate_at`]), and the
/// dense arm may take the request only when that window has
/// [`ARM_SPEC_MIN_ROUNDS`] rounds and is at least [`DEFAULT_SPECULATION_MARGIN`]
/// behind the measured dense step. Before then — and whenever the window is
/// older than [`ROUND_COST_TTL`] — the request is served speculatively. That
/// TTL is the re-probe: one speculative request after a dense run starts a
/// fresh window, so a bad window cannot pin a boot to dense.
///
/// Every sample comes from a real request served on the sampled arm — there is
/// no post-answer or tail probing. A cold boot's first one-lane request is
/// dense and fills the dense window; the next one is served speculatively, so
/// the MTP ladder's prefill writes its state block and its rounds fill the
/// speculative window. After both windows exist, the losing arm is re-sampled
/// every [`Self::probe_interval`] one-lane requests by serving that whole
/// request on the losing arm, except that a dense probe is skipped while no
/// dense sample can reverse the decision ([`Self::take_probe`]).
///
/// A boot that carried the previous boot's dense window ([`Self::seed_dense_prior`])
/// skips the calibration request; the first real dense step replaces it.
///
/// Two invariants make a speculative request the only safe source of a
/// speculative sample: the MTP ladder's own prefill writes the 8-row
/// speculative state block, and each round stages pages from the request's
/// validated page window. A launch outside that prefill/window pair has no
/// valid state to read.
///
/// `EMBER_MTP_SPEC_ROUND_US`, `EMBER_MTP_DENSE_STEP_US`,
/// `EMBER_MTP_COST_LANES` and `EMBER_MTP_SPEC_TOKENS` seed one sample per arm
/// from a receipt.
///
/// The policy is always active for a `--mtp` boot: there is no environment
/// switch that can leave speculation unmeasured. `EMBER_MTP_DENSE_FALLBACK=1`
/// forces every cohort dense (the receipt's control arm); it can only make the
/// service use less speculation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DenseFallbackPolicy {
    /// Force every cohort onto the dense graphs.
    pub force_dense: bool,
    /// Recent speculative round rates, indexed by cohort width.
    pub spec: [RateWindow; MAX_COHORT_LANES + 1],
    /// Recent dense step rates, indexed by cohort width.
    pub dense: [RateWindow; MAX_COHORT_LANES + 1],
    /// The one-lane dense window was carried from the previous boot; the first
    /// real one-lane dense step replaces it ([`Self::observe_dense`]).
    pub dense_seeded: bool,
    /// A speculative rate must exceed the dense rate by this factor.
    pub margin: f32,
    /// The one-lane speculative rate measured over the post-calibration
    /// window at the controller's chosen width, when there is one
    /// ([`RoundCosts::arm_spec_rate_at`]). Unlike the aggregate `spec[1]` window,
    /// it contains no calibration, sweep or other-width round.
    pub measured_spec_rate: Option<f32>,
    /// [`Self::measured_spec_rate`] is the only rate the dense arm may price.
    /// Set by [`Self::with_width_model`]; policy tables built by a test or a
    /// receipt seed keep their `spec[lanes]` window.
    pub require_arm_window: bool,
    /// One-lane requests between real-request samples of the losing arm.
    pub probe_interval: u32,
    /// One-lane requests completed since the last scheduled probe.
    pub requests_since_probe: u32,
    /// Scheduled probes the dense skip has suppressed since the last dense
    /// probe was issued, at most [`DENSE_PROBE_SKIP_LIMIT`].
    pub dense_skips: u32,
    /// Largest live cohort eligible for sidecar prefill and masked decode.
    /// Zero selects the dense multi-lane control. The board compares the
    /// boot limit across ranks before applying it to the agreed decode set.
    pub cohort_mask_limit: usize,
    /// Occupancies priced by the opt-in wide profile. An unpriced occupancy
    /// outside the legacy cap keeps the ordinary dense admission rule.
    pub mask_widths: u64,
}

/// Rounds the post-calibration speculative window needs before the dense arm
/// may take a whole request.
///
/// One C1 request serves 150-250 rounds at the scoreboard's 512-token cell, so
/// 64 rounds is a real steady window rather than a sweep draw, and it fits
/// inside the first speculative request: a boot whose speculative arm is
/// genuinely slower still reaches the dense decision on its second measured
/// request. Below 64 the arm stays speculative; a 16-token cold probe or the
/// 21-round cost sweep cannot flip it.
pub const ARM_SPEC_MIN_ROUNDS: usize = 64;

/// The one-lane speculative arm must beat the measured dense step by 10 %.
/// The comparison is between the two window rates, so the margin is the noise
/// guard above the measured throughput.
pub const DEFAULT_SPECULATION_MARGIN: f32 = 1.10;

/// Probe the losing arm after this many one-lane requests. Eight requests is
/// long enough to observe a new steady state and short enough that a changed
/// package or prompt distribution is re-priced while the cell runs.
pub const DEFAULT_PROBE_INTERVAL: u32 = 8;

/// A dense probe is skipped at most this many scheduled probes in a row.
///
/// [`RateWindow::best_rate`] bounds the samples a dense window *holds*, not the
/// sample a future request would add: one fast dense step can lift the
/// aggregate over the margin. At C1 the only producers of a width-1 dense
/// sample are the boot calibration and dense waves, and a skipped probe steers
/// no request dense, so without a floor a sustained dense improvement could go
/// unmeasured for the life of the cell. Three keeps three of every four
/// scheduled probes skipped and re-measures dense at least every four
/// intervals (32 one-lane requests at the default 8).
pub const DENSE_PROBE_SKIP_LIMIT: u32 = 3;

impl Default for DenseFallbackPolicy {
    fn default() -> Self {
        Self {
            force_dense: false,
            spec: [RateWindow::default(); MAX_COHORT_LANES + 1],
            dense: [RateWindow::default(); MAX_COHORT_LANES + 1],
            dense_seeded: false,
            margin: DEFAULT_SPECULATION_MARGIN,
            measured_spec_rate: None,
            require_arm_window: false,
            probe_interval: DEFAULT_PROBE_INTERVAL,
            requests_since_probe: 0,
            dense_skips: 0,
            cohort_mask_limit: 0,
            mask_widths: 0,
        }
    }
}

/// Which decode arm one MTP-eligible admission takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecArm {
    Dense,
    Speculative,
}

/// Why [`SpecArm`] was chosen. Every branch is named in the admission trace so
/// a receipt can tell "never measured" from "measured and lost".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArmReason {
    /// No cohort, or a multi-lane cohort outside the enabled mask range.
    MultiLane,
    /// `EMBER_MTP_DENSE_FALLBACK=1` forced the dense graphs.
    Forced,
    /// The one-lane dense sample is still missing; measure it first.
    CalibrateDense,
    /// Both rates were measured and the spec arm lost.
    MeasuredDense,
    /// Both rates were measured and the spec arm won by the margin.
    MeasuredSpeculative,
    /// The cadence selected the speculative arm as the calibration sample for
    /// this request, or the post-calibration window is not yet evidence (fewer
    /// than [`ARM_SPEC_MIN_ROUNDS`] rounds, or older than [`ROUND_COST_TTL`]).
    /// The request itself is served speculatively, so the MTP ladder prefills
    /// its state block and every round lands in that request's own validated
    /// page window.
    ProbeSpeculative,
    /// Under the cohort mask a dense prefill would make its wave dense, and
    /// `demote_dense_wave` would then drop every sibling's sidecar; the
    /// admission keeps a sidecar even where the dense rate wins the table.
    CohortSidecar,
    /// The cadence selected the dense arm as the calibration sample for this
    /// request: the request itself is served dense, so its steps fill the dense
    /// window from real output.
    ProbeDense,
    /// Both rates exist but no acceptance estimate prices the round; the
    /// dense arm is the only safe choice.
    NoAcceptance,
    /// This boot has no speculative catalog; the dense graphs are the only
    /// ones that exist.
    NotEligible,
    /// The step plan carried the leader's table and arm; this rank did not
    /// measure the launch that chose it.
    Planned,
    /// The lane's own prefill wrote this arm's state block. A step that prices
    /// no prefill reports the arm its decode lanes run instead of reading a
    /// timing table for a prefill it will not make.
    Prefilled,
    /// This lane restored a dense-staged checkpoint, so its prefill must run
    /// the dense arm: the row holds ordinary-execution bytes and no draft
    /// state. The cohort shrank after admission (a wave whose siblings left),
    /// so the arm table alone might have chosen speculative.
    DenseCheckpoint,
    /// This rank is part of a world but the request has no step plan (the
    /// single-request path). The arm is forced dense so no rank-local timing
    /// table can choose a different speculative graph before the request is
    /// planned.
    WorldUnplanned,
}

impl ArmReason {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MultiLane => "multi-lane",
            Self::Forced => "forced",
            Self::CalibrateDense => "calibration-dense",
            Self::MeasuredDense => "measured-dense",
            Self::MeasuredSpeculative => "measured-speculative",
            Self::ProbeSpeculative => "probe-speculative",
            Self::CohortSidecar => "cohort-sidecar",
            Self::ProbeDense => "probe-dense",
            Self::NoAcceptance => "no-acceptance",
            Self::NotEligible => "not-eligible",
            Self::Planned => "planned",
            Self::Prefilled => "prefilled",
            Self::DenseCheckpoint => "dense-checkpoint",
            Self::WorldUnplanned => "world-unplanned",
        }
    }
}

impl DenseFallbackPolicy {
    #[must_use]
    pub fn mask_includes(&self, cohort: usize) -> bool {
        cohort >= 1
            && (cohort <= self.cohort_mask_limit
                || (cohort < 64 && self.mask_widths & (1u64 << cohort) != 0))
    }

    /// Seed one cohort width from measured receipt values.
    #[must_use]
    pub fn seeded(lanes: usize, spec_micros: u64, spec_tokens: usize, dense_micros: u64) -> Self {
        let mut policy = Self::default();
        policy.observe_spec(lanes, spec_tokens, spec_micros, RoundKind::Steady);
        policy.observe_dense(lanes, dense_micros, RoundKind::Steady);
        policy
    }

    /// Record a committed speculative round's wall time and emitted tokens.
    /// The window keeps the last nine steady rounds; the decision uses their
    /// served rate ([`RateWindow::rate`]). A round that built its graph is
    /// dropped: its wall time is a one-time capture, not a rate (see
    /// [`RoundKind`]).
    pub fn observe_spec(&mut self, lanes: usize, tokens: usize, micros: u64, kind: RoundKind) {
        if kind == RoundKind::Build {
            return;
        }
        if (1..=MAX_COHORT_LANES).contains(&lanes) && micros > 0 {
            self.spec[lanes].push(CohortSample::new(lanes, tokens, micros));
        }
    }

    /// Whether the speculative window's rate is below the dense window's rate
    /// times `margin`.
    ///
    /// The compared quantities are measured window rates from
    /// [`RateWindow::rate`]: emitted tokens per second served by whole
    /// speculative rounds versus by whole dense steps. When
    /// [`Self::require_arm_window`] is set, only a one-lane cohort uses
    /// [`Self::measured_spec_rate`]; if it is absent, the one-lane arm stays
    /// put. A multi-lane cohort uses its own `spec[lanes]` window, which the
    /// one-lane controller's chosen width says nothing about. A test or receipt
    /// seed falls back to its own `spec[lanes]` window.
    ///
    /// `expected_tokens` only gates the decision (a cohort with no acceptance
    /// estimate abstains); it does not replace either measured rate. No samples
    /// abstain (return false). Within [`Self::cohort_mask_limit`] the answer only
    /// names the losing measured arm ([`ArmReason::CohortSidecar`]): the arm
    /// itself stays speculative.
    #[must_use]
    pub fn prefer_dense(&self, lanes: usize, expected_tokens: Option<f32>) -> bool {
        if lanes == 0 || lanes > MAX_COHORT_LANES {
            return false;
        }
        if expected_tokens.is_none_or(|tokens| !tokens.is_finite() || tokens <= 0.0) {
            return false;
        }
        let spec_rate = if lanes == 1 && self.require_arm_window {
            let Some(rate) = self.measured_spec_rate else {
                return false;
            };
            rate
        } else if lanes == 1 {
            let Some(rate) = self.measured_spec_rate.or_else(|| self.spec[1].rate()) else {
                return false;
            };
            rate
        } else {
            let Some(rate) = self.spec[lanes].rate() else {
                return false;
            };
            rate
        };
        let Some(dense_rate) = self.dense[lanes].rate() else {
            return false;
        };
        spec_rate < dense_rate * self.margin
    }

    /// Price the arm from the width controller's post-calibration window.
    ///
    /// [`RoundCosts::arm_spec_rate_at`] is the served rate at the controller's
    /// chosen width after that width's cost calibration. When it is `None` —
    /// fewer than [`ARM_SPEC_MIN_ROUNDS`] rounds, or the window is older than
    /// [`ROUND_COST_TTL`] — the arm has no measured speculative rate and
    /// [`Self::arm`] serves the next one-lane request speculatively. The
    /// aggregate `spec[1]` window is deliberately not a fallback: it holds the
    /// sweep's rounds, and pricing it sent boot B of `SPLIT WAVE 0 GPU` dense
    /// .
    #[must_use]
    pub fn with_width_model(self, round_costs: &RoundCosts) -> Self {
        self.with_width_model_at(std::time::Instant::now(), round_costs)
    }

    /// [`Self::with_width_model`] with an explicit clock, for tests and
    /// receipts that need the window's TTL boundary.
    #[must_use]
    pub(crate) fn with_width_model_at(
        mut self,
        now: std::time::Instant,
        round_costs: &RoundCosts,
    ) -> Self {
        self.measured_spec_rate = round_costs.arm_spec_rate_at(now);
        self.require_arm_window = true;
        self
    }

    /// Choose the decode arm for one admission.
    ///
    /// `cohort` is the admission cohort, so this prices a **prefill**; the
    /// step plan carries each lane's own arm (`StepPlan::arms`). The
    /// never-lose rule by construction:
    ///
    /// * within [`Self::cohort_mask_limit`], an eligible admission prefills a
    ///   sidecar. A missing window or acceptance estimate is a probe; a
    ///   measured dense win keeps the sidecar for the masked decode guard;
    /// * outside that limit, two or more lanes prefill dense before any
    ///   table is read;
    /// * with masking off, a cold first one-lane request is dense. A carried
    ///   window ([`Self::seed_dense_prior`]) starts at the next bullet;
    /// * once the dense window exists but the speculative window does not,
    ///   the next one-lane request is served speculatively. That request's MTP
    ///   prefill writes the speculative state block and its own rounds fill
    ///   the missing window; the arm is the same plain table read on every
    ///   rank, so no rank-local probe can disagree. The official scheduler
    ///   seeds the same case from `0.5^(depth+1)` and explores an unmeasured
    ///   shape (`speculation.rs:102-106`, `utility.rs:100-118`);
    /// * after both windows exist the measured window rates decide, with
    ///   [`Self::take_probe`] re-sampling the losing arm every
    ///   `probe_interval` requests while that sample can still change the
    ///   decision; a dense probe far behind the speculative rate is skipped;
    /// * the one-lane dense arm can win only against
    ///   [`Self::measured_spec_rate`]. While that window is short of
    ///   [`ARM_SPEC_MIN_ROUNDS`] or aged past [`ROUND_COST_TTL`], the next
    ///   one-lane request is the bounded re-probe, not a sweep decision.
    ///
    /// `expected_tokens` prices the round from the last committed acceptance
    /// (or the prior before the first round). Under the mask it only names the
    /// reason: an unpriceable round is [`ArmReason::ProbeSpeculative`], never
    /// dense. With the switch off, `None` keeps the dense arm: an unpriceable
    /// round is never taken. After both windows exist, [`Self::prefer_dense`]
    /// prices the spec arm by [`Self::measured_spec_rate`] on one lane and by
    /// `spec[cohort]` above one lane.
    #[must_use]
    pub fn arm(&self, cohort: usize, expected_tokens: Option<f32>) -> (SpecArm, ArmReason) {
        if self.force_dense {
            return (SpecArm::Dense, ArmReason::Forced);
        }
        if cohort == 0 {
            return (SpecArm::Dense, ArmReason::MultiLane);
        }
        if self.mask_includes(cohort) {
            if cohort > MAX_COHORT_LANES
                || self.spec[cohort].is_empty()
                || expected_tokens.is_none()
            {
                return (SpecArm::Speculative, ArmReason::ProbeSpeculative);
            }
            return if self.prefer_dense(cohort, expected_tokens) {
                (SpecArm::Speculative, ArmReason::CohortSidecar)
            } else {
                (SpecArm::Speculative, ArmReason::MeasuredSpeculative)
            };
        }
        if cohort > MAX_COHORT_LANES || cohort != 1 {
            return (SpecArm::Dense, ArmReason::MultiLane);
        }
        if self.dense[1].is_empty() {
            return (SpecArm::Dense, ArmReason::CalibrateDense);
        }
        if self.spec[1].is_empty() {
            return if expected_tokens.is_none() {
                (SpecArm::Dense, ArmReason::NoAcceptance)
            } else {
                (SpecArm::Speculative, ArmReason::ProbeSpeculative)
            };
        }
        if expected_tokens.is_none() {
            return (SpecArm::Dense, ArmReason::NoAcceptance);
        }
        if self.require_arm_window && self.measured_spec_rate.is_none() {
            return (SpecArm::Speculative, ArmReason::ProbeSpeculative);
        }
        if self.prefer_dense(1, expected_tokens) {
            (SpecArm::Dense, ArmReason::MeasuredDense)
        } else {
            (SpecArm::Speculative, ArmReason::MeasuredSpeculative)
        }
    }

    /// The arm the NEXT REAL REQUEST should be served on to keep the samples
    /// honest, if any.
    ///
    /// Sampling is done by serving a whole request on the sampled arm; nothing
    /// is measured after an answer. On one lane the first request is dense and
    /// fills the dense window (`None` here: [`Self::arm`] already chose
    /// dense). Once the dense window exists but the speculative one does not,
    /// the next request is served speculatively, so the MTP ladder prefills
    /// the speculative state block and its rounds fill the spec window. Once
    /// both windows exist, the arm with the lower rate — the one the decision
    /// is about to reject — is re-sampled every `probe_interval` requests by
    /// serving that request on the losing arm. On one lane the spec side uses
    /// the same post-calibration window ([`Self::measured_spec_rate`]) as
    /// [`Self::arm`] when the planner set it — the aggregate `spec[1]` window
    /// holds the sweep and cannot name a loser — so the probe and the decision
    /// cannot disagree about which arm lost.
    ///
    /// Within the mask limit the boundary guard, not a whole-request dense
    /// probe, samples the alternative.
    ///
    /// A **dense** probe is skipped while the speculative rate clears the dense
    /// window's best sample ([`RateWindow::best_rate`]) by
    /// [`DenseFallbackPolicy::margin`]: that window cannot win the decision as
    /// it stands, so the probe would spend a whole request on the arm it is
    /// about to reject (at C1 a 365-token turn at 150.1 tok/s instead of 400,
    /// the agent replay's p95 turn,. The bound covers
    /// the samples the window holds, not the sample a future request would add,
    /// so the skip is capped at [`DENSE_PROBE_SKIP_LIMIT`] scheduled probes in
    /// a row: a sustained dense improvement is still measured, and a dense
    /// sample that could win reopens the cadence on the next interval.
    #[must_use]
    pub fn take_probe(&mut self, cohort: usize, active: SpecArm) -> Option<SpecArm> {
        if self.force_dense || cohort == 0 || cohort > MAX_COHORT_LANES {
            return None;
        }
        if self.mask_includes(cohort) {
            return None;
        }
        if cohort != 1 {
            return None;
        }
        if self.spec[cohort].is_empty() && self.dense[cohort].is_empty() {
            // The first real request is dense and fills the dense window.
            return None;
        }
        if self.spec[cohort].is_empty() {
            return (active != SpecArm::Speculative).then_some(SpecArm::Speculative);
        }
        if self.dense[cohort].is_empty() {
            // This request is already dense and will fill the window.
            return None;
        }
        self.requests_since_probe = self.requests_since_probe.saturating_add(1);
        if self.requests_since_probe < self.probe_interval.max(1) {
            return None;
        }
        self.requests_since_probe = 0;
        let spec_rate = if self.require_arm_window {
            self.measured_spec_rate?
        } else {
            self.measured_spec_rate.or_else(|| self.spec[1].rate())?
        };
        let dense_rate = self.dense[cohort].rate()?;
        if spec_rate < dense_rate {
            // Speculative is the losing arm; a whole-request sample is the
            // only thing that can change its window.
            self.dense_skips = 0;
            return (active != SpecArm::Speculative).then_some(SpecArm::Speculative);
        }
        // Dense is the losing arm. A request already on it is never told to
        // sample itself; check that before the skip so a dense request does not
        // consume the skip budget.
        if active == SpecArm::Dense {
            return None;
        }
        // A whole-request dense probe is worth its cost while a dense sample
        // could still reverse the decision: the speculative rate must clear
        // the dense arm's best sample by the margin `prefer_dense` applies.
        // That bound covers the samples the window holds, not the sample a
        // future request would add, so the skip is capped: a skipped probe
        // steers no request dense, and one fast dense step could lift the
        // aggregate over the margin.
        let dense_best = self.dense[cohort].best_rate()?;
        if spec_rate >= dense_best * self.margin && self.dense_skips < DENSE_PROBE_SKIP_LIMIT {
            self.dense_skips += 1;
            return None;
        }
        self.dense_skips = 0;
        Some(SpecArm::Dense)
    }

    /// [`Self::expected_emitted_for`] for a live lane slice.
    #[cfg(test)]
    #[must_use]
    pub fn expected_emitted(
        lanes: &[ServingLane],
        depth: usize,
        estimate: AcceptanceEstimate,
    ) -> Option<f32> {
        let live = lanes.iter().filter(|lane| !lane.lane.is_finished()).count();
        Self::expected_emitted_for(live, depth, estimate)
    }

    /// [`Self::expected_emitted`] for an admission that has a cohort size but
    /// no sidecar yet.
    #[must_use]
    pub fn expected_emitted_for(
        cohort: usize,
        depth: usize,
        estimate: AcceptanceEstimate,
    ) -> Option<f32> {
        if depth == 0 || cohort == 0 || (estimate.offered == 0 && !estimate.prior) {
            return None;
        }
        let depth = if estimate.prior {
            depth
        } else {
            depth.min(estimate.offered as usize)
        };
        let per_lane = 1.0 + estimate.survival(depth).iter().sum::<f32>();
        Some(per_lane * cohort as f32)
    }
}

/// `EMBER_MTP_DENSE_FALLBACK=1` (also `on`, `true`, `yes`) forces every
/// MTP-eligible cohort onto the dense graphs. Unset leaves the measured
/// one-lane policy in charge.
#[must_use]
pub fn force_dense_requested() -> bool {
    std::env::var("EMBER_MTP_DENSE_FALLBACK").is_ok_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        )
    })
}

/// The boot policy: the force-dense switch, the margin and any receipt-seeded
/// samples.
///
/// Seeding is deliberately all-or-nothing for one cohort width: a partial seed
/// (a speculative cost without a dense cost) still calibrates.
#[must_use]
pub fn seeded_dense_fallback(verification: &VerificationPolicy) -> DenseFallbackPolicy {
    let margin = std::env::var("EMBER_MTP_SPEC_MARGIN")
        .ok()
        .and_then(|value| value.trim().parse::<f32>().ok())
        .filter(|value| value.is_finite() && *value > 0.0)
        .unwrap_or(DEFAULT_SPECULATION_MARGIN);
    let probe_interval = std::env::var("EMBER_MTP_PROBE_REQUESTS")
        .ok()
        .and_then(|value| value.trim().parse::<u32>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(DEFAULT_PROBE_INTERVAL);
    let mut policy = DenseFallbackPolicy {
        force_dense: force_dense_requested(),
        margin,
        probe_interval,
        // A fixed or draft-free boot cannot execute the priced cohort round.
        cohort_mask_limit: if verification.adaptive
            && verification.draft_tokens != 0
            && crate::mtp_cohort::cohort_mask_enabled()
        {
            crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT
        } else {
            0
        },
        ..DenseFallbackPolicy::default()
    };
    let read = |name: &str| -> Option<u64> {
        std::env::var(name)
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
    };
    let (Some(lanes), Some(spec_micros), Some(dense_micros)) = (
        read("EMBER_MTP_COST_LANES"),
        read("EMBER_MTP_SPEC_ROUND_US"),
        read("EMBER_MTP_DENSE_STEP_US"),
    ) else {
        return policy;
    };
    let lanes = lanes as usize;
    if !(1..=MAX_COHORT_LANES).contains(&lanes) {
        return policy;
    }
    let tokens = read("EMBER_MTP_SPEC_TOKENS").unwrap_or(lanes as u64).max(1) as usize;
    let sampled = DenseFallbackPolicy::seeded(lanes, spec_micros, tokens, dense_micros);
    policy.spec = sampled.spec;
    policy.dense = sampled.dense;
    policy
}

/// The requested DSpark policy flags, before the catalog supplies defaults.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VerificationRequest {
    pub draft_tokens: Option<usize>,
    pub adaptive: Option<bool>,
    pub max_verification_tokens: Option<usize>,
    pub alpha: Option<f32>,
}

impl VerificationRequest {
    /// Reject flag combinations that cannot describe a servable policy. This
    /// runs before `--mtp` reads a package, so a typo is a typed refusal
    /// rather than a silently ignored flag.
    pub fn validate(&self, mtp: bool) -> std::result::Result<(), PolicyRefusal> {
        if !mtp {
            if self.draft_tokens.is_some()
                || self.adaptive.is_some()
                || self.max_verification_tokens.is_some()
                || self.alpha.is_some()
            {
                return Err(PolicyRefusal::MtpFlagsRequireMtp);
            }
            return Ok(());
        }
        if let Some(drafts) = self.draft_tokens {
            if drafts > MAX_SPECULATIVE_DRAFTS {
                return Err(PolicyRefusal::DraftTokensOutOfRange {
                    requested: drafts,
                    max: MAX_SPECULATIVE_DRAFTS,
                });
            }
            if drafts == 0
                && (self.adaptive == Some(true)
                    || self.max_verification_tokens.unwrap_or(0) != 0
                    || self.alpha.is_some())
            {
                return Err(PolicyRefusal::ZeroDepthConflict);
            }
        }
        if let Some(alpha) = self.alpha {
            if !alpha.is_finite() || alpha <= 0.0 {
                return Err(PolicyRefusal::AlphaInvalid { alpha });
            }
        }
        if self.adaptive == Some(false) {
            if self.max_verification_tokens.unwrap_or(0) != 0 {
                return Err(PolicyRefusal::BudgetRequiresAdaptive {
                    budget: self.max_verification_tokens.unwrap_or(0),
                });
            }
            if self.alpha.is_some() {
                return Err(PolicyRefusal::AlphaRequiresAdaptive);
            }
        }
        Ok(())
    }

    /// `--mtp-draft-tokens 0` selects the package's ordinary graphs; the draft
    /// weights stay loaded but no speculative round runs.
    #[must_use]
    pub fn is_dense(&self) -> bool {
        self.draft_tokens == Some(0)
    }

    /// Resolve catalog defaults: captured draft depth, and adaptive mode only
    /// for a packed catalog. A fixed-width request is the compatibility arm
    /// for rectangular packages; an adaptive budget is valid only when
    /// adaptive verification is on.
    pub fn resolve(
        &self,
        catalog: &SpeculativeCatalog,
    ) -> std::result::Result<VerificationPolicy, PolicyRefusal> {
        let max_drafts = catalog.max_drafts();
        let draft_tokens = self.draft_tokens.unwrap_or(max_drafts).min(max_drafts);
        let adaptive = self.adaptive.unwrap_or(catalog.is_packed());
        let max_verification_tokens = self.max_verification_tokens.unwrap_or(0);
        let alpha = self.alpha.unwrap_or(1.0);
        if !adaptive {
            if max_verification_tokens != 0 {
                return Err(PolicyRefusal::BudgetRequiresAdaptive {
                    budget: max_verification_tokens,
                });
            }
            if self.alpha.is_some() {
                return Err(PolicyRefusal::AlphaRequiresAdaptive);
            }
        }
        let policy = VerificationPolicy {
            draft_tokens,
            adaptive,
            max_verification_tokens,
            alpha,
        };
        policy.validate()?;
        Ok(policy)
    }
}

pub(crate) const MAX_SPECULATIVE_DRAFTS: usize = MAX_SPECULATIVE_WIDTH - 1;

/// One concrete serving policy after [`VerificationRequest::resolve`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VerificationPolicy {
    /// Maximum draft tokens per round, including the zero-draft width-one
    /// continuation. The pending token is not a draft.
    pub draft_tokens: usize,
    /// Size the width from observed acceptance and captured round cost.
    pub adaptive: bool,
    /// Total packed rows per round, pending inputs included. `0` keeps every
    /// captured capacity.
    pub max_verification_tokens: usize,
    /// Exponent on prefix-survival scores used to rank draft slots.
    pub alpha: f32,
}

impl Default for VerificationPolicy {
    fn default() -> Self {
        Self {
            draft_tokens: MAX_SPECULATIVE_DRAFTS,
            adaptive: false,
            max_verification_tokens: 0,
            alpha: 1.0,
        }
    }
}

impl VerificationPolicy {
    pub fn validate(&self) -> std::result::Result<(), PolicyRefusal> {
        if self.draft_tokens > MAX_SPECULATIVE_DRAFTS {
            return Err(PolicyRefusal::DraftTokensOutOfRange {
                requested: self.draft_tokens,
                max: MAX_SPECULATIVE_DRAFTS,
            });
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 {
            return Err(PolicyRefusal::AlphaInvalid { alpha: self.alpha });
        }
        if self.max_verification_tokens != 0 && !self.adaptive {
            return Err(PolicyRefusal::BudgetRequiresAdaptive {
                budget: self.max_verification_tokens,
            });
        }
        if !self.adaptive && self.alpha != 1.0 {
            return Err(PolicyRefusal::AlphaRequiresAdaptive);
        }
        Ok(())
    }
}

/// A typed refusal for a CLI policy or a wave the captured catalog cannot
/// serve. These are boot/plan errors; no dense fallback is invented.
#[derive(Clone, Debug, PartialEq)]
pub enum PolicyRefusal {
    MtpFlagsRequireMtp,
    ZeroDepthConflict,
    DraftTokensOutOfRange {
        requested: usize,
        max: usize,
    },
    AlphaInvalid {
        alpha: f32,
    },
    BudgetRequiresAdaptive {
        budget: usize,
    },
    AlphaRequiresAdaptive,
    BudgetTooSmall {
        budget: usize,
        lanes: usize,
    },
    NoCapturedGraph {
        lanes: usize,
        live: usize,
        drafts: usize,
        budget: usize,
    },
}

impl std::fmt::Display for PolicyRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PolicyRefusal::MtpFlagsRequireMtp => write!(
                f,
                "MTP verification policy flags require the speculative boot; --no-mtp disables it"
            ),
            PolicyRefusal::ZeroDepthConflict => write!(
                f,
                "--mtp-draft-tokens 0 selects the ordinary graphs and cannot be combined with adaptive verification, a verification budget or an alpha"
            ),
            PolicyRefusal::DraftTokensOutOfRange { requested, max } => write!(
                f,
                "--mtp-draft-tokens {requested} is outside the ABI's 0..={max} captured draft depth"
            ),
            PolicyRefusal::AlphaInvalid { alpha } => write!(
                f,
                "--mtp-adaptive-verification-alpha must be finite and greater than zero, not {alpha}"
            ),
            PolicyRefusal::BudgetRequiresAdaptive { budget } => write!(
                f,
                "--mtp-max-verification-token-budget {budget} requires --mtp-adaptive-verification; fixed width verifies the captured graph's full capacity"
            ),
            PolicyRefusal::AlphaRequiresAdaptive => write!(
                f,
                "--mtp-adaptive-verification-alpha requires --mtp-adaptive-verification"
            ),
            PolicyRefusal::BudgetTooSmall { budget, lanes } => write!(
                f,
                "--mtp-max-verification-token-budget {budget} cannot cover {lanes} live lane(s); every lane needs at least its pending input row"
            ),
            PolicyRefusal::NoCapturedGraph {
                lanes,
                live,
                drafts,
                budget,
            } => write!(
                f,
                "the package has no captured speculative graph for {lanes} lane(s) ({live} live), {drafts} draft(s){}",
                if *budget == 0 {
                    String::new()
                } else {
                    format!(" and a {budget}-row verification budget")
                }
            ),
        }
    }
}

impl std::error::Error for PolicyRefusal {}

/// One selected graph and the exact per-lane lengths the host reserves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoundPlan {
    pub named: NamedSpecGraph,
    /// The length reserved for each lane, `None` for a finished lane or a live
    /// lane outside the round's cohort mask. A submitted lane always has a
    /// length. For a device-prefix graph this is the immutable ceiling (what
    /// the captured program may allocate up to), not the prefix the device
    /// will actually verify.
    pub lengths: Vec<Option<usize>>,
    /// Lane indices that carry a query length, in admission order. This is the
    /// round's cohort mask: lanes absent from it keep their host state and are
    /// planned again next round.
    pub submitted: Vec<usize>,
    /// Sum of the reserved lengths. For an exact `query_lengths` plan this is
    /// the physical rows the launch uses and must fit `P`. For a device-prefix
    /// plan the ceilings may sum above `P`; the captured program allocates
    /// within `P`.
    pub total_rows: usize,
}

impl RoundPlan {
    /// Rows the PLE mailbox must carry. Both forms read one row per packed
    /// verification row: host allocation submits `total_rows` exact lengths
    /// (which fits `P`), and a device-prefix program allocates inside `P` from
    /// its own confidence. `B x W` is not a bound for the mailbox, which the
    /// producer sizes from the captured token capacity.
    #[must_use]
    pub fn ple_rows(&self) -> usize {
        if self.named.device_prefix {
            self.named.graph.packed
        } else {
            self.total_rows
        }
    }
}
