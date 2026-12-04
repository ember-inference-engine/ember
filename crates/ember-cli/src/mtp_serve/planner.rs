//! Planning estimates: acceptance curves, round costs, widths and cohort rates.
//!
//! Every estimator and ordering expression here is Ember's own, derived from
//! the service receipts and the recorded ledger cited beside each rule. Two
//! kinds of correspondence with the reference remain and are stated where they
//! occur: policy parameter values fixed by the serving spec
//! (`DECODE_AGE_PRICE`, `OUTPUT_TOKEN_VALUE`, the nine-sample cost window and
//! its 30 s TTL), and the package's survival-row format checked by
//! `survival_extent`/`validate_survival`. Neither is a translated expression;
//! the acceptance-profile implementation itself lives in `depth_history`.
use super::*;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub(crate) const MAX_SPECULATIVE_WIDTH: usize = ember_core::mtp::MAX_RECORD_TOKENS;

/// Whether a candidate's captured batch is a padded shape once a narrower
/// captured batch has already produced a plan for this cohort.
pub(crate) fn batch_is_padded(batch: usize, narrowest: Option<usize>) -> bool {
    narrowest.is_some_and(|narrowest| batch > narrowest)
}

/// One graph candidate under the serving policy, borrowing its catalog entry
/// until the single winning plan is materialized. `value` is expected emitted
/// tokens for the one-lane measured plan; `cost` is the captured row count
/// plus the draft pass that every live request pays.
pub(crate) struct Candidate<'a> {
    pub(crate) named: &'a NamedSpecGraph,
    pub(crate) lengths: Vec<Option<usize>>,
    pub(crate) value: f64,
    pub(crate) cost: f32,
    pub(crate) width: usize,
    pub(crate) packed: usize,
    pub(crate) device_prefix: bool,
    /// Fresh median round time, when this shape has one. `None` is Ember's
    /// exploration candidate. The median is over the nine-sample cost ring,
    /// not the served-rate window.
    pub(crate) duration: Option<u64>,
    /// Fresh rounds in the whole window behind `rate`. Below
    /// [`ROUND_COST_MIN_SAMPLES`] the candidate stays an exploration
    /// candidate whatever a raw median would say.
    pub(crate) samples: usize,
    /// The served rate of the whole fresh window, tokens per second. `Some`
    /// only for a measured candidate; the fallback order uses the whole window.
    pub(crate) rate: Option<f64>,
}

impl Candidate<'_> {
    /// The policy's delivery price: expected served tokens per millisecond,
    /// less half the decode-age price of this round. [`ValueRate`] is the
    /// policy's price type; an unmeasured shape has no duration and therefore
    /// prices as zero-duration exploration.
    fn policy_price(&self) -> ValueRate {
        ValueRate::new(
            self.duration.unwrap_or(0).saturating_mul(1_000),
            self.value * OUTPUT_TOKEN_VALUE,
            DECODE_AGE_PRICE,
        )
    }

    /// Ember's deterministic shape order for equal measured prices: more
    /// expected tokens, then the wider verification, then the larger captured
    /// packed extent, then the graph name descending so `min_by`/`sort_by`
    /// callers and the explicit comparisons agree on one total order.
    fn shape_order(&self, other: &Candidate<'_>) -> std::cmp::Ordering {
        self.value
            .total_cmp(&other.value)
            .then_with(|| self.width.cmp(&other.width))
            .then_with(|| self.packed.cmp(&other.packed))
            .then_with(|| other.named.name.cmp(&self.named.name))
    }

    /// Order launchable shapes by measured service when the controller cannot
    /// select a one-lane rung (for example, a catalog with only padded graphs),
    /// or when several shapes match its choice. Explore least-sampled shapes
    /// first, then compare whole-window served rates, policy price and shape.
    pub(crate) fn better_than_cost(&self, other: &Candidate<'_>) -> bool {
        let under_sampled = |candidate: &Candidate<'_>| candidate.samples < ROUND_COST_MIN_SAMPLES;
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
            .then_with(|| self.policy_price().compare(other.policy_price()))
            .then_with(|| self.shape_order(other));
        ordering.is_gt()
    }

    pub(crate) fn better_than(
        &self,
        other: &Candidate<'_>,
        adaptive: bool,
        width_one: bool,
    ) -> bool {
        // A device-allocated graph with more physical rows can verify more of
        // the same per-lane ceiling; a host-allocated graph with the same
        // width prefers the smaller captured batch that fits the wave.
        let packed_order = |a: &Candidate<'_>, b: &Candidate<'_>| {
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
                .then_with(|| other.named.name.cmp(&self.named.name))
                .is_gt();
        }
        self.width
            .cmp(&other.width)
            .then_with(|| packed_order(self, other))
            .then_with(|| other.named.graph.batch.cmp(&self.named.graph.batch))
            .then_with(|| other.named.name.cmp(&self.named.name))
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
    /// This estimate is the policy's cold-start prior, not an observation.
    /// A fresh request prices the cumulative half-per-depth curve
    /// `0.5^(depth+1)` with a pseudo-count of two; a boot with no round yet
    /// must price that curve or the one-lane arm abstains instead of
    /// speculating. [`Self::observe`] clears the flag on the first real round.
    pub prior: bool,
}

impl AcceptanceEstimate {
    /// The policy's cold-start profile: cumulative prefix survival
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
    /// Ember's block model: the device reports one block of `o` drafts and the
    /// accepted prefix `a`. The block acceptance rate is add-one smoothed to
    /// `(a + 1) / (o + 1)` so a fully rejected block cannot pin every tail
    /// position to zero, and the per-position hazard is that rate's `o`-th
    /// root. Multiplying the hazard gives the cumulative survival, so depth
    /// `o` equals the observed block acceptance. Before any round the model
    /// uses the policy's cold half-per-depth curve `0.5^(depth+1)`.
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
        let hazard = if self.offered == 0 {
            1.0f32
        } else {
            let offered = self.offered as f32;
            let accepted = self.accepted as f32;
            ((accepted + 1.0) / (offered + 1.0)).powf(1.0 / offered)
        };
        (1..=depth)
            .scan(1.0f32, |curve, _| {
                *curve *= hazard;
                Some(*curve)
            })
            .collect()
    }
}

/// Serializable form of [`AcceptanceEstimate`] for the planner ledger.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(crate) struct AcceptanceEstimateSnapshot {
    pub(crate) offered: u32,
    pub(crate) accepted: u32,
    pub(crate) prior: bool,
}

impl AcceptanceEstimateSnapshot {
    pub(crate) fn of(estimate: &AcceptanceEstimate) -> Self {
        Self {
            offered: estimate.offered,
            accepted: estimate.accepted,
            prior: estimate.prior,
        }
    }

    #[cfg(test)]
    pub(crate) fn to_estimate(self) -> AcceptanceEstimate {
        AcceptanceEstimate {
            offered: self.offered,
            accepted: self.accepted,
            prior: self.prior,
        }
    }
}

/// The serving policy's decode-age price
/// (`helios/src/scheduler/policy.rs:27-35`, the policy value this build
/// implements). [`ValueRate`] subtracts `decode_age_price * duration_ms / 2`;
/// the throughput policy sets this to zero (`policy.rs:46-48`). The one-lane
/// loop has no queued-request age, so this is the complete age term for its
/// shape choice.
pub const DECODE_AGE_PRICE: f64 = 0.1;
/// The serving policy's output-token value
/// (`helios/src/scheduler/policy.rs:30`, a policy parameter, not an
/// estimator).
pub(crate) const OUTPUT_TOKEN_VALUE: f64 = 64.0;

/// The observed extent a survival row must cover.
///
/// The completion record carries one `completion_speculative_survival` row per
/// round. A rejected round ran every offered draft, so the row must describe
/// all of them; a clean round stopped at its accepted prefix, so the row's
/// remaining positions are censored and must be padding.
#[must_use]
pub fn survival_extent(offered: usize, accepted: usize, rejected: bool) -> usize {
    if rejected {
        offered
    } else {
        offered.min(accepted)
    }
}

/// Validate one `completion_speculative_survival` row against the package
/// format: inside the observed extent each entry is a finite cumulative
/// probability in `0..=1` that cannot rise with depth, and every position
/// after the extent is the `-1` pad. The caller passes the extent from
/// [`survival_extent`].
///
/// This checks the wire row Ember reads; the rule is the package format, not a
/// translated estimator.
pub fn validate_survival(row: &[f32], extent: usize) -> std::result::Result<(), String> {
    let observed = extent.min(row.len());
    let invalid = |depth: usize| {
        let value = row[depth];
        let bound = depth.checked_sub(1).map_or(1.0, |i| row[i]);
        format!(
            "invalid survival at depth {depth}: value {value}, preceding bound {bound}, \
             observed extent {observed}"
        )
    };
    let (prefix, padding) = row.split_at(observed);
    let mut ceiling = 1.0;
    for (depth, &value) in prefix.iter().enumerate() {
        if value == -1.0 {
            return Err(format!(
                "survival depth {depth} is -1 inside the observed extent {observed}"
            ));
        }
        if !(0.0..=ceiling).contains(&value) {
            return Err(invalid(depth));
        }
        ceiling = value;
    }
    if let Some(offset) = padding.iter().position(|&value| value != -1.0) {
        return Err(invalid(observed + offset));
    }
    Ok(())
}

/// Samples kept per captured graph shape for the median cost.
///
pub const ROUND_COST_SAMPLES: usize = 9;
/// Fresh steady samples a shape needs before the one-lane chooser ranks it as
/// measured.
///
///
/// Three is the smallest median with a majority: one cold or noisy round
/// cannot price a shape.
pub const ROUND_COST_MIN_SAMPLES: usize = 3;

/// Rounds after calibration needed to publish a post-probe ledger rate.
pub const ROUND_COST_FULL_SAMPLES: usize = 8;

/// Fresh rounds a shape needs before it has a post-probe ranking window: the
/// [`ROUND_COST_MIN_SAMPLES`] probes plus [`ROUND_COST_FULL_SAMPLES`] rounds.
///
pub const ROUND_COST_RANK_SAMPLES: usize = ROUND_COST_MIN_SAMPLES + ROUND_COST_FULL_SAMPLES;

/// Observed spec rounds between cohort exploration probes.
pub const ROUND_COST_PROBE_PERIOD: u64 = 16;

/// Historical prior reported in planner ledgers.
pub const ROUND_COST_PRIOR_PACKED: usize = 3;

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
    static TRACE_TOKENS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *TRACE_TOKENS.get_or_init(|| std::env::var("EMBER_TRACE_TOKENS").is_ok()) {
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

/// Whether a shape matches a pinned one-lane packed extent.
pub(crate) fn is_prior_rung_at(graph: &SpecGraph, prior: usize) -> bool {
    graph.batch == 1 && graph.width > 1 && graph.packed == prior
}

/// A sample older than this is not evidence about the current configuration.
pub const ROUND_COST_TTL: std::time::Duration = std::time::Duration::from_secs(30);

/// Reject a serialized ring length that cannot index the fixed-capacity array.
fn ring_len<'de, D>(deserializer: D) -> Result<u8, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let len = u8::deserialize(deserializer)?;
    if usize::from(len) > ROUND_COST_SAMPLES {
        return Err(<D::Error as serde::de::Error>::custom(format!(
            "cost ring length {len} exceeds {ROUND_COST_SAMPLES}"
        )));
    }
    Ok(len)
}

/// Reject a serialized ring cursor outside `0..ROUND_COST_SAMPLES`.
fn ring_next<'de, D>(deserializer: D) -> Result<u8, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let next = u8::deserialize(deserializer)?;
    if usize::from(next) >= ROUND_COST_SAMPLES {
        return Err(<D::Error as serde::de::Error>::custom(format!(
            "cost ring cursor {next} is outside 0..{ROUND_COST_SAMPLES}"
        )));
    }
    Ok(next)
}

/// Serializable form of one shape's fresh cost state. `fresh` is resolved at
/// the decision instant: a stale entry is restored stale against the replay's
/// frozen clock, so `fresh_window_at`/`median_at` refuse it exactly as the
/// production read did.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ShapeCostSnapshot {
    pub(crate) micros: [u32; ROUND_COST_SAMPLES],
    pub(crate) tokens: [u32; ROUND_COST_SAMPLES],
    #[serde(deserialize_with = "ring_len")]
    pub(crate) len: u8,
    #[serde(deserialize_with = "ring_next")]
    pub(crate) next: u8,
    pub(crate) total_micros: u64,
    pub(crate) total_tokens: u64,
    pub(crate) count: u32,
    pub(crate) post_micros: u64,
    pub(crate) post_tokens: u64,
    pub(crate) post_count: u32,
    pub(crate) fresh: bool,
    /// Age of `observed_at` at the frozen decision, nanoseconds.
    pub(crate) age_ns: Option<u64>,
}

/// Median of the occupied samples in a shape's cost ring.
///
/// A `len` of zero has no median and returns zero; every reader checks `len`
/// before using it. The even-length form rounds the middle pair up, which is
/// the median this module has always priced.
fn ring_median(micros: &[u32; ROUND_COST_SAMPLES], len: u8) -> u32 {
    // A snapshot is fixed-capacity by construction, but a malformed one must
    // not turn a replay into a slice panic: clamp instead of trusting `len`.
    let len = usize::from(len).min(ROUND_COST_SAMPLES);
    if len == 0 {
        return 0;
    }
    let mut samples = [0u32; ROUND_COST_SAMPLES];
    samples[..len].copy_from_slice(&micros[..len]);
    samples[..len].sort_unstable();
    let middle = len / 2;
    if len % 2 == 0 {
        let pair = u64::from(samples[middle - 1]) + u64::from(samples[middle]);
        u32::try_from(pair.div_ceil(2)).unwrap_or(u32::MAX)
    } else {
        samples[middle]
    }
}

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
    /// The median of the occupied `micros[..len]`. Derived from the ring and
    /// recomputed on the one write that can change it, so a planner decision
    /// reads a word per shape instead of copying and sorting a nine-sample
    /// ring for every measured entry.
    median_micros: u32,
    total_micros: u64,
    /// Every fresh round's served tokens, aligned with `total_micros`.
    total_tokens: u64,
    /// Fresh rounds in `total_micros`/`total_tokens`.
    count: u32,
    /// Wall time after the initial calibration rounds, for ledger diagnostics.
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
/// The median ring prices a shape's cost. The whole fresh window records
/// its served rate for measured selection when no controller rung fits.
///
#[derive(Clone, Debug, Default)]
pub struct RoundCosts {
    // Reports, the step plan and installed rank tables share the cold sorted
    // shape list via `Arc`. The currently active shape sits in the inline
    // `hot` overlay so steady-state commits mutate in place with zero
    // `Arc::make_mut` clones and zero heap allocations.
    shapes: Arc<Vec<(Arc<str>, ShapeCost)>>,
    hot: Option<(Arc<str>, ShapeCost)>,
    ttl: std::time::Duration,
    #[cfg(test)]
    frozen_at: Option<std::time::Instant>,
    /// Committed non-build rounds observed, the probe schedule's clock
    /// ([`ROUND_COST_PROBE_PERIOD`]).
    pub(crate) rounds: u64,
    /// Last graph served with a full post-probe window (ledger diagnostic).
    pub(crate) leader: Option<Arc<str>>,
    /// The acceptance-adaptive one-lane width controller. It rides the
    /// leader's table into every step plan, so the estimate a round learns is
    /// the estimate the next round plans from.
    width: WidthController,
    /// Physical rows selected by matched client windows, carried in the leader's table.
    pub(super) calibrated_one_lane: Option<u8>,
    /// The controller's incumbent when [`Self::arm_rounds`] was started. A
    /// change of either resets the window: rounds at a rung the model no
    /// longer serves are not evidence about the arm a new request takes.
    arm_incumbent: Option<usize>,
    /// One-lane steady speculative rounds, each at the incumbent, counted
    /// only after that width's three-round cost calibration.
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

impl PartialEq for RoundCosts {
    fn eq(&self, other: &Self) -> bool {
        #[cfg(test)]
        if self.frozen_at != other.frozen_at {
            return false;
        }
        if self.ttl != other.ttl
            || self.rounds != other.rounds
            || self.leader != other.leader
            || self.width != other.width
            || self.calibrated_one_lane != other.calibrated_one_lane
            || self.arm_incumbent != other.arm_incumbent
            || self.arm_rounds != other.arm_rounds
            || self.arm_tokens != other.arm_tokens
            || self.arm_micros != other.arm_micros
            || self.arm_observed_at != other.arm_observed_at
        {
            return false;
        }
        if Arc::ptr_eq(&self.shapes, &other.shapes) && self.hot == other.hot {
            return true;
        }
        if self.shape_count() != other.shape_count() {
            return false;
        }
        if let Some((name, entry)) = &self.hot {
            if other.shape(name) != Some(entry) {
                return false;
            }
        }
        for (name, entry) in self.shapes.iter() {
            if self
                .hot
                .as_ref()
                .is_some_and(|(hot_name, _)| hot_name.as_ref() == name.as_ref())
            {
                continue;
            }
            if other.shape(name) != Some(entry) {
                return false;
            }
        }
        true
    }
}

/// Serializable form of [`RoundCosts`] for one planner decision.
///
/// The wall-clock `Instant`s are not serializable; each entry's freshness at
/// the recorded decision is, and [`RoundCosts::from_snapshot_at`] places it
/// exactly on the intended side of the TTL against the replay's frozen clock.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct RoundCostsSnapshot {
    pub(crate) shapes: std::collections::BTreeMap<String, ShapeCostSnapshot>,
    pub(crate) ttl_us: u64,
    pub(crate) rounds: u64,
    pub(crate) leader: Option<String>,
    pub(crate) width: crate::mtp_width::WidthControllerSnapshot,
    /// Historical ledger field. New decisions always use the controller.
    pub(crate) width_controller: bool,
    pub(crate) calibrated_one_lane: Option<u8>,
    pub(crate) arm_incumbent: Option<usize>,
    pub(crate) arm_rounds: u64,
    pub(crate) arm_tokens: u64,
    pub(crate) arm_micros: u64,
    pub(crate) arm_fresh: bool,
    /// Age of the arm window's last round at the decision, nanoseconds.
    pub(crate) arm_age_ns: Option<u64>,
}

impl RoundCosts {
    #[inline]
    fn shape(&self, graph: &str) -> Option<&ShapeCost> {
        if let Some((hot_name, entry)) = &self.hot {
            if hot_name.as_ref() == graph {
                return Some(entry);
            }
        }
        self.shapes
            .binary_search_by(|(name, _)| name.as_ref().cmp(graph))
            .ok()
            .map(|idx| &self.shapes[idx].1)
    }

    fn shape_count(&self) -> usize {
        let base = self.shapes.len();
        match &self.hot {
            Some((name, _))
                if self
                    .shapes
                    .binary_search_by(|(k, _)| k.as_ref().cmp(name.as_ref()))
                    .is_err() =>
            {
                base + 1
            }
            _ => base,
        }
    }

    #[must_use]
    pub fn new() -> Self {
        Self {
            shapes: Arc::default(),
            hot: None,
            ttl: ROUND_COST_TTL,
            #[cfg(test)]
            frozen_at: None,
            rounds: 0,
            leader: None,
            width: WidthController::new(),
            calibrated_one_lane: None,
            arm_incumbent: None,
            arm_rounds: 0,
            arm_tokens: 0,
            arm_micros: 0,
            arm_observed_at: None,
        }
    }

    /// Stop this fixture's pricing clock at `at`. Earlier observations keep
    /// their relative ages; later decisions (including those on a peer
    /// holding a clone) see the same TTL and the same windows.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn freeze_at(mut self, at: std::time::Instant) -> Self {
        self.frozen_at = Some(at);
        self
    }

    #[cfg(test)]
    fn pricing_time(&self, now: std::time::Instant) -> std::time::Instant {
        self.frozen_at.map_or(now, |at| at.min(now))
    }

    /// Snapshot every table input a planner decision reads.
    pub(crate) fn snapshot_at(&self, now: std::time::Instant) -> RoundCostsSnapshot {
        #[cfg(test)]
        let now = self.pricing_time(now);
        let ttl = self.ttl;
        let age = |observed: Option<std::time::Instant>| {
            observed
                .and_then(|observed| now.checked_duration_since(observed))
                .map(|age| u64::try_from(age.as_nanos()).unwrap_or(u64::MAX))
        };
        let fresh = |observed: Option<std::time::Instant>| {
            observed.is_none_or(|observed| now.saturating_duration_since(observed) <= ttl)
        };
        let to_snapshot = |entry: &ShapeCost| ShapeCostSnapshot {
            micros: entry.micros,
            tokens: entry.tokens,
            len: entry.len,
            next: entry.next,
            total_micros: entry.total_micros,
            total_tokens: entry.total_tokens,
            count: entry.count,
            post_micros: entry.post_micros,
            post_tokens: entry.post_tokens,
            post_count: entry.post_count,
            fresh: fresh(entry.observed_at),
            age_ns: age(entry.observed_at),
        };
        let mut shapes: std::collections::BTreeMap<String, ShapeCostSnapshot> = self
            .shapes
            .iter()
            .map(|(name, entry)| (name.to_string(), to_snapshot(entry)))
            .collect();
        if let Some((name, entry)) = &self.hot {
            shapes.insert(name.to_string(), to_snapshot(entry));
        }
        RoundCostsSnapshot {
            shapes,
            ttl_us: u64::try_from(self.ttl.as_micros()).unwrap_or(u64::MAX),
            rounds: self.rounds,
            leader: self.leader.as_deref().map(str::to_string),
            width: self.width.snapshot(),
            width_controller: true,
            calibrated_one_lane: self.calibrated_one_lane,
            arm_incumbent: self.arm_incumbent,
            arm_rounds: self.arm_rounds,
            arm_tokens: self.arm_tokens,
            arm_micros: self.arm_micros,
            arm_fresh: fresh(self.arm_observed_at),
            arm_age_ns: age(self.arm_observed_at),
        }
    }

    /// Restore a decision's table against a frozen replay clock. Fresh entries
    /// are stamped at `now`; stale ones at a point strictly older than the
    /// restored TTL, so no read can admit them.
    #[cfg(test)]
    pub(crate) fn from_snapshot_at(snapshot: &RoundCostsSnapshot, now: std::time::Instant) -> Self {
        let ttl = std::time::Duration::from_micros(snapshot.ttl_us);
        let stamp = |fresh: bool, age_ns: Option<u64>| {
            let recorded =
                age_ns.and_then(|age| now.checked_sub(std::time::Duration::from_nanos(age)));
            if fresh {
                // Keep the recorded relative age when the platform clock can
                // represent it; a decision at the exact TTL edge reads the
                // same freshness either way.
                recorded.or(Some(now))
            } else {
                recorded
                    .or_else(|| now.checked_sub(ttl + std::time::Duration::from_micros(1)))
                    .or(Some(now))
            }
        };
        // `snapshot.shapes` is a `BTreeMap`, so collecting preserves sorted key order.
        let shapes: Vec<(Arc<str>, ShapeCost)> = snapshot
            .shapes
            .iter()
            .map(|(name, entry)| {
                (
                    Arc::<str>::from(name.as_str()),
                    ShapeCost {
                        micros: entry.micros,
                        tokens: entry.tokens,
                        len: entry.len,
                        next: entry.next,
                        median_micros: ring_median(&entry.micros, entry.len),
                        total_micros: entry.total_micros,
                        total_tokens: entry.total_tokens,
                        count: entry.count,
                        post_micros: entry.post_micros,
                        post_tokens: entry.post_tokens,
                        post_count: entry.post_count,
                        observed_at: stamp(entry.fresh, entry.age_ns),
                    },
                )
            })
            .collect();
        Self {
            shapes: Arc::new(shapes),
            hot: None,
            ttl,
            #[cfg(test)]
            frozen_at: None,
            rounds: snapshot.rounds,
            leader: snapshot.leader.as_deref().map(Arc::<str>::from),
            width: crate::mtp_width::WidthController::from_snapshot(&snapshot.width),
            calibrated_one_lane: snapshot.calibrated_one_lane,
            arm_incumbent: snapshot.arm_incumbent,
            arm_rounds: snapshot.arm_rounds,
            arm_tokens: snapshot.arm_tokens,
            arm_micros: snapshot.arm_micros,
            arm_observed_at: stamp(snapshot.arm_fresh, snapshot.arm_age_ns),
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

    /// The matched one-lane calibration graph's packed extent, if any.
    #[must_use]
    pub(crate) fn calibrated_one_lane(&self) -> Option<u8> {
        self.calibrated_one_lane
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
        let shape = SpecGraph::from_name(graph)?;
        if shape.batch != 1 || shape.packed <= 1 {
            return None;
        }
        let width = shape.packed;
        let priced = self.width.cost_samples(width) >= WIDTH_COST_CALIBRATION_SAMPLES;
        self.width.observe(width, offered, accepted, micros);
        priced.then_some(width)
    }

    /// Tell the controller a one-lane speculative `graph` is on the device and
    /// not yet booked. The pipelined round plans its successor before this
    /// round commits; the launch is what keeps that plan from repeating a
    /// recensor probe already in flight. Every rank stamps its own live table,
    /// but only the leader's is a plan input (it is the world table each step
    /// installs), so a follower's stamp is inert.
    pub fn note_launched(&mut self, graph: &str) {
        let Some(shape) = SpecGraph::from_name(graph) else {
            return;
        };
        if shape.batch == 1 && shape.packed > 1 {
            self.width.launched(shape.packed);
        }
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
        #[cfg(test)]
        let now = self.pricing_time(now);
        if kind == RoundKind::Build {
            return;
        }
        let micros = u32::try_from(micros.max(1)).unwrap_or(u32::MAX);
        let tokens = u32::try_from(tokens).unwrap_or(u32::MAX);
        self.rounds = self.rounds.saturating_add(1);
        let hot_matches = self
            .hot
            .as_ref()
            .is_some_and(|(name, _)| name.as_ref() == graph);
        if !hot_matches {
            if let Some((old_name, old_entry)) = self.hot.take() {
                let shapes = Arc::make_mut(&mut self.shapes);
                match shapes.binary_search_by(|(name, _)| name.as_ref().cmp(old_name.as_ref())) {
                    Ok(idx) => shapes[idx].1 = old_entry,
                    Err(idx) => shapes.insert(idx, (old_name, old_entry)),
                }
            }
            let (key, existing) = match self
                .shapes
                .binary_search_by(|(name, _)| name.as_ref().cmp(graph))
            {
                Ok(idx) => {
                    let (ref k, ref v) = self.shapes[idx];
                    (Arc::clone(k), *v)
                }
                Err(_) => (Arc::<str>::from(graph), ShapeCost::default()),
            };
            self.hot = Some((key, existing));
        }
        let (hot_name, entry) = self.hot.as_mut().expect("hot entry populated");
        let fresh = entry
            .observed_at
            .is_none_or(|observed| now.saturating_duration_since(observed) <= self.ttl);
        if !fresh {
            *entry = ShapeCost::default();
        }
        // Preserve the ledger diagnostic for the last full post-probe window.
        let leads = entry.post_count >= ROUND_COST_FULL_SAMPLES as u32;
        let slot = usize::from(entry.next);
        entry.micros[slot] = micros;
        entry.tokens[slot] = tokens;
        entry.next = (entry.next + 1) % ROUND_COST_SAMPLES as u8;
        entry.len = entry.len.saturating_add(1).min(ROUND_COST_SAMPLES as u8);
        entry.median_micros = ring_median(&entry.micros, entry.len);
        entry.total_micros = entry.total_micros.saturating_add(u64::from(micros));
        entry.total_tokens = entry.total_tokens.saturating_add(u64::from(tokens));
        if entry.count >= ROUND_COST_MIN_SAMPLES as u32 {
            entry.post_micros = entry.post_micros.saturating_add(u64::from(micros));
            entry.post_tokens = entry.post_tokens.saturating_add(u64::from(tokens));
            entry.post_count = entry.post_count.saturating_add(1);
        }
        entry.count = entry.count.saturating_add(1);
        entry.observed_at = Some(now);
        if leads && self.leader.as_deref() != Some(graph) {
            self.leader = Some(Arc::clone(hot_name));
        }
    }

    /// Record one committed speculative round: its whole-round cost and, on
    /// the one-lane steady path, its acceptance.
    ///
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
        #[cfg(test)]
        let now = self.pricing_time(now);
        self.observe_at(now, graph, micros, tokens, kind);
        if kind != RoundKind::Steady || lanes != 1 {
            return;
        }
        let Some(width) = self.observe_acceptance(graph, micros, offered, accepted) else {
            return;
        };
        let incumbent = self.width.incumbent();
        if offered != width - 1 || incumbent != Some(width) {
            return;
        }
        // A chosen-width change or a window older than the TTL starts a new
        // window: the rounds before it priced a rung the model no longer
        // serves, or are too old to be evidence about this configuration.
        let stale = self
            .arm_observed_at
            .is_none_or(|at| now.saturating_duration_since(at) > self.ttl);
        if self.arm_incumbent != incumbent || stale {
            self.arm_incumbent = incumbent;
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
    #[must_use]
    pub fn median_at(&self, now: std::time::Instant, graph: &str) -> Option<u64> {
        #[cfg(test)]
        let now = self.pricing_time(now);
        let entry = self.shape(graph)?;
        let observed = entry.observed_at?;
        if now.saturating_duration_since(observed) > self.ttl || entry.len == 0 {
            return None;
        }
        Some(u64::from(entry.median_micros))
    }

    /// One shape's fresh window and priced median in one table lookup.
    ///
    /// `wave_shapes` needs both values for every catalogue entry on every
    /// wide decision. Reading them through [`Self::fresh_window_at`] and
    /// [`Self::median_at`] hashes the graph twice and rechecks the TTL twice;
    /// this returns the same pair from one lookup. `None` is an absent or
    /// stale entry, exactly as both readers would answer. The median is
    /// `None` when the ring is empty, which a fresh `count > 0` window cannot
    /// produce but a restored malformed snapshot could.
    pub(crate) fn fresh_window_and_median_at(
        &self,
        now: std::time::Instant,
        graph: &str,
    ) -> Option<(usize, Option<u64>)> {
        #[cfg(test)]
        let now = self.pricing_time(now);
        let entry = self.shape(graph)?;
        let observed = entry.observed_at?;
        if now.saturating_duration_since(observed) > self.ttl || entry.count == 0 {
            return None;
        }
        let samples = usize::try_from(entry.count).unwrap_or(usize::MAX);
        let median = (entry.len != 0).then(|| u64::from(entry.median_micros));
        Some((samples, median))
    }

    #[must_use]
    pub fn fresh_window_at(&self, now: std::time::Instant, graph: &str) -> Option<RoundWindow> {
        #[cfg(test)]
        let now = self.pricing_time(now);
        let entry = self.shape(graph)?;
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
    /// Retained for ledger diagnostics, not used to choose the width.
    #[must_use]
    pub fn rank_window_at(&self, now: std::time::Instant, graph: &str) -> Option<RoundWindow> {
        #[cfg(test)]
        let now = self.pricing_time(now);
        let entry = self.shape(graph)?;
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
    /// against a calibration sample. Only steady one-lane rounds served at
    /// the chosen width after cost calibration count. At least
    /// [`ARM_SPEC_MIN_ROUNDS`] are needed. The TTL is the
    /// re-probe: a boot that chose dense cannot serve longer than that without
    /// one speculative request, whose rounds start a fresh window and can
    /// return the arm when the costs recover. The controller's window is also
    /// `None` once [`WidthController::incumbent`] has moved off
    /// [`Self::arm_incumbent`]: the rounds were served at a rung the model no
    /// longer holds.
    #[must_use]
    pub fn arm_spec_rate_at(&self, now: std::time::Instant) -> Option<f32> {
        #[cfg(test)]
        let now = self.pricing_time(now);
        if self.arm_incumbent != self.width.incumbent()
            || self
                .arm_observed_at
                .is_none_or(|at| now.saturating_duration_since(at) > self.ttl)
        {
            return None;
        }
        let window = RoundWindow {
            samples: usize::try_from(self.arm_rounds).unwrap_or(usize::MAX),
            micros: self.arm_micros,
            tokens: self.arm_tokens,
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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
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
    pub const fn new(lanes: usize, tokens: usize, micros: u64) -> Self {
        Self {
            lanes,
            tokens,
            micros,
        }
    }
}

/// Samples kept per arm and cohort width.
///
/// Nine is the policy's measurement-window parameter (the reference's cost
/// window, `helios/src/scheduler/cost.rs:58-86`, is the value's precedent);
/// the bound is what keeps one transient round from pricing the arm forever.
pub const RATE_WINDOW: usize = 9;

/// A bounded window of measured rounds for one arm.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RateWindow {
    pub(crate) samples: [CohortSample; RATE_WINDOW],
    next: u8,
    len: u8,
}

impl RateWindow {
    pub(crate) const fn empty() -> Self {
        Self {
            samples: [CohortSample::new(0, 0, 0); RATE_WINDOW],
            next: 0,
            len: 0,
        }
    }

    #[inline]
    pub(crate) fn valid(&self) -> &[CohortSample] {
        &self.samples[..usize::from(self.len)]
    }

    /// Record one steady round; the oldest sample drops when the window is full.
    pub fn push(&mut self, sample: CohortSample) {
        self.samples[usize::from(self.next)] = sample;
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
    #[must_use]
    pub fn rate(&self) -> Option<f32> {
        let mut tokens = 0usize;
        let mut micros = 0u64;
        for sample in self.valid() {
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
        self.valid()
            .iter()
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
        Some(self.samples[latest])
    }
}
