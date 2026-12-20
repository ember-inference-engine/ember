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
        // A device-allocated graph dynamically allocates prefixes within `P`
        // (preferring device-prefix over host-allocated on tie, then larger `P`
        // among device-prefix graphs); a host-allocated graph with the same
        // width prefers the smaller captured batch/packed footprint that fits
        // the wave. Comparing `device_prefix` first keeps the comparator a
        // strict total order instead of forming a 3-cycle across mixed graphs.
        let packed_order = |a: &Candidate<'_>, b: &Candidate<'_>| {
            a.device_prefix.cmp(&b.device_prefix).then_with(|| {
                if a.device_prefix {
                    a.packed.cmp(&b.packed)
                } else {
                    b.packed.cmp(&a.packed)
                }
            })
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

#[cfg(test)]
mod candidate_order_tests {
    use super::*;

    fn named_graph(name: &str, packed: usize, device_prefix: bool) -> NamedSpecGraph {
        NamedSpecGraph {
            name: name.to_string(),
            graph: SpecGraph {
                batch: 1,
                width: 8,
                drafts: 7,
                packed,
            },
            device_prefix,
            draft_bindings: !device_prefix,
            state_rows_per_request: if device_prefix { 8 } else { 1 },
            draft_cursor_lag: None,
        }
    }

    fn candidate(named: &NamedSpecGraph) -> Candidate<'_> {
        Candidate {
            named,
            lengths: vec![Some(named.graph.packed)],
            value: 4.0,
            cost: 8.0,
            width: named.graph.width,
            packed: named.graph.packed,
            device_prefix: named.device_prefix,
            duration: None,
            samples: 0,
            rate: None,
        }
    }

    #[test]
    fn better_than_is_transitive_and_order_independent_across_mixed_prefix_candidates() {
        let a_named = named_graph("host-p4", 4, false);
        let b_named = named_graph("host-p8", 8, false);
        let c_named = named_graph("dev-p6", 6, true);
        let d_named = named_graph("dev-p8", 8, true);
        let cands = [
            candidate(&a_named),
            candidate(&b_named),
            candidate(&c_named),
            candidate(&d_named),
        ];

        for adaptive in [false, true] {
            for (i, x) in cands.iter().enumerate() {
                for (j, y) in cands.iter().enumerate() {
                    if i == j {
                        assert!(!x.better_than(y, adaptive, false));
                        continue;
                    }
                    assert!(
                        !(x.better_than(y, adaptive, false) && y.better_than(x, adaptive, false)),
                        "antisymmetry violated for ({}, {}) adaptive={adaptive}",
                        x.named.name,
                        y.named.name
                    );
                    for z in &cands {
                        if x.better_than(y, adaptive, false) && y.better_than(z, adaptive, false) {
                            assert!(
                                x.better_than(z, adaptive, false),
                                "transitivity violated for ({}, {}, {}) adaptive={adaptive}",
                                x.named.name,
                                y.named.name,
                                z.named.name
                            );
                        }
                    }
                }
            }

            // Former 3-cycle `[A(false,4), B(false,8), C(true,6)]` picks `C`
            // identically under every catalog declaration permutation.
            let triple = [&cands[0], &cands[1], &cands[2]];
            for perm in [
                [0, 1, 2],
                [0, 2, 1],
                [1, 0, 2],
                [1, 2, 0],
                [2, 0, 1],
                [2, 1, 0],
            ] {
                let mut best = triple[perm[0]];
                for &idx in &perm[1..] {
                    if triple[idx].better_than(best, adaptive, false) {
                        best = triple[idx];
                    }
                }
                assert_eq!(best.named.name, "dev-p6");
            }

            // Same-prefix preferences are preserved: wider `packed` wins among
            // device-prefix shapes, narrower `packed` wins among host-allocated.
            assert!(cands[3].better_than(&cands[2], adaptive, false));
            assert!(cands[0].better_than(&cands[1], adaptive, false));
        }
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
    #[cfg(test)]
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
/// Nine samples and the 30 s [`ROUND_COST_TTL`] are the policy's measurement
/// parameters; the reference's cost window
/// (`helios/src/scheduler/cost.rs:58-86,162-186,247-270`) is the precedent for
/// their values. The ring and its reads are Ember's: each committed whole
/// round is keyed by the captured graph name, whose `(batch, width, drafts,
/// packed)` is the shape, and only the nine-sample median is stored. The ring
/// is **not** the served-rate window: nine rounds of low draft acceptance can
/// price a wide rung below a one-token rung while the wide rung served more
/// over the cell (`david/ember#615` comment 28133), so
/// [`RoundWindow::rate`] sums every fresh round and the ring only supplies
/// [`RoundCosts::median_at`].
pub const ROUND_COST_SAMPLES: usize = 9;
/// Fresh steady samples a shape needs before the one-lane chooser ranks it as
/// measured.
///
/// The gpu-609 post-merge A/B (david/ember#609 comment 27049) is the receipt:
/// the same binary settled run 1's C1 cell on one rung and run 2's on
/// another, −3.01 % after +19.35 %. The recorded sample counts name the
/// mechanism — every rung the chooser did **not** take was priced by exactly
/// **one** sample for the whole cell (`tokens8/7/6/2` and `speculative1x1`
/// hold 1 sample each in both boots), while the rung it took owned 94–202.
/// A one-sample median is one round: the widest rung's read 15305 µs in run 1
/// and 17054 µs in run 2 (+11 %), and the rival rungs' score gap at this
/// operating point is 1–3 %, so the boot's first noisy round — not the
/// shape's steady cost — decided the cell. Ember sorts *unmeasured*
/// candidates ahead of measured ones; the earlier code had made "one sample"
/// mean measured, so the exploration pass ended after one round per rung.
///
/// Three is the smallest median with a majority: one cold or noisy round
/// cannot price a shape.
pub const ROUND_COST_MIN_SAMPLES: usize = 3;

/// Rounds after calibration needed to publish a post-probe ledger rate.
pub const ROUND_COST_FULL_SAMPLES: usize = 8;

/// Fresh rounds a shape needs before it has a post-probe ranking window: the
/// [`ROUND_COST_MIN_SAMPLES`] probes plus [`ROUND_COST_FULL_SAMPLES`] rounds.
///
/// A rung below this count is a probe candidate, not a price: it may not take
/// the cell and it may not take the lead (see [`RoundCosts`]).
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
    /// Every fresh round's wall time since the entry's last TTL reset. This is
    /// the served-rate window: a nine-round ring can be a low-acceptance
    /// stretch of a variable-emission rung, not its rate (`david/ember#615`
    /// comment 28133).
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
    /// Emitted tokens per second over the whole fresh window: what the rung
    /// actually served. This is the arm policy's rule (`RateWindow::rate`,
    /// #604) applied to the width choice. It is not the nine-round median
    /// window: a low-acceptance stretch must not price a wider rung below a
    /// one-token rung that served less over the cell (`david/ember#615`
    /// comment 28133).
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
/// The dense arm prices the speculative arm with [`Self::arm_spec_rate_at`]: the
/// steady one-lane rounds this boot served **after** the chosen width's cost
/// calibration, summed to a served rate. The calibration sweep's three rounds
/// per width are information for the width choice, not evidence about the arm:
/// a sweep that spent its rounds at widths 2-8 on sampled prose reported a
/// served rate far below the rung the request then held, and a boot that let
/// that sample price the arm served the whole next request dense (boot B of
/// `SPLIT WAVE 0 GPU`, `david/ember#603` comment 32084).
const EMPTY_INDEX_SLOT: u32 = u32::MAX;

/// Fast non-cryptographic 64-bit hash over graph names for the internal
/// `ShapeTable` open-addressed lookup index.
#[inline]
fn fast_shape_hash(name: &str) -> u64 {
    let bytes = name.as_bytes();
    let len = bytes.len();
    let mut h = (len as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut i = 0usize;
    while i + 8 <= len {
        let word = u64::from_le_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        h = (h ^ word).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        i += 8;
    }
    if i < len {
        let mut tail = 0u64;
        let mut shift = 0u32;
        while i < len {
            tail |= u64::from(bytes[i]) << shift;
            shift += 8;
            i += 1;
        }
        h = (h ^ tail).wrapping_mul(0x94D0_49BB_1331_11EB);
    }
    h ^ (h >> 31)
}

/// Tail-first string equality: speculative graph names share a long identical
/// prefix (`packed-speculative…`) and diverge in their trailing `tokens{P}`
/// digits, so comparing length and the last 8 bytes rejects mismatches in one
/// comparison before scanning the full string.
#[inline(always)]
fn str_eq_tail_first(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let len = ab.len();
    if len >= 8 && ab[len - 8..] != bb[len - 8..] {
        return false;
    }
    ab == bb
}

/// Catalogue-aligned entry order for [`ShapeTable::entries`]: groups DSV4.1
/// graphs by `(batch, width, packed)` so sequential per-batch sweeps hit the
/// cursor without bouncing on digit-width boundaries (`tokens91` -> `tokens108`).
/// Only evaluated on insert or snapshot rebuild; lookups never parse names.
fn cmp_shape_order(a: &str, b: &str) -> std::cmp::Ordering {
    let key = |name: &str| {
        let logical = ember_core::strip_logical_decode_graph_prefix(name);
        SpecGraph::from_name(logical).map_or((usize::MAX, usize::MAX, usize::MAX), |g| {
            (g.batch, g.width, g.packed)
        })
    };
    key(a).cmp(&key(b)).then_with(|| a.cmp(b))
}

/// Sorted shape cost table paired with a compact open-addressed hash index for
/// O(1) cursor-miss resolution without binary searching or parsing names.
#[derive(Clone, Debug, Default)]
struct ShapeTable {
    entries: Vec<(Arc<str>, ShapeCost)>,
    index: Vec<(u64, u32)>,
}

impl ShapeTable {
    fn from_entries(mut entries: Vec<(Arc<str>, ShapeCost)>) -> Self {
        entries.sort_unstable_by(|(a, _), (b, _)| cmp_shape_order(a.as_ref(), b.as_ref()));
        let mut table = Self {
            entries,
            index: Vec::new(),
        };
        table.rebuild_index();
        table
    }

    fn rebuild_index(&mut self) {
        if self.entries.is_empty() {
            self.index.clear();
            return;
        }
        let cap = (self.entries.len().saturating_mul(2))
            .next_power_of_two()
            .max(8);
        let mask = cap - 1;
        self.index.clear();
        self.index.resize(cap, (0, EMPTY_INDEX_SLOT));
        for (idx, (name, _)) in self.entries.iter().enumerate() {
            let hash = fast_shape_hash(name.as_ref());
            let mut slot = (hash as usize) & mask;
            while self.index[slot].1 != EMPTY_INDEX_SLOT {
                slot = (slot + 1) & mask;
            }
            self.index[slot] = (hash, idx as u32);
        }
    }

    #[inline]
    fn get_index(&self, graph: &str) -> Option<usize> {
        let cap = self.index.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let hash = fast_shape_hash(graph);
        let mut slot = (hash as usize) & mask;
        loop {
            let (slot_hash, idx) = self.index[slot];
            if idx == EMPTY_INDEX_SLOT {
                return None;
            }
            if slot_hash == hash {
                let idx = idx as usize;
                if str_eq_tail_first(self.entries[idx].0.as_ref(), graph) {
                    return Some(idx);
                }
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    fn get(&self, graph: &str) -> Option<&ShapeCost> {
        let idx = self.get_index(graph)?;
        Some(&self.entries[idx].1)
    }

    fn upsert(&mut self, name: Arc<str>, entry: ShapeCost) {
        if let Some(idx) = self.get_index(name.as_ref()) {
            self.entries[idx].1 = entry;
            return;
        }
        let pos = match self
            .entries
            .binary_search_by(|(k, _)| cmp_shape_order(k.as_ref(), name.as_ref()))
        {
            Ok(idx) => {
                self.entries[idx].1 = entry;
                return;
            }
            Err(idx) => idx,
        };
        self.entries.insert(pos, (name, entry));
        self.rebuild_index();
    }
}

/// Pre-resolved freshness clock for a whole-catalogue [`RoundCosts`] sweep.
///
/// Computes the test pricing-time clamp and `now - ttl` cutoff once per sweep
/// so each shape checks `observed >= cutoff` in one comparison.
#[derive(Clone, Copy)]
pub(crate) struct FreshClock {
    now: std::time::Instant,
    cutoff: Option<std::time::Instant>,
}

#[derive(Clone, Debug, Default)]
pub struct RoundCosts {
    // Reports, the step plan and installed rank tables share the cold sorted
    // shape table and hash index via `Arc`. The currently active shape sits in
    // the inline `hot` overlay so steady-state commits mutate in place with
    // zero `Arc::make_mut` clones and zero heap allocations.
    shapes: Arc<ShapeTable>,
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
        for (name, entry) in &self.shapes.entries {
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
    /// Pre-resolve the freshness clock once before sweeping a catalogue.
    #[inline]
    pub(crate) fn fresh_clock(&self, now: std::time::Instant) -> FreshClock {
        #[cfg(test)]
        let now = self.pricing_time(now);
        FreshClock {
            now,
            cutoff: now.checked_sub(self.ttl),
        }
    }

    #[inline(always)]
    fn is_fresh(&self, clock: FreshClock, observed: std::time::Instant) -> bool {
        match clock.cutoff {
            Some(cutoff) => observed >= cutoff,
            None => clock.now.saturating_duration_since(observed) <= self.ttl,
        }
    }

    #[inline]
    fn shape(&self, graph: &str) -> Option<&ShapeCost> {
        if let Some((hot_name, entry)) = &self.hot {
            if str_eq_tail_first(hot_name.as_ref(), graph) {
                return Some(entry);
            }
        }
        self.shapes.get(graph)
    }

    #[inline(always)]
    fn shape_cursor(&self, graph: &str, cursor: &mut usize) -> Option<&ShapeCost> {
        if let Some((hot_name, entry)) = &self.hot {
            if str_eq_tail_first(hot_name.as_ref(), graph) {
                return Some(entry);
            }
        }
        let entries = self.shapes.entries.as_slice();
        let cur = *cursor;
        if let Some((name, entry)) = entries.get(cur) {
            if str_eq_tail_first(name.as_ref(), graph) {
                *cursor = cur + 1;
                return Some(entry);
            }
        }
        self.shape_cursor_miss(graph, cursor)
    }

    #[inline(never)]
    fn shape_cursor_miss(&self, graph: &str, cursor: &mut usize) -> Option<&ShapeCost> {
        let entries = self.shapes.entries.as_slice();
        let next = cursor.saturating_add(1);
        if let Some((name, entry)) = entries.get(next) {
            if str_eq_tail_first(name.as_ref(), graph) {
                *cursor = next + 1;
                return Some(entry);
            }
        }
        if let Some(idx) = self.shapes.get_index(graph) {
            *cursor = idx + 1;
            Some(&entries[idx].1)
        } else {
            None
        }
    }

    fn shape_count(&self) -> usize {
        let base = self.shapes.entries.len();
        match &self.hot {
            Some((name, _)) if self.shapes.get_index(name.as_ref()).is_none() => base + 1,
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

    /// Serialize the exact [`RoundCostsSnapshot`] JSON at `now` directly into
    /// `out`, preserving `BTreeMap<String, ShapeCostSnapshot>` lexicographical
    /// key order with zero `BTreeMap` or `String` allocations.
    pub(crate) fn write_snapshot_json_at<W: std::io::Write + ?Sized>(
        &self,
        now: std::time::Instant,
        out: &mut W,
    ) -> std::io::Result<()> {
        use crate::planner_ledger::json_wire::{
            write_bool, write_json_str, write_opt_json_str, write_opt_u64, write_opt_u8,
            write_opt_usize, write_u32, write_u64, write_u8,
        };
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
        let write_shape = |out: &mut W, name: &str, entry: &ShapeCost| -> std::io::Result<()> {
            write_json_str(out, name)?;
            out.write_all(b":{\"micros\":[")?;
            for (idx, &v) in entry.micros.iter().enumerate() {
                if idx > 0 {
                    out.write_all(b",")?;
                }
                write_u32(out, v)?;
            }
            out.write_all(b"],\"tokens\":[")?;
            for (idx, &v) in entry.tokens.iter().enumerate() {
                if idx > 0 {
                    out.write_all(b",")?;
                }
                write_u32(out, v)?;
            }
            out.write_all(b"],\"len\":")?;
            write_u8(out, entry.len)?;
            out.write_all(b",\"next\":")?;
            write_u8(out, entry.next)?;
            out.write_all(b",\"total_micros\":")?;
            write_u64(out, entry.total_micros)?;
            out.write_all(b",\"total_tokens\":")?;
            write_u64(out, entry.total_tokens)?;
            out.write_all(b",\"count\":")?;
            write_u32(out, entry.count)?;
            out.write_all(b",\"post_micros\":")?;
            write_u64(out, entry.post_micros)?;
            out.write_all(b",\"post_tokens\":")?;
            write_u64(out, entry.post_tokens)?;
            out.write_all(b",\"post_count\":")?;
            write_u32(out, entry.post_count)?;
            out.write_all(b",\"fresh\":")?;
            write_bool(out, fresh(entry.observed_at))?;
            out.write_all(b",\"age_ns\":")?;
            write_opt_u64(out, age(entry.observed_at))?;
            out.write_all(b"}")
        };

        // Collect borrowed `(name, entry)` pairs with `hot` shadowing any base
        // entry of the same name, then sort lexicographically to match
        // `BTreeMap<String, ShapeCostSnapshot>`.
        let base = self.shapes.entries.as_slice();
        let hot = self.hot.as_ref();
        let max_entries = base.len() + usize::from(hot.is_some());
        const INLINE_SORT: usize = 256;
        let dummy = ShapeCost::default();
        let mut stack = [("", &dummy); INLINE_SORT];
        let mut heap: Vec<(&str, &ShapeCost)> = Vec::new();
        let pairs: &mut [(&str, &ShapeCost)] = if max_entries <= INLINE_SORT {
            let mut len = 0usize;
            for (name, entry) in base {
                if hot.is_some_and(|(h, _)| h.as_ref() == name.as_ref()) {
                    continue;
                }
                stack[len] = (name.as_ref(), entry);
                len += 1;
            }
            if let Some((name, entry)) = hot {
                stack[len] = (name.as_ref(), entry);
                len += 1;
            }
            &mut stack[..len]
        } else {
            heap.reserve(max_entries);
            for (name, entry) in base {
                if hot.is_some_and(|(h, _)| h.as_ref() == name.as_ref()) {
                    continue;
                }
                heap.push((name.as_ref(), entry));
            }
            if let Some((name, entry)) = hot {
                heap.push((name.as_ref(), entry));
            }
            &mut heap
        };
        pairs.sort_unstable_by(|a, b| a.0.cmp(b.0));

        out.write_all(b"{\"shapes\":{")?;
        for (idx, &(name, entry)) in pairs.iter().enumerate() {
            if idx > 0 {
                out.write_all(b",")?;
            }
            write_shape(out, name, entry)?;
        }
        out.write_all(b"},\"ttl_us\":")?;
        write_u64(out, u64::try_from(self.ttl.as_micros()).unwrap_or(u64::MAX))?;
        out.write_all(b",\"rounds\":")?;
        write_u64(out, self.rounds)?;
        out.write_all(b",\"leader\":")?;
        write_opt_json_str(out, self.leader.as_deref())?;
        out.write_all(b",\"width\":")?;
        self.width.write_snapshot_json(out)?;
        out.write_all(b",\"width_controller\":true,\"calibrated_one_lane\":")?;
        write_opt_u8(out, self.calibrated_one_lane)?;
        out.write_all(b",\"arm_incumbent\":")?;
        write_opt_usize(out, self.arm_incumbent)?;
        out.write_all(b",\"arm_rounds\":")?;
        write_u64(out, self.arm_rounds)?;
        out.write_all(b",\"arm_tokens\":")?;
        write_u64(out, self.arm_tokens)?;
        out.write_all(b",\"arm_micros\":")?;
        write_u64(out, self.arm_micros)?;
        out.write_all(b",\"arm_fresh\":")?;
        write_bool(out, fresh(self.arm_observed_at))?;
        out.write_all(b",\"arm_age_ns\":")?;
        write_opt_u64(out, age(self.arm_observed_at))?;
        out.write_all(b"}")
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
            .entries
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
        let entries: Vec<(Arc<str>, ShapeCost)> = snapshot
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
            shapes: Arc::new(ShapeTable::from_entries(entries)),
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
        let logical = ember_core::strip_logical_decode_graph_prefix(graph);
        let shape = SpecGraph::from_name(logical)?;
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
        let logical = ember_core::strip_logical_decode_graph_prefix(graph);
        let Some(shape) = SpecGraph::from_name(logical) else {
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
                Arc::make_mut(&mut self.shapes).upsert(old_name, old_entry);
            }
            let (key, existing) = match self.shapes.get_index(graph) {
                Some(idx) => {
                    let (ref k, ref v) = self.shapes.entries[idx];
                    (Arc::clone(k), *v)
                }
                None => (Arc::<str>::from(graph), ShapeCost::default()),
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
    /// This is the only feed a speculative commit needs. Every serving path
    /// that commits a round — the per-request loop and the serial group round —
    /// calls it, so a new path cannot price the cost table while leaving the
    /// width controller cold. That split is
    /// exactly the #675 GPU failure (ember#603 c31281): the serial group round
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

    /// Cursor-accelerated variant of [`Self::fresh_window_and_median_at`] using
    /// a pre-resolved [`FreshClock`]. Returns the exact same result as
    /// [`Self::fresh_window_and_median_at`].
    #[inline(always)]
    pub(crate) fn fresh_window_and_median_cursor_clock(
        &self,
        clock: FreshClock,
        graph: &str,
        cursor: &mut usize,
    ) -> Option<(usize, Option<u64>)> {
        let entry = self.shape_cursor(graph, cursor)?;
        let observed = entry.observed_at?;
        if !self.is_fresh(clock, observed) || entry.count == 0 {
            return None;
        }
        let samples = usize::try_from(entry.count).unwrap_or(usize::MAX);
        let median = (entry.len != 0).then(|| u64::from(entry.median_micros));
        Some((samples, median))
    }

    /// Cursor-accelerated variant of [`Self::fresh_window_and_median_at`] for
    /// catalogue sweeps. Returns the exact same result as
    /// [`Self::fresh_window_and_median_at`].
    #[cfg(test)]
    #[inline]
    pub(crate) fn fresh_window_and_median_cursor(
        &self,
        now: std::time::Instant,
        graph: &str,
        cursor: &mut usize,
    ) -> Option<(usize, Option<u64>)> {
        self.fresh_window_and_median_cursor_clock(self.fresh_clock(now), graph, cursor)
    }

    /// Single-lookup variant returning both the full fresh [`RoundWindow`] and
    /// the ring median (`None` when the ring is empty), eliminating duplicate
    /// graph-name hashes on the one-lane selector hot path.
    #[inline]
    pub(crate) fn fresh_window_with_median_at(
        &self,
        now: std::time::Instant,
        graph: &str,
    ) -> Option<(RoundWindow, Option<u64>)> {
        #[cfg(test)]
        let now = self.pricing_time(now);
        let entry = self.shape(graph)?;
        let observed = entry.observed_at?;
        if now.saturating_duration_since(observed) > self.ttl || entry.count == 0 {
            return None;
        }
        let window = RoundWindow {
            samples: usize::try_from(entry.count).unwrap_or(usize::MAX),
            micros: entry.total_micros,
            tokens: entry.total_tokens,
        };
        let median = (entry.len != 0).then(|| u64::from(entry.median_micros));
        Some((window, median))
    }

    /// Cheap clock-free guard for [`DenseFallbackPolicy::with_width_model`]:
    /// returns `false` whenever [`Self::arm_spec_rate_at`] is guaranteed to
    /// return `None` regardless of the current clock.
    #[inline]
    pub(crate) fn has_arm_spec_candidate(&self) -> bool {
        self.arm_observed_at.is_some()
            && self.arm_incumbent == self.width.incumbent()
            && self.arm_rounds >= ARM_SPEC_MIN_ROUNDS as u64
            && self.arm_micros > 0
    }

    /// The whole fresh measured window for `graph`, `None` when the shape is
    /// absent or every sample is stale. This is what the one-lane argmax
    /// fallback ranks at [`ROUND_COST_MIN_SAMPLES`] rounds: every round since
    /// the window's TTL reset, not the nine-round median ring, whose
    /// low-acceptance stretch can price a wide rung below a one-token rung
    /// (`david/ember#615` comment 28133). The dense arm prices its own
    /// post-calibration window ([`Self::arm_spec_rate_at`]).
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
pub const MAX_COHORT_LANES: usize = 512;

/// Whether a round's wall time is a steady-state rate sample.
///
/// A round that builds or instantiates its graph pays a one-time capture. The
/// measured cost is 12-24x a steady round — 185-201 ms against the 15.7 ms
/// `tokens8` round (issue #564, comment 24442) — and it happens once per boot
/// per graph. Recording it as a rate made a four-round cold probe price
/// speculation at ~5 tok/s and sent the next seven one-lane requests dense
/// (#564, comment 24872), and the same capture sample priced its shape at 24x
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
    /// This is the rate the arm decision compares, and it is the throughput the
    /// arm actually served across the window. It is deliberately **not** the
    /// median of each round's own `tokens / micros`. A speculative round's
    /// emitted count is variable — the 7-draft C1 round emitted 1 token on 27 %
    /// of rounds and 2 on another 27 % (issue #564, comment 24442) — so the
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

#[cfg(test)]
mod cursor_tests {
    use super::*;

    #[test]
    fn fresh_window_and_median_cursor_matches_binary_search_in_all_orders() {
        let names: Vec<&str> = include_str!("../../../../fixtures/mtp-catalogue-72a332e7.txt")
            .lines()
            .filter(|name| {
                name.starts_with("packed-speculative") || name.starts_with("speculative")
            })
            .collect();
        let start = std::time::Instant::now();
        let mut costs = RoundCosts::new();
        for (i, &name) in names.iter().enumerate() {
            if i % 5 == 0 {
                continue; // Leave holes to test missing-key cursor progression.
            }
            let us = 4_000 + (i as u64) * 53;
            for _ in 0..ROUND_COST_MIN_SAMPLES {
                costs.observe_at(start, name, us, 4, RoundKind::Steady);
            }
        }
        // Leave one entry in the hot overlay shadowing a previously flushed key.
        costs.observe_at(start, names[3], 9_999, 7, RoundKind::Steady);

        // Catalogue order (batch-sorted, lexicographic within each batch).
        let mut sorted = names.clone();
        sorted.sort_by_key(|&n| {
            let g = ember_core::mtp::SpecGraph::from_name(n).unwrap();
            (g.batch, g.width)
        });
        let reversed: Vec<&str> = sorted.iter().copied().rev().collect();
        let stale_now = start + ROUND_COST_TTL + std::time::Duration::from_secs(1);

        for now in [start, stale_now] {
            for order in [sorted.as_slice(), reversed.as_slice(), names.as_slice()] {
                let mut cursor = 0usize;
                for &name in order {
                    let got = costs.fresh_window_and_median_cursor(now, name, &mut cursor);
                    let exp = costs.fresh_window_and_median_at(now, name);
                    assert_eq!(got, exp, "mismatch for {name}");
                }
            }
        }
    }

    #[test]
    fn fresh_clock_matches_direct_lookup_across_ttl_edges_and_hot_updates() {
        let base = std::time::Instant::now();
        let ttl = std::time::Duration::from_secs(10);
        let mut costs = RoundCosts::new().with_ttl(ttl);
        let keys = [
            "packed-speculative32x8-drafts7-tokens128",
            "packed-speculative32x8-drafts7-tokens33",
            "packed-speculative16x8-drafts7-tokens100",
            "packed-speculative16x8-drafts7-tokens17",
            "speculative4x1",
            "custom-non-spec-graph",
        ];
        for (i, &k) in keys.iter().enumerate() {
            let obs = base + std::time::Duration::from_secs(i as u64);
            for _ in 0..ROUND_COST_MIN_SAMPLES {
                costs.observe_at(obs, k, 5_000 + i as u64 * 100, 4, RoundKind::Steady);
            }
        }
        // Snapshot round-trip and equality check across ShapeTable rebuild.
        let restored = RoundCosts::from_snapshot_at(
            &costs.snapshot_at(base + std::time::Duration::from_secs(6)),
            base + std::time::Duration::from_secs(6),
        );
        for &k in &keys {
            assert_eq!(
                restored.fresh_window_and_median_at(base + std::time::Duration::from_secs(6), k),
                costs.fresh_window_and_median_at(base + std::time::Duration::from_secs(6), k),
                "snapshot mismatch for {k}"
            );
        }
        // Check exact TTL edge (observed == cutoff), 1ns past TTL, and future observation.
        for offset_ns in [
            0u64,
            5_000_000_000,
            10_000_000_000,
            10_000_000_001,
            12_000_000_000,
            15_000_000_001,
        ] {
            let now = base + std::time::Duration::from_nanos(offset_ns);
            let clock = costs.fresh_clock(now);
            let mut cursor = 0usize;
            for &k in keys.iter().chain(&["missing-graph"]) {
                assert_eq!(
                    costs.fresh_window_and_median_cursor_clock(clock, k, &mut cursor),
                    costs.fresh_window_and_median_at(now, k),
                    "edge mismatch for {k} at +{offset_ns}ns"
                );
            }
        }
    }

    #[test]
    fn logical_decode_prefixed_graphs_feed_width_controller_and_shape_order() {
        let now = std::time::Instant::now();
        let plain = "packed-speculative1x8-drafts7-tokens8";
        let narrow = "narrow-packed-speculative1x8-drafts7-tokens8";
        let cp4 = "cp4_packed-speculative1x8-drafts7-tokens8";

        let empty_snap = RoundCosts::new().width_estimate().snapshot();
        let mut c_plain = RoundCosts::new();
        let mut c_narrow = RoundCosts::new();
        let mut c_cp4 = RoundCosts::new();
        c_plain.note_launched(plain);
        c_narrow.note_launched(narrow);
        c_cp4.note_launched(cp4);
        assert_ne!(c_plain.width_estimate().snapshot(), empty_snap);
        assert_eq!(
            c_narrow.width_estimate().snapshot(),
            c_plain.width_estimate().snapshot()
        );
        assert_eq!(
            c_cp4.width_estimate().snapshot(),
            c_plain.width_estimate().snapshot()
        );

        let rounds = WIDTH_COST_CALIBRATION_SAMPLES + ARM_SPEC_MIN_ROUNDS;
        for _ in 0..rounds {
            c_plain.observe_committed_at(now, plain, 5_000, 6, 7, 5, RoundKind::Steady, 1);
            c_narrow.observe_committed_at(now, narrow, 5_000, 6, 7, 5, RoundKind::Steady, 1);
            c_cp4.observe_committed_at(now, cp4, 5_000, 6, 7, 5, RoundKind::Steady, 1);
        }
        assert_eq!(c_narrow.width_estimate().rounds(), rounds as u64);
        assert_eq!(c_cp4.width_estimate().rounds(), rounds as u64);
        assert_eq!(
            c_narrow.width_estimate().snapshot(),
            c_plain.width_estimate().snapshot()
        );
        assert_eq!(
            c_cp4.width_estimate().snapshot(),
            c_plain.width_estimate().snapshot()
        );
        assert_eq!(
            c_narrow.arm_spec_rate_at(now),
            c_plain.arm_spec_rate_at(now)
        );
        assert_eq!(c_cp4.arm_spec_rate_at(now), c_plain.arm_spec_rate_at(now));
        assert!(c_narrow.arm_spec_rate_at(now).is_some());

        assert_eq!(
            cmp_shape_order(
                "narrow-packed-speculative16x8-drafts7-tokens91",
                "narrow-packed-speculative16x8-drafts7-tokens108",
            ),
            std::cmp::Ordering::Less
        );
        assert_eq!(
            cmp_shape_order(
                "cp4_packed-speculative4x8-drafts7-tokens8",
                "cp4_packed-speculative4x8-drafts7-tokens16",
            ),
            std::cmp::Ordering::Less
        );
    }

    #[test]
    fn write_snapshot_json_and_single_lookup_match_reference_byte_for_byte() {
        let base = std::time::Instant::now();
        let ttl = std::time::Duration::from_secs(10);
        let mut costs = RoundCosts::new().with_ttl(ttl);
        let mut empty_got = Vec::new();
        costs.write_snapshot_json_at(base, &mut empty_got).unwrap();
        assert_eq!(
            empty_got,
            serde_json::to_vec(&costs.snapshot_at(base)).unwrap()
        );
        assert!(!costs.has_arm_spec_candidate());

        let keys = [
            "packed-speculative32x8-drafts7-tokens128",
            "packed-speculative1x8-drafts7-tokens8",
            "packed-speculative4x8-drafts7-tokens16",
            "speculative4x1",
        ];
        for (i, &k) in keys.iter().enumerate() {
            let obs = base + std::time::Duration::from_secs(i as u64);
            for s in 0..4 {
                costs.observe_at(
                    obs,
                    k,
                    4_000 + i as u64 * 100 + s * 10,
                    4,
                    RoundKind::Steady,
                );
            }
            costs.observe_acceptance(k, 4_200, 7, 4);
        }
        // Hot shadows an existing key in `shapes` and also test a brand-new hot key.
        costs.observe_at(
            base + std::time::Duration::from_secs(5),
            keys[1],
            3_900,
            6,
            RoundKind::Steady,
        );
        let now = base + std::time::Duration::from_secs(11);
        let mut got = Vec::new();
        costs.write_snapshot_json_at(now, &mut got).unwrap();
        assert_eq!(got, serde_json::to_vec(&costs.snapshot_at(now)).unwrap());

        costs.observe_at(
            now,
            "brand-new\"escaped\\graph",
            5_123,
            3,
            RoundKind::Steady,
        );
        let mut got2 = Vec::new();
        costs.write_snapshot_json_at(now, &mut got2).unwrap();
        assert_eq!(got2, serde_json::to_vec(&costs.snapshot_at(now)).unwrap());

        for &k in keys
            .iter()
            .chain(&["brand-new\"escaped\\graph", "missing-graph"])
        {
            let expected = costs
                .fresh_window_at(now, k)
                .map(|w| (w, costs.median_at(now, k)));
            assert_eq!(
                costs.fresh_window_with_median_at(now, k),
                expected,
                "single-lookup mismatch for {k}"
            );
        }
    }
}
