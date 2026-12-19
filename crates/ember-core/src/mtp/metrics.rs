//! Acceptance metrics for committed speculative rounds.
//!
//! A *round* here is one committed speculative round: a draft/verify launch
//! whose result passed the ABI-4 gate and was committed to the host lane. A
//! refused, faulty or rolled-back round is not recorded, so every counter
//! describes published work only (`docs/92` §5.1 rule 3, §6.2).
//!
//! Per round the two counts come from the ABI-4 completion record
//! (`docs/92` §2.3): `drafted` is field 9 (offered drafts, `0..=W-1`) and
//! `accepted` is field 10 (`t` or `t-1`, never above the offered count).
//! Derived from them:
//!
//! - `rejected` is the sum of each round's `drafted - accepted`;
//! - *histogram*: bucket `i` counts rounds with exactly `i` accepted drafts.
//!   ABI-6 caps `W` at `MAX_RECORD_TOKENS` (128) and offered drafts at `W - 1`,
//!   so accepted drafts are `0..=127` and the 128 buckets are exhaustive;
//! - *mean accept width* = `accepted / rounds`;
//! - *acceptance rate* = `accepted / drafted`.
//!
//! Counters are additive: [`Metrics::record_round`] only ever increases them,
//! and each addition saturates, so a counter at `u64::MAX` stays there rather
//! than wrapping. `rejected` is accumulated per round rather than derived from
//! the two saturated totals, because independent saturation could otherwise
//! make the difference move backwards at `u64::MAX`.
//!
//! [`Metrics::snapshot`] renders a hand-written JSON object in a fixed field
//! order with no whitespace:
//!
//! ```text
//! {"rounds":N,"drafted":N,"accepted":N,"rejected":N,"acceptance_rate":R,
//!  "mean_accept_width":M,"accepted_per_round":[N,...]}
//! ```
//!
//! (shown wrapped above for readability; the real output is one line). `R` and
//! `M` are JSON numbers with exactly six decimal places, rounded half-up by
//! integer arithmetic (`u128` intermediate), never floating-point formatting:
//! `0.000000`, `3.500000` for 7/2 and `0.666667` for 2/3. A zero denominator
//! yields `0.000000`. Equal counter state therefore always renders the same
//! bytes.
//!
//! Sources: `docs/55-mtp-speculative-decoding-design.md` §6 (what a run must
//! report) and `docs/92-mtp-acceptance.md` §6.2 (acceptance rate as
//! `Σ accepted / Σ offered`).

use std::fmt::Write as _;

/// Number of exact histogram buckets: one per accepted-draft count in
/// `0..=MAX_ACCEPTED_DRAFTS`.
pub const HISTOGRAM_BUCKETS: usize = super::MAX_RECORD_TOKENS;

/// Largest accepted-draft count a committed round can report.
///
/// ABI-6 allows `W` in `1..=128` and offered drafts in `0..=W-1`, so accepted
/// drafts never exceed 127.
pub const MAX_ACCEPTED_DRAFTS: u64 = (HISTOGRAM_BUCKETS - 1) as u64;

/// Cumulative acceptance counters over committed speculative rounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Metrics {
    rounds: u64,
    drafted: u64,
    accepted: u64,
    rejected: u64,
    accepted_per_round: [u64; HISTOGRAM_BUCKETS],
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

impl Metrics {
    /// An empty accumulator.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            rounds: 0,
            drafted: 0,
            accepted: 0,
            rejected: 0,
            accepted_per_round: [0; HISTOGRAM_BUCKETS],
        }
    }

    /// Account for one committed speculative round.
    ///
    /// `drafted` is ABI-4 record field 9 (offered drafts) and `accepted` is
    /// field 10 (accepted drafts). All counters and the matching histogram
    /// bucket are incremented with saturating adds.
    ///
    /// # Panics
    ///
    /// Panics, before mutating anything, unless
    /// `accepted <= drafted && drafted <= MAX_ACCEPTED_DRAFTS`. A round outside
    /// that range is not an ABI-4 committed round and must not be counted.
    pub fn record_round(&mut self, drafted: u64, accepted: u64) {
        assert!(
            accepted <= drafted && drafted <= MAX_ACCEPTED_DRAFTS,
            "invalid committed round: drafted {drafted}, accepted {accepted} \
             (need accepted <= drafted <= {MAX_ACCEPTED_DRAFTS})"
        );
        self.rounds = self.rounds.saturating_add(1);
        self.drafted = self.drafted.saturating_add(drafted);
        self.accepted = self.accepted.saturating_add(accepted);
        self.rejected = self.rejected.saturating_add(drafted - accepted);
        let bucket = accepted as usize;
        self.accepted_per_round[bucket] = self.accepted_per_round[bucket].saturating_add(1);
    }

    /// Committed rounds recorded.
    #[must_use]
    pub const fn rounds(&self) -> u64 {
        self.rounds
    }

    /// Offered drafts summed over those rounds.
    #[must_use]
    pub const fn drafted(&self) -> u64 {
        self.drafted
    }

    /// Accepted drafts summed over those rounds.
    #[must_use]
    pub const fn accepted(&self) -> u64 {
        self.accepted
    }

    /// Offered drafts that were not accepted, summed per round.
    ///
    /// Equal to `drafted() - accepted()` until a total saturates at
    /// `u64::MAX`; the accumulated value stays monotonic even then.
    #[must_use]
    pub const fn rejected(&self) -> u64 {
        self.rejected
    }

    /// A copy of the exact per-round histogram; bucket `i` is the number of
    /// rounds with exactly `i` accepted drafts.
    #[must_use]
    pub const fn histogram(&self) -> [u64; HISTOGRAM_BUCKETS] {
        self.accepted_per_round
    }

    /// `accepted / rounds`: mean accepted drafts per committed round, or `0.0`
    /// before the first round.
    #[must_use]
    pub fn mean_accept_width(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            self.accepted as f64 / self.rounds as f64
        }
    }

    /// `accepted / drafted`: accepted drafts as a fraction of offered drafts,
    /// or `0.0` when no draft was offered.
    #[must_use]
    pub fn acceptance_rate(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }

    /// Render the documented single-line JSON snapshot.
    ///
    /// The field order, key set and six-decimal ratio formatting are fixed, so
    /// equal counter state always produces identical bytes.
    #[must_use]
    pub fn snapshot(&self) -> String {
        let mut out = String::with_capacity(512);
        let ok = "a String cannot fail to format";
        write!(
            out,
            "{{\"rounds\":{},\"drafted\":{},\"accepted\":{},\"rejected\":{},\"acceptance_rate\":",
            self.rounds,
            self.drafted,
            self.accepted,
            self.rejected()
        )
        .expect(ok);
        write_ratio(&mut out, self.accepted, self.drafted);
        out.push_str(",\"mean_accept_width\":");
        write_ratio(&mut out, self.accepted, self.rounds);
        out.push_str(",\"accepted_per_round\":[");
        for (i, count) in self.accepted_per_round.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write!(out, "{count}").expect(ok);
        }
        out.push_str("]}");
        out
    }
}

/// Write `numerator / denominator` with exactly six decimals, rounded half-up.
///
/// Integer-only: `floor((2 * scaled + denominator) / (2 * denominator))` where
/// `scaled = numerator * 1_000_000`. A zero denominator writes `0.000000`.
fn write_ratio(out: &mut String, numerator: u64, denominator: u64) {
    const PLACES: u128 = 1_000_000;
    let fixed = if denominator == 0 {
        0
    } else {
        let scaled = u128::from(numerator) * PLACES;
        let den = u128::from(denominator);
        (2 * scaled + den) / (2 * den)
    };
    write!(out, "{}.{:06}", fixed / PLACES, fixed % PLACES)
        .expect("a String cannot fail to format");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The documented key set, in snapshot order.
    const KEYS: [&str; 7] = [
        "rounds",
        "drafted",
        "accepted",
        "rejected",
        "acceptance_rate",
        "mean_accept_width",
        "accepted_per_round",
    ];

    fn parse(metrics: &Metrics) -> serde_json::Value {
        serde_json::from_str(&metrics.snapshot()).expect("snapshot is valid JSON")
    }

    #[test]
    fn counters_are_monotonic_additive_and_the_histogram_sums_to_rounds() {
        let mut metrics = Metrics::new();
        let mut rounds = 0;
        let mut drafted = 0;
        let mut accepted = 0;
        for (offer, take) in [(6, 3), (1, 1), (0, 0), (7, 5), (2, 0), (4, 4)] {
            let before = metrics;
            metrics.record_round(offer, take);
            rounds += 1;
            drafted += offer;
            accepted += take;

            assert_eq!(metrics.rounds(), rounds);
            assert_eq!(metrics.drafted(), drafted);
            assert_eq!(metrics.accepted(), accepted);
            assert_eq!(metrics.rejected(), drafted - accepted);
            assert_eq!(metrics.histogram().iter().sum::<u64>(), metrics.rounds());
            assert!(metrics.rounds() >= before.rounds());
            assert!(metrics.drafted() >= before.drafted());
            assert!(metrics.accepted() >= before.accepted());
        }
        assert_eq!(metrics.rounds(), 6);
        assert_eq!(metrics.drafted(), 20);
        assert_eq!(metrics.accepted(), 13);
    }

    #[test]
    fn rejected_stays_monotonic_when_the_totals_saturate() {
        let mut metrics = Metrics {
            rounds: u64::MAX,
            drafted: u64::MAX,
            accepted: 0,
            rejected: u64::MAX,
            accepted_per_round: [0; HISTOGRAM_BUCKETS],
        };
        let before = metrics.rejected();
        metrics.record_round(MAX_ACCEPTED_DRAFTS, MAX_ACCEPTED_DRAFTS);

        assert_eq!(metrics.rejected(), before);
        assert_eq!(parse(&metrics)["rejected"].as_u64(), Some(before));
        assert!(metrics.accepted() <= metrics.drafted());
    }

    #[test]
    fn invalid_rounds_panic_before_mutating_any_counter() {
        use std::panic::{catch_unwind, AssertUnwindSafe};

        let mut metrics = Metrics::new();
        metrics.record_round(3, 2);
        let before = metrics;
        for (drafted, accepted) in [(2, 3), (MAX_ACCEPTED_DRAFTS + 1, 0)] {
            let refused = catch_unwind(AssertUnwindSafe(|| {
                metrics.record_round(drafted, accepted);
            }));
            assert!(refused.is_err(), "({drafted}, {accepted}) must be refused");
            assert_eq!(metrics, before, "a refused round must not mutate counters");
        }
    }

    #[test]
    fn histogram_buckets_are_exact_for_every_accepted_count() {
        let mut metrics = Metrics::new();
        for accepted in 0..=MAX_ACCEPTED_DRAFTS {
            metrics.record_round(MAX_ACCEPTED_DRAFTS, accepted);
        }
        assert_eq!(metrics.rounds(), HISTOGRAM_BUCKETS as u64);
        assert_eq!(
            metrics.drafted(),
            HISTOGRAM_BUCKETS as u64 * MAX_ACCEPTED_DRAFTS
        );
        assert_eq!(
            metrics.accepted(),
            MAX_ACCEPTED_DRAFTS * (MAX_ACCEPTED_DRAFTS + 1) / 2
        );
        assert_eq!(metrics.histogram(), [1; HISTOGRAM_BUCKETS]);
        assert_eq!(metrics.histogram().iter().sum::<u64>(), metrics.rounds());
    }

    #[test]
    fn mean_accept_width_and_acceptance_rate_are_exact_for_known_inputs() {
        let mut metrics = Metrics::new();
        for (offer, take) in [
            (7, 7),
            (7, 7),
            (5, 4),
            (3, 2),
            (2, 1),
            (2, 1),
            (2, 0),
            (1, 0),
        ] {
            metrics.record_round(offer, take);
        }
        assert_eq!(
            (metrics.rounds(), metrics.drafted(), metrics.accepted()),
            (8, 29, 22)
        );
        assert_eq!(metrics.mean_accept_width(), 2.75);
        assert!((metrics.acceptance_rate() - 22.0 / 29.0).abs() < 1e-6);
    }

    #[test]
    fn empty_snapshot_has_the_documented_shape() {
        let metrics = Metrics::new();
        let snapshot = metrics.snapshot();
        let json = parse(&metrics);

        assert_eq!(json.as_object().expect("object").len(), KEYS.len());
        for key in KEYS {
            assert!(json.get(key).is_some(), "missing key {key}");
        }

        assert_eq!(json["rounds"].as_u64(), Some(0));
        assert_eq!(json["drafted"].as_u64(), Some(0));
        assert_eq!(json["accepted"].as_u64(), Some(0));
        assert_eq!(json["rejected"].as_u64(), Some(0));
        assert_eq!(json["acceptance_rate"].as_f64(), Some(0.0));
        assert_eq!(json["mean_accept_width"].as_f64(), Some(0.0));
        assert_eq!(
            json["accepted_per_round"]
                .as_array()
                .expect("array")
                .iter()
                .map(serde_json::Value::as_u64)
                .collect::<Vec<_>>(),
            vec![Some(0); HISTOGRAM_BUCKETS]
        );

        assert!(snapshot.contains("\"acceptance_rate\":0.000000"));
        assert!(snapshot.contains("\"mean_accept_width\":0.000000"));
        assert_eq!(metrics.mean_accept_width(), 0.0);
        assert_eq!(metrics.acceptance_rate(), 0.0);
    }

    #[test]
    fn populated_snapshot_matches_the_counters_and_pins_its_bytes() {
        let mut metrics = Metrics::new();
        metrics.record_round(3, 2);
        metrics.record_round(1, 1);

        let snapshot = metrics.snapshot();
        let tail = ",0".repeat(HISTOGRAM_BUCKETS - 3);
        let expected_snapshot = format!(
            "{{\"rounds\":2,\"drafted\":4,\"accepted\":3,\"rejected\":1,\
             \"acceptance_rate\":0.750000,\"mean_accept_width\":1.500000,\
             \"accepted_per_round\":[0,1,1{tail}]}}"
        );
        assert_eq!(snapshot, expected_snapshot);

        let json = parse(&metrics);
        assert_eq!(json["rounds"].as_u64(), Some(metrics.rounds()));
        assert_eq!(json["drafted"].as_u64(), Some(metrics.drafted()));
        assert_eq!(json["accepted"].as_u64(), Some(metrics.accepted()));
        assert_eq!(json["rejected"].as_u64(), Some(metrics.rejected()));
        assert!((json["acceptance_rate"].as_f64().unwrap() - 0.75).abs() < 1e-9);
        assert!((json["mean_accept_width"].as_f64().unwrap() - 1.5).abs() < 1e-9);
        let mut expected_buckets = vec![Some(0); HISTOGRAM_BUCKETS];
        expected_buckets[1] = Some(1);
        expected_buckets[2] = Some(1);
        assert_eq!(
            json["accepted_per_round"]
                .as_array()
                .expect("array")
                .iter()
                .map(serde_json::Value::as_u64)
                .collect::<Vec<_>>(),
            expected_buckets
        );
    }

    #[test]
    fn wide_rounds_up_to_max_accepted_drafts_record_without_panicking() {
        let mut metrics = Metrics::new();
        metrics.record_round(31, 31);
        metrics.record_round(63, 40);
        metrics.record_round(MAX_ACCEPTED_DRAFTS, MAX_ACCEPTED_DRAFTS);

        assert_eq!(metrics.rounds(), 3);
        assert_eq!(metrics.drafted(), 31 + 63 + MAX_ACCEPTED_DRAFTS);
        assert_eq!(metrics.accepted(), 31 + 40 + MAX_ACCEPTED_DRAFTS);
        assert_eq!(metrics.rejected(), 63 - 40);
        let h = metrics.histogram();
        assert_eq!(h[31], 1);
        assert_eq!(h[40], 1);
        assert_eq!(h[MAX_ACCEPTED_DRAFTS as usize], 1);
        assert_eq!(h.iter().sum::<u64>(), 3);
    }

    #[test]
    fn equal_state_and_reordered_rounds_render_identical_snapshots() {
        let rounds = [(4, 3), (0, 0), (7, 2), (1, 1), (2, 0)];

        let mut forward = Metrics::new();
        for (offer, take) in rounds {
            forward.record_round(offer, take);
        }
        let first = forward.snapshot();
        assert_eq!(forward.snapshot(), first);

        let copied = forward;
        assert_eq!(copied.snapshot(), first);

        let mut backward = Metrics::new();
        for (offer, take) in rounds.iter().rev() {
            backward.record_round(*offer, *take);
        }
        assert_eq!(backward, forward);
        assert_eq!(backward.snapshot(), first);
    }

    #[test]
    fn ratios_round_half_up_at_the_sixth_decimal() {
        fn ratio(numerator: u64, denominator: u64) -> String {
            let mut out = String::new();
            write_ratio(&mut out, numerator, denominator);
            out
        }

        assert_eq!(ratio(0, 0), "0.000000");
        assert_eq!(ratio(7, 2), "3.500000");
        assert_eq!(ratio(2, 3), "0.666667");
        assert_eq!(ratio(1, 128), "0.007813");
        assert_eq!(ratio(1, 2_000_000), "0.000001");
        assert_eq!(ratio(1, 4_000_000), "0.000000");
    }
}
