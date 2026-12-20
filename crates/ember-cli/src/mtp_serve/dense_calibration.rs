//! The one-lane dense window's cross-boot prior: the policy half of
//! [`crate::mtp_calibration`].
//!
//! Split out of `mtp_serve.rs`, whose allowlisted size ceiling
//! (`tools/file-size-allow.tsv`) leaves no room for the carried-window policy.
//! These are inherent impls, so the method paths are unchanged.

use super::*;

impl RateWindow {
    /// The window's aggregate `(tokens, micros, samples)`: the quantity the
    /// arm prices by [`Self::rate`]. A calibration writer records it so the
    /// next boot's prior is this window, not one round of it.
    #[must_use]
    pub fn totals(&self) -> (u64, u64, usize) {
        let mut tokens = 0u64;
        let mut micros = 0u64;
        let valid = self.valid();
        for sample in valid {
            tokens += sample.tokens as u64;
            micros += sample.micros;
        }
        (tokens, micros, valid.len())
    }
}

impl DenseFallbackPolicy {
    /// Record a dense step's wall time. A dense step emits one token per lane.
    /// A step that built its graph is dropped for the reason above.
    ///
    /// The first real one-lane step of a boot that carried a dense window from
    /// the previous boot replaces that window outright: the carried record is
    /// a prior, and this step is the probe that confirms it. Mixing the two
    /// would let a stale record price this boot after the probe ran.
    pub fn observe_dense(&mut self, lanes: usize, micros: u64, kind: RoundKind) {
        if kind == RoundKind::Build {
            return;
        }
        if (1..=MAX_COHORT_LANES).contains(&lanes) && micros > 0 {
            if lanes == 1 {
                if self.dense_seeded {
                    self.dense.clear_at(1);
                    self.dense_seeded = false;
                }
                self.dense_skips = 0;
            }
            self.dense
                .push_at(lanes, CohortSample::new(lanes, lanes, micros));
        }
    }

    /// Seed the one-lane dense window from the previous boot's record.
    ///
    /// This is the only way a boot's first one-lane request can take the
    /// speculative arm without measuring a dense step first: with `dense[1]`
    /// non-empty and `spec[1]` empty, [`Self::arm`] serves the request as the
    /// speculative probe (`probe-speculative`) instead of `calibration-dense`.
    /// A real or receipt-seeded window is never overwritten, and the probe
    /// budget starts spent so the next scheduled probe is a dense request —
    /// the measurement that confirms the record on this boot.
    ///
    /// The sample is the previous window's aggregate, not one round of it: a
    /// lane-1 dense step emits one token, but the carried prior must price the
    /// whole window, so `tokens` is the window's token count. A per-sample
    /// consumer must read the window's totals, not assume `tokens == 1`.
    pub fn seed_dense_prior(&mut self, tokens: u64, micros: u64) -> bool {
        if tokens == 0 || micros == 0 || !self.dense[1].is_empty() {
            return false;
        }
        let tokens = usize::try_from(tokens).unwrap_or(usize::MAX);
        self.dense.push_at(1, CohortSample::new(1, tokens, micros));
        self.dense_seeded = true;
        self.dense_skips = DENSE_PROBE_SKIP_LIMIT;
        true
    }

    /// The lane-`lanes` dense window's aggregate `(tokens, micros, samples)`,
    /// the quantity [`RateWindow::rate`] prices the arm by. A calibration
    /// writer records exactly this, so the next boot's prior is the window
    /// this boot served. `None` for an absent or empty window.
    #[must_use]
    pub fn dense_totals(&self, lanes: usize) -> Option<(u64, u64, usize)> {
        if !(1..=MAX_COHORT_LANES).contains(&lanes) {
            return None;
        }
        let (tokens, micros, samples) = self.dense[lanes].totals();
        (micros > 0 && samples > 0).then_some((tokens, micros, samples))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_one_lane_dense_step_resets_dense_skips_and_avoids_redundant_probe() {
        let mut policy = DenseFallbackPolicy::default();
        assert!(policy.seed_dense_prior(9, 60_000));
        assert_eq!(policy.dense_skips, DENSE_PROBE_SKIP_LIMIT);

        // A capture/build round is not live steady dense evidence and must keep
        // both the carried prior and its unconfirmed skip ceiling intact.
        policy.observe_dense(1, 6_500, RoundKind::Build);
        assert!(policy.dense_seeded);
        assert_eq!(policy.dense_skips, DENSE_PROBE_SKIP_LIMIT);

        // A real steady one-lane dense step replaces the carried prior and
        // re-arms the skip budget so the next scheduled interval does not force
        // a redundant whole-request dense fallback when speculation leads.
        policy.observe_dense(1, 6_500, RoundKind::Steady);
        assert!(!policy.dense_seeded);
        assert_eq!(policy.dense_skips, 0);

        policy.probe_interval = 1;
        policy.require_arm_window = true;
        policy.observe_spec(1, 3, 6_000, RoundKind::Steady);
        policy.measured_spec_rate = Some(500.0);
        for skipped in 1..=DENSE_PROBE_SKIP_LIMIT {
            assert_eq!(
                policy.take_probe(1, SpecArm::Speculative),
                None,
                "skip {skipped} must be honored after real dense measurement"
            );
            assert_eq!(policy.dense_skips, skipped);
        }

        // A multi-lane dense step does not refresh lane-1 dense timing, whereas
        // another real steady one-lane dense step re-arms the skip budget.
        policy.observe_dense(2, 6_500, RoundKind::Steady);
        assert_eq!(policy.dense_skips, DENSE_PROBE_SKIP_LIMIT);
        policy.observe_dense(1, 6_500, RoundKind::Steady);
        assert_eq!(policy.dense_skips, 0);
        assert_eq!(policy.take_probe(1, SpecArm::Speculative), None);
    }
}
