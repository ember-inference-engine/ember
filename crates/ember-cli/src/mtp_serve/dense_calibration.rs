//! The one-lane dense window's cross-boot prior: the policy half of
//! [`crate::mtp_calibration`].
//!
//! Split out of `mtp_serve.rs`, whose allowlisted size ceiling
//! (the file-size allowlist) leaves no room for the carried-window policy.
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
        let mut samples = 0usize;
        for sample in self.samples.iter().flatten() {
            tokens += sample.tokens as u64;
            micros += sample.micros;
            samples += 1;
        }
        (tokens, micros, samples)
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
            if lanes == 1 && self.dense_seeded {
                self.dense[1] = RateWindow::default();
                self.dense_seeded = false;
            }
            self.dense[lanes].push(CohortSample::new(lanes, lanes, micros));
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
        self.dense[1].push(CohortSample::new(1, tokens, micros));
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
