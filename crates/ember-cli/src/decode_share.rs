//! Time-share a join rung with the decoding lanes.
//!
//! A continuous join's 1024-token rungs advance one per boundary (the stall
//! budget does not fit two) and, with the default policy, exactly one decode
//! step runs between two of them. The interval a
//! decoding lane sees is therefore `R + S`: on the C4 replay the
//! default 1024-token rung is 89 ms and the four-row seed step is 8.78 ms, so a
//! decoder runs at 10.2 tok/s while a join is in progress
//! .
//!
//! `EMBER_ADMISSION_DECODE_SHARE=s` (0 < s < 1, unset = one step per rung)
//! keeps the rung and raises the number of decode steps between two rungs.
//! After a boundary's join rungs cost `R` in total (the measured launch table,
//! [`crate::continuous::prefill_launch_cost_us`]), [`steps_for_rung`] returns
//! `floor(R * s / ((1 - s) * S))` steps, where `S` is the plan's priced cover
//! step (the seed table summed over the planned cover groups,
//! [`crate::decode_cover::seed_step_us`]). The claim is a ceiling whenever it
//! funds a step: a step is run only while its whole priced cost fits the
//! remaining claim. A claim below one step still runs the one pre-change step,
//! so a share smaller than `S/R` cannot reduce the count further. Unset, the
//! sequence is the pre-change one (one decode step per boundary, even when no
//! rung ran).
//!
//! On the DSV41 table (1024 rung = 89 ms; seed steps 6.38 / 7.27 / 8.78 ms at
//! one, two and four rows) the policy gives:
//!
//! | share | 1 row | 2 rows | 4 rows | 4-row lane | 4-row prefill |
//! |---:|---:|---:|---:|---:|---:|
//! | 0.5 | 13 | 12 | 10 | 56 tok/s | 5.8k tok/s |
//! | 0.75 | 41 | 36 | 30 | 85 tok/s | 2.9k tok/s |
//!
//! `56 tok/s` is `10 / (89 + 10 * 8.78) ms` and `5.8k` is `1024 / 176.8 ms`;
//! the rung's own launch rate (11.5k prompt tok/s) is unchanged, and the
//! prefilling lane's wall grows by the decode time the share gives back.
//!
//! A boundary whose decoding wave is a lone speculative lane keeps the
//! pre-change one round. That round's graph and length are chosen by the
//! leader-only width controller (`mtp_width`), whose measured table moves on
//! every commit; a second step would plan from rank 0's fresh table and the
//! followers' boundary copy, and the launch gate would refuse two graph
//! identities, C4 SHARE: `tokens8` on three ranks and
//! `tokens7` on one). A dense wave — the one-token-per-boundary case this
//! policy exists for — keeps `K`. A speculative round is not that case: it
//! already commits up to the catalogue width per boundary.
//!
//! A stretch is capped at [`STARVATION_BOUND_US`] so a joiner queued behind a
//! long rung reaches a boundary within two seconds. A boundary whose budget
//! skips the joiner forces its turn at the next plan once the lane's admission
//! age crosses the bound, so the overshoot is one boundary interval (the rung
//! plus the stretch): the wait is about two seconds plus that interval, even
//! when the budget is spent. The boundary funds the stretch's KV pages up
//! front (`serve`'s planned growth), so the stretch never grows pages at the
//! rank-local decode seam.

use std::sync::atomic::{AtomicU32, Ordering};

/// The opt-in share of a join rung's wall time that the decoding lanes get.
pub(crate) const DECODE_SHARE_ENV: &str = "EMBER_ADMISSION_DECODE_SHARE";

/// The longest a boundary's decode stretch may run. A joiner arriving while
/// the stretch runs is admitted at the next boundary, so this bounds its wait
/// for a first rung (a rung already planned is part of that boundary, not the
/// stretch).
pub(crate) const STARVATION_BOUND_US: u64 = 2_000_000;

const PARTS_PER_MILLION: u64 = 1_000_000;

/// The share as parts per million, set once at boot. Zero means unset.
static DECODE_SHARE_PPM: AtomicU32 = AtomicU32::new(0);

/// Set (or clear, with `None`) the decode share. Set once at boot.
pub(crate) fn set_decode_share_ppm(share: Option<u32>) {
    DECODE_SHARE_PPM.store(share.unwrap_or(0), Ordering::Relaxed);
}

/// The configured share in parts per million, or `None` when the policy is
/// unset.
#[must_use]
pub(crate) fn decode_share_ppm() -> Option<u32> {
    #[cfg(test)]
    if let Some(share) = DECODE_SHARE_TEST.with(std::cell::Cell::get) {
        return share;
    }
    let share = DECODE_SHARE_PPM.load(Ordering::Relaxed);
    (share > 0).then_some(share)
}

#[cfg(test)]
thread_local! {
    /// Per-thread override for tests that need a share without racing the
    /// process-wide boot setting. The outer `Option` is "is overridden"; the
    /// inner one is the share (`None` = unset).
    static DECODE_SHARE_TEST: std::cell::Cell<Option<Option<u32>>> =
        const { std::cell::Cell::new(None) };
}

/// Run `f` with the decode share forced on (or unset) in this thread.
#[cfg(test)]
pub(crate) fn with_decode_share<R>(share: Option<u32>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Option<u32>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            DECODE_SHARE_TEST.with(|slot| slot.set(self.0));
        }
    }
    let previous = DECODE_SHARE_TEST.with(|slot| slot.replace(Some(share)));
    let _restore = Restore(previous);
    f()
}

/// Parse the raw environment value. Unset or empty is the pre-change policy
/// (one decode step per rung); anything else must be a decimal fraction
/// strictly between 0 and 1.
pub(crate) fn parse_decode_share(raw: Option<&str>) -> Result<Option<u32>, String> {
    let Some(text) = raw.map(str::trim).filter(|text| !text.is_empty()) else {
        return Ok(None);
    };
    let value: f64 = text.parse().map_err(|_| {
        format!("{DECODE_SHARE_ENV} must be a decimal fraction between 0 and 1, e.g. 0.5")
    })?;
    if !value.is_finite() || value <= 0.0 || value >= 1.0 {
        return Err(format!(
            "{DECODE_SHARE_ENV} must be strictly between 0 and 1 (got {text})"
        ));
    }
    let ppm = (value * PARTS_PER_MILLION as f64).round();
    if !(1.0..=f64::from(u32::MAX)).contains(&ppm) {
        return Err(format!(
            "{DECODE_SHARE_ENV} is too small to express (got {text})"
        ));
    }
    let ppm = ppm as u32;
    if ppm >= PARTS_PER_MILLION as u32 {
        return Err(format!(
            "{DECODE_SHARE_ENV} must be strictly between 0 and 1 (got {text})"
        ));
    }
    Ok(Some(ppm))
}

/// The configured share from the process environment, for the boot.
pub(crate) fn decode_share_from_env() -> Result<Option<u32>, String> {
    let raw = std::env::var(DECODE_SHARE_ENV).ok();
    parse_decode_share(raw.as_deref())
}

/// The human-readable share for the boot line and the docs.
#[must_use]
pub(crate) fn share_text(share_ppm: u32) -> String {
    format!("{:.3}", f64::from(share_ppm) / PARTS_PER_MILLION as f64)
}

/// Decode steps to run after a boundary whose join rungs cost `rung_us` in
/// total, at a priced step cost of `step_us`.
///
/// * Unset share: exactly one step, the pre-change sequence.
/// * A positive share: `floor(rung_us * share / ((1 - share) * step_us))`, at
///   least one and at most [`STARVATION_BOUND_US`] worth of steps. The floor is
///   the ceiling on decode's claim whenever the claim funds a step: the steps'
///   priced sum does not exceed the share of the rung. A claim below one step
///   returns one (the pre-change minimum), so a tiny share cannot remove the
///   one step today's policy runs.
/// * A zero rung (no turn ran) or zero step (no decoding lane): one step, the
///   pre-change sequence; the serving loop runs no decode with no live lane.
/// * A speculative boundary also keeps one round, but that is the caller's
///   decision ([`crate::launch_plan::plan_work`]): this function takes no arm
///   and would price the round as the dense cover it will not run.
#[must_use]
pub(crate) fn steps_for_rung(rung_us: u64, step_us: u64, share_ppm: Option<u32>) -> u64 {
    let Some(share) = share_ppm else {
        return 1;
    };
    if step_us == 0 {
        return 1;
    }
    let complement = PARTS_PER_MILLION.saturating_sub(u64::from(share));
    let claim = u128::from(rung_us) * u128::from(share) / u128::from(complement);
    let claim = u64::try_from(claim).unwrap_or(u64::MAX);
    let steps = claim / step_us;
    let burst = (STARVATION_BOUND_US / step_us).max(1);
    steps.clamp(1, burst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_share_parser_is_unset_for_empty_and_reads_a_decimal_fraction() {
        assert_eq!(parse_decode_share(None), Ok(None));
        assert_eq!(parse_decode_share(Some("")), Ok(None));
        assert_eq!(parse_decode_share(Some("  ")), Ok(None));
        assert_eq!(parse_decode_share(Some("0.5")), Ok(Some(500_000)));
        assert_eq!(parse_decode_share(Some(" 0.75 ")), Ok(Some(750_000)));
        assert_eq!(parse_decode_share(Some(".25")), Ok(Some(250_000)));
    }

    #[test]
    fn the_share_parser_refuses_zero_one_and_non_numbers() {
        for raw in ["0", "1", "-0.5", "1.5", "half", "0.5x", "NaN", "inf"] {
            assert!(
                parse_decode_share(Some(raw)).is_err(),
                "{raw:?} must be refused"
            );
        }
        // Smaller than one part per million rounds to zero, which is not a
        // share the policy can express.
        assert!(parse_decode_share(Some("0.0000001")).is_err());
    }

    #[test]
    fn unset_share_is_today_s_one_step_per_rung() {
        assert_eq!(steps_for_rung(89_000, 8_780, None), 1);
        assert_eq!(steps_for_rung(265_000, 6_380, None), 1);
        assert_eq!(steps_for_rung(0, 6_380, None), 1);
    }

    /// The three cohort widths. A 1024-token rung is 89 ms and the
    /// seed step is 6.38 / 7.27 / 8.78 ms at one, two and four rows; the share
    /// is a ceiling, so the floor is the step count (13/12/10 at 0.5 and
    /// 41/36/30 at 0.75) and the four-row arm is the 56/85 tok/s case in the
    /// module docs.
    #[test]
    fn the_rung_buys_the_share_at_one_two_and_four_rows() {
        let rung = crate::continuous::prefill_launch_cost_us(1_024);
        assert_eq!(rung, 89_000);
        for (rows, step, half, three_quarters) in
            [(1, 6_380, 13, 41), (2, 7_270, 12, 36), (4, 8_780, 10, 30)]
        {
            assert_eq!(crate::decode_cover::seed_step_us(rows), step, "{rows} rows");
            assert_eq!(
                steps_for_rung(rung, step, Some(500_000)),
                half,
                "{rows} rows at s=0.5"
            );
            assert_eq!(
                steps_for_rung(rung, step, Some(750_000)),
                three_quarters,
                "{rows} rows at s=0.75"
            );
            // The floor keeps the decode side under its share.
            for share in [500_000u32, 750_000] {
                let steps = steps_for_rung(rung, step, Some(share));
                let decode = u128::from(steps) * u128::from(step);
                let claim = u128::from(rung) * u128::from(share)
                    / u128::from(PARTS_PER_MILLION - u64::from(share));
                assert!(decode <= claim, "{rows} rows, share {share}: {steps} steps");
            }
        }
    }

    /// A long rung cannot hold the boundary loop for more than two seconds of
    /// decode: a queued joiner is admitted at the next boundary. A 4096 rung
    /// (265 ms) at one row and s=0.9 would claim 373 steps (2.38 s); the bound
    /// cuts it to 313 (1.997 s).
    #[test]
    fn the_starvation_bound_caps_the_decode_stretch() {
        let rung = crate::continuous::prefill_launch_cost_us(4_096);
        let step = crate::decode_cover::seed_step_us(1);
        assert_eq!(rung, 265_000);
        assert_eq!(step, 6_380);
        assert_eq!(steps_for_rung(rung, step, Some(900_000)), 313);
        assert!(313 * step <= STARVATION_BOUND_US);
        assert!(314 * step > STARVATION_BOUND_US);
    }

    #[test]
    fn a_step_count_is_never_zero() {
        assert_eq!(steps_for_rung(0, 8_780, Some(500_000)), 1);
        assert_eq!(steps_for_rung(1, 8_780, Some(500_000)), 1);
        assert_eq!(steps_for_rung(89_000, 0, Some(500_000)), 1);
    }

    #[test]
    fn the_share_text_is_the_documented_decimal() {
        assert_eq!(share_text(500_000), "0.500");
        assert_eq!(share_text(750_000), "0.750");
        assert_eq!(share_text(1), "0.000");
    }
}
