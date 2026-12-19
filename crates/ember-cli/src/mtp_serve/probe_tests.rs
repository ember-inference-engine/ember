//! The arm probe cadence's tests.
//!
//! Split out of `mtp_serve`'s `tests` module because that file sits at its
//! 8,925-line size ceiling (`tools/file-size-allow.tsv`): the bound these
//! tests pin would otherwise grow an allowlisted file past it. The move
//! changes no assertion.

use super::*;

#[test]
fn the_cadence_skips_the_dense_probe_when_speculation_wins() {
    // 3 tokens / 6 ms = 500 tok/s against dense 1 / 6.5 ms = 153.8. The
    // dense window's only sample cannot reach 500 / 1.10, so the arm is
    // speculative and a whole-request dense probe is skipped. The C1 agent
    // p95 turn has this shape: 365 tokens at 150.1 tok/s against the
    // cell's 404.8 (`david/ember#603` c32762).
    let mut policy = DenseFallbackPolicy::seeded(1, 6_000, 3, 6_500);
    policy.probe_interval = 1;
    let expected =
        DenseFallbackPolicy::expected_emitted_for(1, 4, AcceptanceEstimate::observed(4, 3))
            .expect("an acceptance estimate");
    assert_eq!(
        policy.arm(1, Some(expected)),
        (SpecArm::Speculative, ArmReason::MeasuredSpeculative)
    );
    assert_eq!(policy.take_probe(1, SpecArm::Speculative), None);
    assert_eq!(policy.dense_skips, 1, "the skip is counted");
    // A request already on the arm being sampled is never told to sample
    // itself, and it does not consume the skip budget.
    assert_eq!(policy.take_probe(1, SpecArm::Dense), None);
    assert_eq!(policy.dense_skips, 1);
}

/// The skip is bounded: after [`DENSE_PROBE_SKIP_LIMIT`] suppressed probes
/// the next scheduled interval runs dense, so a dense improvement the
/// window has not seen yet is still measured.
#[test]
fn the_dense_skip_is_bounded_so_an_improvement_is_still_measured() {
    let mut policy = DenseFallbackPolicy::seeded(1, 6_000, 3, 6_500);
    policy.probe_interval = 1;
    for skipped in 1..=DENSE_PROBE_SKIP_LIMIT {
        assert_eq!(
            policy.take_probe(1, SpecArm::Speculative),
            None,
            "skip {skipped} is inside the bound"
        );
        assert_eq!(policy.dense_skips, skipped);
    }
    assert_eq!(
        policy.take_probe(1, SpecArm::Speculative),
        Some(SpecArm::Dense),
        "the floor must re-measure dense even while speculation leads"
    );
    assert_eq!(policy.dense_skips, 0, "an issued probe resets the bound");
    assert_eq!(
        policy.take_probe(1, SpecArm::Speculative),
        None,
        "the bound re-arms after the probe"
    );
    assert_eq!(policy.dense_skips, 1);
}

/// The skip reopens as soon as a dense sample could win again: a measured
/// speculative rate that falls back toward the window restores the cadence
/// on the interval right after a skipped probe.
#[test]
fn a_falling_speculative_rate_reopens_the_dense_probe() {
    let mut policy = DenseFallbackPolicy::seeded(1, 6_000, 3, 6_500);
    policy.probe_interval = 1;
    // 500 tok/s against dense's only 153.8: the interval is skipped.
    assert_eq!(policy.take_probe(1, SpecArm::Speculative), None);
    assert_eq!(policy.dense_skips, 1);
    // The controller's measured rate falls to 160: still above dense
    // (153.8, so dense remains the losing arm) but below 153.8 * 1.10, so
    // a dense sample could win and the next interval probes.
    policy.measured_spec_rate = Some(160.0);
    assert_eq!(
        policy.take_probe(1, SpecArm::Speculative),
        Some(SpecArm::Dense)
    );
    assert_eq!(policy.dense_skips, 0);
}

#[test]
fn a_fast_dense_sample_keeps_the_probe_alive() {
    // Dense's window is 2 tokens / 12 ms = 166.7 tok/s, behind the
    // speculative 1 / 3.8 ms = 263.2. Its best sample is 1 / 4 ms = 250,
    // and 263.2 < 250 * 1.10, so a dense sample could still win and the
    // probe stays. A slow aggregate must not hide a fast sample.
    let mut policy = DenseFallbackPolicy::seeded(1, 3_800, 1, 8_000);
    policy.observe_dense(1, 4_000, RoundKind::Steady);
    policy.probe_interval = 1;
    let expected =
        DenseFallbackPolicy::expected_emitted_for(1, 4, AcceptanceEstimate::observed(4, 3))
            .expect("an acceptance estimate");
    assert_eq!(
        policy.arm(1, Some(expected)),
        (SpecArm::Speculative, ArmReason::MeasuredSpeculative)
    );
    assert_eq!(
        policy.take_probe(1, SpecArm::Speculative),
        Some(SpecArm::Dense)
    );
}

/// The carried dense window is what lets a boot's **first** one-lane request
/// take the speculative arm. Without it the arm has no dense sample and
/// serves `calibration-dense` for a whole request; with it the request is the
/// speculative probe, and the carried window prices the dense arm in the
/// same units the boot measured ([`DenseFallbackPolicy::dense_totals`]).
#[test]
fn a_carried_dense_window_serves_the_first_one_lane_request_speculatively() {
    let expected =
        DenseFallbackPolicy::expected_emitted_for(1, 4, AcceptanceEstimate::official_prior())
            .expect("the official prior prices a depth");
    let mut policy = DenseFallbackPolicy::default();
    assert_eq!(
        policy.arm(1, Some(expected)),
        (SpecArm::Dense, ArmReason::CalibrateDense),
        "a cold boot has no dense sample"
    );
    // The previous boot's nine lane-1 steps at 6.767 ms: 147.8 tok/s.
    assert!(policy.seed_dense_prior(9, 9 * 6_767));
    assert_eq!(
        policy.arm(1, Some(expected)),
        (SpecArm::Speculative, ArmReason::ProbeSpeculative),
        "the carried dense window must not cost a calibration request"
    );
    assert_eq!(policy.dense_totals(1), Some((9, 9 * 6_767, 1)));
    let rate = policy.dense[1].rate().expect("a dense rate");
    assert!((rate - 147.8).abs() < 0.1, "carried rate {rate}");
    assert_eq!(
        policy.dense_skips, DENSE_PROBE_SKIP_LIMIT,
        "the first scheduled probe must be the dense request that confirms it"
    );
}

/// The carried record is a prior, not evidence: the first real one-lane dense
/// step of this boot replaces the window, so the next arm decision prices
/// this boot. A build round is not a step and must not consume the prior.
#[test]
fn the_first_real_dense_step_replaces_the_carried_window() {
    let mut policy = DenseFallbackPolicy::default();
    assert!(policy.seed_dense_prior(9, 60_000));
    policy.observe_dense(1, 12_000, RoundKind::Build);
    assert!(
        policy.dense_seeded,
        "a capture is not the probe that confirms the record"
    );
    assert_eq!(policy.dense_totals(1), Some((9, 60_000, 1)));
    policy.observe_dense(1, 12_000, RoundKind::Steady);
    assert!(!policy.dense_seeded);
    assert_eq!(
        policy.dense_totals(1),
        Some((1, 12_000, 1)),
        "the carried window is replaced, not mixed with this boot's evidence"
    );
}

/// A receipt seed or a real measurement always wins over the carried record.
#[test]
fn a_carried_dense_window_never_overwrites_a_measured_one() {
    let mut policy = DenseFallbackPolicy::seeded(1, 6_000, 3, 6_500);
    assert!(!policy.seed_dense_prior(9, 60_000));
    assert_eq!(policy.dense_totals(1), Some((1, 6_500, 1)));
    assert!(!policy.dense_seeded);
}

/// The carried record's confirmation is not the skip's to postpone: the first
/// scheduled interval of a boot that carries it probes dense even while the
/// speculative rate clears the carried sample by more than the margin.
#[test]
fn the_carried_window_is_confirmed_by_the_first_dense_probe() {
    let mut policy = DenseFallbackPolicy::default();
    assert!(policy.seed_dense_prior(1, 6_500));
    policy.probe_interval = 1;
    policy.require_arm_window = true;
    // The boot's first speculative request fills the aggregate window: 3
    // tokens / 6 ms = 500 tok/s. Its post-calibration window is the rate the
    // arm decision reads.
    policy.observe_spec(1, 3, 6_000, RoundKind::Steady);
    policy.measured_spec_rate = Some(500.0);
    assert_eq!(
        policy.take_probe(1, SpecArm::Speculative),
        Some(SpecArm::Dense),
        "the record is confirmed by a real dense request, not skipped forever"
    );
    assert_eq!(policy.dense_skips, 0, "an issued probe resets the bound");
}
