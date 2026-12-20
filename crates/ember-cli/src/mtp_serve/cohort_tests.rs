//! CPU tests for the cohort mask's price and arm at a multi-lane boundary.

use super::tests::{lanes, packed_device_catalog};
use super::*;

/// The serving planner submits the cohort mask; the compatibility
/// `plan_with_policy` entry point (no measured costs) still submits every
/// live lane. Two cheap lanes and two expensive ones on a 10 ms two-row
/// shape beat the same cohort on a 30 ms four-row shape.
#[test]
fn a_measured_multi_lane_wave_submits_the_cohort_mask() {
    let catalog = packed_device_catalog(&[
        "packed-speculative2x8-drafts7-tokens16",
        "packed-speculative4x8-drafts7-tokens32",
    ]);
    let policy = VerificationPolicy {
        max_verification_tokens: 0,
        ..VerificationPolicy::for_catalog(&catalog)
    };
    let mut lanes = lanes(4, 64, 512);
    for (index, lane) in lanes.iter_mut().enumerate() {
        if index < 2 {
            lane.forecast.observe_round(7, 7, false, 0, None);
        } else {
            lane.forecast.observe_round(7, 0, true, 0, None);
        }
    }
    let mut costs = RoundCosts::new();
    let now = std::time::Instant::now();
    // Three fresh rounds clear the same sample gate the one-lane path
    // applies; below it both shapes are exploration candidates.
    for _ in 0..ROUND_COST_MIN_SAMPLES {
        costs.observe_at(
            now,
            "packed-speculative2x8-drafts7-tokens16",
            10_000,
            6,
            RoundKind::Steady,
        );
        costs.observe_at(
            now,
            "packed-speculative4x8-drafts7-tokens32",
            30_000,
            9,
            RoundKind::Steady,
        );
    }
    let (plan, expected, duration) = catalog
        .plan_with_costs_priced_at(&lanes, &policy, &costs, now)
        .expect("a measured cohort plans");
    assert_eq!(
        plan.named.name, "packed-speculative2x8-drafts7-tokens16",
        "the two cheap lanes at 10 ms outprice four at 30 ms"
    );
    assert_eq!(plan.submitted.len(), 2);
    assert_eq!(
        plan.lengths
            .iter()
            .filter(|length| length.is_some())
            .count(),
        2
    );
    assert_eq!(plan.total_rows, 16);
    assert!(expected > 0.0);
    assert_eq!(duration, Some(10_000));
    assert!(!plan.probe, "a measured shape is not an exploration probe");

    // The fixed-width compatibility entry point has no measured table to
    // price a mask, so it keeps the full cohort.
    let whole = catalog
        .plan_with_policy(&lanes, &policy)
        .expect("the compatibility plan");
    assert_eq!(whole.named.name, "packed-speculative4x8-drafts7-tokens32");
    assert_eq!(whole.submitted.len(), 4);
    assert!(
        !whole.probe,
        "a route with no measured table did not explore a probe"
    );
}

#[test]
fn finished_pins_do_not_disable_packed_cohorts() {
    let catalog = packed_device_catalog(&["packed-speculative2x8-drafts7-tokens16"]);
    let policy = VerificationPolicy::for_catalog(&catalog);
    for slots in [3, 65] {
        for grammar in [true, false] {
            let mut wave = lanes(2, 3, 512);
            let last = wave.pop().unwrap();
            wave.extend(lanes(slots - 2, 1, 512));
            wave[1].lane.grammar = grammar;
            wave[1].force_width_one = !grammar;
            wave.push(last);

            let (plan, _, _) = catalog
                .plan_with_costs_priced(&wave, &policy, &RoundCosts::new())
                .unwrap();
            assert_eq!(plan.submitted, [0, slots - 1]);
            assert_eq!(plan.total_rows, 4);
            assert_eq!(plan.lengths[1], None);

            // The same pin on a live slot still requires a width-one graph.
            wave[0].lane.grammar = grammar;
            wave[0].force_width_one = !grammar;
            assert!(catalog
                .plan_with_costs_priced(&wave, &policy, &RoundCosts::new())
                .is_err());
        }
    }
}

#[test]
fn equal_price_shapes_keep_the_name_tie_break_and_original_lane_indices() {
    let catalog = packed_device_catalog(&[
        "packed-speculative2x8-drafts7-tokens8",
        "packed-speculative2x8-drafts7-tokens16",
    ]);
    let mut wave = lanes(2, 3, 512);
    wave.insert(1, lanes(1, 1, 512).pop().unwrap()); // finished at admission
    let (plan, _, duration) = catalog
        .plan_with_costs_priced(
            &wave,
            &VerificationPolicy::for_catalog(&catalog),
            &RoundCosts::new(),
        )
        .unwrap();
    assert_eq!(plan.named.name, "packed-speculative2x8-drafts7-tokens16");
    assert_eq!(plan.submitted, [0, 2]);
    assert_eq!(plan.lengths, [Some(2), None, Some(2)]);
    assert_eq!(plan.total_rows, 4);
    assert!(plan.probe && duration.is_none());
}

/// Under the mask every MTP-eligible admission prefills a sidecar, including
/// the first lane of a wave and a one-lane admission that may later join one.
/// A dense prefill would make its wave dense and `demote_dense_wave` would
/// drop every sibling's sidecar, so even a measured dense win keeps the
/// speculative prefill (`CohortSidecar`). `take_probe` never serves a whole
/// request dense: the boundary guard re-samples through width-one and packed
/// rounds. The uncapped limit is the historical development arm; the default
/// limit zero is main's rule, unchanged.
#[test]
fn a_masked_multi_lane_cohort_never_prefills_dense() {
    let mut policy = DenseFallbackPolicy {
        cohort_mask_limit: usize::MAX,
        ..DenseFallbackPolicy::default()
    };
    assert_eq!(
        policy.arm(4, None),
        (SpecArm::Speculative, ArmReason::ProbeSpeculative)
    );
    assert_eq!(
        policy.arm(1, None),
        (SpecArm::Speculative, ArmReason::ProbeSpeculative)
    );
    assert_eq!(
        policy.arm(MAX_COHORT_LANES + 1, None),
        (SpecArm::Speculative, ArmReason::ProbeSpeculative)
    );
    // Dense 4 tokens in 11 ms = 363.6 tok/s aggregate (90.9/lane); the
    // synthetic packed round 4 in 29 ms = 137.9. The table would pick dense,
    // but a dense prefill would demote the cohort.
    policy.observe_dense(4, 11_000, RoundKind::Steady);
    policy.observe_spec(4, 4, 29_000, RoundKind::Steady);
    assert_eq!(
        policy.arm(4, Some(4.0)),
        (SpecArm::Speculative, ArmReason::CohortSidecar)
    );
    assert_eq!(policy.take_probe(4, SpecArm::Speculative), None);
    assert_eq!(policy.take_probe(1, SpecArm::Dense), None);

    // The default limit zero is main's rule, before any table is read.
    let off = DenseFallbackPolicy::default();
    assert_eq!(off.arm(4, None), (SpecArm::Dense, ArmReason::MultiLane));
    assert_eq!(
        off.arm(1, None),
        (SpecArm::Dense, ArmReason::CalibrateDense)
    );
}

#[test]
fn fixed_and_draft_free_boots_keep_the_cohort_mask_off() {
    for (adaptive, draft_tokens) in [(false, 7), (true, 0)] {
        let verification = VerificationPolicy {
            adaptive,
            draft_tokens,
            ..VerificationPolicy::default()
        };
        assert_eq!(
            seeded_dense_fallback(&verification, None)
                .0
                .cohort_mask_limit,
            0,
            "ineligible boot: {verification:?}"
        );
    }
}

#[test]
fn an_adaptive_boot_without_a_wide_catalogue_masks_only_through_four() {
    let (policy, _) = seeded_dense_fallback(
        &VerificationPolicy {
            adaptive: true,
            draft_tokens: 7,
            ..VerificationPolicy::default()
        },
        None,
    );
    for width in [2, 3, 4, 5, 8, 16] {
        let expected = if width <= 4 {
            SpecArm::Speculative
        } else {
            SpecArm::Dense
        };
        assert_eq!(policy.arm(width, None).0, expected, "C{width}");
    }
}

#[test]
fn a_measured_win_above_the_cap_does_not_enable_a_probe() {
    let mut policy = DenseFallbackPolicy {
        cohort_mask_limit: crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT,
        ..DenseFallbackPolicy::default()
    };
    policy.observe_dense(8, 11_000, RoundKind::Steady);
    policy.observe_spec(8, 32, 29_000, RoundKind::Steady);
    assert_eq!(
        policy.arm(8, Some(32.0)),
        (SpecArm::Dense, ArmReason::MultiLane)
    );
    assert_eq!(policy.take_probe(8, SpecArm::Dense), None);
}

#[test]
fn a_multi_lane_cohort_never_speculates_without_the_mask() {
    // With a zero mask cap, a cohort of two or more lanes is
    // dense before any table is read: even a cost model where the
    // speculative arm is 4x faster cannot move it. The masked arm is
    // `a_masked_multi_lane_cohort_never_prefills_dense`.
    let policy = DenseFallbackPolicy::seeded(1, 6_000, 4, 6_500);
    for cohort in 2..=MAX_COHORT_LANES {
        assert_eq!(
            policy.arm(cohort, Some(8.0)),
            (SpecArm::Dense, ArmReason::MultiLane),
            "cohort {cohort}"
        );
    }
}

#[test]
fn dense_fallback_prices_the_cohort_not_a_lane() {
    // One lane: ~3.9 expected tokens in 23 ms (171 tok/s) beats one token
    // in 6.5 ms (154 tok/s). Two lanes: ~7.9 in 36 ms (218 tok/s) loses to
    // two tokens in 7.7 ms (260 tok/s). The values are illustrative, not a
    // receipt claim; the shape is the measured decision.
    let estimate = AcceptanceEstimate::observed(4, 2);
    let one = DenseFallbackPolicy::seeded(1, 23_000, 4, 6_500);
    let expected_one = DenseFallbackPolicy::expected_emitted_for(1, 4, estimate)
        .expect("a measured acceptance yields an expectation");
    assert!(expected_one > 3.5 && expected_one < 4.2);
    assert!(!one.prefer_dense(1, Some(expected_one)));

    let two = DenseFallbackPolicy::seeded(2, 36_000, 8, 7_700);
    let expected_two = DenseFallbackPolicy::expected_emitted_for(2, 4, estimate)
        .expect("a measured acceptance yields an expectation");
    assert!((expected_two - 2.0 * expected_one).abs() < 1e-5);
    assert!(two.prefer_dense(2, Some(expected_two)));
}

#[test]
fn density_expectation_needs_acceptance_and_a_live_lane() {
    assert_eq!(
        DenseFallbackPolicy::expected_emitted_for(1, 4, AcceptanceEstimate::default()),
        None
    );
    assert_eq!(
        DenseFallbackPolicy::expected_emitted_for(0, 4, AcceptanceEstimate::observed(4, 2)),
        None
    );
    let perfect =
        DenseFallbackPolicy::expected_emitted_for(2, 7, AcceptanceEstimate::observed(7, 7))
            .expect("a perfect acceptance is a measurement");
    assert!((perfect - 16.0).abs() < 1e-5, "two lanes of 1 + 7 drafts");
    assert_eq!(
        DenseFallbackPolicy::expected_emitted(&[], 4, AcceptanceEstimate::observed(4, 2)),
        None
    );
}

/// A captured batch wider than the live cohort is padding and must not be
/// priced: gb202's 4-row graph with two live lanes tripped a device-side
/// scatter-index assert, while the exact 2-row graph ran. A faster padded
/// median cannot buy the wider graph back.
#[test]
fn a_two_lane_wave_does_not_take_the_four_row_graph() {
    let catalog = packed_device_catalog(&[
        "packed-speculative1x8-drafts7-tokens8",
        "packed-speculative2x8-drafts7-tokens16",
        "packed-speculative4x8-drafts7-tokens32",
    ]);
    let policy = VerificationPolicy {
        max_verification_tokens: 0,
        ..VerificationPolicy::for_catalog(&catalog)
    };
    let lanes = lanes(2, 64, 512);
    let mut costs = RoundCosts::new();
    let now = std::time::Instant::now();
    for _ in 0..ROUND_COST_MIN_SAMPLES {
        costs.observe_at(
            now,
            "packed-speculative1x8-drafts7-tokens8",
            30_000,
            3,
            RoundKind::Steady,
        );
        costs.observe_at(
            now,
            "packed-speculative2x8-drafts7-tokens16",
            30_000,
            6,
            RoundKind::Steady,
        );
        costs.observe_at(
            now,
            "packed-speculative4x8-drafts7-tokens32",
            5_000,
            12,
            RoundKind::Steady,
        );
    }
    let (plan, _, _) = catalog
        .plan_with_costs_priced_at(&lanes, &policy, &costs, now)
        .expect("the two-lane share plans");
    assert_eq!(
        plan.named.graph.batch, 2,
        "a two-lane share keeps the exact two-row graph, got {}",
        plan.named.name
    );
}

/// `plan_cohort` refuses a shape narrower than the lanes at the wait bound.
/// The one-row graph cannot hold both forced lanes, so the boundary is a
/// typed refusal rather than a mask that pins one of them out again.
#[test]
fn a_wait_bound_lane_refuses_a_shape_too_narrow_to_hold_it() {
    let catalog = packed_device_catalog(&["packed-speculative1x8-drafts7-tokens8"]);
    let policy = VerificationPolicy {
        max_verification_tokens: 0,
        ..VerificationPolicy::for_catalog(&catalog)
    };
    let mut lanes = lanes(2, 64, 512);
    for lane in &mut lanes {
        lane.skipped = crate::mtp_cohort::MAX_COHORT_SKIP_ROUNDS;
    }
    let mut costs = RoundCosts::new();
    let now = std::time::Instant::now();
    for _ in 0..ROUND_COST_MIN_SAMPLES {
        costs.observe_at(
            now,
            "packed-speculative1x8-drafts7-tokens8",
            10_000,
            4,
            RoundKind::Steady,
        );
    }
    let error = catalog
        .plan_with_costs_priced_at(&lanes, &policy, &costs, now)
        .expect_err("a one-row graph cannot hold two forced lanes");
    assert!(
        error.downcast_ref::<PolicyRefusal>().is_some(),
        "the refusal is typed: {error:#}"
    );
}

/// The recorded agent-text block prices a full P32 packed four-lane round
/// above the dense four-lane step of the k5 receipt. The one-lane prose prior
/// prices only 7.97 tokens, below dense, which is the defect this block fixes.
#[test]
fn the_recorded_agent_text_acceptance_prices_the_p32_round_above_dense() {
    let expected = DenseFallbackPolicy::expected_emitted_for(
        4,
        7,
        AcceptanceEstimate::multi_lane_agent_text(),
    )
    .expect("the recorded block prices a four-lane round");
    assert!(
        (17.0..=18.5).contains(&expected),
        "expected {expected} emitted tokens"
    );
    // Dense four-lane: 4 tokens in 8.78 ms = 455.6 tok/s. The packed round
    // took 26.76 ms in the k5 receipt.
    let dense: f64 = 4.0 * 1e6 / 8_780.0;
    assert!((dense - 455.6).abs() < 0.1, "{dense}");
    assert!(crate::mtp_cohort::packed_cohort_wins(
        f64::from(expected),
        Some(26_760),
        Some(dense)
    ));
    let prior =
        DenseFallbackPolicy::expected_emitted_for(4, 7, AcceptanceEstimate::official_prior())
            .expect("the official prior prices a four-lane round");
    assert!(
        !crate::mtp_cohort::packed_cohort_wins(f64::from(prior), Some(26_760), Some(dense)),
        "the old {prior}-token price loses to dense"
    );
}

/// The recorded per-depth curve yields the receipt's full P32 round at
/// `alpha = 1`: 87/18 = 4.8333 emitted tokens per lane.
#[test]
fn the_multi_lane_prior_prices_a_full_p32_round_at_the_recorded_yield() {
    let profile = AcceptanceProfile::from_prior_at(&MULTI_LANE_AGENT_TEXT_PRIOR, 0);
    let expected = profile.expected_tokens(8, 1.0);
    assert!(
        (expected - 4.83).abs() <= 0.01,
        "the recorded yield is 87/18 = 4.8333, got {expected}"
    );
}

#[test]
fn arm_windows_preserve_distinct_u16_keys_above_255_lanes() {
    let mut policy = DenseFallbackPolicy {
        cohort_mask_limit: MAX_COHORT_LANES,
        ..DenseFallbackPolicy::default()
    };
    assert_eq!(MAX_COHORT_LANES, 512);
    policy.observe_spec(128, 512, 40_000, RoundKind::Steady);
    policy.observe_spec(256, 1024, 55_000, RoundKind::Steady);
    policy.observe_spec(384, 1536, 70_000, RoundKind::Steady);
    policy.observe_spec(512, 2048, 85_000, RoundKind::Steady);

    assert_eq!(
        policy.spec.get(128).map(|w| w.valid()[0].micros),
        Some(40_000)
    );
    assert_eq!(
        policy.spec.get(256).map(|w| w.valid()[0].micros),
        Some(55_000)
    );
    assert_eq!(
        policy.spec.get(384).map(|w| w.valid()[0].micros),
        Some(70_000)
    );
    assert_eq!(
        policy.spec.get(512).map(|w| w.valid()[0].micros),
        Some(85_000)
    );
    // Must not collide with lanes % 256 (0 or 128).
    assert!(policy.spec.get(0).is_none());
    assert!(policy.spec.get(1).is_none());
    policy.spec.clear_at(256);
    assert!(policy.spec.get(256).is_none());
    assert_eq!(
        policy.spec.get(512).map(|w| w.valid()[0].micros),
        Some(85_000)
    );
}
