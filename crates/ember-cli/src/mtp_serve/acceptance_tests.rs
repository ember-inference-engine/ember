//! The acceptance-profile behavior.
//!
//! These are property and scenario tests over the production estimator, not
//! translations of another implementation's unit tests. They pin the recorded
//! snapshot contract, the cold prior, recency, censoring, confidence fusion and
//! the finite bounds a replay relies on.

use super::depth_history::PrefixEstimate;
use super::*;

/// The cold curve is the half-per-depth prior: `0.5^(depth+1)`, generated in
/// `f32` because that is the recorded field's width and underflow behavior.
fn cold_mean(depth: usize) -> f64 {
    f64::from(0.5_f32.powi(depth as i32 + 1))
}

/// The mean after one observation at the seed's own generated count: the seed
/// has weight two and the observation adds one.
fn seeded_mean(prior: f64, observed: f64) -> f64 {
    prior + (observed - prior) / 3.0
}

#[test]
fn the_cold_prior_is_half_per_depth_and_capacity_bounded() {
    for capacity in [1usize, 8, 13, 16, 32, 257] {
        let profile = AcceptanceProfile::new(capacity);
        let curve = profile.curve();
        assert_eq!(curve.len(), capacity.saturating_sub(1));
        assert!(curve.iter().all(|value| value.is_finite()));
        assert!(curve.windows(2).all(|pair| pair[0] >= pair[1]));
        for (depth, &value) in curve.iter().enumerate() {
            assert_eq!(profile.mean_at(depth), cold_mean(depth), "depth {depth}");
            assert_eq!(value, cold_mean(depth), "curve depth {depth}");
        }
        assert_eq!(profile.mean_at(capacity), 0.0);
        assert_eq!(profile.rounds(), 0);
        if capacity == 257 {
            // The old recorded producer generated the prior in f32; past its
            // subnormal range the tail is exactly zero, not a wider f64 chain.
            assert_eq!(profile.mean_at(200), 0.0);
        }

        // Width one is the pending target token; every wider verification can
        // only add a non-negative survival-weighted draft.
        assert_eq!(profile.expected_tokens(0, 1.0), 0.0);
        assert_eq!(profile.expected_tokens(1, 1.0), 1.0);
        let mut previous = 1.0;
        for width in 2..=capacity {
            let expected = profile.expected_tokens(width, 1.0);
            assert!(expected.is_finite(), "capacity {capacity} width {width}");
            assert!(expected >= previous, "capacity {capacity} width {width}");
            previous = expected;
        }
        // A sub-unit alpha inflates every draft contribution, so it cannot
        // price a width below the linear reading.
        for width in 1..=capacity {
            assert!(
                profile.expected_tokens(width, 0.6) >= profile.expected_tokens(width, 1.0),
                "capacity {capacity} width {width}"
            );
        }
    }
}

#[test]
fn a_round_censors_the_prefix_it_did_not_verify() {
    let prior = cold_mean(0);

    // A rejected round ran all five offered drafts: it observes two accepted
    // positions and three rejections, but not the two depths it never offered.
    let mut rejected = AcceptanceProfile::new(8);
    rejected.observe_round(5, 2, true, 0, None);
    assert_eq!(rejected.rounds(), 1);
    let expected = [
        seeded_mean(prior, 1.0),
        seeded_mean(cold_mean(1), 1.0),
        seeded_mean(cold_mean(2), 0.0),
        seeded_mean(cold_mean(3), 0.0),
        seeded_mean(cold_mean(4), 0.0),
    ];
    for (depth, &want) in expected.iter().enumerate() {
        assert_eq!(rejected.mean_at(depth), want, "depth {depth}");
    }
    assert_eq!(rejected.mean_at(5), cold_mean(5));
    assert_eq!(rejected.mean_at(6), cold_mean(6));

    // A clean round stopped at its accepted prefix, so the suffix is censored:
    // it keeps the prior instead of being counted as a rejection.
    let mut clipped = AcceptanceProfile::new(8);
    clipped.observe_round(5, 2, false, 0, None);
    assert_eq!(clipped.mean_at(0), seeded_mean(prior, 1.0));
    assert_eq!(clipped.mean_at(1), seeded_mean(cold_mean(1), 1.0));
    for depth in 2..7 {
        assert_eq!(clipped.mean_at(depth), cold_mean(depth), "depth {depth}");
    }

    // An empty offer is not evidence about the draft policy.
    let before = clipped.curve();
    clipped.observe_round(0, 0, true, 128, None);
    assert_eq!(clipped.rounds(), 1);
    assert_eq!(clipped.curve(), before);
}

#[test]
fn a_validated_survival_row_replaces_the_binary_value() {
    let mut profile = AcceptanceProfile::new(8);
    let row = [0.8f32, 0.4, 0.2, 0.1, 0.05, 0.025, 0.01];
    profile.observe_round(7, 0, true, 0, Some(&row));
    for (depth, &observed) in row.iter().enumerate() {
        let expected = seeded_mean(cold_mean(depth), f64::from(observed));
        assert_eq!(profile.mean_at(depth), expected, "depth {depth}");
    }
    assert_eq!(profile.rounds(), 1);

    // Invalid entries fall back to the binary indicator rather than poisoning
    // the estimate; a short row leaves the depths it does not cover censored.
    let invalid = [f32::NAN, -1.0, 1.5];
    let mut fallback = AcceptanceProfile::new(8);
    fallback.observe_round(3, 1, true, 0, Some(&invalid));
    assert_eq!(fallback.mean_at(0), seeded_mean(cold_mean(0), 1.0));
    assert_eq!(fallback.mean_at(1), seeded_mean(cold_mean(1), 0.0));
    assert_eq!(fallback.mean_at(2), seeded_mean(cold_mean(2), 0.0));
    assert_eq!(fallback.mean_at(3), cold_mean(3));

    // A row shorter than the verified extent leaves its uncovered depths with
    // the binary rejection.
    let short = [0.5f32];
    let mut mixed = AcceptanceProfile::new(8);
    mixed.observe_round(3, 0, true, 0, Some(&short));
    assert_eq!(mixed.mean_at(0), seeded_mean(cold_mean(0), 0.5));
    assert_eq!(mixed.mean_at(1), seeded_mean(cold_mean(1), 0.0));
    assert_eq!(mixed.mean_at(2), seeded_mean(cold_mean(2), 0.0));
}

#[test]
fn confidence_frames_fold_marginals_into_the_first_depths() {
    let mut profile = AcceptanceProfile::new(8);
    let confidence = [0.9f32, 0.8, 0.7, 0.6, 0.5];
    profile.observe_confidence(&confidence, 5, 0);
    // `planned - 1` depths are observed, each at its cumulative product.
    let mut cumulative = 1.0f32;
    for (depth, &marginal) in confidence.iter().take(4).enumerate() {
        cumulative *= marginal;
        let expected = seeded_mean(cold_mean(depth), f64::from(cumulative));
        assert_eq!(profile.mean_at(depth), expected, "depth {depth}");
    }
    assert_eq!(profile.mean_at(4), cold_mean(4));
    assert_eq!(profile.rounds(), 1);

    // A width-one frame observes no depth but is still a committed round.
    let before = profile.curve();
    profile.observe_confidence(&confidence, 1, 128);
    assert_eq!(profile.rounds(), 2);
    assert_eq!(profile.curve(), before);
}

#[test]
fn the_population_prior_moves_one_sixty_fourth_toward_each_product() {
    let mut population = [0.5f32, 0.25, 0.125, 0.0625];
    let confidence = [0.9f32, 0.8, 0.7, 0.6];
    AcceptanceProfile::observe_population(&mut population, &confidence, 5);
    let mut cumulative = 1.0f32;
    for (depth, (slot, &marginal)) in population.iter_mut().zip(&confidence).enumerate() {
        cumulative *= marginal;
        let expected = 0.5f32.powi(depth as i32 + 1);
        let expected = expected + (cumulative - expected) / 64.0;
        assert_eq!(*slot, expected, "depth {depth}");
    }
}

#[test]
fn one_estimate_grows_to_the_cap_then_discounts_with_age() {
    let mut estimate = PrefixEstimate::new(0.5, 0);
    estimate.observe(1.0, 0);
    assert_eq!(estimate.mean(), 2.0 / 3.0);
    // Repeated observations at the same token count grow the weight by one,
    // capped at 128. At the cap, a new observation moves the mean by 1/128.
    for _ in 0..400 {
        estimate.observe(1.0, 0);
    }
    assert!(estimate.mean() > 0.999);
    let capped = estimate.mean();
    estimate.observe(0.0, 0);
    assert_eq!(estimate.mean(), capped + (0.0 - capped) / 128.0);

    // One half-life of generated tokens halves the weight, so the same
    // observation moves a two-observation seed by half as much.
    let mut fresh = PrefixEstimate::new(0.5, 0);
    fresh.observe(1.0, 0);
    assert_eq!(fresh.mean(), 2.0 / 3.0);
    let mut aged = PrefixEstimate::new(0.5, 0);
    aged.observe(1.0, 128);
    assert_eq!(aged.mean(), 0.75);
}

#[test]
fn the_recorded_snapshot_restores_exact_bits() {
    let mut profile = AcceptanceProfile::from_prior_at(&[0.83, 0.61, 0.4], 17);
    profile.observe_round(3, 2, true, 17, None);
    profile.observe_confidence(&[0.9f32, 0.8, 0.7], 4, 129);
    let snapshot = profile.snapshot();
    let encoded = serde_json::to_string(&snapshot).expect("snapshot serializes");
    // The recorded ledger contract: raw bits travel, never decimal values.
    let value: serde_json::Value = serde_json::from_str(&encoded).expect("snapshot parses");
    assert_eq!(value["rounds"], 2);
    let prefixes = value["prefixes"].as_array().expect("prefix array");
    assert_eq!(prefixes.len(), 3);
    for prefix in prefixes {
        assert!(prefix["mean_bits"].is_u64());
        assert!(prefix["weight_bits"].is_u64());
        assert!(prefix["observed_at"].is_u64());
    }
    let recorded: AcceptanceProfileSnapshot =
        serde_json::from_str(&encoded).expect("recorded snapshot restores");
    let restored = AcceptanceProfile::from_snapshot(&recorded);
    assert_eq!(restored.rounds(), profile.rounds());
    assert_eq!(
        restored.curve_iter().map(f64::to_bits).collect::<Vec<_>>(),
        profile.curve_iter().map(f64::to_bits).collect::<Vec<_>>()
    );
    for depth in 0..3 {
        assert_eq!(
            restored.mean_at(depth).to_bits(),
            profile.mean_at(depth).to_bits(),
            "depth {depth}"
        );
    }

    // A literal in the recorded ledger's schema restores without going through
    // any earlier runtime type: means and weights are the recorded bits.
    let recorded = format!(
        r#"{{"prefixes":[{{"mean_bits":{},"weight_bits":{},"observed_at":0}}],"rounds":3}}"#,
        0.5f64.to_bits(),
        2.0f64.to_bits()
    );
    let recorded: AcceptanceProfileSnapshot =
        serde_json::from_str(&recorded).expect("a recorded ledger row restores");
    let restored = AcceptanceProfile::from_snapshot(&recorded);
    assert_eq!(restored.curve(), vec![0.5]);
    assert_eq!(restored.rounds(), 3);

    // The restore is an owned copy: a later observation on either profile does
    // not move the other's recorded evidence.
    let mut restored = restored;
    restored.observe_round(1, 1, true, 17, None);
    assert_ne!(restored.curve(), profile.curve());
}

#[test]
fn randomized_histories_keep_the_curve_and_snapshot_contract() {
    // A deterministic, independent generator: it drives only the public
    // observation API and asserts the properties the selector reads. It never
    // compares against another implementation, so it cannot self-confirm a
    // copy.
    let mut state = 0x5eed_c0de_1234_5678u64;
    let mut next = |bound: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % bound.max(1)
    };
    let mut generated = 0u32;
    let mut population = [0.5f32; 7];
    for step in 0..512 {
        let capacity = 1 + next(8) as usize;
        let mut profile = AcceptanceProfile::new(capacity);
        for _ in 0..64 {
            match next(4) {
                0 => {
                    let offered = next(10) as usize;
                    let accepted = next((offered + 1) as u64) as usize;
                    let rejected = next(2) == 0;
                    let row = if next(2) == 0 {
                        let len = offered.max(1);
                        let mut row = Vec::with_capacity(len);
                        for _ in 0..len {
                            row.push(match next(8) {
                                0 => f32::NAN,
                                1 => -1.0,
                                _ => next(65) as f32 / 64.0,
                            });
                        }
                        Some(row)
                    } else {
                        None
                    };
                    profile.observe_round(offered, accepted, rejected, generated, row.as_deref());
                }
                1 => {
                    let planned = next(10) as usize;
                    let row = (0..7).map(|_| next(65) as f32 / 64.0).collect::<Vec<_>>();
                    profile.observe_confidence(&row, planned, generated);
                    AcceptanceProfile::observe_population(&mut population, &row, planned);
                }
                _ => {
                    profile.observe_round(
                        next(10) as usize,
                        next(10) as usize,
                        next(2) == 0,
                        generated,
                        None,
                    );
                }
            }
            generated = generated.saturating_add(next(31) as u32);
            let curve = profile.curve();
            assert_eq!(curve.len(), capacity.saturating_sub(1));
            assert!(curve
                .iter()
                .all(|value| value.is_finite() && (0.0..=1.0).contains(value)));
            assert!(curve.windows(2).all(|pair| pair[0] >= pair[1]));
            assert!(profile.expected_tokens(capacity, 0.7).is_finite());
            let mut previous = 1.0;
            for width in 1..=capacity {
                let expected = profile.expected_tokens(width, 0.7);
                assert!(expected >= previous, "step {step} width {width}");
                previous = expected;
            }
            for depth in 0..capacity.saturating_sub(1) {
                let mean = profile.mean_at(depth);
                assert!(mean.is_finite() && (0.0..=1.0).contains(&mean));
            }
            if step % 37 == 0 {
                let snapshot = profile.snapshot();
                let json = serde_json::to_string(&snapshot).expect("snapshot serializes");
                let restored = AcceptanceProfile::from_snapshot(
                    &serde_json::from_str(&json).expect("snapshot restores"),
                );
                assert_eq!(restored.rounds(), profile.rounds());
                assert_eq!(
                    restored.curve_iter().map(f64::to_bits).collect::<Vec<_>>(),
                    profile.curve_iter().map(f64::to_bits).collect::<Vec<_>>()
                );
            }
        }
    }
    assert!(population
        .iter()
        .all(|value| value.is_finite() && (0.0..=1.0).contains(value)));
}
