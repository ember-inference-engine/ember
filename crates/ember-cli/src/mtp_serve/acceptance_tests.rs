//! Portions derived from NVIDIA hyperflare-inference (Apache-2.0), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES and Flare contributors; modified.
//!
//! The acceptance-profile tests.
//!
//! Split out of `mtp_serve`'s `tests` module because that file sits at its
//! 8,925-line size ceiling (the file-size allowlist). The move changes no
//! assertion.

use super::*;

#[test]
fn prefix_estimate_ages_information_without_changing_the_mean() {
    // Ported from `speculation.rs:162-174`.
    let mut estimate = PrefixEstimate::new(0.5, 0);
    for _ in 0..256 {
        estimate.observe(0.0, 0);
    }
    let mean = estimate.mean();
    let upper = estimate.upper(0);
    assert!(upper < 0.2);
    assert_eq!(estimate.mean(), mean);
    assert!(estimate.upper(128) > upper);
    assert_eq!(estimate.upper(u32::MAX), 1.0);
    estimate.observe(1.0, 4096);
    assert!(estimate.mean() > 0.99);
}

#[test]
fn shallow_rounds_do_not_refresh_unobserved_suffixes() {
    // Ported from `speculation.rs:176-190`.
    let mut profile = AcceptanceProfile::default();
    for _ in 0..256 {
        profile.observe_round(7, 0, true, 0, None);
    }
    let before = profile.optimistic_curve(0);
    for generated in 1..=1024 {
        profile.observe_round(1, 1, true, generated, None);
    }
    let means = profile.curve();
    let upper = profile.optimistic_curve(1024);
    assert!(means[0] > 0.99);
    assert!(means[1] < 0.01);
    assert!(upper[1] > before[1] + 0.5);
    assert!(upper.windows(2).all(|pair| pair[0] >= pair[1]));
}

#[test]
fn confidence_feedback_replaces_the_binary_sample_and_respects_censoring() {
    // Ported from `speculation.rs:192-204`.
    let mut profile = AcceptanceProfile::default();
    let survival = [
        0.8f32, 0.4, 0.2, 0.1, 0.05, 0.025, 0.01, -1., -1., -1., -1., -1., -1., -1., -1.,
    ];
    profile.observe_round(7, 0, true, 0, Some(&survival));
    for (depth, value) in survival.iter().take(7).enumerate() {
        let expected = (2.0 * 0.5f64.powi(depth as i32 + 1) + f64::from(*value)) / 3.0;
        assert!((profile.curve()[depth] - expected).abs() < 1e-12);
    }
    let before = profile.curve();
    profile.observe_round(7, 1, false, 0, Some(&survival));
    assert_eq!(profile.curve()[1..], before[1..]);
}

#[test]
fn acceptance_profiles_follow_package_capacity() {
    // Ported from `speculation.rs:217-227`.
    for capacity in [1usize, 8, 13, 16, 32, 257] {
        let mut profile = AcceptanceProfile::new(capacity);
        assert_eq!(profile.curve().len(), capacity.saturating_sub(1));
        profile.observe_round(capacity - 1, capacity - 1, true, 0, None);
        assert_eq!(profile.rounds(), u64::from(capacity > 1));
        assert!(profile.curve().get(capacity - 1).is_none());
    }
}
