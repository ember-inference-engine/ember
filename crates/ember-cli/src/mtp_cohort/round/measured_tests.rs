//! Unit tests for the receipt-priced wide profile planner.
//!
//! Every timing and forecast here is a fixture input. No test claims a device
//! receipt: selection, lane coverage, constraints and the dense fallback are
//! pure functions of `WaveInput` and the profile.

use super::*;
use crate::mtp_cohort::round::{GroupKind, WaveInput, WaveLane, WaveShape};
use crate::mtp_cohort::MAX_COHORT_SKIP_ROUNDS;

fn curve(probability: f64, depth: usize) -> Vec<f64> {
    (0..depth)
        .map(|position| probability.powi(position as i32 + 1))
        .collect()
}

fn repeated_curves(probability: f64, depth: usize, lanes: usize) -> Vec<Vec<f64>> {
    (0..lanes).map(|_| curve(probability, depth)).collect()
}

/// `1 + sum(p^k, k=1..depth-1)`.
fn expected(probability: f64, depth: usize) -> f64 {
    1.0 + (1..depth)
        .map(|position| probability.powi(position as i32))
        .sum::<f64>()
}

fn wave_lane<'a>(curve: &'a [f64], ceiling: usize) -> WaveLane<'a> {
    WaveLane {
        ceiling,
        forecast: curve,
        survival: curve,
        skipped: 0,
        width_one: false,
        speculable: true,
    }
}

fn lanes<'a>(curves: &'a [Vec<f64>], ceiling: usize) -> Vec<WaveLane<'a>> {
    curves
        .iter()
        .map(|curve| wave_lane(curve.as_slice(), ceiling))
        .collect()
}

fn shape(batch: usize, width: usize, packed: usize, device_prefix: bool) -> WaveShape {
    WaveShape {
        batch,
        width,
        packed,
        device_prefix,
        measured_us: None,
    }
}

fn no_dense(lanes: usize) -> Vec<Option<u64>> {
    vec![None; lanes + 1]
}

fn input<'a, 'curve>(
    lanes: &'a [WaveLane<'curve>],
    shapes: &'a [WaveShape],
    dense_us: &'a [Option<u64>],
) -> WaveInput<'a, 'curve> {
    WaveInput {
        lanes,
        shapes,
        dense_us,
        allow_dense_complement: true,
        alpha: 1.0,
        output_token_value: 64.0,
        decode_age_price: 0.1,
        force_after: MAX_COHORT_SKIP_ROUNDS,
    }
}

fn profile_json(widths: serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "version": PROFILE_VERSION,
        "package_key": "pkg",
        "card_key": "card SM90",
        "dense_policy": "padded",
        "widths": widths,
    })
}

fn round_price(samples: u64, wall_us: u64) -> serde_json::Value {
    serde_json::json!({ "samples": samples, "wall_us": wall_us })
}

fn group_price(graph: &str, lanes: usize) -> serde_json::Value {
    serde_json::json!({ "graph": graph, "lanes": lanes })
}

fn template_price(samples: u64, wall_us: u64, groups: serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "samples": samples,
        "wall_us": wall_us,
        "groups": groups,
    })
}

fn width_price(
    lanes: usize,
    dense: serde_json::Value,
    partitions: serde_json::Value,
) -> serde_json::Value {
    serde_json::json!({
        "lanes": lanes,
        "dense": dense,
        "partitions": partitions,
    })
}

fn repeated_group(graph: &str, lanes: usize, count: usize) -> serde_json::Value {
    serde_json::Value::Array(
        (0..count)
            .map(|_| group_price(graph, lanes))
            .collect::<Vec<_>>(),
    )
}

fn profile(value: serde_json::Value) -> WideProfile {
    serde_json::from_value(value).expect("v1 profile schema")
}

#[test]
fn a_v1_profile_binds_exact_graph_names_and_boot_identities() {
    let value = profile_json(serde_json::json!([width_price(
        8,
        round_price(4, 4_000),
        serde_json::json!([template_price(
            4,
            3_000,
            serde_json::json!([group_price("packed8x8", 8)]),
        )]),
    )]));
    let raw = profile(value);
    assert_eq!(raw.version, 1);
    assert_eq!(raw.package_key, "pkg");
    assert_eq!(raw.card_key, "card SM90");
    assert_eq!(raw.dense_policy, "padded");
    assert_eq!(raw.widths.len(), 1);
    assert_eq!(raw.widths[0].lanes, 8);
    assert_eq!(raw.widths[0].dense.samples, 4);
    assert_eq!(raw.widths[0].dense.wall_us, 4_000);
    raw.check_identity("pkg", "card SM90", "padded")
        .expect("the measured boot matches");
    for (package, card, policy, field) in [
        ("other", "card SM90", "padded", "package_key"),
        ("pkg", "other", "padded", "card_key"),
        ("pkg", "card SM90", "other", "dense_policy"),
    ] {
        let error = raw
            .check_identity(package, card, policy)
            .expect_err("a foreign identity must refuse");
        assert!(error.to_string().contains(field), "{error}");
    }

    let names = vec!["packed8x8".to_string()];
    let bound = raw
        .resolve_checked("pkg", "card SM90", "padded", &names)
        .expect("the exact graph binds");
    let partitions = bound.partitions(8).expect("8-lane table");
    assert_eq!(partitions.len(), 1);
    assert_eq!(partitions[0].us, 750.0);
    assert_eq!(partitions[0].groups.len(), 1);
    assert_eq!(partitions[0].groups[0].graph, Some(0));
    assert_eq!(partitions[0].groups[0].lanes, 8);
}

#[test]
fn a_v1_profile_refuses_cold_partial_duplicate_and_unknown_prices() {
    let names = ["packed8x8".to_string()];
    let valid_template = serde_json::json!([template_price(
        3,
        2_000,
        serde_json::json!([group_price("packed8x8", 8)]),
    )]);
    let partial = profile_json(serde_json::json!([width_price(
        8,
        round_price(3, 3_000),
        serde_json::json!([template_price(
            3,
            2_000,
            serde_json::json!([group_price("packed8x8", 4)]),
        )]),
    )]));
    assert!(
        profile(partial).resolve(&names).is_err(),
        "partial template"
    );

    let cold = profile_json(serde_json::json!([width_price(
        8,
        round_price(3, 3_000),
        serde_json::json!([template_price(
            2,
            2_000,
            serde_json::json!([group_price("packed8x8", 8)]),
        )]),
    )]));
    assert!(profile(cold).resolve(&names).is_err(), "cold sample");

    let unknown = profile_json(serde_json::json!([width_price(
        8,
        round_price(3, 3_000),
        valid_template,
    )]));
    assert!(profile(unknown).resolve(&[]).is_err(), "unknown graph");

    let duplicate_width = profile_json(serde_json::json!([
        width_price(8, round_price(3, 3_000), serde_json::json!([])),
        width_price(8, round_price(3, 4_000), serde_json::json!([])),
    ]));
    assert!(
        profile(duplicate_width).resolve(&names).is_err(),
        "duplicate width"
    );

    let mut future = profile_json(serde_json::json!([width_price(
        8,
        round_price(3, 3_000),
        serde_json::json!([])
    )]));
    future["version"] = serde_json::json!(2);
    assert!(profile(future).resolve(&names).is_err(), "future version");
}

#[test]
fn packed_and_dense_flip_at_the_same_wall_on_forecast() {
    let shapes = [shape(8, 8, 64, false)];
    let names = vec!["packed8x8".to_string()];
    let value = profile_json(serde_json::json!([width_price(
        8,
        round_price(3, 3_000),
        serde_json::json!([template_price(
            3,
            3_000,
            serde_json::json!([group_price("packed8x8", 8)]),
        )]),
    )]));
    let bound = profile(value).resolve(&names).expect("catalogue binds");
    let high = repeated_curves(0.9, 8, 8);
    let zero = repeated_curves(0.0, 8, 8);
    let dense = no_dense(8);

    let high_wave = lanes(&high, 8);
    let high_plan = plan_profiled_round(&input(&high_wave, &shapes, &dense), 8, &bound);
    assert!(!high_plan.dense, "the high forecast earns the packed step");
    assert_eq!(high_plan.groups.len(), 1);
    assert_eq!(high_plan.groups[0].kind, GroupKind::Packed);
    assert_eq!(high_plan.groups[0].mask, (1u64 << 8) - 1);
    assert!(
        (high_plan.expected_tokens - 8.0 * expected(0.9, 8)).abs() < 1e-9,
        "the score is the whole template's filled forecast"
    );
    assert_eq!(high_plan.serial_us, Some(1_000));
    assert!(high_plan.rate > 0.0);

    let zero_wave = lanes(&zero, 8);
    let zero_plan = plan_profiled_round(&input(&zero_wave, &shapes, &dense), 8, &bound);
    assert!(
        zero_plan.dense,
        "one token per lane at the identical wall ties dense"
    );
    assert_eq!(zero_plan.groups.len(), 1);
    assert_eq!(zero_plan.groups[0].kind, GroupKind::Dense);
    assert_eq!(zero_plan.groups[0].lengths, vec![1usize; 8]);
}

#[test]
fn a_slower_template_wall_can_win_on_its_tokens() {
    let shapes = [shape(8, 8, 64, false)];
    let names = vec!["packed8x8".to_string()];
    let value = profile_json(serde_json::json!([width_price(
        8,
        round_price(3, 3_000),
        serde_json::json!([template_price(
            3,
            6_000,
            serde_json::json!([group_price("packed8x8", 8)]),
        )]),
    )]));
    let bound = profile(value).resolve(&names).expect("catalogue binds");
    let high = repeated_curves(0.9, 8, 8);
    let zero = repeated_curves(0.0, 8, 8);
    let dense = no_dense(8);

    let high_wave = lanes(&high, 8);
    let high_plan = plan_profiled_round(&input(&high_wave, &shapes, &dense), 8, &bound);
    assert!(
        !high_plan.dense,
        "twice the dense wall still wins when the packed round emits far more tokens"
    );
    assert_eq!(high_plan.groups[0].kind, GroupKind::Packed);
    assert_eq!(high_plan.serial_us, Some(2_000));
    assert!(high_plan.rate > 0.0);

    let zero_wave = lanes(&zero, 8);
    let zero_plan = plan_profiled_round(&input(&zero_wave, &shapes, &dense), 8, &bound);
    assert!(
        zero_plan.dense,
        "a slower wall with only one token per lane loses to dense"
    );
}

#[test]
fn serial_split_prices_each_occupancy_and_demotes_only_the_low_acceptance_lanes() {
    for width in [8, 16] {
        let mut row = width_price(width, round_price(5, 5_000), serde_json::json!([]));
        // Different sample counts. Summing walls then dividing by total
        // samples would price a different operation than two serial launches.
        row["splits"] = serde_json::json!([{
            "graph": "pack4", "lanes": 4, "repeats": width / 8,
            "packed": round_price(8, 14_400), "dense": round_price(3, 1_800)
        }]);
        let profile = profile(profile_json(serde_json::json!([row])))
            .resolve(&["pack4".into()])
            .unwrap();
        let shapes = [shape(4, 8, 32, true)];
        let mut curves = repeated_curves(0.0, 7, width);
        // Interleaved positions exclude the shortcut of taking the first four.
        for pos in (1..width).step_by(2) {
            curves[pos] = curve(1.0, 7);
        }
        let wave = lanes(&curves, 8);
        let win = plan_profiled_round(&input(&wave, &shapes, &[]), width, &profile);
        assert_eq!(win.serial_us, Some(600 + 1800 * (width / 8) as u64));
        assert_eq!(win.groups[1].mask, 0xaa);
        assert_eq!(win.groups[0].kind, GroupKind::Dense);
        let target_only = (1u64 << width) / 3;
        assert_eq!(win.groups[0].mask, target_only);
        if width == 16 {
            assert_eq!(win.groups[2].mask, 0xaa00);
        }
        let cold = repeated_curves(0.0, 7, width);
        let wave = lanes(&cold, 8);
        assert!(plan_profiled_round(&input(&wave, &shapes, &[]), width, &profile).dense);
    }
}

#[test]
fn a_partial_template_is_rejected_and_its_complete_residual_loses() {
    let names = vec!["packed4x8".to_string()];
    let partial = profile_json(serde_json::json!([width_price(
        8,
        round_price(3, 3_000),
        serde_json::json!([template_price(
            3,
            3_000,
            serde_json::json!([group_price("packed4x8", 4)]),
        )]),
    )]));
    let raw = profile(partial);
    let error = raw
        .resolve(&names)
        .expect_err("a partial group is not a round");
    assert!(error.to_string().contains("covers 4 lanes"), "{error}");

    // The packed half alone looks fast, but the complete round also carries a
    // four-lane dense residual: 17.756 tokens over a 2_500 us mean is below the
    // dense step's 8 tokens over 1_000 us. Ignoring the residual would have
    // called the packed launch a winner.
    let complete = profile_json(serde_json::json!([width_price(
        8,
        round_price(3, 3_000),
        serde_json::json!([template_price(
            3,
            7_500,
            serde_json::json!([group_price("packed4x8", 4), group_price("dense", 4),]),
        )]),
    )]));
    let bound = profile(complete).resolve(&names).expect("catalogue binds");
    let shapes = [shape(4, 8, 16, false)];
    let curves = repeated_curves(0.9, 8, 8);
    let wave = lanes(&curves, 8);
    let dense = no_dense(8);
    let plan = plan_profiled_round(&input(&wave, &shapes, &dense), 8, &bound);
    assert!(plan.dense, "the complete template's rate is below dense");
    assert_eq!(plan.groups.len(), 1);
    assert_eq!(plan.groups[0].kind, GroupKind::Dense);
    assert_eq!(plan.groups[0].mask, (1u64 << 8) - 1);
}

#[test]
fn a_measured_template_covers_eight_sixteen_and_thirty_two_lanes() {
    let shapes = [shape(8, 8, 64, true), shape(8, 1, 8, true)];
    let names = vec!["packed8x8".to_string(), "widthone8".to_string()];
    let curves = repeated_curves(0.9, 8, 32);
    for width in [8usize, 16, 32] {
        let groups = repeated_group("packed8x8", 8, width / 8);
        let value = profile_json(serde_json::json!([width_price(
            width,
            round_price(3, 30_000),
            serde_json::json!([template_price(3, 3_000, groups)]),
        )]));
        let bound = profile(value).resolve(&names).expect("catalogue binds");
        let wave = lanes(&curves[..width], 8);
        let dense = no_dense(width);
        let plan = plan_profiled_round(&input(&wave, &shapes, &dense), width, &bound);
        assert!(!plan.dense, "{width} lanes: the measured template wins");
        assert_eq!(plan.groups.len(), width / 8);
        assert_eq!(plan.serial_us, Some(1_000));
        assert!(plan.rate > 0.0);
        let mut coverage = 0u64;
        for group in &plan.groups {
            assert_eq!(group.kind, GroupKind::Packed);
            assert_eq!(group.shape, Some(0));
            assert_eq!(group.mask.count_ones() as usize, 8);
            coverage |= group.mask;
            assert_eq!(
                group.lengths.iter().filter(|&&length| length > 0).count(),
                8
            );
            assert!(group
                .lengths
                .iter()
                .all(|&length| length == 0 || length == 8));
        }
        assert_eq!(coverage, (1u64 << width) - 1, "{width} lanes covered once");
        let all_lane_tokens = width as f64 * expected(0.9, 8);
        assert!((plan.expected_tokens - all_lane_tokens).abs() < 1e-9);
    }
}

#[test]
fn profiled_materialization_honors_pinned_forced_and_no_sidecar_lanes() {
    let shapes = [shape(4, 4, 16, false), shape(8, 1, 8, true)];
    let names = vec!["packed4x4".to_string(), "widthone8".to_string()];
    let value = profile_json(serde_json::json!([width_price(
        8,
        round_price(3, 12_000),
        serde_json::json!([template_price(
            3,
            6_000,
            serde_json::json!([
                group_price("dense", 2),
                group_price("packed4x4", 4),
                group_price("widthone8", 2),
            ]),
        )]),
    )]));
    let bound = profile(value).resolve(&names).expect("catalogue binds");
    let curves = repeated_curves(0.8, 8, 8);
    let mut wave = lanes(&curves, 8);
    wave[0].speculable = false;
    wave[1].speculable = false;
    wave[2].width_one = true;
    wave[4].width_one = true;
    wave[3].skipped = MAX_COHORT_SKIP_ROUNDS;
    let dense = no_dense(8);
    let plan = plan_profiled_round(&input(&wave, &shapes, &dense), 8, &bound);
    assert!(!plan.dense);
    assert_eq!(plan.groups.len(), 3);

    let dense_group = &plan.groups[0];
    assert_eq!(dense_group.kind, GroupKind::Dense);
    assert_eq!(dense_group.mask, 0b0000_0011);
    assert_eq!(dense_group.lengths[0], 1);
    assert_eq!(dense_group.lengths[1], 1);
    assert_eq!(dense_group.lengths[2], 0);

    let packed = &plan.groups[1];
    assert_eq!(packed.kind, GroupKind::Packed);
    assert_eq!(packed.shape, Some(0));
    assert_eq!(packed.mask.count_ones() as usize, 4);
    assert_ne!(packed.mask & (1u64 << 3), 0, "forced lane is packed");
    assert_eq!(packed.mask & (1u64 << 2), 0, "pinned lane is not packed");
    assert_eq!(packed.mask & (1u64 << 4), 0, "pinned lane is not packed");
    assert_eq!(packed.mask & 0b11, 0, "no-sidecar lanes are not packed");

    let width_one = &plan.groups[2];
    assert_eq!(width_one.kind, GroupKind::WidthOne);
    assert_eq!(width_one.shape, Some(1));
    assert_eq!(width_one.mask, (1u64 << 2) | (1u64 << 4));
    assert_eq!(width_one.lengths[2], 1);
    assert_eq!(width_one.lengths[4], 1);

    let mut coverage = 0u64;
    for group in &plan.groups {
        coverage |= group.mask;
        for (position, &length) in group.lengths.iter().enumerate() {
            if group.mask & (1u64 << position) != 0 {
                assert!(length >= 1, "every masked lane contributes");
            } else {
                assert_eq!(length, 0);
            }
        }
    }
    assert_eq!(coverage, (1u64 << 8) - 1);
}

#[test]
fn a_profiled_dense_complement_never_demotes_a_forced_lane() {
    let shapes = [shape(4, 4, 16, false)];
    let names = vec!["packed4x4".to_string()];
    let value = profile_json(serde_json::json!([width_price(
        8,
        round_price(3, 12_000),
        serde_json::json!([template_price(
            3,
            6_000,
            serde_json::json!([group_price("dense", 4), group_price("packed4x4", 4),]),
        )]),
    )]));
    let bound = profile(value).resolve(&names).expect("catalogue binds");
    let curves = repeated_curves(0.8, 8, 8);
    let mut wave = lanes(&curves, 8);
    wave[0].skipped = MAX_COHORT_SKIP_ROUNDS;
    wave[1].skipped = MAX_COHORT_SKIP_ROUNDS;
    let dense = no_dense(8);
    let plan = plan_profiled_round(&input(&wave, &shapes, &dense), 8, &bound);
    assert!(!plan.dense);
    assert_eq!(plan.groups.len(), 2);
    assert_eq!(plan.groups[0].kind, GroupKind::Dense);
    assert_eq!(
        plan.groups[0].mask & 0b11,
        0,
        "forced lanes are not demoted"
    );
    assert_eq!(plan.groups[0].mask.count_ones() as usize, 4);
    assert_eq!(plan.groups[1].kind, GroupKind::Packed);
    assert_eq!(plan.groups[1].mask & 0b11, 0b11, "forced lanes are packed");
    assert_eq!(plan.groups[1].mask.count_ones() as usize, 4);
    assert_eq!(plan.groups[0].mask | plan.groups[1].mask, (1u64 << 8) - 1);
    assert_eq!(plan.groups[0].mask & plan.groups[1].mask, 0);
}

#[test]
fn a_missing_width_a_cold_sample_and_an_unlaunchable_graph_keep_dense() {
    let shapes = [shape(8, 8, 64, false)];
    let names = vec!["packed8x8".to_string()];
    let value = profile_json(serde_json::json!([width_price(
        8,
        round_price(3, 30_000),
        serde_json::json!([template_price(
            3,
            3_000,
            serde_json::json!([group_price("packed8x8", 8)]),
        )]),
    )]));
    let bound = profile(value).resolve(&names).expect("binds");
    let curves = repeated_curves(0.9, 8, 16);

    let wave16 = lanes(&curves, 16);
    let dense16 = no_dense(16);
    let missing = plan_profiled_round(&input(&wave16, &shapes, &dense16), 16, &bound);
    assert!(missing.dense);
    assert_eq!(missing.groups.len(), 1);
    assert_eq!(missing.groups[0].kind, GroupKind::Dense);
    assert_eq!(missing.groups[0].mask, (1u64 << 16) - 1);
    assert_eq!(missing.groups[0].lengths, vec![1usize; 16]);

    let cold = profile_json(serde_json::json!([width_price(
        8,
        round_price(3, 30_000),
        serde_json::json!([template_price(
            2,
            3_000,
            serde_json::json!([group_price("packed8x8", 8)]),
        )]),
    )]));
    let error = profile(cold)
        .resolve(&names)
        .expect_err("a cold sample cannot authorize speculation");
    assert!(error.to_string().contains("samples"), "{error}");

    let wave = lanes(&curves[..8], 8);
    let dense = no_dense(8);
    let filtered = [shape(0, 0, 0, false)];
    let plan = plan_profiled_round(&input(&wave, &filtered, &dense), 8, &bound);
    assert!(plan.dense, "a filtered graph is not launchable");
    assert_eq!(plan.groups.len(), 1);
}

#[test]
fn profiled_packed_groups_allocate_inside_the_captured_row_budget() {
    let shapes = [shape(4, 8, 6, false)];
    let names = vec!["packed4x8".to_string()];
    let value = profile_json(serde_json::json!([width_price(
        8,
        round_price(3, 30_000),
        serde_json::json!([template_price(3, 5_000, repeated_group("packed4x8", 4, 2),)]),
    )]));
    let bound = profile(value).resolve(&names).expect("catalogue binds");
    let curves = repeated_curves(0.8, 8, 8);
    let wave = lanes(&curves, 8);
    let dense = no_dense(8);
    let plan = plan_profiled_round(&input(&wave, &shapes, &dense), 8, &bound);
    assert!(!plan.dense);
    assert_eq!(plan.groups.len(), 2);
    let mut coverage = 0u64;
    for group in &plan.groups {
        assert_eq!(group.kind, GroupKind::Packed);
        assert_eq!(group.mask.count_ones() as usize, 4);
        coverage |= group.mask;
        assert_eq!(
            group.lengths.iter().sum::<usize>(),
            6,
            "the packed capacity is the row budget"
        );
        for (position, &length) in group.lengths.iter().enumerate() {
            if group.mask & (1u64 << position) != 0 {
                assert!(length >= 1, "every lane contributes a pending token");
                assert!(length <= wave[position].ceiling);
            } else {
                assert_eq!(length, 0);
            }
        }
    }
    assert_eq!(coverage, (1u64 << 8) - 1);
}

#[test]
fn an_absent_or_template_free_width_is_one_whole_wave_dense_group() {
    let plan = dense_plan(8);
    assert!(plan.dense);
    assert_eq!(plan.groups.len(), 1);
    assert_eq!(plan.groups[0].kind, GroupKind::Dense);
    assert_eq!(plan.groups[0].shape, None);
    assert_eq!(plan.groups[0].mask, (1u64 << 8) - 1);
    assert_eq!(plan.groups[0].lengths, vec![1usize; 8]);
    assert_eq!(plan.expected_tokens, 8.0);
    assert_eq!(plan.serial_us, None);

    let shapes = [shape(8, 8, 64, false)];
    let names = vec!["packed8x8".to_string()];
    let value = profile_json(serde_json::json!([width_price(
        8,
        round_price(3, 3_000),
        serde_json::json!([]),
    )]));
    let bound = profile(value)
        .resolve(&names)
        .expect("no templates is a table");
    let curves = repeated_curves(0.9, 8, 8);
    let wave = lanes(&curves, 8);
    let dense = no_dense(8);
    let plan = plan_profiled_round(&input(&wave, &shapes, &dense), 8, &bound);
    assert!(plan.dense);
    assert_eq!(plan.groups.len(), 1);
    assert_eq!(plan.groups[0].mask, (1u64 << 8) - 1);
}
